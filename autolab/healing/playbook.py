"""处置手册 —— 诊断结论 → 干预动作的确定性映射（集群的冷启动大脑）。

动作词表（与模拟/真实后端、五 Agent 共用）：
    rollback      回滚到最近完好检查点（后端自动跳过损坏快照）
    adjust        原地调参（lr/裁剪/AMP/增强/workers/weight_decay）
    restart       带新参数重启（如 batch 减半）+ 热恢复
    kill_resume   杀掉假死作业并恢复
    abort         放弃本次实验
    hitl          升级人类决策（HITL）

升级策略：同一异常最多自动处置 2 次（第 2 次用加强版配方），
第 3 次触发 HITL —— 边界永远是"人"。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from ..core.types import DiagnosisEvent, HealingAction

MAX_ATTEMPTS_PER_ANOMALY = 2


@dataclass
class PlayContext:
    anomaly: str
    attempt: int                 # 该异常第几次自动处置（1 起）
    round: int                   # 全局自愈轮数
    last_good_epoch: int         # 最近完好检查点
    batch: int = 128
    lr: float = 0.1
    caps: dict = field(default_factory=dict)


class Playbook:
    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = skills_dir

    def _learned_action(self, anomaly: str):
        """查技能库：有没有 LLM 会诊沉淀下来的处方（下次遇到同一未知异常免 LLM）。"""
        if not self.skills_dir:
            return None
        p = os.path.join(self.skills_dir, f"skill_{anomaly}.json")
        if not os.path.isfile(p):
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                card = json.load(fh)
        except Exception:
            return None
        la = card.get("learned_action")
        return (card, la) if la else None

    def plan(self, diag: DiagnosisEvent, ctx: PlayContext) -> list[HealingAction]:
        def mk(kind: str, params: dict, why: str) -> HealingAction:
            return HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind=kind,
                                 params=params, rationale=why, round=ctx.round)

        a = ctx.anomaly
        strong = ctx.attempt >= 2
        lg = ctx.last_good_epoch

        if a == "loss_nan":
            if not strong:
                return [mk("rollback", {"epoch": lg}, "回滚到最近好检查点，隔离 NaN 权重"),
                        mk("adjust", {"lr_factor": 0.1, "grad_clip": 1.0, "amp_off": True},
                           "lr×0.1 + 梯度裁剪 + 关AMP，消除数值溢出根因")]
            return [mk("rollback", {"epoch": max(0, lg - 1)}, "二次处置：回滚更早快照"),
                    mk("adjust", {"lr_set": 0.01, "grad_clip": 0.5, "amp_off": True},
                       "加强版：lr=0.01 + 裁剪0.5")]

        if a == "loss_explosion":
            if not strong:
                return [mk("rollback", {"epoch": lg}, "回滚到爆炸前检查点"),
                        mk("adjust", {"lr_factor": 0.1, "grad_clip": 1.0},
                           "lr×0.1 + 梯度裁剪，压住发散")]
            return [mk("rollback", {"epoch": max(0, lg - 1)}),
                    mk("adjust", {"lr_set": 0.01, "grad_clip": 0.5}, "加强版：lr=0.01")]

        if a == "loss_divergence":
            return [mk("rollback", {"epoch": lg}, "回滚检查点"),
                    mk("adjust", {"lr_factor": 0.1}, "lr×0.1 终止发散")]

        if a == "loss_plateau":
            return [mk("adjust", {"warm_restart": True, "lr_factor": 2.0},
                       "学习率热重启×2，跳出平台期")]

        if a == "lr_oscillation":
            if not strong:
                return [mk("adjust", {"lr_factor": 0.3, "smooth_osc": True}, "lr×0.3 平滑震荡")]
            return [mk("adjust", {"lr_factor": 0.1, "smooth_osc": True}, "加强版：lr×0.1")]

        if a == "overfitting":
            return [mk("adjust", {"augment": True, "weight_decay_mult": 2.0},
                       "启用数据增强 + weight_decay×2，解除验证集封顶")]

        if a == "acc_collapse":
            return [mk("rollback", {"epoch": lg}, "回滚到骤降前检查点，隔离污染状态")]

        if a == "oom":
            half = max(16, ctx.batch // 2)
            if not strong:
                return [mk("restart", {"params_update": {"batch_size": half},
                                       "resume_from": "last_good"},
                           f"batch {ctx.batch}→{half} 重启 + 热恢复")]
            quarter = max(8, ctx.batch // 4)
            return [mk("restart", {"params_update": {"batch_size": quarter},
                                   "resume_from": "last_good"},
                       f"加强版：batch→{quarter} 重启")]

        if a == "dataloader_stall":
            return [mk("adjust", {"num_workers_mult": 2}, "num_workers×2 解除 IO 瓶颈")]

        if a == "stream_silence":
            return [mk("kill_resume", {}, "心跳超时：强制重启假死作业")]

        if a == "checkpoint_corrupt":
            return [mk("rollback", {"epoch": max(0, lg - 1)},
                       "跳过损坏快照，回滚到更早完好检查点")]

        if a == "budget_risk":
            return [mk("hitl", {"question": "算力预算投影将超限，是否继续？"},
                       "预算护栏触发，升级人类决策")]

        # 未知异常：先查技能库里有没有 LLM 会诊沉淀的处方（下次免 LLM）；没有才升级会诊
        learned = self._learned_action(a)
        if learned:
            card, la = learned
            return [mk(la.get("kind", "hitl"), la.get("params") or {},
                       f"复用技能卡 {card.get('skill_id')} v{card.get('version')} 的会诊处方（免 LLM）")]
        return [mk("hitl", {"question": f"未知异常 {a}，需要会诊"}, "超出规则层知识边界")]

    def escalate_hitl(self, diag: DiagnosisEvent, ctx: PlayContext) -> HealingAction:
        return HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="hitl",
                             params={"question": f"异常 {diag.anomaly} 已自动处置 "
                                                 f"{max(0, ctx.attempt - 1)} 次未解决"},
                             rationale="超过自动处置上限，升级人类", round=ctx.round)
