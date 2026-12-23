"""技能管家 —— 实验轨迹 → 可复用 Swarm Skill 的蒸馏器。

冷启动技能 = 处置手册的固化；每次实战后按异常类型合并统计
（处置次数/成功率/证据），版本号单调递增 —— 集群越用越强的账本。
产出同时带 swarm_skill 字段（对齐 JiuwenSwarm 技能卡：名称/触发/步骤），
发布到 Swarm Skills Hub 前由人审一道。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Optional

from ..core.types import RunReport, fmt_ts
from ..diagnosis.taxonomy import label_of

SAFE = re.compile(r"[^a-z0-9_]+")


def _slug(s: str) -> str:
    return SAFE.sub("_", s.lower()).strip("_") or "anomaly"


class SkillDistiller:
    def __init__(self, skills_dir: str):
        self.skills_dir = skills_dir
        os.makedirs(skills_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def _path(self, anomaly: str) -> str:
        return os.path.join(self.skills_dir, f"skill_{_slug(anomaly)}.json")

    def load(self, anomaly: str) -> Optional[dict]:
        p = self._path(anomaly)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return None  # 损坏卡视为不存在，重建

    # ------------------------------------------------------------------
    def distill(self, report: RunReport) -> list[dict]:
        """从一次运行报告蒸馏/更新技能卡；返回本次触及的技能卡列表。"""
        touched: list[dict] = []
        actions_by_anomaly: dict[str, list[str]] = {}
        for a in report.actions:
            actions_by_anomaly.setdefault(a.get("anomaly", ""), []).append(a.get("kind", ""))

        for anomaly in dict.fromkeys(report.anomalies):  # 去重保序
            card = self.load(anomaly) or self._new_card(anomaly)
            card["version"] += 1
            card["provenance"].append({
                "run_id": report.spec.run_id,
                "status": report.status,
                "heal_rounds": report.final.get("heal_rounds", 0),
                "actions": actions_by_anomaly.get(anomaly, []),
                "best_val_acc": report.final.get("best_val_acc"),
            })
            cards = card["provenance"]
            ok_runs = sum(1 for c in cards if c["status"] == "success")
            card["stats"] = {
                "observed_runs": len(cards),
                "success_rate": round(ok_runs / len(cards), 3) if cards else 0.0,
            }
            # 文本梯度：证据累积后把高频动作固化进步骤（演示级实现）
            if card["stats"]["observed_runs"] >= 2:
                kinds = [k for c in cards for k in c["actions"]]
                top = max(set(kinds), key=kinds.count) if kinds else None
                if top and top not in card["swarm_skill"]["instructions"]:
                    card["swarm_skill"]["instructions"].insert(
                        0, f"实战高频动作：优先执行 {top}")
            self._save(card)
            touched.append(card)
        return touched

    # ------------------------------------------------------------------
    def _new_card(self, anomaly: str) -> dict:
        return {
            "skill_id": f"skl_{_slug(anomaly)}",
            "name": f"autolab_heal_{_slug(anomaly)}",
            "anomaly": anomaly,
            "label": label_of(anomaly),
            "trigger": f"指标流命中规则 → 判定 {anomaly}",
            "version": 0,
            "provenance": [],
            "stats": {"observed_runs": 0, "success_rate": 0.0},
            "swarm_skill": {
                "name": f"autolab-heal-{_slug(anomaly)}",
                "description": f"AutoLab 处置 {label_of(anomaly)} 的实战技能",
                "when_to_use": f"训练作业指标流出现 {anomaly} 征兆时",
                "instructions": ["按处置手册配方回滚/调参/重启",
                                 "处置后连续 2 epoch 观察确认恢复"],
            },
            "created_ts": fmt_ts(time.time()),
        }

    def _save(self, card: dict):
        with open(self._path(card["anomaly"]), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2)

    def record_learned_action(self, card: dict, kind: str, params: dict,
                              rationale: str = "") -> dict:
        """把 LLM 会诊处方固化进技能卡：下次同异常由处置手册直接复用（免 LLM）。"""
        card["learned_action"] = {"kind": kind, "params": dict(params or {})}
        if rationale:
            card["learned_rationale"] = rationale
        note = f"会诊处方（已固化，下次免 LLM）：{kind} {params}"
        instr = card["swarm_skill"]["instructions"]
        if note not in instr:
            instr.insert(0, note)
        self._save(card)
        return card

    # ------------------------------------------------------------------
    def to_agent_skill_md(self, card: dict) -> str:
        """渲染为 JiuwenSwarm Agent Skill 的 SKILL.md 格式（YAML 头 + 正文）。"""
        s = card["swarm_skill"]
        lines = [
            "---",
            f"name: {s['name']}",
            f"description: >-",
            f"  {s['description']}。{s['when_to_use']}。",
            "kind: agent-skill",
            "---",
            "",
            f"# {card['label']}（{card['anomaly']}）处置技能",
            "",
            f"- 版本: v{card['version']}（实战 {card['stats']['observed_runs']}"
            f" 次，成功率 {card['stats']['success_rate']:.0%}）",
            f"- 触发: {card['trigger']}",
            "",
            "## Instructions",
            "",
        ]
        for i, step in enumerate(s["instructions"], 1):
            lines.append(f"{i}. {step}")
        lines += ["", "## Provenance", ""]
        for p in card["provenance"][-5:]:
            lines.append(
                f"- {p['run_id']}: {p['status']}"
                f"（{p['heal_rounds']} 轮，动作 {'+'.join(p['actions']) or '无'}）")
        return "\n".join(lines) + "\n"

    def export_agent_skill(self, card: dict, hub_dir: str) -> str:
        """导出到 Agent Skill 目录（~/.jiuwenswarm/agent/workspace/skills/ 兼容布局）。"""
        name = card["swarm_skill"]["name"]
        d = os.path.join(hub_dir, name)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "SKILL.md")
        with open(p, "w", encoding="utf-8") as f:
            f.write(self.to_agent_skill_md(card))
        return p
