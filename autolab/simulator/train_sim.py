"""模拟训练作业 —— 与真实 torch_npu 作业同构的确定性后端。

设计目标：
  1. 零依赖、可复现（固定种子 → 曲线逐点一致，评审可复跑）
  2. 与真实作业共享同一指标流/控制协议（MetricEvent JSONL + apply(HealingAction)）
  3. 事故可注入、可自愈：未处置按"自然结局"演化（死亡/挂起/不达标）

曲线模型（每 epoch 一 tick，1 epoch = 60 实验秒，与"第40分钟事故"叙事对齐）：
  train_loss(e) = FLOOR + (INIT-FLOOR)·exp(-k·e) + noise
  val_acc(e)    = VMAX  - (VMAX-VINIT)·exp(-ka·e)
  事故通过改写 k / noise / val_cap / l_head 等状态注入；处置通过恢复/改写状态生效。
"""
from __future__ import annotations

import math
import random
import time
from typing import Optional

from ..core.types import (
    ExperimentSpec, HealingAction, MetricEvent,
    KIND_CONTROL, KIND_EPOCH_END, KIND_ERROR, KIND_INFO, KIND_METRIC,
)
from .incidents import resolve_incidents

# ---- 曲线常数（CIFAR-10 十分类量级的真实观感）----
INIT_LOSS = 2.30        # ln(10)
FLOOR_LOSS = 0.15
K_BASE = 0.085          # 损失衰减率
KA = 0.11               # 精度上升率
VMAX = 0.947            # ResNet18/CIFAR-10 合理上限
VINIT = 0.15
MEM_LIMIT_MB = 8192.0
STEPS_PER_EPOCH_AT_128 = 391  # 50000/128


class SimulatedTrainingJob:
    """模拟训练作业。poll() 前进一步，apply() 接受干预，接口与真实后端一致。"""

    backend = "sim"

    def __init__(self, epoch_sim_seconds: float = 60.0,
                 card_seconds_per_epoch: float = 20.0,
                 live: bool = False, live_delay: float = 0.03):
        self.epoch_s = epoch_sim_seconds
        self.card_s_per_epoch = card_seconds_per_epoch
        self.live = live
        self.live_delay = live_delay
        self.spec: Optional[ExperimentSpec] = None

    # ------------------------------------------------------------------ 生命周期
    def start(self, spec: ExperimentSpec) -> None:
        self.spec = spec
        self.rng = random.Random(spec.seed)
        self.epochs = spec.epochs
        p = spec.params
        self.lr = float(p.get("lr", 0.1))
        self.batch = int(p.get("batch_size", 128))
        self.clip = p.get("grad_clip")
        self.amp = bool(p.get("amp", True))
        self.workers = int(p.get("num_workers", 4))
        self.wd = float(p.get("weight_decay", 5e-4))
        # 曲线状态
        self.k = K_BASE
        self.noise = 1.0
        self.osc = 0.0
        self.val_cap: Optional[float] = None
        self.val_drift = 0.0
        self.val_spike = False                  # 未知异常：验证损失突增（规则层未收录）
        self.l_head: Optional[float] = None
        self.l_head_e0 = 0
        self.l_freeze: Optional[float] = None   # 平台期：损失冻结在当前水平
        self.nan_active = False
        self.nan_e0 = 0
        self.oom_active = False
        self.oom_e0 = 0
        self.oom_ramp = 1.3
        self.stall_left = 0
        self.stall_healed = False
        self.collapse_active = False
        self.collapse_drop = 0.0
        self.mem_base = 3200.0
        self.btime = 118.0
        self._corrupt_at: Optional[int] = None
        # 运行状态
        self.e = 0
        self.clock = 0.0
        self.card_s = 30.0                     # 作业启动开销
        self.dead = False
        self.dead_reason: Optional[str] = None
        self.finished = False
        self.silence_left = 0
        self.silence_pending = 0
        self.snapshots: dict[int, dict] = {}
        self.corrupt: set[int] = set()
        self.best_acc = 0.0
        self.last_acc = 0.0
        self.incidents = resolve_incidents(spec)
        self._pending: list[MetricEvent] = []
        self._emit_info(0.0, f"作业启动 mode=sim model={spec.model} dataset={spec.dataset} "
                             f"epochs={spec.epochs} target={spec.target_metric}>={spec.target_value}")

    def is_done(self) -> bool:
        return self.dead or self.finished

    def failed(self) -> bool:
        return self.dead

    def capabilities(self) -> dict:
        return {"rollback": True, "restart": True, "adjust": True,
                "kill_resume": True, "amp_off": True, "device": "sim",
                "models": ["resnet18"], "datasets": ["cifar10"]}

    # ------------------------------------------------------------------ 指标流
    def poll(self) -> list[MetricEvent]:
        if self.is_done():
            out, self._pending = self._pending, []
            return out
        if self.silence_left > 0:                       # 假死：无事件，时钟仍走
            self.silence_left -= 1
            self.clock += self.epoch_s
            return []
        if self.live:
            time.sleep(self.live_delay)

        e = self.e
        self._fire_incidents(e)
        events: list[MetricEvent] = []
        ts = self.clock
        steps = max(1, 50000 // self.batch)

        # ---- 训练指标 ----
        btime = self.btime * (15.0 if self.stall_left > 0 else 1.0)
        events.append(MetricEvent(
            ts=ts, epoch=e, step=(e + 1) * steps, phase="train",
            loss=self._train_loss(e), lr=self.lr,
            batch_time_ms=round(btime, 1), mem_mb=round(self._mem(e), 1),
            kind=KIND_METRIC))

        # ---- 验证指标 ----
        vloss, acc = self._val(e)
        self.last_acc = acc
        self.best_acc = max(self.best_acc, acc)
        events.append(MetricEvent(
            ts=ts + self.epoch_s * 0.8, epoch=e, step=(e + 1) * steps, phase="val",
            loss=round(vloss, 4), acc=round(acc, 4), kind=KIND_METRIC))

        # ---- epoch 收尾：保存快照（可能损坏）----
        self.snapshots[e] = self._snapshot()
        if self._corrupt_at is not None and e == self._corrupt_at:
            self.corrupt.add(e)
            events.append(MetricEvent(
                ts=ts + self.epoch_s * 0.9, epoch=e, step=0, phase="train",
                loss=0.0, kind=KIND_ERROR, code="CKPT_CORRUPT",
                message=f"checkpoint e{e} 校验失败（sha mismatch）"))
            self._corrupt_at = None
        else:
            events.append(MetricEvent(
                ts=ts + self.epoch_s * 0.9, epoch=e, step=0, phase="train",
                loss=0.0, kind=KIND_EPOCH_END,
                message=f"epoch {e} 完成，检查点已保存"))

        # ---- 死亡判定 ----
        if self.l_head is not None and (e - self.l_head_e0) >= 5:
            self._die("JOB_DIED", f"损失爆炸未处置（{e - self.l_head_e0} epoch 未恢复），数值溢出")
        elif self.nan_active and (e - self.nan_e0) >= 3:
            self._die("JOB_DIED", "NaN 未处置，梯度污染扩散")
        elif self.oom_active and self._mem(e) > MEM_LIMIT_MB:
            self._die("OOM", f"显存 {self._mem(e):.0f}MB 超出上限 {MEM_LIMIT_MB:.0f}MB")
        elif self.stall_left > 0:
            self.stall_left -= 1
            if self.stall_left == 0 and not self.stall_healed:
                self.silence_pending = 9999              # 假死

        # ---- 成功/结束判定 ----
        if not self.dead:
            if self.best_acc >= self.spec.target_value:
                self.finished = True
            elif e + 1 >= self.epochs:
                self.finished = True                     # 训练到期，成败由 result 判

        if self.silence_pending > 0 and self.silence_left == 0:
            self.silence_left = self.silence_pending
            self.silence_pending = 0

        self.e += 1
        self.clock += self.epoch_s
        self.card_s += self.card_s_per_epoch * self._batch_cost_factor()

        self._pending.extend(events)
        out, self._pending = self._pending, []
        return out

    def result(self) -> dict:
        target_met = self.best_acc >= self.spec.target_value
        status = "failed" if self.dead else ("success" if target_met else "failed")
        return {
            "backend": self.backend,
            "status": status,
            "final_val_acc": round(self.last_acc, 4),
            "best_val_acc": round(self.best_acc, 4),
            "target_met": target_met,
            "epochs_done": self.e,
            "card_hours": round(self.card_s / 3600.0, 4),
            "wall_sim_s": round(self.clock, 1),
            "dead_reason": self.dead_reason,
        }

    # ------------------------------------------------------------------ 干预通道
    def apply(self, action: HealingAction) -> None:
        kind, params = action.kind, action.params
        if kind == "adjust":
            if "lr_factor" in params:
                self.lr = round(self.lr * params["lr_factor"], 6)
            if "lr_set" in params:
                self.lr = float(params["lr_set"])
            if "grad_clip" in params and params["grad_clip"]:
                self.clip = float(params["grad_clip"])
                self.noise = min(self.noise, 1.0)
            if params.get("amp_off"):
                self.amp = False
                self.noise *= 0.9
            if params.get("warm_restart"):
                self.k = K_BASE * 1.15
                self.l_freeze = None
            if params.get("restore_decay"):
                self.k = K_BASE
                self.l_freeze = None
            if params.get("smooth_osc"):
                self.osc = 0.0
            if params.get("augment"):
                self.val_cap = None
                self.val_drift = 0.0
            if params.get("weight_decay_mult"):
                self.wd *= params["weight_decay_mult"]
            if params.get("num_workers_mult"):
                self.workers = int(self.workers * params["num_workers_mult"])
                self.stall_left = 0
                self.stall_healed = True
                self.silence_pending = 0
                self.btime = 118.0
            if self.l_head is not None:                  # 爆炸被处置：回归正常曲线
                self.l_head = None
                self.noise = 1.0
                self.k = K_BASE
            self.val_spike = False                       # 任意处置生效即解除验证损失突增
        elif kind == "rollback":
            # 默认 e-2：事故 epoch 的快照在 poll 末尾保存、必含损伤态，
            # 干净检查点是它前一格
            self.val_spike = False
            self._do_rollback(int(params.get("epoch", max(0, self.e - 2))))
        elif kind == "restart":
            # 1) 先回滚到完好检查点（e-2：事故发生的前一 epoch，快照未被污染）
            resume = params.get("resume_from", "last_good")
            if resume == "last_good":
                self._do_rollback(max(0, self.e - 2))
            # 2) 再改基础设施参数（回滚不再覆盖它们）
            for k, v in (params.get("params_update") or {}).items():
                if k == "batch_size":
                    self.batch = int(v)
                    self.mem_base *= 0.55
                elif hasattr(self, k):
                    setattr(self, k, v)
            # 3) 进程重启：瞬时事故态清零，作业复活
            self.oom_active = False
            self.oom_e0 = 0
            self.val_spike = False
            self.stall_left = 0
            self.stall_healed = True
            self.silence_left = 0
            self.silence_pending = 0
            self.dead = False
            self.dead_reason = None
            self.card_s += 30.0
            self._emit_info(self.clock, f"作业带新参数重启 batch={self.batch}")
        elif kind == "kill_resume":
            self.silence_left = 0
            self.silence_pending = 0
            self.stall_healed = True
            self.val_spike = False
            self.card_s += 10.0
            self._emit_info(self.clock, "作业被监督者强制重启，心跳恢复")
        elif kind == "abort":
            self.dead = True
            self.dead_reason = "aborted_by_supervisor"
        self._pending.append(MetricEvent(
            ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_CONTROL, message=f"干预已应用 {kind} {params}"))

    # ------------------------------------------------------------------ 内部机制
    def _die(self, code: str, reason: str) -> None:
        self.dead = True
        self.dead_reason = f"{code}: {reason}"
        self._pending.append(MetricEvent(
            ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_ERROR, code=code, message=reason))

    def _emit_info(self, ts: float, msg: str) -> None:
        self._pending.append(MetricEvent(
            ts=ts, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_INFO, message=msg))

    def _snapshot(self) -> dict:
        # 只快照模型态。batch/mem/workers 等基础设施参数归 restart 管，
        # 回滚不得覆盖 restart 的减半/扩容修复。
        return {k: getattr(self, k) for k in (
            "k", "noise", "osc", "val_cap", "val_drift", "l_freeze", "l_head",
            "nan_active", "oom_active", "oom_ramp", "stall_left", "stall_healed",
            "collapse_active", "collapse_drop", "lr", "clip", "amp", "wd")}

    def _restore(self, snap: dict) -> None:
        for k, v in snap.items():
            setattr(self, k, v)

    def _do_rollback(self, epoch: int) -> None:
        for cand in sorted((x for x in self.snapshots if x <= epoch), reverse=True):
            if cand in self.corrupt:
                self._pending.append(MetricEvent(
                    ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
                    kind=KIND_ERROR, code="CKPT_CORRUPT",
                    message=f"回滚目标 e{cand} 检查点损坏，尝试更早快照"))
                continue
            self._restore(self.snapshots[cand])
            self.e = cand + 1
            return
        self._die("CKPT_EXHAUSTED", "无完好检查点可回滚")

    def _fire_incidents(self, e: int) -> None:
        for inc in self.incidents:
            if inc["fired"] or inc["at_epoch"] != e:
                continue
            inc["fired"] = True
            t = inc["type"]
            self._emit_info(self.clock, f"[事故注入] {inc['label']} @epoch {e}")
            if t == "loss_nan":
                self.nan_active, self.nan_e0 = True, e
            elif t == "loss_explosion":
                self.l_head = (FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS)
                               * math.exp(-K_BASE * e)) * 15.0
                self.l_head_e0, self.noise = e, 6.0
            elif t == "loss_plateau":
                self.l_freeze = FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS) * math.exp(-self.k * e)
            elif t == "overfitting":
                self.val_cap = self._val_acc_raw(e)
                self.val_drift = 0.05
            elif t == "lr_oscillation":
                self.osc = 0.30
            elif t == "oom":
                self.oom_active, self.oom_e0 = True, e
                self.oom_ramp = inc.get("ramp", 1.3)
            elif t == "dataloader_stall":
                self.stall_left = inc.get("dur", 4)
            elif t == "checkpoint_corruption":
                self._corrupt_at = e
            elif t == "stream_silence":
                self.silence_pending = inc.get("silent_polls", 6)
            elif t == "acc_collapse":
                self.collapse_active, self.collapse_drop = True, inc.get("drop", 0.30)
            elif t == "val_loss_spike":
                self.val_spike = True

    def _train_loss(self, e: int) -> float:
        if self.nan_active:
            return float("nan")
        if self.l_head is not None:
            self.l_head *= 1.7
            return round(self.l_head + self.rng.gauss(0, 0.05 * self.noise), 4)
        if self.l_freeze is not None:                     # 平台期：冻结在触发时刻水平
            return round(self.l_freeze + self.rng.gauss(0, 0.02 * self.noise), 4)
        base = FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS) * math.exp(-self.k * e)
        if self.osc > 0:
            base += self.osc * base * math.sin(2 * math.pi * e / 3.0)
        return round(base + self.rng.gauss(0, 0.02 * self.noise), 4)

    def _val_acc_raw(self, e: int) -> float:
        ka = 0.045 if self.osc > 0 else KA
        return VMAX - (VMAX - VINIT) * math.exp(-ka * e)

    def _val(self, e: int) -> tuple[float, float]:
        acc = self._val_acc_raw(e)
        if self.val_cap is not None:
            acc = min(acc, self.val_cap)
            self.val_drift += 0.02
        if self.collapse_active:
            acc = max(0.03, acc - self.collapse_drop)
        acc = min(0.999, max(0.0, acc + self.rng.gauss(0, 0.004)))
        vloss = (1.0 - acc) * 2.2 + 0.02 + self.val_drift
        if self.val_spike:
            vloss += 1.2          # 验证损失单点跃升（train_loss 正常）
        return round(vloss, 4), round(acc, 4)

    def _mem(self, e: int) -> float:
        if self.oom_active:
            return self.mem_base * (self.oom_ramp ** (e - self.oom_e0))
        return self.mem_base + self.rng.gauss(0, 30)

    def _batch_cost_factor(self) -> float:
        if self.batch < 128:
            return 1.35
        if self.batch > 128:
            return 0.8
        return 1.0
