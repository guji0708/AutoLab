"""流式规则诊断引擎 —— 诊断医生的"条件反射层"。

对指标流做增量判定；每条规则阈值透明、可单测。LLM Agent 在其上做
"复杂病例会诊"，规则层保证 7×24 无遗漏的基础监控。

设计：
  - 滑动窗口（train_loss / val / batch_time / mem）
  - 每异常 4 epoch 冷却，防重复告警；heal 后可 reset_anomaly 立即解除
  - 心跳：poll_tick() 由监督器在"无事件轮"调用，检测流静默（假死）
"""
from __future__ import annotations

import math
import statistics
from collections import deque

from ..core.types import DiagnosisEvent, MetricEvent, KIND_ERROR, KIND_METRIC
from .taxonomy import ANOMALIES, severity_of

COOLDOWN_EPOCHS = 4


class DiagnosisEngine:
    def __init__(self, target_value: float = 0.94, silence_polls: int = 4):
        self.target = target_value
        self.silence_polls = silence_polls
        self.silent_ticks = 0
        self.train_losses: deque[float] = deque(maxlen=12)
        self.val: deque[tuple[float, float]] = deque(maxlen=16)   # (loss, acc)
        self.btimes: deque[float] = deque(maxlen=8)
        self._stall_run = 0
        self.last_fire_epoch: dict[str, int] = {}
        self._silence_fired = False
        self._last_epoch = -1

    # ------------------------------------------------------------------ 主入口
    def feed(self, ev: MetricEvent) -> list[DiagnosisEvent]:
        out: list[DiagnosisEvent] = []
        self.silent_ticks = 0
        self._last_epoch = max(self._last_epoch, ev.epoch)

        if ev.kind == KIND_ERROR:
            if ev.code == "OOM":
                out.append(self._fire(ev, "oom", evidence={"code": ev.code, "message": ev.message}))
            elif ev.code == "CKPT_CORRUPT":
                out.append(self._fire(ev, "checkpoint_corrupt",
                                      evidence={"code": ev.code, "message": ev.message}))
            return out

        if ev.kind != KIND_METRIC:
            return out

        if ev.phase == "train" and not math.isnan(ev.loss):
            self.train_losses.append(ev.loss)
            if ev.batch_time_ms:
                self.btimes.append(ev.batch_time_ms)
            out += self._loss_rules(ev)
        elif ev.phase == "train":
            out.append(self._fire(ev, "loss_nan", evidence={"loss": "NaN/Inf", "epoch": ev.epoch}))

        if ev.phase == "val" and ev.acc is not None:
            self.val.append((ev.loss, ev.acc))
            out += self._progress_rules(ev)
        return out

    def poll_tick(self) -> list[DiagnosisEvent]:
        """无事件轮次的心跳检查：连续 silence_polls 轮无事件 → 判定假死。"""
        self.silent_ticks += 1
        if self.silent_ticks >= self.silence_polls and not self._silence_fired:
            self._silence_fired = True
            return [DiagnosisEvent(
                ts=float(self.silent_ticks), rule_id="R203", anomaly="stream_silence",
                severity=severity_of("stream_silence"),
                evidence={"silent_polls": self.silent_ticks, "threshold": self.silence_polls},
                recommendation=ANOMALIES["stream_silence"]["recipe"])]
        return []

    def reset_anomaly(self, anomaly: str) -> None:
        """处置成功后调用：解除冷却与静默锁。"""
        self.last_fire_epoch.pop(anomaly, None)
        if anomaly == "stream_silence":
            self._silence_fired = False
            self.silent_ticks = 0

    def flush_stream(self) -> None:
        """干预生效后清空观察窗口：旧症状残留不再重复触发规则。

        对应诊断医生守则"处置后 ≥2 epoch 重新观察确认恢复"。
        """
        self.train_losses.clear()
        self.val.clear()
        self.btimes.clear()
        self._stall_run = 0

    # ------------------------------------------------------------------ 规则组
    def _fire(self, ev: MetricEvent, anomaly: str, evidence: dict | None = None) -> DiagnosisEvent:
        self.last_fire_epoch[anomaly] = ev.epoch
        return DiagnosisEvent(
            ts=ev.ts, rule_id=self._rule_of(anomaly), anomaly=anomaly,
            severity=severity_of(anomaly), evidence=evidence or {},
            recommendation=ANOMALIES[anomaly]["recipe"])

    @staticmethod
    def _rule_of(anomaly: str) -> str:
        return {
            "loss_nan": "R101",
            "loss_explosion": "R102",
            "loss_divergence": "R103",
            "loss_plateau": "R104",
            "lr_oscillation": "R106",
            "overfitting": "R107",
            "val_stall": "R108",
            "acc_collapse": "R109",
            "oom": "R201",
            "dataloader_stall": "R202",
            "stream_silence": "R203",
            "checkpoint_corrupt": "R204",
            "val_loss_spike": "R110",
        }.get(anomaly, "R000")

    def _cool(self, ev: MetricEvent, anomaly: str) -> bool:
        last = self.last_fire_epoch.get(anomaly)
        return last is None or (ev.epoch - last) >= COOLDOWN_EPOCHS

    def _loss_rules(self, ev: MetricEvent) -> list[DiagnosisEvent]:
        out: list[DiagnosisEvent] = []
        L = self.train_losses
        # R101 NaN（feed 中已处理 NaN 情形）
        if len(L) >= 6:
            prev = list(L)[-6:-1]
            # R102 损失爆炸：当前 > 3× 近5均值，且绝对值显著
            if self._cool(ev, "loss_explosion") and L[-1] > 3.0 * (statistics.mean(prev)) and L[-1] > 1.5:
                out.append(self._fire(ev, "loss_explosion", evidence={
                    "loss": L[-1], "baseline_mean": round(statistics.mean(prev), 4),
                    "ratio": round(L[-1] / statistics.mean(prev), 2)}))
            # R103 持续发散：连续 4 升且累计 >50%
            elif (self._cool(ev, "loss_divergence")
                  and all(L[i] < L[i + 1] for i in range(-4, -1))
                  and L[-1] > 1.5 * L[-5]):
                out.append(self._fire(ev, "loss_divergence", evidence={
                    "loss_window": [round(x, 3) for x in list(L)[-5:]]}))
        # R104 平台期：8 个损失挤在窄带内、前后半窗均值几乎不动（真平直，
        # 区别于 0.25-0.35 带的正常慢衰减）且远离收敛
        if len(L) >= 8:
            tail = list(L)[-8:]
            m = statistics.mean(tail)
            front, back = statistics.mean(tail[:4]), statistics.mean(tail[4:])
            flat = abs(front - back) < 0.03
            if (self._cool(ev, "loss_plateau") and m > 0.25
                    and max(tail) - min(tail) < 0.08 and flat):
                out.append(self._fire(ev, "loss_plateau", evidence={
                    "window_mean": round(m, 4), "window_range": round(max(tail) - min(tail), 4),
                    "half_window_shift": round(abs(front - back), 4)}))
            # R106 震荡：变异系数 > 0.15，且方向翻转 ≥3 次（排除单调爬升=发散/爆炸）
            if self._cool(ev, "lr_oscillation") and m > 0.5:
                cv = statistics.pstdev(tail) / m
                diffs = [tail[i + 1] - tail[i] for i in range(len(tail) - 1)]
                flips = sum(1 for i in range(len(diffs) - 1)
                            if diffs[i] * diffs[i + 1] < 0)
                if cv > 0.15 and flips >= 3:
                    out.append(self._fire(ev, "lr_oscillation", evidence={
                        "cv": round(cv, 3), "window_mean": round(m, 4),
                        "flips": flips}))
        # R202 数据停滞：连续 3 个 epoch batch_time > 4× 历史中位
        if ev.batch_time_ms and len(self.btimes) >= 4:
            hist = list(self.btimes)[:-1]
            med = statistics.median(hist)
            if ev.batch_time_ms > 4.0 * med:
                self._stall_run += 1
                if self._stall_run >= 3 and self._cool(ev, "dataloader_stall"):
                    out.append(self._fire(ev, "dataloader_stall", evidence={
                        "batch_time_ms": ev.batch_time_ms, "median_ms": round(med, 1),
                        "ratio": round(ev.batch_time_ms / med, 1)}))
            else:
                self._stall_run = 0
        return out

    def _progress_rules(self, ev: MetricEvent) -> list[DiagnosisEvent]:
        out: list[DiagnosisEvent] = []
        V = self.val
        if len(V) >= 2:
            prev_loss, prev_acc = V[-2]
            # R109 精度骤降
            if self._cool(ev, "acc_collapse") and (prev_acc - ev.acc) > 0.10:
                out.append(self._fire(ev, "acc_collapse", evidence={
                    "prev_acc": prev_acc, "acc": ev.acc,
                    "drop": round(prev_acc - ev.acc, 4)}))
        # R107 过拟合：val_loss 连升3次（累计>0.05）而精度几乎不动
        if len(V) >= 4:
            tail = list(V)[-4:]
            rises = all(tail[i + 1][0] > tail[i][0] for i in range(3))
            if (self._cool(ev, "overfitting") and rises
                    and (tail[3][0] - tail[0][0]) > 0.05
                    and (tail[3][1] - tail[0][1]) < 0.003):
                out.append(self._fire(ev, "overfitting", evidence={
                    "val_loss_window": [round(x[0], 4) for x in tail],
                    "val_acc_window": [round(x[1], 4) for x in tail]}))
        # R108 精度停滞：12 个评估点增益 <0.4pt 且未达标。
        # 骤降不是停滞（属 R109/R107 领地）——只对"平得很久"触发。
        if len(V) >= 13:
            a0, a1 = V[-13][1], V[-1][1]
            if (self._cool(ev, "val_stall") and -0.01 < (a1 - a0) < 0.004
                    and a1 < self.target - 0.005):
                out.append(self._fire(ev, "val_stall", evidence={
                    "acc_gain_12evals": round(a1 - a0, 4), "acc": a1,
                    "target": self.target}))
        # R110 验证损失突增（规则层未收录的未知异常）：val_loss 单点跃升 >1.8× 近窗最小值。
        # 与 R109（精度骤降）/ R107（过拟合：连升且缓升）区分——R110 只认"突变"。
        if (not any(d.anomaly in ("acc_collapse", "overfitting") for d in out)
                and len(V) >= 5 and self._cool(ev, "val_loss_spike")):
            prev = [x[0] for x in list(V)[-6:-1]]
            pmin = min(prev)
            if pmin > 0 and ev.loss > 1.8 * pmin and ev.loss > 0.8:
                out.append(self._fire(ev, "val_loss_spike", evidence={
                    "val_loss": round(ev.loss, 4), "prev_min": round(pmin, 4),
                    "ratio": round(ev.loss / pmin, 2)}))
        return out
