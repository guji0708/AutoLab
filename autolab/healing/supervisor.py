"""自愈监督器 —— AutoLab 集群的"值班医生"。

循环：poll 指标流 → 规则引擎诊断 → 处置手册开方 → 作业端执行 → 复查。
确定性核心：同一份代码既管模拟作业，也管真实 torch_npu 作业
（后端只须实现 start/poll/apply/is_done/result 协议）。
升级边界：同一异常自动处置 ≤2 次，全局自愈轮数 ≤ max_heal_rounds，
超过即 HITL 升级人类 —— 机器兜底，人兜机器的底。
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from ..core.types import (DiagnosisEvent, ExperimentSpec, KIND_ERROR, KIND_INFO,
                          RunReport, fmt_ts, new_run_id)
from ..diagnosis.rules import DiagnosisEngine
from .playbook import MAX_ATTEMPTS_PER_ANOMALY, PlayContext, Playbook

OnEvent = Callable[[dict], None]


class HealingSupervisor:
    def __init__(self, spec: ExperimentSpec, job, ledger=None,
                 on_event: Optional[OnEvent] = None, max_rounds: Optional[int] = None,
                 consult=None, skills_dir: Optional[str] = None):
        self.spec = spec
        self.job = job
        self.ledger = ledger
        self.engine = DiagnosisEngine(target_value=spec.target_value)
        self.playbook = Playbook(skills_dir=skills_dir)
        self.consult = consult          # 未知异常的 LLM 会诊通道：callable(diag, ctx) -> HealingAction | None
        self.on_event = on_event or (lambda e: None)
        self.max_rounds = max_rounds if max_rounds is not None else spec.max_heal_rounds
        self.attempts: dict[str, int] = {}
        self.timeline: list[dict] = []
        self.diagnoses: list[DiagnosisEvent] = []
        self.actions: list = []
        self.anomalies: list[str] = []
        self.round = 0
        self.status = "running"
        self.hitl_reason = ""
        self._last_action_kind = ""
        self._heal_applied = False
        self.last_seen_epoch = 0
        self.poll_interval = 0.05   # 无事件时的轮询间隔（秒），避免空转烧 CPU
        if not spec.run_id:
            spec.run_id = new_run_id()

    # ------------------------------------------------------------------ util
    def _tl(self, kind: str, msg: str, ts: float, epoch: int = -1):
        rec = {"ts": fmt_ts(ts), "kind": kind, "epoch": epoch, "msg": msg}
        self.timeline.append(rec)
        self.on_event({"t": kind if kind in ("metric", "error", "control", "info") else "info",
                       **rec})
        return rec

    def _emit_diag(self, d: DiagnosisEvent):
        self.diagnoses.append(d)
        if not self.anomalies or self.anomalies[-1] != d.anomaly:
            self.anomalies.append(d.anomaly)
        self._tl("diag", f"[{d.rule_id}] {d.anomaly}({d.severity}) {d.recommendation}",
                 d.ts)

    # ------------------------------------------------------------------ main
    def _backend_name(self) -> str:
        b = getattr(self.job, "backend", "unknown")
        return b() if callable(b) else b

    def _job_epoch(self) -> int:
        e = getattr(self.job, "e", None)
        return e if e is not None else getattr(self.job, "epoch", 0)

    def run(self) -> RunReport:
        t0 = time.time()
        # 预算护栏：开工授权
        if self.ledger is not None:
            ok, reason = self.ledger.authorize(self.spec)
            if not ok:
                self._tl("control", f"预算护栏拦截：{reason}", ts=0.0)
                return self._compose(t0, "aborted", reason)
        self._tl("info",
                 f"监督器接管 {self.spec.run_id} backend={self._backend_name()}",
                 ts=0.0)
        self.job.start(self.spec)
        guard_limit = 10000
        if str(self._backend_name()).startswith("real"):
            # 真实训练一个 epoch 几十秒：心跳 5s 一次，60s 无事件才判定流静默
            self.engine.silence_polls = max(60, int(60.0 / self.poll_interval))
            guard_limit = 200000   # 真实训练可跑数小时（0.05s × 200000 = 10000s）

        guard = 0
        while not self.job.is_done():
            guard += 1
            if guard > guard_limit:
                self._tl("error", "监督器循环保护触发", ts=0.0)
                break
            events = self.job.poll()
            handled: set[str] = set()
            if not events:
                time.sleep(self.poll_interval)
                for d in self.engine.poll_tick():
                    self._handle(d, handled)
            else:
                for ev in events:
                    if ev.epoch is not None and ev.epoch >= 0:
                        self.last_seen_epoch = max(self.last_seen_epoch, ev.epoch)
                    if ev.kind == "metric":
                        acc_s = f"{ev.acc:.4f}" if ev.acc is not None else "  —  "
                        bt_s = f"{ev.batch_time_ms:.0f}" if ev.batch_time_ms is not None else "—"
                        mem_s = f"{ev.mem_mb:.0f}" if ev.mem_mb is not None else "—"
                        lr_s = f"{ev.lr:g}" if ev.lr is not None else "—"
                        self._tl("metric",
                                 f"e{ev.epoch} loss={ev.loss:.4f} acc={acc_s} "
                                 f"lr={lr_s} bt={bt_s}ms mem={mem_s}M",
                                 ev.ts, ev.epoch)
                    elif ev.kind == "error":
                        self._tl("error", f"e{ev.epoch} {ev.message}", ev.ts, ev.epoch)
                    elif not str(ev.message or "").startswith("heartbeat"):
                        # 心跳只用于重置静默计数，不写入时间线（避免刷屏）
                        self._tl(ev.kind, ev.message or ev.kind, ev.ts, ev.epoch)
                    for d in self.engine.feed(ev):
                        self._handle(d, handled)
                        if self._heal_applied:
                            # 处置刚生效：本事件其余诊断基于治愈前旧窗口，作废
                            self._heal_applied = False
                            break
            if self.status != "running":
                break
            self._budget_watch()
            if self.status != "running":
                break

        result = self.job.result()
        status = self.status
        if status == "running":
            status = "success" if result.get("target_met") else "failed"
        ts_end = result.get("wall_sim_s")
        if ts_end is None:
            ts_end = time.time() - t0   # 真实后端：实验时间轴 = 墙钟
        self._tl("control",
                 f"收工 status={status} best={result.get('best_val_acc')} "
                 f"card={result.get('card_hours', 0):.3f}h",
                 ts=ts_end)
        report = self._compose(t0, status, self.hitl_reason, result)
        if self.ledger is not None and status != "aborted":
            self.ledger.commit(self.spec.run_id, result.get("card_hours", 0.0),
                               note=f"{status} anomalies={len(self.anomalies)}")
        return report

    # ------------------------------------------------------------------ handling
    def _handle(self, d: DiagnosisEvent, handled: set[str]):
        if d.anomaly in handled:
            return
        handled.add(d.anomaly)
        self._emit_diag(d)

        # 回滚过程中后端自动跳过损坏快照 → 恢复过程注记，不另计轮
        if d.anomaly == "checkpoint_corrupt" and self._last_action_kind == "rollback":
            self._tl("info", "回滚跳过损坏快照（后端自动降级），继续恢复", d.ts)
            return

        self.attempts[d.anomaly] = self.attempts.get(d.anomaly, 0) + 1
        attempt = self.attempts[d.anomaly]
        ctx = PlayContext(anomaly=d.anomaly, attempt=attempt, round=self.round + 1,
                          last_good_epoch=max(0, self.last_seen_epoch - 1),
                          batch=getattr(self.job, "batch", None) or
                                self.spec.params.get("batch_size", 128),
                          lr=self.spec.params.get("lr", 0.1),
                          caps=self.job.capabilities())

        if attempt > MAX_ATTEMPTS_PER_ANOMALY or self.round >= self.max_rounds:
            act = self.playbook.escalate_hitl(d, ctx)
            if self.round >= self.max_rounds and attempt <= MAX_ATTEMPTS_PER_ANOMALY:
                act.params["question"] = (f"异常 {d.anomaly}：已达自愈轮数上限"
                                          f"（max_heal_rounds={self.max_rounds}），需人类决策")
            self.actions.append(act)
            self._tl("action", f"HITL 升级：{act.params.get('question', '')}", d.ts)
            self.status = "hitl_pending"
            self.hitl_reason = act.params.get("question", "超过自动处置上限")
            return

        plan = self.playbook.plan(d, ctx)
        # 未知异常：规则层只给「需要会诊」的 HITL —— 若有 LLM 会诊通道，交由诊断医生开方
        if (self.consult is not None and len(plan) == 1
                and plan[0].kind == "hitl"
                and "未知异常" in str(plan[0].params.get("question", ""))):
            try:
                act = self.consult(d, ctx)
            except Exception as exc:
                act = None
                self._tl("error", f"LLM 会诊失败（{exc}），降级为 HITL", d.ts)
            if act is not None:
                plan = [act]
                self._tl("info", f"LLM 会诊处方：{act.kind} {act.params} — {act.rationale}", d.ts)
        self.round += 1
        self._tl("control", f"自愈第 {self.round} 轮 · {d.anomaly} · 尝试 {attempt}", d.ts)
        for act in plan:
            if act.kind == "hitl":
                self.actions.append(act)
                self._tl("action", f"HITL 升级：{act.params.get('question', '')}", d.ts)
                self.status = "hitl_pending"
                self.hitl_reason = act.params.get("question", "需要人类决策")
                return
            self.job.apply(act)
            self.actions.append(act)
            self._last_action_kind = act.kind
            self._tl("action", f"{act.kind} {act.params or ''} — {act.rationale}", d.ts)
        self.engine.reset_anomaly(d.anomaly)
        self.engine.flush_stream()   # 干预后重建观察基线，旧症状不再重复触发
        self._heal_applied = True

    # ------------------------------------------------------------------ budget
    def _budget_watch(self):
        if self.ledger is None:
            return
        used = getattr(self.job, "card_s", 0.0) / 3600.0
        per_epoch = getattr(self.job, "card_s_per_epoch", 20.0)
        remaining = max(0, self.spec.epochs - self._job_epoch())
        projected = used + remaining * per_epoch / 3600.0
        if projected > self.spec.budget_card_hours:
            d = DiagnosisEvent(ts=time.time(), rule_id="R300", anomaly="budget_risk",
                               severity="warning",
                               evidence={"used_h": round(used, 3),
                                         "projected_h": round(projected, 3),
                                         "budget_h": self.spec.budget_card_hours},
                               recommendation="算力预算投影超限，升级 HITL")
            self._handle(d, set())

    # ------------------------------------------------------------------ compose
    def _compose(self, t0: float, status: str, reason: str = "",
                 result: Optional[dict] = None) -> RunReport:
        result = dict(result or {})
        result.update({"heal_rounds": self.round,
                       "anomalies_seen": list(self.anomalies),
                       "attempts": dict(self.attempts),
                       "hitl_reason": reason})
        return RunReport(spec=self.spec, status=status, final=result,
                         wall_time_s=round(time.time() - t0, 3),
                         card_hours_used=result.get("card_hours", 0.0),
                         timeline=self.timeline,
                         diagnoses=[d.__dict__ | {} for d in self.diagnoses],
                         actions=[a.__dict__ | {} for a in self.actions],
                         anomalies=list(self.anomalies), skills=[])
