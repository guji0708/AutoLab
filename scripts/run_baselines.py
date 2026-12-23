"""基线对照 —— 证明 AutoLab 的自愈不是「if-else 重启脚本」。

对 10 类事故各跑一次，比较四种策略（同一模拟后端、同一事故注入、同一预算）：

  1) no_heal        只监控不处置（看见异常，什么都不做）
  2) blind_restart  盲目重启（任何异常 → 从最近好检查点重启，不调参、不区分类型）
  3) rollback_only  只回滚（回滚到最近好检查点，不调参）
  4) autolab        完整策略（规则诊断 + 手册配方：回滚 + 热调参 + 护栏）

用法：
    python scripts/run_baselines.py

产出：
    reports/baselines/baselines_<ts>.json   明细
    reports/baselines/baselines_<ts>.md     对照表
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autolab.budget.ledger import CardHourLedger          # noqa: E402
from autolab.core.types import ExperimentSpec, HealingAction  # noqa: E402
from autolab.healing.playbook import Playbook              # noqa: E402
from autolab.healing.supervisor import HealingSupervisor   # noqa: E402
from autolab.simulator.incidents import INCIDENT_LIBRARY   # noqa: E402
from autolab.simulator.train_sim import SimulatedTrainingJob  # noqa: E402

OUT_DIR = os.path.join(ROOT, "reports", "baselines")


class NoOpPlaybook(Playbook):
    """基线 1：只监控，不处置。"""

    def plan(self, diag, ctx):
        return [HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="noop",
                              params={}, rationale="基线：只监控不处置", round=ctx.round)]


class BlindRestartPlaybook(Playbook):
    """基线 2：任何异常都只重启（不调参、不区分类型）。"""

    def plan(self, diag, ctx):
        return [HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="restart",
                              params={"resume_from": "last_good"},
                              rationale="基线：盲目重启", round=ctx.round)]


class RollbackOnlyPlaybook(Playbook):
    """基线 3：只回滚到最近好检查点，不调参。"""

    def plan(self, diag, ctx):
        return [HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="rollback",
                              params={"epoch": ctx.last_good_epoch},
                              rationale="基线：只回滚不调参", round=ctx.round)]


STRATEGIES = [
    ("no_heal", "只监控不处置", NoOpPlaybook),
    ("blind_restart", "盲目重启", BlindRestartPlaybook),
    ("rollback_only", "只回滚不调参", RollbackOnlyPlaybook),
    ("autolab", "AutoLab 完整策略", None),
]


def run_one(strategy: str, playbook_cls, incident: str, ledger: CardHourLedger) -> dict:
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0, max_heal_rounds=3)
    spec.incidents = [{"type": incident}]
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job, ledger=ledger)
    if playbook_cls is not None:
        sup.playbook = playbook_cls()
    report = sup.run()
    return {
        "strategy": strategy,
        "incident": incident,
        "status": report.status,
        "success": report.status == "success",
        "best_val_acc": report.final.get("best_val_acc"),
        "heal_rounds": report.final.get("heal_rounds"),
        "card_hours": report.final.get("card_hours"),
        "actions": [a.get("kind") for a in report.actions],
    }


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    ledger_path = os.path.join(OUT_DIR, f"_ledger_{ts}.jsonl")
    ledger = CardHourLedger(ledger_path)
    incidents = list(INCIDENT_LIBRARY)

    rows = []
    for key, _label, cls in STRATEGIES:
        for inc in incidents:
            rows.append(run_one(key, cls, inc, ledger))

    # 汇总
    summary = []
    for key, label, _ in STRATEGIES:
        rs = [r for r in rows if r["strategy"] == key]
        ok = sum(1 for r in rs if r["success"])
        accs = [r["best_val_acc"] for r in rs if r["best_val_acc"] is not None]
        card = sum(r["card_hours"] or 0 for r in rs)
        summary.append({
            "strategy": key, "label": label,
            "success": ok, "total": len(rs),
            "success_rate": round(ok / len(rs), 3) if rs else 0.0,
            "mean_best_val_acc": round(sum(accs) / len(accs), 4) if accs else None,
            "total_card_hours": round(card, 3),
            "avg_card_hours": round(card / len(rs), 3) if rs else 0.0,
        })

    out = {"ts": ts, "backend": "simulator", "incidents": incidents,
           "summary": summary, "rows": rows}
    with open(os.path.join(OUT_DIR, f"baselines_{ts}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Markdown 表
    lines = [
        "# 基线对照：AutoLab 自愈 vs 三种朴素策略",
        "",
        f"> 生成时间 {ts} · 模拟后端（确定性，可复现）· 10 类事故 × 4 种策略 · 每类 1 次注入 · "
        f"目标 val_acc≥0.94 · 预算 2.0 卡时 · 最多 3 轮处置",
        "",
        "| 策略 | 成功 / 10 | 成功率 | 平均最佳 val_acc | 平均卡时 | 总卡时 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['label']}（`{s['strategy']}`） | {s['success']} | {s['success_rate']:.0%} | "
            f"{s['mean_best_val_acc']} | {s['avg_card_hours']} h | {s['total_card_hours']} h |")
    lines += ["", "## 逐事故明细", "",
              "| 事故 | " + " | ".join(f"{lbl}" for _, lbl, _ in STRATEGIES) + " |",
              "|:---|" + "|".join([":---:"] * len(STRATEGIES)) + "|"]
    for inc in incidents:
        cells = []
        for key, _lbl, _cls in STRATEGIES:
            r = next(x for x in rows if x["strategy"] == key and x["incident"] == inc)
            cells.append("✅" if r["success"] else "❌")
        lines.append(f"| {inc} | " + " | ".join(cells) + " |")
    lines.append("")
    md_path = os.path.join(OUT_DIR, f"baselines_{ts}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    for s in summary:
        print(f"{s['strategy']:14s} {s['success']:2d}/10  acc={s['mean_best_val_acc']}  "
              f"avg_card={s['avg_card_hours']}h")
    print("->", md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
