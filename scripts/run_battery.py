"""AutoLab 事故靶场 —— 一键注入 10 类事故，产出量化自愈证据。

用法：
    python scripts/run_battery.py                # 跑全部 10 类
    python scripts/run_battery.py loss_nan oom   # 只跑指定几类

产出：
    reports/battery/<incident>.json   每次注入的完整报告（spec/final/timeline）
    reports/battery/_summary.json     汇总表 + 自愈率
    stdout                            人类可读汇总表

退出码 0 = 自愈率 ≥ 80%（创意材料承诺的门槛）。
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autolab.budget.ledger import CardHourLedger          # noqa: E402
from autolab.core.types import ExperimentSpec              # noqa: E402
from autolab.healing.supervisor import HealingSupervisor   # noqa: E402
from autolab.simulator.incidents import INCIDENT_LIBRARY   # noqa: E402
from autolab.simulator.train_sim import SimulatedTrainingJob  # noqa: E402
from autolab.skills.distiller import SkillDistiller        # noqa: E402

OUT_DIR = os.path.join(ROOT, "reports", "battery")
LEDGER = os.path.join(ROOT, "runs", "ledger.jsonl")
SKILLS = os.path.join(ROOT, "skills")
PROMISE = 0.80  # 创意材料承诺：事故自愈率 ≥ 80%


def run_one(incident: str, ledger: CardHourLedger,
            distiller: SkillDistiller) -> dict:
    spec = ExperimentSpec(
        mode="sim", epochs=60, target_value=0.94, budget_card_hours=2.0,
        max_heal_rounds=3)
    spec.incidents = [{"type": incident}]
    job = SimulatedTrainingJob()
    t0 = time.perf_counter()
    report = HealingSupervisor(spec, job, ledger=ledger).run()
    wall = time.perf_counter() - t0

    row = {
        "incident": incident,
        "label": INCIDENT_LIBRARY[incident]["label"],
        "status": report.status,
        "best_val_acc": report.final.get("best_val_acc"),
        "heal_rounds": report.final.get("heal_rounds"),
        "actions": [(a.get("kind"), a.get("anomaly")) for a in report.actions],
        "anomalies_seen": report.anomalies,
        "card_hours": report.final.get("card_hours"),
        "wall_real_s": round(wall, 2),
        "wall_sim_min": round(report.final.get("wall_sim_s", 0) / 60.0, 1),
    }
    path = os.path.join(OUT_DIR, f"{incident}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"spec": vars(spec), "row": row,
                   "final": report.final, "timeline": report.timeline},
                  f, ensure_ascii=False, indent=2)
    distiller.distill(report)
    return row


def main(argv: list[str]) -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    targets = [a for a in argv if a in INCIDENT_LIBRARY] or list(INCIDENT_LIBRARY)
    ledger = CardHourLedger(LEDGER)
    distiller = SkillDistiller(SKILLS)

    print(f"AutoLab 事故靶场：{len(targets)} 类注入 × ResNet18/CIFAR-10 模拟后端\n")
    rows = []
    for inc in targets:
        row = run_one(inc, ledger, distiller)
        rows.append(row)
        ok = "✅" if row["status"] == "success" else "❌"
        print(f"  {ok} {inc:22s} -> {row['status']:12s} "
              f"轮数={row['heal_rounds']} acc={row['best_val_acc']} "
              f"预算={row['card_hours']}h")

    healed = sum(1 for r in rows if r["status"] == "success")
    rate = healed / len(rows) if rows else 0.0
    total_card = sum(r["card_hours"] or 0 for r in rows)
    print(f"\n自愈率: {healed}/{len(rows)} = {rate:.0%}（承诺 ≥ {PROMISE:.0%}）")
    print(f"消耗算力: {total_card:.3f} h（台账剩余 {ledger.remaining():.3f} h）")

    summary = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": "simulator",
        "incident_count": len(rows),
        "healed": healed,
        "self_heal_rate": round(rate, 4),
        "promise": PROMISE,
        "promise_met": rate >= PROMISE,
        "total_card_hours": round(total_card, 4),
        "ledger_remaining": round(ledger.remaining(), 4),
        "rows": rows,
    }
    with open(os.path.join(OUT_DIR, "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"证据已落盘: reports/battery/_summary.json")
    return 0 if rate >= PROMISE else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
