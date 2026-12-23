"""AutoLab 一键演示 —— 模拟模式全闭环（零卡时，任何机器可复现）。

用法：
    python scripts/run_sim_demo.py                          # 干净实验
    python scripts/run_sim_demo.py --incidents loss_explosion
    python scripts/run_sim_demo.py --incidents loss_nan,stream_silence --live
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from autolab.budget import CardHourLedger                      # noqa: E402
from autolab.core.types import ExperimentSpec                  # noqa: E402
from autolab.healing import HealingSupervisor                  # noqa: E402
from autolab.simulator import SimulatedTrainingJob             # noqa: E402
from autolab.skills import SkillDistiller                      # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def on_event(e: dict, live: bool):
    if not live:
        return
    t = e.get("kind") or e.get("t", "")
    ts = e.get("ts", "")
    if t == "metric":
        print(f"  [{ts}] e{e.get('epoch', -1):>2} {e.get('msg', '')}")
    elif t == "diag":
        print(f"  \033[33m[{ts}] 诊断 {e.get('msg', '')}\033[0m")
    elif t == "action":
        print(f"  \033[36m[{ts}] 处置 {e.get('msg', '')}\033[0m")
    elif t == "error":
        print(f"  \033[31m[{ts}] 事故 {e.get('msg', '')}\033[0m")
    elif t == "control":
        print(f"  \033[32m[{ts}] {e.get('msg', '')}\033[0m")


def main():
    ap = argparse.ArgumentParser(description="AutoLab 模拟模式演示")
    ap.add_argument("--incidents", default="loss_explosion",
                    help="逗号分隔的事故列表，见 INCIDENT_LIBRARY；空串=干净实验")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--target", type=float, default=0.94)
    ap.add_argument("--budget", type=float, default=2.0, help="单次实验卡时预算")
    ap.add_argument("--rounds", type=int, default=5, help="最大自愈轮数")
    ap.add_argument("--live", action="store_true", help="实时渲染指标流（含节拍）")
    ap.add_argument("--save-report", default="", help="报告 JSON 输出路径")
    args = ap.parse_args()

    incidents = [s.strip() for s in args.incidents.split(",") if s.strip()]
    spec = ExperimentSpec(run_id=f"demo-{time.strftime('%H%M%S')}",
                          epochs=args.epochs, target_value=args.target,
                          budget_card_hours=args.budget,
                          max_heal_rounds=args.rounds, incidents=incidents)

    ledger = CardHourLedger(os.path.join(ROOT, "runs", "ledger.jsonl"))
    print(f"AutoLab 演示 · 目标 val_acc≥{args.target} · 注入事故："
          f"{incidents or '无'} · 卡时预算 {args.budget}h")
    job = SimulatedTrainingJob(live=args.live)
    sup = HealingSupervisor(spec, job, ledger=ledger,
                            on_event=lambda e: on_event(e, args.live))
    t0 = time.time()
    report = sup.run()
    wall = time.time() - t0

    print("-" * 72)
    print(f"结局       : {report.status}")
    print(f"最佳 val_acc: {report.final.get('best_val_acc')} "
          f"(共 {report.final.get('epochs_done')} epoch)")
    print(f"目标达成   : {report.final.get('target_met')}")
    print(f"遭遇异常   : {report.anomalies}")
    print(f"自愈轮数   : {report.final.get('heal_rounds')} / 上限 {args.rounds}")
    print(f"处置动作   : {[(a.get('kind'), a.get('anomaly')) for a in report.actions]}")
    print(f"实验卡时   : {report.final.get('card_hours')} h（台账剩余 {ledger.remaining():.3f} h）")
    sim_min = report.final.get("wall_sim_s", 0) / 60.0
    print(f"实验时间轴 : {sim_min:.0f} min（模拟）/ 真实耗时 {wall:.1f}s")

    distiller = SkillDistiller(os.path.join(ROOT, "skills"))
    touched = distiller.distill(report)
    for c in touched:
        print(f"技能卡     : {c['name']} v{c['version']} "
              f"observed={c['stats']['observed_runs']} "
              f"success={c['stats']['success_rate']}")

    if args.save_report:
        payload = {"spec": vars(report.spec), "status": report.status,
                   "final": report.final, "timeline": report.timeline}
        with open(args.save_report, "w", encoding="utf-8") as f:
            json.dump(payload, ensure_ascii=False, indent=2)
        print(f"报告已保存 : {args.save_report}")
    return 0 if report.status in ("success", "hitl_pending") else 1


if __name__ == "__main__":
    sys.exit(main())
