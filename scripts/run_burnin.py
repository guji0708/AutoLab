"""30 分钟稳定性烤机 —— 连续注入 10 类事故，记录每轮自愈是否稳定。

用法：
    python scripts/run_burnin.py --minutes 30

产出：
    reports/burnin/burnin_<ts>.json   逐轮记录 + 汇总
    reports/burnin/burnin_<ts>.md     一页可读记录（给评审看）
    stdout                            每轮一行进度

说明：
- 默认隔离写：台账写 runs/ledger_burnin.jsonl，不覆盖 runs/ledger.jsonl 演示台账；
- 不调用 SkillDistiller，避免改动 skills/ 下的技能卡证据；
- 不覆盖 reports/battery/ 下的原始证据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autolab.budget.ledger import CardHourLedger          # noqa: E402
from autolab.core.types import ExperimentSpec             # noqa: E402
from autolab.healing.supervisor import HealingSupervisor  # noqa: E402
from autolab.simulator.incidents import INCIDENT_LIBRARY  # noqa: E402
from autolab.simulator.train_sim import SimulatedTrainingJob  # noqa: E402

OUT_DIR = os.path.join(ROOT, "reports", "burnin")
# 每轮用独立台账：10 类事故是 10 个独立作业，各自带 2 卡时预算；
# 若共用一份 70h 总账，烤机会先撞预算护栏而不是在测稳定性。
LEDGER = os.path.join(OUT_DIR, "_ledger_cycle.jsonl")


def run_one(incident: str, ledger: CardHourLedger) -> dict:
    spec = ExperimentSpec(
        mode="sim", epochs=60, target_value=0.94, budget_card_hours=2.0,
        max_heal_rounds=3)
    spec.incidents = [{"type": incident}]
    job = SimulatedTrainingJob()
    t0 = time.perf_counter()
    report = HealingSupervisor(spec, job, ledger=ledger).run()
    wall = time.perf_counter() - t0
    return {
        "incident": incident,
        "status": report.status,
        "heal_rounds": report.final.get("heal_rounds"),
        "best_val_acc": report.final.get("best_val_acc"),
        "wall_real_s": round(wall, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=0.0,
                    help="每轮之间额外等待秒数（默认 0，压满负载）")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    incidents = list(INCIDENT_LIBRARY)

    started = time.time()
    deadline = started + args.minutes * 60.0
    cycles: list[dict] = []
    total_runs = 0
    total_ok = 0
    total_errors = 0
    cycle_no = 0

    print(f"AutoLab 稳定性烤机：{args.minutes:g} 分钟 · "
          f"每轮 {len(incidents)} 类事故 · 开始 {time.strftime('%H:%M:%S')}")

    while time.time() < deadline:
        cycle_no += 1
        c0 = time.time()
        rows = []
        cycle_ok = 0
        if os.path.exists(LEDGER):
            os.remove(LEDGER)
        ledger = CardHourLedger(LEDGER)
        for inc in incidents:
            try:
                r = run_one(inc, ledger)
            except Exception as e:  # 烤机要记录异常而不是中断
                total_errors += 1
                rows.append({"incident": inc, "status": "error",
                             "error": f"{type(e).__name__}: {e}"})
                continue
            if r["status"] == "success":
                cycle_ok += 1
                total_ok += 1
            total_runs += 1
            rows.append(r)
        cycles.append({
            "cycle": cycle_no,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_s": round(time.time() - c0, 2),
            "t_elapsed_min": round((time.time() - started) / 60.0, 2),
            "ok": cycle_ok,
            "total": len(incidents),
            "card_hours": round(sum(e["actual"] for e in ledger.entries()), 3),
            # 只保留失败明细，成功轮次只记计数，避免 30 分钟烤机写出百万行
            "failures": [r for r in rows if r.get("status") != "success"],
        })
        elapsed = time.time() - started
        print(f"  轮次 {cycle_no:02d} | {cycle_ok}/{len(incidents)} 成功 | "
              f"本轮 {cycles[-1]['wall_s']:.1f}s | 累计 {elapsed/60:.1f} min")
        if args.interval:
            time.sleep(args.interval)

    ended = time.time()
    summary = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
        "ended": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ended)),
        "duration_min": round((ended - started) / 60.0, 2),
        "cycles": len(cycles),
        "runs": total_runs,
        "success": total_ok,
        "errors": total_errors,
        "success_rate": round(total_ok / total_runs, 4) if total_runs else 0.0,
        "card_hours": round(sum(c["card_hours"] for c in cycles) / len(cycles), 3)
        if cycles else 0.0,
        "card_hours_note": "单轮 10 个作业的模拟卡时均值",
        "incident_types": len(incidents),
        "avg_cycle_s": round(sum(c["wall_s"] for c in cycles) / len(cycles), 2)
        if cycles else 0.0,
    }

    json_path = os.path.join(OUT_DIR, f"burnin_{stamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "cycles": cycles},
                  f, ensure_ascii=False, indent=2)

    md_path = os.path.join(OUT_DIR, f"burnin_{stamp}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# AutoLab 稳定性烤机记录\n\n")
        f.write(f"- 时间：{summary['started']} → {summary['ended']}"
                f"（{summary['duration_min']} 分钟）\n")
        f.write(f"- 轮次：{summary['cycles']} 轮 × {summary['incident_types']} 类事故"
                f" = {summary['runs']} 次注入\n")
        f.write(f"- 自愈成功：{summary['success']}/{summary['runs']}"
                f"（{summary['success_rate']:.2%}）\n")
        f.write(f"- 异常中断：{summary['errors']} 次\n")
        f.write(f"- 平均每轮耗时：{summary['avg_cycle_s']} 秒\n")
        f.write(f"- 单轮平均模拟卡时：{summary['card_hours']} h"
                f"（10 个独立作业各带 2h 预算，每轮独立台账）\n\n")
        f.write("## 分段稳定性（每 5 分钟）\n\n")
        f.write("| 时间段 | 轮次 | 注入次数 | 成功 | 成功率 |\n")
        f.write("|:--|--:|--:|--:|--:|\n")
        buckets: dict[int, dict] = {}
        for c in cycles:
            b = int(c.get("t_elapsed_min", 0) // 5)
            cur = buckets.setdefault(b, {"cycles": 0, "runs": 0, "ok": 0})
            cur["cycles"] += 1
            cur["runs"] += c["total"]
            cur["ok"] += c["ok"]
        for b in sorted(buckets):
            cur = buckets[b]
            rate = cur["ok"] / cur["runs"] if cur["runs"] else 0.0
            f.write(f"| 第 {b * 5}–{b * 5 + 5} 分钟 | {cur['cycles']} |"
                    f" {cur['runs']} | {cur['ok']} | {rate:.2%} |\n")
        fails = [(c["cycle"], x) for c in cycles for x in c.get("failures", [])]
        f.write(f"\n失败明细：{len(fails)} 条")
        for cyc, x in fails[:20]:
            f.write(f"\n- 第 {cyc} 轮 {x.get('incident')} → {x.get('status')}"
                    f" {x.get('error', '')}")
        f.write("\n")

    print(f"\n完成：{summary['cycles']} 轮 / {summary['runs']} 次注入 / "
          f"成功率 {summary['success_rate']:.2%} / 异常 {summary['errors']}")
    print(f"证据：{json_path}")
    print(f"记录：{md_path}")
    return 0 if summary["success_rate"] >= 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
