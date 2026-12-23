"""Console v4 对拍：JS 内嵌确定性核心 vs Python 引擎金标准（逐 epoch）。

Usage:
    python verify_console_parity.py <autolab根目录> [--out report.json]

流程：
  1. 生成 cases（10 类事故 × 默认参数 + 多种子 + 多事故组合 + --no-heal + 未知异常
     val_loss_spike + 预算拦截 + 预算投影 HITL）；
  2. Python 引擎逐例实跑（RecordingSim 记录每个 metric 事件）→ 金标准；
  3. node 跑 submission/tools/console_live_cli.js（加载 console_live_engine.js）→ JS 结果；
  4. 逐例比对：status / anomalies / heal_rounds / 诊断序列 / 动作序列 / 逐 epoch loss·acc·lr·
     batch_time·mem / best_val_acc / epochs_done / card_hours；输出最大偏差与通过率。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
JS_ENGINE = os.path.join(HERE, "console_live_engine.js")
JS_CLI = os.path.join(HERE, "console_live_cli.js")

LEARNED = {
    "val_loss_spike": {"kind": "rollback", "params": {"epoch": 19},
                       "skill_id": "skill_val_loss_spike", "version": 4},
}


def build_cases():
    base = {"epochs": 60, "target_value": 0.94, "budget_card_hours": 2.0, "seed": 42}
    cases = []
    for inc in ["loss_nan", "loss_explosion", "loss_plateau", "overfitting", "lr_oscillation",
                "oom", "dataloader_stall", "checkpoint_corruption", "stream_silence", "acc_collapse"]:
        cases.append({"id": f"battery/{inc}", "opts": {**base, "incidents": [inc]}})
    cases.append({"id": "noheal/loss_explosion", "opts": {**base, "incidents": ["loss_explosion"], "noHeal": True}})
    cases.append({"id": "unknown/val_loss_spike(learned)", "opts": {**base, "incidents": ["val_loss_spike"]}})
    for seed in [1, 7, 123, 2026]:
        cases.append({"id": f"seed/{seed}-loss_explosion", "opts": {**base, "seed": seed, "incidents": ["loss_explosion"]}})
    cases.append({"id": "combo/lr_oscillation+oom", "opts": {**base, "incidents": [
        {"type": "lr_oscillation", "at_epoch": 20}, {"type": "oom", "at_epoch": 34}]}})
    cases.append({"id": "combo/overfitting+stream_silence", "opts": {**base, "incidents": [
        {"type": "overfitting", "at_epoch": 22}, {"type": "stream_silence", "at_epoch": 40}]}})
    cases.append({"id": "combo/loss_nan+acc_collapse", "opts": {**base, "incidents": [
        {"type": "loss_nan", "at_epoch": 15}, {"type": "acc_collapse", "at_epoch": 30}]}})
    cases.append({"id": "combo/loss_explosion+dataloader_stall", "opts": {**base, "incidents": [
        {"type": "dataloader_stall", "at_epoch": 10}, {"type": "loss_explosion", "at_epoch": 30}]}})
    cases.append({"id": "short/epochs40-target90-budget0.6", "opts": {
        "epochs": 40, "target_value": 0.90, "budget_card_hours": 0.6, "seed": 42,
        "incidents": ["loss_explosion"]}})
    cases.append({"id": "budget/risk-hitl", "opts": {**base, "budget_card_hours": 0.05, "incidents": []}})
    cases.append({"id": "ledger/aborted", "opts": {**base, "incidents": ["loss_explosion"],
                                                   "ledgerUsed": 69.0, "ledgerTotal": 70.0}})
    return cases


def run_python_case(autolab_root, case):
    if autolab_root not in sys.path:
        sys.path.insert(0, autolab_root)
    from autolab.budget.ledger import CardHourLedger
    from autolab.core.types import ExperimentSpec
    from autolab.healing.supervisor import HealingSupervisor
    from autolab.simulator.train_sim import SimulatedTrainingJob

    class RecordingSim(SimulatedTrainingJob):
        def start(self, spec):
            super().start(spec)
            self.recorded = []

        def poll(self):
            evs = super().poll()
            for ev in evs:
                if ev.kind == "metric":
                    self.recorded.append(ev)
            return evs

    opts = case["opts"]
    spec = ExperimentSpec(
        epochs=int(opts.get("epochs", 60)),
        target_value=float(opts.get("target_value", 0.94)),
        budget_card_hours=float(opts.get("budget_card_hours", 2.0)),
        seed=int(opts.get("seed", 42)),
        incidents=list(opts.get("incidents", [])),
        max_heal_rounds=int(opts.get("max_heal_rounds", 3)),
    )
    job = RecordingSim()
    fd, tmp = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    os.remove(tmp)
    ledger = CardHourLedger(tmp, total_budget=float(opts.get("ledgerTotal", 70.0)))
    ledger.used = float(opts.get("ledgerUsed", 0.0))
    sup = HealingSupervisor(
        spec, job, ledger=ledger,
        max_rounds=0 if opts.get("noHeal") else None,
        skills_dir=os.path.join(autolab_root, "skills"),
    )
    report = sup.run()
    try:
        os.remove(tmp)
    except OSError:
        pass
    per = []
    for ev in getattr(job, "recorded", []):
        if ev.phase == "train":
            per.append({"e": ev.epoch, "phase": "train",
                        "loss": None if (ev.loss is None or math.isnan(ev.loss)) else ev.loss,
                        "lr": ev.lr, "batch_time_ms": ev.batch_time_ms, "mem_mb": ev.mem_mb})
        else:
            per.append({"e": ev.epoch, "phase": "val", "loss": ev.loss, "acc": ev.acc})
    return {
        "id": case["id"],
        "status": report.status,
        "best_val_acc": report.final.get("best_val_acc"),
        "final_val_acc": report.final.get("final_val_acc"),
        "epochs_done": report.final.get("epochs_done"),
        "card_hours": report.final.get("card_hours"),
        "target_met": report.final.get("target_met"),
        "heal_rounds": report.final.get("heal_rounds"),
        "anomalies": report.anomalies,
        "diagnoses": [[d["rule_id"], d["anomaly"], d["severity"]] for d in report.diagnoses],
        "actions": [[a["kind"], a["anomaly"], a["params"]] for a in report.actions],
        "perEpoch": per,
    }


def run_js_cases(cases):
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "cases.json")
        op = os.path.join(td, "out.json")
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(cases, f, ensure_ascii=False)
        proc = subprocess.run(["node", JS_CLI, cp, op], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("node failed: " + proc.stderr[:2000])
        with open(op, encoding="utf-8") as f:
            return json.load(f)["results"]


def diff_num(a, b):
    if a is None or b is None:
        return 0.0 if a == b else float("inf")
    return abs(float(a) - float(b))


def compare(py, js, tol=1e-3):
    issues = []
    if py["status"] != js["status"]:
        issues.append(f"status {py['status']} != {js['status']}")
    if py["anomalies"] != js["anomalies"]:
        issues.append(f"anomalies {py['anomalies']} != {js['anomalies']}")
    if py["heal_rounds"] != js["heal_rounds"]:
        issues.append(f"heal_rounds {py['heal_rounds']} != {js['heal_rounds']}")
    if py.get("epochs_done") != js.get("epochs_done"):
        issues.append(f"epochs_done {py.get('epochs_done')} != {js.get('epochs_done')}")
    if py["diagnoses"] != js["diagnoses"]:
        issues.append(f"diagnoses {py['diagnoses']} != {js['diagnoses']}")
    if len(py["actions"]) != len(js["actions"]) or any(
            (p[0], p[1]) != (j[0], j[1]) for p, j in zip(py["actions"], js["actions"])):
        issues.append(f"actions {[(a[0], a[1]) for a in py['actions']]} != {[(a[0], a[1]) for a in js['actions']]}")
    max_d = {"loss": 0.0, "acc": 0.0, "lr": 0.0, "bt": 0.0, "mem": 0.0, "best": 0.0, "card": 0.0}
    if len(py["perEpoch"]) != len(js["perEpoch"]):
        issues.append(f"perEpoch len {len(py['perEpoch'])} != {len(js['perEpoch'])}")
    else:
        for p, j in zip(py["perEpoch"], js["perEpoch"]):
            if p["e"] != j["e"] or p["phase"] != j["phase"]:
                issues.append(f"event order {p} vs {j}")
                break
            d = diff_num(p.get("loss"), j.get("loss"))
            max_d["loss"] = max(max_d["loss"], d)
            if d > tol:
                issues.append(f"e{p['e']} {p['phase']} loss diff {p.get('loss')} vs {j.get('loss')}")
                break
            if p["phase"] == "val":
                d = diff_num(p.get("acc"), j.get("acc"))
                max_d["acc"] = max(max_d["acc"], d)
                if d > tol:
                    issues.append(f"e{p['e']} val acc diff {p.get('acc')} vs {j.get('acc')}")
                    break
            else:
                for k1, k2, name in (("lr", "lr", "lr"), ("batch_time_ms", "batch_time_ms", "bt"),
                                     ("mem_mb", "mem_mb", "mem")):
                    d = diff_num(p.get(k1), j.get(k2))
                    max_d[name] = max(max_d[name], d)
                    if d > (1e-6 if name == "lr" else 0.11):
                        issues.append(f"e{p['e']} train {name} diff {p.get(k1)} vs {j.get(k2)}")
                        break
    max_d["best"] = diff_num(py.get("best_val_acc"), js.get("best_val_acc"))
    max_d["card"] = diff_num(py.get("card_hours"), js.get("card_hours"))
    if max_d["best"] > 5e-4:
        issues.append(f"best_val_acc {py.get('best_val_acc')} vs {js.get('best_val_acc')}")
    if max_d["card"] > 5e-4:
        issues.append(f"card_hours {py.get('card_hours')} vs {js.get('card_hours')}")
    return issues, max_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="autolab 根目录（含 autolab/ 包）")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "qa", "console_v4_parity.json"))
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    cases = build_cases()
    print(f"cases: {len(cases)}")
    py_results = []
    for c in cases:
        r = run_python_case(root, c)
        py_results.append(r)
        print(f"  py {c['id']}: status={r['status']} best={r['best_val_acc']} "
              f"heal={r['heal_rounds']} events={len(r['perEpoch'])}")
    # JS options: only what the browser core accepts (drop noHeal-only fields? keep)
    js_cases = []
    for c in cases:
        opts = dict(c["opts"])
        opts["learnedActions"] = LEARNED
        js_cases.append({"id": c["id"], "opts": opts})
    js_results = run_js_cases(js_cases)
    rows, all_ok = [], True
    for py, js in zip(py_results, js_results):
        issues, max_d = compare(py, js)
        ok = not issues
        all_ok = all_ok and ok
        rows.append({"id": py["id"], "ok": ok, "issues": issues, "max_diff": max_d,
                     "py": {"status": py["status"], "best_val_acc": py.get("best_val_acc"),
                            "epochs_done": py.get("epochs_done"), "heal_rounds": py["heal_rounds"],
                            "anomalies": py["anomalies"]},
                     "js": {"status": js["status"], "best_val_acc": js.get("best_val_acc"),
                            "epochs_done": js.get("epochs_done"), "heal_rounds": js["heal_rounds"],
                            "anomalies": js["anomalies"]}})
        print(f"  {'OK ' if ok else 'BAD'} {py['id']}: {issues[:2]}")
    out = {"date": "2026-12-23", "cases": len(rows), "all_ok": all_ok,
           "tolerance": {"loss_acc": 1e-3, "best_card": 5e-4},
           "rows": rows}
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nparity: {'ALL OK' if all_ok else 'MISMATCH'}  ({sum(1 for r in rows if r['ok'])}/{len(rows)}) -> {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
