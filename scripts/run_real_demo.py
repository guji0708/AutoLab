"""AutoLab 真实后端一键演示 —— 在昇腾 NPU（或 CUDA / CPU）上跑完整自愈闭环。

用法：
    python scripts/run_real_demo.py --probe          # 只做环境自检（零消耗）
    python scripts/run_real_demo.py                  # 训练 + 监控 + 自愈（真算力）
    python scripts/run_real_demo.py --epochs 3 --no-heal   # 快速联通性验证（少预算）

说明：
    * 后端自动选择：torch_npu → cuda → cpu（打印实际设备，不冒充）；
    * --inject TYPE:EPOCH 在真实训练里做故障注入（混沌工程）：到点放大学习率，
      让 loss 真实爆炸，诊断规则看到的就是真实 loss 曲线，处置也在真机执行；
    * 真实事故（NaN / OOM / 静默）同样由诊断规则识别，规则与模拟器完全相同；
    * 预算按 NPU 墙钟累计，CPU / CUDA 调试不计费；
    * 报告落盘 reports/real_<ts>.json，台账落盘 runs/ledger.jsonl。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from autolab.budget.ledger import CardHourLedger            # noqa: E402
from autolab.core.types import ExperimentSpec               # noqa: E402
from autolab.healing.supervisor import HealingSupervisor    # noqa: E402
from autolab.skills.distiller import SkillDistiller         # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
LEDGER = os.path.join(ROOT, "runs", "ledger.jsonl")
SKILLS = os.path.join(ROOT, "skills")


def probe() -> int:
    from autolab.real.npu_probe import main as probe_main
    return probe_main()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="AutoLab 真实后端演示")
    ap.add_argument("--epochs", type=int, default=8, help="训练轮数（默认 8，控制预算）")
    ap.add_argument("--target", type=float, default=0.94, help="目标 val_acc")
    ap.add_argument("--budget", type=float, default=2.0, help="本次实验算力预算")
    ap.add_argument("--rounds", type=int, default=3, help="最大自愈轮数")
    ap.add_argument("--probe", action="store_true", help="仅环境自检")
    ap.add_argument("--no-heal", action="store_true", help="关闭自愈（对照实验用）")
    ap.add_argument("--lr", type=float, default=None, help="初始学习率（默认 0.1）")
    ap.add_argument("--no-amp", action="store_true", help="关闭混合精度（NPU 排障用）")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader num_workers")
    ap.add_argument("--inject", action="append", default=[], metavar="TYPE:EPOCH",
                    help="真机故障注入（混沌工程），如 loss_explosion:2，可多次")
    args = ap.parse_args(argv)

    if args.probe:
        return probe()

    os.makedirs(REPORTS, exist_ok=True)
    incidents = []
    for s in args.inject:
        t, _, e = s.partition(":")
        incidents.append({"type": t.strip(), "at_epoch": int(e) if e else 0})
    params = dict(ExperimentSpec().params)
    if args.lr is not None:
        params["lr"] = args.lr
    if args.no_amp:
        params["amp"] = False
    if args.workers is not None:
        params["num_workers"] = args.workers
    spec = ExperimentSpec(
        mode="real", epochs=args.epochs, target_value=args.target,
        budget_card_hours=args.budget, max_heal_rounds=0 if args.no_heal else args.rounds,
        incidents=incidents, params=params,
    )

    try:
        import torch  # noqa: F401
    except ImportError:
        print("[错误] 未安装 PyTorch，真实后端无法启动。")
        print("        CPU / CUDA ：pip install torch torchvision")
        print("        昇腾 NPU   ：pip install torch-npu（需先装 CANN 与匹配的 torch）")
        print("        想先看闭环效果：python scripts/run_battery.py（模拟后端，零依赖）")
        return 2

    try:
        from autolab.real.train import RealTrainingJob
        job = RealTrainingJob()
    except Exception as exc:                       # 缺 torch / torch_npu
        print(f"[错误] 真实后端不可用：{exc}")
        return 2

    ledger = CardHourLedger(LEDGER)
    distiller = SkillDistiller(SKILLS)
    be = job.backend() if callable(getattr(job, "backend", None)) else getattr(job, "backend", "?")
    print(f"设备后端 : {'自动探测（torch_npu → cuda → cpu，实际设备见 [info] 设备=…）' if be == 'real' else be}")
    print(f"实验     : {spec.model}/{spec.dataset} · epochs={spec.epochs} · "
          f"目标 {spec.target_metric}≥{spec.target_value} · 预算 {spec.budget_card_hours}h")
    if incidents:
        print("注入     : " + "、".join(f"{i['type']}@{i['at_epoch']}" for i in incidents))
    if not args.no_heal:
        print(f"自愈     : 开启（最多 {spec.max_heal_rounds} 轮，规则层 + 手册）")
    print("-" * 72)

    def on_event(ev) -> None:
        # 监督器回调的是紧凑 dict（t/ts/msg），不是 MetricEvent 对象
        if isinstance(ev, dict):
            kind, msg, ts = ev.get("t", ""), ev.get("msg", ""), ev.get("ts", "")
        else:
            kind, msg, ts = getattr(ev, "kind", ""), getattr(ev, "message", ""), ""
        if kind == "metric":
            print(f"  [{ts}] {msg}")
        elif kind in ("diag", "action", "control", "error", "info"):
            print(f"  [{kind}] {msg}")

    t0 = time.perf_counter()
    report = HealingSupervisor(spec, job, ledger=ledger, on_event=on_event).run()
    wall = time.perf_counter() - t0

    out = os.path.join(REPORTS, f"real_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"spec": vars(spec), "final": report.final,
                   "timeline": report.timeline,
                   "diagnoses": report.diagnoses, "actions": report.actions},
                  fh, ensure_ascii=False, indent=2)
    distiller.distill(report)

    fin = report.final
    print("-" * 72)
    print(f"结局       : {report.status}")
    print(f"最佳 val_acc: {fin.get('best_val_acc')}")
    print(f"目标达成   : {fin.get('target_met')}")
    print(f"自愈轮数   : {fin.get('heal_rounds')}")
    print(f"消耗算力   : {fin.get('card_hours')} h（台账剩余 {ledger.remaining():.3f} h）")
    print(f"真实耗时   : {wall:.1f} s")
    print(f"报告       : {os.path.relpath(out, ROOT)}")
    return 0 if report.status == "success" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))