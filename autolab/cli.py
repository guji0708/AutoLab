"""AutoLab 命令行入口 —— 一条命令把「用户指令」变成自愈闭环。

不依赖 jiuwenswarm / LLM 也能用（确定性核心全程本地执行）；要五 Agent 真模型
编排请用 scripts/run_engine_live.py。

用法：
    python -m autolab adapters                       列出已注册的训练后端
    python -m autolab run --goal "把 ResNet18 在 CIFAR-10 上训到 94%，预算 2 卡时"
    python -m autolab run --backend real --goal "ResNet18 在 CIFAR-10 上训到 75%" --inject lr_spike:1
    python -m autolab run --adapter examples/digits_mlp_adapter.py \
        --goal "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时" --inject lr_spike:4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_TAG = {"diag": "诊断", "action": "处置", "control": "控制", "error": "事故",
        "info": "信息", "epoch_end": "epoch"}


def _parse_injects(items) -> list[dict]:
    out = []
    for raw in (items or []):
        s = str(raw).strip()
        if not s:
            continue
        parts = s.split(":")
        d: dict = {"type": parts[0].strip()}
        if len(parts) > 1 and parts[1].strip():
            try:
                d["at_epoch"] = int(parts[1])
            except ValueError:
                raise SystemExit(f"--inject 格式应为 TYPE:EPOCH[:k=v]，收到 {raw!r}")
        for kv in parts[2:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
        out.append(d)
    return out


def _load_adapters(paths, quiet: bool = False) -> None:
    from autolab.adapters import load_adapter_file
    for p in (paths or []):
        added = load_adapter_file(p)
        if not quiet and added:
            print(f"[autolab] 已加载适配器 {p} → {', '.join(added)}")


def _print_summary(report, ledger, elapsed: float) -> None:
    f = report.final
    print("-" * 64)
    print(f"结局       : {report.status}")
    print(f"最佳指标   : {f.get('best_val_acc')}（目标 ≥ {report.spec.target_value}）"
          f" · 共 {f.get('epochs_done')} epoch")
    print(f"自愈轮数   : {f.get('heal_rounds')} · 异常 {report.anomalies or '无'}")
    if report.actions:
        print("处置动作   : " + "；".join(
            f"{a.get('kind')} {a.get('params') or ''} [{a.get('anomaly')}]"
            for a in report.actions))
    card = f"卡时 {f.get('card_hours', 0.0):.4f}h"
    if ledger is not None:
        card += f"（台账剩余 {ledger.remaining():.2f}h）"
    print(f"资源       : {card} · 耗时 {elapsed:.1f}s")
    if f.get("hitl_reason"):
        print(f"升级原因   : {f.get('hitl_reason')}")


def cmd_adapters(ns) -> int:
    _load_adapters(ns.adapter, ns.quiet)
    from autolab.adapters import list_jobs
    print(f"{'KIND':<13}{'自动选用':<9}{'models':<22}{'datasets':<22}说明")
    print("-" * 110)
    for j in list_jobs():
        print(f"{j['kind']:<13}{'是' if j['auto'] else '否':<9}"
              f"{','.join(j['models']):<22}{','.join(j['datasets']):<22}{j['label']}")
        print(f"{'':<13}{j['source']} — {j['description']}")
    return 0


def cmd_run(ns) -> int:
    from autolab.adapters import (UnsupportedSpec, check_spec, create_job,
                                  get_adapter, pick_backend, resolve_fields)
    from autolab.budget.ledger import CardHourLedger
    from autolab.core.goal import parse_goal
    from autolab.core.types import ExperimentSpec
    from autolab.healing.supervisor import HealingSupervisor

    _load_adapters(ns.adapter, ns.quiet)
    goal = ns.goal or "把 ResNet18 在 CIFAR-10 上训到 94%，预算 2 卡时"
    fields = parse_goal(goal, {
        "model": ns.model, "dataset": ns.dataset, "target": ns.target,
        "budget": ns.budget, "epochs": ns.epochs, "lr": ns.lr,
        "batch_size": ns.batch_size,
    })
    backend = pick_backend(fields, ns.backend)
    try:
        ad = get_adapter(backend)
    except UnsupportedSpec as exc:
        print(f"[autolab] ✗ {exc}", file=sys.stderr)
        return 2

    resolved = resolve_fields(backend, fields)
    params = dict(ExperimentSpec().params)
    params.update(resolved.pop("params", {}) or {})
    incidents = _parse_injects(ns.inject) + [{"type": s.strip()} for s in (ns.incidents or [])]

    spec = ExperimentSpec(
        mode=backend,
        model=str(resolved.get("model", "resnet18")),
        dataset=str(resolved.get("dataset", "cifar10")),
        epochs=int(resolved.get("epochs", 60)),
        target_value=float(resolved.get("target_value", 0.94)),
        budget_card_hours=float(resolved.get("budget_card_hours", 2.0)),
        seed=ns.seed,
        max_heal_rounds=0 if ns.no_heal else ns.rounds,
        incidents=incidents,
        params=params,
        note=goal,
    )
    ok, why = check_spec(spec)
    if not ok:
        print(f"[autolab] ✗ {why}", file=sys.stderr)
        return 2

    if not ns.quiet:
        print(f"[autolab] 目标 : {goal}")
        print(f"[autolab] 后端 : {backend} — {ad.label}")
        print(f"[autolab] 规格 : model={spec.model} dataset={spec.dataset} "
              f"epochs={spec.epochs} target={spec.target_metric}≥{spec.target_value} "
              f"预算={spec.budget_card_hours}h params={spec.params}")
        if incidents:
            print(f"[autolab] 注入 : {incidents}")
        if ns.no_heal:
            print("[autolab] 注意 : 已关闭自愈（对照模式，max_heal_rounds=0）")

    ledger = CardHourLedger(ns.ledger) if ns.ledger else None

    def on_ev(e: dict):
        k = e.get("kind") or e.get("t", "")
        if k == "metric":
            if ns.verbose:
                print(f"  {e.get('ts', '')} e{e.get('epoch', -1)} {e.get('msg', '')}")
            return
        if ns.quiet and k not in ("diag", "action", "error"):
            return
        print(f"  {e.get('ts', '')} [{_TAG.get(k, k)}] {e.get('msg', '')}")

    job = create_job(spec)
    skills_dir = ns.skills_dir or str(_ROOT / "skills")
    sup = HealingSupervisor(spec, job, ledger=ledger, on_event=on_ev,
                            max_rounds=spec.max_heal_rounds, skills_dir=skills_dir)
    t0 = time.time()
    report = sup.run()
    elapsed = time.time() - t0
    if not ns.quiet:
        print()
    _print_summary(report, ledger, elapsed)

    touched = []
    if not ns.no_distill:
        try:
            from autolab.skills.distiller import SkillDistiller
            distiller = SkillDistiller(skills_dir)
            touched = distiller.distill(report)
            if not ns.quiet:
                for c in touched:
                    st = c.get("stats", {})
                    print(f"技能卡     : {c.get('name')} → v{c.get('version')} "
                          f"（实战 {st.get('observed_runs', '?')} 次）")
                if touched:
                    distiller.export_agent_skill(touched[0], os.path.join(skills_dir, "hub"))
        except Exception as exc:                 # 蒸馏失败不影响实验结论
            print(f"[autolab] 技能蒸馏跳过：{exc}", file=sys.stderr)

    if ns.save_report:
        payload = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "goal": goal,
            "backend": backend,
            "spec": report.spec.to_dict(),
            "status": report.status,
            "final": report.final,
            "anomalies": report.anomalies,
            "actions": report.actions,
            "diagnoses": report.diagnoses,
            "timeline": report.timeline,
            "skills_touched": [c.get("name") for c in touched],
            "elapsed_s": round(elapsed, 2),
        }
        p = Path(ns.save_report)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
        print(f"报告已保存 : {p}")

    return 0 if report.status == "success" else (3 if report.status == "hitl_pending" else 1)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="autolab", description="AutoLab — 会自我进化的 AI 研究员集群（自愈引擎 CLI）")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--adapter", action="append", default=[],
                       help="加载适配器插件文件（可重复），如 examples/digits_mlp_adapter.py")
        p.add_argument("--quiet", action="store_true")

    p_ad = sub.add_parser("adapters", help="列出已注册的训练后端（适配器）")
    common(p_ad)
    p_ad.set_defaults(func=cmd_adapters)

    p_run = sub.add_parser("run", help="下达一条目标 → 解析规格 → 能力校验 → 自愈闭环 → 报告")
    common(p_run)
    p_run.add_argument("--goal", default="", help="一句自然语言目标（中文/英文均可）")
    p_run.add_argument("--backend", default="", help="适配器 kind（默认按目标推断，兜底 sim）")
    p_run.add_argument("--model", default=None, help="覆盖模型名")
    p_run.add_argument("--dataset", default=None, help="覆盖数据集名")
    p_run.add_argument("--target", type=float, default=None, help="目标指标值（如 0.94）")
    p_run.add_argument("--budget", type=float, default=None, help="卡时预算（小时）")
    p_run.add_argument("--epochs", type=int, default=None)
    p_run.add_argument("--lr", type=float, default=None)
    p_run.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--inject", action="append", default=[],
                       metavar="TYPE:EPOCH[:k=v]", help="事故注入（可重复）")
    p_run.add_argument("--incidents", nargs="*", default=[],
                       help="sim 靶场事故名简写（loss_explosion 等）")
    p_run.add_argument("--rounds", type=int, default=3, help="最大自愈轮数")
    p_run.add_argument("--no-heal", dest="no_heal", action="store_true",
                       help="关闭自愈（对照实验）")
    p_run.add_argument("--ledger", default=str(_ROOT / "runs" / "ledger.jsonl"),
                       help="卡时台账路径（空串=不记账）")
    p_run.add_argument("--skills-dir", dest="skills_dir", default="",
                       help="技能库目录（默认 <repo>/skills）")
    p_run.add_argument("--no-distill", dest="no_distill", action="store_true")
    p_run.add_argument("--save-report", dest="save_report", default="")
    p_run.add_argument("--verbose", action="store_true", help="打印完整指标流")
    p_run.set_defaults(func=cmd_run)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    ns = ap.parse_args(argv)
    if not getattr(ns, "func", None):
        ap.print_help()
        return 0
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
