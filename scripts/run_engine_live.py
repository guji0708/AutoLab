"""AutoLab Swarmflow pipeline × 真引擎 × 真模型（DeepSeek）演示。

与 run_engine_demo.py 的区别：Agent 输出不再由 fixtures 钉死，而是由
LLMBackend 真实调用 DeepSeek（OpenAI 兼容接口），五个人格提示词从
prompts/*.md 加载。调度 / 预算 / HITL / 重试仍由 openjiuwen 引擎负责；
确定性核心（监督器 / 诊断 / 自愈 / 蒸馏）全程真实执行。

证据：
  - logs/llm_calls.jsonl —— 每次模型调用的 label / phase / token / 延迟 / 响应摘录
  - reports/engine_live_<ts>.json —— 本次流水线返回值快照

运行:
    .venv\\Scripts\\python.exe scripts\\run_engine_live.py
    .venv\\Scripts\\python.exe scripts\\run_engine_live.py --incidents loss_explosion --backend sim
    .venv\\Scripts\\python.exe scripts\\run_engine_live.py --backend real   # torch 环境
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autolab.swarm.llm_backend import LLMBackend, run_workflow  # noqa: E402

PIPELINE = ROOT / "autolab" / "swarm" / "pipeline.py"


async def main(incidents: list[str], goal: str, backend_kind: str) -> None:
    ts = time.strftime("%Y%m%d-%H%M%S")
    transcript = ROOT / "logs" / f"llm_calls_{ts}.jsonl"
    backend = LLMBackend(transcript_path=transcript)
    args = {"goal": goal, "backend": backend_kind, "incidents": incidents,
            "epochs": 60}
    print(f"[live] model={backend.cfg['model']} api_base={backend.cfg['api_base']}")
    print(f"[live] transcript={transcript}")
    t0 = time.time()
    result = await run_workflow(
        str(PIPELINE),
        args=args,
        backend=backend,
        log_sink=print,
    )
    elapsed = round(time.time() - t0, 1)
    out = {
        "ts": ts,
        "elapsed_s": elapsed,
        "model": backend.cfg["model"],
        "transcript": str(transcript),
        "args": args,
        "result": result,
    }
    rp = ROOT / "reports" / f"engine_live_{ts}.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                  encoding="utf-8")
    print(f"\n[live] 流水线耗时 {elapsed}s，报告 {rp}")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(f"[live] llm_calls.jsonl: {transcript}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="AutoLab × Swarmflow × DeepSeek 实跑")
    ap.add_argument("--incidents", nargs="*", default=["loss_explosion"])
    ap.add_argument("--goal", default="ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时")
    ap.add_argument("--backend", default="sim", choices=["sim", "real"])
    ns = ap.parse_args()
    asyncio.run(main(ns.incidents, ns.goal, ns.backend))
