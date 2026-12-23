"""AutoLab Swarmflow pipeline × 真引擎离线演示（零网络零模型）。

证据链: openjiuwen.agent_teams.workflow 引擎（调度 / 进度 / 预算 / HITL 通道）
真实运行，Agent 输出由 MockBackend fixtures 钉死 —— pipeline.py 的 Swarmflow
编排在引擎上完整跑通；确定性核心（监督器 / 诊断 / 自愈 / 蒸馏）全程真实执行，
模拟后端注入 loss_explosion 事故并自愈。

运行:
    .venv\\Scripts\\python.exe scripts\\run_engine_demo.py
    .venv\\Scripts\\python.exe scripts\\run_engine_demo.py --incidents stream_silence
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # autolab 包可导入

from autolab.swarm.engine_boot import engine_boot  # noqa: E402

run_workflow, MockBackend = engine_boot()
from openjiuwen.agent_teams.workflow.engine.backends.mock import SKIP  # noqa: E402

# 各 Agent 的钉死输出（label → schema 合规值；human 通道同 backend）
FIXTURES = {
    # 首席科学家: ExperimentSpec（SPEC_SCHEMA 合规）
    "chief-scientist": {
        "model": "resnet18",
        "dataset": "cifar10",
        "epochs": 60,
        "target_value": 0.94,
        "budget_card_hours": 2.0,
        "params": {"lr": 0.1, "batch_size": 128},
    },
    # HITL 方案批准（human() 糖衣 → 同一 MockBackend.send_turn）
    "方案批准": {"ok": True, "comment": "批准：预算内，开跑。"},
    # 报告撰写 Agent（REPORT_SCHEMA 合规）
    "report-writer": {
        "summary": "ResNet18/CIFAR-10 达标；训练第 41 分钟 loss 爆炸，"
                   "集群 1 轮自愈（回滚最近完好检查点 + lr×0.1 + 梯度裁剪），"
                   "最终 val_acc 94.4%，卡时 0.25h，台账剩余充足。",
        "key_numbers": ["val_acc 94.4%", "1 轮自愈", "卡时 0.25h"],
    },
    # 技能管家（schema=None → 纯文本）
    "skill-keeper": "已蒸馏 loss_explosion 处置技能并升版；"
                    "下轮同类事故直接复用，免踩坑。",
    # 算法工程师（real 后端才会用到；sim 跳过 —— 钉死以防降级路径走到）
    "algorithm-engineer": "窄域模板生成训练配置 + CPU 干跑自检通过（2 次内）。",
}

PIPELINE = ROOT / "autolab" / "swarm" / "pipeline.py"


async def main(incidents: list[str], llm_down: bool = False) -> None:
    args = {
        "goal": "ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时",
        "backend": "sim",
        "incidents": incidents,
    }
    if llm_down:
        # B4：模拟 LLM 全部失联（每次 agent/human 调用都被跳过 → None）
        backend = MockBackend(responder=lambda *a: SKIP)
        print("[llm-down] 模拟 LLM 失联：所有 agent()/human() 调用均返回 None，"
              "全程走确定性兜底")
    else:
        backend = MockBackend(fixtures=FIXTURES)
    result = await run_workflow(
        str(PIPELINE),
        args=args,
        backend=backend,
        log_sink=print,
    )
    print("\n=== run_workflow 返回 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    if llm_down:
        out = ROOT / "reports" / f"engine_llm_down_{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"args": args, "result": result},
                                  ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        print(f"[llm-down] 报告已落盘 {out}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="AutoLab × Swarmflow 引擎离线演示")
    ap.add_argument("--incidents", nargs="*", default=["loss_explosion"],
                    help="注入事故（如 loss_explosion stream_silence）")
    ap.add_argument("--llm-down", action="store_true",
                    help="B4 降级演示：模拟 LLM 全部失联，验证确定性兜底跑完全程")
    ns = ap.parse_args()
    asyncio.run(main(ns.incidents, ns.llm_down))
