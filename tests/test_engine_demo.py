"""真引擎离线演示的回归测试（openjiuwen Swarmflow 引擎 × AutoLab pipeline）。

若 venv 中缺 openjiuwen（CI / 无网机器），整组测试自动跳过 ——
核心闭环逻辑已由 test_supervisor.py 覆盖；这里锁的是「引擎形态」不被破坏。
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("openjiuwen")
pytest.importorskip("pydantic")
pytest.importorskip("aiofiles")

from autolab.swarm.engine_boot import engine_boot  # noqa: E402

run_workflow, MockBackend = engine_boot()

PIPELINE = ROOT / "autolab" / "swarm" / "pipeline.py"

FIXTURES = {
    "chief-scientist": {
        "model": "resnet18", "dataset": "cifar10", "epochs": 50,
        "target_value": 0.94, "budget_card_hours": 2.0,
        "params": {"lr": 0.1, "batch_size": 128},
    },
    "方案批准": {"ok": True, "comment": "批准"},
    "report-writer": {"summary": "达标并自愈", "key_numbers": ["1"]},
    "skill-keeper": "技能已蒸馏",
}

# 事故提前注入（默认 at_epoch 为 12-40，50 epoch 内留足自愈+收敛余量）
INCIDENTS = {
    "loss_explosion": [{"type": "loss_explosion", "at_epoch": 10}],
    "stream_silence": [{"type": "stream_silence", "at_epoch": 8}],
}


def _run(incidents, tmp_path, monkeypatch):
    # 隔离台账与技能库，避免污染正式 runs/
    import autolab.swarm.pipeline as pl
    monkeypatch.setattr(pl, "_repo_root", lambda: Path(tmp_path))
    args = {"goal": "ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时",
            "backend": "sim", "incidents": incidents, "epochs": 50}
    return asyncio.run(run_workflow(
        str(PIPELINE), args=args,
        backend=MockBackend(fixtures=FIXTURES)))


@pytest.mark.parametrize("incident", ["loss_explosion", "stream_silence"])
def test_engine_pipeline_selfheals(incident, tmp_path, monkeypatch):
    result = _run(INCIDENTS[incident], tmp_path, monkeypatch)
    assert result["status"] == "success"
    assert result["best_val_acc"] >= 0.94
    assert result["heal_rounds"] >= 1


def test_engine_pipeline_hitl_reject(tmp_path, monkeypatch):
    FIXTURES["方案批准"] = {"ok": False, "comment": "否决：换个方案"}
    try:
        result = _run([], tmp_path, monkeypatch)
        assert result["status"] == "aborted"
        assert "否决" in result["reason"]
    finally:
        FIXTURES["方案批准"] = {"ok": True, "comment": "批准"}
