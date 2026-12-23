"""Swarm 集成层测试：离线流水线、Swarmflow 运行时守卫、Agent Skill 导出。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autolab.swarm.pipeline as pipeline  # noqa: E402


GOAL = "ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时"


def test_offline_pipeline_heals_and_exports(tmp_path, monkeypatch):
    """离线模式：注入爆炸事故 → 自愈成功 → 技能卡蒸馏 + Agent Skill 导出。"""
    monkeypatch.setattr(pipeline, "_repo_root", lambda: Path(tmp_path))
    res = pipeline._offline({"goal": GOAL, "incidents": ["loss_explosion"],
                             "epochs": 60})
    assert res["report"].status == "success"
    assert res["report"].final["best_val_acc"] >= 0.94
    assert res["touched"], "应至少蒸馏出一张技能卡"

    skill_md = (tmp_path / "skills" / "hub" / "autolab-heal-loss_explosion"
                / "SKILL.md")
    assert skill_md.exists(), "Agent Skill 应导出到 skills/hub/<name>/SKILL.md"
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---")
    assert "name: autolab-heal-loss_explosion" in text
    assert "## Instructions" in text
    assert "## Provenance" in text

    ledger = tmp_path / "runs" / "ledger.jsonl"
    assert ledger.exists(), "卡时台账应落盘"
    assert "success" in ledger.read_text(encoding="utf-8")


def test_run_requires_swarmflow_runtime(monkeypatch):
    """在线 run() 在没有 Swarmflow 运行时时应给出可读的错误指引。"""
    monkeypatch.setitem(sys.modules, "swarmflow", None)
    with pytest.raises(RuntimeError, match="Swarmflow"):
        asyncio.run(pipeline.run({"goal": GOAL}))


def test_agent_skill_md_render(tmp_path):
    """Agent Skill 渲染：YAML 头 + 步骤 + provenance 链完整。"""
    from autolab.skills.distiller import SkillDistiller

    d = SkillDistiller(str(tmp_path / "cards"))
    card = d._new_card("loss_explosion")
    card["version"] = 2
    card["provenance"] = [
        {"run_id": "run-x1", "status": "success", "heal_rounds": 1,
         "actions": ["rollback", "adjust"], "best_val_acc": 0.9437},
        {"run_id": "run-x2", "status": "success", "heal_rounds": 1,
         "actions": ["rollback", "adjust"], "best_val_acc": 0.9441},
    ]
    card["stats"] = {"observed_runs": 2, "success_rate": 1.0}
    md = d.to_agent_skill_md(card)
    assert "name: autolab-heal-loss_explosion" in md
    assert "1. 按处置手册" in md
    assert "run-x1" in md and "run-x2" in md

    out = d.export_agent_skill(card, str(tmp_path / "hub"))
    p = Path(out)
    assert p.exists()
    assert p.parent.name == "autolab-heal-loss_explosion"
    assert "autolab-heal-loss_explosion" in p.read_text(encoding="utf-8")
