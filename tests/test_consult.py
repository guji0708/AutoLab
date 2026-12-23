"""B2：未知异常 LLM 会诊 → 自愈 → 技能卡沉淀 → 下次免 LLM 复用。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autolab.swarm.pipeline as pipeline  # noqa: E402
from autolab.core.types import DiagnosisEvent, ExperimentSpec, HealingAction  # noqa: E402
from autolab.healing.playbook import Playbook, PlayContext  # noqa: E402
from autolab.healing.supervisor import HealingSupervisor  # noqa: E402
from autolab.simulator.train_sim import SimulatedTrainingJob  # noqa: E402


def _spec(incident="val_loss_spike"):
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0)
    spec.incidents = [{"type": incident, "at_epoch": 20}]
    return spec


def test_unknown_anomaly_without_consult_goes_hitl():
    """没有会诊通道：未知异常按边界升级 HITL，不瞎猜。"""
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(_spec(), job)
    report = sup.run()
    assert report.status == "hitl_pending"
    assert "val_loss_spike" in report.anomalies
    assert report.diagnoses[-1]["rule_id"] == "R110"
    assert report.actions[-1]["kind"] == "hitl"


def test_unknown_anomaly_consult_heals():
    """有会诊通道：诊断医生开方 → 处置生效 → 达标收工。"""
    calls = []

    def consult(diag: DiagnosisEvent, ctx: PlayContext):
        calls.append(diag.anomaly)
        return HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="adjust",
                             params={"lr_factor": 0.5},
                             rationale="[LLM 会诊] val_loss 单点跃升且 train_loss 正常，"
                                       "先降 lr 稳住验证损失", round=ctx.round)

    job = SimulatedTrainingJob()
    sup = HealingSupervisor(_spec(), job, consult=consult,
                            skills_dir=None)
    report = sup.run()
    assert calls == ["val_loss_spike"]
    assert report.status == "success"
    assert report.final["best_val_acc"] >= 0.94
    assert any(a.get("rationale", "").startswith("[LLM 会诊]") for a in report.actions)
    assert any("LLM 会诊处方" in t["msg"] for t in report.timeline)


def test_consult_failure_degrades_to_hitl():
    """会诊通道异常：降级 HITL，不中断实验。"""
    def boom(diag, ctx):
        raise RuntimeError("llm timeout")

    job = SimulatedTrainingJob()
    sup = HealingSupervisor(_spec(), job, consult=boom)
    report = sup.run()
    assert report.status == "hitl_pending"
    assert any("LLM 会诊失败" in t["msg"] for t in report.timeline)


def test_learned_action_reused_without_llm(tmp_path):
    """会诊处方固化进技能卡 → 第二次同异常免 LLM 直接复用。"""
    from autolab.skills.distiller import SkillDistiller

    skills = tmp_path / "skills"
    calls = []

    def consult(diag, ctx):
        calls.append(diag.anomaly)
        return HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind="adjust",
                             params={"lr_factor": 0.5},
                             rationale="[LLM 会诊] 降 lr 稳住验证损失", round=ctx.round)

    rep1 = HealingSupervisor(_spec(), SimulatedTrainingJob(), consult=consult,
                             skills_dir=str(skills)).run()
    assert rep1.status == "success" and calls == ["val_loss_spike"]

    distiller = SkillDistiller(str(skills))
    touched = distiller.distill(rep1)
    act = next(a for a in rep1.actions
               if str(a.get("rationale", "")).startswith("[LLM 会诊]"))
    card = distiller.record_learned_action(touched[0], act["kind"], act["params"],
                                           act["rationale"])
    assert card["learned_action"] == {"kind": "adjust",
                                      "params": {"lr_factor": 0.5}}
    on_disk = json.loads((skills / "skill_val_loss_spike.json").read_text(encoding="utf-8"))
    assert on_disk["learned_action"]["kind"] == "adjust"
    assert any("会诊处方" in s for s in on_disk["swarm_skill"]["instructions"])

    # 第二次：不给 consult，只给 skills_dir → 处置手册直接复用技能卡处方
    rep2 = HealingSupervisor(_spec(), SimulatedTrainingJob(), consult=None,
                             skills_dir=str(skills)).run()
    assert rep2.status == "success"
    assert calls == ["val_loss_spike"], "第二次不应再调 LLM"
    reuse = [a for a in rep2.actions if "复用技能卡" in a.get("rationale", "")]
    assert reuse and reuse[0]["kind"] == "adjust"
    assert reuse[0]["params"] == {"lr_factor": 0.5}


def test_playbook_learned_action_lookup(tmp_path):
    """处置手册：技能卡有 learned_action 就复用，没有则升级会诊。"""
    d = DiagnosisEvent(ts=1.0, rule_id="R110", anomaly="val_loss_spike",
                       severity="warn")
    ctx = PlayContext(anomaly="val_loss_spike", attempt=1, round=1,
                      last_good_epoch=19)
    plan = Playbook(skills_dir=str(tmp_path)).plan(d, ctx)
    assert plan[0].kind == "hitl" and "未知异常" in plan[0].params["question"]

    card = {"skill_id": "skl_val_loss_spike", "anomaly": "val_loss_spike",
            "version": 3,
            "learned_action": {"kind": "rollback", "params": {"epoch": 19}}}
    (tmp_path / "skill_val_loss_spike.json").write_text(
        json.dumps(card, ensure_ascii=False), encoding="utf-8")
    plan = Playbook(skills_dir=str(tmp_path)).plan(d, ctx)
    assert len(plan) == 1
    assert plan[0].kind == "rollback" and plan[0].params == {"epoch": 19}
    assert "复用技能卡" in plan[0].rationale and "v3" in plan[0].rationale


def test_parse_action_dsl():
    assert pipeline._parse_action("adjust lr_factor=0.5 grad_clip=1.0") == (
        "adjust", {"lr_factor": 0.5, "grad_clip": 1.0})
    assert pipeline._parse_action("rollback epoch=18") == ("rollback", {"epoch": 18})
    assert pipeline._parse_action("restart batch_size=64") == (
        "restart", {"params_update": {"batch_size": 64},
                    "resume_from": "last_good"})
    assert pipeline._parse_action("kill_resume") == ("kill_resume", {})
    assert pipeline._parse_action('{"kind": "adjust", "params": {"augment": true}}') == (
        "adjust", {"augment": True})
    # 幻觉动作/未知参数：拒绝或过滤
    assert pipeline._parse_action("delete_everything") == ("", {})
    assert pipeline._parse_action("adjust make_coffee=1") == ("", {})
    assert pipeline._parse_action("") == ("", {})
