"""监督器端到端：10 类注入事故全部自愈 + 报告契约 + 预算/轮次护栏。"""
import pytest

from autolab.budget.ledger import CardHourLedger
from autolab.core.types import ExperimentSpec
from autolab.healing.supervisor import HealingSupervisor
from autolab.simulator.train_sim import SimulatedTrainingJob

ALL_INCIDENTS = [
    "loss_nan", "loss_explosion", "loss_plateau", "overfitting",
    "lr_oscillation", "oom", "dataloader_stall", "checkpoint_corruption",
    "stream_silence", "acc_collapse",
]


@pytest.mark.parametrize("incident", ALL_INCIDENTS)
def test_incident_self_heals(incident, tmp_path):
    """核心主张：注入事故 → 集群自主诊断处置 → 达标收工。"""
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0)
    spec.incidents = [{"type": incident}]
    ledger = CardHourLedger(tmp_path / "ledger.jsonl", total_budget=70.0)
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job, ledger=ledger)
    report = sup.run()

    assert report.status == "success", (
        f"{incident}: {report.anomalies} actions={report.actions} "
        f"final={report.final}")
    assert report.final["best_val_acc"] >= 0.94
    assert report.actions, "自愈必须有处置动作"
    assert report.card_hours_used > 0
    assert report.card_hours_used <= 2.0


def test_clean_run_no_actions(tmp_path):
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0)
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job)
    report = sup.run()
    assert report.status == "success"
    assert report.actions == []
    assert report.anomalies == []


def test_budget_gate_blocks_overspend(tmp_path):
    """预算护栏：要价超过台账安全上限 → 拒绝开工（不烧一秒卡时）。"""
    ledger = CardHourLedger(tmp_path / "ledger.jsonl", total_budget=1.0)
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0)  # 要 2h > 1h 总预算
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job, ledger=ledger)
    report = sup.run()
    assert report.status == "aborted"
    assert report.card_hours_used == 0
    ok, reason = ledger.authorize(spec)
    assert not ok


def test_hitl_after_exhausted_rounds(tmp_path):
    """处置失败不断升级 → 最终把人拉进来（HITL），不无限烧卡。"""
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0, max_heal_rounds=0)
    spec.incidents = [{"type": "loss_explosion"}]
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job, max_rounds=0)
    report = sup.run()
    assert report.status in ("hitl_pending", "failed", "aborted")


def test_report_contract(tmp_path):
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94,
                          budget_card_hours=2.0)
    spec.incidents = [{"type": "loss_explosion"}]
    job = SimulatedTrainingJob()
    sup = HealingSupervisor(spec, job)
    report = sup.run()
    # 报告结构完整（评审/答辩的证据链）
    assert report.spec is spec
    assert report.status in ("success", "failed", "aborted", "hitl_pending")
    assert isinstance(report.timeline, list) and report.timeline
    assert isinstance(report.diagnoses, list)
    for d in report.diagnoses:
        assert d["rule_id"].startswith("R")
        assert d["anomaly"]
    assert report.final.get("card_hours") is not None
