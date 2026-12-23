"""卡时台账 + 技能蒸馏器：预算记账与经验资产化。"""
import json

from autolab.budget.ledger import CardHourLedger
from autolab.core.types import ExperimentSpec
from autolab.skills.distiller import SkillDistiller


def make_ledger(tmp_path, total=10.0):
    return CardHourLedger(tmp_path / "ledger.jsonl", total_budget=total)


def make_spec(budget=2.0):
    return ExperimentSpec(mode="sim", budget_card_hours=budget)


class TestLedger:
    def test_authorize_ok(self, tmp_path):
        led = make_ledger(tmp_path)
        ok, reason = led.authorize(make_spec(2.0))
        assert ok, reason

    def test_authorize_rejects_over_total(self, tmp_path):
        led = make_ledger(tmp_path, total=1.0)
        ok, _ = led.authorize(make_spec(2.0))
        assert not ok

    def test_authorize_rejects_over_safety_cap(self, tmp_path):
        """要价 2h，剩 2.1h 但 safety=0.9 → 安全帽 1.89h → 拒。"""
        led = make_ledger(tmp_path, total=10.0)
        led.commit("run-a", 7.9, "校准")   # 剩 2.1
        ok, _ = led.authorize(make_spec(2.0))
        assert not ok  # 2.0 > 2.1×0.9=1.89

    def test_commit_accumulates(self, tmp_path):
        led = make_ledger(tmp_path, total=10.0)
        led.commit("run-1", 0.5, "调试")
        led.commit("run-2", 0.3, "量化")
        assert abs(led.remaining() - 9.2) < 1e-9
        entries = led.entries()
        assert len(entries) == 2
        assert entries[1]["run_id"] == "run-2"

    def test_ledger_jsonl_durable(self, tmp_path):
        """台账文件可跨进程重读（演示视频里的账本）。"""
        led = make_ledger(tmp_path)
        led.commit("run-1", 1.0, "首跑")
        led2 = CardHourLedger(tmp_path / "ledger.jsonl", total_budget=10.0)
        assert abs(led2.remaining() - 9.0) < 1e-9


class TestDistiller:
    def _run_report(self, status="success", anomaly="loss_explosion",
                    actions=None, run_id="run-test-1"):
        from autolab.core.types import RunReport
        spec = make_spec()
        return RunReport(spec=spec, status=status, final={
            "best_val_acc": 0.9412, "heal_rounds": 1,
        }, wall_time_s=250.0, card_hours_used=0.24,
            timeline=[], diagnoses=[{
                "rule_id": "R102", "anomaly": anomaly, "severity": "critical",
                "evidence": {}, "recommendation": "回滚+降lr",
            }],
            actions=actions or [{"kind": "rollback", "anomaly": anomaly,
                                 "params": {"epoch": 39}, "rationale": "r"}],
            anomalies=[anomaly], skills=[])

    def test_distill_creates_card(self, tmp_path):
        d = SkillDistiller(tmp_path / "skills")
        touched = d.distill(self._run_report())
        assert touched
        p = tmp_path / "skills" / "skill_loss_explosion.json"
        assert p.exists()
        card = json.loads(p.read_text(encoding="utf-8"))
        assert card["anomaly"] == "loss_explosion"
        assert card["swarm_skill"]["name"]
        assert card["stats"]["observed_runs"] == 1

    def test_distill_merges_and_versions(self, tmp_path):
        d = SkillDistiller(tmp_path / "skills")
        d.distill(self._run_report(run_id="run-1"))
        d.distill(self._run_report(run_id="run-2"))
        p = tmp_path / "skills" / "skill_loss_explosion.json"
        card = json.loads(p.read_text(encoding="utf-8"))
        assert card["version"] == 2
        assert card["stats"]["observed_runs"] == 2
        assert len(card["provenance"]) == 2

    def test_no_anomaly_no_card(self, tmp_path):
        """干净跑不产技能卡（无病不喝药）。"""
        from autolab.core.types import RunReport
        report = RunReport(spec=make_spec(), status="success", final={},
                           wall_time_s=100.0, card_hours_used=0.1,
                           timeline=[], diagnoses=[], actions=[],
                           anomalies=[], skills=[])
        d = SkillDistiller(tmp_path / "skills")
        assert d.distill(report) == []

    def test_corrupt_card_rebuilt(self, tmp_path):
        d = SkillDistiller(tmp_path / "skills")
        p = tmp_path / "skills"
        p.mkdir(parents=True, exist_ok=True)
        (p / "skill_loss_explosion.json").write_text("", encoding="utf-8")
        touched = d.distill(self._run_report())
        assert touched  # 空卡被重建而不是崩溃
