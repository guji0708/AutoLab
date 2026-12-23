"""模拟器契约测试：曲线、事故注入、确定性、卡时记账。"""
import math

import pytest

from autolab.core.types import ExperimentSpec, HealingAction
from autolab.simulator.train_sim import SimulatedTrainingJob


def make_spec(incidents=None, **kw):
    spec = ExperimentSpec(mode="sim", epochs=60, target_value=0.94)
    spec.incidents = incidents or []
    for k, v in kw.items():
        setattr(spec, k, v)
    return spec


def drain(job):
    """跑到底，返回全部事件。"""
    events = []
    while not job.is_done():
        events.extend(job.poll())
    return events


def train_metrics(job):
    """只取真实训练指标（排除 epoch_end/error 记账事件）。"""
    return [e for e in drain(job)
            if e.phase == "train" and e.kind == "metric"]


class TestCleanRun:
    def test_clean_run_reaches_target(self):
        spec = make_spec()
        job = SimulatedTrainingJob()
        job.start(spec)
        events = drain(job)
        result = job.result()
        assert result["status"] == "success"
        assert result["best_val_acc"] >= 0.94
        assert result["target_met"] is True
        assert not job.failed()

    def test_events_schema(self):
        spec = make_spec()
        job = SimulatedTrainingJob()
        job.start(spec)
        events = drain(job)
        assert events, "必须有事件流"
        for ev in events:
            assert ev.epoch >= 0
            assert ev.phase in ("train", "val")
            assert ev.ts >= 0
        # 训练与验证事件都存在
        phases = {ev.phase for ev in events}
        assert phases == {"train", "val"}

    def test_deterministic_seed(self):
        """同种子同事件流——演示可复现的前提。"""
        a, b = SimulatedTrainingJob(), SimulatedTrainingJob()
        sa, sb = make_spec(), make_spec()
        sa.seed = sb.seed = 7
        a.start(sa), b.start(sb)
        ea, eb = drain(a), drain(b)
        assert [e.to_json() for e in ea] == [e.to_json() for e in eb]

    def test_loss_decays(self):
        spec = make_spec()
        job = SimulatedTrainingJob()
        job.start(spec)
        train = train_metrics(job)
        first, last = train[0].loss, train[-1].loss
        assert first > 2.0 and last < 0.5  # 2.30 → ~0.2


class TestIncidents:
    def test_nan_injection(self):
        spec = make_spec([{"type": "loss_nan"}])
        job = SimulatedTrainingJob()
        job.start(spec)
        events = drain(job)
        assert any(math.isnan(e.loss) for e in events
                   if e.phase == "train" and e.kind == "metric")
        assert job.failed()  # 未处置 → 作业死亡

    def test_explosion_injection(self):
        spec = make_spec([{"type": "loss_explosion"}])
        job = SimulatedTrainingJob()
        job.start(spec)
        train = train_metrics(job)
        # 事故后损失显著高于事故前（同衰减带的干净 epoch）
        pre = [e.loss for e in train if 36 <= e.epoch <= 39]
        post = [e.loss for e in train if 42 <= e.epoch <= 44]
        assert min(post) > 3 * max(pre)

    def test_oom_kills_job(self):
        spec = make_spec([{"type": "oom"}])
        job = SimulatedTrainingJob()
        job.start(spec)
        drain(job)
        assert job.failed()
        assert job.result()["dead_reason"]


class TestHealingControls:
    def test_rollback_resumes_from_clean(self):
        spec = make_spec([{"type": "loss_nan", "at_epoch": 18}])
        job = SimulatedTrainingJob()
        job.start(spec)
        # 前进到事故之后
        while job.e < 20 and not job.is_done():
            job.poll()
        job.poll()
        job.apply(HealingAction(action_id="t1", ts=0, anomaly="loss_nan",
                                kind="rollback", params={"epoch": 17},
                                rationale="回滚到干净检查点", round=1))
        job.apply(HealingAction(action_id="t2", ts=0, anomaly="loss_nan",
                                kind="adjust",
                                params={"lr_factor": 0.1, "grad_clip": 1.0, "amp_off": True},
                                rationale="压住数值溢出", round=1))
        evs = job.poll()
        assert evs, "回滚后应恢复出流"
        assert all(math.isfinite(e.loss) for e in evs if e.phase == "train")
        # 继续跑能收敛
        drain(job)
        assert not job.failed()

    def test_card_hours_accounting(self):
        spec = make_spec()
        job = SimulatedTrainingJob()
        job.start(spec)
        drain(job)
        # 60 epoch × 20s + 30s 启动 ≈ 0.335 h
        assert 0.2 < job.result()["card_hours"] < 0.6
