"""诊断引擎规则测试：每条规则在其签名流上触发，干净流上不误报。"""
import math

from autolab.core.types import ExperimentSpec, MetricEvent
from autolab.diagnosis.rules import DiagnosisEngine


def ev(loss, epoch=0, phase="train", acc=None, **kw):
    return MetricEvent(ts=epoch * 60.0, epoch=epoch, step=epoch * 100,
                       phase=phase, loss=loss, acc=acc, **kw)


def feed_all(engine, events):
    out = []
    for e in events:
        out.extend(engine.feed(e))
    return out


class TestLossRules:
    def test_nan_fires(self):
        eng = DiagnosisEngine()
        stream = [ev(0.5, i) for i in range(6)] + [ev(float("nan"), 6)]
        diags = feed_all(eng, stream)
        assert any(d.anomaly == "loss_nan" for d in diags)

    def test_explosion_fires(self):
        eng = DiagnosisEngine()
        stream = [ev(0.5, i) for i in range(6)] + [ev(9.9, 6)]
        diags = feed_all(eng, stream)
        assert any(d.anomaly == "loss_explosion" for d in diags)

    def test_divergence_fires(self):
        eng = DiagnosisEngine()
        stream = [ev(0.5 + 0.2 * i, i) for i in range(6)]
        diags = feed_all(eng, stream)
        assert any(d.anomaly in ("loss_explosion", "loss_divergence") for d in diags)

    def test_clean_decay_no_false_positive(self):
        """正常指数衰减：爆炸/发散/震荡/平台都不触发。"""
        eng = DiagnosisEngine()
        stream = [ev(2.3 * math.exp(-0.09 * i) + 0.15, i) for i in range(30)]
        diags = feed_all(eng, stream)
        bad = {"loss_explosion", "loss_divergence", "lr_oscillation", "loss_plateau"}
        assert not any(d.anomaly in bad for d in diags), \
            [d.anomaly for d in diags]

    def test_plateau_fires_on_freeze(self):
        eng = DiagnosisEngine()
        # 真冻结：均值 1.4，噪声极小，前后半窗不动
        stream = [ev(1.4 + 0.001 * ((-1) ** i), i) for i in range(10)]
        diags = feed_all(eng, stream)
        assert any(d.anomaly == "loss_plateau" for d in diags)

    def test_oscillation_fires_with_flips(self):
        eng = DiagnosisEngine()
        # 高频翻转震荡 ±0.5
        stream = [ev(1.0 + (0.5 if i % 2 == 0 else -0.5), i) for i in range(10)]
        diags = feed_all(eng, stream)
        assert any(d.anomaly == "lr_oscillation" for d in diags)

    def test_monotonic_ramp_not_oscillation(self):
        """单调爬升（爆炸）不得触发震荡规则——方向翻转护栏。"""
        eng = DiagnosisEngine()
        stream = [ev(0.4 * (1.7 ** i), i) for i in range(10)]
        diags = feed_all(eng, stream)
        assert not any(d.anomaly == "lr_oscillation" for d in diags)


class TestValRules:
    def _val_stream(self, losses, accs):
        return [ev(l, i, phase="val", acc=a)
                for i, (l, a) in enumerate(zip(losses, accs))]

    def test_overfit_fires(self):
        eng = DiagnosisEngine()
        losses = [0.5, 0.5, 0.6, 0.7, 0.8, 0.9]   # val_loss 连升
        accs = [0.90, 0.9001, 0.9002, 0.9002, 0.9002, 0.9002]
        diags = feed_all(eng, self._val_stream(losses, accs))
        assert any(d.anomaly == "overfitting" for d in diags)

    def test_acc_collapse_fires(self):
        eng = DiagnosisEngine()
        accs = [0.90, 0.90, 0.55]
        losses = [0.4, 0.4, 0.4]
        diags = feed_all(eng, self._val_stream(losses, accs))
        assert any(d.anomaly == "acc_collapse" for d in diags)

    def test_val_stall_fires(self):
        eng = DiagnosisEngine()
        accs = [0.88] * 14
        losses = [0.6] * 14
        diags = feed_all(eng, self._val_stream(losses, accs))
        assert any(d.anomaly == "val_stall" for d in diags)


class TestSystemRules:
    def test_oom_error_fires(self):
        eng = DiagnosisEngine()
        e = MetricEvent(ts=0, epoch=5, step=0, phase="train", loss=0.5,
                        kind="error", code="OOM", message="out of memory")
        diags = eng.feed(e)
        assert any(d.anomaly == "oom" for d in diags)

    def test_stall_fires(self):
        eng = DiagnosisEngine()
        base = [ev(0.5, i, batch_time_ms=100.0) for i in range(6)]
        feed_all(eng, base)
        slow = [ev(0.5, 6 + i, batch_time_ms=900.0) for i in range(3)]
        diags = feed_all(eng, slow)
        assert any(d.anomaly == "dataloader_stall" for d in diags)

    def test_stream_silence_via_poll_tick(self):
        eng = DiagnosisEngine(silence_polls=4)
        feed_all(eng, [ev(0.5, i) for i in range(3)])
        fired = []
        for _ in range(6):
            fired.extend(eng.poll_tick())
        assert any(d.anomaly == "stream_silence" for d in fired)

    def test_flush_stream_clears_windows(self):
        eng = DiagnosisEngine()
        feed_all(eng, [ev(0.5, i) for i in range(8)])
        eng.flush_stream()
        assert len(eng.train_losses) == 0
        # 干净小流不再触发
        diags = feed_all(eng, [ev(9.9, 9)])
        # 窗口不足 6 → 爆炸规则不触发
        assert not any(d.anomaly == "loss_explosion" for d in diags)


class TestCooldown:
    def test_cooldown_preades_repeat(self):
        eng = DiagnosisEngine()
        stream = [ev(0.5, i) for i in range(6)] + [ev(9.9, 6), ev(9.9, 7)]
        diags = feed_all(eng, stream)
        # 冷却 4 epoch 内同异常不重复
        n = sum(1 for d in diags if d.anomaly == "loss_explosion")
        assert n == 1
