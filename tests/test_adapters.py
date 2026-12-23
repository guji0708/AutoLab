"""通用化改造：适配器注册表 / 目标解析 / 能力校验 / 非 CIFAR 自定义任务接入。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autolab import adapters  # noqa: E402
from autolab.core.goal import parse_goal  # noqa: E402
from autolab.core.types import ExperimentSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "digits_mlp_adapter.py"

# 示例适配器（非 CIFAR 任务）在整个测试会话里注册一次
assert "digits_mlp" in adapters.load_adapter_file(str(EXAMPLE))


def _spec(**kw):
    base = dict(mode="sim", model="resnet18", dataset="cifar10", epochs=60,
                target_value=0.94, budget_card_hours=2.0)
    base.update(kw)
    return ExperimentSpec(**base)


# ---------------------------------------------------------------- 注册表
def test_builtin_adapters_listed():
    jobs = {j["kind"]: j for j in adapters.list_jobs()}
    assert "sim" in jobs and "real" in jobs and "digits_mlp" in jobs
    assert jobs["sim"]["auto"] is True
    assert jobs["real"]["auto"] is False          # 真实训练需显式 --backend real
    assert "resnet18" in jobs["real"]["models"] and "cifar10" in jobs["real"]["datasets"]


def test_register_duplicate_and_unregister():
    class Dummy:
        pass

    adapters.register_job("dummy_kind", lambda **kw: Dummy(), label="dummy",
                          models=("x",), datasets=("y",))
    try:
        assert any(j["kind"] == "dummy_kind" for j in adapters.list_jobs())
        with pytest.raises(ValueError):
            adapters.register_job("dummy_kind", lambda **kw: Dummy())
        adapters.register_job("dummy_kind", lambda **kw: Dummy(), replace=True)
    finally:
        adapters.unregister_job("dummy_kind")
    assert all(j["kind"] != "dummy_kind" for j in adapters.list_jobs())


def test_load_adapter_file_idempotent():
    assert adapters.load_adapter_file(str(EXAMPLE)) == ["digits_mlp"]
    with pytest.raises(FileNotFoundError):
        adapters.load_adapter_file(str(ROOT / "examples" / "not_exist_adapter.py"))


# ---------------------------------------------------------------- 能力校验
def test_capability_check_and_create_job():
    ok, why = adapters.check_spec(_spec(model="vit", dataset="imagenet"))
    assert not ok and "vit" in why and "imagenet" in why and "extending" in why
    ok2, _ = adapters.check_spec(_spec())
    assert ok2
    with pytest.raises(adapters.UnsupportedSpec):
        adapters.create_job(_spec(mode="real", model="vit"))
    with pytest.raises(adapters.UnsupportedSpec):
        adapters.create_job(_spec(mode="no_such_backend"))
    job = adapters.create_job(_spec(mode="digits_mlp", model="mlp", dataset="digits8"))
    assert job.backend == "digits_mlp"


# ---------------------------------------------------------------- 目标解析
def test_parse_goal_fields_and_names():
    f = parse_goal("把 ResNet18 在 CIFAR-10 上训到 92%，预算 1.5 卡时，lr=0.05 batch=64")
    assert f["target_value"] == 0.92
    assert f["budget_card_hours"] == 1.5
    assert f["model"] == "resnet18" and f["dataset"] == "cifar10"
    assert f["params"] == {"lr": 0.05, "batch_size": 64}

    # 适配器不认识的任务名也如实解析（交给能力校验明确报错，而不是悄悄替换）
    f2 = parse_goal("用 ViT 在 ImageNet 上训到 80%")
    assert f2["model"] == "vit" and f2["dataset"] == "imagenet"
    assert f2["target_value"] == 0.80

    # 已注册的自定义任务名可识别
    f3 = parse_goal("用 MLP 在 digits8 上训到 92%，预算 0.5 卡时，12 个 epoch")
    assert f3["model"] == "mlp" and f3["dataset"] == "digits8"
    assert f3["budget_card_hours"] == 0.5 and f3["epochs"] == 12

    # 显式参数优先
    f4 = parse_goal("训到 90%", {"target": 0.88, "model": "ResNet18",
                                 "epochs": 30, "lr": 0.02})
    assert f4["target_value"] == 0.88 and f4["model"] == "resnet18"
    assert f4["epochs"] == 30 and f4["params"] == {"lr": 0.02}

    # 没提模型/数据集时不硬塞固定值
    f5 = parse_goal("训到 95%，预算 3 卡时")
    assert "model" not in f5 and "dataset" not in f5


def test_pick_backend_and_resolve_fields():
    assert adapters.pick_backend({"model": "mlp", "dataset": "digits8"}) == "digits_mlp"
    assert adapters.pick_backend({"model": "resnet18", "dataset": "cifar10"}) == "sim"
    assert adapters.pick_backend({"model": "mlp"}, explicit="sim") == "sim"
    assert adapters.pick_backend({}, explicit="REAL") == "real"

    resolved = adapters.resolve_fields("digits_mlp", {"epochs": 9,
                                                      "params": {"lr": 0.2}})
    assert resolved["model"] == "mlp" and resolved["dataset"] == "digits8"
    assert resolved["epochs"] == 9
    assert resolved["params"]["lr"] == 0.2 and resolved["params"]["batch_size"] == 32


def test_pipeline_spec_from_goal_not_hardcoded():
    from autolab.swarm import pipeline

    b1 = pipeline._spec_from_goal("用 MLP 在 digits8 上训到 92%，预算 0.5 卡时",
                                  {"backend": "digits_mlp"})
    assert b1["model"] == "mlp" and b1["dataset"] == "digits8"
    assert b1["target_value"] == 0.92 and b1["budget_card_hours"] == 0.5

    # LLM 失联兜底时也不能把 ViT/ImageNet 偷偷换成 resnet18/cifar10
    b2 = pipeline._spec_from_goal("用 ViT 在 ImageNet 上训到 80%", {"backend": "sim"})
    assert b2["model"] == "vit" and b2["dataset"] == "imagenet"

    # 目标句没提模型/数据集 → 用后端 defaults 兜底
    b3 = pipeline._spec_from_goal("训到 95%", {"backend": "sim"})
    assert b3["model"] == "resnet18" and b3["dataset"] == "cifar10"
    assert b3["target_value"] == 0.95


# ---------------------------------------------------------------- 自定义任务端到端
def test_custom_job_heals_on_its_own_task():
    """别人的任务（8×8 合成数字 MLP）注入 lr 突增 → 同一套引擎诊断 + 回滚 + 达标。"""
    from autolab.healing.supervisor import HealingSupervisor

    spec = ExperimentSpec(
        mode="digits_mlp", model="mlp", dataset="digits8", epochs=14,
        target_value=0.92, budget_card_hours=0.5,
        incidents=[{"type": "lr_spike", "at_epoch": 4, "lr_mult": 8}],
        params={"lr": 0.5, "batch_size": 32, "grad_clip": None})
    report = HealingSupervisor(spec, adapters.create_job(spec), skills_dir=None).run()
    assert report.status == "success"
    assert report.anomalies == ["acc_collapse"]
    assert report.actions[0]["kind"] == "rollback"
    assert report.final["best_val_acc"] >= 0.92
    assert report.final["heal_rounds"] == 1

    # 对照：关掉自愈 → 停机 HITL，精度停在骤降前
    spec2 = ExperimentSpec(
        mode="digits_mlp", model="mlp", dataset="digits8", epochs=14,
        target_value=0.92, budget_card_hours=0.5, max_heal_rounds=0,
        incidents=[{"type": "lr_spike", "at_epoch": 4, "lr_mult": 8}],
        params={"lr": 0.5, "batch_size": 32, "grad_clip": None})
    rep2 = HealingSupervisor(spec2, adapters.create_job(spec2), skills_dir=None).run()
    assert rep2.status == "hitl_pending"
    assert rep2.final["best_val_acc"] < 0.90


# ---------------------------------------------------------------- CLI
def test_cli_run_custom_adapter(tmp_path):
    from autolab import cli

    ledger = tmp_path / "ledger.jsonl"
    skills = tmp_path / "skills"
    out = tmp_path / "report.json"
    rc = cli.main(["run", "--adapter", str(EXAMPLE),
                   "--goal", "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时",
                   "--inject", "lr_spike:4", "--quiet",
                   "--ledger", str(ledger), "--skills-dir", str(skills),
                   "--save-report", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["status"] == "success"
    assert rep["spec"]["mode"] == "digits_mlp"
    assert rep["spec"]["model"] == "mlp" and rep["spec"]["dataset"] == "digits8"
    assert rep["spec"]["target_value"] == 0.92
    assert rep["anomalies"] == ["acc_collapse"]
    assert (skills / "skill_acc_collapse.json").exists()
    assert ledger.exists()


def test_cli_rejects_unsupported_task(capsys):
    from autolab import cli

    rc = cli.main(["run", "--goal", "用 ViT 在 ImageNet 上训到 80%，预算 3 卡时",
                   "--quiet", "--ledger", ""])
    assert rc == 2
    err = capsys.readouterr().err
    assert "不支持" in err and "vit" in err and "imagenet" in err
