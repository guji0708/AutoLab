"""作业适配器注册表 —— 让任何训练作业都能接 AutoLab 的自愈引擎。

确定性核心只依赖一份「作业协议」（见 autolab/core/protocol.py）：
    start(spec) / poll() -> list[MetricEvent] / apply(action) / result()
    is_done() / failed() / capabilities()

凡是满足该协议的训练脚本，都可以注册成一个适配器（backend kind），
然后让监督器 / 诊断规则 / 处置手册 / 卡时台账 / 技能蒸馏整条链路为它服务。
内置适配器：
    sim    零依赖模拟靶场（按 CIFAR-10 量级标定，10 类事故可注入）
    real   真实 PyTorch 训练（torch_npu → cuda → cpu 自适应；内置 ResNet18 / CIFAR-10）

接入自己的作业（二选一）：
    1. 在你的脚本里 `from autolab.adapters import register_job` 注册，
       运行时 `python -m autolab run --adapter path/to/my_job.py --goal "..."`
    2. 设置环境变量 `AUTOLAB_ADAPTERS=path1;path2`（文件或目录），启动自动加载

示例：examples/digits_mlp_adapter.py；文档：docs/extending.md
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional


class UnsupportedSpec(ValueError):
    """用户要求的模型/数据集或后端类型不在适配器能力范围内。"""


@dataclass
class JobAdapter:
    kind: str
    label: str
    factory: Callable[..., object]
    description: str = ""
    models: list[str] = field(default_factory=lambda: ["*"])
    datasets: list[str] = field(default_factory=lambda: ["*"])
    defaults: dict = field(default_factory=dict)
    auto: bool = True
    source: str = "builtin"


_REGISTRY: dict[str, JobAdapter] = {}
_ENV_LOADED: list[str] = []


# ------------------------------------------------------------------ 注册表
def register_job(kind: str, factory: Callable[..., object], *,
                 label: str = "", description: str = "",
                 models: Iterable[str] = ("*",), datasets: Iterable[str] = ("*",),
                 defaults: Optional[dict] = None, auto: bool = True,
                 replace: bool = False) -> JobAdapter:
    """注册一个训练作业适配器。

    kind        后端名（ExperimentSpec.mode / --backend 用它选适配器）
    factory     无参可调用（可接受 **kw）；返回实现作业协议的对象
    models      支持的模型名列表；"*" 表示通配
    datasets    支持的数据集名列表；"*" 表示通配
    defaults    未在目标句/命令行指定时的默认规格字段（model/dataset/epochs/
                target_value/budget_card_hours/params）
    auto        是否允许从目标句自动推断选用（real 这类需显式指定的设 False）
    """
    kind = str(kind).strip().lower()
    if not kind:
        raise ValueError("adapter kind 不能为空")
    if kind in _REGISTRY and not replace:
        raise ValueError(f"适配器 {kind!r} 已注册；如需覆盖请传 replace=True")
    ad = JobAdapter(kind=kind, label=label or kind, factory=factory,
                    description=description,
                    models=[str(m) for m in models],
                    datasets=[str(d) for d in datasets],
                    defaults=dict(defaults or {}), auto=bool(auto))
    _REGISTRY[kind] = ad
    return ad


def unregister_job(kind: str) -> None:
    _REGISTRY.pop(str(kind).strip().lower(), None)


def get_adapter(kind: str) -> JobAdapter:
    kind = str(kind or "").strip().lower()
    if kind not in _REGISTRY:
        avail = ", ".join(sorted(_REGISTRY)) or "（空）"
        raise UnsupportedSpec(
            f"未注册的训练后端 {kind!r}；已注册：{avail}。"
            f"接入你自己的训练作业见 docs/extending.md")
    return _REGISTRY[kind]


def list_jobs() -> list[dict]:
    return [{"kind": a.kind, "label": a.label, "description": a.description,
             "models": a.models, "datasets": a.datasets,
             "auto": a.auto, "source": a.source}
            for a in _REGISTRY.values()]


def known_models() -> list[str]:
    return sorted({m for a in _REGISTRY.values() for m in a.models if m and m != "*"})


def known_datasets() -> list[str]:
    return sorted({d for a in _REGISTRY.values() for d in a.datasets if d and d != "*"})


def describe_capabilities() -> str:
    """给首席科学家 Agent / 人类看的后端能力清单（一行一个）。"""
    lines = []
    for a in _REGISTRY.values():
        m = "/".join(a.models) if a.models else "-"
        d = "/".join(a.datasets) if a.datasets else "-"
        lines.append(f"- {a.kind}: models=[{m}], datasets=[{d}] — {a.label}")
    return "\n".join(lines) or "（无已注册后端）"


# ------------------------------------------------------------------ 能力校验
def _supports(pool: Iterable[str], want: object) -> bool:
    pool = [str(p) for p in pool or []]
    if "*" in pool:
        return True
    return any(p.lower() == str(want).strip().lower() for p in pool)


def check_spec(spec) -> tuple[bool, str]:
    """校验 spec 的 model / dataset 是否在所选适配器能力范围内。"""
    ad = get_adapter(spec.mode)
    probs = []
    if not _supports(ad.models, spec.model):
        probs.append(f"model={spec.model!r}（支持：{ad.models}）")
    if not _supports(ad.datasets, spec.dataset):
        probs.append(f"dataset={spec.dataset!r}（支持：{ad.datasets}）")
    if probs:
        return False, (f"后端 {ad.kind}（{ad.label}）不支持：" + "；".join(probs) +
                       "。可修改 --goal 或 --model/--dataset 指向受支持的任务，"
                       "或接入自己的适配器（docs/extending.md）")
    return True, ""


def create_job(spec, **kwargs):
    """按 spec.mode 实例化作业；能力不满足时抛 UnsupportedSpec（不静默降级）。"""
    ok, why = check_spec(spec)
    if not ok:
        raise UnsupportedSpec(why)
    return get_adapter(spec.mode).factory(**kwargs)


def resolve_fields(kind: str, fields: dict) -> dict:
    """用适配器 defaults 补齐缺失字段（不覆盖 fields 里已有的值）。"""
    ad = get_adapter(kind)
    out = {}
    for k, v in ad.defaults.items():
        out[k] = dict(v) if isinstance(v, dict) else v
    for k, v in (fields or {}).items():
        if v is None:
            continue
        if k == "params" and isinstance(v, dict):
            merged = dict(out.get("params") or {})
            merged.update(v)
            out["params"] = merged
        else:
            out[k] = v
    return out


def pick_backend(fields: dict, explicit: str = "") -> str:
    """从目标句解析出的 model/dataset 自动挑选匹配的适配器（未指定 --backend 时）。"""
    if explicit:
        return explicit.strip().lower()
    for a in reversed(list(_REGISTRY.values())):   # 后注册优先（插件 > 内置）
        if not a.auto:
            continue
        if a.models == ["*"] and a.datasets == ["*"]:
            continue                                # 通配适配器（sim）留作兜底
        if _supports(a.models, fields.get("model", "")) and \
           _supports(a.datasets, fields.get("dataset", "")):
            return a.kind
    return "sim"


# ------------------------------------------------------------------ 插件加载
_LOADED_FILES: dict[str, list[str]] = {}


def _safe_load(path: str) -> list[str]:
    try:
        return load_adapter_file(path)
    except Exception as exc:                       # 插件坏了不能拖垮主流程
        print(f"[autolab.adapters] 加载适配器失败 {path}: {exc}", file=sys.stderr)
        return []


def load_adapter_file(path: str, reload: bool = False) -> list[str]:
    """动态加载一个适配器文件（模块内调用 register_job）；返回新注册的 kind 列表。

    同一文件重复加载是幂等的（返回上次结果）；reload=True 时先注销旧 kind 再重新执行。
    """
    p = os.path.abspath(path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"适配器文件不存在：{p}")
    if p in _LOADED_FILES and not reload:
        return list(_LOADED_FILES[p])
    if reload and p in _LOADED_FILES:
        for k in _LOADED_FILES[p]:
            _REGISTRY.pop(k, None)
        _LOADED_FILES.pop(p, None)
    base = os.path.splitext(os.path.basename(p))[0].replace("-", "_")
    mod_name = f"autolab_adapter_{base}"
    before = set(_REGISTRY)
    spec = importlib.util.spec_from_file_location(mod_name, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载适配器模块：{p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    added = sorted(set(_REGISTRY) - before)
    for k in added:
        _REGISTRY[k].source = p
    _LOADED_FILES[p] = added
    return added


def load_plugins_from_env() -> list[str]:
    """加载环境变量 AUTOLAB_ADAPTERS 指定的适配器文件/目录（os.pathsep 分隔）。"""
    raw = os.environ.get("AUTOLAB_ADAPTERS", "").strip()
    added: list[str] = []
    if not raw:
        return added
    for item in raw.split(os.pathsep):
        item = item.strip().strip('"').strip("'")
        if not item:
            continue
        if os.path.isdir(item):
            for fn in sorted(os.listdir(item)):
                if fn.endswith(".py") and not fn.startswith("_"):
                    added += _safe_load(os.path.join(item, fn))
        else:
            added += _safe_load(item)
    return added


# ------------------------------------------------------------------ 内置适配器
def _make_sim(**kwargs):
    from ..simulator.train_sim import SimulatedTrainingJob
    return SimulatedTrainingJob(**kwargs)


def _make_real(**kwargs):
    from ..real.train import RealTrainingJob
    return RealTrainingJob(**kwargs)


def _register_builtins() -> None:
    if "sim" not in _REGISTRY:
        register_job(
            "sim", _make_sim,
            label="模拟靶场（零依赖，CIFAR-10 量级曲线，10 类事故可注入）",
            description="确定性演练：验证自愈/预算闭环，可在任何机器上复现；不代表真实任务指标",
            models=("resnet18",), datasets=("cifar10",),
            defaults={"model": "resnet18", "dataset": "cifar10", "epochs": 60,
                      "target_value": 0.94, "budget_card_hours": 2.0,
                      "params": {"lr": 0.1, "batch_size": 128}},
        )
    if "real" not in _REGISTRY:
        register_job(
            "real", _make_real,
            label="真实 PyTorch 训练（torch_npu → cuda → cpu 自适应；内置 ResNet18 / CIFAR-10）",
            description="真实梯度训练与检查点；昇腾 NPU 墙钟才计卡时",
            models=("resnet18",), datasets=("cifar10",),
            defaults={"model": "resnet18", "dataset": "cifar10", "epochs": 12,
                      "target_value": 0.75, "budget_card_hours": 2.0,
                      "params": {"lr": 0.1, "batch_size": 128, "amp": True}},
            auto=False,      # 真实训练要显式指定 --backend real（依赖 torch / NPU 环境）
        )


_register_builtins()
_ENV_LOADED = load_plugins_from_env()

__all__ = [
    "JobAdapter", "UnsupportedSpec", "register_job", "unregister_job",
    "get_adapter", "list_jobs", "known_models", "known_datasets",
    "describe_capabilities", "check_spec", "create_job", "resolve_fields",
    "pick_backend", "load_adapter_file", "load_plugins_from_env",
]
