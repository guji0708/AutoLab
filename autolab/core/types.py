"""AutoLab 核心数据模型 —— 整个集群的公共语言。

系统只围绕四种对象流转：

    ExperimentSpec  一次实验的完整意图（由首席科学家 Agent 从用户一句话生成）
    MetricEvent     训练作业吐出的指标流（模拟器与真实 torch_npu 作业同构）
    DiagnosisEvent  诊断引擎对指标流做出的判断
    HealingAction   处置手册对诊断结论开出的干预
    RunReport       一次运行的完整报告（供技能管家蒸馏 + 人类审阅）

确定性核心只用标准库，保证任何机器一条命令可复现。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def fmt_ts(seconds: float) -> str:
    """实验时间线 T+MM:SS（模拟时间轴与真实实验 1:1 对齐）。"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"T+{h:02d}:{m:02d}:{s:02d}" if h else f"T+{m:02d}:{s:02d}"


class Severity(str, Enum):
    info = "info"
    warn = "warn"
    critical = "critical"


# 指标流事件类型
KIND_METRIC = "metric"        # 常规训练/验证指标
KIND_EPOCH_END = "epoch_end"  # epoch 收尾（校验点保存完成）
KIND_ERROR = "error"          # 作业级错误（OOM / CKPT_CORRUPT / ...）
KIND_CONTROL = "control"      # 控制通道回执（干预被应用）
KIND_INFO = "info"            # 作业自述（启动、恢复、完成）


@dataclass
class ExperimentSpec:
    """一次实验的完整意图。"""

    run_id: str = field(default_factory=lambda: new_run_id())
    model: str = "resnet18"
    dataset: str = "cifar10"
    epochs: int = 60
    target_metric: str = "val_acc"
    target_value: float = 0.94
    budget_card_hours: float = 2.0          # 本单实验申请的昇腾卡时
    seed: int = 42
    mode: str = "sim"                       # sim | real
    max_heal_rounds: int = 3                # 自愈轮数上限（超限→HITL）
    incidents: list[dict] = field(default_factory=list)  # 仅 sim/测试：注入事故
    params: dict = field(default_factory=lambda: {
        "lr": 0.1,
        "batch_size": 128,
        "weight_decay": 5e-4,
        "grad_clip": None,                  # None = 不裁剪
        "amp": True,                        # 混合精度
        "num_workers": 4,
    })
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "ExperimentSpec":
        spec = ExperimentSpec()
        for k, v in d.items():
            if hasattr(spec, k):
                setattr(spec, k, v)
        return spec


@dataclass
class MetricEvent:
    """指标流单条事件。真实作业写 JSONL、模拟器内存生成，schema 完全一致。"""

    ts: float                                # 实验时间线秒
    epoch: int = -1                          # info/error 类事件无 epoch，用 -1 占位
    step: int = -1
    phase: str = "train"                     # train | val
    loss: float = 0.0                        # 仅 metric 事件有意义
    acc: Optional[float] = None
    lr: Optional[float] = None
    batch_time_ms: Optional[float] = None
    mem_mb: Optional[float] = None
    kind: str = KIND_METRIC
    code: Optional[str] = None               # 错误码：OOM / CKPT_CORRUPT / JOB_DIED ...
    message: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "MetricEvent":
        known = {f for f in MetricEvent.__dataclass_fields__}
        return MetricEvent(**{k: v for k, v in d.items() if k in known})

    @staticmethod
    def from_json(line: str) -> "MetricEvent":
        return MetricEvent.from_dict(json.loads(line))


@dataclass
class DiagnosisEvent:
    """诊断结论。"""

    ts: float
    rule_id: str                             # 如 R102
    anomaly: str                             # taxonomy 键，如 loss_explosion
    severity: str                            # Severity
    evidence: dict = field(default_factory=dict)   # 判定依据（数值快照）
    recommendation: str = ""                 # 给处置手册的处方描述

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HealingAction:
    """一次干预。动作词表是五 Agent 与模拟/真实后端共用的最小集合。"""

    action_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ts: float = 0.0
    anomaly: str = ""                        # 针对哪种异常
    kind: str = "adjust"                     # rollback | resume | restart | adjust | kill_resume | abort | hitl
    params: dict = field(default_factory=dict)
    rationale: str = ""                      # 为什么这么处置（进报告、进技能卡）
    round: int = 0                           # 第几轮自愈

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunReport:
    """一次运行的完整报告 —— 技能管家的蒸馏原料，也是给人类的答卷。"""

    spec: ExperimentSpec
    status: str                              # success | failed | aborted | hitl_pending
    final: dict = field(default_factory=dict)      # 最终指标 + 结论
    wall_time_s: float = 0.0                 # 实验时间线时长（秒）
    card_hours_used: float = 0.0             # 本次消耗卡时
    timeline: list[dict] = field(default_factory=list)   # 事件流水（含诊断/干预标记）
    diagnoses: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)      # 蒸馏出的技能名

    def to_dict(self) -> dict:
        d = asdict(self)
        d["spec"] = self.spec.to_dict()
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @staticmethod
    def from_dict(d: dict) -> "RunReport":
        rep = RunReport(spec=ExperimentSpec.from_dict(d.get("spec", {})))
        for k in ("status", "final", "wall_time_s", "card_hours_used", "timeline",
                  "diagnoses", "actions", "anomalies", "skills"):
            if k in d:
                setattr(rep, k, d[k])
        return rep
