"""作业协议 —— 任何训练作业接入 AutoLab 自愈引擎必须实现的最小接口。

确定性核心（监督器 / 诊断引擎 / 处置手册 / 卡时台账 / 技能蒸馏）不认识
"ResNet" 或 "CIFAR"，只认识下面这 7 个成员。写一个适配器把自有训练循环
包一层，就能获得同一套 7×24 值守、事故自愈、预算护栏与技能复利。

    class MyJob:
        backend = "my_job"                 # 适配器 kind，与 register_job 一致

        def start(self, spec: ExperimentSpec) -> None:
            '''按 spec 初始化：随机种子 / 超参 / 事故注入 / 加载数据与模型。'''

        def poll(self) -> list[MetricEvent]:
            '''推进一个 epoch（或若干步，阻塞），返回本次新增的指标事件。
            必须包含：
              - phase="train" 的 KIND_METRIC（loss、lr、可选 batch_time_ms）
              - phase="val"   的 KIND_METRIC（loss、acc）
              - KIND_EPOCH_END（epoch 收尾，检查点已保存）
            作业死亡 / 事故时发 KIND_ERROR（code 如 OOM / JOB_DIED）。
            指标流静默（长时间无事件）由诊断引擎的 R203 心跳规则兜底。'''

        def apply(self, action: HealingAction) -> None:
            '''执行干预（见 action.kind）：
              rollback    回滚到 params["epoch"] 指定的完好检查点并续训
              adjust      原地调参（lr_factor / lr_set / grad_clip / ...）
              restart     带新参数重启（params["params_update"]，resume_from="last_good"）
              kill_resume 杀掉假死进程并恢复
              abort       放弃本次实验
            不支持的 kind/参数应安静忽略（不要抛异常），并尽量发一个
            KIND_CONTROL 的 MetricEvent 作为回执。'''

        def result(self) -> dict:
            '''结局字典：status / final_val_acc / best_val_acc / target_met /
            epochs_done / card_hours / wall_sim_s / dead_reason。'''

        def is_done(self) -> bool: ...
        def failed(self) -> bool: ...

        def capabilities(self) -> dict:
            '''能力声明：支持的动作、设备、models / datasets 列表。'''

参考实现：simulator/train_sim.py（零依赖靶场）、real/train.py（PyTorch 真机）、
examples/digits_mlp_adapter.py（第三方任务接入示例）。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import ExperimentSpec, HealingAction, MetricEvent


@runtime_checkable
class TrainingJob(Protocol):
    backend: str

    def start(self, spec: ExperimentSpec) -> None: ...
    def poll(self) -> list[MetricEvent]: ...
    def apply(self, action: HealingAction) -> None: ...
    def result(self) -> dict: ...
    def is_done(self) -> bool: ...
    def failed(self) -> bool: ...
    def capabilities(self) -> dict: ...


__all__ = ["TrainingJob"]
