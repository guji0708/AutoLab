"""异常分类学 —— 诊断引擎的"病历本"。

每个异常条目：
    label      人类可读名
    family     所属家族（loss / system / progress）
    severity   默认严重度
    recipe     处置配方（可读描述；可执行版在 playbook.py）

诊断引擎与 10 类事故注入一一对应，另含 budget_risk（预算护栏）。
"""

ANOMALIES: dict[str, dict] = {
    "loss_nan": dict(
        label="损失 NaN/Inf（数值溢出）", family="loss", severity="critical",
        recipe="回滚最近好检查点 + lr×0.1 + 梯度裁剪1.0 + 关AMP"),
    "loss_explosion": dict(
        label="损失爆炸（发散）", family="loss", severity="critical",
        recipe="回滚检查点 + lr×0.1 + 梯度裁剪1.0"),
    "loss_divergence": dict(
        label="损失持续上升", family="loss", severity="critical",
        recipe="回滚检查点 + lr×0.1"),
    "loss_plateau": dict(
        label="损失平台期（收敛停滞）", family="loss", severity="warn",
        recipe="学习率热重启（×2）+ 恢复衰减"),
    "lr_oscillation": dict(
        label="损失震荡（学习率过大）", family="loss", severity="warn",
        recipe="lr×0.3 平滑"),
    "overfitting": dict(
        label="过拟合（val_loss 上升）", family="progress", severity="warn",
        recipe="启用数据增强 + weight_decay×2"),
    "acc_collapse": dict(
        label="验证精度骤降", family="progress", severity="critical",
        recipe="回滚最近好检查点"),
    "val_stall": dict(
        label="验证精度停滞", family="progress", severity="info",
        recipe="提示性告警，由 Agent 评估是否调整策略"),
    "oom": dict(
        label="显存/内存溢出", family="system", severity="critical",
        recipe="batch 减半 + 从最近好检查点热重启"),
    "dataloader_stall": dict(
        label="数据管道停滞", family="system", severity="warn",
        recipe="num_workers×2 解除 IO 瓶颈"),
    "checkpoint_corrupt": dict(
        label="检查点损坏", family="system", severity="critical",
        recipe="跳过损坏快照，回滚到更早完好检查点"),
    "stream_silence": dict(
        label="指标流静默（作业假死）", family="system", severity="critical",
        recipe="心跳超时 → 强制杀掉并恢复作业"),
    "budget_risk": dict(
        label="卡时预算告急", family="budget", severity="warn",
        recipe="升级 HITL：向人类确认是否继续"),
    "val_loss_spike": dict(
        label="验证损失突增（规则层未分类的未知异常）", family="progress", severity="warn",
        recipe="规则层未收录：升级 LLM 诊断医生会诊，处方经实战后沉淀为技能卡"),
}


def severity_of(anomaly: str) -> str:
    return ANOMALIES.get(anomaly, {}).get("severity", "warn")


def label_of(anomaly: str) -> str:
    return ANOMALIES.get(anomaly, {}).get("label", anomaly)
