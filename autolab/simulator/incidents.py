"""10 类可注入事故 —— 自愈演示的靶场。

每类事故定义：
    label      事故的人类可读名称
    at_epoch   默认注入时机（epoch）
    dur        持续影响（epoch 数；0 = 直到被处置）
    unhealed   不处置时的自然结局
    expected   期望的处置配方（同时是诊断引擎单测的答案钥匙）

注入方式：ExperimentSpec.incidents = [{"type": "loss_explosion", "at_epoch": 40}, ...]
"""

INCIDENT_LIBRARY: dict[str, dict] = {
    "loss_nan": dict(
        label="损失 NaN/Inf（数值溢出 / 梯度爆炸）",
        at_epoch=18, dur=0, grace=3,
        unhealed="作业死亡（NaN 扩散）",
        expected="回滚最近好检查点 + lr×0.1 + 梯度裁剪1.0 + 关AMP",
    ),
    "loss_explosion": dict(
        label="损失爆炸（学习率过高导致发散）",
        at_epoch=40, dur=0, grace=5,
        unhealed="损失失控增长 → NaN → 作业死亡",
        expected="回滚检查点 + lr×0.1 + 梯度裁剪1.0",
    ),
    "loss_plateau": dict(
        label="损失平台期（收敛停滞）",
        at_epoch=30, dur=0,
        unhealed="到训练结束无法达标",
        expected="学习率热重启（×2）+ 恢复衰减",
    ),
    "overfitting": dict(
        label="过拟合（val_loss 上升 / val_acc 停滞）",
        at_epoch=25, dur=0,
        unhealed="验证精度封顶，无法达标",
        expected="启用数据增强 + weight_decay 加大（解除封顶）",
    ),
    "lr_oscillation": dict(
        label="损失震荡（学习率过大）",
        at_epoch=20, dur=0,
        unhealed="收敛缓慢，勉强或无法达标",
        expected="lr×0.3 平滑",
    ),
    "oom": dict(
        label="显存/内存溢出（OOM）",
        at_epoch=16, dur=0, ramp=1.3,
        unhealed="作业死亡",
        expected="batch 减半重启 + 从最近好检查点热恢复",
    ),
    "dataloader_stall": dict(
        label="数据管道停滞（IO 瓶颈）",
        at_epoch=12, dur=4,
        unhealed="step 时间×15，随后作业假死",
        expected="num_workers×2 解除停滞",
    ),
    "checkpoint_corruption": dict(
        label="检查点损坏",
        at_epoch=22, dur=0,
        unhealed="回滚失败，训练无法恢复",
        expected="跳过损坏检查点，回滚到更早的完好快照",
    ),
    "stream_silence": dict(
        label="指标流静默（作业假死）",
        at_epoch=28, dur=0, silent_polls=6,
        unhealed="无人监控时永久挂起",
        expected="心跳超时 → 杀掉并恢复作业",
    ),
    "acc_collapse": dict(
        label="验证精度骤降（数据/标签异常）",
        at_epoch=26, dur=0, drop=0.30,
        unhealed="精度大幅回退",
        expected="回滚最近好检查点 + 启用数据校验",
    ),
}


def resolve_incidents(spec) -> list[dict]:
    """把 spec.incidents 的简写解析成完整注入计划。"""
    plan = []
    for inc in spec.incidents:
        if isinstance(inc, str):
            inc = {"type": inc}
        base = INCIDENT_LIBRARY.get(inc["type"]) or UNCLASSIFIED_INCIDENTS[inc["type"]]
        item = dict(base)
        item.update(inc)
        item.setdefault("fired", False)
        item.setdefault("healed", False)
        plan.append(item)
    return plan


# 规则层未收录的「未知异常」——用于演示 LLM 会诊 → 技能沉淀的自演进闭环（B2）。
# 不放进 INCIDENT_LIBRARY：10 类靶场与烤机的口径保持不变。
UNCLASSIFIED_INCIDENTS: dict[str, dict] = {
    "val_loss_spike": dict(
        label="验证损失突增（规则层未分类的未知异常）",
        at_epoch=20, dur=0,
        unhealed="验证损失居高不下，精度停滞",
        expected="LLM 诊断医生会诊给出处方（回滚/调参），生效后蒸馏为新技能卡"),
}
