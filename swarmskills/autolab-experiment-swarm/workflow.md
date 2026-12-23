# AutoLab 实验集群工作流

## Overview

```mermaid
graph TD
    A[用户一句话目标] --> B[chief-scientist<br/>意图→ExperimentSpec]
    B --> C{ledger.authorize<br/>算力预算过审?}
    C -- 拒绝/超额 --> H1[HITL: 用户批准或改预算]
    H1 -- 批准 --> D
    C -- 通过 --> D[HITL: 方案确认<br/>一次问答]
    D -- 否 --> X1[礼貌终止]
    D -- 是 --> E[algorithm-engineer<br/>代码生成+CPU干跑<br/>仅真实后端]
    E --> F[experimenter<br/>启动训练·实时记账]
    F --> G[diagnostician<br/>指标流首诊]
    G -- 异常 --> I[HealingAction<br/>rollback/adjust/restart/...]
    I --> F
    G -- 正常 --> J{达标?}
    J -- 否且轮次未满 --> F
    J -- 轮次耗尽 --> H2[HITL: 升级人类]
    J -- 是 --> K[RunReport 收工结算]
    K --> L[skill-keeper<br/>轨迹→技能卡蒸馏]
    L --> M[(skills/ 资产库<br/>version+1·stats 累计)]
    M -.下一轮免费增益.-> B
```

五个角色接力，两个 HITL 关卡（方案批准 / 预算升级），一条自愈内环
（诊断→处方→观察→再诊断），一个复利外环（技能库反哺下一轮方案）。

## Detailed Steps

### 步骤 0 · 依赖预检（串行）

- **执行者**: Leader
- **输入**: dependencies.yaml
- **输出**: 依赖就绪或安装提示
- **质量门控**: `python -c "import autolab"` 通过；不通过则提示
  `pip install -e <仓库路径>`，用户决定是否继续

### 步骤 1 · 意图解析（串行）

- **执行者**: chief-scientist
- **输入**: 用户目标原句 + skills/ 已有技能卡清单 + 台账余额
- **输出**: ExperimentSpec（JSON）+ 方案摘要
- **质量门控**: 字段完整；预算过 ledger.authorize；
  目标值不可达时给出可达区间

### 步骤 2 · 方案确认 HITL（串行，一次问答）

- **执行者**: 人类用户（由 Leader 发起）
- **输入**: 方案摘要 + 预估耗时 + 验收线
- **输出**: 批准/否决/修改意见
- **质量门控**: 批准后进入执行；否决则礼貌终止并归档

### 步骤 3 · 代码生成（串行，仅真实后端）

- **执行者**: algorithm-engineer
- **输入**: ExperimentSpec
- **输出**: runs/<run_id>/train.py + 干跑记录
- **质量门控**: CPU 干跑一个 mini-batch 通过；自修 ≤2 次；
  超限升级 HITL。模拟后端跳过此步（确定性模板就绪）

### 步骤 4 · 执行与记账（串行）

- **执行者**: experimenter
- **输入**: 已批准 spec + 代码
- **输出**: 指标流（MetricEvent JSONL）+ 台账 commit
- **质量门控**: 无授权不启动；投影超限即 budget_risk 升级

### 步骤 5 · 途中自愈（并行于步骤 4，事件驱动）

- **执行者**: diagnostician
- **输入**: 指标流实时窗口
- **输出**: 处方笺（HealingAction JSON）
- **质量门控**: 规则引擎优先；同一处方两轮无效转 LLM 会诊；
  处方后观察 ≥2 epoch；破坏性处方最小伤害原则

### 步骤 6 · 收工结算（串行）

- **执行者**: experimenter + Leader
- **输入**: 训练结束信号
- **输出**: RunReport（结局/最佳指标/异常/动作/预算/时间线）
- **质量门控**: 台账已 commit；报告字段与 autolab.core.types 对齐

### 步骤 7 · 经验蒸馏（串行）

- **执行者**: skill-keeper
- **输入**: RunReport + 处方笺历史
- **输出**: 技能卡（新建或 version+1 升级）
- **质量门控**: provenance 链完整；失败 run 同样入档；
  不足两次观察不外推结论

## Acceptance Criteria

一次合格的 AutoLab 运行必须同时满足：

1. **达标或诚实失败**: val_acc ≥ target，或报告明确"未达标+原因+建议"
2. **零未授权消耗**: 台账 JSONL 每笔授权与消耗一一对应
3. **全程可回放**: timeline 完整记录（指标/诊断/处方/控制事件）
4. **HITL 克制**: 人类只在方案批准与预算/边界升级处被唤醒
5. **经验入档**: run 收工即技能卡更新（含失败 run）
