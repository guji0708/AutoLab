"""AutoLab — 会自我进化的 AI 研究员集群。

五 Agent 集群（首席科学家/算法工程师/实验员/诊断医生/技能管家）围绕同一套
事件协议协作：指标流 MetricEvent → 诊断 DiagnosisEvent → 处置 HealingAction → 报告 RunReport → 技能 Skill。

确定性核心（模拟器/诊断/自愈/预算/蒸馏）零第三方依赖、可离线复现；
真实训练后端（PyTorch + torch_npu）与 JiuwenSwarm 集群为可选集成。
"""

__version__ = "0.2.0"
