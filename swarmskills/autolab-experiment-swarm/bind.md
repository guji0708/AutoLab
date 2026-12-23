# AutoLab 实验集群约束与失败处理

## Resource Constraints

- **max_parallel_teammates**: 5
- **total_wall_clock_budget**: 4h（单次实验从意图到报告的上限；
  与卡时预算独立，超时走失败处理）
- **total_token_budget**: 500000 tokens（五角色合计；
  Leader 应在 phases 间检查消耗，剩余 <20% 时收敛措辞）
- **card_hour_budget**: 由 ExperimentSpec.budget_card_hours 携带，
  台账总额默认 70h，安全帽 0.9（超过剩余×0.9 的请求自动升级 HITL）

## Behavioral Constraints

1. **卡时一等公民**: 任何消耗昇腾的动作前必须有 ledger.authorize 记录；
   CPU 调试零记账，禁止"顺手在 NPU 上试一下"。
2. **两道 HITL 关卡**: 方案批准（一次问答）与预算/边界升级。
   其余环节默认自主，禁止把用户当确认按钮刷屏。
3. **窄域优先**: 首选技能库与模板内的已验证配置；新颖架构需显式标注
   "首次尝试"并收紧预算。
4. **处方纪律**: 破坏性处方最小伤害排序（adjust → rollback →
   kill_resume）；处方后观察 ≥2 epoch。
5. **诚实性**: 所有引用数字来自指标流/台账/报告，禁止编造战绩。

## Failure Handling

- **队友超时或失联**: Leader 检查阶段产物；已有产物可续则改派
  并降级（如诊断医生失联 → 仅保留规则引擎首诊，LLM 会诊关闭），
  并在报告中标注"降级运行"。
- **输入过大（指标流暴涨）**: 诊断窗口滑动截断（train 12 / val 16 /
  btime 8 点），会诊引用窗口而非全量；蒸馏阶段对 timeline 做每 epoch
  压缩（1 汇总行/epoch）。
- **两轮处方无效**: 升级 LLM 会诊；仍无效 → HITL（附全部证据链）。
- **预算耗尽**: 立即 abort（不 kill 挂起作业，保 checkpoint 留续跑可能），
  报告标注"预算终止"并输出已完成部分的最佳指标。
- **重复失败同因**: 技能管家发现同 anomaly 连续 3 次失败 run →
  在技能卡标注"已知缺陷"，下一轮方案自动回避该配置路径。
- **HITL 无响应**: 人类超时（默认 30 min）未响应预算升级 →
  按保守路径处理（abort 而非继续烧卡），事后补通知。
