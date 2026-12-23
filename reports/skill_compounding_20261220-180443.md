# 技能复利台账：每次实战都让技能卡变强

> 生成时间 20261220-180443 · 数据源 `skills/` 与首轮快照 `skills_round1/`

## 1. 技能卡演进（首轮 → 当前）

| 技能卡 | 首轮版本 | 当前版本 | 实战次数 | 成功率 | 指令首位是否被实战改写 |
|:---|:---:|:---:|:---:|:---:|:---:|
| `skl_loss_explosion` | v1 | v14 | 14 | 100% | 是：实战高频动作：优先执行 adjust |
| `skl_stream_silence` | v1 | v11 | 11 | 100% | 是：实战高频动作：优先执行 kill_resume |
| `skl_acc_collapse` | v2 | v6 | 6 | 100% | 否 |
| `skl_checkpoint_corrupt` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 rollback |
| `skl_dataloader_stall` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 adjust |
| `skl_loss_nan` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 adjust |
| `skl_loss_plateau` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 adjust |
| `skl_oom` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 restart |
| `skl_overfitting` | v1 | v3 | 3 | 100% | 是：实战高频动作：优先执行 adjust |

## 2. 文本梯度：高频动作被自动前置

`SkillDistiller.distill()` 在 `observed_runs ≥ 2` 后，把 provenance 中最高频的
处置动作写成 `实战高频动作：优先执行 <kind>` 插入 `instructions[0]`。
示例：

- `skl_loss_explosion` v14（14 次实战）：`实战高频动作：优先执行 adjust`
- `skl_stream_silence` v11（11 次实战）：`实战高频动作：优先执行 kill_resume`
- `skl_acc_collapse` v6（6 次实战）：`实战高频动作：优先执行 rollback`

## 3. 口径说明（如实）

- 确定性规则层**不依赖**技能卡：规则诊断 + 手册配方保证零冷启动（第一次遇到某类事故也能自愈）；
- 技能卡的价值在智能层与复用层：Swarmflow 首席科学家 prompt 注入技能摘要（含成功率），
  SKILL.md 可导出到 `~/.jiuwenswarm/agent/workspace/skills/` 供其他会话/项目复用；
- 因此不声称「技能卡让自愈轮数下降」——自愈轮数由规则层决定；技能卡让**经验可携带**。
