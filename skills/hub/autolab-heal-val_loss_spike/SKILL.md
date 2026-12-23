---
name: autolab-heal-val_loss_spike
description: >-
  AutoLab 处置 验证损失突增（规则层未分类的未知异常） 的实战技能。训练作业指标流出现 val_loss_spike 征兆时。
kind: agent-skill
---

# 验证损失突增（规则层未分类的未知异常）（val_loss_spike）处置技能

- 版本: v4（实战 4 次，成功率 100%）
- 触发: 指标流命中规则 → 判定 val_loss_spike

## Instructions

1. 实战高频动作：优先执行 rollback
2. 实战高频动作：优先执行 rollback
3. 实战高频动作：优先执行 rollback
4. 会诊处方（已固化，下次免 LLM）：rollback {'epoch': 19}
5. 按处置手册配方回滚/调参/重启
6. 处置后连续 2 epoch 观察确认恢复

## Provenance

- run-20261220-180508-8196b3: success（1 轮，动作 rollback）
- run-20261220-180537-fc510b: success（1 轮，动作 rollback）
- run-20261220-180659-47490b: success（1 轮，动作 rollback）
- run-20261220-180709-0f566c: success（1 轮，动作 rollback）
