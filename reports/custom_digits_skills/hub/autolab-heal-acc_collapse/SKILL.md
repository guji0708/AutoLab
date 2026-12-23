---
name: autolab-heal-acc_collapse
description: >-
  AutoLab 处置 验证精度骤降 的实战技能。训练作业指标流出现 acc_collapse 征兆时。
kind: agent-skill
---

# 验证精度骤降（acc_collapse）处置技能

- 版本: v1（实战 1 次，成功率 100%）
- 触发: 指标流命中规则 → 判定 acc_collapse

## Instructions

1. 按处置手册配方回滚/调参/重启
2. 处置后连续 2 epoch 观察确认恢复

## Provenance

- run-20261223-161833-d24241: success（1 轮，动作 rollback）
