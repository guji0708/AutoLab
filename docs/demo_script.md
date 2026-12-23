# AutoLab 3 分钟 DEMO 视频执行手册

> 对应《AutoLab_创意提交材料.md》的 DEMO 分镜。每镜给出：画面、台词要点、
> 实际执行的命令/素材来源。拍摄顺序可按"一次长录 + 分段剪辑"完成。

## 镜 0｜冷开场（0:00–0:15）

- **画面**：黑屏渐入 → 一句话：「深度学习实验的深夜，谁在替你盯着 loss？」
- **素材**：终端输入 `python scripts/run_sim_demo.py --incidents loss_explosion --live`，
  快进播放指标流（已含完整时间戳）。

## 镜 1｜一句目标（0:15–0:45）

- **画面**：IM 输入框（飞书/微信均可，暂可用终端代替）输入：
  `把 ResNet18 在 CIFAR-10 上调到 val_acc≥94%，预算 2 卡时`
- **画面切换**：首席科学家 Agent 输出 ExperimentSpec（模型/数据/epochs/目标/
  卡时预算表格），人类点「批准」（HITL 节点高亮）。
- **素材来源**：`scripts/run_engine_demo.py` 的 fixtures 会话段 +
  引擎日志 `[wf] session '方案批准' opening backend session`。

## 镜 2｜集群接力（0:45–1:30）

- **画面**：五 Agent 头像连线图（静态图即可）+ 事件流滚动：
  代码生成 → 沙箱干跑 → 提交执行 → 指标流。
- **台词**：算法工程师生成 torch_npu 训练代码；实验员拿到台账授权
  （`authorize → ok, 预计 0.25 卡时`）才开工——昇腾卡时是一等公民。
- **素材来源**：`autolab/swarm/pipeline.py` 引擎日志；台账命令
  `python -m autolab.budget.ledger --show`（读 `runs/ledger.jsonl`）。

## 镜 3｜第 41 分钟，事故（1:30–2:10）——记忆点

- **画面**：指标流滚动至 `T+41min`，loss 从 0.52 突跳 8.9（红色高亮），
  诊断事件 `R102 loss_explosion` 弹出。
- **紧接**：监督器动作行：`rollback→ckpt_39` + `lr×0.1` + `grad_clip=1.0`，
  loss 曲线回落恢复下降。
- **台词**：「人类此刻在睡觉。第 41 分钟 loss 爆炸，集群 1 轮自愈。」
- **素材来源**：`python scripts/run_sim_demo.py --incidents loss_explosion --live`
  的终端实录（时间轴即实验时间线）。

## 镜 4｜收工与复利（2:10–2:40）

- **画面**：RunReport 摘要（val_acc 94.4%，卡时 0.247h，台账剩余）；
  切技能卡文件 `skills/hub/autolab-heal-loss_explosion/SKILL.md`
  （version=2，stats: 观测 2 次、成功率 100%、provenance 带真实 run_id）。
- **台词**：「这次事故的经验已蒸馏成 Swarm Skill——下次同类事故，
  集群直接调用，不再付出探索代价。这就是技能复利。」

## 镜 5｜架构一图流 + 收尾（2:40–3:00）

- **画面**：README 的「一个协议，两种后端」架构图（`autolab/README.md`）。
- **字幕**：10 类注入事故自愈率 100%（`reports/battery/_summary.json`）；
  53 项测试全绿；昇腾卡时全程记账。
- **收尾**：`AutoLab — 让 AI 研究员替你值夜班。`

## 可选加长镜（备用于答辩）

- 真引擎证据：`scripts/run_engine_demo.py` 引擎日志段
  （`CACHE_MISS sig=…` / `session '方案批准'`）——证明 Swarmflow 引擎真实调度。
- 昇腾实机（待 12 月实拍后补）：`autolab/real/npu_probe.py` 六步探测 +
  torch_npu 训练实况。

## 拍摄清单（道具）

| 道具 | 来源 | 状态 |
|:---|:---|:---|
| 模拟闭环终端实录 | `run_sim_demo.py --live` | ✅ 可录 |
| 引擎调度日志 | `run_engine_demo.py` | ✅ 可录 |
| 技能卡 v2 | engine demo 跑两次自动生成 | ✅ |
| 台账流水 | `runs/ledger.jsonl` | ✅ |
| 五 Agent 连线图 | 自制静态图 | ⬜ 待做 |
| 飞书 HITL 实拍 | JiuwenSwarm 飞书渠道 | ⬜ 待配置 |
| 昇腾实机 | `real/train.py` | ⬜ 12 月 |
