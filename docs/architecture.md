# AutoLab 系统架构设计

> 版本 0.3 · 2026-12-23 · 评审/答辩用技术底稿

![AutoLab 系统架构](architecture.svg)

> 矢量图：`architecture.svg` · 位图：`architecture.png`（同一张图，docs 与答辩 PPT 共用）

## 1. 设计哲学

**确定性核心，智能外壳。**

AutoLab 的可靠性来自确定性代码（规则、手册、台账），智能性来自包裹
核心的 LLM Agent 集群（openJiuwen Swarmflow 编排）。两层通过明确定义的协议通信：

- 核心层可测试、可复现、零依赖（本仓库已实现，69 项测试全绿）；
- 智能层负责开放性决策（方案设计、代码生成、疑难会诊），错了可回退到
  核心层的规则兜底——**LLM 不持有不可撤销的权力**。

这也是自愈闭环敢承诺量化指标的原因：指标由确定性层背书，不是概率性的
"希望它聪明"。

## 2. 消息协议（核心层公共语言）

三种消息构成全部交互，任何后端/Agent 只需说这三种话：

```python
MetricEvent    # 指标流：作业 → 监督器（ts/epoch/phase/loss/acc/lr/...）
DiagnosisEvent # 诊断：引擎 → 监督器（rule_id/anomaly/severity/evidence）
HealingAction  # 处方：监督器 → 作业（rollback/adjust/restart/kill_resume/hitl）
```

JSONL 串行化（`to_json`/`from_json`），因此进程间/机器间传输零成本：
模拟后端（同进程对象）、真实后端（子进程写文件，监督器读文件）、
未来 MCP 服务化（stdin/stdout 管道）全部同构。

## 3. 自愈闭环（监督器主循环）

```
┌─ ledger.authorize(spec) ──── 预算不足 → abort（不烧一秒卡时）─┐
▼                                                              │
job.start(spec)                                                │
┌─── poll() ── 有事件 → engine.feed(ev) ── 诊断 ── Playbook ──┤
│      │                                    plan() → actions   │
│      │            ┌── apply(action) ←──────┘                 │
│      │            └── engine.flush_stream()（重建观察基线）    │
│      └─ 无事件 → engine.poll_tick()（心跳：流静默检测）        │
│                                                               │
│   _budget_watch: 卡时投影超限 → budget_risk → HITL            │
└── is_done() ── RunReport + distiller.distill() + ledger.commit ┘
```

护栏（防止"自愈"变"自毁"）：
1. **同异常最多 2 次尝试**，第 2 次自动升级加强配方；
2. **总轮次上限**（默认 3），超限 escalate_hitl 停机叫人；
3. **回滚只回干净检查点**（事故 epoch 的快照含损伤态，回滚目标 = 事故前）；
4. **处置后清空观察窗口**——旧症状残留不得重复触发处方；
5. **破坏性动作（restart/kill）必须台账在册**，卡时只增不减。

## 4. 诊断引擎（两级）

**第一级：规则层（确定性，本仓库）**

| 族 | 规则 | 触发签名 |
|:---|:---|:---|
| 损失 | R101 NaN/Inf | loss 非有限值 |
| | R102 爆炸 | loss > 3×前5均值 且 >1.5 |
| | R103 发散 | 连续4升 且 >1.5×基线 |
| | R104 平台 | 8点带 <0.08 且前后半窗均值差 <0.03 且 mean>0.25 |
| | R106 震荡 | cv>0.15 且方向翻转≥3（排除单调爬升） |
| 验证 | R107 过拟合 | val_loss 连升3 且 acc 增益 <0.003 |
| | R108 停滞 | 13 评估点增益 <0.004 且未达标 |
| | R109 骤降 | 相邻 val_acc 跌 >0.10 |
| | R110 验证损失突增 | val_loss 单点 >1.8×近窗最小 且 >0.8（规则层未分类的未知异常） |
| 系统 | R201 OOM / R202 管道停滞 / R203 流静默 / R204 检查点损坏 |
| 预算 | R3xx 卡时投影超限（supervisor 注入） |

**第二级：LLM 会诊（已实现，2026-12-20 实跑）**

规则层未收录的异常（如 R110 `val_loss_spike`，靶场外新增的未知故障）走
`HealingSupervisor.consult` 通道：`pipeline.py` 的会诊桥把请求交回主协程，
在 Swarmflow 引擎作用域内调用 `diagnostician` Agent（`HEAL_SCHEMA`：
apply / modify / escalate / no_action，`action` 用紧凑动作 DSL 如
`rollback epoch=19` / `adjust lr_factor=0.5`）。`_parse_action` 只接受动作词表
内的 kind 与后端已实现的参数名，防模型幻觉；拿不准或调用失败 → 降级 HITL。
会诊处方经实战验证后由 `SkillDistiller.record_learned_action` 固化进技能卡
`learned_action`，下次同异常由 `Playbook` 直接复用（免 LLM）。两级共享同一
`DiagnosisEvent` 格式，下游无感。

## 5. 技能自进化（经验资产化）

每次 run() 结束，技能管家把轨迹蒸馏为技能卡（`skills/skill_<anomaly>.json`）：

```json
{
  "skill_id": "skill_loss_explosion",
  "version": 2,
  "trigger": {"rule_id": "R102", "signature": "loss>3×median"},
  "swarm_skill": {"name": "…", "when_to_use": "…", "instructions": [
      "回滚到事故前检查点", "lr×0.1 + grad_clip 1.0", "处置后 flush 观察窗"
  ]},
  "stats": {"observed_runs": 2, "success_rate": 1.0},
  "provenance": [{"run_id": "run-…", "heal_rounds": 1, "best_val_acc": 0.9437}]
}
```

进化语义：版本随每次实战 +1；stats 积累成功率；实战高频动作插入
instructions 首位（文本梯度：被验证的优先）；LLM 会诊开出的未知异常处方
写入 `learned_action` 字段，处置手册下次直接复用（免 LLM）。卡片对齐
JiuwenSwarm Skill 卡格式，可直接发布 Swarm Skills Hub。

## 6. 昇腾算力治理（卡时 = 一等公民）

- 台账 `runs/ledger.jsonl`：JSONL 追加式，跨进程可读，演示实拍对象；
- authorize：预算 > 剩余×0.9（安全帽）→ 拒绝开工；
- 运行中投影：已耗 + 剩余 epoch×单位卡时 > 预算 → HITL；
- commit：收工记账（含 aborted，诚实记录失败成本）；
- 真实后端只累计 NPU 墙钟（CPU/GPU 调试不计费）。

## 7. 真实后端（昇腾实机）

`autolab/real/train.py`：PyTorch ResNet18 + CIFAR-10，`torch_npu` 存在则
自动切 NPU（昇腾 910 系），否则 CUDA/CPU 兜底。与模拟后端同接口：
`start/poll/apply/is_done/failed/result/capabilities`。控制指令
（adjust/rollback/restart/kill_resume）在 epoch 边界生效，检查点每 epoch
落盘，回滚自动跳过损坏快照；每 epoch 发 train/val 两条 metric 事件（与模拟
后端同协议），支持 `--inject TYPE:EPOCH` 真机故障注入（只改真实超参）。

真机闭环实跑（2026-12-20，HiDevLab `DevEnv_487881` / Ascend910 / TorchNPU 2.14.0，
真实 CIFAR-10 50,000 训练 + 5,000 验证，ResNet18 12 epoch）：第 2 个 epoch
注入 lr×20 → 精度骤降 0.4326→0.2412 → R109 命中 → 自动回滚 epoch 0 检查点 →
恢复并达标 **best val_acc=0.8442**（目标 0.75），自愈 1 轮，NPU 卡时 0.0265h
（`reports/real_20261220-110155.json`）；同注入 `--no-heal` 对照在 e1 停机
（hitl_pending，best 0.4166，`reports/real_20261220-110240.json`）。

## 8. JiuwenSwarm 集成层（已实现并实跑）

五个 Agent 人格（`prompts/*.md`）由 **openJiuwen Swarmflow 引擎**编排成五阶段流水线：
设计（含 HITL 审批）→ 编码 → 执行 → 报告 → 蒸馏。

| 文件 | 作用 |
|:---|:---|
| `autolab/swarm/pipeline.py` | Swarmflow 脚本（`META` + `async run`），调用 `agent()/human()/phase()/log()` |
| `autolab/swarm/llm_backend.py` | `LLMBackend` 实现 `openjiuwen.agent_teams.workflow.engine.backends.base.AgentBackend`，接 DeepSeek（OpenAI 兼容），逐调用留痕 |
| `autolab/swarm/engine_boot.py` | 加载 `openjiuwen.agent_teams.workflow.engine.runner.run_workflow` 与 `MockBackend`（绕开重型包初始化） |
| `scripts/run_engine_live.py` | 真模型五阶段实跑入口（DeepSeek） |
| `scripts/run_engine_demo.py` | 零网络 MockBackend 等价物，验证编排逻辑 |

实跑证据（2026-12-20）：
- `reports/engine_live_20261220-131812.json` —— 4 次真实调用、2619 tokens、
  best val_acc 0.9437、自愈 1 轮、人工介入 0 次；逐调用日志见
  `logs/llm_calls_20261220-131812.jsonl`。
- `reports/engine_live_20261220-180657.json` —— 未知异常 `val_loss_spike` →
  诊断医生 Agent 真模型会诊（verdict=modify，`rollback epoch=19`）→ 自愈成功 →
  处方固化进 `skills/skill_val_loss_spike.json`（v4，4 次实战 100%）。
- `reports/engine_live_20261220-180707.json` —— 第二次同异常**不再调用**
  diagnostician（转录仅 4 次调用），处置手册复用技能卡处方完成自愈。
- `reports/engine_llm_down_20261220-180810.json` —— B4 降级：全部 agent/human
  调用被跳过（模拟 LLM 失联），确定性兜底仍跑完全程（status=success，自愈 1 轮）。

Agent 的"工具"就是本仓库核心层的 API——LLM 调工具，不裸写训练循环。

## 9. 作业适配器层（开放接入，2026-12-23）

核心只认「作业协议」`autolab/core/protocol.py`（`start / poll / apply / result /
is_done / failed / capabilities`），不认识具体模型与数据集。适配器层让**任何**
训练作业都能挂进来，而不是只能跑 ResNet18 / CIFAR-10：

| 文件 | 作用 |
|:---|:---|
| `autolab/core/protocol.py` | 作业协议（7 个成员）与字段语义 |
| `autolab/core/goal.py` | 目标句 → 规格字段的确定性解析（目标值/预算/epochs/lr/模型/数据集；显式参数优先） |
| `autolab/adapters/__init__.py` | 适配器注册表：`register_job / list_jobs / check_spec / create_job / resolve_fields / pick_backend`、插件加载（`--adapter` 文件、`AUTOLAB_ADAPTERS` 环境变量） |
| `autolab/cli.py` + `autolab/__main__.py` | `python -m autolab adapters \| run --goal "..."`：目标 → 能力校验 → 自愈闭环 → 报告 → 蒸馏 |
| `examples/digits_mlp_adapter.py` | 第三方任务示例：8×8 合成数字 + 两层 MLP（纯标准库），含 `lr_spike` 注入 |
| `docs/extending.md` | 适配器开发指南 |

关键约束：
- **能力声明 + 显式拒绝**：`sim` / `real` 均声明 `models=[resnet18]`、`datasets=[cifar10]`；
  用户要求超出能力（如 vit/imagenet）时 `check_spec` 直接拒绝并给出接入指引，
  `pipeline` 在审批前中止（`status=aborted`），不静默替换任务。
- **自动选后端**：`pick_backend` 按目标句解析出的 model/dataset 匹配适配器（`auto=False`
  的 `real` 需显式 `--backend real`；通配的 `sim` 兜底）。
- **Pipeline 去硬编码**：`_spec_from_goal` 由 `core/goal.py` + 适配器 defaults 驱动；
  `_run_core` 统一走 `create_job(spec)`；首席科学家提示词附带后端能力清单。
- **实测**（2026-12-23）：digits_mlp 注入 `lr_spike` @epoch 4 → R109 acc_collapse →
  `rollback epoch=3` → 达标 0.932（`reports/custom_digits_heal_20261223.json`）；
  `--no-heal` 对照 hitl_pending 0.856（`reports/custom_digits_noheal_20261223.json`）；
  测试 59 → 69 项。
