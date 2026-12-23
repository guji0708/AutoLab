# AutoLab — 会自我进化的 AI 研究员集群

[![CI](https://github.com/guji0708/AutoLab/actions/workflows/ci.yml/badge.svg)](https://github.com/guji0708/AutoLab/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2ea44f)](https://guji0708.github.io/AutoLab/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-69%20passed-brightgreen.svg)](tests/)

> A Self-Evolving AI Researcher Swarm · openJiuwen 智能体创新大赛参赛作品（科研赛道）
>
> 一句实验目标 → 五个 Agent 接力 → 实验自愈完成 → 经验沉淀成可复用技能

```
你（在 IM 里）: "ResNet18 在 CIFAR-10 上调到 94%，预算 2 卡时"
AutoLab:       首席科学家出方案 → 算法工程师写代码 → 实验员提交算力
               第 40 分钟 loss 爆炸 → 自主回滚 + lr×0.1 + 梯度裁剪 → 训练继续
               技能管家把这次处置蒸馏成 autolab-heal-loss_explosion（版本 +1）
               报告: best val_acc 0.9437（目标 0.94），人工介入 0 次
```

## 这是什么

AutoLab 把「炼丹」中最耗人的环节——盯训练、救事故、攒经验——交给一个基于
[JiuwenSwarm](https://atomgit.com/openJiuwen/jiuwenswarm) 的 AI 研究员集群：

| Agent | 职责 | 一句话 |
|:---|:---|:---|
| 首席科学家 | 意图 → 实验方案 | 把目标翻译成预算内的可执行计划 |
| 算法工程师 | 生成训练代码 | PyTorch + torch_npu，先沙箱干跑 |
| 实验员 | 调度昇腾算力 | 卡时守门人，超支就叫人 |
| 诊断医生 | 监控指标流 | 规则首诊 + LLM 会诊，处方进手册 |
| 技能管家 | 蒸馏 Swarm Skill | 集群越用越强的复利账本 |

核心设计是**一个协议、两种后端**：指标流（`MetricEvent` JSONL）与干预指令
（`HealingAction`）是唯一公共语言，监督器、诊断、自愈、技能蒸馏对模拟后端和
真实 torch_npu 后端零改动复用。

## 一分钟跑起来（零依赖，任何机器）

```bash
git clone https://github.com/guji0708/AutoLab.git && cd AutoLab

# 单事故自愈演示：第 40 分钟 loss 爆炸，看它自己救回来
python scripts/run_sim_demo.py --incidents loss_explosion

# 10 类事故靶场：产出量化自愈证据
python scripts/run_battery.py
```

- 在线体验（免安装）：<https://guji0708.github.io/AutoLab/> —— 离线单文件控制台，打开即看；
- Docker 一条命令：`docker build -t autolab . && docker run --rm autolab run --goal "把 ResNet18 在 CIFAR-10 上训到 92%，预算 1.5 卡时" --incidents loss_explosion`；
- 核心包纯标准库，评委机器上一条命令即可复现。需要 pytest 时：
  `uv venv && uv pip install pytest && .venv/Scripts/python.exe -m pytest`。

## 用你自己的任务：适配器 + CLI（不止 ResNet18 / CIFAR-10）

AutoLab 的核心不认识 "ResNet" 或 "CIFAR"，只认识一份**作业协议**
（`start / poll / apply / result / is_done / failed / capabilities`）。任何按协议
实现的训练作业都能注册成适配器，被同一套监督器 / 规则 / 手册 / 台账 / 蒸馏接管。

```bash
# 列出已注册的训练后端（sim / real / 你的插件）
python -m autolab adapters

# 下达你自己的指令（确定性核心本地跑完：解析目标 → 能力校验 → 自愈闭环 → 报告 → 蒸馏）
python -m autolab run --goal "把 ResNet18 在 CIFAR-10 上训到 92%，预算 1.5 卡时" \
    --incidents loss_explosion --save-report reports/my_run.json

# 别人的任务：加载自定义适配器（示例 = 8×8 合成数字 + 两层 MLP，纯标准库，与 CIFAR 无关）
python -m autolab run --adapter examples/digits_mlp_adapter.py \
    --goal "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时" --inject lr_spike:4
#   → 第 5 个 epoch 注入 lr 突增 → R109 acc_collapse → rollback epoch=3 → 恢复达标 0.932
#   → --no-heal 对照：hitl_pending 停机，best 0.856
```

- 目标句解析（`autolab/core/goal.py`）：`xx%` / `预算 N` / `epochs` / `lr=` / 已注册的
  模型·数据集名；常见中文句式里不认识的模型（如 "用 ViT 在 ImageNet 上…"）会**明确
  拒绝并提示接入适配器**，不会悄悄替换成我们的例子；
- 接入自己的训练脚本只需 7 个成员 + 一行 `register_job(...)`，或
  `AUTOLAB_ADAPTERS=path/to/adapter.py` 环境变量自动加载；
- 完整指南与示例拆解见 [docs/extending.md](docs/extending.md)。

## 实测证据

### 1. 确定性核心（模拟后端，2026-10-29 起）

| 指标 | 结果 | 承诺 |
|:---|:---|:---|
| 事故自愈率 | **10/10 = 100%** | ≥ 80% |
| 平均自愈轮数 | 1.0 轮（上限 3） | — |
| 单次实验卡时（模拟记账） | 0.24–0.28 h | 台账制 |
| 测试 | 69 项全绿 | — |

10 类注入事故：损失 NaN / 损失爆炸 / 平台期 / 过拟合 / 学习率震荡 /
显存 OOM / 数据管道停滞 / 检查点损坏 / 指标流静默 / 精度骤降。
证据：`reports/battery/_summary.json` 与 `reports/battery/<事故>.json`（完整时间线）。

### 2. 真模型驱动的 Swarmflow 五阶段（2026-12-20）

`scripts/run_engine_live.py` 通过 `autolab/swarm/llm_backend.py` 把 Swarmflow 的
AgentBackend 接到 DeepSeek（OpenAI 兼容），用真实模型跑完整个流水线。

- 结果：`status=success`，`best_val_acc=0.9437`，自愈 1 轮，自动蒸馏
  `autolab-heal-loss_explosion v6`，人工介入 0 次，耗时 3.3 秒。
- 四次真实模型调用：chief-scientist（方案）、方案批准 HITL、report-writer、
  skill-keeper；token 与延迟逐条留痕。
- 证据：`reports/engine_live_20261220-131812.json`、
  `evidence/llm_calls_20261220-131812.jsonl`（逐条调用日志）。
- 模型密钥不入库：配置从环境变量或 `$JIUWENSWARM_HOME/.jiuwenswarm/config/.env`
  读取；开源包与仓库均不含明文 Key。

复现（需 `openjiuwen` 与 LLM Key）：

```bash
.venv/Scripts/python.exe scripts/run_engine_live.py
.venv/Scripts/python.exe scripts/run_engine_demo.py     # MockBackend 离线等价物
```

`run_engine_demo.py` 用固定 fixture 钉死 Agent 输出，用于零网络验证编排逻辑；
`run_engine_live.py` 才是真模型路径，两者都真实执行确定性核心。

### 3. JiuwenSwarm 团队会话内实跑（2026-12-23）

`jiuwenswarm chat --mode team` 开团队会话（`jiuwenswarm-start app` 起 AgentServer/WebChannel/Gateway，
`enable_swarmflow: true`），Leader 调 `swarmflow` 工具执行 `autolab/swarm/pipeline.py`：

- workflow `wf_59158f1a3229`（`autolab-experiment`）：4 个 Agent（chief-scientist / report-writer /
  skill-keeper + HITL 审批节点）、95,985 tokens、611 s，**completed**；
- 工作流返回值：`status=success`，`best_val_acc=0.9437`（目标 0.94），`heal_rounds=1`，
  `card_hours_used=0.247`，`skills_touched=["autolab-heal-loss_explosion"]`（蒸馏到 v25）；
- 证据：`reports/b6_swarmflow_evidence.json`（含 workflow journal 的 Agent 输出）、
  `reports/b6_workflow_journal.jsonl`（原始 journal）；完整逐事件转录与官方包证据见提交材料
  `ecosystem/evidence/jiuwenswarm_session_swarmflow_20261223.json`。

（早前 `jiuwenswarm chat` 单轮会话也返回过 `AutoLab 联调通过。`，2026-12-20，deepseek-chat。）

### 4. 未知异常 LLM 会诊 → 技能沉淀（2026-12-20）

规则层未分类的未知异常（新增 R110 `val_loss_spike`）走 `HealingSupervisor.consult` →
Swarmflow 会诊桥在引擎作用域内调 `diagnostician` Agent（`HEAL_SCHEMA`）：

- 首次：真模型会诊给出 `rollback epoch=19`（906 tokens）→ 自愈成功 → 处方固化进技能卡
  `skills/skill_val_loss_spike.json` 的 `learned_action`（`reports/engine_live_20261220-180657.json`）；
- 第二次同异常：**不再调用诊断医生**（转录仅 4 次调用），处置手册直接复用技能卡完成自愈
  （`reports/engine_live_20261220-180707.json`）；
- 降级：`run_engine_demo.py --llm-down`（全部 agent/human 调用 skipped）仍由确定性兜底
  跑完全程：status=success、自愈 1 轮（`reports/engine_llm_down_20261220-180810.json`）。

### 5. 昇腾真机闭环（2026-12-20，HiDevLab A3 `DevEnv_487881`）

真实 CIFAR-10（50,000 训练 / 5,000 验证）ResNet18 训练，第 2 个 epoch 注入 lr×20：

| | 有自愈（默认） | `--no-heal` 对照 |
|:---|:---|:---|
| 结局 | **success**，best val_acc **0.8442**（目标 0.75） | hitl_pending 停机，best 0.4166 |
| 诊断/处置 | R109 acc_collapse（0.4326→0.2412）→ 回滚 epoch 0 | R109 命中但自愈关闭 → 升级 HITL |
| 自愈轮数 / 卡时 / 墙钟 | 1 轮 / 0.0265 h / 103.3 s | 0 轮 / 0.0042 h / 17.3 s（2 epoch 后中断） |

证据：`reports/real_20261220-110155.json`（37 条事件）、`reports/real_20261220-110240.json`。

### 6. 基线对照（回答"这不是 if-else 重启脚本吗"）

`scripts/run_baselines.py`：10 类事故 × 4 种策略（模拟后端，确定性可复现）——
no_heal 4/10、blind_restart 9/10（仅 overfitting 失败）、rollback_only 7/10
（oom / dataloader_stall / overfitting 失败）、AutoLab 10/10（平均 val_acc 0.9435 / 0.25h）。
证据：`reports/baselines/`。

### 7. 通用化：别人也可以下达自己的任务（2026-12-23）

- 适配器注册表 `autolab/adapters/` + 作业协议 `autolab/core/protocol.py`：
  任何满足 `start/poll/apply/result/capabilities` 的训练作业都可接入；
  内置 `sim`（模拟靶场）、`real`（真机），能力清单显式声明、越界明确报错；
- 示例插件 `examples/digits_mlp_adapter.py`：8×8 合成数字 + 两层 MLP（纯标准库，
  与 CIFAR-10 无关）；注入 lr 突增 → 同一套引擎 R109 → `rollback` → best 0.932 达标；
  `--no-heal` 对照 hitl_pending 0.856（`reports/custom_digits_*.json`）；
- CLI：`python -m autolab adapters` / `python -m autolab run --goal "..."`；
- 测试 59 → 69 项（新增注册表 / 目标解析 / 能力校验 / 插件加载 / 自定义任务端到端 / CLI）。

### 8. 在线控制台 v4：内置 JS 确定性核心（2026-12-23）

- 在线体验 <https://guji0708.github.io/AutoLab/> 的「实时自愈实验室」页签内置与 Python 引擎逐行同构的
  JS 内核（模拟器 + 13 条诊断规则 + 处置手册 + 卡时台账；自实现 CPython MT19937/gauss，同种子逐 epoch 同值）；
- 评委任选事故（10 类可多选 + 未知异常 `val_loss_spike`）、种子、epochs、目标、预算、自愈轮数上限，
  或勾选「关闭自愈（`--no-heal` 对照）」，实时看 事故注入 → 规则诊断 → 处方 → 回滚/调参 → 达标；
- 对拍：`python scripts/verify_console_parity.py .`（加载 `scripts/console_live_engine.js`，用 node 跑同一组用例）
  以 Python 引擎为金标准逐 epoch 比对 23 个场景（10 类事故 + 4 个种子 + 4 组多事故组合 + `--no-heal` +
  `val_loss_spike` 会诊处方 + 预算 HITL + 台账拦截）：**23/23 通过，逐 epoch loss / acc / lr / 卡时最大偏差 = 0**；
  报告：`reports/console_v4_parity.json`；
- 标准场景（单事故 + 种子 42 + 默认参数）页面自动显示「与 Python 引擎金标准逐 epoch 一致」徽标。

## 架构

```
                ┌────────────────────────────────┐
  IM 一句话 ──▶ │  JiuwenSwarm 集群（五 Agent）    │──▶ 飞书/微信 HITL
                │  Swarmflow 编排 · Skill 进化     │
                └──────────────┬─────────────────┘
                               │ 同一套协议
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
 ┌─────────────────────┐              ┌─────────────────────┐
 │  模拟后端（本仓库）  │              │  真实后端（昇腾）    │
 │  SimulatedTrainingJob│ ◀──同构──▶  │  RealTrainingJob     │
 │  确定性曲线+事故注入 │              │  PyTorch + torch_npu │
 └─────────────────────┘              └─────────────────────┘
```

```python
from autolab.core.types import ExperimentSpec
from autolab.healing.supervisor import HealingSupervisor
from autolab.simulator.train_sim import SimulatedTrainingJob

spec = ExperimentSpec(target_value=0.94, budget_card_hours=2.0)
spec.incidents = [{"type": "loss_explosion", "at_epoch": 40}]
report = HealingSupervisor(spec, SimulatedTrainingJob()).run()
print(report.status, report.final["best_val_acc"])
```

## 集群形态：Swarmflow + 可发布技能包

```bash
# ① Swarmflow 编排脚本（集群内执行，LLM Agent + 确定性核心接力）
#    Leader 会话: swarmflow(script_path="autolab/swarm/pipeline.py",
#                          args={"goal": "ResNet18 CIFAR-10 到 94%，预算2卡时"})
# 离线等价物（无 LLM Key 也能跑同一条流水线的确定性部分）:
python autolab/swarm/pipeline.py --offline --incidents loss_explosion

# ② 团队技能包（标准 5 文件 Swarm Skill，可发布到 Agentic Hub）
swarmskills/autolab-experiment-swarm/
├── SKILL.md            角色表 + 工作流总览（YAML frontmatter）
├── roles/*.md          五角色：身份/成功标准/边界/输出契约/Inline Persona
├── workflow.md         Mermaid 流程图 + 7 步协议 + 验收标准
├── bind.md             卡时/token/轮次约束 + 失败降级预案
└── dependencies.yaml   依赖声明（工具三件套）
```

流水线的分工：LLM 管意图、方案、会诊、叙事；确定性核心管闭环、预算、留痕。
每个 Agent 调用都有确定性兜底——模型失联，实验照样跑完。

蒸馏出的技能卡双格式落盘：`skills/*.json`（机器可读，version/stats/provenance）
+ `skills/hub/<name>/SKILL.md`（Agent Skill 格式，可入 JiuwenSwarm 技能目录复用）。

## 目录

```
autolab/
├── autolab/                 核心包（零依赖）
│   ├── core/types.py        消息协议：ExperimentSpec/MetricEvent/…
│   ├── core/protocol.py     作业协议：接入任何训练作业的 7 个成员
│   ├── core/goal.py         目标句 → 规格字段（不绑定具体模型/数据集）
│   ├── adapters/            适配器注册表 + 能力校验 + 插件加载（--adapter / AUTOLAB_ADAPTERS）
│   ├── cli.py               python -m autolab adapters|run
│   ├── simulator/           确定性训练模拟器 + 10 类事故注入
│   ├── diagnosis/           规则诊断引擎（R1xx 损失族/R2xx 系统族）
│   ├── healing/             处置手册 + 自愈监督器（闭环主循环）
│   ├── budget/              昇腾卡时台账（预算护栏）
│   ├── skills/              技能蒸馏：轨迹 → Swarm Skill 卡
│   ├── real/                真实后端：PyTorch/torch_npu 训练作业
│   └── swarm/               Swarmflow 编排 + 真模型后端 + 引擎引导
├── examples/                自定义任务接入示例：digits_mlp_adapter.py（非 CIFAR）
├── swarmskills/             可发布团队技能包（标准 Swarm Skill 5 文件）
├── scripts/                 run_sim_demo / run_battery / run_baselines / run_burnin /
│                            run_engine_demo / run_engine_live / run_real_demo / skill_report
├── prompts/                 五 Agent 人格提示词
├── docs/                    架构、演示脚本、HiDevLab 排雷清单、extending.md（接入指南）
├── reports/battery/         量化证据（入库）
├── reports/baselines/       基线对照（4 策略 × 10 事故）
├── reports/real_*.json      昇腾真机实跑证据（2026-12-20 闭环）
├── reports/engine_live_*.json  真模型实跑证据
├── evidence/llm_calls_*.jsonl  真实模型调用日志（开源包内）
├── skills/ + skills_round1/  技能卡库与首轮快照（复利证据）
├── demo/index.html          离线单文件控制台（开源包内）
├── runs/                    运行产物（gitignore）
└── tests/                   69 个测试：协议/规则/闭环/台账/蒸馏/引擎/会诊/适配器
```

## 路线图

- [x] 确定性核心：模拟器 + 诊断 + 自愈 + 台账 + 蒸馏（可复现）
- [x] 量化证据：10 类事故 100% 自愈，1 轮收敛
- [x] JiuwenSwarm 集成层：Swarmflow 脚本 + 团队技能包 + Agent Skill 导出
- [x] 真引擎验证：openjiuwen Swarmflow 引擎五阶段跑通（59 测试）
- [x] 真模型验证：LLMBackend 接 DeepSeek 跑通五阶段，4 次真实调用留痕
- [x] 未知异常 LLM 会诊：R110 → diagnostician 真模型开方 → 技能卡固化 → 第二次免 LLM 复用
- [x] 昇腾实机：torch_npu 真机闭环——真实 CIFAR-10 训练 + 注入 + R109 自愈，best val_acc 0.8442
- [x] 通用化：作业协议 + 适配器注册表 + 自定义任务示例（digits8 MLP）+ CLI `python -m autolab run`
- [x] 开源工程化：GitHub Actions CI（pytest 69 + 靶场 10/10 + 基线断言 + 自定义适配器端到端）、GitHub Pages 在线控制台、Dockerfile
- [x] 在线控制台 v4：内置 JS 确定性核心（与 Python 引擎 23/23 场景逐 epoch 零偏差对拍）
- [ ] 渠道演示：飞书 HOTS——事故发生时你在睡觉，集群自己救

## 测试

```bash
python -m pytest          # 69 passed（需 pytest；或用 .venv）
```

Apache-2.0 · 比赛与演示材料见工作区根目录。
