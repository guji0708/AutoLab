---
name: autolab-experiment-swarm
version: 1.0.1
author: AutoLab
description: |
  自我进化的 AI 研究员集群：一句实验目标接力完成方案设计、代码生成、
  昇腾算力调度、事故自愈与经验蒸馏。
  可整体作为 Swarm Skill 运行，也可只复用其中的确定性自愈内核（13 条规则 +
  处置手册 + 预算台账 + 技能蒸馏），或通过 7 成员作业协议适配器接入自己的训练任务。
  Use when 需要 PyTorch/torch_npu 训练实验无人值守执行并沉淀调参经验。
  Do NOT use for 不涉及模型训练的普通编码或文档任务。
kind: swarm-skill
tags:
  - 科研
  - 机器学习实验
  - 自愈
  - 昇腾
  - openJiuwen
roles:
  - id: chief-scientist
    name: 首席科学家
    kind: ai_agent
    description: 解析实验意图，产出可执行 ExperimentSpec 并守住算力预算
    purpose: 解析实验意图，产出可执行 ExperimentSpec 并守住算力预算
    skills: []
    tools: []
  - id: algorithm-engineer
    name: 算法工程师
    kind: ai_agent
    description: 生成 PyTorch+torch_npu 训练代码并沙箱干跑自检
    purpose: 生成 PyTorch+torch_npu 训练代码并沙箱干跑自检
    skills: []
    tools: []
  - id: experimenter
    name: 实验员
    kind: ai_agent
    description: 调度昇腾算力执行训练作业，预算唯一守门人
    purpose: 调度昇腾算力执行训练作业，预算唯一守门人
    skills: []
    tools: []
  - id: diagnostician
    name: 诊断医生
    kind: ai_agent
    description: 监控指标流，规则首诊加 LLM 会诊，开出处置处方
    purpose: 监控指标流，规则首诊加 LLM 会诊，开出处置处方
    skills: []
    tools: []
  - id: skill-keeper
    name: 技能管家
    kind: ai_agent
    description: 把实验轨迹蒸馏成可复用 Swarm Skill 并持续进化
    purpose: 把实验轨迹蒸馏成可复用 Swarm Skill 并持续进化
    skills: []
    tools: []
---

# AutoLab 实验集群技能

把一次优秀的「AI 研究团队协作」沉淀为可复用 SOP：五个专业角色接力完成
机器学习实验全生命周期，事故自愈，经验资产化，集群越用越强。

## Workflow

0. **预检：检查依赖** — 读取 [dependencies.yaml](dependencies.yaml) 并验证
   autolab 核心包可用（`python -c "import autolab"`）。缺失则提示用户安装
   （`pip install -e <autolab 仓库路径>`），用户决定是否继续。
1. **chief-scientist 解析意图** — 用户一句话 → 结构化 ExperimentSpec
   （模型/数据集/epochs/目标指标/算力预算），核对台账余额，产出方案摘要。
2. **HITL 方案批准** — 用户确认方案与预算（一次性，答完即走）。
3. **algorithm-engineer 生成代码** — 真实后端：按窄域模板生成
   train.py 配置并 CPU 干跑自检（≤2 次自修）；模拟后端：跳过（确定性模板就绪）。
4. **experimenter 执行训练** — 预算授权通过后启动作业；运行中投影
   预算消耗，超限即升级 HITL。
5. **diagnostician 途中自愈** — 规则引擎首诊（R1xx/R2xx），疑难或两轮
   无效时 LLM 会诊；处置后观察 ≥2 epoch 再离场。
6. **skill-keeper 蒸馏经验** — 轨迹 → 技能卡（version+1、stats 累计），
   高频实战动作前插 instructions（文本梯度）。

## Roles

| id | Purpose | When dispatched | Input | Key dependencies | Role file |
|---|---------|----------------|-------|-----------------|-----------|
| chief-scientist | 意图→方案→分解 | 每次运行 | 用户目标+台账 | — | [roles/chief-scientist.md](roles/chief-scientist.md) |
| algorithm-engineer | 训练代码生成 | 真实后端编码阶段 | ExperimentSpec | — | [roles/algorithm-engineer.md](roles/algorithm-engineer.md) |
| experimenter | 算力调度守门 | 执行阶段 | ExperimentSpec+授权 | — | [roles/experimenter.md](roles/experimenter.md) |
| diagnostician | 诊断与处方 | 训练全程（事件驱动） | 指标流+诊断事件 | — | [roles/diagnostician.md](roles/diagnostician.md) |
| skill-keeper | 经验蒸馏 | 收工后 | RunReport | — | [roles/skill-keeper.md](roles/skill-keeper.md) |

> 在分派每个队友之前，读取对应的角色文件并提取 `## Inline Persona for Teammate`
> 部分，直接粘贴到分派提示词中。

## Files

| File | What it contains | When to read |
|------|------------------|--------------|
| [workflow.md](workflow.md) | Mermaid 流程图、阶段协议、自愈闭环与验收标准 | 首次分派前 — 完整执行手册 |
| [bind.md](bind.md) | 预算/token/轮次约束、行为边界、失败处理与降级 | 遇到限制、处理失败或需降级时 |
| [roles/*.md](roles/) | 五个角色的身份、成功标准、边界、输出格式、Inline Persona | 分派每个队友前 |
| [dependencies.yaml](dependencies.yaml) | 对 autolab 核心包与工具的依赖声明 | 启动时验证 |

## 通用复用指南（把自愈闭环接到你自己的任务）

这套技能不是只能跑 ResNet18 / CIFAR-10 的演示：五个角色（SOP 层）与确定性内核
（`autolab` 包，Apache-2.0）解耦，可按三种粒度复用。

### 方式 A · 整体当 Swarm Skill 用

按本文件 `## Workflow` 七步执行即可；适合"给一句话目标，让集群无人值守跑完一次训练"。

### 方式 B · 只复用确定性内核（嵌进已有训练流水线）

`autolab` 里的以下组件均为纯 Python、无 LLM 依赖，可独立 import 后嵌进任何脚本：

| 组件 | 模块 | 作用 |
|---|---|---|
| `DiagnosisEngine` | `autolab.diagnosis.rules` | 13 条规则诊断：R101–R110 训练异常（NaN/爆炸/发散/平台/震荡/过拟合/停滞/骤降/未知异常等）、R201–R204 资源与管道异常（OOM/数据管道停滞/指标流静默/检查点损坏）、R3xx 兜底 |
| `Playbook` | `autolab.healing.playbook` | 处置手册：rollback / adjust_lr / restart / kill_resume / hitl…（最小伤害原则） |
| `CardHourLedger` | `autolab.budget.ledger` | 预算台账：预授权 → 记账 → 投影超限拦截；JSONL 可审计 |
| `SkillDistiller` | `autolab.skills.distiller` | 轨迹 → 版本化技能卡（stats 累计、文本梯度、provenance 可追溯） |
| `HealingSupervisor` | `autolab.healing.supervisor` | 串起上面四者的监督器（可替换你自己的回调/存储） |

LLM 只负责"出方案 / 写代码 / 疑难会诊"，挂了不影响确定性兜底（`--no-heal` 与
LLM 失联降级均验证过）。

### 方式 C · 接入自己的作业系统（换后端 / 换任务）

- 作业协议 7 成员：`start / poll / apply / result / is_done / failed / capabilities`
- 注册适配器：`--adapter path/to/your_adapter.py`，或环境变量 `AUTOLAB_ADAPTERS`（重复加载幂等）
- 适配器需用 `register_job` 声明支持的 `models` / `datasets`；越界任务会被明确拒绝并提示接入方式，
  不会静默替换你的模型或数据集
- 最小可抄模板：仓库 `examples/digits_mlp_adapter.py`（纯标准库 8×8 数字 MLP）——
  `--inject lr_spike:4` 下 R109 → rollback → 0.932 达标（`--no-heal` 对照 0.856 停在 hitl_pending）

## 快速开始（3 条命令，约 1 分钟）

```bash
git clone https://github.com/guji0708/AutoLab.git && cd AutoLab
python -m autolab adapters
python -m autolab run --goal "用 ResNet18 在 CIFAR-10 上训到 90%，预算 1.5 小时" --inject loss_explosion:6 --save-report report.json
```

零安装体验：在线控制台 v4（浏览器内嵌与 Python 引擎逐 epoch 一致的确定性内核）
<https://guji0708.github.io/AutoLab/>

## 实战验证（可复核）

- 10 类事故靶场 10/10 自愈；策略基线对照：no_heal 4/10、blind_restart 9/10、rollback_only 7/10
- 昇腾 910 真机（TorchNPU 2.14.0）：注入 lr×20 → R109 → 回滚 → best val_acc 0.8442；`--no-heal` 对照 0.4166
- 未知异常 LLM 会诊 → 处方固化进技能卡 → 第二次同异常免 LLM 调用
- 真实 JiuwenSwarm 团队会话内运行完成（4 Agent / 95,985 tokens / 611 s / best 0.9437）
- 69 项 pytest 全绿；JS/Python 双引擎 23 场景逐 epoch 偏差为 0

## 链接与许可

- 源码仓库（Apache-2.0）：<https://github.com/guji0708/AutoLab>
- 在线控制台：<https://guji0708.github.io/AutoLab/>
- 问题反馈：<https://github.com/guji0708/AutoLab/issues>
