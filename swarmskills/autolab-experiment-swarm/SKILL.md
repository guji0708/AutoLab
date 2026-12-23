---
name: autolab-experiment-swarm
version: 1.0.0
author: AutoLab
description: |
  自我进化的 AI 研究员集群：一句实验目标接力完成方案设计、代码生成、
  昇腾算力调度、事故自愈与经验蒸馏。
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
    description: 解析实验意图，产出可执行 ExperimentSpec 并守住卡时预算
    purpose: 解析实验意图，产出可执行 ExperimentSpec 并守住卡时预算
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
    description: 调度昇腾算力执行训练作业，卡时唯一守门人
    purpose: 调度昇腾算力执行训练作业，卡时唯一守门人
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
   （模型/数据集/epochs/目标指标/卡时预算），核对台账余额，产出方案摘要。
2. **HITL 方案批准** — 用户确认方案与预算（一次性，答完即走）。
3. **algorithm-engineer 生成代码** — 真实后端：按窄域模板生成
   train.py 配置并 CPU 干跑自检（≤2 次自修）；模拟后端：跳过（确定性模板就绪）。
4. **experimenter 执行训练** — 卡时授权通过后启动作业；运行中投影
   卡时消耗，超限即升级 HITL。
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
| [bind.md](bind.md) | 卡时/token/轮次约束、行为边界、失败处理与降级 | 遇到限制、处理失败或需降级时 |
| [roles/*.md](roles/) | 五个角色的身份、成功标准、边界、输出格式、Inline Persona | 分派每个队友前 |
| [dependencies.yaml](dependencies.yaml) | 对 autolab 核心包与工具的依赖声明 | 启动时验证 |
