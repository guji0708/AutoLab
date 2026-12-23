# AutoLab 开发日志（DEVLOG）

> 本文件是持续开发的第一手证据：每次工作会话追加一条带日期的记录。
> （与 git 提交历史互为印证；即使不装 git，本文件也独立可查。）

## 2026-10-29（晚，第 1 次会话）——从零到"可验证 DEMO 级"

比《开发排期》原计划的 11.11 抢跑线提前 13 天开工。

**环境（21:00）**
- Python 3.12.15 venv（uv 0.13.0）；核心包坚持零第三方依赖
- pytest 9.2.0；openjiuwen 0.1.19（--no-deps，引擎源码研读用）

**确定性核心（21:10–21:40）**
- `autolab/core/types.py`：三消息协议（MetricEvent/DiagnosisEvent/HealingAction）
  ——模拟器与真实 torch_npu 作业同构的关键
- `autolab/simulator/`：参数化训练曲线 + 10 类事故注入（确定性、可复现）
- `autolab/diagnosis/`：13 类异常分类 + 规则引擎（R1xx 损失族 / R2xx 系统族）
- `autolab/healing/`：处置手册（含加强配方）+ 自愈监督器主循环

**全链路组件（21:40–22:00）**
- `autolab/budget/ledger.py`：昇腾卡时台账（70h 预算 + 0.9 安全帽 + HITL 升级）
- `autolab/skills/distiller.py`：轨迹 → Swarm Skill 卡（JSON + SKILL.md 双格式）
- `autolab/real/train.py`：PyTorch + torch_npu 真实后端（同协议、检查点回滚、
  卡时只在 NPU 墙钟上记账）；`real/npu_probe.py` 昇腾环境六步探针

**自愈闭环排错（22:00–22:40）——当晚最关键的攻坚**
- 根因"快照中毒"：事故 epoch 的快照含损伤态，回滚即恢复事故 →
  修复=快照剥离基础设施键 + playbook 显式传回滚目标 epoch
- 规则护栏三连修：R106 震荡加方向翻转数、R104 平台加平直判据、R108 停滞加增益护栏
- 结果：**10 类注入事故自愈率 100%，平均 1 轮**

**测试与量化证据（22:40–23:10）**
- 47 项测试全绿（协议/规则/闭环/台账/蒸馏）
- `scripts/run_battery.py` 官方靶场：`reports/battery/` 落盘 10 份完整时间线
  + `_summary.json`（自愈率/承诺对照/台账余额）

**Swarmflow 集成层（23:10–23:40）**
- 精读 openjiuwen 引擎源码对齐真实 API（`phase/log` 为同步函数等关键差异）
- `autolab/swarm/pipeline.py`：五阶段编排（设计→HITL→编码→执行→报告→蒸馏）
- `swarmskills/autolab-experiment-swarm/`：标准团队技能包 5 文件
- `prompts/`：五 Agent 人格提示词（JiuwenSwarm 会话内直接可用）

**真引擎验证（23:40–00:00）**
- `autolab/swarm/engine_boot.py`：模块桩直达业务无关引擎子包（离线零网络）
- `scripts/run_engine_demo.py`：pipeline 在 openjiuwen Swarmflow 引擎上完整
  跑通五阶段——引擎日志可见 agent 调用签名与 HITL 会话调度
- 测试 53/53；文档：README / docs/architecture.md / docs/demo_script.md

**当晚量化成绩**
| 项 | 值 |
|:---|:---|
| 事故自愈率 | 10/10 = 100%（承诺 ≥80%） |
| 平均自愈轮数 | 1.0（上限 3） |
| 单次实验卡时 | 0.24–0.28 h |
| 测试 | 53/53 通过 |
| 台账 | 70h → 67.005h（全程记账） |

**遗留（下一步）**
- [ ] git 仓库 + 首提交（用户选择便携 MinGit 方案，下载中）
- [ ] jiuwenswarm 集群实跑（待模型 API key）
- [ ] 飞书渠道 HITL 实拍
- [ ] 昇腾实机（12 月主战场，按排期 11.14–11.16 排雷）

## 2026-10-30（下午，第 2 次会话）——官方 PPTX 提交主件

- 下载并解析官方提交模板（7 页）与官方评分标准（四维：项目运行/创新/影响/主题一致）
- `submission/fill_template_v2.py`：按官方模板逐字段生成提交 PPTX，
  设计系统（海军蓝+华为红）与结构化信息卡
- v3 扩至 **11 页**（原 8 页 + DEMO 分镜 + 自进化机制 + 量化承诺与排期），
  每页对准一个评分维度；官方附录 3 页原样保留
- `submission/verify_submission.py`：结构校验（页序/必填字段/关键词/空页）→ PASS
- 几何审计（越界+溢出粗估）issues=0
- 官网情报：314 团队 / 777 报名；创意提交截止 2026-11-10（剩 11 天）
- 产出：`submission/AutoLab_创意提交_官方模板_v3.pptx`

**遗留（下一步）**
- [ ] 用户视觉过目 v3（沙箱无法渲染缩略图，需人眼）
- [ ] git 仓库 + 首提交（网络装机失败，待用户手动安装）
- [ ] 按官方模板口径回改 AutoLab_创意提交材料.md（对齐措辞）
- [ ] 11.08 前完成提交（预留 2 天缓冲）

## 2026-10-30 下午：提交主件 v4 纯故事版
- 按用户反馈推翻 11 页评分应答版，重写 fill_template_v4.py：9 页纯故事线（封面→创意→原理→DEMO→00:41事故→技能复利→数字→可复现证据→End）
- 修模板残留：S2/S3 官方占位形状（副标题 1/连接符/旧容器）未杀净致叠印，kill 列表改为真实形状名后全清
- 修 PPTX 保存重名警告：改为先追加全部新页、最后 delete_slides 附录（partname 从 8 起步不再撞 End 页 slide7.xml）
- verify_submission.py + 几何审计双 PASS：9 页零越界零空页零占位残留
- 产出 submission/AutoLab_创意提交_纯故事版_v4.pptx（提交主件）

## 2026-10-30 傍晚：提交主件 v5 轻量版
- 用户反馈 v4 每页信息过载（视觉疲劳）→ 重写 fill_template_v5.py：12 页一页一事，字号全面调大（标题 20pt/正文 13.5pt），每页元素均值 12.8 个（v4 约 18-25）
- 排错：模板默认母版仅 1 布局 slide_layouts[5] 越界 → 用 End 页空白布局 _LAYOUT 追加新页；官方字段名（创意描述/应用场景/方案详情/方案优势/技术依赖）显式入页，verify 升级为逐页字段校验
- 产出 submission/AutoLab_创意提交_轻量版_v5.pptx（12 页，verify PASS，几何审计 0 issue）

## 2026-11-09：DEMO 阶段四件套交付

- **可运行 DEMO**：`submission/DEMO_提交包/01_可运行DEMO/index.html` 单文件离线控制台
  （内置 139 条事件回放、loss/acc 双曲线、事件流着色、五 Agent 状态、技能库、卡时台账、
  「自动演示（含讲解字幕）」9 条 caption、拖入 JSON 回放任意运行）；
  `code_autolab/` 94 文件（含 `skills_round1/` 首轮快照，供 diff 复利证据）。
- **视频**：`02_Demo视频/分镜与旁白.md`（2:50、7 段分镜、逐字旁白、降级预案）；成片待复赛期真卡录制。
- **答辩 PPT**：`03_答辩PPT/AutoLab_答辩PPT.pptx`（12 页深色 16:9，几何审计 0 issue）。
- **技术报告**：`04_技术报告/AutoLab_技术报告.docx`（155 段 / 13 表，check_office verdict=pass）。
- **打包**：`submission/AutoLab_DEMO_submission_v1.zip`（102 项、0.66 MB、testzip OK、0 垃圾条目）。
- **工具链**：`submission/tools/{build_console.py, build_deck.py, build_report.py, audit_deck.py, zip_package.py}`；
  `_fix_quotes.py` 修正「中文引号写成 ASCII 双引号导致 SyntaxError」的批量问题（含误伤代码行回修）。
- **代码修补（本轮）**：`MetricEvent` 的 epoch/step/phase/loss 改为带默认值，修复真实后端 info/error
  事件构造 `TypeError: missing 3 required positional arguments`；`ledger.commit` 时间戳改用真实墙钟
  （原先误用实验时间轴，写出 T+49xxxx 垃圾时间）。
