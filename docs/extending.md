# 接入你自己的任务 —— AutoLab 适配器开发指南

> AutoLab 的确定性核心（监督器 / 诊断规则 / 处置手册 / 卡时台账 / 技能蒸馏）
> 不认识 "ResNet" 或 "CIFAR"，只认识一份**作业协议**。
> 写一个适配器把自有训练循环包一层，就能获得同一套 7×24 值守、事故自愈、
> 预算护栏与技能复利 —— 你的任务不必是 ResNet18 / CIFAR-10。

## 1. 内置后端能跑什么（能力边界是显式声明的）

| kind | 说明 | models | datasets | 自动选用 |
|:---|:---|:---|:---|:---|
| `sim` | 零依赖模拟靶场（CIFAR-10 量级曲线，10 类事故可注入） | resnet18 | cifar10 | 是（兜底） |
| `real` | 真实 PyTorch 训练（torch_npu → cuda → cpu；昇腾 NPU 才计卡时） | resnet18 | cifar10 | 否（需 `--backend real`） |
| `digits_mlp` | 示例插件：8×8 合成数字 + 两层 MLP（纯标准库） | mlp | digits8 | 是 |

用户目标若超出所选后端的能力（例如"用 ViT 在 ImageNet 上训到 80%"，而只有
`sim` 支持 `resnet18/cifar10`），AutoLab 会**明确拒绝并给出指引**，而不是悄悄把
你的任务替换成它自己的例子：

```
$ python -m autolab run --goal "用 ViT 在 ImageNet 上训到 80%，预算 3 卡时"
[autolab] ✗ 后端 sim（模拟靶场…）不支持：model='vit'（支持：['resnet18']）；
dataset='imagenet'（支持：['cifar10']）。可修改 --goal 或 --model/--dataset
指向受支持的任务，或接入自己的适配器（docs/extending.md）
```

## 2. 两步接入

### 第 1 步：实现作业协议（`autolab/core/protocol.py`，7 个成员）

```python
from autolab.core.types import (ExperimentSpec, HealingAction, MetricEvent,
                                KIND_METRIC, KIND_EPOCH_END, KIND_CONTROL)

class MyJob:
    backend = "my_job"                      # 与 register_job 的 kind 一致

    def start(self, spec: ExperimentSpec) -> None:
        # 初始化：随机种子 spec.seed、超参 spec.params、事故 spec.incidents
        # 读 spec.model / spec.dataset / spec.epochs / spec.target_value
        ...

    def poll(self) -> list[MetricEvent]:
        # 推进一个 epoch（阻塞），返回本次新增事件：
        #   train: KIND_METRIC(phase="train", loss=..., lr=...)
        #   val  : KIND_METRIC(phase="val",  loss=..., acc=...)
        #   epoch 收尾: KIND_EPOCH_END（检查点已保存）
        # 作业死亡发 KIND_ERROR(code="OOM"/"JOB_DIED"/...)；
        # 长时间无事件由诊断引擎 R203 心跳规则兜底（真实后端还会自己发心跳）。
        ...

    def apply(self, action: HealingAction) -> None:
        # kind ∈ {rollback, adjust, restart, kill_resume, abort}
        # rollback: params["epoch"] 回滚到该检查点并从 epoch+1 续训
        # adjust  : lr_factor / lr_set / grad_clip / ...；不支持的参数安静忽略
        # 最好发一条 KIND_CONTROL 事件作为回执
        ...

    def result(self) -> dict:
        # status / final_val_acc / best_val_acc / target_met / epochs_done /
        # card_hours / wall_sim_s / dead_reason
        ...

    def is_done(self) -> bool: ...
    def failed(self) -> bool: ...

    def capabilities(self) -> dict:
        # {"rollback": True, "adjust": True, "restart": True, "kill_resume": True,
        #  "device": "cpu", "models": ["my_model"], "datasets": ["my_data"]}
        ...
```

字段语义与参考实现：

- `simulator/train_sim.py` —— 零依赖模拟靶场（曲线 + 10 类事故注入 + 假死/恢复）
- `real/train.py` —— 真实 PyTorch / torch_npu 后端（检查点、控制文件、心跳）
- `examples/digits_mlp_adapter.py` —— 最小可用示例（纯标准库）

### 第 2 步：注册 + 运行

```python
# my_job_adapter.py
from autolab.adapters import register_job

register_job(
    "my_job", lambda **kw: MyJob(),
    label="我的任务：MLP on my_data",
    models=("my_model",), datasets=("my_data",),
    defaults={"model": "my_model", "dataset": "my_data", "epochs": 20,
              "target_value": 0.90, "budget_card_hours": 1.0,
              "params": {"lr": 0.01, "batch_size": 64}},
    # auto=False → 目标句里出现 my_model/my_data 时自动选中（默认 True）
)
```

运行（二选一）：

```bash
# ① 临时加载插件文件
python -m autolab run --adapter my_job_adapter.py \
    --goal "用 my_model 在 my_data 上训到 90%，预算 1 卡时"

# ② 设环境变量，之后任意入口（包括 Swarmflow pipeline）都能用 --backend my_job
export AUTOLAB_ADAPTERS=/abs/path/my_job_adapter.py      # Windows: ; 分隔
python -m autolab adapters                               # 应看到 my_job
```

## 3. 完整示例：8×8 数字 + 两层 MLP（与 CIFAR 无关）

`examples/digits_mlp_adapter.py`：纯标准库实现的数据集（10 个 8×8 字形模板 +
平移/像素噪声）、两层 MLP（64→32→10，tanh + softmax）、SGD + 梯度裁剪，
支持事故注入 `{"type": "lr_spike", "at_epoch": N, "lr_mult": X}`（模拟"重启时把
学习率配错"，真实改 lr，真实发散）。

```bash
# 自愈：第 5 个 epoch 注入 lr×15 → 真实训练发散 → R109 → 回滚 → 恢复达标
python -m autolab run --adapter examples/digits_mlp_adapter.py \
    --goal "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时" --inject lr_spike:4 \
    --save-report reports/custom_digits_heal.json

# 对照：同一注入关闭自愈 → hitl_pending 停机，精度停在骤降前
python -m autolab run --adapter examples/digits_mlp_adapter.py \
    --goal "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时" --inject lr_spike:4 --no-heal
```

实测（2026-12-23，本机 CPU，约 1.5 秒）：

| | 有自愈（默认） | `--no-heal` 对照 |
|:---|:---|:---|
| 结局 | **success**，best val_acc **0.932**（目标 0.92） | hitl_pending 停机，best 0.856 |
| 诊断/处置 | R109 acc_collapse（epoch 4 精度骤降）→ `rollback epoch=3` | R109 命中但自愈关闭 → 升级 HITL |
| 自愈轮数 | 1 轮 | 0 轮 |

**和 ResNet18/CIFAR-10 演示完全无关的任务，走的是同一套 R109 规则、同一份处置
手册、同一个监督器、同一套台账与蒸馏。** 这就是"不是只能跑我们的例子"的证明。

## 4. 不想改训练循环？包一层就行

如果你的训练脚本是独立的子进程（或者是别的框架），只要让适配器：

1. 启动作业，把指标追加写进 JSONL（`MetricEvent.to_json()` 一行一条）；
2. `poll()` 读新行返回；
3. `apply(action)` 往控制文件写指令（或发信号），训练脚本每步读一下并执行；
4. 每 epoch 落一个检查点；回滚 = 载入指定 epoch 检查点。

`autolab/real/train.py` 使用的就是这套"协议三件套：指标流 JSONL + control.json
+ 每 epoch ckpt"，可对照抄。

## 5. 命令行速查

```bash
python -m autolab adapters                 # 列出后端：kind / models / datasets / 来源
python -m autolab run --goal "..."         # 目标 → 规则解析 → 能力校验 → 闭环 → 报告
  --adapter PATH         加载插件文件（可重复）
  --backend KIND         强制后端（默认按目标里的 model/dataset 自动选，兜底 sim）
  --model/--dataset/--target/--budget/--epochs/--lr/--batch-size   显式覆盖
  --inject TYPE:EPOCH[:k=v]   事故注入（可重复）
  --incidents loss_explosion   sim 靶场事故名简写（10 类见 simulator/incidents.py）
  --no-heal              关闭自愈（对照，max_heal_rounds=0）
  --rounds N             最大自愈轮数（默认 3）
  --ledger PATH          卡时台账（默认 <repo>/runs/ledger.jsonl；空串=不记账）
  --skills-dir PATH      技能库目录（默认 <repo>/skills）
  --no-distill           不蒸馏技能卡
  --save-report PATH     保存完整报告 JSON（含 timeline / diagnoses / actions）
  --verbose              打印完整指标流
```

目标句解析是确定性的（`autolab/core/goal.py`）：识别 `xx%` / `≥0.9x` 目标值、
`预算 N`、`N 个 epoch`、`lr=..`、`batch=..`，以及已注册的模型/数据集名（忽略
大小写与 `-`/`_` 差异）；常见中文句式（"用 X 在 Y 上"）里的未知名字会如实填入，
交给能力校验报错。在 Swarmflow 五 Agent 模式下，同一份解析是"LLM 失联"时的
确定性兜底，并会把后端能力清单写进首席科学家的提示词。

## 6. 关于事故注入（适配器自己解释）

`ExperimentSpec.incidents` 是 `[{"type": ..., "at_epoch": N, ...}]`；**怎么注入由
适配器实现**——`sim` 支持 10 类库（`simulator/incidents.py`），`real` 支持
`lr_spike`（真改 lr），`digits_mlp` 支持 `lr_spike`。未知类型只提示、不报错。

## 7. 常见问题

- **为什么我的 job 报了诊断？** 规则阈值是通用的（`diagnosis/rules.py`），例如
  R109：相邻两次 val 的 acc 跌 >0.10；R102：train loss > 3× 前 5 均值且 >1.5。
  val 事件记得填 `acc`（0–1），train 事件填 `loss`。
- **想加一条新规则 / 新异常？** `diagnosis/taxonomy.py` 加条目 →
  `diagnosis/rules.py` 加规则并登记 `_rule_of` → `healing/playbook.py` 给处方。
- **未知异常怎么走 LLM 会诊？** 规则层没登记的异常会升级 HITL；在 Swarmflow
  模式下 `HealingSupervisor(consult=...)` 会把处方交给诊断医生 Agent，并把
  处方固化进 `skills/skill_<anomaly>.json` 的 `learned_action`，下次免 LLM 复用。
- **不想污染技能库？** `--skills-dir` 指到自己的目录。
