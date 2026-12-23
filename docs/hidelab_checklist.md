# HiDevLab 昇腾排雷 Checklist（AutoLab 抢跑期）

> 目标：第一次登录 HiDevLab 实例 → 30 分钟内完成环境探测 + autolab 仓库部署 + 单 epoch 校准。
> 原则：**昇腾卡时只花正式产出**；探测与校准合计 ≤ 0.5 卡时（70.2h 预算的零头）。

## 0. 登录与持久化纪律（0 卡时）

- [ ] 登录 hidevlab.huawei.com → 创建 NPU 实例（910B 优先；CANN 镜像选最新稳定版，记录版本号）
- [ ] 打开 Web-VSCode，确认完整 bash 终端可用
- [ ] **一切代码/数据只放 `/workspace/user_data`**（其余目录容器销毁即丢）

## 1. 环境探测（0 卡时，纯 CPU 侧命令）

逐条执行并截图存证（填入 DEVLOG）：

```bash
npu-smi info                                          # NPU 在位与驱动版本
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg  # CANN 版本（记下 version=…）
python --version                                      # 实例自带 Python 版本
pip --version
df -h /workspace/user_data                            # 持久化空间
```

## 2. torch_npu 安装（0 卡时，下载不烧卡）

1. 按 **torch_npu ↔ torch ↔ CANN 兼容矩阵** 选版本对（昇腾社区 "torch_npu 配套版本表"）：
   - 例：CANN 8.x ↔ torch 2.1/2.4 ↔ torch_npu 2.1/2.4 对应分支
2. `pip install torch`（aarch64 CPU 版即可，NPU 计算由 torch_npu 接管）
3. `pip install torch_npu`（或社区 whl 离线装）
4. 冒烟测试（**这步开始计时，预计 <0.05 卡时**）：

```bash
python -c "import torch, torch_npu; print(torch_npu.npu.is_available()); x=torch.randn(8,8).npu(); print((x@x).sum().item())"
```

成功标准：`True` + 一个标量输出。失败 → 记录报错全文，按版本矩阵换对（最多 3 次，超出即停下来找我）。

## 3. 仓库部署（0 卡时）

```bash
cd /workspace/user_data
# 上传 autolab 仓库（git clone 或 Web-VSCode 拖拽 zip 解压）
cd autolab
python -m pytest tests -q        # 53 项应全绿（核心零依赖，不需要 torch）
python autolab/real/npu_probe.py # 六步探针全过 = 环境就绪
```

## 4. 单 epoch 卡时校准（≈0.02–0.05 卡时，一次性）

```bash
python -m autolab.real.train --model resnet18 --dataset cifar10 --epochs 1 --batch 128
```

- 记录：单 epoch 墙钟 → 换算卡时（`card = 墙钟h × 1卡`），填入 `runs/ledger.jsonl` 初始校准行
- 同时确认：CIFAR-10 数据集下载（公网可达则直接下；不行则本地下好拖到 `/workspace/user_data/data`）
- 事件流 `runs/<run_id>/metrics.jsonl` 应有 epoch 级 metric/epoch_end 记录 → 证明协议在实机通

## 5. 完成判据（全部 ✅ 才算排雷成功）

| 判据 | 证据 |
|:---|:---|
| npu-smi 可见卡 | 截图 |
| torch_npu 张量试算通过 | 命令输出 |
| pytest 53 绿（实例内） | 终端截图 |
| npu_probe 六步全过 | 输出截图 |
| 单 epoch 校准卡时入账 | ledger 行 |

## 6. 已知风险与预案

| 风险 | 预案 |
|:---|:---|
| torch_npu 与 CANN 版本不匹配 | 按官方矩阵逐对试（≤3 次）；仍失败→改用实例自带预装框架（若有） |
| 公网下载慢/被限 | 本地下载 whl+数据集，Web-VSCode 拖拽上传 |
| 卡时意外消耗 | 全程只跑校准单 epoch；正式训练等 11.25 后 |
| 实例销毁丢环境 | 安装脚本化：`docs/hidelab_setup.sh`（把 pip 命令存成脚本，10 分钟重建） |

> 排雷完成后回填 DEVLOG.md，并把校准卡时同步进 `提交行动清单.md` 第三节。
