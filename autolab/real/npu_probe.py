"""昇腾环境探针 —— 11.14–16 排雷工具（提前建造）。

逐层报告：torch → torch_npu → 驱动(npu-smi) → CANN 版本 → NPU 张量试算。
用法：python -m autolab.real.npu_probe
"""
from __future__ import annotations

import importlib
import subprocess
import sys


def main() -> int:
    ok = True
    print("=" * 60)
    print("AutoLab 昇腾环境探针")
    print("=" * 60)

    # 1. Python
    print(f"[1] Python {sys.version.split()[0]} "
          f"({'OK 3.11-3.14' if (3, 11) <= sys.version_info[:2] <= (3, 14) else '不在官方支持区间'})")

    # 2. torch
    try:
        import torch
        print(f"[2] torch {torch.__version__} OK")
    except ImportError as e:
        print(f"[2] torch 缺失（pip install torch）: {e}")
        return 1

    # 3. torch_npu
    try:
        import torch_npu
        print(f"[3] torch_npu {getattr(torch_npu, '__version__', '?')} OK")
        avail = torch.npu.is_available()
        cnt = torch.npu.device_count() if avail else 0
        print(f"    npu.is_available={avail} device_count={cnt}")
        if not avail:
            ok = False
    except ImportError as e:
        print(f"[3] torch_npu 缺失（昇腾主路径不可用，将退化为 cuda/cpu）: {e}")
        torch_npu = None
        ok = False

    # 4. npu-smi 驱动层
    try:
        out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                             timeout=15)
        head = (out.stdout or out.stderr).strip().splitlines()
        print("[4] npu-smi info:")
        for line in head[:12]:
            print("    " + line)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[4] npu-smi 不可用: {e}")

    # 5. CANN 版本
    try:
        import acl  # noqa: F401  CANN ACL python 绑定（部分环境无）
        print("[5] acl 绑定存在")
    except ImportError:
        try:
            out = subprocess.run(["cat", "/usr/local/Ascend/ascend-toolkit/latest/"
                                           "version.cfg"], capture_output=True,
                                 text=True, timeout=5)
            print(f"[5] CANN version.cfg: {out.stdout.strip()[:200] or '未找到'}")
        except OSError:
            print("[5] CANN 版本：未知（Windows 开发机属正常，NPU 服务器上应可读到）")

    # 6. NPU 张量试算
    if torch_npu is not None and torch.npu.is_available():
        try:
            x = torch.randn(64, 64, device="npu")
            y = (x @ x).sum().item()
            print(f"[6] NPU 张量试算 OK（sum={y:.3f}）—— torch_npu 就绪")
        except Exception as e:
            print(f"[6] NPU 张量试算失败: {e}")
            ok = False

    print("=" * 60)
    print("结论：环境就绪" if ok else "结论：存在缺项，按上面编号逐层排查")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
