"""CIFAR-10 数据加载（纯 stdlib + torch，不依赖 torchvision）。

真实后端只需要 torch / torch_npu；数据从官方 python 版压缩包下载并解析，
缓存在 run_dir 下（已存在则不重复下载）。
"""
from __future__ import annotations

import os
import pickle
import tarfile
import urllib.request

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
_MIN_TGZ = 150_000_000


def ensure_cifar10(root: str, log=None) -> str:
    """确保 CIFAR-10 已解压到 root/cifar-10-batches-py，返回目录路径。"""
    d = os.path.join(root, "cifar-10-batches-py")
    if os.path.isfile(os.path.join(d, "data_batch_1")):
        return d
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.isfile(tgz) or os.path.getsize(tgz) < _MIN_TGZ:
        if log:
            log(f"下载 CIFAR-10 → {tgz}（约 170MB，仅首次）")
        urllib.request.urlretrieve(URL, tgz)
    if log:
        log("解压 CIFAR-10")
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(root)
    return d


def load_cifar10(root: str, n_val: int = 5000, log=None):
    """返回 (x_train, y_train, x_val, y_val)：uint8 NCHW 张量 + long 标签。"""
    import torch
    d = ensure_cifar10(root, log=log)
    xs, ys = [], []
    for i in range(1, 6):
        with open(os.path.join(d, f"data_batch_{i}"), "rb") as fh:
            b = pickle.load(fh, encoding="bytes")
        xs.append(torch.tensor(b[b"data"]).view(-1, 3, 32, 32))
        ys.append(torch.tensor(b[b"labels"], dtype=torch.long))
    x = torch.cat(xs)
    y = torch.cat(ys)
    return x[:-n_val], y[:-n_val], x[-n_val:], y[-n_val:]


def normalize(x_uint8, device):
    """uint8 [0,255] → 归一化 float 张量。"""
    import torch
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x_uint8.to(device).float() / 255.0 - m) / s
