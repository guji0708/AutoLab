"""pytest 沙箱适配。

本仓库在 DSH workspace-write 沙箱下开发：沙箱拒绝目录删除（rmtree/rmdir），
而 pytest 默认 tmp_path 靠"会话开始清空 basetemp"运转，必撞权限墙。
这里用"只建不删、每次唯一新目录"的策略替换 tmp_path——
留下的目录在 runs/t/ 下（已 gitignore），开发机上随手可清。
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRATCH = _REPO_ROOT / "runs" / "t"


@pytest.fixture
def tmp_path():
    d = _SCRATCH / f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
    d.mkdir(parents=True, exist_ok=True)
    return d
