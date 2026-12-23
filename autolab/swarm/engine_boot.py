"""Swarmflow 引擎离线引导（绕过重型包初始化）。

openjiuwen.agent_teams/__init__ 会拉起整个 TeamAgent/RAG/MCP 框架（数十个
三方依赖）；而 workflow/engine 子包本身零 openjiuwen 内部依赖（刻意的业务
分层设计）。这里用带 __path__ 的模块桩替换两个重型父包，让引擎子模块按
正常路径导入、跳过重型初始化。

完整安装（pip install workswarm）时无需此桩 —— 本模块只为离线演示/测试
提供「pipeline 在真引擎上跑通」的证据，外部依赖仅需 aiofiles + pydantic。

用法::

    from autolab.swarm.engine_boot import engine_boot
    run_workflow, MockBackend = engine_boot()
"""
from __future__ import annotations

import sys
from pathlib import Path


def engine_boot():
    """返回 (run_workflow, MockBackend)；缺 openjiuwen 时抛 ImportError。"""
    import types

    import openjiuwen  # 轻量：仅 __version__

    sp = Path(openjiuwen.__file__).parent
    for name, rel in (
        ("openjiuwen.agent_teams", "agent_teams"),
        ("openjiuwen.agent_teams.workflow", "agent_teams" + "/workflow"),
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(sp / rel)]
            sys.modules[name] = mod
    from openjiuwen.agent_teams.workflow.engine.runner import run_workflow
    from openjiuwen.agent_teams.workflow.engine.backends.mock import MockBackend

    return run_workflow, MockBackend
