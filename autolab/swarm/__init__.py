"""AutoLab × JiuwenSwarm 集成层。

- pipeline.py     Swarmflow 脚本（META + async run），集群内执行
- 无 jiuwenswarm 时 pipeline 以 --offline 模式驱动确定性核心
"""
from .pipeline import META, run  # noqa: F401
