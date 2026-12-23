"""simulator —— 确定性训练模拟器与 10 类事故注入。"""
from .incidents import INCIDENT_LIBRARY, resolve_incidents
from .train_sim import SimulatedTrainingJob

__all__ = ["INCIDENT_LIBRARY", "resolve_incidents", "SimulatedTrainingJob"]
