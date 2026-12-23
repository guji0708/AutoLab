"""diagnosis —— 指标流规则诊断引擎（冷启动大脑的感知层）。"""
from .rules import DiagnosisEngine
from .taxonomy import ANOMALIES, severity_of, label_of

__all__ = ["DiagnosisEngine", "ANOMALIES", "severity_of", "label_of"]
