"""算力预算台账 —— 算力预算（小时）是 AutoLab 的一等公民。

原则：开跑前授权，收工后记账；护栏拦在人类面前而不是算力浪费之后。
台账为 JSONL 追加写，天然可审计（交给技能管家与报告引用）。
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Tuple

from ..core.types import ExperimentSpec

DEFAULT_TOTAL_BUDGET = 70.0  # 默认算力预算总额（小时）


class CardHourLedger:
    def __init__(self, path: str, total_budget: float = DEFAULT_TOTAL_BUDGET,
                 safety: float = 0.9):
        self.path = path
        self.total_budget = float(total_budget)
        self.safety = float(safety)
        self.used = 0.0
        self._entries: list[dict] = []
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._entries.append(rec)
                self.used += float(rec.get("actual", 0.0) or 0.0)

    # ------------------------------------------------------------------
    def remaining(self) -> float:
        return max(0.0, self.total_budget - self.used)

    def authorize(self, spec: ExperimentSpec) -> Tuple[bool, str]:
        """开工授权：单次实验预算必须小于剩余预算（含安全余量）。"""
        remaining = self.remaining()
        safe_cap = remaining * self.safety
        if spec.budget_card_hours <= 0:
            return False, f"实验预算非法：{spec.budget_card_hours} h"
        if spec.budget_card_hours > remaining:
            return False, (f"实验预算 {spec.budget_card_hours:.2f}h 超过剩余预算 "
                           f"{remaining:.2f}h（总预算 {self.total_budget:.0f}h，"
                           f"已用 {self.used:.2f}h）")
        if spec.budget_card_hours > safe_cap:
            return False, (f"实验预算 {spec.budget_card_hours:.2f}h 超出安全余量线 "
                           f"{safe_cap:.2f}h（剩余 {remaining:.2f}h），需人工确认")
        return True, f"授权 {spec.budget_card_hours:.2f}h / 剩余 {remaining:.2f}h"

    def commit(self, run_id: str, card_hours: float, note: str = "") -> dict:
        rec = {"ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "run_id": run_id, "actual": round(float(card_hours), 4),
               "note": note}
        self._entries.append(rec)
        self.used += rec["actual"]
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def entries(self) -> list[dict]:
        return list(self._entries)

    def summary(self) -> dict:
        return {"total_budget": self.total_budget, "used": round(self.used, 4),
                "remaining": round(self.remaining(), 4), "runs": len(self._entries)}
