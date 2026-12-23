"""自然语言目标 → 实验规格字段（确定性解析，不绑定任何具体模型/数据集）。

只做"能确定抠出来"的字段：
    target_value / budget_card_hours / epochs / lr / batch_size
    model / dataset（先按已注册适配器的名字推断，再用常见中文句式兜底）

优先级：显式参数（args）> 目标句解析。没解析到的字段不返回，
由调用方用适配器 defaults 补齐 —— 绝不悄悄替换成某个固定值。
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_ACC_DEC = re.compile(
    r"(?:val_acc|accuracy|acc|精度|准确率)\s*(?:≥|>=|达到|到|=|:|：)?\s*(0\.\d+)", re.I)
_BUDGET = re.compile(r"(?:预算|budget)\s*[:：=为是]?\s*(\d+(?:\.\d+)?)", re.I)
_EPOCHS = re.compile(r"(?:epochs?\s*[:：=]?\s*(\d+)|(\d+)\s*(?:个)?\s*(?:epochs?|轮|ep))", re.I)
_LR = re.compile(r"(?:lr|学习率)\s*[:：=为]?\s*([0-9]+(?:\.[0-9]+)?(?:e[-+]?\d+)?)", re.I)
_BATCH = re.compile(r"batch(?:[_\s]*size)?\s*[:：=为]?\s*(\d+)", re.I)
# 常见中文句式："用 ViT 在 ImageNet 上训到 80%" / "训练一个 MLP"
_MODEL_ZH = re.compile(r"(?:用|使用|训练|训一个|训个)\s*([A-Za-z][A-Za-z0-9_\-]{1,24})\s*(?:模型)?\s*(?:在|于|on)?", re.I)
_MODEL_HEAD = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_\-]{1,24})\s*(?:模型)?\s*在", re.I)
_DATA_ZH = re.compile(r"(?:在|于|on)\s*([A-Za-z][A-Za-z0-9_\-]{1,24})\s*(?:上|数据集|数据)", re.I)

_NOISE = {"val", "acc", "epoch", "epochs", "lr", "batch", "size", "loss",
          "train", "test", "the", "a", "an", "of", "on", "in"}
_STOP_TOKENS = {"用", "在", "上", "把", "将", "到", "为", "和", "与", "的", "训练", "训"}


def _norm_name(name: str) -> str:
    return re.sub(r"[\s\-_/]", "", str(name).strip().lower())


def _match_known(text: str, known: Iterable[str]) -> Optional[str]:
    """在文本里找已注册的模型/数据集名（忽略大小写与 - _ 差异），最长优先。"""
    compact = _norm_name(text)
    best: Optional[str] = None
    best_len = 0
    for k in known:
        key = _norm_name(k)
        if key and key in compact and len(key) > best_len:
            best, best_len = k, len(key)
    return best


def _clean_token(tok: Optional[str]) -> Optional[str]:
    if not tok:
        return None
    t = tok.strip().strip("-_/")
    if not t or _norm_name(t) in _NOISE or t in _STOP_TOKENS:
        return None
    return _norm_name(t)


def parse_goal(goal: str, args: Optional[dict] = None, *,
               known_models: Optional[Iterable[str]] = None,
               known_datasets: Optional[Iterable[str]] = None) -> dict:
    """从一句中文/英文目标里解析 spec 字段（仅返回解析到的字段）。"""
    args = dict(args or {})
    g = goal or ""
    out: dict = {}
    params: dict = {}

    m = _PCT.search(g)
    if m:
        out["target_value"] = round(float(m.group(1)) / 100.0, 4)
    else:
        m = _ACC_DEC.search(g)
        if m:
            out["target_value"] = float(m.group(1))
    m = _BUDGET.search(g)
    if m:
        out["budget_card_hours"] = float(m.group(1))
    m = _EPOCHS.search(g)
    if m:
        out["epochs"] = int(m.group(1) or m.group(2))
    m = _LR.search(g)
    if m:
        params["lr"] = float(m.group(1))
    m = _BATCH.search(g)
    if m:
        params["batch_size"] = int(m.group(1))

    # 已注册名字优先；否则按常见句式兜底提取（可能是适配器不认识的名字 → 后续能力校验会明确报错）
    if known_models is None or known_datasets is None:
        try:
            from ..adapters import known_datasets as kd, known_models as km
            known_models = list(known_models) if known_models is not None else km()
            known_datasets = list(known_datasets) if known_datasets is not None else kd()
        except Exception:
            known_models = list(known_models or [])
            known_datasets = list(known_datasets or [])
    else:
        known_models, known_datasets = list(known_models), list(known_datasets)

    model = _match_known(g, known_models)
    if model is None:
        m = _MODEL_ZH.search(g) or _MODEL_HEAD.search(g)
        model = _clean_token(m.group(1)) if m else None
    dataset = _match_known(g, known_datasets)
    if dataset is None:
        m = _DATA_ZH.search(g)
        dataset = _clean_token(m.group(1)) if m else None
    if model:
        out["model"] = model.lower()
    if dataset:
        out["dataset"] = dataset.lower()

    # ---- 显式参数覆盖目标句解析 ----
    for key in ("model", "dataset"):
        v = args.get(key)
        if isinstance(v, str) and v.strip():
            out[key] = v.strip().lower()
    if args.get("target") is not None:
        out["target_value"] = float(args["target"])
    if args.get("target_value") is not None:
        out["target_value"] = float(args["target_value"])
    if args.get("budget") is not None:
        out["budget_card_hours"] = float(args["budget"])
    if args.get("budget_card_hours") is not None:
        out["budget_card_hours"] = float(args["budget_card_hours"])
    if args.get("epochs") is not None:
        out["epochs"] = int(args["epochs"])
    if args.get("lr") is not None:
        params["lr"] = float(args["lr"])
    if args.get("batch_size") is not None:
        params["batch_size"] = int(args["batch_size"])
    if params:
        out["params"] = params
    return out
