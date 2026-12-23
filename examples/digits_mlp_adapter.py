"""示例适配器：把"自己的任务"接进 AutoLab 自愈引擎（纯标准库，零依赖）。

任务：8×8 合成数字（digits8）上训练两层 MLP（64→24→10，tanh + softmax）。
它和 AutoLab 自带的 ResNet18 / CIFAR-10 演示毫无关系 —— 用于证明：
任何按「作业协议」（autolab/core/protocol.py）实现的训练脚本，都能被同一套
监督器 / 诊断规则（13 条 R1xx-R2xx）/ 处置手册 / 卡时台账 / 技能蒸馏接管。

支持的事故注入（ExperimentSpec.incidents）：
    {"type": "lr_spike", "at_epoch": 3, "lr_mult": 15}   第 3 个 epoch 起 lr×15
        （模拟"重启时把学习率配错"）→ 真实梯度训练发散 → 规则层命中 R109/R102
        → 手册开方（回滚 / 调 lr）→ 恢复达标。

用法：
    python -m autolab run --adapter examples/digits_mlp_adapter.py \
        --goal "用 MLP 在 digits8 上训到 92%，预算 0.5 卡时" \
        --inject lr_spike:3 --save-report reports/custom_digits.json
    # 或：把本目录加入 AUTOLAB_ADAPTERS 环境变量，之后 --backend digits_mlp 可用
"""
from __future__ import annotations

import copy
import math
import random
import time
from operator import mul

from autolab.adapters import register_job
from autolab.core.types import (ExperimentSpec, HealingAction, MetricEvent,
                                KIND_CONTROL, KIND_EPOCH_END, KIND_ERROR,
                                KIND_INFO, KIND_METRIC)

# ---- 8×8 数字字形模板（人工画的 10 个 0-9 像素字形）--------------------------
_GLYPHS: dict[int, list[str]] = {
    0: ["..####..", ".#....#.", ".#....#.", ".#....#.",
        ".#....#.", ".#....#.", ".#....#.", "..####.."],
    1: ["...##...", "..###...", "...##...", "...##...",
        "...##...", "...##...", "...##...", "..####.."],
    2: [".#####..", "#.....#.", "......#.", ".....#..",
        "....#...", "...#....", "..#.....", ".#######"],
    3: [".#####..", "#.....#.", "......#.", "..####..",
        "......#.", "......#.", "#.....#.", ".#####.."],
    4: ["....#...", "...##...", "..#.#...", ".#..#...",
        "#...#...", "#######.", "....#...", "....#..."],
    5: [".######.", ".#......", ".#......", ".#####..",
        "......#.", "......#.", ".#....#.", "..####.."],
    6: ["..####..", ".#......", ".#......", ".#####..",
        ".#....#.", ".#....#.", ".#....#.", "..####.."],
    7: ["#######.", "......#.", ".....#..", "....#...",
        "...#....", "..#.....", "..#.....", "..#....."],
    8: [".#####..", "#.....#.", "#.....#.", ".#####..",
        "#.....#.", "#.....#.", "#.....#.", ".#####.."],
    9: [".#####..", "#.....#.", "#.....#.", ".######.",
        "......#.", "......#.", "#.....#.", ".#####.."],
}

CLS = 10
DIM = 64
HIDDEN = 32
_DATA_CACHE: dict = {}


# ---- 数据：字形 + 随机平移 + 像素噪声 --------------------------------------
def _sample_glyph(base: list[str], rng: random.Random) -> list[float]:
    dx, dy = 0, 0
    if rng.random() < 0.25:                      # 1/4 样本随机平移 1 像素
        dx, dy = rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1))
    vec: list[float] = []
    for r in range(8):
        for c in range(8):
            rr, cc = r - dy, c - dx
            ch = base[rr][cc] if 0 <= rr < 8 and 0 <= cc < 8 else "."
            v = (0.85 if ch == "#" else 0.05) + rng.gauss(0.0, 0.12)
            if rng.random() < 0.02:              # 偶发掉墨
                v = rng.random() * 0.6
            vec.append(max(0.0, min(1.0, v)))
    return vec


def make_dataset(seed: int = 42, per_class_train: int = 50,
                 per_class_val: int = 25):
    key = (seed, per_class_train, per_class_val)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    rng = random.Random(seed)
    train, val = [], []
    for cls in range(CLS):
        base = _GLYPHS[cls]
        for _ in range(per_class_train):
            train.append((_sample_glyph(base, rng), cls))
        for _ in range(per_class_val):
            val.append((_sample_glyph(base, rng), cls))
    rng.shuffle(train)
    rng.shuffle(val)
    _DATA_CACHE[key] = (train, val)
    return train, val


# ---- 两层 MLP（纯 Python） -------------------------------------------------
def _init_net(rng: random.Random, hidden: int = HIDDEN):
    def mat(rows: int, cols: int, scale: float):
        return [[rng.uniform(-scale, scale) for _ in range(cols)]
                for _ in range(rows)]
    return (mat(hidden, DIM, 0.20), [0.0] * hidden,
            mat(CLS, hidden, 0.20), [0.0] * CLS)


def _forward(net, x):
    W1, b1, W2, b2 = net
    h = [math.tanh(b + sum(map(mul, row, x))) for b, row in zip(b1, W1)]
    z = [b + sum(map(mul, row, h)) for b, row in zip(b2, W2)]
    zm = max(z)
    ex = [math.exp(v - zm) for v in z]
    s = sum(ex)
    return h, [v / s for v in ex]


def _train_epoch(net, data, rng, lr: float, clip: float | None, batch: int):
    W1, b1, W2, b2 = net
    H = len(b1)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    total_loss = 0.0
    for start in range(0, len(idx), batch):
        bidx = idx[start:start + batch]
        gW1 = [[0.0] * DIM for _ in range(H)]
        gb1 = [0.0] * H
        gW2 = [[0.0] * H for _ in range(CLS)]
        gb2 = [0.0] * CLS
        for i in bidx:
            x, y = data[i]
            h, p = _forward(net, x)
            total_loss += -math.log(p[y] if p[y] > 1e-12 else 1e-12)
            d1 = [0.0] * H
            for c in range(CLS):
                d = p[c] - (1.0 if c == y else 0.0)
                if d:
                    g2 = gW2[c]
                    for k in range(H):
                        g2[k] += d * h[k]
                    gb2[c] += d
                    row = W2[c]
                    for k in range(H):
                        d1[k] += row[k] * d
            for k in range(H):
                a = d1[k] * (1.0 - h[k] * h[k])
                if a:
                    g1 = gW1[k]
                    for j in range(DIM):
                        g1[j] += a * x[j]
                    gb1[k] += a
        n = len(bidx)
        step = lr / n
        for k in range(H):
            row, g = W1[k], gW1[k]
            for j in range(DIM):
                gv = g[j]
                if clip:
                    gv = -clip if gv < -clip else (clip if gv > clip else gv)
                row[j] -= step * gv
            gb1k = gb1[k]
            if clip:
                gb1k = -clip if gb1k < -clip else (clip if gb1k > clip else gb1k)
            b1[k] -= step * gb1k
        for c in range(CLS):
            row, g = W2[c], gW2[c]
            for k in range(H):
                gv = g[k]
                if clip:
                    gv = -clip if gv < -clip else (clip if gv > clip else gv)
                row[k] -= step * gv
            gb2c = gb2[c]
            if clip:
                gb2c = -clip if gb2c < -clip else (clip if gb2c > clip else gb2c)
            b2[c] -= step * gb2c
    return total_loss / max(1, len(data))


def _evaluate(net, data) -> tuple[float, float]:
    loss = 0.0
    correct = 0
    for x, y in data:
        _, p = _forward(net, x)
        loss += -math.log(p[y] if p[y] > 1e-12 else 1e-12)
        if max(range(CLS), key=lambda c: p[c]) == y:
            correct += 1
    n = max(1, len(data))
    return loss / n, correct / n


# ---- 作业适配器本体：实现 autolab/core/protocol.py 的 7 个成员 --------------
class DigitsMLPJob:
    """自定义训练作业：8×8 合成数字 + 两层 MLP（CPU，零依赖）。"""

    backend = "digits_mlp"

    def __init__(self, hidden: int = HIDDEN, train_per_class: int = 50,
                 val_per_class: int = 25, epoch_seconds: float = 30.0):
        self.hidden = hidden
        self.train_per_class = train_per_class
        self.val_per_class = val_per_class
        self.epoch_s = epoch_seconds
        self.card_s = 0.0               # CPU 作业不计昇腾卡时
        self.card_s_per_epoch = 20.0    # 预算投影用（与台账同一口径）
        self.e = 0
        self.batch = 32
        self.best_acc = 0.0
        self.last_acc = 0.0
        self.spec: ExperimentSpec | None = None
        self._pending: list[MetricEvent] = []

    # ------------------------------------------------------------ 生命周期
    def capabilities(self) -> dict:
        return {"rollback": True, "adjust": True, "restart": True,
                "kill_resume": True, "amp_off": False, "device": "cpu",
                "models": ["mlp"], "datasets": ["digits8"]}

    def start(self, spec: ExperimentSpec) -> None:
        self.spec = spec
        self.rng = random.Random(spec.seed)
        self.train, self.val = make_dataset(spec.seed, self.train_per_class,
                                            self.val_per_class)
        self.net = _init_net(self.rng, self.hidden)
        p = dict(spec.params or {})
        self.lr = float(p.get("lr", 0.5))
        self.base_lr = self.lr
        self.clip = p.get("grad_clip")
        self.batch = max(4, int(p.get("batch_size", 32)))
        self.incidents = []
        for x in (spec.incidents or []):
            d = {"type": x} if isinstance(x, str) else dict(x)
            d.setdefault("fired", False)
            self.incidents.append(d)
        self.e = 0
        self.clock = 0.0
        self.card_s = 0.0
        self.dead = False
        self.dead_reason = None
        self.finished = False
        self.best_acc = 0.0
        self.last_acc = 0.0
        self.snapshots: dict[int, dict] = {}
        self._pending = []
        self._info(f"作业启动 mode=digits_mlp model={spec.model} dataset={spec.dataset} "
                   f"epochs={spec.epochs} target={spec.target_metric}>={spec.target_value} "
                   f"lr={self.lr:g} batch={self.batch}")

    def is_done(self) -> bool:
        return self.dead or self.finished

    def failed(self) -> bool:
        return self.dead

    # ------------------------------------------------------------ 指标流
    def poll(self) -> list[MetricEvent]:
        if self.is_done():
            out, self._pending = self._pending, []
            return out
        e = self.e
        self._fire_incidents(e)
        t0 = time.time()
        loss = _train_epoch(self.net, self.train, self.rng, self.lr, self.clip,
                            self.batch)
        vloss, vacc = _evaluate(self.net, self.val)
        self.last_acc = vacc
        self.best_acc = max(self.best_acc, vacc)
        steps = max(1, len(self.train) // self.batch)
        ts = self.clock
        self._pending.append(MetricEvent(
            ts=ts, epoch=e, step=(e + 1) * steps, phase="train",
            loss=round(loss, 4), lr=round(self.lr, 6),
            batch_time_ms=round((time.time() - t0) * 1000.0 / steps, 2),
            kind=KIND_METRIC))
        self._pending.append(MetricEvent(
            ts=ts + self.epoch_s * 0.8, epoch=e, step=(e + 1) * steps,
            phase="val", loss=round(vloss, 4), acc=round(vacc, 4),
            kind=KIND_METRIC))
        self.snapshots[e] = {"net": copy.deepcopy(self.net),
                             "lr": self.lr, "clip": self.clip}
        self._pending.append(MetricEvent(
            ts=ts + self.epoch_s * 0.9, epoch=e, step=0, phase="train",
            loss=0.0, kind=KIND_EPOCH_END,
            message=f"epoch {e} 完成，检查点已保存"))
        if self.best_acc >= self.spec.target_value:
            self.finished = True
        elif e + 1 >= self.spec.epochs:
            self.finished = True
        self.e += 1
        self.clock += self.epoch_s
        out, self._pending = self._pending, []
        return out

    def result(self) -> dict:
        target_met = self.best_acc >= self.spec.target_value
        status = "failed" if self.dead else ("success" if target_met else "failed")
        return {
            "backend": self.backend,
            "status": status,
            "final_val_acc": round(self.last_acc, 4),
            "best_val_acc": round(self.best_acc, 4),
            "target_met": target_met,
            "epochs_done": self.e,
            "card_hours": round(self.card_s / 3600.0, 4),
            "wall_sim_s": round(self.clock, 1),
            "dead_reason": self.dead_reason,
        }

    # ------------------------------------------------------------ 干预通道
    def apply(self, action: HealingAction) -> None:
        kind, params = action.kind, dict(action.params or {})
        if kind == "adjust":
            if "lr_factor" in params:
                self.lr = round(self.lr * float(params["lr_factor"]), 8)
            if "lr_set" in params:
                self.lr = float(params["lr_set"])
            if params.get("grad_clip"):
                self.clip = float(params["grad_clip"])
            if params.get("warm_restart"):
                self.lr = self.base_lr
        elif kind == "rollback":
            self._do_rollback(int(params.get("epoch", max(0, self.e - 1))))
        elif kind == "restart":
            if params.get("resume_from", "last_good") == "last_good":
                self._do_rollback(max(0, self.e - 2))
            upd = params.get("params_update") or {}
            if upd.get("batch_size"):
                self.batch = max(4, int(upd["batch_size"]))
            if upd.get("lr"):
                self.lr = float(upd["lr"])
            self.dead = False
            self.dead_reason = None
            self._info(f"作业带新参数重启 batch={self.batch} lr={self.lr:g}")
        elif kind == "kill_resume":
            self._info("作业被监督者强制重启，心跳恢复")
        elif kind == "abort":
            self.dead = True
            self.dead_reason = "aborted_by_supervisor"
        self._pending.append(MetricEvent(
            ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_CONTROL, message=f"干预已应用 {kind} {params}"))

    # ------------------------------------------------------------ 内部
    def _info(self, msg: str) -> None:
        self._pending.append(MetricEvent(
            ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_INFO, message=msg))

    def _die(self, code: str, reason: str) -> None:
        self.dead = True
        self.dead_reason = f"{code}: {reason}"
        self._pending.append(MetricEvent(
            ts=self.clock, epoch=self.e, step=0, phase="train", loss=0.0,
            kind=KIND_ERROR, code=code, message=reason))

    def _do_rollback(self, epoch: int) -> None:
        cands = sorted((x for x in self.snapshots if x <= epoch), reverse=True)
        if not cands:
            self._die("CKPT_EXHAUSTED", "无完好检查点可回滚")
            return
        snap = self.snapshots[cands[0]]
        self.net = copy.deepcopy(snap["net"])
        self.lr = snap["lr"]
        self.clip = snap["clip"]
        self.e = cands[0] + 1

    def _fire_incidents(self, e: int) -> None:
        for inc in self.incidents:
            if inc["fired"] or int(inc.get("at_epoch", 3)) != e:
                continue
            inc["fired"] = True
            t = inc.get("type", "")
            if t == "lr_spike":
                mult = float(inc.get("lr_mult", 15.0))
                old = self.lr
                self.lr = self.lr * mult
                self._info(f"[事故注入] lr_spike @epoch {e}: lr {old:g} → {self.lr:g}")
            else:
                self._info(f"[事故注入] 本适配器不支持的事故类型 {t!r}，已忽略")


def _make_digits_job(**kwargs) -> DigitsMLPJob:
    return DigitsMLPJob(**kwargs)


register_job(
    "digits_mlp", _make_digits_job,
    label="示例：8×8 合成数字 + 两层 MLP（纯标准库，非 CIFAR 的自定义任务）",
    description="演示「别人的任务」如何接入：同一套监督器/规则/手册/台账/蒸馏照常工作",
    models=("mlp",), datasets=("digits8",),
    defaults={"model": "mlp", "dataset": "digits8", "epochs": 14,
              "target_value": 0.92, "budget_card_hours": 0.5,
              "params": {"lr": 0.5, "batch_size": 32}},
)
