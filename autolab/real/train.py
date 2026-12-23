"""真实训练后端 —— PyTorch ResNet18 / CIFAR-10，NPU→GPU→CPU 自适应。

与 SimulatedTrainingJob 完全同协议（start/poll/apply/is_done/result），
监督器与技能层零改动切换。设计约束：
- 昇腾卡时只累计 NPU 上的训练墙钟（GPU/CPU 跑本地=零卡时）
- 每个 epoch 落一个检查点 + 指标事件；回滚=加载快照+重置 epoch 游标
- 热调参：lr/weight_decay/裁剪/AMP 在 epoch 边界生效
- torch/torch_npu 延迟导入：本模块可在无 torch 机器上安全 import
"""
from __future__ import annotations

import os
import queue
import threading
import time
from contextlib import nullcontext
from typing import Optional

from ..core.types import (ExperimentSpec, KIND_CONTROL, KIND_ERROR, KIND_INFO,
                          KIND_METRIC, MetricEvent, fmt_ts)

RUNS_DIR_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "..", "runs")


class _NoScaler:
    """AMP 关闭时的空操作 scaler：避免在无 CUDA 的机器上构造 GradScaler。"""

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        return None

    def step(self, opt):
        opt.step()

    def update(self):
        return None


def _make_scaler(torch, enabled: bool):
    if not enabled:
        return _NoScaler()
    try:
        return torch.amp.GradScaler(enabled=True)
    except Exception:
        return _NoScaler()


def _pick_device():
    """返回 (torch, device_str, kind)；kind ∈ npu|cuda|cpu。"""
    import torch
    try:
        import torch_npu  # noqa: F401  昇腾首选项
        if torch.npu.is_available():
            return torch, "npu", "npu"
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch, "cuda", "cuda"
    return torch, "cpu", "cpu"


class RealTrainingJob:
    def __init__(self, runs_dir: str = RUNS_DIR_DEFAULT):
        self.runs_dir = os.path.abspath(runs_dir)
        self._q: "queue.Queue[MetricEvent]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._restart_req: Optional[dict] = None   # {"params_update":..., "resume_from":...}
        self._rollback_req: Optional[dict] = None  # {"epoch": int|None}
        self._adjust_req: Optional[dict] = None
        self._kill_req = False
        self._done = threading.Event()
        self._failed = False
        self._dead_reason = ""
        self.spec: Optional[ExperimentSpec] = None
        self.epoch = 0
        self.card_s = 0.0
        self._card_lock = threading.Lock()
        self.best_val_acc = 0.0
        self.best_epoch = -1
        self._state = {}          # 热参数（lr 等），线程内读写
        self._dev_kind = "probe"
        self._t0 = time.time()    # 实验时间轴起点（事件 ts 用相对秒，与模拟后端一致）
        self._incidents: list[dict] = []   # 真机故障注入计划（混沌工程：真实训练 + 注入故障）

    # ------------------------------------------------------------ protocol
    def backend(self) -> str:
        return "real" if self._dev_kind == "probe" else f"real:{self._dev_kind}"

    def capabilities(self) -> dict:
        return {"rollback": True, "hot_adjust": True, "restart": True,
                "kill_resume": True, "checkpoint": True,
                "models": ["resnet18"], "datasets": ["cifar10"]}

    def start(self, spec: ExperimentSpec):
        self.spec = spec
        self._state = dict(spec.params)
        self._incidents = [dict(x) if isinstance(x, dict) else {"type": x}
                           for x in (spec.incidents or [])]
        self._stop.clear()
        self._done.clear()
        self._failed = False
        self._dead_reason = ""
        self.epoch = 0
        self.card_s = 0.0
        self.best_val_acc = 0.0
        self.best_epoch = -1
        self._t0 = time.time()
        self.run_dir = os.path.join(self.runs_dir, spec.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self._q.put(MetricEvent(ts=time.time() - self._t0, phase="job",
                                kind=KIND_INFO,
                                message=f"作业启动 mode=real run_dir={self.run_dir}"))
        self._thread = threading.Thread(target=self._run, name="autolab-train",
                                        daemon=True)
        self._thread.start()

    def poll(self) -> list[MetricEvent]:
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                break
        return out

    def apply(self, action):
        k = action.kind
        p = dict(action.params or {})
        if k == "rollback":
            self._rollback_req = p
        elif k == "adjust":
            self._adjust_req = p
        elif k == "restart":
            self._restart_req = p
        elif k == "kill_resume":
            self._kill_req = True
            self._restart_req = {"resume_from": "last_good"}
        elif k == "abort":
            self._stop.set()
        else:
            self._q.put(MetricEvent(ts=time.time(), phase="job", kind=KIND_ERROR,
                                    code="UNKNOWN_ACTION",
                                    message=f"未知动作 {k}，已忽略"))

    def is_done(self) -> bool:
        return self._done.is_set()

    def failed(self) -> bool:
        return self._failed

    def result(self) -> dict:
        return {"status": "failed" if self._failed else "completed",
                "best_val_acc": round(self.best_val_acc, 4),
                "best_epoch": self.best_epoch,
                "epochs_done": self.epoch,
                "target": self.spec.target_value if self.spec else None,
                "target_met": bool(self.spec and
                                   self.best_val_acc >= self.spec.target_value),
                "card_hours": round(self.card_s / 3600.0, 4),
                "device": self._dev_kind,
                "dead_reason": self._dead_reason}

    # ------------------------------------------------------------ train loop
    def _emit(self, **kw):
        kw.setdefault("ts", time.time() - self._t0)
        self._q.put(MetricEvent(**kw))

    def _card_add(self, seconds: float):
        if self._dev_kind == "npu":  # 只有 NPU 计卡时
            with self._card_lock:
                self.card_s += seconds

    def _heartbeat(self):
        """每 5 秒一次心跳：真实训练一个 epoch 可能几十秒，心跳让监督器知道作业还活着。"""
        while not self._done.wait(5.0):
            self._emit(phase="job", kind=KIND_INFO, message=f"heartbeat epoch={self.epoch}")

    def _run(self):
        threading.Thread(target=self._heartbeat, name="autolab-hb", daemon=True).start()
        try:
            self._train()
        except Exception as e:  # 任何未捕获异常 = 作业死亡事件
            self._failed = True
            self._dead_reason = f"{type(e).__name__}: {e}"
            self._emit(phase="job", kind=KIND_ERROR, code="JOB_CRASH",
                       message=self._dead_reason)
        finally:
            self._done.set()

    def _train(self):
        torch, device, kind = _pick_device()
        self._dev_kind = kind
        spec = self.spec
        self._emit(phase="job", kind=KIND_INFO,
                   message=f"设备={device} torch={torch.__version__}")
        torch.manual_seed(spec.seed)

        aug = bool(self._state.get("augment"))
        from .data import load_cifar10, normalize
        from .resnet import resnet18
        data_root = os.path.join(self.runs_dir, "_datasets")
        os.makedirs(data_root, exist_ok=True)
        x_tr, y_tr, x_va, y_va = load_cifar10(
            data_root, n_val=5000,
            log=lambda m: self._emit(phase="job", kind=KIND_INFO, message=m))
        train_set = torch.utils.data.TensorDataset(x_tr, y_tr)
        val_set = torch.utils.data.TensorDataset(x_va, y_va)
        model = resnet18(num_classes=10).to(device)
        opt = None
        amp_on = bool(self._state.get("amp"))

        def make_optimizer():
            p = self._state
            return torch.optim.SGD(model.parameters(), lr=p.get("lr", 0.1),
                                   momentum=0.9,
                                   weight_decay=p.get("weight_decay", 5e-4))

        opt = make_optimizer()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.epochs)

        def make_loader(ds, bs, shuffle, workers):
            return torch.utils.data.DataLoader(
                ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                pin_memory=(kind == "cuda"), persistent_workers=workers > 0)

        ckpt_dir = self.run_dir
        scaler = _make_scaler(torch, amp_on and kind != "cpu")
        epoch = 0
        while epoch < spec.epochs and not self._stop.is_set():
            # ---- 控制请求处理（epoch 边界）----
            if self._kill_req:
                self._kill_req = False
                self._emit(phase="job", kind=KIND_CONTROL, code="KILL",
                           message="强制重启（kill_resume）")
            if self._restart_req is not None:
                req = self._restart_req
                self._restart_req = None
                self._state.update(req.get("params_update") or {})
                amp_on = bool(self._state.get("amp"))
                scaler = _make_scaler(torch, amp_on and kind != "cpu")
                opt = make_optimizer()
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=spec.epochs, last_epoch=-1)
                self._emit(phase="job", kind=KIND_CONTROL, code="RESTART",
                           message=f"带新参数重启 {self._state}")
            if self._rollback_req is not None:
                # 回滚先于调参：先恢复检查点（含优化器状态），再应用热调参
                req = self._rollback_req
                self._rollback_req = None
                want = req.get("epoch")
                target = self._load_ckpt(model, opt, ckpt_dir, want)
                if target is not None:
                    epoch = target + 1
                    self.epoch = epoch
                    self._emit(phase="job", kind=KIND_CONTROL, code="ROLLBACK",
                               message=f"回滚到 epoch {target}，从 {epoch} 继续")
                else:
                    self._emit(phase="job", kind=KIND_ERROR, code="ROLLBACK_FAIL",
                               message="无完好检查点可回滚")
            if self._adjust_req is not None:
                req = self._adjust_req
                self._adjust_req = None
                p = self._state
                if "lr_factor" in req:
                    p["lr"] = p.get("lr", 0.1) * req["lr_factor"]
                if "lr_set" in req:
                    p["lr"] = req["lr_set"]
                if "grad_clip" in req:
                    p["grad_clip"] = req["grad_clip"]
                if "amp_off" in req and req["amp_off"]:
                    p["amp"] = False
                    amp_on = False
                    scaler = _NoScaler()
                if "weight_decay_mult" in req:
                    p["weight_decay"] = p.get("weight_decay", 5e-4) * req["weight_decay_mult"]
                if "num_workers_mult" in req:
                    p["num_workers"] = max(1, int(p.get("num_workers", 4)
                                                  * req["num_workers_mult"]))
                if "augment" in req and req["augment"]:
                    p["augment"] = True
                for g in opt.param_groups:
                    g["lr"] = p.get("lr", 0.1)
                    g["weight_decay"] = p.get("weight_decay", 5e-4)
                self._emit(phase="job", kind=KIND_CONTROL, code="ADJUST",
                           message=f"热调参 { {k: p.get(k) for k in ('lr','grad_clip','amp','weight_decay','num_workers','augment')} }")

            self._maybe_fire_incidents(epoch, opt)

            bs = int(self._state.get("batch_size", 128))
            workers = int(self._state.get("num_workers", 4))
            loader = make_loader(train_set, bs, True, workers)
            model.train()
            t_ep = time.time()
            loss_sum, nb = 0.0, 0
            clip = self._state.get("grad_clip")
            interrupted = False
            for x, y in loader:
                if self._stop.is_set():
                    break
                if nb and nb % 8 == 0 and (self._rollback_req is not None
                                           or self._adjust_req is not None
                                           or self._restart_req is not None):
                    # 监督器的处置请求到达：立刻中断本 epoch，回到顶部应用回滚/调参
                    interrupted = True
                    break
                x = normalize(x, device)
                y = y.to(device, non_blocking=True)
                if aug:
                    flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5
                    x = torch.where(flip, torch.flip(x, dims=[3]), x)
                opt.zero_grad(set_to_none=True)
                ctx = (torch.amp.autocast(device, enabled=True)
                       if (amp_on and kind != "cpu") else nullcontext())
                with ctx:
                    out = model(x)
                    loss = torch.nn.functional.cross_entropy(out, y)
                scaler.scale(loss).backward()
                if clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.item())
                nb += 1
            if interrupted:
                self._card_add(time.time() - t_ep)
                self._emit(epoch=epoch, phase="job", kind=KIND_CONTROL, code="INTERRUPT",
                           message=f"e{epoch} 收到处置请求，中断本 epoch 以应用控制")
                continue
            if self._stop.is_set():
                break
            train_loss = loss_sum / max(1, nb)
            ep_seconds = time.time() - t_ep
            self._card_add(ep_seconds)

            model.eval()
            vloader = make_loader(val_set, bs, False, 0)
            with torch.no_grad():
                vloss_sum, correct, total = 0.0, 0, 0
                for x, y in vloader:
                    x = normalize(x, device)
                    y = y.to(device, non_blocking=True)
                    out = model(x)
                    vloss_sum += float(torch.nn.functional.cross_entropy(out, y).item())
                    correct += int((out.argmax(1) == y).sum().item())
                    total += y.numel()
            val_loss = vloss_sum / max(1, len(vloader))
            val_acc = correct / max(1, total)

            sched.step()
            if val_acc > self.best_val_acc:
                self.best_val_acc, self.best_epoch = val_acc, epoch
            self._save_ckpt(model, opt, epoch, ckpt_dir)
            self.epoch = epoch + 1
            mem_mb = 0.0
            if kind == "npu":
                try:
                    mem_mb = float(torch.npu.max_memory_allocated() / 1e6)
                except Exception:
                    mem_mb = 0.0
            elif kind == "cuda":
                mem_mb = float(torch.cuda.max_memory_allocated() / 1e6)
            # 与模拟后端同协议：每 epoch 发 train / val 两条 metric 事件
            # （诊断引擎的损失规则吃 train 事件，进度规则吃 val 事件）
            self._emit(epoch=epoch, step=nb, phase="train", kind=KIND_METRIC,
                       loss=train_loss, lr=float(opt.param_groups[0]["lr"]),
                       batch_time_ms=ep_seconds * 1000 / max(1, nb),
                       mem_mb=mem_mb)
            self._emit(epoch=epoch, step=nb, phase="val", kind=KIND_METRIC,
                       loss=val_loss, acc=val_acc,
                       lr=float(opt.param_groups[0]["lr"]))
            epoch += 1
        if not self._stop.is_set():
            self._emit(phase="job", kind=KIND_INFO, message="训练完成")

    def _maybe_fire_incidents(self, epoch: int, opt) -> None:
        """真机故障注入（混沌工程）：到点把学习率放大，让 loss 真实爆炸。

        只改真实训练里的真实超参，不伪造指标——诊断规则看到的就是真实的 loss 曲线。
        """
        for inc in self._incidents:
            if inc.get("fired") or int(inc.get("at_epoch", -1)) != epoch:
                continue
            inc["fired"] = True
            t = inc.get("type")
            label = inc.get("label") or {
                "lr_spike": "学习率误配置（lr 被放大，导致精度骤降）",
            }.get(t, t)
            if t in ("loss_explosion", "loss_nan", "lr_spike"):
                mult = float(inc.get("lr_mult", 20.0))
                cur = float(self._state.get("lr", 0.1))
                self._state["lr"] = cur * mult
                for g in opt.param_groups:
                    g["lr"] = self._state["lr"]
                self._emit(epoch=epoch, phase="job", kind=KIND_INFO,
                           message=f"[事故注入] {label} @epoch {epoch}："
                                   f"lr {cur:g} → {self._state['lr']:g}（×{mult:g}）")
            elif t == "lr_oscillation":
                mult = float(inc.get("lr_mult", 6.0))
                cur = float(self._state.get("lr", 0.1))
                self._state["lr"] = cur * mult
                for g in opt.param_groups:
                    g["lr"] = self._state["lr"]
                self._emit(epoch=epoch, phase="job", kind=KIND_INFO,
                           message=f"[事故注入] {label} @epoch {epoch}：lr ×{mult:g}")
            else:
                self._emit(epoch=epoch, phase="job", kind=KIND_INFO,
                           message=f"[事故注入] {label} @epoch {epoch}：真机后端未实现该注入类型，忽略")

    # ------------------------------------------------------------ ckpt
    def _ckpt_path(self, d, epoch):
        return os.path.join(d, f"ckpt_{epoch:04d}.pt")

    def _save_ckpt(self, model, opt, epoch, d):
        import torch  # 延迟导入：本模块在无 torch 机器上可安全 import
        try:
            torch.save({"epoch": epoch,
                        "model": model.state_dict(),
                        "opt": opt.state_dict()}, self._ckpt_path(d, epoch))
        except OSError as e:
            self._emit(phase="job", kind=KIND_ERROR, code="CKPT_SAVE_FAIL",
                       message=f"检查点保存失败：{e}")

    def _load_ckpt(self, model, opt, d, want_epoch=None):
        """从 want_epoch 向前扫描完好快照；返回恢复到的 epoch 或 None。"""
        import torch
        e = self.epoch - 1 if want_epoch is None else want_epoch
        while e >= 0:
            p = self._ckpt_path(d, e)
            if os.path.exists(p):
                try:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["opt"])
                    return e
                except Exception as ex:
                    self._emit(phase="job", kind=KIND_ERROR, code="CKPT_CORRUPT",
                               message=f"快照 e{e} 损坏（{ex}），尝试更早")
            e -= 1
        return None
