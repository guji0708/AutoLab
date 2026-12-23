/* AutoLab JS 确定性核心（浏览器 & Node 通用，零依赖）
 *
 * 与 Python 核心（autolab/simulator/train_sim.py + diagnosis/rules.py +
 * healing/playbook.py + healing/supervisor.py + budget/ledger.py）逐行同构：
 *   - PyRandom: CPython 3.12 random.Random(seed) 的 MT19937 + init_by_array
 *     + genrand_res53 + gauss（Box-Muller 缓存），因此同种子逐 epoch 同值；
 *   - SimJob / DiagnosisEngine / Playbook / runSupervisor: 事故注入、13 条
 *     规则、处置手册、升级边界、预算台账全部与 Python 引擎一致；
 *   - 用 submission/tools/verify_console_parity.py 做 Python 金标准逐 epoch 对拍。
 */
(function (global) {
  "use strict";

  // ------------------------------------------------------------------ 数值工具
  function pyRound(x, nd) {
    if (!isFinite(x)) return x;
    return parseFloat(x.toFixed(nd));
  }
  function mean(a) {
    var s = 0;
    for (var i = 0; i < a.length; i++) s += a[i];
    return s / a.length;
  }
  function pstdev(a) {
    var m = mean(a), s = 0;
    for (var i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m);
    return Math.sqrt(s / a.length);
  }
  function median(a) {
    var b = a.slice().sort(function (x, y) { return x - y; });
    var n = b.length;
    if (!n) return 0;
    return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2;
  }
  function pushMax(arr, v, max) {
    arr.push(v);
    if (arr.length > max) arr.shift();
  }
  function fmtTs(seconds) {
    var s = Math.floor(seconds);
    var m = Math.floor(s / 60);
    s = s % 60;
    var h = Math.floor(m / 60);
    m = m % 60;
    function p2(n) { return (n < 10 ? "0" : "") + n; }
    return h ? "T+" + p2(h) + ":" + p2(m) + ":" + p2(s) : "T+" + p2(m) + ":" + p2(s);
  }

  // ------------------------------------------------------------------ CPython MT19937
  var MT_N = 624, MT_M = 397;
  var UPPER_MASK = 0x80000000, LOWER_MASK = 0x7fffffff;
  var MAG01 = [0, 0x9908b0df];

  function PyRandom(seed) {
    this.mt = new Array(MT_N);
    this.mti = MT_N + 1;
    this.gauss_next = null;
    this.initByArray(this._seedKey(seed));
  }
  PyRandom.prototype._seedKey = function (seed) {
    var n = Math.abs(Math.floor(seed || 0));
    if (n === 0) return [0];
    var key = [];
    while (n > 0) {
      key.push(n % 4294967296 >>> 0);
      n = Math.floor(n / 4294967296);
    }
    return key;
  };
  PyRandom.prototype._initGenrand = function (s) {
    this.mt[0] = s >>> 0;
    for (var i = 1; i < MT_N; i++) {
      var prev = this.mt[i - 1] ^ (this.mt[i - 1] >>> 30);
      this.mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
    this.mti = MT_N;
  };
  PyRandom.prototype.initByArray = function (key) {
    this._initGenrand(19650218);
    var i = 1, j = 0;
    var k = Math.max(MT_N, key.length);
    var mt = this.mt;
    for (; k > 0; k--) {
      var p1 = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = (((mt[i] ^ Math.imul(p1, 1664525)) >>> 0) + key[j] + j) >>> 0;
      i++; j++;
      if (i >= MT_N) { mt[0] = mt[MT_N - 1]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (k = MT_N - 1; k > 0; k--) {
      var p2 = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(p2, 1566083941)) - i) >>> 0;
      i++;
      if (i >= MT_N) { mt[0] = mt[MT_N - 1]; i = 1; }
    }
    mt[0] = 0x80000000 >>> 0;
  };
  PyRandom.prototype.genrandUint32 = function () {
    var mt = this.mt, y, kk;
    if (this.mti >= MT_N) {
      for (kk = 0; kk < MT_N - MT_M; kk++) {
        y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
        mt[kk] = (mt[kk + MT_M] ^ (y >>> 1) ^ MAG01[y & 1]) >>> 0;
      }
      for (; kk < MT_N - 1; kk++) {
        y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
        mt[kk] = (mt[kk + (MT_M - MT_N)] ^ (y >>> 1) ^ MAG01[y & 1]) >>> 0;
      }
      y = (mt[MT_N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
      mt[MT_N - 1] = (mt[MT_M - 1] ^ (y >>> 1) ^ MAG01[y & 1]) >>> 0;
      this.mti = 0;
    }
    y = mt[this.mti++];
    y ^= (y >>> 11);
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= (y >>> 18);
    return y >>> 0;
  };
  PyRandom.prototype.random = function () {
    var a = this.genrandUint32() >>> 5;
    var b = this.genrandUint32() >>> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
  };
  PyRandom.prototype.gauss = function (mu, sigma) {
    mu = mu || 0; sigma = sigma === undefined ? 1 : sigma;
    var z = this.gauss_next;
    this.gauss_next = null;
    if (z === null) {
      var x2pi = this.random() * 2 * Math.PI;
      var g2rad = Math.sqrt(-2.0 * Math.log(1.0 - this.random()));
      z = Math.cos(x2pi) * g2rad;
      this.gauss_next = Math.sin(x2pi) * g2rad;
    }
    return mu + z * sigma;
  };

  // ------------------------------------------------------------------ 常数 / 分类学
  var INIT_LOSS = 2.30, FLOOR_LOSS = 0.15, K_BASE = 0.085, KA = 0.11;
  var VMAX = 0.947, VINIT = 0.15, MEM_LIMIT_MB = 8192.0;
  var COOLDOWN_EPOCHS = 4;
  var MAX_ATTEMPTS_PER_ANOMALY = 2;

  var ANOMALIES = {
    loss_nan: { label: "损失 NaN/Inf（数值溢出）", family: "loss", severity: "critical", recipe: "回滚最近好检查点 + lr×0.1 + 梯度裁剪1.0 + 关AMP" },
    loss_explosion: { label: "损失爆炸（发散）", family: "loss", severity: "critical", recipe: "回滚检查点 + lr×0.1 + 梯度裁剪1.0" },
    loss_divergence: { label: "损失持续上升", family: "loss", severity: "critical", recipe: "回滚检查点 + lr×0.1" },
    loss_plateau: { label: "损失平台期（收敛停滞）", family: "loss", severity: "warn", recipe: "学习率热重启（×2）+ 恢复衰减" },
    lr_oscillation: { label: "损失震荡（学习率过大）", family: "loss", severity: "warn", recipe: "lr×0.3 平滑" },
    overfitting: { label: "过拟合（val_loss 上升）", family: "progress", severity: "warn", recipe: "启用数据增强 + weight_decay×2" },
    acc_collapse: { label: "验证精度骤降", family: "progress", severity: "critical", recipe: "回滚最近好检查点" },
    val_stall: { label: "验证精度停滞", family: "progress", severity: "info", recipe: "提示性告警，由 Agent 评估是否调整策略" },
    oom: { label: "显存/内存溢出", family: "system", severity: "critical", recipe: "batch 减半 + 从最近好检查点热重启" },
    dataloader_stall: { label: "数据管道停滞", family: "system", severity: "warn", recipe: "num_workers×2 解除 IO 瓶颈" },
    checkpoint_corrupt: { label: "检查点损坏", family: "system", severity: "critical", recipe: "跳过损坏快照，回滚到更早完好检查点" },
    stream_silence: { label: "指标流静默（作业假死）", family: "system", severity: "critical", recipe: "心跳超时 → 强制杀掉并恢复作业" },
    budget_risk: { label: "算力预算告急", family: "budget", severity: "warn", recipe: "升级 HITL：向人类确认是否继续" },
    val_loss_spike: { label: "验证损失突增（规则层未分类的未知异常）", family: "progress", severity: "warn", recipe: "规则层未收录：升级 LLM 诊断医生会诊，处方经实战后沉淀为技能卡" }
  };
  function severityOf(a) { return (ANOMALIES[a] || {}).severity || "warn"; }
  function ruleOf(a) {
    return ({
      loss_nan: "R101", loss_explosion: "R102", loss_divergence: "R103",
      loss_plateau: "R104", lr_oscillation: "R106", overfitting: "R107",
      val_stall: "R108", acc_collapse: "R109", oom: "R201",
      dataloader_stall: "R202", stream_silence: "R203", checkpoint_corrupt: "R204",
      val_loss_spike: "R110"
    })[a] || "R000";
  }

  var INCIDENT_LIBRARY = {
    loss_nan: { label: "损失 NaN/Inf（数值溢出 / 梯度爆炸）", at_epoch: 18, dur: 0, grace: 3, unhealed: "作业死亡（NaN 扩散）", expected: "回滚最近好检查点 + lr×0.1 + 梯度裁剪1.0 + 关AMP" },
    loss_explosion: { label: "损失爆炸（学习率过高导致发散）", at_epoch: 40, dur: 0, grace: 5, unhealed: "损失失控增长 → NaN → 作业死亡", expected: "回滚检查点 + lr×0.1 + 梯度裁剪1.0" },
    loss_plateau: { label: "损失平台期（收敛停滞）", at_epoch: 30, dur: 0, unhealed: "到训练结束无法达标", expected: "学习率热重启（×2）+ 恢复衰减" },
    overfitting: { label: "过拟合（val_loss 上升 / val_acc 停滞）", at_epoch: 25, dur: 0, unhealed: "验证精度封顶，无法达标", expected: "启用数据增强 + weight_decay 加大（解除封顶）" },
    lr_oscillation: { label: "损失震荡（学习率过大）", at_epoch: 20, dur: 0, unhealed: "收敛缓慢，勉强或无法达标", expected: "lr×0.3 平滑" },
    oom: { label: "显存/内存溢出（OOM）", at_epoch: 16, dur: 0, ramp: 1.3, unhealed: "作业死亡", expected: "batch 减半重启 + 从最近好检查点热恢复" },
    dataloader_stall: { label: "数据管道停滞（IO 瓶颈）", at_epoch: 12, dur: 4, unhealed: "step 时间×15，随后作业假死", expected: "num_workers×2 解除停滞" },
    checkpoint_corruption: { label: "检查点损坏", at_epoch: 22, dur: 0, unhealed: "回滚失败，训练无法恢复", expected: "跳过损坏检查点，回滚到更早的完好快照" },
    stream_silence: { label: "指标流静默（作业假死）", at_epoch: 28, dur: 0, silent_polls: 6, unhealed: "无人监控时永久挂起", expected: "心跳超时 → 杀掉并恢复作业" },
    acc_collapse: { label: "验证精度骤降（数据/标签异常）", at_epoch: 26, dur: 0, drop: 0.30, unhealed: "精度大幅回退", expected: "回滚最近好检查点 + 启用数据校验" }
  };
  var UNCLASSIFIED_INCIDENTS = {
    val_loss_spike: { label: "验证损失突增（规则层未分类的未知异常）", at_epoch: 20, dur: 0, unhealed: "验证损失居高不下，精度停滞", expected: "LLM 诊断医生会诊给出处方（回滚/调参），生效后蒸馏为新技能卡" }
  };

  function resolveIncidents(rawList) {
    var out = [];
    (rawList || []).forEach(function (inc) {
      var item = typeof inc === "string" ? { type: inc } : Object.assign({}, inc);
      var base = INCIDENT_LIBRARY[item.type] || UNCLASSIFIED_INCIDENTS[item.type];
      if (!base) throw new Error("unknown incident type: " + item.type);
      var merged = Object.assign({}, base, item);
      if (merged.fired === undefined) merged.fired = false;
      if (merged.healed === undefined) merged.healed = false;
      out.push(merged);
    });
    return out;
  }

  // ------------------------------------------------------------------ 模拟训练作业
  function SimJob() {
    this.backend = "sim";
    this.epoch_s = 60.0;
    this.card_s_per_epoch = 20.0;
    this.spec = null;
  }
  SimJob.prototype.capabilities = function () {
    return { rollback: true, restart: true, adjust: true, kill_resume: true, amp_off: true, device: "sim", models: ["resnet18"], datasets: ["cifar10"] };
  };
  SimJob.prototype.start = function (spec) {
    var p = spec.params || {};
    this.spec = spec;
    this.rng = new PyRandom(spec.seed === undefined ? 42 : spec.seed);
    this.epochs = spec.epochs;
    this.lr = p.lr === undefined ? 0.1 : Number(p.lr);
    this.batch = p.batch_size === undefined ? 128 : Number(p.batch_size);
    this.clip = p.grad_clip === undefined ? null : p.grad_clip;
    this.amp = p.amp === undefined ? true : !!p.amp;
    this.workers = p.num_workers === undefined ? 4 : Number(p.num_workers);
    this.wd = p.weight_decay === undefined ? 5e-4 : Number(p.weight_decay);
    this.k = K_BASE; this.noise = 1.0; this.osc = 0.0;
    this.val_cap = null; this.val_drift = 0.0; this.val_spike = false;
    this.l_head = null; this.l_head_e0 = 0; this.l_freeze = null;
    this.nan_active = false; this.nan_e0 = 0;
    this.oom_active = false; this.oom_e0 = 0; this.oom_ramp = 1.3;
    this.stall_left = 0; this.stall_healed = false;
    this.collapse_active = false; this.collapse_drop = 0.0;
    this.mem_base = 3200.0; this.btime = 118.0; this._corrupt_at = null;
    this.e = 0; this.clock = 0.0; this.card_s = 30.0;
    this.dead = false; this.dead_reason = null; this.finished = false;
    this.silence_left = 0; this.silence_pending = 0;
    this.snapshots = {}; this.corrupt = {};
    this.best_acc = 0.0; this.last_acc = 0.0;
    this.incidents = resolveIncidents(spec.incidents);
    this._pending = [];
    this._emitInfo(0.0, "作业启动 mode=sim model=" + spec.model + " dataset=" + spec.dataset +
      " epochs=" + spec.epochs + " target=" + (spec.target_metric || "val_acc") + ">=" + spec.target_value);
  };
  SimJob.prototype.isDone = function () { return this.dead || this.finished; };
  SimJob.prototype.failed = function () { return this.dead; };
  SimJob.prototype._mk = function (o) {
    return Object.assign({ ts: 0, epoch: -1, step: -1, phase: "train", loss: 0.0, acc: null, lr: null, batch_time_ms: null, mem_mb: null, kind: "metric", code: null, message: null }, o);
  };
  SimJob.prototype._emitInfo = function (ts, msg) {
    this._pending.push(this._mk({ ts: ts, epoch: this.e, step: 0, phase: "train", loss: 0.0, kind: "info", message: msg }));
  };
  SimJob.prototype._die = function (code, reason) {
    this.dead = true;
    this.dead_reason = code + ": " + reason;
    this._pending.push(this._mk({ ts: this.clock, epoch: this.e, step: 0, phase: "train", loss: 0.0, kind: "error", code: code, message: reason }));
  };
  SimJob.prototype.poll = function () {
    if (this.isDone()) { var out = this._pending; this._pending = []; return out; }
    if (this.silence_left > 0) { this.silence_left -= 1; this.clock += this.epoch_s; return []; }
    var e = this.e;
    this._fireIncidents(e);
    var events = [];
    var ts = this.clock;
    var steps = Math.max(1, Math.floor(50000 / this.batch));
    var btime = this.btime * (this.stall_left > 0 ? 15.0 : 1.0);
    events.push(this._mk({
      ts: ts, epoch: e, step: (e + 1) * steps, phase: "train",
      loss: this._trainLoss(e), lr: this.lr,
      batch_time_ms: pyRound(btime, 1), mem_mb: pyRound(this._mem(e), 1), kind: "metric"
    }));
    var vr = this._val(e);
    var vloss = vr[0], acc = vr[1];
    this.last_acc = acc;
    this.best_acc = Math.max(this.best_acc, acc);
    events.push(this._mk({
      ts: ts + this.epoch_s * 0.8, epoch: e, step: (e + 1) * steps, phase: "val",
      loss: pyRound(vloss, 4), acc: pyRound(acc, 4), kind: "metric"
    }));
    this.snapshots[e] = this._snapshot();
    if (this._corrupt_at !== null && e === this._corrupt_at) {
      this.corrupt[e] = true;
      events.push(this._mk({ ts: ts + this.epoch_s * 0.9, epoch: e, step: 0, phase: "train", loss: 0.0, kind: "error", code: "CKPT_CORRUPT", message: "checkpoint e" + e + " 校验失败（sha mismatch）" }));
      this._corrupt_at = null;
    } else {
      events.push(this._mk({ ts: ts + this.epoch_s * 0.9, epoch: e, step: 0, phase: "train", loss: 0.0, kind: "epoch_end", message: "epoch " + e + " 完成，检查点已保存" }));
    }
    if (this.l_head !== null && (e - this.l_head_e0) >= 5) {
      this._die("JOB_DIED", "损失爆炸未处置（" + (e - this.l_head_e0) + " epoch 未恢复），数值溢出");
    } else if (this.nan_active && (e - this.nan_e0) >= 3) {
      this._die("JOB_DIED", "NaN 未处置，梯度污染扩散");
    } else if (this.oom_active && this._mem(e) > MEM_LIMIT_MB) {
      this._die("OOM", "显存 " + this._mem(e).toFixed(0) + "MB 超出上限 " + MEM_LIMIT_MB.toFixed(0) + "MB");
    } else if (this.stall_left > 0) {
      this.stall_left -= 1;
      if (this.stall_left === 0 && !this.stall_healed) this.silence_pending = 9999;
    }
    if (!this.dead) {
      if (this.best_acc >= this.spec.target_value) this.finished = true;
      else if (e + 1 >= this.epochs) this.finished = true;
    }
    if (this.silence_pending > 0 && this.silence_left === 0) {
      this.silence_left = this.silence_pending;
      this.silence_pending = 0;
    }
    this.e += 1;
    this.clock += this.epoch_s;
    this.card_s += this.card_s_per_epoch * this._batchCostFactor();
    for (var i = 0; i < events.length; i++) this._pending.push(events[i]);
    var outAll = this._pending;
    this._pending = [];
    return outAll;
  };
  SimJob.prototype.result = function () {
    var target_met = this.best_acc >= this.spec.target_value;
    var status = this.dead ? "failed" : (target_met ? "success" : "failed");
    return {
      backend: this.backend, status: status,
      final_val_acc: pyRound(this.last_acc, 4), best_val_acc: pyRound(this.best_acc, 4),
      target_met: target_met, epochs_done: this.e,
      card_hours: pyRound(this.card_s / 3600.0, 4),
      wall_sim_s: pyRound(this.clock, 1), dead_reason: this.dead_reason
    };
  };
  SimJob.prototype.apply = function (action) {
    var kind = action.kind, params = action.params || {};
    var k;
    if (kind === "adjust") {
      if ("lr_factor" in params) this.lr = pyRound(this.lr * params.lr_factor, 6);
      if ("lr_set" in params) this.lr = Number(params.lr_set);
      if ("grad_clip" in params && params.grad_clip) { this.clip = Number(params.grad_clip); this.noise = Math.min(this.noise, 1.0); }
      if (params.amp_off) { this.amp = false; this.noise *= 0.9; }
      if (params.warm_restart) { this.k = K_BASE * 1.15; this.l_freeze = null; }
      if (params.restore_decay) { this.k = K_BASE; this.l_freeze = null; }
      if (params.smooth_osc) { this.osc = 0.0; }
      if (params.augment) { this.val_cap = null; this.val_drift = 0.0; }
      if (params.weight_decay_mult) { this.wd *= params.weight_decay_mult; }
      if (params.num_workers_mult) {
        this.workers = Math.trunc(this.workers * params.num_workers_mult);
        this.stall_left = 0; this.stall_healed = true; this.silence_pending = 0; this.btime = 118.0;
      }
      if (this.l_head !== null) { this.l_head = null; this.noise = 1.0; this.k = K_BASE; }
      this.val_spike = false;
    } else if (kind === "rollback") {
      this.val_spike = false;
      this._doRollback(("epoch" in params) ? Math.trunc(params.epoch) : Math.max(0, this.e - 2));
    } else if (kind === "restart") {
      var resume = params.resume_from || "last_good";
      if (resume === "last_good") this._doRollback(Math.max(0, this.e - 2));
      var upd = params.params_update || {};
      for (k in upd) {
        if (!Object.prototype.hasOwnProperty.call(upd, k)) continue;
        var v = upd[k];
        if (k === "batch_size") { this.batch = Math.trunc(v); this.mem_base *= 0.55; }
        else if (k === "amp") this.amp = !!v;
        else if (k === "lr") this.lr = Number(v);
        else if (k === "num_workers") this.workers = Math.trunc(v);
        else if (k === "weight_decay") this.wd = Number(v);
      }
      this.oom_active = false; this.oom_e0 = 0; this.val_spike = false;
      this.stall_left = 0; this.stall_healed = true;
      this.silence_left = 0; this.silence_pending = 0;
      this.dead = false; this.dead_reason = null;
      this.card_s += 30.0;
      this._emitInfo(this.clock, "作业带新参数重启 batch=" + this.batch);
    } else if (kind === "kill_resume") {
      this.silence_left = 0; this.silence_pending = 0; this.stall_healed = true;
      this.val_spike = false; this.card_s += 10.0;
      this._emitInfo(this.clock, "作业被监督者强制重启，心跳恢复");
    } else if (kind === "abort") {
      this.dead = true; this.dead_reason = "aborted_by_supervisor";
    }
    this._pending.push(this._mk({
      ts: this.clock, epoch: this.e, step: 0, phase: "train", loss: 0.0, kind: "control",
      message: "干预已应用 " + kind + " " + JSON.stringify(params)
    }));
  };
  SimJob.prototype._snapshot = function () {
    var out = {};
    ["k", "noise", "osc", "val_cap", "val_drift", "l_freeze", "l_head", "nan_active",
      "oom_active", "oom_ramp", "stall_left", "stall_healed", "collapse_active",
      "collapse_drop", "lr", "clip", "amp", "wd"].forEach(function (key) { out[key] = this[key]; }, this);
    return out;
  };
  SimJob.prototype._restore = function (snap) {
    for (var key in snap) if (Object.prototype.hasOwnProperty.call(snap, key)) this[key] = snap[key];
  };
  SimJob.prototype._doRollback = function (epoch) {
    var keys = Object.keys(this.snapshots).map(Number).sort(function (a, b) { return b - a; });
    for (var i = 0; i < keys.length; i++) {
      var cand = keys[i];
      if (cand > epoch) continue;
      if (this.corrupt[cand]) {
        this._pending.push(this._mk({ ts: this.clock, epoch: this.e, step: 0, phase: "train", loss: 0.0, kind: "error", code: "CKPT_CORRUPT", message: "回滚目标 e" + cand + " 检查点损坏，尝试更早快照" }));
        continue;
      }
      this._restore(this.snapshots[cand]);
      this.e = cand + 1;
      return;
    }
    this._die("CKPT_EXHAUSTED", "无完好检查点可回滚");
  };
  SimJob.prototype._fireIncidents = function (e) {
    for (var i = 0; i < this.incidents.length; i++) {
      var inc = this.incidents[i];
      if (inc.fired || inc.at_epoch !== e) continue;
      inc.fired = true;
      var t = inc.type;
      this._emitInfo(this.clock, "[事故注入] " + inc.label + " @epoch " + e);
      if (t === "loss_nan") { this.nan_active = true; this.nan_e0 = e; }
      else if (t === "loss_explosion") {
        this.l_head = (FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS) * Math.exp(-K_BASE * e)) * 15.0;
        this.l_head_e0 = e; this.noise = 6.0;
      } else if (t === "loss_plateau") {
        this.l_freeze = FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS) * Math.exp(-this.k * e);
      } else if (t === "overfitting") {
        this.val_cap = this._valAccRaw(e); this.val_drift = 0.05;
      } else if (t === "lr_oscillation") { this.osc = 0.30; }
      else if (t === "oom") { this.oom_active = true; this.oom_e0 = e; this.oom_ramp = inc.ramp === undefined ? 1.3 : inc.ramp; }
      else if (t === "dataloader_stall") { this.stall_left = inc.dur === undefined ? 4 : inc.dur; }
      else if (t === "checkpoint_corruption") { this._corrupt_at = e; }
      else if (t === "stream_silence") { this.silence_pending = inc.silent_polls === undefined ? 6 : inc.silent_polls; }
      else if (t === "acc_collapse") { this.collapse_active = true; this.collapse_drop = inc.drop === undefined ? 0.30 : inc.drop; }
      else if (t === "val_loss_spike") { this.val_spike = true; }
    }
  };
  SimJob.prototype._trainLoss = function (e) {
    if (this.nan_active) return NaN;
    if (this.l_head !== null) {
      this.l_head *= 1.7;
      return pyRound(this.l_head + this.rng.gauss(0, 0.05 * this.noise), 4);
    }
    if (this.l_freeze !== null) {
      return pyRound(this.l_freeze + this.rng.gauss(0, 0.02 * this.noise), 4);
    }
    var base = FLOOR_LOSS + (INIT_LOSS - FLOOR_LOSS) * Math.exp(-this.k * e);
    if (this.osc > 0) base += this.osc * base * Math.sin(2 * Math.PI * e / 3.0);
    return pyRound(base + this.rng.gauss(0, 0.02 * this.noise), 4);
  };
  SimJob.prototype._valAccRaw = function (e) {
    var ka = this.osc > 0 ? 0.045 : KA;
    return VMAX - (VMAX - VINIT) * Math.exp(-ka * e);
  };
  SimJob.prototype._val = function (e) {
    var acc = this._valAccRaw(e);
    if (this.val_cap !== null) {
      acc = Math.min(acc, this.val_cap);
      this.val_drift += 0.02;
    }
    if (this.collapse_active) acc = Math.max(0.03, acc - this.collapse_drop);
    acc = Math.min(0.999, Math.max(0.0, acc + this.rng.gauss(0, 0.004)));
    var vloss = (1.0 - acc) * 2.2 + 0.02 + this.val_drift;
    if (this.val_spike) vloss += 1.2;
    return [pyRound(vloss, 4), pyRound(acc, 4)];
  };
  SimJob.prototype._mem = function (e) {
    if (this.oom_active) return this.mem_base * Math.pow(this.oom_ramp, e - this.oom_e0);
    return this.mem_base + this.rng.gauss(0, 30);
  };
  SimJob.prototype._batchCostFactor = function () {
    if (this.batch < 128) return 1.35;
    if (this.batch > 128) return 0.8;
    return 1.0;
  };

  // ------------------------------------------------------------------ 诊断引擎
  function DiagnosisEngine(target_value, silence_polls) {
    this.target = target_value === undefined ? 0.94 : target_value;
    this.silence_polls = silence_polls === undefined ? 4 : silence_polls;
    this.silent_ticks = 0;
    this.train_losses = [];
    this.val = [];
    this.btimes = [];
    this._stall_run = 0;
    this.last_fire_epoch = {};
    this._silence_fired = false;
    this._last_epoch = -1;
  }
  DiagnosisEngine.prototype._diag = function (ev, anomaly, evidence) {
    this.last_fire_epoch[anomaly] = ev.epoch;
    return {
      ts: ev.ts, epoch: ev.epoch, rule_id: ruleOf(anomaly), anomaly: anomaly,
      severity: severityOf(anomaly), evidence: evidence || {},
      recommendation: (ANOMALIES[anomaly] || {}).recipe || ""
    };
  };
  DiagnosisEngine.prototype._fire = function (ev, anomaly, evidence) {
    return this._diag(ev, anomaly, evidence);
  };
  DiagnosisEngine.prototype._cool = function (ev, anomaly) {
    var last = this.last_fire_epoch[anomaly];
    return last === undefined || (ev.epoch - last) >= COOLDOWN_EPOCHS;
  };
  DiagnosisEngine.prototype.feed = function (ev) {
    var out = [];
    this.silent_ticks = 0;
    this._last_epoch = Math.max(this._last_epoch, ev.epoch);
    if (ev.kind === "error") {
      if (ev.code === "OOM") out.push(this._fire(ev, "oom", { code: ev.code, message: ev.message }));
      else if (ev.code === "CKPT_CORRUPT") out.push(this._fire(ev, "checkpoint_corrupt", { code: ev.code, message: ev.message }));
      return out;
    }
    if (ev.kind !== "metric") return out;
    if (ev.phase === "train" && !isNaN(ev.loss)) {
      pushMax(this.train_losses, ev.loss, 12);
      if (ev.batch_time_ms) pushMax(this.btimes, ev.batch_time_ms, 8);
      out = out.concat(this._lossRules(ev));
    } else if (ev.phase === "train") {
      out.push(this._fire(ev, "loss_nan", { loss: "NaN/Inf", epoch: ev.epoch }));
    }
    if (ev.phase === "val" && ev.acc !== null && ev.acc !== undefined) {
      pushMax(this.val, [ev.loss, ev.acc], 16);
      out = out.concat(this._progressRules(ev));
    }
    return out;
  };
  DiagnosisEngine.prototype.pollTick = function () {
    this.silent_ticks += 1;
    if (this.silent_ticks >= this.silence_polls && !this._silence_fired) {
      this._silence_fired = true;
      return [{
        ts: this.silent_ticks, epoch: null, rule_id: "R203", anomaly: "stream_silence",
        severity: severityOf("stream_silence"),
        evidence: { silent_polls: this.silent_ticks, threshold: this.silence_polls },
        recommendation: ANOMALIES.stream_silence.recipe
      }];
    }
    return [];
  };
  DiagnosisEngine.prototype.resetAnomaly = function (anomaly) {
    delete this.last_fire_epoch[anomaly];
    if (anomaly === "stream_silence") { this._silence_fired = false; this.silent_ticks = 0; }
  };
  DiagnosisEngine.prototype.flushStream = function () {
    this.train_losses = [];
    this.val = [];
    this.btimes = [];
    this._stall_run = 0;
  };
  DiagnosisEngine.prototype._lossRules = function (ev) {
    var out = [];
    var L = this.train_losses, i;
    if (L.length >= 6) {
      var prev = L.slice(-6, -1);
      var pm = mean(prev);
      if (this._cool(ev, "loss_explosion") && L[L.length - 1] > 3.0 * pm && L[L.length - 1] > 1.5) {
        out.push(this._fire(ev, "loss_explosion", {
          loss: L[L.length - 1], baseline_mean: pyRound(pm, 4),
          ratio: pyRound(L[L.length - 1] / pm, 2)
        }));
      } else {
        var inc = true;
        for (i = -4; i < -1; i++) if (!(L[L.length + i] < L[L.length + i + 1])) { inc = false; break; }
        if (this._cool(ev, "loss_divergence") && inc && L[L.length - 1] > 1.5 * L[L.length - 5]) {
          out.push(this._fire(ev, "loss_divergence", {
            loss_window: L.slice(-5).map(function (x) { return pyRound(x, 3); })
          }));
        }
      }
    }
    if (L.length >= 8) {
      var tail = L.slice(-8);
      var m = mean(tail);
      var front = mean(tail.slice(0, 4)), back = mean(tail.slice(4));
      var flat = Math.abs(front - back) < 0.03;
      var tmin = Math.min.apply(null, tail), tmax = Math.max.apply(null, tail);
      if (this._cool(ev, "loss_plateau") && m > 0.25 && (tmax - tmin) < 0.08 && flat) {
        out.push(this._fire(ev, "loss_plateau", {
          window_mean: pyRound(m, 4), window_range: pyRound(tmax - tmin, 4),
          half_window_shift: pyRound(Math.abs(front - back), 4)
        }));
      }
      if (this._cool(ev, "lr_oscillation") && m > 0.5) {
        var cv = pstdev(tail) / m;
        var diffs = [];
        for (i = 0; i < tail.length - 1; i++) diffs.push(tail[i + 1] - tail[i]);
        var flips = 0;
        for (i = 0; i < diffs.length - 1; i++) if (diffs[i] * diffs[i + 1] < 0) flips++;
        if (cv > 0.15 && flips >= 3) {
          out.push(this._fire(ev, "lr_oscillation", { cv: pyRound(cv, 3), window_mean: pyRound(m, 4), flips: flips }));
        }
      }
    }
    if (ev.batch_time_ms && this.btimes.length >= 4) {
      var hist = this.btimes.slice(0, -1);
      var med = median(hist);
      if (ev.batch_time_ms > 4.0 * med) {
        this._stall_run += 1;
        if (this._stall_run >= 3 && this._cool(ev, "dataloader_stall")) {
          out.push(this._fire(ev, "dataloader_stall", {
            batch_time_ms: ev.batch_time_ms, median_ms: pyRound(med, 1),
            ratio: pyRound(ev.batch_time_ms / med, 1)
          }));
        }
      } else {
        this._stall_run = 0;
      }
    }
    return out;
  };
  DiagnosisEngine.prototype._progressRules = function (ev) {
    var out = [];
    var V = this.val, i;
    if (V.length >= 2) {
      var prev_pair = V[V.length - 2];
      var prev_acc = prev_pair[1];
      if (this._cool(ev, "acc_collapse") && (prev_acc - ev.acc) > 0.10) {
        out.push(this._fire(ev, "acc_collapse", {
          prev_acc: prev_acc, acc: ev.acc, drop: pyRound(prev_acc - ev.acc, 4)
        }));
      }
    }
    if (V.length >= 4) {
      var tail = V.slice(-4);
      var rises = true;
      for (i = 0; i < 3; i++) if (!(tail[i + 1][0] > tail[i][0])) { rises = false; break; }
      if (this._cool(ev, "overfitting") && rises && (tail[3][0] - tail[0][0]) > 0.05 && (tail[3][1] - tail[0][1]) < 0.003) {
        out.push(this._fire(ev, "overfitting", {
          val_loss_window: tail.map(function (x) { return pyRound(x[0], 4); }),
          val_acc_window: tail.map(function (x) { return pyRound(x[1], 4); })
        }));
      }
    }
    if (V.length >= 13) {
      var a0 = V[V.length - 13][1], a1 = V[V.length - 1][1];
      if (this._cool(ev, "val_stall") && (a1 - a0) > -0.01 && (a1 - a0) < 0.004 && a1 < this.target - 0.005) {
        out.push(this._fire(ev, "val_stall", {
          acc_gain_12evals: pyRound(a1 - a0, 4), acc: a1, target: this.target
        }));
      }
    }
    var blocked = false;
    for (i = 0; i < out.length; i++) if (out[i].anomaly === "acc_collapse" || out[i].anomaly === "overfitting") { blocked = true; break; }
    if (!blocked && V.length >= 5 && this._cool(ev, "val_loss_spike")) {
      var prev = [];
      for (i = Math.max(0, V.length - 6); i < V.length - 1; i++) prev.push(V[i][0]);
      var pmin = Math.min.apply(null, prev);
      if (pmin > 0 && ev.loss > 1.8 * pmin && ev.loss > 0.8) {
        out.push(this._fire(ev, "val_loss_spike", {
          val_loss: pyRound(ev.loss, 4), prev_min: pyRound(pmin, 4),
          ratio: pyRound(ev.loss / pmin, 2)
        }));
      }
    }
    return out;
  };

  // ------------------------------------------------------------------ 处置手册
  function Playbook(learnedActions) {
    // 与 Python Playbook._learned_action 对齐：未知异常先查技能卡 learned_action（免 LLM）
    this.learned = learnedActions || {};
  }
  Playbook.prototype.plan = function (diag, ctx) {
    var self = this;
    function mk(kind, params, why) {
      return {
        ts: diag.ts, anomaly: diag.anomaly, kind: kind, params: params || {},
        rationale: why || "", round: ctx.round
      };
    }
    var a = ctx.anomaly;
    var strong = ctx.attempt >= 2;
    var lg = ctx.last_good_epoch;
    if (a === "loss_nan") {
      if (!strong) {
        return [mk("rollback", { epoch: lg }, "回滚到最近好检查点，隔离 NaN 权重"),
          mk("adjust", { lr_factor: 0.1, grad_clip: 1.0, amp_off: true }, "lr×0.1 + 梯度裁剪 + 关AMP，消除数值溢出根因")];
      }
      return [mk("rollback", { epoch: Math.max(0, lg - 1) }, "二次处置：回滚更早快照"),
        mk("adjust", { lr_set: 0.01, grad_clip: 0.5, amp_off: true }, "加强版：lr=0.01 + 裁剪0.5")];
    }
    if (a === "loss_explosion") {
      if (!strong) {
        return [mk("rollback", { epoch: lg }, "回滚到爆炸前检查点"),
          mk("adjust", { lr_factor: 0.1, grad_clip: 1.0 }, "lr×0.1 + 梯度裁剪，压住发散")];
      }
      return [mk("rollback", { epoch: Math.max(0, lg - 1) }, ""),
        mk("adjust", { lr_set: 0.01, grad_clip: 0.5 }, "加强版：lr=0.01")];
    }
    if (a === "loss_divergence") {
      return [mk("rollback", { epoch: lg }, "回滚检查点"),
        mk("adjust", { lr_factor: 0.1 }, "lr×0.1 终止发散")];
    }
    if (a === "loss_plateau") {
      return [mk("adjust", { warm_restart: true, lr_factor: 2.0 }, "学习率热重启×2，跳出平台期")];
    }
    if (a === "lr_oscillation") {
      if (!strong) return [mk("adjust", { lr_factor: 0.3, smooth_osc: true }, "lr×0.3 平滑震荡")];
      return [mk("adjust", { lr_factor: 0.1, smooth_osc: true }, "加强版：lr×0.1")];
    }
    if (a === "overfitting") {
      return [mk("adjust", { augment: true, weight_decay_mult: 2.0 }, "启用数据增强 + weight_decay×2，解除验证集封顶")];
    }
    if (a === "acc_collapse") {
      return [mk("rollback", { epoch: lg }, "回滚到骤降前检查点，隔离污染状态")];
    }
    if (a === "oom") {
      var half = Math.max(16, Math.trunc(ctx.batch / 2));
      if (!strong) {
        return [mk("restart", { params_update: { batch_size: half }, resume_from: "last_good" },
          "batch " + ctx.batch + "→" + half + " 重启 + 热恢复")];
      }
      var quarter = Math.max(8, Math.trunc(ctx.batch / 4));
      return [mk("restart", { params_update: { batch_size: quarter }, resume_from: "last_good" },
        "加强版：batch→" + quarter + " 重启")];
    }
    if (a === "dataloader_stall") {
      return [mk("adjust", { num_workers_mult: 2 }, "num_workers×2 解除 IO 瓶颈")];
    }
    if (a === "stream_silence") {
      return [mk("kill_resume", {}, "心跳超时：强制重启假死作业")];
    }
    if (a === "checkpoint_corrupt") {
      return [mk("rollback", { epoch: Math.max(0, lg - 1) }, "跳过损坏快照，回滚到更早完好检查点")];
    }
    if (a === "budget_risk") {
      return [mk("hitl", { question: "算力预算投影将超限，是否继续？" }, "预算护栏触发，升级人类决策")];
    }
    var learned = self.learned[a];
    if (learned && learned.kind) {
      return [mk(learned.kind, learned.params || {},
        "复用技能卡 " + (learned.skill_id || ("skill_" + a)) + " v" + (learned.version || "?") + " 的会诊处方（免 LLM）")];
    }
    return [mk("hitl", { question: "未知异常 " + a + "，需要会诊" }, "超出规则层知识边界")];
  };
  Playbook.prototype.escalateHitl = function (diag, ctx) {
    return {
      ts: diag.ts, anomaly: diag.anomaly, kind: "hitl",
      params: { question: "异常 " + diag.anomaly + " 已自动处置 " + Math.max(0, ctx.attempt - 1) + " 次未解决" },
      rationale: "超过自动处置上限，升级人类", round: ctx.round
    };
  };

  // ------------------------------------------------------------------ 预算台账（内存版）
  function Ledger(totalBudget, used) {
    this.total_budget = totalBudget === undefined ? 70.0 : totalBudget;
    this.safety = 0.9;
    this.used = used || 0.0;
    this.entries = [];
  }
  Ledger.prototype.remaining = function () { return Math.max(0.0, this.total_budget - this.used); };
  Ledger.prototype.authorize = function (spec) {
    var remaining = this.remaining();
    var safe_cap = remaining * this.safety;
    if (spec.budget_card_hours <= 0) return [false, "实验预算非法：" + spec.budget_card_hours + " h"];
    if (spec.budget_card_hours > remaining) {
      return [false, "实验预算 " + spec.budget_card_hours.toFixed(2) + "h 超过剩余算力预算 " + remaining.toFixed(2) +
        "h（总预算 " + this.total_budget.toFixed(0) + "h，已用 " + this.used.toFixed(2) + "h）"];
    }
    if (spec.budget_card_hours > safe_cap) {
      return [false, "实验预算 " + spec.budget_card_hours.toFixed(2) + "h 超出安全余量线 " + safe_cap.toFixed(2) +
        "h（剩余 " + remaining.toFixed(2) + "h），需人工确认"];
    }
    return [true, "授权 " + spec.budget_card_hours.toFixed(2) + "h / 剩余 " + remaining.toFixed(2) + "h"];
  };
  Ledger.prototype.commit = function (runId, cardHours, note) {
    var rec = { run_id: runId, actual: pyRound(cardHours, 4), note: note || "" };
    this.entries.push(rec);
    this.used += rec.actual;
    return rec;
  };

  // ------------------------------------------------------------------ 自愈监督器
  function defaultSpec(o) {
    o = o || {};
    var params = Object.assign({
      lr: 0.1, batch_size: 128, weight_decay: 5e-4, grad_clip: null, amp: true, num_workers: 4
    }, o.params || {});
    return {
      run_id: o.run_id || "console-live",
      model: o.model || "resnet18",
      dataset: o.dataset || "cifar10",
      epochs: o.epochs === undefined ? 60 : Number(o.epochs),
      target_metric: "val_acc",
      target_value: o.target_value === undefined ? 0.94 : Number(o.target_value),
      budget_card_hours: o.budget_card_hours === undefined ? 2.0 : Number(o.budget_card_hours),
      seed: o.seed === undefined ? 42 : Number(o.seed),
      mode: "sim",
      max_heal_rounds: o.max_heal_rounds === undefined ? 3 : Number(o.max_heal_rounds),
      incidents: o.incidents || [],
      params: params
    };
  }

  function runSupervisor(opts) {
    opts = opts || {};
    var spec = defaultSpec(opts);   // start() 内部会把 incidents 解析为独立注入计划
    var maxRounds = opts.maxRounds === undefined ? spec.max_heal_rounds : opts.maxRounds;
    var noHeal = !!opts.noHeal;
    if (noHeal) maxRounds = 0;
    var ledger = opts.ledger === null ? null : new Ledger(
      opts.ledgerTotal === undefined ? 70.0 : opts.ledgerTotal,
      opts.ledgerUsed === undefined ? 0.0 : opts.ledgerUsed);
    var job = new SimJob();
    var engine = new DiagnosisEngine(spec.target_value);
    var playbook = new Playbook(opts.learnedActions);
    var attempts = {}, timeline = [], diagnoses = [], actions = [], anomalies = [];
    var round = 0, status = "running", hitlReason = "";
    var lastActionKind = "", healApplied = false, lastSeenEpoch = 0;
    var perEpoch = [];

    function tl(kind, msg, ts, epoch, data) {
      var rec = { ts: fmtTs(ts || 0), kind: kind, epoch: epoch === undefined ? -1 : epoch, msg: msg };
      if (data) rec.data = data;
      timeline.push(rec);
    }
    if (ledger) {
      var auth = ledger.authorize(spec);
      if (!auth[0]) {
        tl("control", "预算护栏拦截：" + auth[1], 0.0);
        return compose("aborted", auth[1], null);
      }
    }
    tl("info", "监督器接管 " + spec.run_id + " backend=sim", 0.0);
    job.start(spec);
    var guard = 0;
    while (!job.isDone()) {
      guard += 1;
      if (guard > 10000) { tl("error", "监督器循环保护触发", 0.0); break; }
      var events = job.poll();
      var handled = {};
      if (!events.length) {
        var ticks = engine.pollTick();
        for (var ti = 0; ti < ticks.length; ti++) handle(ticks[ti], handled);
      } else {
        for (var ei = 0; ei < events.length; ei++) {
          var ev = events[ei];
          if (ev.epoch !== null && ev.epoch >= 0) lastSeenEpoch = Math.max(lastSeenEpoch, ev.epoch);
          if (ev.kind === "metric") {
            var accS = ev.acc !== null && ev.acc !== undefined ? ev.acc.toFixed(4) : "  —  ";
            var btS = ev.batch_time_ms !== null && ev.batch_time_ms !== undefined ? ev.batch_time_ms.toFixed(0) : "—";
            var memS = ev.mem_mb !== null && ev.mem_mb !== undefined ? ev.mem_mb.toFixed(0) : "—";
            var lrS = ev.lr !== null && ev.lr !== undefined ? ("" + ev.lr) : "—";
            tl("metric", "e" + ev.epoch + " loss=" + (isNaN(ev.loss) ? "nan" : ev.loss.toFixed(4)) + " acc=" + accS +
              " lr=" + lrS + " bt=" + btS + "ms mem=" + memS + "M", ev.ts, ev.epoch,
              { e: ev.epoch, phase: ev.phase, loss: isNaN(ev.loss) ? null : ev.loss, acc: ev.acc,
                lr: ev.lr, bt: ev.batch_time_ms, mem: ev.mem_mb });
            if (ev.phase === "train") {
              perEpoch.push({ e: ev.epoch, phase: "train", loss: ev.loss, lr: ev.lr, batch_time_ms: ev.batch_time_ms, mem_mb: ev.mem_mb });
            } else {
              perEpoch.push({ e: ev.epoch, phase: "val", loss: ev.loss, acc: ev.acc });
            }
          } else if (ev.kind === "error") {
            tl("error", "e" + ev.epoch + " " + ev.message, ev.ts, ev.epoch);
          } else if (!String(ev.message || "").startsWith("heartbeat")) {
            tl(ev.kind, ev.message || ev.kind, ev.ts, ev.epoch);
          }
          var ds = engine.feed(ev);
          for (var di = 0; di < ds.length; di++) {
            handle(ds[di], handled);
            if (healApplied) { healApplied = false; break; }
          }
        }
      }
      if (status !== "running") break;
      budgetWatch();
      if (status !== "running") break;
    }
    var result = job.result();
    status = (status === "running") ? (result.target_met ? "success" : "failed") : status;
    tl("control", "收工 status=" + status + " best=" + result.best_val_acc + " card=" + result.card_hours.toFixed(3) + "h", result.wall_sim_s);
    var rep = compose(status, hitlReason, result);
    if (ledger && status !== "aborted") {
      ledger.commit(spec.run_id, result.card_hours || 0.0, status + " anomalies=" + anomalies.length);
      if (rep && rep.ledger) {
        rep.ledger = { used: pyRound(ledger.used, 4), remaining: pyRound(ledger.remaining(), 4), entries: ledger.entries };
      }
    }
    return rep;

    function emitDiag(d) {
      diagnoses.push(d);
      if (!anomalies.length || anomalies[anomalies.length - 1] !== d.anomaly) anomalies.push(d.anomaly);
      tl("diag", "[" + d.rule_id + "] " + d.anomaly + "(" + d.severity + ") " + d.recommendation, d.ts,
        d.epoch, { rule_id: d.rule_id, anomaly: d.anomaly, severity: d.severity, evidence: d.evidence });
    }

    function handle(d, handled) {
      if (handled[d.anomaly]) return;
      handled[d.anomaly] = true;
      emitDiag(d);
      if (d.anomaly === "checkpoint_corrupt" && lastActionKind === "rollback") {
        tl("info", "回滚跳过损坏快照（后端自动降级），继续恢复", d.ts);
        return;
      }
      attempts[d.anomaly] = (attempts[d.anomaly] || 0) + 1;
      var attempt = attempts[d.anomaly];
      var ctx = {
        anomaly: d.anomaly, attempt: attempt, round: round + 1,
        last_good_epoch: Math.max(0, lastSeenEpoch - 1),
        batch: job.batch || spec.params.batch_size || 128,
        lr: spec.params.lr === undefined ? 0.1 : spec.params.lr,
        caps: job.capabilities()
      };
      if (attempt > MAX_ATTEMPTS_PER_ANOMALY || round >= maxRounds) {
        var act = playbook.escalateHitl(d, ctx);
        if (round >= maxRounds && attempt <= MAX_ATTEMPTS_PER_ANOMALY) {
          act.params.question = "异常 " + d.anomaly + "：已达自愈轮数上限（max_heal_rounds=" + maxRounds + "），需人类决策";
        }
        actions.push(act);
        tl("action", "HITL 升级：" + (act.params.question || ""), d.ts);
        status = "hitl_pending";
        hitlReason = act.params.question || "超过自动处置上限";
        return;
      }
      var plan = playbook.plan(d, ctx);
      round += 1;
      tl("control", "自愈第 " + round + " 轮 · " + d.anomaly + " · 尝试 " + attempt, d.ts);
      for (var i = 0; i < plan.length; i++) {
        var a = plan[i];
        if (a.kind === "hitl") {
          actions.push(a);
          tl("action", "HITL 升级：" + (a.params.question || ""), d.ts);
          status = "hitl_pending";
          hitlReason = a.params.question || "需要人类决策";
          return;
        }
        job.apply(a);
        actions.push(a);
        lastActionKind = a.kind;
        tl("action", a.kind + " " + JSON.stringify(a.params || {}) + " — " + a.rationale, d.ts,
          d.epoch, { kind: a.kind, anomaly: a.anomaly, params: a.params, rationale: a.rationale });
      }
      engine.resetAnomaly(d.anomaly);
      engine.flushStream();
      healApplied = true;
    }

    function budgetWatch() {
      if (!ledger) return;
      var used = (job.card_s || 0.0) / 3600.0;
      var perEpoch = job.card_s_per_epoch || 20.0;
      var remaining = Math.max(0, spec.epochs - job.e);
      var projected = used + remaining * perEpoch / 3600.0;
      if (projected > spec.budget_card_hours) {
        var d = {
          ts: job.clock, epoch: null, rule_id: "R300", anomaly: "budget_risk", severity: "warning",
          evidence: { used_h: pyRound(used, 3), projected_h: pyRound(projected, 3), budget_h: spec.budget_card_hours },
          recommendation: "算力预算投影超限，升级 HITL"
        };
        handle(d, {});
      }
    }

    function compose(st, reason, result) {
      var fin = Object.assign({}, result || {});
      fin.heal_rounds = round;
      fin.anomalies_seen = anomalies.slice();
      fin.attempts = Object.assign({}, attempts);
      fin.hitl_reason = reason || "";
      return {
        status: st,
        final: fin,
        card_hours_used: fin.card_hours || 0.0,
        timeline: timeline,
        diagnoses: diagnoses,
        actions: actions,
        anomalies: anomalies.slice(),
        perEpoch: perEpoch,
        ledger: ledger ? { used: pyRound(ledger.used, 4), remaining: pyRound(ledger.remaining(), 4), entries: ledger.entries } : null
      };
    }
  }

  var api = {
    PyRandom: PyRandom,
    SimJob: SimJob,
    DiagnosisEngine: DiagnosisEngine,
    Playbook: Playbook,
    Ledger: Ledger,
    runSupervisor: runSupervisor,
    defaultSpec: defaultSpec,
    INCIDENT_LIBRARY: INCIDENT_LIBRARY,
    UNCLASSIFIED_INCIDENTS: UNCLASSIFIED_INCIDENTS,
    ANOMALIES: ANOMALIES,
    pyRound: pyRound
  };
  global.AutoLabCore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
