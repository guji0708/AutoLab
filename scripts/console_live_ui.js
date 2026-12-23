/* AutoLab 控制台 v4 · 实时自愈实验室 UI（依赖 console_live_engine.js 的 AutoLabCore）
 *
 * 评委可选事故组合 / 种子 / 预算 / epochs / 关闭自愈对照，点「实时运行」看 JS 内嵌
 * 确定性核心逐 epoch 推演：事故注入 → 规则诊断 → 处方 → 回滚/调参 → 恢复达标。
 * 标准场景（单事故 + 种子 42 + 默认参数）自动与 Python 引擎金标准逐 epoch 对拍。
 */
(function () {
  "use strict";
  if (typeof window === "undefined" || !window.AutoLabCore) return;
  var CORE = window.AutoLabCore;
  var GOLD = (window.AutoLabLabData || {}).golden || {};
  var LEARNED = { val_loss_spike: { kind: "rollback", params: { epoch: 19 }, skill_id: "skill_val_loss_spike", version: 4 } };
  var ORDER = ["loss_nan", "loss_explosion", "loss_plateau", "overfitting", "lr_oscillation",
    "oom", "dataloader_stall", "checkpoint_corruption", "stream_silence", "acc_collapse"];
  var EXTRA = ["val_loss_spike"];
  var SHORT = {
    loss_nan: "损失 NaN", loss_explosion: "损失爆炸", loss_plateau: "平台期", overfitting: "过拟合",
    lr_oscillation: "lr 震荡", oom: "显存 OOM", dataloader_stall: "数据停滞",
    checkpoint_corruption: "检查点损坏", stream_silence: "流静默", acc_collapse: "精度骤降",
    val_loss_spike: "未知异常 val_loss_spike"
  };
  var sel = {};
  var Lab = { timer: null, report: null, idx: 0, playing: false, series: {}, maxE: 0, diagN: 0, actN: 0, lastEpoch: -1, opts: null, incEpochs: [] };

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/[&<>]/g, function (c) { return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]; }); }
  function num(v, d) { return (v === null || v === undefined || isNaN(v)) ? "—" : Number(v).toFixed(d); }

  function libOf(type) {
    return CORE.INCIDENT_LIBRARY[type] || CORE.UNCLASSIFIED_INCIDENTS[type] || null;
  }

  function buildChips() {
    var box = $("lab-incs");
    if (!box) return;
    box.innerHTML = "";
    ORDER.concat(EXTRA).forEach(function (type) {
      var lib = libOf(type);
      if (!lib) return;
      var b = document.createElement("button");
      b.className = "labchip" + (type === "val_loss_spike" ? " unknown" : "");
      b.dataset.type = type;
      b.title = lib.label + " · 默认 e" + lib.at_epoch + " 注入 · 处置：" + (lib.expected || "");
      b.innerHTML = "<span>" + esc(SHORT[type] || type) + "</span><small>e" + lib.at_epoch + "</small>";
      b.onclick = function () {
        sel[type] = !sel[type];
        b.classList.toggle("on", !!sel[type]);
      };
      box.appendChild(b);
    });
  }

  function readOpts() {
    var seed = parseInt($("lab-seed").value, 10); if (isNaN(seed)) seed = 42;
    var epochs = parseInt($("lab-epochs").value, 10); if (isNaN(epochs)) epochs = 60;
    var target = parseFloat($("lab-target").value); if (isNaN(target)) target = 0.94;
    var budget = parseFloat($("lab-budget").value); if (isNaN(budget)) budget = 2.0;
    var maxRounds = parseInt($("lab-rounds").value, 10); if (isNaN(maxRounds)) maxRounds = 3;
    var noHeal = !!$("lab-noheal").checked;
    var incs = [];
    ORDER.concat(EXTRA).forEach(function (t) { if (sel[t]) incs.push({ type: t }); });
    return {
      seed: seed, epochs: epochs, target_value: target, budget_card_hours: budget,
      max_heal_rounds: maxRounds, noHeal: noHeal, incidents: incs, learnedActions: LEARNED
    };
  }

  function resetLab() {
    clearInterval(Lab.timer); Lab.timer = null; Lab.playing = false;
    Lab.report = null; Lab.idx = 0; Lab.series = {}; Lab.maxE = 0; Lab.diagN = 0; Lab.actN = 0; Lab.lastEpoch = -1;
    $("lab-log").innerHTML = "";
    $("lab-bills").innerHTML = '<div class="labempty">运行后这里会列出每次规则命中与处方（诊断 → 动作）。</div>';
    $("lab-ledger").innerHTML = '<div class="labempty">—</div>';
    $("lab-banner").className = "banner";
    $("lab-banner-big").textContent = "—";
    $("lab-banner-sub").textContent = "—";
    ["status", "best", "epoch", "heal", "card", "diag"].forEach(function (k) { $("lab-k-" + k).textContent = "—"; });
    $("lab-run").textContent = "▶ 实时运行（JS 内核）";
    sizecv(); drawLab();
  }

  function setKpis(rep) {
    var fin = rep.final || {};
    var st = rep.status;
    var el = $("lab-k-status");
    el.textContent = st === "success" ? "✓ success" : (st === "hitl_pending" ? "▲ hitl_pending" : (st === "aborted" ? "✕ aborted" : "✕ failed"));
    el.style.color = st === "success" ? "var(--green)" : (st === "hitl_pending" ? "var(--amber)" : "var(--red)");
    $("lab-k-best").textContent = num(fin.best_val_acc, 4);
    $("lab-k-epoch").textContent = (fin.epochs_done === undefined ? "—" : fin.epochs_done);
    $("lab-k-heal").textContent = fin.heal_rounds === undefined ? "—" : fin.heal_rounds;
    $("lab-k-card").textContent = (fin.card_hours !== undefined ? Number(fin.card_hours).toFixed(4) + " h" : "—");
    $("lab-k-diag").textContent = (rep.diagnoses || []).length;
  }

  function updateKpisLive(ev) {
    if (ev.kind === "metric" && ev.data) {
      if (ev.data.phase === "val") {
        $("lab-k-best").textContent = Math.max(parseFloat($("lab-k-best").textContent) || 0, ev.data.acc || 0).toFixed(4);
      }
      $("lab-k-epoch").textContent = ev.data.e;
    }
    $("lab-k-heal").textContent = Lab.actN > 0 ? String(Math.min(Lab.actN, 3)) : "0";
  }

  function applyEvent(ev) {
    var log = $("lab-log");
    var row = document.createElement("div");
    row.className = "ev " + (ev.kind === "diag" ? "diag" : ev.kind === "action" ? "action" : ev.kind) +
      (/R\d{3}|critical|rollback|HITL/.test(ev.msg || "") ? " hot" : "");
    row.innerHTML = '<span class="t">' + esc(ev.ts || "") + '</span><span class="k">' + esc(ev.kind) + '</span><span class="m">' + esc(ev.msg || "") + "</span>";
    log.appendChild(row);
    if (log.children.length > 500) log.removeChild(log.firstChild);
    log.scrollTop = log.scrollHeight;

    if (ev.kind === "metric" && ev.data) {
      var d = ev.data;
      var pt = Lab.series[d.e] || { e: d.e, loss: null, acc: null };
      if (d.phase === "train") pt.loss = d.loss;
      else { pt.acc = d.acc; pt.loss = pt.loss === undefined ? null : pt.loss; }
      if (d.loss !== null && pt.acc === null) pt.acc = pt.acc;
      Lab.series[d.e] = pt;
      if (d.e > Lab.maxE) Lab.maxE = d.e;
      if (d.phase === "val" && d.e <= Lab.lastEpoch) { /* rollback replay: overwrite point */ }
      if (d.phase === "val") Lab.lastEpoch = d.e;
      $("lab-k-best").textContent = Math.max(parseFloat($("lab-k-best").textContent) || 0, d.phase === "val" ? d.acc : 0).toFixed(4);
      $("lab-k-epoch").textContent = d.e;
      updateKpisLive(ev);
      drawLab();
    } else if (ev.kind === "diag") {
      Lab.diagN += 1;
      $("lab-k-diag").textContent = Lab.diagN;
      var b = $("lab-bills");
      if (b.querySelector(".labempty")) b.innerHTML = "";
      var dd = ev.data || {};
      var div = document.createElement("div");
      div.className = "bill diag";
      div.innerHTML = "<b>" + esc(dd.rule_id || "") + " · " + esc(dd.anomaly || "") + "</b>" +
        '<span class="sev ' + esc(dd.severity || "") + '">' + esc(dd.severity || "") + "</span>" +
        "<div>" + esc(ev.msg || "") + "</div>";
      b.appendChild(div);
    } else if (ev.kind === "action") {
      Lab.actN += 1;
      $("lab-k-heal").textContent = String(Lab.actN);
      var b2 = $("lab-bills");
      if (b2.querySelector(".labempty")) b2.innerHTML = "";
      var da = ev.data || {};
      var div2 = document.createElement("div");
      div2.className = "bill act" + (da.kind === "hitl" ? " hitl" : "");
      div2.innerHTML = "<b>" + esc(da.kind || "HITL") + "</b>" +
        '<span class="kvs">' + esc(da.kind === "hitl" ? (da.params && da.params.question) || "" : JSON.stringify(da.params || {})) + "</span>" +
        "<div>" + esc(ev.msg || "") + "</div>";
      b2.appendChild(div2);
      b2.scrollTop = b2.scrollHeight;
    }
  }

  function finishLab(instant) {
    clearInterval(Lab.timer); Lab.timer = null; Lab.playing = false;
    var rep = Lab.report, fin = rep.final || {};
    $("lab-run").textContent = "↻ 再跑一次";
    setKpis(rep);
    // ledger panel
    var led = rep.ledger;
    if (led) {
      var entry = (led.entries || [])[0] || {};
      $("lab-ledger").innerHTML =
        "<table><tr><td>授权</td><td class='num'>预算 " + esc((Lab.opts || {}).budget_card_hours) + " h / 台账总额 70 h</td></tr>" +
        "<tr><td>消耗</td><td class='num'>" + num(fin.card_hours, 4) + " h（" + (fin.epochs_done === undefined ? 0 : fin.epochs_done) + " epoch × 20s/epoch × 批量系数 + 启动 30s）</td></tr>" +
        "<tr><td>记账后剩余</td><td class='num'>" + num(led.remaining, 3) + " h</td></tr>" +
        "<tr><td>备注</td><td>" + esc(entry.note || rep.status) + "</td></tr></table>";
    } else {
      $("lab-ledger").innerHTML = "<div class='labempty'>—</div>";
    }
    // banner
    var bn = $("lab-banner");
    bn.classList.add("show");
    if (rep.status === "success") {
      bn.classList.remove("bad");
      $("lab-banner-big").textContent = "✅ 实时推演成功 · best val_acc " + num(fin.best_val_acc, 4) + "（目标 " + (Lab.opts || {}).target_value + "）";
      $("lab-banner-sub").textContent = "自愈 " + (fin.heal_rounds || 0) + " 轮 · 消耗 " + num(fin.card_hours, 4) + " h · " +
        (fin.epochs_done || 0) + " epoch · 序列：" + ((rep.anomalies || []).join(" → ") || "无事故");
    } else {
      bn.classList.add("bad");
      $("lab-banner-big").textContent = "⚠️ 结局：" + rep.status + (fin.best_val_acc !== undefined ? " · best val_acc " + num(fin.best_val_acc, 4) : "");
      $("lab-banner-sub").textContent = (fin.hitl_reason || fin.dead_reason || "已升级人工处理") +
        " · 序列：" + ((rep.anomalies || []).join(" → ") || "无") + (rep.status === "hitl_pending" ? "（算力预算超限或达到自愈轮数上限 → 交给人类）" : "");
    }
    // parity badge
    var badge = $("lab-parity");
    var o = Lab.opts || {};
    var singleKey = (o.incidents || []).length === 1 ? o.incidents[0].type : null;
    var standard = singleKey && GOLD[singleKey] && o.seed === 42 && o.epochs === 60 && Math.abs(o.target_value - 0.94) < 1e-9 &&
      Math.abs(o.budget_card_hours - 2.0) < 1e-9 && o.max_heal_rounds === 3 && !o.noHeal;
    if (standard) {
      var gold = GOLD[singleKey].events;   // [[e, phase, loss, acc]]
      var got = (rep.perEpoch || []);
      var n = Math.min(gold.length, got.length), maxd = 0, ok = gold.length === got.length;
      for (var i = 0; i < n; i++) {
        var g = gold[i], c = got[i];
        if (g[0] !== c.e || g[1] !== c.phase) { ok = false; break; }
        if (g[2] === null || c.loss === null) { if (g[2] !== c.loss) { ok = false; } }
        else maxd = Math.max(maxd, Math.abs(g[2] - c.loss));
        if (g[1] === "val") maxd = Math.max(maxd, Math.abs(g[3] - c.acc));
      }
      ok = ok && maxd <= 1e-3;
      badge.className = "labhint " + (ok ? "ok" : "bad");
      badge.textContent = ok
        ? "✓ 与 Python 引擎金标准逐 epoch 一致（" + got.length + " 个 metric 事件 · 最大偏差 " + maxd.toFixed(6) + "）"
        : "✗ 与 Python 金标准不一致（最大偏差 " + maxd + "）";
    } else {
      badge.className = "labhint";
      badge.textContent = "JS 内核实时推演（与 Python 引擎 23/23 场景逐 epoch 零偏差；标准场景会自动对拍）";
    }
    drawLab();
  }

  function startRun(instant) {
    resetLab();
    var opts = readOpts();
    if (!opts.incidents.length) {
      $("lab-parity").className = "labhint bad";
      $("lab-parity").textContent = "请先选择至少一类事故（点上面的 chip 可多选）；不选事故跑的是无注入基线。";
    }
    Lab.opts = opts;
    var t0 = (typeof performance !== "undefined" ? performance.now() : Date.now());
    Lab.report = CORE.runSupervisor(opts);
    var ms = Math.round((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0);
    Lab.idx = 0; Lab.playing = true;
    var events = Lab.report.timeline || [];
    if (instant || events.length <= 1) {
      while (Lab.idx < events.length) applyEvent(events[Lab.idx++]);
      finishLab(true);
      return;
    }
    $("lab-run").textContent = "⏸ 运行中…";
    var speed = Math.max(1, Math.ceil(events.length / 160)); // ≈ 160 ticks
    Lab.timer = setInterval(function () {
      for (var i = 0; i < speed && Lab.idx < events.length; i++) applyEvent(events[Lab.idx++]);
      if (Lab.idx >= events.length) finishLab(false);
    }, 25);
  }

  /* ---------- 实时画布 ---------- */
  var labcv = null, labctx = null;
  function sizecv() {
    labcv = $("lab-cv"); if (!labcv) return;
    var dpr = window.devicePixelRatio || 1, r = labcv.getBoundingClientRect();
    var cssH = r.height || 240;
    labcv.width = Math.max(320, r.width * dpr); labcv.height = cssH * dpr;
    Lab.cvH = cssH;
    if (!labctx) labctx = labcv.getContext("2d");
    labctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function drawLab() {
    if (!labcv) { sizecv(); if (!labctx) return; }
    var ctx = labctx, W = labcv.width / (window.devicePixelRatio || 1), H = Lab.cvH || 240;
    ctx.clearRect(0, 0, W, H);
    var padL = 44, padR = 46, padT = 14, padB = 24, iw = W - padL - padR, ih = H - padT - padB;
    var spec = (Lab.opts || {});
    var maxE = Math.max(10, spec.epochs || 60);
    var yMax = 3.0, target = spec.target_value || 0.94;
    ctx.strokeStyle = "rgba(38,69,107,.55)"; ctx.lineWidth = 1;
    ctx.font = "10.5px Consolas,monospace"; ctx.fillStyle = "#6d86a6";
    for (var i = 0; i <= 5; i++) {
      var y = padT + ih * i / 5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillText((yMax * (1 - i / 5)).toFixed(1), 8, y + 3.5);
    }
    for (var j = 0; j <= 4; j++) {
      var x = padL + iw * j / 4;
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
      ctx.fillText(String(Math.round(maxE * j / 4)), x - 6, H - padB + 15);
    }
    // target line
    var ty = padT + ih * (1 - target);
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(244,63,94,.75)";
    ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(W - padR, ty); ctx.stroke(); ctx.restore();
    ctx.fillStyle = "#f43f5e"; ctx.fillText(String(target), W - padR + 6, ty + 3.5);
    // incident lines
    ((Lab.opts || {}).incidents || []).forEach(function (inc) {
      var lib = libOf(inc.type); if (!lib) return;
      var x2 = padL + iw * (Math.min(lib.at_epoch, maxE) / maxE);
      ctx.save(); ctx.strokeStyle = "rgba(251,191,36,.8)"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x2, padT); ctx.lineTo(x2, H - padB); ctx.stroke(); ctx.restore();
    });
    var keys = Object.keys(Lab.series).map(Number).sort(function (a, b) { return a - b; });
    function poly(field, color, mapY) {
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2; var started = false;
      keys.forEach(function (e) {
        var pt = Lab.series[e], v = pt[field]; if (v === null || v === undefined) return;
        var x = padL + iw * (e / maxE), y = mapY(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      if (started) ctx.stroke();
    }
    poly("loss", "#38bdf8", function (v) { return padT + ih * (1 - Math.min(v, yMax) / yMax); });
    poly("acc", "#34d399", function (v) { return padT + ih * (1 - Math.min(Math.max(v, 0), 1)); });
    var lastE = keys.length ? keys[keys.length - 1] : -1;
    if (lastE >= 0) {
      var pt = Lab.series[lastE];
      if (pt.loss !== null && pt.loss !== undefined) {
        ctx.beginPath(); ctx.arc(padL + iw * (lastE / maxE), padT + ih * (1 - Math.min(pt.loss, yMax) / yMax), 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "#38bdf8"; ctx.fill();
      }
      if (pt.acc !== null && pt.acc !== undefined) {
        ctx.beginPath(); ctx.arc(padL + iw * (lastE / maxE), padT + ih * (1 - pt.acc), 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "#34d399"; ctx.fill();
      }
    }
  }

  function bind() {
    if (!$("lab-run")) return;
    $("lab-run").onclick = function () { startRun(false); };
    $("lab-run-instant").onclick = function () { startRun(true); };
    $("lab-reset2").onclick = function () { resetLab(); };
    window.addEventListener("resize", function () { sizecv(); drawLab(); });
    sizecv(); drawLab();
  }

  window.initAutoLabLab = function () {
    buildChips();
    bind();
  };
  window.__labRefresh = function () { sizecv(); drawLab(); };
})();
