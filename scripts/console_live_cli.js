/* Node CLI for parity testing the JS deterministic core against the Python engine.
 * usage: node console_live_cli.js <cases.json> <out.json>
 */
const fs = require("fs");
const path = require("path");
const core = require(path.join(__dirname, "console_live_engine.js"));

const casesPath = process.argv[2];
const outPath = process.argv[3];
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const out = cases.map(function (c) {
  const r = core.runSupervisor(c.opts || {});
  // NaN -> null for JSON parity
  const perEpoch = (r.perEpoch || []).map(function (p) {
    const o = { e: p.e, phase: p.phase };
    if ("loss" in p) o.loss = Number.isFinite(p.loss) ? p.loss : null;
    if ("acc" in p) o.acc = p.acc;
    if ("lr" in p) o.lr = p.lr;
    if ("batch_time_ms" in p) o.batch_time_ms = p.batch_time_ms;
    if ("mem_mb" in p) o.mem_mb = p.mem_mb;
    return o;
  });
  return {
    id: c.id,
    status: r.status,
    best_val_acc: r.final.best_val_acc,
    final_val_acc: r.final.final_val_acc,
    epochs_done: r.final.epochs_done,
    card_hours: r.final.card_hours,
    target_met: r.final.target_met,
    heal_rounds: r.final.heal_rounds,
    anomalies: r.anomalies,
    diagnoses: r.diagnoses.map(function (d) { return [d.rule_id, d.anomaly, d.severity]; }),
    actions: r.actions.map(function (a) { return [a.kind, a.anomaly, a.params || {}]; }),
    perEpoch: perEpoch,
  };
});
fs.writeFileSync(outPath, JSON.stringify({ results: out }, null, 2), "utf8");
console.log("js cases:", out.length, "->", outPath);
