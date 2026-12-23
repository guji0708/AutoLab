"""AutoLab Swarmflow 编排脚本 —— 五 Agent 实验闭环的集群形态。

在 jiuwenswarm 团队会话中执行（Leader 调用 swarmflow 工具生成或指定本文件）；
确定性核心（监督器/诊断/自愈/蒸馏）由 autolab 包提供，Agent 只做方案、
会诊与叙事 —— 冷启动有规则兜底，LLM 失联也能跑完全程。

离线调试（无 jiuwenswarm）:
    python autolab/swarm/pipeline.py --offline
在线运行（需 jiuwenswarm + 模型配置）:
    由 Leader 以 swarmflow(script_path=..., args={"goal": "..."} ) 执行
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
from pathlib import Path

META = {
    "name": "autolab-experiment",
    "description": "AutoLab 自我进化实验闭环：意图→方案→执行→自愈→报告→蒸馏",
    "phases": ["设计", "编码", "执行", "报告", "蒸馏"],
}

# ---- 结构化输出契约 --------------------------------------------------

SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},
        "dataset": {"type": "string"},
        "epochs": {"type": "integer", "minimum": 5, "maximum": 200},
        "target_value": {"type": "number"},
        "budget_card_hours": {"type": "number", "minimum": 0.1},
        "params": {
            "type": "object",
            "properties": {
                "lr": {"type": "number"},
                "batch_size": {"type": "integer"},
                "weight_decay": {"type": "number"},
                "amp": {"type": "boolean"},
                "num_workers": {"type": "integer"},
            },
        },
    },
    "required": ["model", "dataset", "epochs", "target_value",
                 "budget_card_hours"],
}

APPROVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "comment": {"type": "string"},
    },
    "required": ["ok"],
}

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_numbers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary"],
}

HEAL_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string",
                    "enum": ["apply", "modify", "escalate", "no_action"]},
        "action": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["verdict", "rationale"],
}


def _bootstrap():
    """确保 autolab 包可导入（脚本可能被复制到任意位置执行）。"""
    try:
        import autolab  # noqa: F401
        return
    except ImportError:
        pass
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    import autolab  # noqa: F401


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---- LLM 会诊处方解析（B2：未知异常 → 诊断医生会诊 → 技能沉淀）-------

ALLOWED_ACTION_KINDS = {"rollback", "adjust", "restart", "kill_resume", "abort", "hitl"}
ADJUST_KEYS = {"lr_factor", "lr_set", "grad_clip", "amp_off", "warm_restart",
               "restore_decay", "smooth_osc", "augment", "weight_decay_mult",
               "num_workers_mult"}


def _coerce(v):
    s = str(v).strip()
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        return float(s) if ("." in s or "e" in low) else int(s)
    except ValueError:
        return s


def _parse_action(text: str) -> tuple[str, dict]:
    """解析诊断医生会诊给出的动作串 → (kind, params)。

    支持两种写法：
      - JSON: {"kind": "adjust", "params": {"lr_factor": 0.5}}
      - 紧凑 DSL: "adjust lr_factor=0.5 grad_clip=1.0" / "rollback epoch=18"
    只接受动作词表内的 kind 与后端已实现的参数名，防止模型幻觉出无效动作。
    """
    import re

    t = (text or "").strip()
    if not t:
        return "", {}
    kind, params = "", {}
    if t.startswith("{"):
        try:
            obj = json.loads(t)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            kind = str(obj.get("kind") or "").strip().lower()
            raw = obj.get("params") if isinstance(obj.get("params"), dict) else {
                k: v for k, v in obj.items() if k != "kind"}
            params = dict(raw)
    if not kind:
        toks = [x for x in re.split(r"[\s,;]+", t) if x]
        kind = toks[0].lower()
        for tok in toks[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                params[k.strip()] = _coerce(v)
    if kind not in ALLOWED_ACTION_KINDS:
        return "", {}
    if kind == "adjust":
        params = {k: v for k, v in params.items() if k in ADJUST_KEYS}
        if not params:
            return "", {}
    elif kind == "restart":
        upd = dict(params.get("params_update") or {})
        for k in ("batch_size", "num_workers", "amp"):
            if k in params:
                upd[k] = params.pop(k)
        params["params_update"] = upd
        params.setdefault("resume_from", "last_good")
    elif kind == "rollback":
        if "epoch" in params:
            try:
                params["epoch"] = max(0, int(params["epoch"]))
            except (TypeError, ValueError):
                params.pop("epoch", None)
    return kind, params


# ---- 确定性核心驱动 --------------------------------------------------

def _run_core(spec, backend: str, echo, consult=None):
    """在线程池里跑监督器闭环（阻塞）；echo 用于集群叙事。

    作业实例化统一走适配器注册表（autolab.adapters）—— sim / real / 第三方插件。
    """
    from autolab.adapters import UnsupportedSpec, create_job
    from autolab.budget.ledger import CardHourLedger
    from autolab.healing.supervisor import HealingSupervisor

    spec.mode = backend
    try:
        job = create_job(spec)
    except UnsupportedSpec:
        raise                      # 能力不覆盖：明确报错，不静默降级
    except Exception as exc:
        if backend == "real":      # torch 缺失等 → 降级模拟（同能力范围内）
            echo(f"[降级] 真实后端不可用（{exc}），切换模拟后端")
            spec.mode = "sim"
            job = create_job(spec)
        else:
            raise

    ledger = CardHourLedger(str(_repo_root() / "runs" / "ledger.jsonl"))
    sup = HealingSupervisor(spec, job, ledger=ledger,
                            on_event=lambda ev: _emit(ev, echo),
                            consult=consult,
                            skills_dir=str(_repo_root() / "skills"))
    return sup.run()


def _emit(ev, echo):
    """把监督器的紧凑事件 dict 转成集群日志行（metric 全量 + 其余带类标）。"""
    if isinstance(ev, dict):
        t = ev.get("t", "info")
        msg = ev.get("msg", "")
        echo(msg if t == "metric" else f"[{t}] {msg}")
        return
    # 兼容直接传入 MetricEvent 的调用方
    kind = getattr(ev, "kind", "info")
    if kind == "epoch_end":
        echo(f"epoch {ev.epoch} loss={ev.loss:.3f}"
             + (f" val_acc={ev.acc:.3f}" if ev.acc is not None else ""))
    elif kind in ("error", "control"):
        echo(f"[{ev.kind}] {ev.code or ''} {ev.message or ''}".rstrip())


def _skills_digest(limit: int = 8) -> str:
    """供首席科学家检索的已有技能卡摘要（窄域优先的依据）。"""
    import json
    d = _repo_root() / "skills"
    out = []
    if d.exists():
        for p in sorted(d.glob("skill_*.json"))[:limit]:
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    f"- {c['swarm_skill']['name']} v{c['version']}"
                    f"（{c['stats']['observed_runs']} 次 / 成功率 "
                    f"{c['stats']['success_rate']:.0%}）: {c['swarm_skill']['when_to_use']}")
            except Exception:
                continue
    return "\n".join(out) or "（技能库为空 —— 首次运行，冷启动）"


def _spec_from_goal(goal: str, args: dict) -> dict:
    """确定性兜底：从目标句解析 spec 字段（不绑定固定模型/数据集）。

    优先级：显式参数 > 目标句解析 > 所选适配器的 defaults > 通用兜底。
    解析不认识的模型/数据集名字会如实填入，由后续能力校验明确报错。
    """
    from autolab.adapters import get_adapter
    from autolab.core.goal import parse_goal

    backend = str(args.get("backend", "sim")).lower()
    base = {"model": "resnet18", "dataset": "cifar10", "epochs": 60,
            "target_value": 0.94, "budget_card_hours": 2.0}
    try:
        ad = get_adapter(backend)
        for k in ("model", "dataset"):
            if ad.defaults.get(k):
                base[k] = ad.defaults[k]
    except Exception:
        pass
    fields = parse_goal(goal, args)
    out = dict(base)
    for k, v in fields.items():
        if k != "params":
            out[k] = v
    if "params" in fields:
        out["params"] = fields["params"]
    return out


# ---- Swarmflow 主流程 ------------------------------------------------

def _normalize_args(args):
    """swarmflow 工具的 args 是字符串参数；兼容 dict / JSON 字符串 / 纯目标句。"""
    if args is None:
        return {}
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return {}
        try:
            loaded = json.loads(text)
        except Exception:
            return {"goal": text}
        return dict(loaded) if isinstance(loaded, dict) else {"goal": text}
    return dict(args)


async def run(args: dict = None):
    args = _normalize_args(args)
    _bootstrap()

    try:
        from swarmflow import agent, human, phase, log
    except ImportError as exc:
        raise RuntimeError(
            "本脚本需在 jiuwenswarm Swarmflow 运行时内执行"
            "（离线调试请用: python autolab/swarm/pipeline.py --offline）"
        ) from exc

    goal = args.get("goal") or "ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时"
    backend = str(args.get("backend", "sim")).lower()
    incidents = args.get("incidents", [])

    # ---- 阶段 1: 设计 ----
    phase("设计")
    skills_digest = _skills_digest()
    try:
        from autolab.adapters import describe_capabilities
        cap_digest = describe_capabilities()
    except Exception:
        cap_digest = ""
    spec_draft = None
    try:
        spec_draft = await agent(
            f"用户实验目标: {goal}\n\n"
            f"集群已有技能卡（窄域优先，复用免坑经验）:\n{skills_digest}\n\n"
            f"集群可用训练后端与能力范围（model/dataset 必须落在其中，不要私自替换用户写的任务）:\n"
            f"{cap_digest}\n\n"
            f"输出 ExperimentSpec。预算必须 ≤ 目标句中的预算；"
            f"目标不可达时给可达区间并选保守值。",
            label="chief-scientist", phase="设计", schema=SPEC_SCHEMA)
    except Exception as exc:
        log(f"首席科学家 Agent 失联（{exc}），确定性兜底生成 spec")

    from autolab.core.types import ExperimentSpec
    base = _spec_from_goal(goal, {**args, "backend": backend})
    parsed_params = base.pop("params", {}) or {}
    if isinstance(spec_draft, dict):
        # LLM 常见偏差：目标值写成百分数（94 而非 0.94）、数据集大小写
        draft = dict(spec_draft)
        tv = draft.get("target_value")
        if isinstance(tv, (int, float)) and tv > 1.0:
            draft["target_value"] = round(float(tv) / 100.0, 4)
        if isinstance(draft.get("dataset"), str):
            draft["dataset"] = draft["dataset"].strip().lower()
        if isinstance(draft.get("model"), str):
            draft["model"] = draft["model"].strip().lower()
        for k in ("model", "dataset", "epochs", "target_value",
                  "budget_card_hours"):
            if draft.get(k) is not None:
                base[k] = draft[k]
    # 显式参数优先级最高（命令行/调用方指定；epochs 同时是事故注入的 epoch 轴）
    for arg_key, key in (("model", "model"), ("dataset", "dataset"),
                         ("target", "target_value"), ("target_value", "target_value"),
                         ("budget", "budget_card_hours"),
                         ("budget_card_hours", "budget_card_hours"),
                         ("epochs", "epochs")):
        if args.get(arg_key) is not None:
            v = args[arg_key]
            base[key] = int(v) if key == "epochs" else (
                float(v) if key in ("target_value", "budget_card_hours") else str(v).lower())
    params = dict(ExperimentSpec().params)
    params.update((spec_draft or {}).get("params", {}) or {})
    params.update(parsed_params)      # 目标句/显式指定的超参优先于 LLM 猜测
    spec = ExperimentSpec(mode=backend, incidents=incidents, **base, params=params)

    # 能力校验：所选后端不支持该模型/数据集 → 明确中止并给出指引（不静默替换任务）
    from autolab.adapters import UnsupportedSpec, check_spec
    try:
        ok_cap, why_cap = check_spec(spec)
    except UnsupportedSpec as exc:
        ok_cap, why_cap = False, str(exc)
    if not ok_cap:
        log(f"能力校验未通过：{why_cap}")
        return {"status": "aborted", "reason": why_cap, "spec": spec.__dict__}

    from autolab.budget.ledger import CardHourLedger
    ledger = CardHourLedger(str(_repo_root() / "runs" / "ledger.jsonl"))
    ok, reason = ledger.authorize(spec)
    remain = ledger.remaining()

    approval = None
    try:
        approval = await human(
            f"实验方案待批准：\n- 目标: {goal}\n"
            f"- 模型/数据: {spec.model} / {spec.dataset}\n"
            f"- epochs={spec.epochs}, 目标 {spec.target_metric}≥{spec.target_value}\n"
            f"- 卡时预算 {spec.budget_card_hours}h"
            f"（授权{'通过' if ok else '拒绝: ' + reason}，台账剩余 {remain:.1f}h）\n"
            f"批准执行吗？",
            schema=APPROVAL_SCHEMA, label="方案批准", phase="设计")
    except Exception as exc:
        log(f"HITL 通道异常（{exc}），按 ledger 授权结论继续")
    if approval is not None and approval.get("ok") is False:
        log(f"用户否决: {approval.get('comment', '')}")
        return {"status": "aborted", "reason": approval.get("comment", "用户否决"),
                "spec": spec.__dict__}
    if not ok:
        return {"status": "aborted", "reason": f"预算拒绝: {reason}",
                "spec": spec.__dict__}

    # ---- 阶段 2: 编码 ----
    phase("编码")
    if backend == "real":
        await agent(
            f"按窄域模板生成训练配置并 CPU 干跑自检（≤2 次自修）:\n"
            f"{spec.__dict__}\n协议三件套: 指标流 JSONL + control.json + 每 epoch ckpt。",
            label="algorithm-engineer", phase="编码")
    else:
        log("模拟后端：确定性模板就绪，跳过代码生成")

    # ---- 阶段 3: 执行（自愈闭环在线程池跑，事件流回集群日志）----
    phase("执行")
    loop = asyncio.get_running_loop()
    consult_q: asyncio.Queue = asyncio.Queue()

    def _consult(diag, ctx):
        """监督器线程 → 主协程投递会诊请求并等待结果（agent 在主任务作用域内调用）。"""
        fut = concurrent.futures.Future()
        loop.call_soon_threadsafe(consult_q.put_nowait, (diag, ctx, fut))
        return fut.result(timeout=180)

    async def _consult_async(diag, ctx):
        """未知异常 → 诊断医生 Agent 真模型会诊 → HealingAction。"""
        from autolab.core.types import HealingAction

        ev = diag.evidence or {}
        prompt = (
            f"规则层遇到未收录异常，请会诊开方。\n"
            f"- 异常: {diag.anomaly}（severity={diag.severity}，规则 {diag.rule_id}）\n"
            f"- 证据: {json.dumps(ev, ensure_ascii=False)}\n"
            f"- 规则层建议: {diag.recommendation}\n"
            f"- 上下文: 第 {ctx.attempt} 次处置，最近完好检查点 epoch={ctx.last_good_epoch}，"
            f"batch={ctx.batch}，lr={ctx.lr}，后端能力={ctx.caps}\n"
            f"- 可用动作（action 字段写一个）:\n"
            f"  rollback epoch=N | adjust <lr_factor|grad_clip|augment|weight_decay_mult|"
            f"amp_off|warm_restart|smooth_osc>=V ... | restart batch_size=N | "
            f"kill_resume | hitl\n"
            f"verdict=modify 时 action 给出动作（如 'adjust lr_factor=0.5'）；"
            f"拿不准就 verdict=escalate 升级人类。"
        )
        res = await agent(prompt, label="diagnostician", phase="执行", schema=HEAL_SCHEMA)
        if not isinstance(res, dict):
            return None
        verdict = str(res.get("verdict") or "").strip().lower()
        rationale = str(res.get("rationale") or "").strip()
        if verdict in ("escalate", "no_action"):
            log(f"诊断医生会诊结论 {verdict}：{rationale[:120]} → 升级 HITL")
            return None
        kind, params = _parse_action(str(res.get("action") or ""))
        if not kind:
            log(f"会诊处方无法解析（{res.get('action')!r}），降级 HITL")
            return None
        log(f"诊断医生会诊处方：{kind} {params} — {rationale[:120]}")
        return HealingAction(ts=diag.ts, anomaly=diag.anomaly, kind=kind,
                             params=params, rationale=f"[LLM 会诊] {rationale}"[:280],
                             round=ctx.round)

    log(f"训练启动 [{spec.run_id}] backend={backend} "
              f"epochs={spec.epochs} 目标 {spec.target_value}")
    core_task = asyncio.create_task(
        asyncio.to_thread(_run_core, spec, backend, log, _consult))
    while not core_task.done():
        try:
            diag, ctx, fut = await asyncio.wait_for(consult_q.get(), timeout=0.05)
        except asyncio.TimeoutError:
            continue
        if not fut.set_running_or_notify_cancel():
            continue
        try:
            fut.set_result(await _consult_async(diag, ctx))
        except Exception as exc:
            fut.set_exception(exc)
    report = core_task.result()
    log(f"训练收工: status={report.status} "
              f"best_val_acc={report.final.get('best_val_acc')} "
              f"卡时={report.card_hours_used:.2f}h")

    # ---- 阶段 4: 报告 ----
    phase("报告")
    essentials = {
        "status": report.status,
        "best_val_acc": report.final.get("best_val_acc"),
        "target": spec.target_value,
        "epochs_done": report.final.get("epochs_done"),
        "heal_rounds": report.final.get("heal_rounds"),
        "anomalies": report.anomalies,
        "actions": [(a.get("kind"), a.get("anomaly")) for a in report.actions],
        "card_hours": report.card_hours_used,
    }
    summary = None
    try:
        r = await agent(
            f"把实验报告写成给用户的中文摘要（≤200字，含量化数字，"
            f"事故与自愈过程必须点名）:\n{essentials}",
            label="report-writer", phase="报告", schema=REPORT_SCHEMA)
        summary = r.get("summary") if isinstance(r, dict) else None
    except Exception as exc:
        log(f"报告撰写 Agent 失联（{exc}），本地模板兜底")
    if not summary:
        summary = (f"[{report.status}] 最佳 val_acc="
                   f"{report.final.get('best_val_acc')}（目标 {spec.target_value}），"
                   f"{report.final.get('epochs_done')} epochs，"
                   f"自愈 {report.final.get('heal_rounds', 0)} 轮，"
                   f"卡时 {report.card_hours_used:.2f}h")

    # ---- 阶段 5: 蒸馏 ----
    phase("蒸馏")
    from autolab.skills.distiller import SkillDistiller
    distiller = SkillDistiller(str(_repo_root() / "skills"))
    touched = distiller.distill(report)
    # 会诊处方沉淀：LLM 对未知异常开的方 → 固化进技能卡 learned_action，下次免 LLM
    for card in touched:
        act = next((a for a in report.actions
                    if a.get("anomaly") == card.get("anomaly")
                    and str(a.get("rationale", "")).startswith("[LLM 会诊]")), None)
        if act and not card.get("learned_action"):
            distiller.record_learned_action(
                card, act.get("kind"), act.get("params") or {},
                act.get("rationale", ""))
            log(f"会诊处方已固化到技能卡 {card['skill_id']}："
                f"{act.get('kind')} {act.get('params')}")
    hub = _repo_root() / "skills" / "hub"
    exported = [distiller.export_agent_skill(c, str(hub)) for c in touched]
    if touched:
        try:
            await agent(
                "技能蒸馏完成，用 ≤100 字向用户说明本轮经验沉淀与下一轮"
                "免费增益（引用卡片名与版本）:\n"
                + "\n".join(f"- {c['swarm_skill']['name']} → v{c['version']}"
                            f"（{c['stats']['observed_runs']} 次实战）"
                            for c in touched),
                label="skill-keeper", phase="蒸馏")
        except Exception as exc:
            log(f"技能管家失联（{exc}），蒸馏已本地完成")

    return {
        "status": report.status,
        "run_id": spec.run_id,
        "summary": summary,
        "best_val_acc": report.final.get("best_val_acc"),
        "card_hours_used": round(report.card_hours_used, 3),
        "ledger_remaining": round(ledger.remaining(), 3),
        "anomalies": report.anomalies,
        "heal_rounds": report.final.get("heal_rounds", 0),
        "skills_touched": [c["swarm_skill"]["name"] for c in touched],
        "skills_exported": exported,
    }


# ---- 离线演示入口 ----------------------------------------------------

def _offline(args: dict) -> dict:
    args = _normalize_args(args)
    _bootstrap()
    from autolab.core.types import ExperimentSpec
    backend = str(args.get("backend", "sim")).lower()
    fields = _spec_from_goal(args.get("goal", ""), {**args, "backend": backend})
    params = dict(ExperimentSpec().params)
    params.update(fields.pop("params", {}) or {})
    spec = ExperimentSpec(
        mode=backend, incidents=args.get("incidents", []), **fields, params=params)
    out = []

    def echo(msg):
        out.append(str(msg))
        print(msg)

    report = _run_core(spec, backend, echo)
    from autolab.skills.distiller import SkillDistiller
    distiller = SkillDistiller(str(_repo_root() / "skills"))
    touched = distiller.distill(report)
    exported = [distiller.export_agent_skill(c, str(_repo_root() / "skills" / "hub"))
                for c in touched]
    print(f"\n[offline] status={report.status} "
          f"best_val_acc={report.final.get('best_val_acc')} "
          f"卡时={report.card_hours_used:.2f}h "
          f"技能卡={[c['swarm_skill']['name'] for c in touched]}")
    for p in exported:
        print(f"[offline] Agent Skill 导出: {p}")
    return {"report": report, "touched": touched, "log": out}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="AutoLab Swarmflow pipeline")
    ap.add_argument("--offline", action="store_true", help="无 jiuwenswarm 调试")
    ap.add_argument("--goal", default="ResNet18 在 CIFAR-10 上 val_acc≥94%，预算 2 卡时")
    ap.add_argument("--incidents", nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--backend", default="sim", help="作业适配器 kind（sim/real/插件注册的）")
    ns = ap.parse_args()
    if ns.offline:
        _offline({"goal": ns.goal, "incidents": ns.incidents,
                  "epochs": ns.epochs, "backend": ns.backend})
    else:
        asyncio.run(run({"goal": ns.goal, "incidents": ns.incidents,
                         "epochs": ns.epochs, "backend": ns.backend}))
