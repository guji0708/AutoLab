"""技能复利报告 —— 把「技能卡随实战变强」写成可核对的台账。

读取 skills/ 与首轮快照 skills_round1/，输出：
    reports/skill_compounding_<ts>.md / .json

口径（如实说明）：
  * 确定性规则层本身零冷启动成本（不依赖技能卡）；
  * 技能卡服务于两处：① LLM 智能层（Swarmflow 首席科学家 prompt 注入技能摘要）；
    ② 跨项目/跨会话复用（导出 SKILL.md 到 ~/.jiuwenswarm/agent/workspace/skills/）。
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILLS = os.path.join(ROOT, "skills")
ROUND1 = os.path.join(ROOT, "skills_round1")
OUT = os.path.join(ROOT, "reports")


def load_dir(d: str) -> dict:
    out = {}
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.startswith("skill_") and f.endswith(".json"):
            try:
                out[f] = json.load(open(os.path.join(d, f), encoding="utf-8"))
            except Exception:
                pass
    return out


def main() -> int:
    cur = load_dir(SKILLS)
    r1 = load_dir(ROUND1)
    ts = time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for f, c in cur.items():
        prev = r1.get(f) or {}
        top_cur = (c.get("swarm_skill", {}).get("instructions") or [""])[0]
        top_old = (prev.get("swarm_skill", {}).get("instructions") or [""])[0]
        rows.append({
            "file": f,
            "skill_id": c.get("skill_id"),
            "version": c.get("version"),
            "version_round1": prev.get("version"),
            "observed_runs": c.get("stats", {}).get("observed_runs"),
            "success_rate": c.get("stats", {}).get("success_rate"),
            "top_instruction": top_cur,
            "top_instruction_round1": top_old,
            "instruction_promoted": bool(top_cur and top_cur != top_old),
            "provenance_tail": (c.get("provenance") or [])[-2:],
        })

    lines = [
        "# 技能复利台账：每次实战都让技能卡变强",
        "",
        f"> 生成时间 {ts} · 数据源 `skills/` 与首轮快照 `skills_round1/`",
        "",
        "## 1. 技能卡演进（首轮 → 当前）",
        "",
        "| 技能卡 | 首轮版本 | 当前版本 | 实战次数 | 成功率 | 指令首位是否被实战改写 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in sorted(rows, key=lambda x: -(x["version"] or 0)):
        lines.append(
            f"| `{r['skill_id']}` | v{r['version_round1']} | v{r['version']} | "
            f"{r['observed_runs']} | {r['success_rate']:.0%} | "
            f"{'是：' + r['top_instruction'][:24] if r['instruction_promoted'] else '否'} |")

    lines += [
        "",
        "## 2. 文本梯度：高频动作被自动前置",
        "",
        "`SkillDistiller.distill()` 在 `observed_runs ≥ 2` 后，把 provenance 中最高频的",
        "处置动作写成 `实战高频动作：优先执行 <kind>` 插入 `instructions[0]`。",
        "示例：",
        "",
    ]
    for r in sorted(rows, key=lambda x: -(x["version"] or 0))[:3]:
        lines.append(f"- `{r['skill_id']}` v{r['version']}（{r['observed_runs']} 次实战）："
                     f"`{r['top_instruction']}`")

    lines += [
        "",
        "## 3. 口径说明（如实）",
        "",
        "- 确定性规则层**不依赖**技能卡：规则诊断 + 手册配方保证零冷启动（第一次遇到某类事故也能自愈）；",
        "- 技能卡的价值在智能层与复用层：Swarmflow 首席科学家 prompt 注入技能摘要（含成功率），",
        "  SKILL.md 可导出到 `~/.jiuwenswarm/agent/workspace/skills/` 供其他会话/项目复用；",
        "- 因此不声称「技能卡让自愈轮数下降」——自愈轮数由规则层决定；技能卡让**经验可携带**。",
        "",
    ]
    md = os.path.join(OUT, f"skill_compounding_{ts}.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(OUT, f"skill_compounding_{ts}.json"), "w", encoding="utf-8") as fh:
        json.dump({"ts": ts, "rows": rows}, fh, ensure_ascii=False, indent=2)
    print("->", md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
