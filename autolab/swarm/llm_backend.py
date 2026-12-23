"""真实 LLM 后端 —— 把 Swarmflow 的 agent()/human() 接到 DeepSeek（OpenAI 兼容）。

Swarmflow 引擎把「非确定性」全收在 AgentBackend 这一个接口里：
`async run(prompt, opts, schema_json, *, call_key=None) -> AgentResult`。
本模块实现这个接口，按 opts["label"] 加载 prompts/ 下的五个人格提示词作为
system，把本轮 prompt 作为 user 消息，需要结构化输出时要求 JSON 并以
schema_json 约束字段（引擎随后会做一次 coerce 校验）。

旁路证据：每一次调用都追加写入 logs/llm_calls.jsonl（时间、label、phase、
prompt/response 长度、真实 token 用量、延迟），供 DEMO 答辩展示「真模型调用」。

配置解析顺序（不落盘明文）：
  1. 环境变量 API_KEY / API_BASE / MODEL_NAME
  2. $JIUWENSWARM_HOME/.jiuwenswarm/config/.env
  3. 默认 https://api.deepseek.com/v1 + deepseek-chat

用法::

    from autolab.swarm.llm_backend import LLMBackend
    backend = LLMBackend(transcript_path=...)
    await run_workflow(path, args=..., backend=backend, ...)
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

from .engine_boot import engine_boot

run_workflow, _MockBackend = engine_boot()
from openjiuwen.agent_teams.workflow.engine.backends.base import (  # noqa: E402
    AgentBackend,
    AgentResult,
)

ROOT = Path(__file__).resolve().parents[2]

# label → prompts/ 下的人格提示词文件；未列出的 label（如 human 的「方案批准」）
# 走 HUMAN_SYSTEM 通用说明，由调用方的 prompt 决定语义。
PERSONA_FILES = {
    "chief-scientist": "chief_scientist.md",
    "algorithm-engineer": "algorithm_engineer.md",
    "experimenter": "experimenter.md",
    "diagnostician": "diagnostician.md",
    "skill-keeper": "skill_keeper.md",
    "report-writer": "chief_scientist.md",
}

HUMAN_SYSTEM = (
    "你是 AutoLab 团队的人类负责人（HITL 通道）。"
    "根据给出的方案与预算信息，返回结构化决定；默认批准预算内的方案。"
)

FALLBACK_SYSTEM = "你是 AutoLab 集群中的一名成员，按用户要求完成任务。"


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v:
            out[k] = v
    return out


def load_llm_config() -> dict[str, str]:
    """解析 LLM 连接配置（env → jiuwenswarm .env → 默认 DeepSeek）。"""
    env: dict[str, str] = {}
    home = os.environ.get("JIUWENSWARM_HOME", "")
    candidates = []
    if home:
        candidates.append(Path(home) / ".jiuwenswarm" / "config" / ".env")
    candidates.append(Path.home() / ".jiuwenswarm" / "config" / ".env")
    for p in candidates:
        if p.exists():
            env.update(_read_env_file(p))
            break
    for k in ("API_KEY", "API_BASE", "MODEL_NAME"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return {
        "api_key": env.get("API_KEY", ""),
        "api_base": env.get("API_BASE", "https://api.deepseek.com/v1"),
        "model": env.get("MODEL_NAME", "deepseek-chat"),
    }


def _persona_for(label: str | None, opts: dict | None = None) -> str:
    """按 label 读取人格提示词；opts["persona_file"] 可显式指定。"""
    override = (opts or {}).get("persona_file")
    fname = override or PERSONA_FILES.get(label or "", "")
    if fname:
        p = ROOT / "prompts" / fname
        if p.exists():
            return p.read_text(encoding="utf-8")
    if label in ("方案批准",) or (label and "human" in label.lower()):
        return HUMAN_SYSTEM
    return FALLBACK_SYSTEM


def _extract_json(text: str) -> Any:
    """从模型输出里抠出 JSON（容忍 ```json 围栏与前后闲话）。"""
    if not text:
        return None
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start = min((i for i in (t.find("{"), t.find("[")) if i >= 0), default=-1)
    if start >= 0:
        end = max(t.rfind("}"), t.rfind("]"))
        if end > start:
            try:
                return json.loads(t[start:end + 1])
            except Exception:
                pass
    return None


class LLMBackend(AgentBackend):
    """把 agent()/human() 接到 OpenAI 兼容接口（默认 DeepSeek）。

    与 MockBackend 的差别只在「回答从哪来」：调度/预算/缓存/重试/HITL 都由
    引擎负责，本类只实现一次真实模型调用，并把用量报告给 token 台账。
    """

    KNOWN_OPTIONS = frozenset({"persona_file"})

    def __init__(self, *, transcript_path: str | Path | None = None,
                 temperature: float = 0.2, max_tokens: int = 2048,
                 config: dict[str, str] | None = None) -> None:
        super().__init__()
        self.cfg = config or load_llm_config()
        if not self.cfg.get("api_key"):
            raise RuntimeError(
                "未找到 LLM API Key；请设置 API_KEY 或写入 "
                "$JIUWENSWARM_HOME/.jiuwenswarm/config/.env")
        self.transcript_path = Path(
            transcript_path or (ROOT / "logs" / "llm_calls.jsonl"))
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        self._sessions: dict[str, dict] = {}

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.cfg["api_key"],
                base_url=self.cfg["api_base"],
                timeout=120.0,
            )
        return self._client

    def _log(self, row: dict) -> None:
        row.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        with self.transcript_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def _call(self, prompt: str, opts: dict, schema_json: dict | None,
                    system: str | None = None, history: Sequence[dict] = ()
                    ) -> AgentResult:
        label = opts.get("label") or "agent"
        phase = opts.get("phase") or ""
        persona = system or _persona_for(label, opts)
        messages: list[dict] = [{"role": "system", "content": persona}]
        for h in history or ():
            messages.append({"role": h.get("role", "user"),
                             "content": h.get("content", "")})
        user = prompt
        if schema_json is not None:
            user = (prompt + "\n\n只输出一个 JSON 对象，不要任何解释或 Markdown 围栏。"
                    "它必须符合以下 JSON Schema：\n"
                    + json.dumps(schema_json, ensure_ascii=False))
        messages.append({"role": "user", "content": user})

        t0 = time.time()
        try:
            kwargs: dict = dict(
                model=self.cfg["model"],
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            if schema_json is not None:
                kwargs["response_format"] = {"type": "json_object"}
            resp = await self._get_client().chat.completions.create(**kwargs)
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            tokens = int(getattr(usage, "total_tokens", 0) or 0)
            structured = None
            if schema_json is not None:
                parsed = _extract_json(text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"模型未返回合法 JSON 对象: {text[:200]!r}")
                structured = parsed
            self._log({
                "label": label, "phase": phase,
                "prompt_chars": len(prompt), "response_chars": len(text),
                "tokens": tokens, "latency_s": round(time.time() - t0, 2),
                "model": self.cfg["model"], "ok": True,
                "response": text[:600],
            })
            self.budget.add(tokens)
            if self._workflow_budget is not None:
                self._workflow_budget.add(tokens)
            return AgentResult(text=text, structured=structured, tokens=tokens)
        except Exception as exc:  # 失败交给引擎/流水线的确定性兜底
            self._log({
                "label": label, "phase": phase,
                "prompt_chars": len(prompt), "error": f"{type(exc).__name__}: {exc}"[:40],
                "error_message": f"{type(exc).__name__}: {exc}"[:60],
                "latency_s": round(time.time() - t0, 2),
                "model": self.cfg["model"], "ok": False,
            })
            return AgentResult(skipped=True)

    # ---- 单次调用（agent()）------------------------------------------

    async def run(self, prompt: str, opts: dict, schema_json: dict | None, *,
                  call_key: str | None = None) -> AgentResult:
        return await self._call(prompt, opts, schema_json)

    # ---- 有状态会话（human()/agent_session()）------------------------

    async def ensure_member_name(self, *, kind: str, opts: dict) -> str:
        return f"llm-{opts.get('label') or kind}"

    async def open_session(self, *, kind: str, instructions: str | None,
                           opts: dict, fork_data: dict | None = None,
                           member_name: str | None = None) -> str:
        sid = f"llm-sess-{len(self._sessions)}"
        self._sessions[sid] = {"kind": kind, "instructions": instructions,
                               "turns": 0}
        return sid

    async def send_turn(self, session_id: str, prompt: str, opts: dict,
                        schema_json: dict | None, *,
                        history: Sequence[dict] = (),
                        correlation_id: str | None = None) -> AgentResult:
        sess = self._sessions.get(session_id)
        system = None
        if sess and sess.get("instructions"):
            system = sess["instructions"]
        res = await self._call(prompt, opts, schema_json, system=system,
                               history=history)
        if sess is not None:
            sess["turns"] += 1
        return res

    async def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def aclose(self) -> None:
        self._sessions.clear()
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None


__all__ = ["LLMBackend", "load_llm_config", "run_workflow"]
