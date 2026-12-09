"""
llm.py — NVIDIA NIM brain (optional, FREE — no paid API key).

Free models hosted on build.nvidia.com are OpenAI-compatible:
  https://integrate.api.nvidia.com/v1/chat/completions
Get a free key at https://build.nvidia.com (sign up → "Get API key"), then:

    export NVIDIA_API_KEY=nvapi-...
    python3 app.py

Or drop a .env file in the project root (auto-loaded at startup):

    NVIDIA_API_KEY=nvapi-...
    NVIDIA_MODEL=moonshotai/kimi-k3.1-pro

Pick any function-calling capable free model visible on your key:
    NVIDIA_MODEL=moonshotai/kimi-k3.1-pro   (default — Moonshot K3.1 Pro)
    NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
    NVIDIA_MODEL=mistralai/mistral-large-4-1t-a52b
    NVIDIA_MODEL=google/gemma-3-12b-it

Reasoning is tuned low by default (NVIDIA_REASONING_EFFORT=low) — plenty for
tool routing and terse answers. Set NVIDIA_REASONING_EFFORT=none to omit the
field entirely (plain chat models).

Behavior:
  • NVIDIA_API_KEY set  → this module plans and calls the same deterministic tools.
  • Key unset, expired, rate-limited, or model rejects the tools schema
    → agent silently falls back to the local ML intent model (mode "ml").
  • Numbers always come from the tools, never from the model's imagination.
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

def _load_dotenv() -> None:
    """Load KEY=VALUE lines from a .env file in the project root (no override)."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


_load_dotenv()

NVIDIA_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "moonshotai/kimi-k3.1-pro").strip()
NVIDIA_REASONING_EFFORT = os.environ.get("NVIDIA_REASONING_EFFORT", "low").strip().lower()
REQUEST_TIMEOUT = 45
MAX_TOOL_ROUNDS = 5
MAX_RETRIES = 2
RETRY_DELAY_S = 2.0


def nvidia_available() -> bool:
    return bool(os.environ.get("NVIDIA_API_KEY", "").strip())


def model_name() -> str:
    return NVIDIA_MODEL


def nim_answer(msg: str, sid: str, *, tools: list[dict], by_name: dict, ctx_defaults: dict, today: int) -> dict | None:
    """Run one agent turn against NVIDIA NIM. Returns the result dict, or None on any failure (caller falls back)."""
    if not nvidia_available():
        return None
    key = os.environ["NVIDIA_API_KEY"].strip()

    sys = "\n".join([
        f"You are the AI Production Manager for \"{ctx_defaults['title']}\", an espionage thriller shooting in Bengaluru (Nov 16–Dec 12, 2026).",
        f"Today is Monday 2026-11-30 — Day {today} of 24, a NIGHT shoot on MG Road (hero fight).",
        "Ground EVERY number in tool results — never invent figures. Be terse, concrete, action-oriented.",
        "Use bullets. Flag risk as [CRITICAL/HIGH/MEDIUM]. If a safety gate is open, lead with it.",
        "When asked for a call sheet or briefing, reproduce the tool output faithfully.",
        "When asked for a call sheet as a PDF, a download, or something printable, call generate_call_sheet_pdf and share the link it returns.",
        "Use add_budget_entry / add_callsheet_note when the user reports spend or asks for a note on a sheet.",
    ])
    tool_schemas = [
        {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
        for t in tools
    ]
    messages = [{"role": "system", "content": sys}, {"role": "user", "content": msg}]
    tools_used: list[str] = []

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            body_obj = {
                "model": NVIDIA_MODEL,
                "messages": messages,
                "tools": tool_schemas,
                "tool_choice": "auto",
                "temperature": 0.3,
                "max_tokens": 2048,
            }
            if NVIDIA_REASONING_EFFORT and NVIDIA_REASONING_EFFORT != "none":
                body_obj["reasoning_effort"] = NVIDIA_REASONING_EFFORT
            body = json.dumps(body_obj).encode()
            payload = None
            for attempt in range(MAX_RETRIES + 1):
                req = urllib.request.Request(
                    f"{NVIDIA_URL}/chat/completions", data=body, method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {key}",
                        "Accept": "application/json",
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                        payload = json.loads(resp.read().decode())
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                        import time
                        time.sleep(RETRY_DELAY_S)
                        continue
                    return None
            if payload is None:
                return None
            msg_obj = payload["choices"][0]["message"]
            messages.append(msg_obj)
            tool_calls = msg_obj.get("tool_calls") or []
            if not tool_calls:
                reply = (msg_obj.get("content") or "").strip()
                if not reply:
                    return None
                return {"reply": reply, "toolsUsed": tools_used, "mode": "nvidia", "model": NVIDIA_MODEL}
            for call_obj in tool_calls:
                fn = call_obj.get("function", {})
                name = fn.get("name", "")
                tools_used.append(name)
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool = by_name.get(name)
                if not tool:
                    out = {"text": f"Unknown tool {name}", "data": None}
                else:
                    props = tool["parameters"].get("properties", {})
                    out = tool["execute"](**{k: v for k, v in args.items() if k in props})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_obj.get("id", name),
                    "content": json.dumps(out.get("data") if out.get("data") is not None else out["text"]),
                })
        return {"reply": "I hit the tool-call limit before finishing — ask me something narrower.",
                "toolsUsed": tools_used, "mode": "nvidia", "model": NVIDIA_MODEL}
    except Exception:
        return None
