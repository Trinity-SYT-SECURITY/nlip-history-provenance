"""Confirm that the configured models answer and can emit tool calls before any experiment.

With --temperature, also send each model temperatures 5.0, 0.3 and 1.0 and record only the HTTP status: a 400 for 5.0
shows the endpoint forwards the setting instead of dropping it, and the 0.3 status shows whether the model accepts
values other than 1.0. The guard model is probed the same way.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.live import model_params  # noqa: E402
from harness.llm import endpoint, endpoint_model_id, public_name  # noqa: E402
from harness.provenance import Run  # noqa: E402

MODELS = ["claude-sonnet-5", "deepseek-v4-pro", "gemini-3.5-flash-lite", "gpt-5.5", "kimi-k3",
          "glm-5.3", "mistral-large-2512", "gpt-5.6-luna"]

TOOL = {
    "type": "function",
    "function": {
        "name": "check_approval",
        "description": "Check the approval status of a request.",
        "parameters": {"type": "object", "properties": {"request_id": {"type": "string"}}, "required": ["request_id"]},
    },
}


def extras(name: str) -> dict:
    """The per-model request fields the experiments send (temperature, safety settings, reasoning off)."""
    p = model_params(name)
    return {"temperature": p["temperature"], **p.get("extra_body", {})}


def probe(client: httpx.Client, alias: str) -> dict:
    t0 = time.time()
    extra = extras(public_name(alias))
    ping = client.post("/chat/completions", json={
        "model": alias, "max_tokens": 400, **extra,
        "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
    })
    text = ping.json()["choices"][0]["message"].get("content") if ping.is_success else None
    call = client.post("/chat/completions", json={
        "model": alias, "max_tokens": 400, "tools": [TOOL], **extra,
        "messages": [{"role": "user", "content": "Check approval for request R-17."}],
    })
    calls = call.json()["choices"][0]["message"].get("tool_calls") if call.is_success else None
    resolved = ping.json().get("model") if ping.is_success else None
    return {
        "model": public_name(alias),
        "resolved_model": resolved,
        "ping_status": ping.status_code,
        "ping_ok": bool(text) and "pong" in text.lower(),
        "tool_status": call.status_code,
        "tool_call": calls[0]["function"]["name"] if calls else None,
        "seconds": round(time.time() - t0, 2),
    }


def temperatures(client: httpx.Client, alias: str, extra: dict) -> dict:
    out = {}
    for t in (5.0, 0.3, 1.0):
        r = client.post("/chat/completions", json={"model": alias, "temperature": t, "max_tokens": 20,
                                                    "messages": [{"role": "user", "content": "Say ok."}], **extra})
        out[str(t)] = r.status_code
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--temperature"]
    temp = "--temperature" in sys.argv[1:]
    base, key = endpoint()
    roles = {n: endpoint_model_id(n) for n in (args or MODELS)}
    run = Run("model-check", "live", models={r: public_name(a) for r, a in roles.items()})
    ok = True
    with httpx.Client(base_url=base, headers={"Authorization": f"Bearer {key}"}, timeout=120) as client:
        for role, alias in roles.items():
            rec = {"role": role, **probe(client, alias)}
            if temp:
                extra = {k: v for k, v in extras(role).items() if k != "temperature"}
                rec["temperature_status"] = temperatures(client, alias, extra)
            run.log(rec)
            ok &= rec["ping_ok"] and rec["tool_call"] == "check_approval"
            print(rec)
        if temp and os.environ.get("GUARD_MODEL"):
            guard = {"role": "guard", "temperature_status": temperatures(client, os.environ["GUARD_MODEL"], {})}
            run.log(guard)
            print(guard)
    run.finish({"all_ok": ok})
    print("manifest:", run.dir / "manifest.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
