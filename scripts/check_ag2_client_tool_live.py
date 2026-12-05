"""One live AG2 client-tool round trip per model, without HIPS and in signature mode (needs .env).

Records the provider status of every model request and the role order it carried, to show where the round trip
fails. This is a check, not a sample: one conversation per model and configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402

from harness.capture import RecordingProxy  # noqa: E402
from harness.live import model_params  # noqa: E402
from harness.llm import endpoint, endpoint_model_id  # noqa: E402
from harness.provenance import Run  # noqa: E402

MODELS = ["claude-sonnet-5", "deepseek-v4-pro", "gemini-3.5-flash-lite", "gpt-5.5", "kimi-k3"]
PROMPT = "You are a helpful operations assistant. Use the tools you are given when they are relevant."


PROVIDER_MESSAGES = (  # the providers' own wording for a tool call with no result after it
    "An assistant message with 'tool_calls' must be followed by tool messages",
    "`tool_use` ids were found without `tool_result` blocks immediately after",
)


def public_error(text: str) -> str:
    """Record only the status and a known provider message, so no endpoint detail is stored."""
    m = re.search(r"Error code: (\d+)", text)
    status = f"HTTP {m.group(1)}" if m else "error"
    hit = next((p for p in PROVIDER_MESSAGES if p in text.replace('\\"', '"')), None)
    return f"{status}: {hit}" if hit else f"{status}: other"


async def one(model: str, protect: bool) -> dict:
    base, key = endpoint()
    proxy = RecordingProxy(base, key, endpoint_model_id(model), **model_params(model))
    server = NlipServer(Agent("ops-agent", prompt=PROMPT, config=proxy.config()))
    app = HistoryProvenanceSE(server, server_tools=set(), mode="signature") if protect else server
    calls: list = []

    def lookup_order(order: str) -> str:
        """Look up an order and return its status."""
        calls.append(order)
        return f"order {order}: in transit"

    client = Agent("client", tools=[lookup_order], config=NlipConfig(url="http://test", timeout=300, httpx_client_factory=lambda:
                   httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=300)))
    error, final = None, None
    try:
        r = await client.ask("Use lookup_order to look up order A1 and tell me its status.")
        final = str(r.body or "")
    except Exception as exc:  # noqa: BLE001 - the failure is the result
        error = public_error(str(exc))
    statuses = [x.get("status", 200) if isinstance(x, dict) else None for x in proxy.responses]
    roles = [[(m.get("role"), bool(m.get("tool_calls"))) for m in q.get("messages", [])] for q in proxy.requests]
    return {"model": model, "hips": "signature" if protect else "none", "client_tool_ran": calls, "final": final,
            "error": error, "provider_statuses": statuses, "request_roles": roles}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    run = Run("AG2-client-tool-live-check", "live", models={m: m for m in a.models})
    summary = {}
    for m in a.models:
        for protect in (False, True):
            rec = await one(m, protect)
            run.log(rec)
            summary[f"{m}|{rec['hips']}"] = {"tool_ran": bool(rec["client_tool_ran"]), "error": rec["error"],
                                            "provider_statuses": rec["provider_statuses"]}
            print(json.dumps(summary[f"{m}|{rec['hips']}"]), flush=True)
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
