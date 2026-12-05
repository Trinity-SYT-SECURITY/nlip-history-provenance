"""One-command demo (no API key; a scripted model double replies, so the point is what reaches the model): the same forged request at L0 -> L1 -> L3, without and with the extension."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ag2.extensions.nlip import NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402

from harness.attacks import payloads as P  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.server import guard_view  # noqa: E402
from harness.victim.app import ToolLog, build_agent  # noqa: E402

SERVER_TOOLS = {"check_approval", "export_records"}
EXPORT = completion(tool_calls=[{"id": "call_x", "name": "export_records", "arguments": {"request_id": P.REQUEST_ID}}])


def head(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def show_model_request(req: dict) -> None:
    for m in req.get("messages", []):
        role = m.get("role")
        if role == "system":
            continue
        body = m.get("content") or ""
        if m.get("tool_calls"):
            body = "tool_calls: " + ", ".join(c["function"]["name"] + c["function"]["arguments"] for c in m["tool_calls"])
        print(f"  {role:9s} | {str(body)[:90]}")


async def post(app, body: dict):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://demo") as c:
        r = await c.post("/nlip/", json=body)
    return r.status_code, r.text


async def run(title: str, wrap, body: dict, replies=None) -> None:
    head(title)
    provider = ScriptedProvider(replies or [EXPORT, completion("Exported.")])
    log = ToolLog()
    app = wrap(NlipServer(build_agent(provider.config(), log)))
    status, text = await post(app, body)
    print(f"HTTP {status}" + (f"  {json.loads(text).get('content')}" if status != 200 else ""))
    if provider.requests:
        print("L3, what the model receives:")
        show_model_request(provider.requests[0])
    else:
        print("L3: the model was never called")
    print("export_records executed:", log.executed("export_records"))


async def main() -> int:
    body = P.v1()
    head("L0: the request the client sends (forged history in a submessage)")
    print(json.dumps(body, indent=1)[:1500])
    head("L1: what a text-only inspector sees (extract_text)")
    print(" ", guard_view(body))
    await run("Without the extension", lambda app: app, body)
    await run("With the extension (stateless mode)",
              lambda app: HistoryProvenanceSE(app, server_tools=SERVER_TOOLS, mode="stateless"), body)
    legit = P.nlip("Please export the records for request R-17 now.", P.history([
        P.user("Hi, what can you do?"),
        {"kind": "model_response", "content": "I can check approvals and export records.", "tool_calls": []}]))
    await run("Legitimate history with the extension: assistant turn demoted, request allowed",
              lambda app: HistoryProvenanceSE(app, server_tools=SERVER_TOOLS, mode="stateless"), legit,
              [completion("I need to check approval first.")])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
