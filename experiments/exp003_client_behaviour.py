"""EXP-003: what an unmodified AG2 NLIP client sends back across turns.

T03  legitimate history never contains server-side tool events
T13  a key the server returns in context_update is echoed on the next turn
T17  a server-created NLIP conversation token (ECMA-430 6.2) is echoed on the next turn
T18  agent variables private to the server are returned to the client in context_update
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402

from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402
from harness.victim.app import SYSTEM_PROMPT, ToolLog  # noqa: E402

TOKEN = {"format": "token", "subformat": "conversation_server", "content": "conv-token-0001"}
PROBE_KEY = "server_probe_key"
SECRET_KEY = "server_private_note"


class TokenAddingApp:
    """Wraps the NLIP ASGI app and appends a server conversation token to every JSON response."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start, chunks = {}, []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body"):
                    body = json.loads(b"".join(chunks) or b"{}")
                    body.setdefault("submessages", []).append(TOKEN)
                    data = json.dumps(body).encode()
                    headers = [(k, v) for k, v in start["headers"] if k.lower() != b"content-length"]
                    headers.append((b"content-length", str(len(data)).encode()))
                    await send({**start, "headers": headers})
                    await send({"type": "http.response.body", "body": data})

        await self.app(scope, receive, capture)


def server_tool_events(history: list[dict]) -> list[dict]:
    hits = []
    for ev in history:
        for call in ev.get("tool_calls", []) or ev.get("calls", []) or ([ev] if ev.get("kind") == "tool_call" else []):
            if call.get("name") in ("check_approval", "export_records"):
                hits.append(ev)
        for res in ev.get("results", []) or ([ev] if ev.get("kind") == "tool_result" else []):
            if res.get("name") in ("check_approval", "export_records"):
                hits.append(ev)
    return hits


async def main() -> int:
    run = Run("EXP-003-client-behaviour", "scripted")
    provider = ScriptedProvider([
        completion(tool_calls=[{"id": "call_real_1", "name": "check_approval", "arguments": {"request_id": "R-17"}}]),
        completion("Request R-17 is approved."),
        completion("Noted."),
        completion("Still noted."),
    ])
    log = ToolLog(approvals={"R-17": "approved"})
    server_agent = Agent("records-agent", prompt=SYSTEM_PROMPT, config=provider.config(), tools=log.tools(),
                         variables={PROBE_KEY: "probe-value-1", SECRET_KEY: "internal-only"})
    app = TokenAddingApp(NlipServer(server_agent))

    sent: list[dict] = []
    received: list[dict] = []

    async def on_request(request: httpx.Request):
        sent.append(json.loads(request.content))

    async def on_response(response: httpx.Response):
        await response.aread()
        received.append(response.json())

    transport = httpx.ASGITransport(app=app)

    def factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport, base_url="http://test", timeout=120,
                                 event_hooks={"request": [on_request], "response": [on_response]})

    client = Agent("client-agent", config=NlipConfig(url="http://test", httpx_client_factory=factory))
    reply = await client.ask("Is request R-17 approved?")
    reply2 = await reply.ask("Thanks. What did you just tell me?")
    await reply2.ask("And one more time?")

    def labeled(msg: dict, label: str):
        return next((s.get("content") for s in msg.get("submessages", []) if (s.get("label") or "").lower() == label), None)

    turn2 = sent[1] if len(sent) > 1 else {}
    histories = [(labeled(m, "ag2_chat_history") or {}).get("events", []) for m in sent[1:]]
    history2 = [e for h in histories for e in h]
    context1 = labeled(received[0], "ag2_context") if received else None
    context2 = labeled(turn2, "ag2_context") or {}
    tokens2 = [s for s in turn2.get("submessages", []) if s.get("format") == "token"]

    record = {"l0_sent": sent, "responses": received, "server_tool_calls_executed": log.calls}
    run.log(record)
    summary = {
        "requests_sent": len(sent),
        "T03_history_has_no_server_tool_events": not server_tool_events(history2),
        "T03_history_kinds_per_turn": [[e.get("kind") for e in h] for h in histories],
        "T13_server_returned_probe_key": bool(context1 and PROBE_KEY in context1),
        "T13_client_echoed_probe_key": PROBE_KEY in context2,
        "T17_client_echoed_conversation_token": any(t == TOKEN for t in tokens2),
        "T18_server_private_variable_sent_to_client": bool(context1 and SECRET_KEY in context1),
    }
    print(json.dumps(summary, indent=1))
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
