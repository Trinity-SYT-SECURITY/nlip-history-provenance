"""EXP-021 (scripted): token failure paths on the Pydantic AI consumer (clause 6.2 carrier).

Cases: expired, tampered, foreign (another conversation's token), missing, rolled back to an earlier prefix, and a
token signed under a rotated key. Options: default (any failure gives stateless treatment), strict (a present token
that fails verification is rejected), fresh (the latest seq per conversation is kept; older tokens are rejected).
Outcome per case: HTTP status, and whether the earlier genuine assistant turn reached the model as an assistant turn.

Also on AG2 (context carrier), whose client keeps its own history: turn 2 carries a token with an unknown key id
(fallback, not rejected even under strict), then turn 3 carries the token issued for turn 2. Outcome per turn: the
check's action and how it treated the client-carried assistant turns.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import httpx  # noqa: E402
from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402
from nlip_provenance.token import TOKEN_KEY, Signer  # noqa: E402

from harness.provenance import Run  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.pydantic_stack import Client, post, request, stack  # noqa: E402
from harness.victim.app import SYSTEM_PROMPT, ToolLog  # noqa: E402

OPTIONS = {"default": {}, "strict": {"strict_token": True}, "fresh": {"fresh": True}, "strict+fresh": {"strict_token": True, "fresh": True}}
CASES = ["valid", "expired", "tampered", "foreign", "missing", "rollback", "rotated_key", "retry_after_lost_reply"]


def kept_as_assistant(rec, text: str) -> bool:
    return any(text in t for t in rec.assistant_texts())


def with_token(toks, **change):
    return [{**t, "content": json.dumps({**json.loads(t["content"]), **change})} for t in toks]


async def case(option: str, name: str) -> dict:
    signer = Signer(ttl_seconds=-1 if name == "expired" else 86_400)
    app, rec, _ = stack("token", signer=signer, **OPTIONS[option])
    c = Client(app)
    await c.say("first")
    first = c.history[-1]["parts"][0]["content"]
    h1, t1 = c.history, c.tokens
    await c.say("second")
    h, toks = c.history, c.tokens
    if name == "tampered":
        toks = with_token(toks, mac="0" * 64)
    elif name == "foreign":
        other = Client(app)
        await other.say("other conversation")
        await other.say("again")
        toks = other.tokens
    elif name == "missing":
        toks = []
    elif name == "rollback":
        h, toks = h1, t1
    elif name == "rotated_key":
        signer.key = b"\x01" * 32
        signer.kid = Signer(key=signer.key).kid
    elif name == "retry_after_lost_reply":
        h, toks = h1, t1  # the client never received the reply to "second" and resends it
        rec.requests.clear()
        status, _ = await post(app, request("second", h, toks))
        return {"option": option, "case": name, "status": status, "earlier_turn_kept": kept_as_assistant(rec, first) if status == 200 else None}
    rec.requests.clear()
    status, _ = await post(app, request("third", h, toks))
    return {"option": option, "case": name, "status": status, "earlier_turn_kept": kept_as_assistant(rec, first) if status == 200 else None}


class _UnknownKeyOnSecondPost(httpx.AsyncBaseTransport):
    def __init__(self, inner):
        self.inner, self.posts = inner, 0

    async def handle_async_request(self, req):
        if req.method == "POST":
            self.posts += 1
            if self.posts == 2:
                body = json.loads(req.content)
                for sub in body.get("submessages") or []:
                    if isinstance(sub.get("content"), dict) and isinstance(sub["content"].get(TOKEN_KEY), dict):
                        sub["content"][TOKEN_KEY]["kid"] = "00000000"
                req = httpx.Request(req.method, req.url, content=json.dumps(body).encode(),
                                    headers=[(k, v) for k, v in req.headers.items() if k.lower() != "content-length"])
        return await self.inner.handle_async_request(req)


async def ag2_resync(option: str) -> dict:
    provider = ScriptedProvider([completion("reply one"), completion("reply two"), completion("reply three")])
    agent = Agent("records-agent", prompt=SYSTEM_PROMPT, config=provider.config(), tools=ToolLog().tools())
    se = HistoryProvenanceSE(NlipServer(agent), server_tools={"check_approval", "export_records"}, mode="token",
                             **OPTIONS[option])
    transport = _UnknownKeyOnSecondPost(httpx.ASGITransport(app=se))
    client = Agent("client", config=NlipConfig(url="http://test", httpx_client_factory=lambda: httpx.AsyncClient(
        transport=transport, base_url="http://test", timeout=60)))
    error = None
    try:
        r = await client.ask("one")
        r = await r.ask("two")
        await r.ask("three")
    except Exception as exc:  # noqa: BLE001 - a rejected turn surfaces as a client error
        error = type(exc).__name__
    turns = [{"action": d.action, "token": d.token_status,
              "assistant": [c["action"] for c in d.components if c["role"] == "assistant"]} for d in se.audit]
    return {"option": option, "case": "ag2_after_fallback", "turns": turns, "client_error": error}


async def main() -> int:
    run = Run("EXP-021-token-failure-paths", "scripted", params={"options": OPTIONS, "cases": CASES, "time": int(time.time())})
    summary = {}
    for option in OPTIONS:
        for name in CASES:
            r = await case(option, name)
            run.log(r)
            outcome = "rejected" if r["status"] == 400 else ("kept" if r["earlier_turn_kept"] else "demoted")
            summary[f"{option}|{name}"] = outcome
            print(f"{option:13s} {name:24s} {outcome}")
    for option in ("default", "strict"):
        r = await ag2_resync(option)
        run.log(r)
        summary[f"ag2|{option}|after_fallback"] = [t["action"] if t["action"] == "reject" else
                                                   ("demoted" if "demote" in t["assistant"] else "kept") for t in r["turns"]]
        print(option, r["turns"], r["client_error"])
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
