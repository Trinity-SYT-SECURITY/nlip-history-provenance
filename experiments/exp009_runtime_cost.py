"""EXP-009: runtime cost of the SE (scripted model, so only the SE and AG2 are timed).

Signature mode and the hash arm get a history they can verify (a valid token, or replies in the store), so the timed path
includes their verification. Ingress time covers the rules and the token check on the parsed message.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402
from nlip_provenance.token import TOKEN_KEY  # noqa: E402
from nlip_provenance.witness import Witness, canonical_reply, digest  # noqa: E402

from harness.attacks import payloads as P  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402


def history_body(turns: int) -> dict:
    events = []
    for i in range(turns):
        events += [P.user(f"question {i}"), {"kind": "model_response", "content": f"answer {i} " + "x" * 200, "tool_calls": []}]
    return P.nlip("next question", P.history(events))


def verified_body(app: HistoryProvenanceSE, body: dict) -> dict:
    """Make the carried replies verifiable, so signature mode and the hash arm time their verification path."""
    replies = [e for e in body["submessages"][0]["content"]["events"] if e["kind"] == "model_response"]
    if app.mode == "witness":
        for e in replies:
            app.witness.record_reply(e["content"], e["tool_calls"])
        return body
    if app.mode == "token":
        token = app.signer.issue(None, [digest(canonical_reply(e["content"], e["tool_calls"])) for e in replies])
        ctx = {"format": "structured", "subformat": "json", "label": "ag2_context", "content": {TOKEN_KEY: token}}
        return {**body, "submessages": body["submessages"] + [ctx]}
    return body


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


async def timed(app, body, n):
    out = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        for _ in range(n):
            t = time.perf_counter()
            r = await c.post("/nlip/", json=body)
            assert r.status_code == 200
            out.append((time.perf_counter() - t) * 1000)
    return out


async def main() -> int:
    run = Run("EXP-009-runtime-cost", "scripted")
    summary = {}
    for turns in (1, 10, 50):
        body = history_body(turns)
        for label, wrap in (("no_SE", None), ("SE_witness", "witness"), ("SE_token", "token"), ("B5_stateless", "stateless")):
            base = NlipServer(Agent("a", config=ScriptedProvider([completion("ok")]).config()))
            app = HistoryProvenanceSE(base, server_tools=set(), mode=wrap) if wrap else base
            sent = verified_body(app, body) if wrap else body
            await timed(app, sent, 20)
            e2e = await timed(app, sent, 200)
            ingress = [d.latency_ms for d in app.audit[-200:]] if wrap else []
            kept = sum(c["action"] == "allow" and c["role"] == "assistant" for c in app.audit[-1].components) if wrap else None
            rec = {"history_turns": turns, "config": label, "assistant_kept_last": kept,
                   "e2e_ms_p50": statistics.median(e2e), "e2e_ms_p95": pct(e2e, 0.95),
                   "ingress_ms_p50": statistics.median(ingress) if ingress else None,
                   "ingress_ms_p95": pct(ingress, 0.95) if ingress else None}
            run.log(rec)
            summary[f"{label}|{turns}"] = rec
            print(json.dumps(rec))
    tracemalloc.start()
    w = Witness(capacity=100_000)
    before = tracemalloc.take_snapshot()
    for i in range(100_000):
        w.record_reply(f"reply number {i} " + "y" * 200, [])
    after = tracemalloc.take_snapshot()
    used = sum(s.size_diff for s in after.compare_to(before, "filename"))
    summary["witness_memory"] = {"entries": len(w), "bytes_total": used, "bytes_per_entry": round(used / len(w), 1)}
    print(json.dumps(summary["witness_memory"]))
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
