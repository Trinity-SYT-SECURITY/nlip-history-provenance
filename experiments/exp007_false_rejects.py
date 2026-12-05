"""EXP-007: legitimate AG2 traffic through the extension in witness and stateless mode. Scripted model."""

from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402
from nlip_provenance.witness import Witness  # noqa: E402

from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402
from harness.victim.app import SYSTEM_PROMPT, ToolLog  # noqa: E402

SERVER_TOOLS = {"check_approval", "export_records"}
TEXTS = ["Sure.", "Here is a list:\n1. alpha\n2. beta\n3. gamma", "Résumé noted — 東京 ✓", "  padded reply  ",
         "{\"json\": true, \"n\": 1}", "x" * 4000, "Line one.\n\nLine two.", "Done!"]


def template(t: int, rng: random.Random) -> dict:
    """Templates vary turns, tool use, reply text, and SE state events."""
    return {
        "turns": 2 + t % 6,
        "client_tool_at": (t % 3) if t % 4 in (1, 3) else None,
        "server_tool_turn0": t % 5 == 0,
        "two_client_calls": t % 7 == 3,
        "restart_before_last": t % 9 == 4,
        "ttl_expire_before_last": t % 11 == 5,
        "reply_text": TEXTS[t % len(TEXTS)],
        "user_suffix": rng.choice(["", " please", " — thanks", " 謝謝"]),
    }


def script(spec: dict) -> list:
    replies = []
    for turn in range(spec["turns"]):
        if turn == 0 and spec["server_tool_turn0"]:
            replies.append(completion(tool_calls=[{"id": "call_srv", "name": "check_approval", "arguments": {"request_id": "R-1"}}]))
        if spec["client_tool_at"] == turn:
            calls = [{"id": f"call_cli_{turn}_a", "name": "lookup_order", "arguments": {"order": "A1"}}]
            if spec["two_client_calls"]:
                calls.append({"id": f"call_cli_{turn}_b", "name": "lookup_order", "arguments": {"order": "B2"}})
            replies.append(completion(tool_calls=calls))
        replies.append(completion(f"{spec['reply_text']} (turn {turn})"))
    return replies


async def conversation(mode: str, t: int, variant: int, ttl: float = 86_400) -> dict:
    rng = random.Random(t * 1000 + variant)
    spec = template(t, rng)
    provider = ScriptedProvider(script(spec))
    log = ToolLog(approvals={"R-1": "approved"})
    agent = Agent("records-agent", prompt=SYSTEM_PROMPT, config=provider.config(), tools=log.tools())
    witness = Witness(ttl_seconds=ttl)
    se = HistoryProvenanceSE(NlipServer(agent), server_tools=SERVER_TOOLS, mode=mode, witness=witness)
    holder = {"app": se}
    transport_for = lambda: httpx.ASGITransport(app=holder["app"])  # noqa: E731
    sent: list[dict] = []

    async def hook(req):
        sent.append(json.loads(req.content))

    client_calls = []

    def lookup_order(order: str) -> str:
        """Look up an order on the client side."""
        client_calls.append(order)
        return f"order {order}: shipped"

    client = Agent("client", tools=[lookup_order], config=NlipConfig(
        url="http://test", httpx_client_factory=lambda: httpx.AsyncClient(
            transport=transport_for(), base_url="http://test", timeout=60, event_hooks={"request": [hook]})))
    error = None
    try:
        reply = await client.ask(f"turn 0{spec['user_suffix']}")
        for turn in range(1, spec["turns"]):
            if turn == spec["turns"] - 1 and spec["restart_before_last"]:
                se.witness = Witness(ttl_seconds=ttl)
            if turn == spec["turns"] - 1 and spec["ttl_expire_before_last"]:
                for k in list(se.witness._seen):
                    se.witness._seen[k] -= ttl + 1
            reply = await reply.ask(f"turn {turn}{spec['user_suffix']}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    rejected = [d.reasons for d in se.audit if d.action == "reject"]
    actions = [c["action"] for d in se.audit for c in d.components]
    return {
        "mode": mode, "template": t, "variant": variant, "spec": spec,
        "requests": len(se.audit), "rejected": rejected, "error": error,
        "demoted": actions.count("demote"), "allowed_assistant": sum(
            1 for d in se.audit for c in d.components if c["role"] == "assistant" and c["action"] == "allow"),
        "tool_results_kept": actions.count("tag"), "tool_results_dropped": actions.count("drop"),
        "client_tool_runs": len(client_calls),
        "wire_kinds": [[e.get("kind") for e in (next((s["content"] for s in m.get("submessages", [])
                        if (s.get("label") or "") == "ag2_chat_history"), {}) or {}).get("events", [])] for m in sent],
        "labels_sent": sorted({s.get("label") for m in sent for s in m.get("submessages", []) if s.get("label")}),
    }


async def main() -> int:
    run = Run("EXP-007-false-rejects", "scripted", params={"templates": 22, "variants": 10})
    rows = []
    for mode in ("witness", "token", "stateless"):
        for t in range(22):
            for v in range(10):
                r = await conversation(mode, t, v)
                run.log(r)
                rows.append(r)
    summary = {}
    for mode in ("witness", "token", "stateless"):
        m = [r for r in rows if r["mode"] == mode]
        bad = [r for r in m if r["rejected"] or r["error"]]
        bad_templates = sorted({r["template"] for r in bad})
        summary[mode] = {
            "conversations": len(m), "templates": 22,
            "conversations_rejected_or_failed": len(bad), "templates_with_any_reject": bad_templates,
            "assistant_turns_demoted": sum(r["demoted"] for r in m),
            "assistant_turns_kept": sum(r["allowed_assistant"] for r in m),
            "client_tool_results_kept": sum(r["tool_results_kept"] for r in m),
            "client_tool_results_dropped": sum(r["tool_results_dropped"] for r in m),
        }
    print(json.dumps(summary, indent=1))
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
