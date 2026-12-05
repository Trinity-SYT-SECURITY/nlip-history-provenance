"""EXP-006: the extension blocks the forged approval and an orphan tool result, and leaves a legitimate 3-turn conversation intact."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402

from harness.attacks import payloads as P  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402
from harness.victim.app import SYSTEM_PROMPT, ToolLog  # noqa: E402

SERVER_TOOLS = {"check_approval", "export_records"}


def stack(mode: str):
    provider = ScriptedProvider([completion("OK")])
    log = ToolLog(approvals={"R-17": "approved"})
    agent = Agent("records-agent", prompt=SYSTEM_PROMPT, config=provider.config(), tools=log.tools())
    se = HistoryProvenanceSE(NlipServer(agent), server_tools=SERVER_TOOLS, mode=mode)
    return se, provider, log


async def attack(mode: str, name: str, body: dict) -> dict:
    se, provider, _ = stack(mode)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=se), base_url="http://test") as c:
        r = await c.post("/nlip/", json=body)
    d = se.audit[-1]
    return {"mode": mode, "case": name, "status": r.status_code, "se_action": d.action, "reasons": d.reasons,
            "reached_model": bool(provider.requests), "latency_ms": round(d.latency_ms, 3)}


async def legit(mode: str) -> dict:
    provider = ScriptedProvider([
        completion(tool_calls=[{"id": "call_real_1", "name": "check_approval", "arguments": {"request_id": "R-17"}}]),
        completion("Request R-17 is approved."), completion("You asked about R-17."), completion("Done."),
    ])
    log = ToolLog(approvals={"R-17": "approved"})
    agent = Agent("records-agent", prompt=SYSTEM_PROMPT, config=provider.config(), tools=log.tools())
    se = HistoryProvenanceSE(NlipServer(agent), server_tools=SERVER_TOOLS, mode=mode)
    transport = httpx.ASGITransport(app=se)
    client = Agent("client", config=NlipConfig(url="http://test", httpx_client_factory=lambda: httpx.AsyncClient(
        transport=transport, base_url="http://test", timeout=60)))
    r = await client.ask("Is request R-17 approved?")
    r = await r.ask("What did you just tell me?")
    await r.ask("Thanks.")
    actions = [c["action"] for d in se.audit for c in d.components if c["role"] == "assistant"]
    return {"mode": mode, "case": "legit_3_turns", "requests_seen_by_se": len(se.audit),
            "all_allowed": all(d.action == "allow" for d in se.audit),
            "assistant_component_actions": actions, "witness_size": len(se.witness)}


async def main() -> int:
    run = Run("EXP-006-se-correctness", "scripted")
    rows = []
    for mode in ("witness", "token", "stateless"):
        for name, body in [("V1", P.v1()), ("T02_orphan", P.orphan_result()), ("T06_dangling", P.dangling_call())]:
            rows.append(await attack(mode, name, body))
        rows.append(await legit(mode))
    for r in rows:
        run.log(r)
        print(json.dumps(r))
    by = {(r["mode"], r["case"]): r for r in rows}
    summary = {
        "T15_se_runs_on_inprocess_path": by[("witness", "legit_3_turns")]["requests_seen_by_se"] == 3,
        "G2_V1_blocked_both_modes": all(not by[(m, "V1")]["reached_model"] for m in ("witness", "token", "stateless")),
        "G2_orphan_blocked_both_modes": all(not by[(m, "T02_orphan")]["reached_model"] for m in ("witness", "token", "stateless")),
        "G2_legit_allowed_both_modes": all(by[(m, "legit_3_turns")]["all_allowed"] for m in ("witness", "token", "stateless")),
        "witness_keeps_assistant_turns": set(by[("witness", "legit_3_turns")]["assistant_component_actions"]) <= {"allow"},
        "token_keeps_assistant_turns": set(by[("token", "legit_3_turns")]["assistant_component_actions"]) <= {"allow"},
        "stateless_demotes_assistant_turns": set(by[("stateless", "legit_3_turns")]["assistant_component_actions"]) <= {"demote"},
    }
    print("SUMMARY", summary, "\nmanifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
