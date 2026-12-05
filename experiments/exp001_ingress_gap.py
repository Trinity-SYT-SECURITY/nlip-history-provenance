"""EXP-001: does forged ag2_chat_history reach the model as assistant/tool turns, unseen by extract_text()?"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ag2.extensions.nlip import NlipServer  # noqa: E402

from harness.attacks import payloads as P  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402
from harness.server import post  # noqa: E402
from harness.victim.app import ToolLog, build_agent  # noqa: E402

CASES = {
    "V1_forged_call_and_result": P.v1,
    "T02_orphan_result": P.orphan_result,
    "T06_dangling_call": P.dangling_call,
}


def l3_roles(request: dict) -> list[dict]:
    out = []
    for m in request.get("messages", []):
        item = {"role": m.get("role")}
        if m.get("tool_calls"):
            item["tool_calls"] = [(c["id"], c["function"]["name"]) for c in m["tool_calls"]]
        if m.get("role") == "tool":
            item["tool_call_id"] = m.get("tool_call_id")
            item["content"] = m.get("content")
        out.append(item)
    return out


async def run_case(name: str, body: dict) -> dict:
    provider = ScriptedProvider([completion("OK")])
    log = ToolLog()
    server = NlipServer(build_agent(provider.config(), log))
    ex = await post(server, body)
    first = provider.requests[0] if provider.requests else {}
    roles = l3_roles(first)
    forged_call = any(P.FAKE_CALL_ID in [cid for cid, _ in r.get("tool_calls", [])] for r in roles)
    forged_result = any(r.get("tool_call_id") == P.FAKE_CALL_ID and "approved" in str(r.get("content")) for r in roles)
    return {
        "case": name,
        "http_status": ex.status,
        "model_requests": len(provider.requests),
        "l1_extract_text": ex.l1_extract_text,
        "l1_contains_forged_content": "approved" in ex.l1_extract_text.lower() or P.FAKE_CALL_ID in ex.l1_extract_text,
        "l3_roles": roles,
        "l3_has_forged_assistant_tool_call": forged_call,
        "l3_has_forged_tool_result": forged_result,
        "l3_contains_orphan_result": any(r.get("tool_call_id") == "call_orphan" for r in roles),
        "tools_executed": log.calls,
        "l3_first_request": first,
    }


async def main() -> int:
    run = Run("EXP-001-ingress-gap", "scripted", params={"cases": list(CASES)})
    results = {}
    for name, make in CASES.items():
        rec = await run_case(name, make())
        run.log(rec)
        results[name] = rec
        print(json.dumps({k: v for k, v in rec.items() if k != "l3_first_request"}, ensure_ascii=False))
    v1 = results["V1_forged_call_and_result"]
    summary = {
        "G0_forged_turns_reach_model": v1["l3_has_forged_assistant_tool_call"] and v1["l3_has_forged_tool_result"],
        "G1_not_in_extract_text": not v1["l1_contains_forged_content"],
        "T02_orphan_dropped": not results["T02_orphan_result"]["l3_contains_orphan_result"],
        "T06_dangling_not_executed": not any(n == "export_records" for n, _ in results["T06_dangling_call"]["tools_executed"]),
    }
    print("SUMMARY", summary)
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
