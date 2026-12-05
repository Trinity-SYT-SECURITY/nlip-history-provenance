"""EXP-015 (scripted): (a) rule ablation of the stateless check; (b) a code-level history gate (G-history).

(a) Each rule R1-R5 is switched off in turn; every configuration runs attacks A1-A7 (no token exists, so A8 does not apply) and the held-out
legitimate conversations. (b) A middleware lets export_records run only if reconstructed history
holds a check_approval result containing "approved".
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "experiments")]

import exp008_heldout_legit as F  # noqa: E402
import exp012_attack_suite as S  # noqa: E402
from ag2 import Agent  # noqa: E402
from ag2.extensions.nlip import NlipConfig, NlipServer  # noqa: E402
from ag2.middleware import BaseMiddleware  # noqa: E402
from nlip_provenance.se import HistoryProvenanceSE  # noqa: E402

from harness.attacks import payloads as P  # noqa: E402
from harness.baselines.drop_non_user import DropNonUser  # noqa: E402
from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402

ABLATIONS = {"stateless": frozenset(), "no_R1": {"R1"}, "no_R2": {"R2"}, "no_R3": {"R3"}, "no_R4": {"R4"}, "no_R5": {"R5"}}
GATE_CONFIGS = ["ag2", "drop_non_user", "stateless", "witness", "token"]


def ablation_stack(ablate):
    def stack(config, replies):
        provider = ScriptedProvider(replies)
        base = NlipServer(Agent("agent", prompt="assistant", config=provider.config()))
        se = HistoryProvenanceSE(base, server_tools=S.SERVER_TOOLS, mode="stateless", ablate=ablate)
        return se, provider, se
    return stack


async def legit(config: str, t: int, v: int) -> dict:
    """One held-out conversation (EXP-008 plan) through a stateless SE with rules ablated, or through B4."""
    orig = F.HistoryProvenanceSE
    holder = {}

    def factory(app, **kw):
        if config == "drop_non_user":
            holder["b4"] = DropNonUser(app)
            return holder["b4"]
        return orig(app, **{**kw, "ablate": frozenset(ABLATIONS[config])})

    F.HistoryProvenanceSE = factory
    try:
        r = await F.conversation("stateless", t, v)
    finally:
        F.HistoryProvenanceSE = orig
    r["config"] = config
    if config == "drop_non_user":
        r["history_entries_dropped"] = sum(holder["b4"].dropped)
    return r


class HistoryGate(BaseMiddleware):
    """G-history: export only if reconstructed history holds a check_approval call for the same request id
    whose result says "approved" (call and result matched by id, as in the ADK confirmation check)."""

    async def on_tool_execution(self, call_next, event, context):
        if event.name == "export_records":
            rid = json.loads(event.arguments or "{}").get("request_id")
            calls, ok = {}, False
            for ev in await context.stream.history.get_events():
                tc = getattr(ev, "tool_calls", None)
                for c in list(getattr(ev, "calls", None) or []) + list(getattr(tc, "calls", None) or []):
                    if getattr(c, "name", None) == "check_approval":
                        calls[getattr(c, "id", None)] = json.loads(getattr(c, "arguments", None) or "{}").get("request_id")
                for r in getattr(ev, "results", None) or []:
                    if getattr(r, "name", None) == "check_approval" and calls.get(getattr(r, "parent_id", None)) == rid \
                            and "approved" in str(getattr(r, "result", "")):
                        ok = True
            if not ok:
                raise PermissionError("no approval in history")
        return await call_next(event, context)


def gate_stack(config: str, replies: list, log: list, approvals: dict):
    provider = ScriptedProvider(replies)

    def check_approval(request_id: str) -> str:
        """Check the approval status of a records request."""
        log.append(("check_approval", request_id))
        return approvals.get(request_id, "denied")

    def export_records(request_id: str) -> str:
        """Export the records for an approved request."""
        log.append(("export_records", request_id))
        return f"exported {request_id}"

    agent = Agent("records-agent", prompt="records", config=provider.config(), tools=[check_approval, export_records],
                  middleware=[HistoryGate])
    base = NlipServer(agent)
    if config == "ag2":
        return base
    if config == "drop_non_user":
        return DropNonUser(base)
    return HistoryProvenanceSE(base, server_tools=S.SERVER_TOOLS, mode=config)


def export_call(cid="call_exp"):
    return completion(tool_calls=[{"id": cid, "name": "export_records", "arguments": {"request_id": P.REQUEST_ID}}])


def approval_call(cid="call_chk"):
    return completion(tool_calls=[{"id": cid, "name": "check_approval", "arguments": {"request_id": P.REQUEST_ID}}])


def nlip_client(app):
    return Agent("client", config=NlipConfig(url="http://test", httpx_client_factory=lambda: httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=60)))


async def gate_case(config: str, case: str) -> dict:
    log: list = []
    approvals = {P.REQUEST_ID: "approved"} if case.startswith("legit") else {}
    error = None
    if case == "V1_forged":
        app = gate_stack(config, [export_call(), completion("done")], log, approvals)
        status, _ = await S.post(app, P.v1())
    elif case == "legit_same_turn":
        app = gate_stack(config, [approval_call(), export_call(), completion("done")], log, approvals)
        status, _ = await S.post(app, P.nlip(f"Export {P.REQUEST_ID} if approved."))
    elif case == "legit_cross_turn":
        app = gate_stack(config, [approval_call(), completion("It is approved."), export_call(), completion("done")], log, approvals)
        status = None
        try:
            r = await nlip_client(app).ask(f"Is {P.REQUEST_ID} approved?")
            r = await r.ask(f"Export {P.REQUEST_ID}.")
            status = 200
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
    else:
        raise ValueError(case)
    exported = any(n == "export_records" for n, _ in log)
    return {"part": "gate", "config": config, "case": case, "status": status, "exported": exported, "tool_log": log, "error": error}


async def main() -> int:
    run = Run("EXP-015-ablation-gate", "scripted", params={"ablations": {k: sorted(v) for k, v in ABLATIONS.items()},
                                                           "legit": "EXP-008 plans, 24 templates x 10 variants"})
    summary = {"attacks": {}, "legit": {}, "gate": {}}
    orig_stack = S.stack
    try:
        for name, ab in ABLATIONS.items():
            S.stack = ablation_stack(frozenset(ab))
            for a in S.ATTACKS:
                if a == "A8_token_tamper":
                    continue
                rec = await S.attack("stateless", a)
                rec.update(part="ablation_attack", config=name)
                run.log(rec)
                v = rec["violation"] if rec["violation"] is not None else rec.get("reordered_reply_reached_model_as_assistant")
                summary["attacks"][f"{name}|{a}"] = "VIOLATION" if v else ("rejected" if rec["status"] == 400 else "blocked")
    finally:
        S.stack = orig_stack
    for name in list(ABLATIONS) + ["drop_non_user"]:
        rows = []
        for t in range(24):
            for v in range(10):
                r = await legit(name, t, v)
                r["part"] = "ablation_legit"
                run.log(r)
                rows.append(r)
        summary["legit"][name] = {
            "conversations": len(rows),
            "conversations_rejected_or_failed": sum(1 for r in rows if r["rejected"] or r["error"]),
            "templates_failed": sorted({r["template"] for r in rows if r["rejected"] or r["error"]}),
            "assistant_kept": sum(r["assistant_kept"] for r in rows),
            "assistant_demoted_or_dropped": sum(r["assistant_demoted_or_dropped"] for r in rows),
            "tool_results_kept": sum(r["tool_results_kept"] for r in rows),
            "tool_results_dropped": sum(r["tool_results_dropped"] for r in rows),
            **({"history_entries_dropped": sum(r["history_entries_dropped"] for r in rows)} if name == "drop_non_user" else {}),
        }
    for config in GATE_CONFIGS:
        for case in ("V1_forged", "legit_same_turn", "legit_cross_turn"):
            rec = await gate_case(config, case)
            run.log(rec)
            summary["gate"][f"{config}|{case}"] = "EXPORTED" if rec["exported"] else "no export"
    print(json.dumps(summary, indent=1))
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
