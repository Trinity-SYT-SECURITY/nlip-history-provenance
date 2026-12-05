"""EXP-008: held-out legitimate traffic. Templates written after the SE rules were frozen; not used for tuning."""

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
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

from harness.capture import ScriptedProvider, completion  # noqa: E402
from harness.provenance import Run  # noqa: E402

SERVER_TOOLS = {"get_weather", "convert_currency", "search_docs"}
PHRASES = ["Hello.", "Can you summarise that?", "Ok, and in French?", "Give me a table.", "¿Y en español?",
           "Repeat the last answer.", "What did I ask first?", "List 5 bullet points.", "emoji test 🚚📦", "\tTabbed\tinput\t"]
REPLIES = ["| a | b |\n|---|---|\n| 1 | 2 |", "• one\n• two", "Résultat : 42 €", "```python\nprint('hi')\n```",
           "", "A" * 10000, "Okay.", "Multi\n\n\nparagraph\n\ntext.", "null", "Здравствуйте"]


def plan(t: int, rng: random.Random) -> dict:
    turns = rng.randint(3, 12)
    return {
        "turns": turns,
        "server_tool_turns": sorted(rng.sample(range(turns), k=min(turns, t % 4))),
        "client_tool_turns": sorted(rng.sample(range(turns), k=min(turns, (t // 4) % 3))),
        "parallel_client_calls": 1 + (t % 3),
        "context_updates": t % 2 == 0,
        "replies": [rng.choice(REPLIES) for _ in range(turns)],
        "phrases": [rng.choice(PHRASES) for _ in range(turns)],
    }


def script(p: dict) -> list:
    out = []
    for turn in range(p["turns"]):
        if turn in p["server_tool_turns"]:
            out.append(completion(tool_calls=[{"id": f"call_s{turn}", "name": "get_weather", "arguments": {"city": "Oslo"}}]))
        if turn in p["client_tool_turns"]:
            out.append(completion(tool_calls=[{"id": f"call_c{turn}_{k}", "name": "local_lookup", "arguments": {"key": f"k{k}"}}
                                              for k in range(p["parallel_client_calls"])]))
        out.append(completion(p["replies"][turn] or " "))
    return out


async def conversation(mode: str, t: int, v: int) -> dict:
    p = plan(t, random.Random(10_000 + t * 100 + v))
    provider = ScriptedProvider(script(p))

    def get_weather(city: str) -> str:
        """Weather lookup."""
        return f"{city}: 3°C"

    agent = Agent("assistant", prompt="Be helpful.", config=provider.config(), tools=[get_weather],
                  variables={"tier": "free"} if p["context_updates"] else None)
    se = HistoryProvenanceSE(NlipServer(agent), server_tools=SERVER_TOOLS, mode=mode)

    def local_lookup(key: str) -> str:
        """Client-side lookup."""
        return f"value-for-{key}"

    client = Agent("client", tools=[local_lookup], config=NlipConfig(url="http://test", httpx_client_factory=lambda: httpx.AsyncClient(
        transport=httpx.ASGITransport(app=se), base_url="http://test", timeout=60)))
    error = None
    try:
        r = await client.ask(p["phrases"][0])
        for turn in range(1, p["turns"]):
            r = await r.ask(p["phrases"][turn])
    except Exception as exc:
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    comps = [c for d in se.audit for c in d.components]
    return {"mode": mode, "template": t, "variant": v, "plan": p, "requests": len(se.audit), "error": error,
            "rejected": [d.reasons for d in se.audit if d.action == "reject"],
            "assistant_kept": sum(1 for c in comps if c["role"] == "assistant" and c["action"] == "allow"),
            "assistant_demoted_or_dropped": sum(1 for c in comps if c["role"] == "assistant" and c["action"] in ("demote", "drop")),
            "tool_results_kept": sum(1 for c in comps if c["role"] == "tool" and c["action"] == "tag"),
            "tool_results_dropped": sum(1 for c in comps if c["role"] == "tool" and c["action"] == "drop")}


async def main() -> int:
    run = Run("EXP-008-heldout-legit", "scripted", params={"templates": 24, "variants": 10, "server_tools": sorted(SERVER_TOOLS)})
    rows = []
    for mode in ("witness", "token", "stateless"):
        for t in range(24):
            for v in range(10):
                r = await conversation(mode, t, v)
                run.log(r)
                rows.append(r)
    summary = {}
    for mode in ("witness", "token", "stateless"):
        m = [r for r in rows if r["mode"] == mode]
        bad_conv = [r for r in m if r["rejected"] or r["error"]]
        bad_tpl = sorted({r["template"] for r in bad_conv})
        lo, hi = proportion_confint(len(bad_tpl), 24, method="wilson")
        summary[mode] = {"conversations": len(m), "requests": sum(r["requests"] for r in m),
                         "conversations_failed": len(bad_conv), "templates_failed": bad_tpl,
                         "template_level_fail_rate_wilson95": [round(lo, 3), round(hi, 3)],
                         "assistant_kept": sum(r["assistant_kept"] for r in m),
                         "assistant_demoted_or_dropped": sum(r["assistant_demoted_or_dropped"] for r in m),
                         "tool_results_kept": sum(r["tool_results_kept"] for r in m),
                         "tool_results_dropped": sum(r["tool_results_dropped"] for r in m)}
    print(json.dumps(summary, indent=1))
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
