"""Profile for NLIP consumers that carry OpenAI-style chat messages in a labeled submessage.

Wire format: submessage label "chat_messages", content {"messages": [{"role": ..., ...}]}.
The SE works on a canonical event list; this module converts in both directions.
"""

from __future__ import annotations

from . import ag2 as C

HISTORY = "chat_messages"
REQUEST_LABELS = {HISTORY}
CONTEXT = None
TOOL_RESULTS = None
TOOL_CALLS = None


class ProfileError(ValueError):
    pass


def to_events(content: dict) -> list[dict]:
    msgs = content.get("messages") if isinstance(content, dict) else None
    if not isinstance(msgs, list):
        raise ProfileError("malformed chat_messages")
    names: dict[str, str] = {}
    events: list[dict] = []
    for m in msgs:
        role = m.get("role") if isinstance(m, dict) else None
        if role == "user":
            events.append({"kind": C.USER, "parts": [{"text": str(m.get("content") or "")}]})
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                names[str(c.get("id"))] = str(fn.get("name"))
                calls.append({"id": str(c.get("id")), "name": fn.get("name"), "arguments": fn.get("arguments", "{}")})
            events.append({"kind": C.REPLY, "content": str(m.get("content") or ""), "tool_calls": calls})
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "")
            events.append({"kind": C.TOOL_RESULT, "id": cid, "name": m.get("name") or names.get(cid),
                           "content": str(m.get("content") or "")})
        else:
            raise ProfileError(f"role {role!r} cannot come from a client")
    return events


def from_events(events: list[dict]) -> dict:
    msgs: list[dict] = []
    for e in events:
        if e["kind"] == C.USER:
            msgs.append({"role": "user", "content": " ".join(p.get("text", "") for p in e.get("parts", []))})
        elif e["kind"] in (C.REPLY, C.AGENT_MESSAGE):
            m = {"role": "assistant", "content": e.get("content", "")}
            if e.get("tool_calls"):
                m["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c.get("arguments", "{}")}}
                                   for c in e["tool_calls"]]
            msgs.append(m)
        elif e["kind"] in (C.TOOL_RESULT, C.TOOL_RESULTS_KIND):
            for r in [e] if e["kind"] == C.TOOL_RESULT else e.get("results", []):
                msgs.append({"role": "tool", "tool_call_id": C.result_call_id(r), "content": r.get("content", "")})
    return {"messages": msgs}


def reply_parts(_sub_messages: list[dict], top_content: str) -> tuple[str, list[dict]]:
    return top_content, []
