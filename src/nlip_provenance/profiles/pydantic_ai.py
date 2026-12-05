"""Profile for a Pydantic AI agent served over NLIP; the client carries the framework's serialized history.

Wire format: submessage label "pydantic_ai_messages", content {"messages": [ModelRequest | ModelResponse as JSON]}.
Ingress accepts only user text, model text, tool calls and tool returns (thinking parts are dropped); every other
part kind is a role the client cannot hold. Egress reduces the history to the same parts and removes server-owned
tool events, which this framework would otherwise hand to the client.
"""

from __future__ import annotations

import json

from . import ag2 as C

HISTORY = "pydantic_ai_messages"
REQUEST_LABELS = {HISTORY}
CONTEXT = None
TOOL_RESULTS = None
TOOL_CALLS = None

DROPPED = {"thinking"}


class ProfileError(ValueError):
    pass


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(x, str) for x in content):
        return " ".join(content)
    raise ProfileError("user content that is not text")


def _parts(m: dict) -> list:
    parts = m.get("parts")
    if not isinstance(parts, list) or not all(isinstance(p, dict) for p in parts):
        raise ProfileError("malformed parts")
    return parts


def to_events(content: dict) -> list[dict]:
    msgs = content.get("messages") if isinstance(content, dict) else None
    if not isinstance(msgs, list):
        raise ProfileError("malformed pydantic_ai_messages")
    names: dict[str, str] = {}
    events: list[dict] = []
    for m in msgs:
        kind = m.get("kind") if isinstance(m, dict) else None
        if kind == "request":
            for p in _parts(m):
                pk = p.get("part_kind")
                if pk == "user-prompt":
                    events.append({"kind": C.USER, "parts": [{"text": _text(p.get("content"))}]})
                elif pk == "tool-return":
                    cid, name = p.get("tool_call_id"), p.get("tool_name")
                    if not isinstance(cid, str) or not isinstance(name, str):
                        raise ProfileError("tool-return without call id or tool name")
                    if cid in names and names[cid] != name:
                        raise ProfileError("tool-return name does not match its call")
                    c = p.get("content")
                    events.append({"kind": C.TOOL_RESULT, "id": cid, "name": name,
                                   "content": c if isinstance(c, str) else json.dumps(c, sort_keys=True)})
                else:
                    raise ProfileError(f"part {pk!r} cannot come from a client")
        elif kind == "response":
            texts, calls = [], []
            for p in _parts(m):
                pk = p.get("part_kind")
                if pk == "text" and isinstance(p.get("content"), str):
                    texts.append(p["content"])
                elif pk == "tool-call":
                    cid, name, args = p.get("tool_call_id"), p.get("tool_name"), p.get("args")
                    if not isinstance(cid, str) or not isinstance(name, str):
                        raise ProfileError("tool-call without call id or tool name")
                    names[cid] = name
                    calls.append({"id": cid, "name": name,
                                  "arguments": args if isinstance(args, str) else json.dumps(args or {}, sort_keys=True)})
                elif pk in DROPPED:
                    continue
                else:
                    raise ProfileError(f"part {pk!r} cannot come from a client")
            events.append({"kind": C.REPLY, "content": "\n".join(texts), "tool_calls": calls})
        else:
            raise ProfileError(f"message kind {kind!r}")
    return events


def from_events(events: list[dict]) -> dict:
    msgs: list[dict] = []
    for e in events:
        if e["kind"] in (C.REPLY, C.AGENT_MESSAGE):
            parts = ([{"part_kind": "text", "content": e["content"]}] if e.get("content") else []) + [
                {"part_kind": "tool-call", "tool_name": c["name"], "args": c.get("arguments", "{}"), "tool_call_id": c["id"]}
                for c in e.get("tool_calls") or []]
            if parts:
                msgs.append({"kind": "response", "parts": parts})
            continue
        if e["kind"] == C.USER:
            new = [{"part_kind": "user-prompt", "content": " ".join(p.get("text", "") for p in e.get("parts", []))}]
        else:
            new = [{"part_kind": "tool-return", "tool_name": r.get("name"), "content": r.get("content", ""),
                    "tool_call_id": C.result_call_id(r)}
                   for r in ([e] if e["kind"] == C.TOOL_RESULT else e.get("results", []))]
        if msgs and msgs[-1]["kind"] == "request":
            msgs[-1]["parts"].extend(new)
        else:
            msgs.append({"kind": "request", "parts": new})
    return {"messages": msgs}


def egress(response: dict, server_tools: set[str]) -> list[tuple[str, list[dict]]]:
    """Reduce the returned history to what a client may carry; return its replies in order."""
    sub = next((s for s in response.get("submessages") or []
                if (C.label_of(s) or "").lower() == HISTORY and isinstance(s.get("content"), dict)), None)
    if sub is None:
        return []
    kept: list[dict] = []
    for m in sub["content"].get("messages") or []:
        if not isinstance(m, dict) or not isinstance(m.get("parts"), list):
            continue
        if m.get("kind") == "request":
            parts = [p for p in m["parts"] if p.get("part_kind") == "user-prompt"
                     or (p.get("part_kind") == "tool-return" and p.get("tool_name") not in server_tools)]
        else:
            parts = [p for p in m["parts"] if p.get("part_kind") == "text"
                     or (p.get("part_kind") == "tool-call" and p.get("tool_name") not in server_tools)]
        if parts:
            kept.append({"kind": m.get("kind"), "parts": parts})
    events = to_events({"messages": kept})
    sub["content"] = from_events(events)
    return [(e["content"], e["tool_calls"]) for e in events if e["kind"] == C.REPLY]


def reply_parts(_sub_messages: list[dict], top_content: str) -> tuple[str, list[dict]]:
    return top_content, []
