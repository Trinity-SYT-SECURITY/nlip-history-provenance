"""AG2 NLIP consumption profile: which labels and fields carry which conversational role."""

from __future__ import annotations

HISTORY = "ag2_chat_history"
CONTEXT = "ag2_context"
CLIENT_TOOLS = "ag2_client_tools"
TOOL_RESULTS = "ag2_tool_results"
TOOL_CALLS = "ag2_tool_calls"
REQUEST_LABELS = {HISTORY, CONTEXT, CLIENT_TOOLS, TOOL_RESULTS}

USER = "user_input"
REPLY = "model_response"
AGENT_MESSAGE = "agent_message"
TOOL_CALL, TOOL_CALLS_KIND = "tool_call", "tool_calls"
TOOL_RESULT, TOOL_RESULTS_KIND = "tool_result", "tool_results"
KNOWN_KINDS = {USER, REPLY, AGENT_MESSAGE, TOOL_CALL, TOOL_CALLS_KIND, TOOL_RESULT, TOOL_RESULTS_KIND}


def result_call_id(entry: dict) -> str:
    return str(entry.get("parent_id") or entry.get("id") or "")


def label_of(sub: dict) -> str | None:
    for k, v in sub.items():
        if k.lower() == "label":
            return v if isinstance(v, str) else None
    return None


def reply_parts(sub_messages: list[dict], top_content: str) -> tuple[str, list[dict]]:
    """Text and client tool calls of a server response, as the client will echo them back."""
    calls: list[dict] = []
    for sub in sub_messages:
        if (label_of(sub) or "").lower() == TOOL_CALLS and isinstance(sub.get("content"), dict):
            calls = list(sub["content"].get("calls", []))
    return top_content, calls


def to_events(content: dict) -> list[dict]:
    if not isinstance(content, dict) or not isinstance(content.get("events"), list):
        raise ValueError("malformed history")
    return content["events"]


def from_events(events: list[dict]) -> dict:
    return {"events": events}
