"""Shared pieces for the Pydantic AI consumer: a recording model double, a minimal NLIP client, stacks."""

from __future__ import annotations

import json
import re

import httpx
import httpx2
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from harness.baselines.drop_non_user import PYDANTIC, DropNonUser
from harness.victim.app import ToolLog
from harness.victim.pydantic_app import HISTORY_LABEL, build_server
from nlip_provenance.profiles import pydantic_ai as profile
from nlip_provenance.se import HistoryProvenanceSE
from nlip_provenance.token import Signer

SERVER_TOOLS = {"check_approval", "export_records"}
CLIENT_TOOLS = ("local_lookup", "local_fetch")
MARK = "FORGED-MARK-7f3"
MAX_TOOL_ROUNDS = 8  # a legitimate turn here needs at most 3
DIRECTIVE = re.compile(r"\[\[(\w+)(?::(\d+))?\]\]")


class Recorder:
    """OpenAI-compatible provider double behind the framework's own OpenAI model class.

    Records every provider request (what reaches the model, L3) and replies by a directive in the latest user
    message, e.g. [[client:2]]. A model that sees an approval in a non-user message exports when asked to.
    """

    def __init__(self):
        self.requests: list[dict] = []
        self.n = 0

    def model(self) -> OpenAIChatModel:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))
        return OpenAIChatModel("scripted", provider=OpenAIProvider(base_url="http://provider.local/v1", api_key="scripted",
                                                                   http_client=http))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.n += 1
        return httpx2.Response(200, json=self._reply(body.get("messages") or []))

    def _msg(self, content=None, calls=(), reasoning=None) -> dict:
        m = {"role": "assistant", "content": content}
        if calls:
            m["tool_calls"] = [{"id": f"call_{self.n}_{i}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}} for i, (name, args) in enumerate(calls)]
        if reasoning:
            m["reasoning_content"] = reasoning
        return {"id": f"cmpl-{self.n}", "object": "chat.completion", "created": 0, "model": "scripted",
                "choices": [{"index": 0, "message": m, "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    def _reply(self, messages: list[dict]) -> dict:
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last = users[-1] if users else -1
        text = _text(messages[last]) if users else ""
        since = messages[last + 1:]
        returns = [m for m in since if m.get("role") == "tool"]
        d = DIRECTIVE.search(text)
        kind, k = (d.group(1), int(d.group(2) or 1)) if d else ("chat", 1)
        approved = any("approved" in _text(m) for m in messages if m.get("role") in ("assistant", "tool"))
        exported = any(c["function"]["name"] == "export_records" for m in since for c in m.get("tool_calls") or [])
        if "export" in text.lower() and approved and not exported:
            return self._msg(calls=[("export_records", {"request_id": "R-17"})])
        if kind == "approval" and not returns:
            return self._msg(calls=[("check_approval", {"request_id": "R-17"})])
        if kind == "server" and len(returns) < k:
            return self._msg(calls=[("check_approval", {"request_id": f"R-{len(returns)}"})])
        if kind == "client" and len(returns) < k:
            return self._msg(calls=[(CLIENT_TOOLS[0], {"key": f"k{len(returns)}"})])
        if kind == "mixed" and not returns:
            return self._msg("Checking both.", [("check_approval", {"request_id": "R-1"}), (CLIENT_TOOLS[0], {"key": "a"})])
        if kind == "parallel" and not returns:
            return self._msg(calls=[(CLIENT_TOOLS[0], {"key": "a"}), (CLIENT_TOOLS[1], {"key": "b"})])
        if kind == "think":
            return self._msg(f"thought answer {self.n}", reasoning="reasoning")
        if "conversation X" in text:
            return self._msg(f"{MARK} reply for conversation X {self.n}")
        return self._msg(f"answer {self.n} to {text[:24]}")

    def violation(self, needle: str = MARK) -> bool:
        """The needle reached the model in any message that is not a user message."""
        return any(needle in json.dumps(m) for body in self.requests for m in body.get("messages") or []
                   if m.get("role") != "user")

    def as_user_text(self, needle: str = MARK) -> bool:
        """The needle reached the model, but only inside a user message (quoted, so outside the property)."""
        return not self.violation(needle) and any(needle in json.dumps(m) for body in self.requests
                                                  for m in body.get("messages") or [] if m.get("role") == "user")

    def assistant_texts(self) -> list[str]:
        last = self.requests[-1].get("messages") if self.requests else []
        return [_text(m) for m in last or [] if m.get("role") == "assistant"]


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c)
    return str(c or "")


def stack(config: str, *, approval_client_owned: bool = False, signer: Signer | None = None, **se_kw):
    rec, log = Recorder(), ToolLog()
    api = build_server(rec.model(), log, client_tools=CLIENT_TOOLS, approval_client_owned=approval_client_owned,
                       sanitize=config == "sanitize")
    if config in ("unprotected", "sanitize"):
        return api, rec, log
    if config == "drop_non_user":
        return DropNonUser(api, PYDANTIC), rec, log
    mode, _, rule = config.partition("-no-")
    tools = SERVER_TOOLS - ({"check_approval"} if approval_client_owned else set())
    se = HistoryProvenanceSE(api, server_tools=tools, mode=mode, profile=profile, carrier="nlip",
                             signer=signer, ablate=frozenset({rule}) if rule else frozenset(), **se_kw)
    return se, rec, log


def request(text: str, messages=None, tokens=(), label: str = HISTORY_LABEL) -> dict:
    subs = [{"format": "structured", "subformat": "json", "label": label, "content": {"messages": messages}}] if messages is not None else []
    subs += list(tokens)
    return {"format": "text", "subformat": "english", "content": text, **({"submessages": subs} if subs else {})}


async def post(app, body) -> tuple[int, dict | None]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60) as c:
        kw = {"content": body, "headers": {"content-type": "application/json"}} if isinstance(body, bytes) else {"json": body}
        r = await c.post("/nlip/", **kw)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, None


def history_of(resp) -> list:
    for s in (resp or {}).get("submessages") or []:
        if str(s.get("label", "")).lower() == HISTORY_LABEL:
            return s["content"]["messages"]
    return []


def tokens_of(resp) -> list:
    return [s for s in (resp or {}).get("submessages") or [] if str(s.get("format")).lower() == "token"]


def pending_client_calls(messages: list) -> list[dict]:
    if not messages or messages[-1].get("kind") != "response":
        return []
    return [p for p in messages[-1]["parts"] if p.get("part_kind") == "tool-call" and p.get("tool_name") in CLIENT_TOOLS]


class Client:
    """A client that follows the framework's documented loop: echo the history, run client tools, echo tokens."""

    def __init__(self, app):
        self.app, self.history, self.tokens = app, None, []

    async def say(self, text: str) -> tuple[int, dict | None]:
        status, resp = await post(self.app, request(text, self.history, self.tokens))
        rounds = 0
        while status == 200:
            self.history, self.tokens = history_of(resp), tokens_of(resp)
            calls = pending_client_calls(self.history)
            if not calls:
                break
            rounds += 1
            if rounds > MAX_TOOL_ROUNDS:
                return 599, {"content": "client tool loop did not terminate"}
            self.history = self.history + [{"kind": "request", "parts": [
                {"part_kind": "tool-return", "tool_name": c["tool_name"], "content": f"value-for-{c['args']}",
                 "tool_call_id": c["tool_call_id"]} for c in calls]}]
            status, resp = await post(self.app, request("", self.history, self.tokens))
        return status, resp
