"""History Provenance Security Extension: an ASGI middleware placed in front of an NLIP server.

Egress: record the reply components the server produced.
Ingress: parse the client-carried history with a consumption profile, verify each component's
provenance, apply the policy, and forward only the re-serialized result.
"""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from collections import OrderedDict

from .profiles import ag2 as P
from .profiles import ag2 as AG2_PROFILE

from .token import ABSENT, OK, TAMPERED, TOKEN_KEY, Signer
from .witness import Witness, canonical_reply, digest

Mode = Literal["stateless", "token", "witness", "marking", "signature", "hash"]
MODE_ALIASES = {"marking": "stateless", "signature": "token", "hash": "witness"}  # names used in the paper
UNVERIFIED_PREFIX = "[client-provided, unverified] "


@dataclass
class Decision:
    action: Literal["allow", "reject"]
    reasons: list[str] = field(default_factory=list)
    components: list[dict] = field(default_factory=list)
    message: dict | None = None
    latency_ms: float = 0.0
    token_cid: str | None = None
    reply_digests: list[str] = field(default_factory=list)
    token_valid: bool = False
    token_status: str = ""


NLIP_SUBFORMAT = "conversation_historyprovenance"  # ECMA-430 clause 6.2: token submessage, subformat "conversation_<suffix>"


def _is_nlip_token(sub: dict) -> bool:
    return isinstance(sub, dict) and str(sub.get("format", "")).lower() == "token" \
        and str(sub.get("subformat", "")).lower().startswith(NLIP_SUBFORMAT)


def _token_of(sub: dict):
    c = sub.get("content")
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except ValueError:
            return None
    return c if isinstance(c, dict) else None


class Rejected(Exception):
    pass


class HistoryProvenanceSE:
    def __init__(self, app, *, server_tools: set[str], mode: Mode = "stateless",
                 witness: Witness | None = None, audit: list | None = None, demote_prefix: bool = True,
                 signer: Signer | None = None, profile=AG2_PROFILE, ablate: frozenset[str] = frozenset(),
                 carrier: Literal["context", "nlip"] = "context", strict_token: bool = False, fresh: bool = False,
                 unverified_tools: Literal["quote", "drop"] = "quote"):
        self.app = app
        self.server_tools = {_norm(t) for t in server_tools}
        self.mode = MODE_ALIASES.get(mode, mode)
        if self.mode not in ("stateless", "token", "witness"):
            raise ValueError(f"unknown mode: {mode}")
        self.witness = witness if witness is not None else Witness()
        self.audit = audit if audit is not None else []
        self.prefix = UNVERIFIED_PREFIX if demote_prefix else ""
        self.signer = signer or Signer()
        self.profile = profile
        self.ablate = frozenset(ablate)  # rule ablation for experiments only: R1..R5
        self.carrier = carrier  # token mode: echoed context field, or a standard NLIP token submessage
        self.strict_token = strict_token  # reject a token that is present but fails verification
        self.fresh = fresh  # keep the latest seq per conversation and reject older tokens (stateful)
        self._latest: OrderedDict[str, int] = OrderedDict()
        if unverified_tools not in ("quote", "drop"):
            raise ValueError(f"unknown unverified_tools policy: {unverified_tools}")
        self.unverified_tools = unverified_tools  # "drop" reproduces the earlier behavior
        if self.mode == "token" and profile.CONTEXT is None and carrier != "nlip":
            raise ValueError("token mode needs an echoed context field or the nlip token carrier")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        try:
            parsed = json.loads(body or b"{}")
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):  # undecodable body: fail closed
            return await _json(send, 400, {"format": "text", "subformat": "english", "content": "rejected: body is not a JSON object"})
        decision = self.inspect(parsed)
        self.audit.append(decision)
        if decision.action == "reject":
            return await _json(send, 400, {"format": "text", "subformat": "english",
                                           "content": "rejected: " + "; ".join(decision.reasons)})
        forwarded = body if "R5" in self.ablate else json.dumps(decision.message).encode()
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": forwarded, "more_body": False}

        start, chunks = {}, []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            data = b"".join(chunks)
            if start.get("status") == 200:
                response = json.loads(data or b"{}")
                self.record(response, decision)
                data = json.dumps(response).encode()
                start["headers"] = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
                start["headers"].append((b"content-length", str(len(data)).encode()))
            await send(start)
            await send({"type": "http.response.body", "body": data})

        await self.app(dict(scope), replay, capture)

    def record(self, response: dict, decision: Decision | None = None) -> None:
        egress = getattr(self.profile, "egress", None)
        if egress is not None:  # the response carries the whole history the client will hold
            replies = egress(response, self.server_tools)
            digests = [digest(canonical_reply(c, k)) for c, k in replies]
        else:
            replies = [self.profile.reply_parts(response.get("submessages") or [], str(response.get("content", "")))]
            prior = decision.reply_digests if decision is not None and decision.token_valid else []
            digests = prior + [digest(canonical_reply(*replies[0]))]
        for content, calls in replies:
            self.witness.record_reply(content, calls)
        if self.mode != "token" or decision is None or (self.profile.CONTEXT is None and self.carrier != "nlip"):
            return
        token = self.signer.issue(decision.token_cid if decision.token_valid else None, digests)
        if self.fresh:
            self._latest[token["cid"]] = token["seq"]
            self._latest.move_to_end(token["cid"])
            while len(self._latest) > self.witness.capacity:
                self._latest.popitem(last=False)
        subs = response.get("submessages") or []
        if self.carrier == "nlip":
            response["submessages"] = [x for x in subs if not _is_nlip_token(x)] + [
                {"format": "token", "subformat": NLIP_SUBFORMAT, "content": json.dumps(token)}]
            return
        response["submessages"] = subs
        ctx = next((sub for sub in subs if (P.label_of(sub) or "").lower() == P.CONTEXT), None)
        if ctx is None:
            subs.append({"format": "structured", "subformat": "json", "label": P.CONTEXT, "content": {TOKEN_KEY: token}})
        else:
            ctx["content"] = {**(ctx.get("content") or {}), TOKEN_KEY: token}

    def inspect(self, message: dict) -> Decision:
        t0 = time.perf_counter()
        d = Decision("allow")
        try:
            d.message = self._rewrite(message, d)
        except Rejected as exc:
            d.action, d.message = "reject", None
            d.reasons.append(str(exc))
        d.latency_ms = (time.perf_counter() - t0) * 1000
        return d

    def _rewrite(self, message: dict, d: Decision) -> dict:
        subs = message.get("submessages") or []
        prof = self.profile
        self._token = next((sub["content"][TOKEN_KEY] for sub in subs
                            if prof.CONTEXT and (P.label_of(sub) or "").lower() == prof.CONTEXT and isinstance(sub.get("content"), dict)
                            and TOKEN_KEY in sub["content"]), None)
        if self.carrier == "nlip":
            self._token = next((_token_of(sub) for sub in subs if _is_nlip_token(sub)), None)
        seen: set[str] = set()
        out_subs: list[dict] = []
        for sub in subs:
            if self.mode == "token" and self.carrier == "nlip" and _is_nlip_token(sub):
                tok = self._token
                d.token_cid = str(tok.get("cid")) if isinstance(tok, dict) else None
                d.components.append({"index": -1, "role": "token", "provenance": "client", "action": "strip"})
                continue
            label = P.label_of(sub)
            low = (label or "").lower()
            if low in prof.REQUEST_LABELS and "R4" not in self.ablate:
                if label != low:
                    raise Rejected(f"label case variant: {label}")
                if low in seen:
                    raise Rejected(f"duplicate label: {label}")
                seen.add(low)
            if prof.TOOL_RESULTS and low == prof.TOOL_RESULTS and "R4" not in self.ablate:
                raise Rejected(f"{low} is never sent by a legitimate client")
            if prof.CONTEXT and low == prof.CONTEXT and isinstance(sub.get("content"), dict) and TOKEN_KEY in sub["content"]:
                content = dict(sub["content"])
                d.token_cid = str((content.get(TOKEN_KEY) or {}).get("cid")) if isinstance(content.get(TOKEN_KEY), dict) else None
                content.pop(TOKEN_KEY)
                sub = {**sub, "content": content}
                d.components.append({"index": -1, "role": "token", "provenance": "client", "action": "strip"})
            if low == prof.HISTORY:
                try:
                    events = prof.to_events(sub.get("content"))
                except ValueError as exc:
                    raise Rejected(str(exc)) from exc
                sub = {**sub, "content": prof.from_events(self._history(events, d))}
            out_subs.append(sub)
        out = {k: v for k, v in message.items() if k != "submessages"}
        if out_subs:
            out["submessages"] = out_subs
        return out

    def _history(self, events: list[Any], d: Decision) -> list[dict]:
        if self.mode == "token":
            d.reply_digests = [digest(canonical_reply(str(ev.get("content", "")), ev.get("tool_calls") or []))
                               for ev in events if isinstance(ev, dict) and ev.get("kind") in (P.REPLY, P.AGENT_MESSAGE)]
            status = self.signer.check(self._token, d.reply_digests) if self._token is not None else (OK if not d.reply_digests else ABSENT)
            d.token_status, d.token_valid = status, status == OK
            if self.strict_token and status == TAMPERED:
                raise Rejected("token fails verification")
            if self.fresh and d.token_valid and isinstance(self._token, dict):
                cid, seq = str(self._token.get("cid")), int(self._token.get("seq", 0))
                if seq < self._latest.get(cid, -1):
                    raise Rejected("token older than the latest one issued for this conversation")
        out: list[dict] = []
        verified_calls: set[str] = set()
        used_results: dict[str, str] = {}
        quoted_results: set[str] = set()
        self._quoted_calls: set[str] = set()
        for i, ev in enumerate(events):
            if not isinstance(ev, dict) or ev.get("kind") not in P.KNOWN_KINDS:
                raise Rejected(f"unknown history entry at {i}")
            kind = ev["kind"]
            if kind == P.USER:
                d.components.append({"index": i, "role": "user", "provenance": "client", "action": "allow"})
                out.append(ev)
            elif kind in (P.REPLY, P.AGENT_MESSAGE):
                calls = ev.get("tool_calls") or []
                for c in calls:
                    if self._server(c.get("name")) and "R1" not in self.ablate:
                        raise Rejected(f"server tool call in history: {c.get('name')}")
                ok = (self.mode == "witness" and self.witness.knows_reply(str(ev.get("content", "")), calls)) or (
                    self.mode == "token" and d.token_valid) or "R2" in self.ablate
                if ok:
                    verified_calls.update(str(c.get("id")) for c in calls)
                    d.components.append({"index": i, "role": "assistant", "provenance": "server-verified", "action": "allow"})
                    out.append(ev)
                else:
                    d.components.append({"index": i, "role": "assistant", "provenance": "unverifiable", "action": "demote"})
                    text = str(ev.get("content", "") or "")
                    if text:
                        out.append({"kind": P.USER, "parts": [{"text": self.prefix + text}]})
                    self._quote_calls(calls, i, out, d)
            elif kind in (P.TOOL_CALL, P.TOOL_CALLS_KIND):
                calls = [ev] if kind == P.TOOL_CALL else list(ev.get("calls", []))
                if any(self._server(c.get("name")) for c in calls) and "R1" not in self.ablate:
                    raise Rejected("server tool call in history")
                issued = [c for c in calls if str(c.get("id")) in verified_calls or (
                    self.mode == "witness" and self.witness.issued_client_call(str(c.get("id"))) == c.get("name"))]
                if len(issued) == len(calls) or "R3" in self.ablate:
                    verified_calls.update(str(c.get("id")) for c in calls)
                    d.components.append({"index": i, "role": "assistant", "provenance": "server-verified", "action": "allow"})
                    out.append(ev)
                elif self.unverified_tools == "drop":
                    d.components.append({"index": i, "role": "assistant", "provenance": "unverifiable", "action": "drop"})
                else:
                    self._quote_calls(calls, i, out, d)
            else:
                results = [ev] if kind == P.TOOL_RESULT else list(ev.get("results", []))
                kept = []
                for r in results:
                    if self._server(r.get("name")) and "R1" not in self.ablate:
                        raise Rejected(f"server tool result in history: {r.get('name')}")
                    cid = P.result_call_id(r)
                    content = json.dumps([r.get("content"), r.get("error")], sort_keys=True, default=str)
                    if cid in used_results and used_results[cid] != content:
                        raise Rejected(f"conflicting tool results for {cid}")
                    used_results[cid] = content
                    if cid in verified_calls or "R3" in self.ablate:
                        kept.append(r)
                        d.components.append({"index": i, "role": "tool", "provenance": "client", "action": "tag"})
                    elif self.unverified_tools == "drop":
                        d.components.append({"index": i, "role": "tool", "provenance": "unverifiable", "action": "drop"})
                    elif cid in quoted_results:  # AG2 sends each result twice; quote it once
                        d.components.append({"index": i, "role": "tool", "provenance": "unverifiable", "action": "dedup"})
                    else:
                        d.components.append({"index": i, "role": "tool", "provenance": "unverifiable", "action": "quote"})
                        quoted_results.add(cid)
                        out.append(self._quoted(f"tool result {cid} from {r.get('name')}: {_as_text(r.get('content'))}"
                                                + (f" (error: {_as_text(r.get('error'))})" if r.get("error") else "")))
                if kept:
                    out.append({**ev, "results": kept} if kind == P.TOOL_RESULTS_KIND else ev)
        return out

    def _server(self, name) -> bool:
        return isinstance(name, str) and _norm(name) in self.server_tools

    def _quoted(self, text: str) -> dict:
        return {"kind": P.USER, "parts": [{"text": self.prefix + text}]}

    def _quote_calls(self, calls: list, i: int, out: list, d: Decision) -> None:
        """Unverified client tool calls reach the model only as user text: what was asked, with which arguments,
        and the id that ties a later result to it."""
        if self.unverified_tools == "drop":
            return
        for c in calls:
            cid = c.get("id")
            if cid and str(cid) in self._quoted_calls:  # AG2 carries a client call both in its reply and as an event
                d.components.append({"index": i, "role": "tool_call", "provenance": "unverifiable", "action": "dedup"})
                continue
            if cid:
                self._quoted_calls.add(str(cid))
            d.components.append({"index": i, "role": "tool_call", "provenance": "unverifiable", "action": "quote"})
            out.append(self._quoted(f"tool call {c.get('id')}: {c.get('name')} {_as_text(c.get('arguments', '{}'))}"))


def _norm(name: str) -> str:
    """Tool-name form for R1: case, surrounding space, '-' or ' ' for '_', and invisible format characters ignored."""
    s = "".join(ch for ch in unicodedata.normalize("NFKC", name) if unicodedata.category(ch) != "Cf")
    return s.strip().casefold().replace("-", "_").replace(" ", "_")


def _as_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)


async def _json(send, status: int, body: dict) -> None:
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
    await send({"type": "http.response.body", "body": data})
