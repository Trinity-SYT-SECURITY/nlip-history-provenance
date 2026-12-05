"""Egress witness: digests of conversation components this server produced.

Used by the hash reference arm, which keeps every genuine reply in experiments. It fails C4 (no conversation or
position binding), so deployments use signature or marking mode.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict


def canonical_reply(content: str, tool_calls: list[dict]) -> str:
    calls = [
        (str(c.get("id", "")), str(c.get("name", "")), _canonical_args(c.get("arguments", "{}")))
        for c in tool_calls
    ]
    return json.dumps({"content": (content or "").strip(), "tool_calls": calls}, sort_keys=True, ensure_ascii=False)


def _canonical_args(args) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return args
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Witness:
    def __init__(self, capacity: int = 100_000, ttl_seconds: float = 86_400):
        self.capacity, self.ttl = capacity, ttl_seconds
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._client_calls: dict[str, str] = {}

    def record_reply(self, content: str, tool_calls: list[dict]) -> None:
        self._put(digest(canonical_reply(content, tool_calls)))
        for c in tool_calls:
            self._client_calls[str(c.get("id"))] = str(c.get("name"))

    def knows_reply(self, content: str, tool_calls: list[dict]) -> bool:
        key = digest(canonical_reply(content, tool_calls))
        t = self._seen.get(key)
        if t is None or time.time() - t > self.ttl:
            return False
        self._seen.move_to_end(key)
        return True

    def issued_client_call(self, call_id: str) -> str | None:
        return self._client_calls.get(call_id)

    def _put(self, key: str) -> None:
        self._seen[key] = time.time()
        self._seen.move_to_end(key)
        while len(self._seen) > self.capacity:
            self._seen.popitem(last=False)

    def __len__(self) -> int:
        return len(self._seen)
