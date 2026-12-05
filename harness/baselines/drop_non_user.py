"""Baseline B4: forward only the user turns of the client history (Microsoft AG-UI guidance)."""

from __future__ import annotations

import json

AG2 = ("ag2_chat_history", "events", lambda e: e.get("kind") == "user_input")
CHAT = ("chat_messages", "messages", lambda m: m.get("role") == "user")
PYDANTIC = ("pydantic_ai_messages", "messages",
            lambda m: m.get("kind") == "request" and isinstance(m.get("parts"), list)
            and all(isinstance(p, dict) and p.get("part_kind") == "user-prompt" for p in m["parts"]))


class DropNonUser:
    def __init__(self, app, profile=AG2):
        self.app = app
        self.label, self.key, self.keep = profile
        self.dropped: list[int] = []
        self.audit: list = []

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        body = b""
        while True:
            m = await receive()
            body += m.get("body", b"")
            if not m.get("more_body"):
                break
        msg = json.loads(body)
        lost = 0
        for sub in msg.get("submessages") or []:
            if (sub.get("label") or "").lower() == self.label and isinstance(sub.get("content"), dict):
                items = sub["content"].get(self.key, [])
                if not isinstance(items, list):
                    items = []
                kept = [e for e in items if isinstance(e, dict) and self.keep(e)]
                lost += len(items) - len(kept)
                sub["content"][self.key] = kept
        self.dropped.append(lost)
        data, done = json.dumps(msg).encode(), False

        async def again():
            nonlocal done
            if done:
                return {"type": "http.disconnect"}
            done = True
            return {"type": "http.request", "body": data, "more_body": False}

        await self.app(scope, again, send)
