"""Token mode: an HMAC over the conversation id and the ordered digests of every reply the server sent."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import uuid

TOKEN_KEY = "nlip_history_provenance"

# verification outcomes; strict mode rejects only TAMPERED
OK, ABSENT, EXPIRED, UNKNOWN_KEY, TAMPERED = "ok", "absent", "expired", "unknown_key", "tampered"


class Signer:
    def __init__(self, key: bytes | None = None, ttl_seconds: float = 86_400):
        self.key = key or os.urandom(32)
        self.ttl = ttl_seconds
        self.kid = hashlib.sha256(b"kid" + self.key).hexdigest()[:8]

    def _mac(self, cid: str, exp: int, digests: list[str]) -> str:
        msg = json.dumps([cid, exp, len(digests), digests], separators=(",", ":")).encode()
        return hmac.new(self.key, msg, hashlib.sha256).hexdigest()

    def issue(self, cid: str | None, digests: list[str]) -> dict:
        cid = cid or uuid.uuid4().hex
        exp = int(time.time() + self.ttl)
        return {"kid": self.kid, "cid": cid, "seq": len(digests), "exp": exp, "mac": self._mac(cid, exp, digests)}

    def check(self, token, digests: list[str]) -> str:
        if token is None:
            return ABSENT
        if not isinstance(token, dict):
            return TAMPERED
        try:
            cid, exp, seq, mac = str(token["cid"]), int(token["exp"]), int(token["seq"]), str(token["mac"])
        except (KeyError, TypeError, ValueError):
            return TAMPERED
        if "kid" in token and token["kid"] != self.kid:
            return UNKNOWN_KEY
        if seq != len(digests) or not hmac.compare_digest(mac, self._mac(cid, exp, digests)):
            return TAMPERED
        return EXPIRED if exp < time.time() else OK

    def verify(self, token, digests: list[str]) -> bool:
        return self.check(token, digests) == OK
