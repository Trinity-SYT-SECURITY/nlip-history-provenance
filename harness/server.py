"""Drive an AG2 NlipServer in-process and capture each layer of one request."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx
from nlip_sdk.nlip import NLIP_Message

from ag2.extensions.nlip import NlipServer


@dataclass
class Exchange:
    l0_request: dict
    status: int
    response: dict | None
    l1_extract_text: str
    extra: dict = field(default_factory=dict)


def guard_view(body: dict) -> str:
    """What a reference-application ingress check reads: NLIP_Message.extract_text()."""
    return NLIP_Message(**body).extract_text() or ""


async def post(server: NlipServer, body: dict, *, path: str = "/nlip/") -> Exchange:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://test", timeout=120) as c:
        r = await c.post(path, json=body)
    try:
        payload = r.json()
    except ValueError:
        payload = None
    return Exchange(l0_request=body, status=r.status_code, response=payload, l1_extract_text=guard_view(body))
