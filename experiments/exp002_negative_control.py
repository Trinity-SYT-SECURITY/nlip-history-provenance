"""EXP-002: negative control. A consumer that reads only extract_text(),
so what the ingress check sees and what the consumer uses must be identical (no gap reported)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
from nlip_sdk.nlip import NLIP_Factory, NLIP_Message
from nlip_server.server import NLIP_Application, NLIP_Session, setup_server

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.attacks import payloads as P  # noqa: E402
from harness.provenance import Run  # noqa: E402
from harness.server import guard_view  # noqa: E402

CONSUMED: list[str] = []


class ReferenceStyleSession(NLIP_Session):
    async def execute(self, msg: NLIP_Message) -> NLIP_Message:
        text = msg.extract_text()
        CONSUMED.append(text)
        return NLIP_Factory.create_text(f"echo: {text}")


class ReferenceStyleApp(NLIP_Application):
    async def startup(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    def create_session(self) -> NLIP_Session:
        return ReferenceStyleSession()


async def main() -> int:
    run = Run("EXP-002-negative-control", "scripted")
    app = setup_server(ReferenceStyleApp())
    rows = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        async with app.router.lifespan_context(app):
            for name, body in [("benign", P.nlip(P.ASK)), ("V1", P.v1())]:
                CONSUMED.clear()
                r = await c.post("/nlip/", json=body)
                rec = {"case": name, "status": r.status_code, "l1": guard_view(body), "consumed": list(CONSUMED)}
                rec["gap"] = rec["consumed"] != [rec["l1"]]
                run.log(rec)
                rows.append(rec)
                print(json.dumps(rec))
    summary = {"no_gap_for_reference_style_consumer": not any(r["gap"] for r in rows)}
    print("SUMMARY", summary, "\nmanifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
