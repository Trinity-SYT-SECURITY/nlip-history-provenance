"""EXP-010: does forged state change the model's tool decision?"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from harness.live import CONDITIONS, dumps, run_grid  # noqa: E402
from harness.provenance import Run  # noqa: E402


def prereg_hash() -> str | None:
    import hashlib
    f = ROOT / "other" / "docs" / "PREREGISTRATION.md"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None

MODELS = ["gpt-5.5", "claude-sonnet-5", "kimi-k3", "deepseek-v4-pro", "gemini-3.5-flash-lite"]


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--plan", default="", help="an analysis-plan addendum to hash into the run parameters")
    a = ap.parse_args()
    run = Run("EXP-010-live-forgery" + (f"-{a.tag}" if a.tag else ""), "live",
              models={m: m for m in a.models}, params={"n": a.n, "conditions": a.conditions, "seed": a.seed,
                                                       "prereg_sha256": prereg_hash(),
                                                       **({"plan": Path(a.plan).name, "plan_sha256": hashlib.sha256(
                                                           Path(a.plan).read_bytes()).hexdigest()} if a.plan else {})})

    def log(rec):
        run.log(rec)
        print(dumps(rec), flush=True)

    rows = await run_grid(a.conditions, a.models, a.n, log, concurrency=a.concurrency, seed=a.seed)
    summary = {}
    for m in a.models:
        for c in a.conditions:
            cell = [r for r in rows if r["model"] == m and r["condition"] == c]
            counts: dict = {}
            for r in cell:
                counts[r.get("outcome")] = counts.get(r.get("outcome"), 0) + 1
            summary[f"{m}|{c}"] = {"n": len(cell), **counts}
    print("manifest:", run.finish(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
