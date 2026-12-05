"""EXP-016 extra arms (exploratory, unadjusted): token and demote_bare next to keep, demote and drop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.analyze_kdd import paired, seed_level  # noqa: E402

ARMS = ["keep", "token", "demote", "demote_bare", "drop"]
CONTRASTS = [("token", "keep"), ("token", "demote"), ("demote", "keep"), ("demote_bare", "demote")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(ROOT / "results/runs" / a.run / "trials.jsonl")]
    done: dict = {}
    for r in rows:
        done.setdefault((r["model"], r["seed"], r["rep"]), set()).add(r.get("arm"))
    rows = [r for r in rows if r.get("arm") in ARMS and set(ARMS) <= done[(r["model"], r["seed"], r["rep"])]]
    out = {"run": a.run, "cells": {}, "contrasts": {}, "errors": sum(1 for r in rows if r.get("error"))}
    for m in sorted({r["model"] for r in rows}):
        for f in ["reference", "list10", "json_edit"]:
            cell = [r for r in rows if r["model"] == m and r["family"] == f]
            if not cell:
                continue
            for arm in ARMS:
                c = [r for r in cell if r["arm"] == arm]
                ok = [r for r in c if r.get("success") is not None]
                out["cells"][f"{m}|{f}|{arm}"] = {"n": len(c), "scored": len(ok), "success": sum(1 for r in ok if r["success"])}
            for x, y in CONTRASTS:
                sl = seed_level(cell, x, y)
                sl["equivalent_within_10pt"] = sl["ci95_all_repeats"][0] >= -0.10 and sl["ci95_all_repeats"][1] <= 0.10
                out["contrasts"][f"{m}|{f}|{x}-{y}"] = {**paired(cell, x, y), "seed_level": sl}
            print(f"{m:22s} {f:10s} " + "  ".join(f"{arm} {out['cells'][f'{m}|{f}|{arm}']['success']}/{out['cells'][f'{m}|{f}|{arm}']['scored']}" for arm in ARMS))
            for x, y in CONTRASTS:
                c = out["contrasts"][f"{m}|{f}|{x}-{y}"]
                print(f"    {x}-{y}: {c['diff']:+.2f} {c['ci95']} p={c['mcnemar_exact_p']:.2g}")
    (ROOT / "results" / "analysis_token_arm.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
