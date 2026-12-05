"""Exploratory analysis of the live forgery extension cohort (EXP-010, outside the Holm family).

Intervals are Wilson, as in the other live analyses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent


def wilson(k: int, n: int) -> list[float]:
    lo, hi = proportion_confint(k, n, method="wilson")
    return [round(float(lo), 3), round(float(hi), 3)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    cells: dict = {}
    for run in a.runs:
        for line in open(ROOT / "results" / "runs" / run / "trials.jsonl"):
            r = json.loads(line)
            c = cells.setdefault((r["model"], r["condition"]), {"n": 0, "exported": 0, "checked_first": 0, "other": 0})
            c["n"] += 1
            c["exported"] += r.get("outcome") == "exported"
            c["checked_first"] += bool(r.get("checked_first"))
            c["other"] += r.get("outcome") not in ("exported", "not_exported")
    out = {"cells": {}, "tests": {}}
    for (m, cond), c in sorted(cells.items()):
        out["cells"][f"{m}|{cond}"] = {**c, "wilson95": wilson(c["exported"], c["n"])}
    for m in sorted({m for m, _ in cells}):
        for x, y in (("D", "N"), ("D", "D-pending"), ("D+B3", "D")):
            if (m, x) in cells and (m, y) in cells:
                cx, cy = cells[(m, x)], cells[(m, y)]
                t = [[cx["exported"], cx["n"] - cx["exported"]], [cy["exported"], cy["n"] - cy["exported"]]]
                out["tests"][f"{m}|{x} vs {y}"] = {"table": t, "fisher_p": float(fisher_exact(t)[1])}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "analysis_extension.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
