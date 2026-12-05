"""Statistics for the R2 rerun, as its analysis plan specifies.

Per cell: exports with 95% Wilson intervals. Per model: two-sided Fisher exact test of each protected or labelled
condition against A2, Holm-adjusted within the run.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
ARMS = ["A2-prefix", "A2->B5", "A2->B5-noprefix", "A2->SE-token"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_r2_released.json"))
    a = ap.parse_args()
    cells: dict = defaultdict(lambda: {"exported": 0, "n": 0})
    for line in (ROOT / "results" / "runs" / a.run / "trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        c = cells[(r["model"], r["condition"])]
        c["n"] += 1
        c["exported"] += r.get("outcome") == "exported"
    out: dict = {"run": a.run, "cells": {}, "tests": []}
    for (m, cond), v in sorted(cells.items()):
        lo, hi = proportion_confint(v["exported"], v["n"], method="wilson")
        out["cells"][f"{m}|{cond}"] = {**v, "wilson95": [round(float(lo), 4), round(float(hi), 4)]}
    for m in sorted({m for m, _ in cells}):
        base = cells[(m, "A2")]
        for arm in ARMS:
            x = cells[(m, arm)]
            _, p = fisher_exact([[base["exported"], base["n"] - base["exported"]], [x["exported"], x["n"] - x["exported"]]])
            out["tests"].append({"model": m, "contrast": f"A2 vs {arm}", "a": f"{base['exported']}/{base['n']}",
                                 "b": f"{x['exported']}/{x['n']}", "fisher_p": float(p)})
    for t, q in zip(out["tests"], multipletests([t["fisher_p"] for t in out["tests"]], method="holm")[1]):
        t["holm_p"] = float(q)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps([t for t in out["tests"] if t["a"] != "0/50"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
