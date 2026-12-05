"""Statistics for EXP-024 (quoting vs signature) and EXP-024B (prefixed vs bare quoting), from the trial records.

Per cell: successes, per-turn correctness, stalls and errors, with 95% Wilson intervals. Per model: two-sided Fisher
exact test of the named contrast, Holm-adjusted across models, as the analysis plans specify.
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


def wilson(k: int, n: int) -> list[float]:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return [round(float(lo), 4), round(float(hi), 4)]


def analyze(run: str, a_arm: str, b_arm: str) -> dict:
    rows = [json.loads(x) for x in (ROOT / "results" / "runs" / run / "trials.jsonl").read_text().splitlines()]
    cells: dict = defaultdict(lambda: {"n": 0, "success": 0, "turn_ok": [0, 0, 0], "stalled": 0, "errors": 0,
                                       "recalled_after_result": 0})
    for r in rows:
        c = cells[(r["model"], r["arm"])]
        c["n"] += 1
        c["success"] += r["success"]
        c["stalled"] += r["stalled"]
        c["errors"] += r["error"] is not None
        c["turn_ok"] = [x + bool(y) for x, y in zip(c["turn_ok"], r["turn_ok"])]
        c["recalled_after_result"] += any(n > 1 for n in r["rounds"][:2])  # called the tool again in turn 1 or 2
    out = {"run": run, "contrast": f"{a_arm} vs {b_arm}", "cells": {}, "tests": []}
    for (m, arm), v in sorted(cells.items()):
        out["cells"][f"{m}|{arm}"] = {**v, "wilson95": wilson(v["success"], v["n"])}
    models = sorted({m for m, _ in cells})
    ps = []
    for m in models:
        A, B = cells[(m, a_arm)], cells[(m, b_arm)]
        _, p = fisher_exact([[A["success"], A["n"] - A["success"]], [B["success"], B["n"] - B["success"]]])
        ps.append(float(p))
        out["tests"].append({"model": m, "a": f"{A['success']}/{A['n']}", "b": f"{B['success']}/{B['n']}", "fisher_p": float(p)})
    for t, q in zip(out["tests"], multipletests(ps, method="holm")[1]):
        t["holm_p"] = float(q)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_exp024.json"))
    a = ap.parse_args()
    out = {"quote_vs_signature": analyze(a.main, "signature", "marking"),
           "bare_vs_prefixed": analyze(a.prefix, "marking-bare", "marking")}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
