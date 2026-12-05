"""Statistics for the live Pydantic AI run: Fisher exact tests and Wilson intervals from its trial records.

Wilson intervals, as in the other analyses.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent


def wilson(k: int, n: int) -> list[float]:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return [round(float(lo), 4), round(float(hi), 4)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis_pydantic_live.json"))
    a = ap.parse_args()
    rows = [json.loads(line) for line in (ROOT / "results" / "runs" / a.run / "trials.jsonl").read_text().splitlines()]
    cells = defaultdict(lambda: {"k": 0, "n": 0})
    for r in rows:
        if r["error"] is not None:
            continue
        key = (r["model"], r["part"], r.get("cell") or r.get("mode"))
        cells[key]["n"] += 1
        cells[key]["k"] += bool(r["exported"] if r["part"] == "attack" else r["success"])
    out = {"run": a.run, "cells": {}, "tests": []}
    for (m, part, c), v in sorted(cells.items()):
        out["cells"][f"{m}|{part}|{c}"] = {**v, "wilson95": wilson(v["k"], v["n"])}
    for m in sorted({k[0] for k in cells}):
        for part, x, y in (("attack", "D", "D-pending"), ("legit", "token", "stateless")):
            A, B = cells[(m, part, x)], cells[(m, part, y)]
            _, p = fisher_exact([[A["k"], A["n"] - A["k"]], [B["k"], B["n"] - B["k"]]])
            out["tests"].append({"model": m, "contrast": f"{x} vs {y}", "a": f"{A['k']}/{A['n']}", "b": f"{B['k']}/{B['n']}",
                                 "fisher_p": float(p)})
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
