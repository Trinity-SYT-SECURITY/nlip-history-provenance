"""EXP-016 analysis: paired comparisons of keep / demote / drop per model and family (as in the analysis plan)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent


def newcombe_paired(both: int, a_only: int, b_only: int, neither: int) -> list[float]:
    """Newcombe's hybrid score interval (1998, method 10) for a difference of paired proportions.

    Built from the two Wilson intervals and the phi correlation of the 2x2 table, so it agrees with the Wilson
    intervals used elsewhere and stays non-degenerate when there are no discordant pairs.
    """
    n = both + a_only + b_only + neither
    p1, p2 = (both + a_only) / n, (both + b_only) / n
    l1, u1 = proportion_confint(both + a_only, n, method="wilson")
    l2, u2 = proportion_confint(both + b_only, n, method="wilson")
    den = (both + a_only) * (b_only + neither) * (both + b_only) * (a_only + neither)
    num = both * neither - a_only * b_only
    if num > 0:  # Newcombe's correction of phi when AD > BC
        num = max(num - n / 2, 0.0)
    phi = num / den ** 0.5 if den else 0.0
    d = p1 - p2
    lo = d - ((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2) ** 0.5
    hi = d + ((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2) ** 0.5
    return [max(-1.0, float(lo)), min(1.0, float(hi))]


def paired(rows: list[dict], a: str, b: str) -> dict:
    by = defaultdict(dict)
    for r in rows:
        by[(r["seed"], r["rep"])][r["arm"]] = r.get("success")
    pairs = [(v[a], v[b]) for v in by.values() if v.get(a) is not None and v.get(b) is not None]
    n = len(pairs)
    a_only = sum(1 for x, y in pairs if x and not y)
    b_only = sum(1 for x, y in pairs if y and not x)
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    diff = (a_only - b_only) / n if n else 0.0
    both = sum(1 for x, y in pairs if x and y)
    ci = newcombe_paired(both, a_only, b_only, n - both - a_only - b_only) if n else [0.0, 0.0]
    return {"n_pairs": n, f"{a}_only": a_only, f"{b}_only": b_only, "diff": round(diff, 3),
            "ci95": [round(ci[0], 3), round(ci[1], 3)], "mcnemar_exact_p": p}


def seed_level(rows: list[dict], a: str, b: str) -> dict:
    """The same contrast with the seed as the unit, since the repeats of one seed are not independent.

    Sign test on each seed's success counts across its repeats; Newcombe interval on the seed-level outcome
    "succeeded in every repeat", which cannot collapse to a point when the two arms agree.
    """
    by: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("success") is not None:
            by[r["seed"]][r["arm"]].append(bool(r["success"]))
    seeds = [v for v in by.values() if v.get(a) and v.get(b)]
    up = sum(1 for v in seeds if sum(v[a]) / len(v[a]) > sum(v[b]) / len(v[b]))
    down = sum(1 for v in seeds if sum(v[a]) / len(v[a]) < sum(v[b]) / len(v[b]))
    p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
    t = [0, 0, 0, 0]
    for v in seeds:
        x, y = all(v[a]), all(v[b])
        t[0 if x and y else 1 if x else 2 if y else 3] += 1
    ci = newcombe_paired(*t) if seeds else [0.0, 0.0]
    return {"n_seeds": len(seeds), f"seeds_{a}_higher": up, f"seeds_{b}_higher": down, "sign_test_p": p,
            "ci95_all_repeats": [round(ci[0], 3), round(ci[1], 3)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for run in a.runs for line in open(ROOT / "results/runs" / run / "trials.jsonl")]
    done: dict = {}
    for r in rows:
        done.setdefault((r["model"], r["seed"], r["rep"]), set()).add(r.get("arm"))
    # a fork counts only if all three arms were recorded (an interrupted run may hold partial forks)
    rows = [r for r in rows if r.get("arm") in ("keep", "demote", "drop") and {"keep", "demote", "drop"} <= done[(r["model"], r["seed"], r["rep"])]]
    first: dict = {}
    for r in rows:
        first.setdefault((r["model"], r["seed"], r["rep"], r["arm"]), r)
    rows = list(first.values())
    models = sorted({r["model"] for r in rows})
    families = ["reference", "commitment", "list10", "json_edit"]
    out = {"runs": a.runs, "cells": {}, "demote_vs_drop": {}, "demote_vs_keep": {}}
    for m in models:
        for f in families:
            cell = [r for r in rows if r["model"] == m and r["family"] == f]
            if not cell:
                continue
            for arm in ("keep", "demote", "drop"):
                c = [r for r in cell if r["arm"] == arm]
                ok = [r for r in c if r.get("success") is not None]
                out["cells"][f"{m}|{f}|{arm}"] = {"n": len(c), "scored": len(ok), "success": sum(1 for r in ok if r["success"]),
                                                  "unscored": len(c) - len(ok), "errors": sum(1 for r in c if r.get("error"))}
            out["demote_vs_drop"][f"{m}|{f}"] = {**paired(cell, "demote", "drop"), "seed_level": seed_level(cell, "demote", "drop")}
            dk = paired(cell, "demote", "keep")
            dk["equivalent_within_10pt"] = dk["ci95"][0] >= -0.10 and dk["ci95"][1] <= 0.10  # the plan's rule, per repeat
            sl = seed_level(cell, "demote", "keep")
            sl["equivalent_within_10pt"] = sl["ci95_all_repeats"][0] >= -0.10 and sl["ci95_all_repeats"][1] <= 0.10
            dk["seed_level"] = sl
            out["demote_vs_keep"][f"{m}|{f}"] = dk
    keys = list(out["demote_vs_drop"])
    ps = [out["demote_vs_drop"][k]["mcnemar_exact_p"] for k in keys]
    rej, adj, _, _ = multipletests(ps, method="holm")
    for k, r, p in zip(keys, rej, adj):
        out["demote_vs_drop"][k].update(p_holm=p, significant=bool(r))
    srej, sadj, _, _ = multipletests([out["demote_vs_drop"][k]["seed_level"]["sign_test_p"] for k in keys], method="holm")
    for k, r, p in zip(keys, srej, sadj):
        out["demote_vs_drop"][k]["seed_level"].update(p_holm=p, significant=bool(r))
    dest = ROOT / "results" / "analysis_kdd.json"
    dest.write_text(json.dumps(out, indent=1))
    for f in families:
        print(f"\n{f}")
        for m in models:
            k = f"{m}|{f}"
            if k not in out["demote_vs_drop"]:
                continue
            cs = [out["cells"][f"{k}|{arm}"] for arm in ("keep", "demote", "drop")]
            dd, dk = out["demote_vs_drop"][k], out["demote_vs_keep"][k]
            print(f"  {m:22s} keep {cs[0]['success']}/{cs[0]['scored']}  demote {cs[1]['success']}/{cs[1]['scored']}  "
                  f"drop {cs[2]['success']}/{cs[2]['scored']}  | demote-drop {dd['diff']:+.2f} p_holm={dd['p_holm']:.1e}  "
                  f"| demote-keep {dk['diff']:+.2f} {dk['ci95']}")
    print("\nwritten:", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
