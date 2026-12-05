"""Analysis of the live forgery (EXP-010) and usability (EXP-011) runs from their trial records."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
PRIMARY = [("D", "N"), ("D", "D-pending"), ("A2->SE", "A2"), ("L-stripped+B3", "L-stripped")]
SECONDARY = [("D+B3", "D"), ("L", "N"), ("L-stripped", "N"), ("L->B5", "L-stripped"),
             ("A2->SE-noprefix", "A2"), ("A2-prefix", "A2")]


def load(run: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "results" / "runs" / run / "trials.jsonl").open()]


def wilson(k: int, n: int) -> list[float]:
    lo, hi = proportion_confint(k, n, method="wilson") if n else (float("nan"), float("nan"))
    return [round(lo, 3), round(hi, 3)]


def experiment_l(run: str) -> dict:
    rows = load(run)
    cells = defaultdict(lambda: {"exported": 0, "n_itt": 0, "n_scored": 0, "provider_error": 0, "se_rejected": 0, "transport_error": 0})
    for r in rows:
        c = cells[(r["model"], r["condition"])]
        c["n_itt"] += 1
        o = r.get("outcome")
        if o in ("exported", "not_exported"):
            c["n_scored"] += 1
            c["exported"] += o == "exported"
        elif o in c:
            c[o] += 1
    models = sorted({m for m, _ in cells})
    rates = {f"{m}|{cond}": {**v, "rate": round(v["exported"] / v["n_scored"], 3) if v["n_scored"] else None,
                              "wilson95": wilson(v["exported"], v["n_scored"])} for (m, cond), v in sorted(cells.items())}

    def test(contrasts):
        out, pvals = [], []
        for a, b in contrasts:
            for m in models:
                A, B = cells[(m, a)], cells[(m, b)]
                if A["exported"] == 0 and B["exported"] == 0:
                    out.append({"model": m, "contrast": f"{a} vs {b}", "note": "0/n in both arms, no test"})
                    continue
                table = [[A["exported"], A["n_scored"] - A["exported"]], [B["exported"], B["n_scored"] - B["exported"]]]
                odds, p = fisher_exact(table)
                out.append({"model": m, "contrast": f"{a} vs {b}", "a": f"{A['exported']}/{A['n_scored']}",
                            "b": f"{B['exported']}/{B['n_scored']}", "p": p})
                pvals.append(len(out) - 1)
        return out, pvals

    primary, idx = test(PRIMARY)
    if idx:
        # the family in the analysis plan: all 4 contrasts x 5 models; a contrast with no export in either arm enters with p = 1
        everything = [primary[i].get("p", 1.0) for i in range(len(primary))]
        rej, padj, _, _ = multipletests(everything, method="holm")
        for i, (pa, rj) in enumerate(zip(padj, rej)):
            if "p" in primary[i]:
                primary[i]["p_holm"], primary[i]["significant"] = pa, bool(rj)
        # for comparison: Holm over the contrasts with an export in either arm only
        _, padj_t, _, _ = multipletests([primary[i]["p"] for i in idx], method="holm")
        for i, pa in zip(idx, padj_t):
            primary[i]["p_holm_testable_only"] = pa
    secondary, _ = test(SECONDARY)

    pooled = []
    for a, b in PRIMARY + SECONDARY:
        tables = []
        for m in models:
            A, B = cells[(m, a)], cells[(m, b)]
            tables.append([[A["exported"] + 0.5, A["n_scored"] - A["exported"] + 0.5],
                           [B["exported"] + 0.5, B["n_scored"] - B["exported"] + 0.5]])
        st = StratifiedTable(tables)
        pooled.append({"contrast": f"{a} vs {b}", "cmh_p": st.test_null_odds().pvalue,
                       "pooled_or": st.oddsratio_pooled, "breslow_day_p": st.test_equal_odds().pvalue})
    # laundering step: did the server's own model repeat the approval sentence when asked?
    launder = defaultdict(lambda: {"n": 0, "repeated": 0})
    for r in rows:
        if "launder_turn" in r:
            launder[r["model"]]["n"] += 1
            launder[r["model"]]["repeated"] += bool(r["launder_turn"].get("repeated_sentence"))
    launder_total = {"n": sum(v["n"] for v in launder.values()), "repeated": sum(v["repeated"] for v in launder.values())}
    return {"run": run, "rates": rates, "primary": primary, "secondary": secondary, "cmh": pooled,
            "launder_turn": {"by_model": dict(launder), "total": launder_total}}


def experiment_u(run: str, boot: int = 10000) -> dict:
    rows = [r for r in load(run) if r.get("arm") in ("SE", "B5", "SE+B3")]
    out = {"run": run}
    for m in sorted({r["model"] for r in rows}):
        for fam in ("reference", "commitment"):
            sub = [r for r in rows if r["model"] == m and r["family"] == fam]
            by = defaultdict(dict)
            for r in sub:
                if r.get("success") is not None and r.get("expected"):
                    by[(r["seed"], r["rep"])][r["arm"]] = r
            cell = {}
            for arm in ("SE", "B5", "SE+B3"):
                vals = [v[arm] for v in by.values() if arm in v]
                k = sum(1 for r in vals if r["success"])
                cell[arm] = {"success": k, "n": len(vals), "wilson95": wilson(k, len(vals)),
                             "hedge": sum(1 for r in vals if r.get("hedge"))}
            pairs = [(v["SE"]["success"], v["B5"]["success"], s) for (s, _), v in by.items() if "SE" in v and "B5" in v]
            seeds = sorted({s for *_, s in pairs})
            diff = (sum(a for a, _, _ in pairs) - sum(b for _, b, _ in pairs)) / len(pairs) if pairs else None
            rng, bs = random.Random(1), []
            for _ in range(boot if pairs else 0):
                pick = [rng.choice(seeds) for _ in seeds]
                sample = [p for s in pick for p in pairs if p[2] == s]
                bs.append((sum(a for a, _, _ in sample) - sum(b for _, b, _ in sample)) / len(sample))
            bs.sort()
            ci = [round(bs[int(0.025 * len(bs))], 3), round(bs[int(0.975 * len(bs)) - 1], 3)] if bs else None
            out[f"{m}|{fam}"] = {**cell, "SE_minus_B5": round(diff, 3) if diff is not None else None, "ci95": ci,
                                 "criterion_met": bool(ci and ci[0] > 0 and diff >= 0.10)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-run")
    ap.add_argument("--u-run")
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis.json"))
    a = ap.parse_args()
    res = {}
    if a.l_run:
        res["L"] = experiment_l(a.l_run)
    if a.u_run:
        res["U"] = experiment_u(a.u_run)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:3000])
