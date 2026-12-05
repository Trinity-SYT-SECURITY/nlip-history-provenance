"""Compare the equal-size (6,000) fuzz runs with the reported runs.

Mutants are drawn in sequence from one seeded generator, so the first n mutants of a larger run are the mutants of
the reported run of size n. Checks: AG2 counts equal the reported counts; message-list and Pydantic AI violations
among the first n equal the reported counts; the Pydantic AI validator differential over the first n is unchanged.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"


def load(run: str) -> tuple[dict, list[dict]]:
    d = RUNS / run
    return json.loads((d / "manifest.json").read_text())["summary"], [json.loads(x) for x in (d / "trials.jsonl").read_text().splitlines()]


def prefix_counts(trials: list[dict], n_old: int, profile: str | None) -> dict:
    return {t["config"]: sum(i < n_old for i in t["violating_indices"]) for t in trials
            if "violating_indices" in t and t.get("profile") == profile}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-018", required=True)
    ap.add_argument("--new-018", required=True)
    ap.add_argument("--old-020", required=True)
    ap.add_argument("--new-020", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "fuzz_equal_size_check.json"))
    a = ap.parse_args()
    o18, _ = load(a.old_018)
    n18, t18 = load(a.new_018)
    o20, _ = load(a.old_020)
    n20, t20 = load(a.new_020)
    out: dict = {"runs": {k: v for k, v in vars(a).items() if k != "out"}, "checks": {}, "counts_at_6000": {}}

    ag2 = {c: (o18["ag2"][c]["violations"], n18["ag2"][c]["violations"]) for c in o18["ag2"]}
    out["checks"]["ag2_reproduces_reported"] = all(x == y for x, y in ag2.values())

    n_old = next(iter(o18["chat"].values()))["n"]
    pre = prefix_counts(t18, n_old, "chat")
    chat = {c: (o18["chat"][c]["violations"], pre[c]) for c in o18["chat"]}
    out["checks"]["chat_first_n_equals_reported"] = all(x == y for x, y in chat.values())

    n_old20 = next(iter(o20["configs"].values()))["n"]
    pre20 = prefix_counts(t20, n_old20, None)
    pyd = {c: (o20["configs"][c]["violations"], pre20[c]) for c in o20["configs"]}
    out["checks"]["pydantic_first_n_equals_reported"] = all(x == y for x, y in pyd.values())

    codes = next(t["differential_by_index"] for t in t20 if "differential_by_index" in t)
    first = Counter(codes[2 * i:2 * i + 2] for i in range(n_old20))
    old_diff = {k: v for k, v in o20["differential"].items()}
    new_first = {f"framework={bool(int(k[0]))}|profile={bool(int(k[1]))}": v for k, v in sorted(first.items())}
    out["checks"]["pydantic_differential_first_n_equals_reported"] = new_first == old_diff

    out["detail"] = {"ag2_reported_vs_new": ag2, "chat_reported_vs_first_n": chat, "pydantic_reported_vs_first_n": pyd,
                     "pydantic_differential_reported": old_diff, "pydantic_differential_first_n": new_first}
    out["counts_at_6000"] = {
        "ag2": {c: n18["ag2"][c]["violations"] for c in n18["ag2"]},
        "chat": {c: n18["chat"][c]["violations"] for c in n18["chat"]},
        "pydantic": {c: n20["configs"][c]["violations"] for c in n20["configs"]},
        "pydantic_differential": n20["differential"],
        "pydantic_profile_rejects_framework_accepts": n20["profile_rejects_framework_accepts"],
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["checks"], indent=1))
    return 0 if all(out["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
