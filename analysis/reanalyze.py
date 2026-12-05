"""Rebuild the LLM-run statistics from your own runs, without calling a model.

For each analysis it picks the latest run directory of the matching experiment
(name after the timestamp) and skips analyses whose runs are missing.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.provenance import RUNS  # noqa: E402

# (script, [(flag, experiment names in order of preference, required)])
STEPS = [
    ("analyze_live.py", [("--l-run", ["EXP-010-live-forgery-main", "EXP-010-live-forgery"], True),
                         ("--u-run", ["EXP-011-usability"], False)]),
    ("analyze_extension.py", [("--runs", ["EXP-010-live-forgery-extension"], True)]),
    ("analyze_kdd.py", [("--runs", ["EXP-016-keep-demote-drop"], True),
                        ("--runs", ["EXP-016-keep-demote-drop-completion"], False)]),
    ("analyze_token_arm.py", [("--run", ["EXP-016-keep-demote-drop-token-arm"], True)]),
    ("analyze_pydantic_live.py", [("--run", ["EXP-023-pydantic-live"], True)]),
    ("analyze_exp024.py", [("--main", ["EXP-024-client-tool-quoting"], True),
                           ("--prefix", ["EXP-024-client-tool-quoting-prefix"], True)]),
    ("analyze_r2_released.py", [("--run", ["EXP-010-live-forgery-r2-released"], True)]),
]


def latest(names: list[str]) -> Path | None:
    if not RUNS.is_dir():
        return None
    for name in names:
        hits = sorted(d for d in RUNS.iterdir()
                      if d.is_dir() and d.name.split("-", 1)[-1] == name and (d / "trials.jsonl").exists())
        if hits:
            return hits[-1]
    return None


def main() -> int:
    ran = 0
    for script, args in STEPS:
        cmd, missing = [sys.executable, str(ROOT / "analysis" / script)], []
        for flag, names, required in args:
            run = latest(names)
            if run is None:
                if required:
                    missing.append(names[0])
                continue
            # the analysis scripts look in results/runs; pass a full path only for NLIP_RUNS_DIR
            ref = run.name if run.parent == ROOT / "results" / "runs" else str(run)
            cmd += [ref] if flag in cmd else [flag, ref]
        if missing:
            print(f"skip {script}: no run of {', '.join(missing)} in {RUNS}")
            continue
        print("run", script, " ".join(Path(c).name for c in cmd[2:]))
        subprocess.run(cmd, check=True)
        ran += 1
    if not ran:
        print("No LLM runs found. Run the live experiments first (see README), then rerun this.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
