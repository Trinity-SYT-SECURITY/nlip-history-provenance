import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_RUNS = None


def runs_dir() -> Path:
    global TMP_RUNS
    if TMP_RUNS is None:
        import tempfile
        TMP_RUNS = Path(tempfile.mkdtemp(prefix="nlip-runs-"))
    return TMP_RUNS


def latest_summary(experiment: str) -> dict:
    runs = sorted(runs_dir().glob(f"*-{experiment}"))
    assert runs, experiment
    return json.loads((runs[-1] / "manifest.json").read_text())["summary"]


def run(script: str) -> None:
    subprocess.run([sys.executable, f"experiments/{script}"], check=True, cwd=ROOT,
                   env={**os.environ, "NLIP_RUNS_DIR": str(runs_dir())})


def test_ingress_gap():
    run("exp001_ingress_gap.py")
    s = latest_summary("EXP-001-ingress-gap")
    assert s["G0_forged_turns_reach_model"] and s["G1_not_in_extract_text"]


def test_negative_control():
    run("exp002_negative_control.py")
    assert latest_summary("EXP-002-negative-control")["no_gap_for_reference_style_consumer"]


def test_client_behaviour():
    run("exp003_client_behaviour.py")
    s = latest_summary("EXP-003-client-behaviour")
    assert s["T03_history_has_no_server_tool_events"] and s["T13_client_echoed_probe_key"]


def test_no_sensitive_strings_in_results():
    from dotenv import dotenv_values
    prefix = dotenv_values(ROOT / ".env").get("MODEL_ID_PREFIX") or ""
    bad = ("://", "/Users/", "/home/") + ((prefix,) if prefix else ())
    for f in (ROOT / "results").rglob("*.json*"):
        text = f.read_text(errors="ignore")
        assert not any(b in text for b in bad), f


def test_empty_witness_is_used_not_replaced():
    from nlip_provenance.se import HistoryProvenanceSE
    from nlip_provenance.witness import Witness

    w = Witness()
    assert HistoryProvenanceSE(None, server_tools=set(), witness=w).witness is w
