"""Run manifests: every result file can be traced to when, how and with what it was produced."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("NLIP_RUNS_DIR") or ROOT / "results" / "runs")
TRACKED = ("src", "harness", "experiments", "conformance", "scripts", "analysis")
PACKAGES = ("ag2", "nlip-sdk", "nlip-server", "httpx", "openai")


def _rel(arg: str) -> str:
    p = Path(arg)
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return p.name
    return arg


def _tree_digest() -> dict[str, str]:
    out = {}
    for top in TRACKED:
        for p in sorted((ROOT / top).rglob("*.py")):
            out[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _host() -> dict[str, object]:
    cpu = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
        except OSError:
            pass
    return {"os": platform.platform(), "machine": platform.machine(), "cpu": cpu, "cpus": os.cpu_count()}


def _versions() -> dict[str, str]:
    v = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            v[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            v[name] = "missing"
    try:
        url = json.loads(metadata.distribution("ag2").read_text("direct_url.json") or "{}")
        v["ag2_commit"] = url.get("vcs_info", {}).get("commit_id", "unknown")
    except Exception:
        v["ag2_commit"] = "unknown"
    return v


class Run:
    def __init__(self, experiment: str, mode: str, models: dict[str, str] | None = None, params: dict | None = None):
        started = datetime.now(timezone.utc)
        self.id = f"{started:%Y%m%dT%H%M%SZ}-{experiment}"
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.manifest = {
            "run_id": self.id,
            "experiment": experiment,
            "mode": mode,
            "started_utc": started.isoformat(),
            "command": [_rel(a) for a in sys.argv],
            "versions": _versions(),
            "host": _host(),
            "models": models or {},
            "params": params or {},
            "code_sha256": _tree_digest(),
        }
        self._trials = (self.dir / "trials.jsonl").open("w")

    def log(self, record: dict) -> None:
        record = {"run_id": self.id, **record}
        self._trials.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._trials.flush()

    def finish(self, summary: dict) -> Path:
        self._trials.close()
        self.manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.manifest["summary"] = summary
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2, default=str))
        return path
