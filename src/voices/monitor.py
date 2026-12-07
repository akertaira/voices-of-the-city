"""Drift check of logged API traffic against the reference stored with the model.

Usage:
    VOICES_PREDICTION_LOG=predictions.jsonl uvicorn voices.api.main:app ...   # API logs each prediction
    python -m voices.monitor --log predictions.jsonl                         # weekly batch check

Exit code 0 = ok, 1 = warn, 2 = alert, so the check can gate a scheduled job.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .api.service import resolve_model_dir
from .config import MODELS
from .drift import PSI_ALERT, DriftMonitor

MIN_RELIABLE_WINDOW = 1000


def load_monitor(model_dir: Path) -> DriftMonitor:
    ref = np.load(model_dir / "monitor_reference.npz")
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return DriftMonitor(ref["confidence"], ref["topic"], ref["language"], ref["pcs"], meta["topics"], meta["languages"])


def apply_calibrated_thresholds(report: dict, path: Path) -> None:
    """Replace the generic 0.10/0.25 PSI rule by per-signal thresholds calibrated on quiet weeks (notebook 04).

    A signal "warns" above its own 99th percentile on no-drift windows; "alert" still needs PSI >= 0.25. The KS test
    stays in the report but does not raise the level: on windows of 1,000 it rejects in about half of quiet weeks.
    """
    if not path.exists():
        return
    thresholds = json.loads(path.read_text(encoding="utf-8"))["q99"]
    exceeded = [k for k, t in thresholds.items() if report[k] > t]
    worst = max(report[k] for k in thresholds)
    report["calibrated_thresholds"] = thresholds
    report["signals_above_threshold"] = exceeded
    report["level"] = "alert" if worst >= PSI_ALERT else "warn" if exceeded else "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="JSONL prediction log written by the API")
    ap.add_argument("--model-version", default=None, help="defaults to the registry's production version")
    args = ap.parse_args(argv)

    model_dir = resolve_model_dir(MODELS, args.model_version)
    records = [json.loads(line) for line in Path(args.log).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) < 100:
        print(json.dumps({"level": "insufficient_data", "n": len(records)}))
        return 0
    mon = load_monitor(model_dir)
    pcs = np.array([r["pcs"] for r in records], dtype=float)
    report = mon.check(
        np.array([r["confidence"] for r in records]),
        np.array([r["topic"] for r in records]),
        np.array([r["language"] for r in records]),
        pcs,
    )
    report["n"] = len(records)
    apply_calibrated_thresholds(report, model_dir / "alarm_thresholds.json")
    if len(records) < MIN_RELIABLE_WINDOW:
        # notebook 04: with ~300 messages, sampling noise alone pushes PSI past 0.10 in many quiet weeks
        report["note"] = f"fewer than {MIN_RELIABLE_WINDOW} predictions: PSI levels are noisy, read 'warn' with care"
    report["model_version"] = model_dir.name
    print(json.dumps(report, indent=2))
    return {"ok": 0, "warn": 1, "alert": 2}[report["level"]]


if __name__ == "__main__":
    sys.exit(main())
