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
from .drift import DriftMonitor


def load_monitor(model_dir: Path) -> DriftMonitor:
    ref = np.load(model_dir / "monitor_reference.npz")
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return DriftMonitor(ref["confidence"], ref["topic"], ref["language"], ref["pcs"], meta["topics"], meta["languages"])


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
    report["model_version"] = model_dir.name
    print(json.dumps(report, indent=2))
    return {"ok": 0, "warn": 1, "alert": 2}[report["level"]]


if __name__ == "__main__":
    sys.exit(main())
