"""MLflow helpers: one experiment, one run per stage, local SQLite backend.

mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse runs at http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

from .config import MLFLOW_EXPERIMENT, ROOT

TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (ROOT / "mlartifacts").as_uri()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, bool):
            out[key] = int(v)
        elif isinstance(v, int | float):
            out[key] = v
    return out


def _experiment_id():
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if exp is None:
        return mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    return exp.experiment_id


@contextmanager
def stage_run(name: str, params: dict | None = None):
    """Open an MLflow run; yields the mlflow module so callers can log metrics/artifacts."""
    import mlflow

    exp_id = _experiment_id()
    with mlflow.start_run(experiment_id=exp_id, run_name=name):
        mlflow.set_tag("stage", name)
        if params:
            mlflow.log_params(
                {k: (json.dumps(v) if isinstance(v, list | dict | tuple) else v) for k, v in params.items()}
            )
        yield mlflow


def log_metrics_dict(mlflow, metrics: dict) -> None:
    # MLflow accepts only ASCII letters, digits and _-. / in metric names ("control: copies" -> "control__copies")
    flat = {re.sub(r"[^0-9A-Za-z_.\- ]", "_", k): float(v) for k, v in _flatten(metrics).items()}
    if flat:
        mlflow.log_metrics(flat)


def log_files(mlflow, paths, artifact_path: str | None = None) -> None:
    for p in paths:
        if Path(p).exists():
            mlflow.log_artifact(str(p), artifact_path=artifact_path)
