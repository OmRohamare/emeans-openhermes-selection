"""Persistent MLflow tracking helpers tailored for Google Colab + Google Drive."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, str]:
    """Flatten nested config dicts into MLflow-safe string parameters (<=500 chars)."""
    out: Dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        elif isinstance(v, (list, tuple)):
            val = json.dumps(v)
            out[key] = val[:490]
        else:
            out[key] = str(v)[:490]
    return out


def setup_mlflow(cfg: Dict[str, Any]) -> str:
    """Configure MLflow SQLite tracking URI (Drive-backed in Colab) and experiment name."""
    import mlflow
    from mlflow.tracking import MlflowClient

    exp_cfg = cfg["experiment"]
    uri = exp_cfg.get("mlflow_tracking_uri")
    if not uri:
        uri = f"sqlite:///{Path('mlflow.db').resolve().as_posix()}"
    elif uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    mlflow.set_tracking_uri(uri)
    exp_name = exp_cfg.get("mlflow_experiment_name", "emeans-openhermes-selection")
    artifact_root = exp_cfg.get("mlflow_artifact_root")

    client = MlflowClient(tracking_uri=uri)
    existing = client.get_experiment_by_name(exp_name)
    if existing is None:
        client.create_experiment(name=exp_name, artifact_location=artifact_root)
    mlflow.set_experiment(exp_name)
    return uri


@contextmanager
def start_tracked_run(
    cfg: Dict[str, Any],
    run_name: str,
    params: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, str]] = None,
) -> Iterator[Any]:
    """Context manager for an MLflow run with flattened parameters and safe cleanup."""
    import mlflow

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags({str(k): str(v) for k, v in tags.items()})
        if params:
            flat = _flatten_dict(params)
            # Log in batches of 90 to respect MLflow limits
            items = list(flat.items())
            for i in range(0, len(items), 90):
                mlflow.log_params(dict(items[i : i + 90]))
        yield run


def log_metrics_safe(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    """Log numeric metrics cleanly, ignoring None/NaN."""
    import math
    import mlflow

    clean: Dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean[str(k)] = float(v)
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_artifact_if_exists(path: str | Path, artifact_path: Optional[str] = None) -> None:
    """Log file or directory artifact to active MLflow run if present."""
    import mlflow

    p = Path(path)
    if p.exists():
        if p.is_dir():
            mlflow.log_artifacts(str(p), artifact_path=artifact_path)
        else:
            mlflow.log_artifact(str(p), artifact_path=artifact_path)


def verify_mlflow_recovery(cfg: Dict[str, Any], temp_artifact_dir: str | Path) -> Dict[str, Any]:
    """Stage 1 smoke test: log a test run & artifact, then read them back via MlflowClient."""
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = setup_mlflow(cfg)
    artifact_file = Path(temp_artifact_dir) / "mlflow_smoke_artifact.json"
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"smoke_test": True, "tracking_uri": uri}
    artifact_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with start_tracked_run(
        cfg,
        run_name="stage1_mlflow_recovery_check",
        params={"stage": "stage1_smoke", "check": "recovery"},
        tags={"run_type": "smoke_test"},
    ) as run:
        run_id = run.info.run_id
        log_metrics_safe({"smoke_metric": 1.2345})
        log_artifact_if_exists(artifact_file)

    client = MlflowClient(tracking_uri=uri)
    fetched = client.get_run(run_id)
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    recovered_ok = (
        fetched.data.metrics.get("smoke_metric") == 1.2345
        and fetched.data.params.get("stage") == "stage1_smoke"
        and "mlflow_smoke_artifact.json" in artifacts
    )
    if not recovered_ok:
        raise RuntimeError(f"MLflow recovery check failed! fetched={fetched}, artifacts={artifacts}")

    return {
        "tracking_uri": uri,
        "run_id": run_id,
        "recovered_ok": True,
        "artifacts": artifacts,
    }
