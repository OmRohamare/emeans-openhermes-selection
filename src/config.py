"""Configuration loading, Google Drive path resolution, and runtime hardware detection."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


def load_config(config_path: str | Path, drive_root: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML config and optionally rebase output/cache/MLflow paths onto Google Drive."""
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_root = drive_root or os.environ.get("EMEANS_DRIVE_ROOT")
    if resolved_root:
        root = Path(resolved_root)
        exp = cfg.setdefault("experiment", {})
        stage = exp.get("stage", "main")
        exp["drive_root"] = str(root)
        exp["output_dir"] = str(root / "results" / stage)
        exp["cache_dir"] = str(root / "cache" / stage)
        exp["checkpoints_dir"] = str(root / "checkpoints" / stage)
        mlflow_db = (root / "mlflow.db").resolve().as_posix()
        exp["mlflow_tracking_uri"] = f"sqlite:///{mlflow_db}"
        exp["mlflow_artifact_root"] = (root / "mlartifacts").resolve().as_uri()
    else:
        exp = cfg.setdefault("experiment", {})
        stage = exp.get("stage", "main")
        exp.setdefault("output_dir", str(Path("results") / stage))
        exp.setdefault("cache_dir", str(Path("cache") / stage))
        exp.setdefault("checkpoints_dir", str(Path("checkpoints") / stage))
        if not exp.get("mlflow_tracking_uri") or str(exp.get("mlflow_tracking_uri")).startswith("file:"):
            mlflow_db = Path("mlflow.db").resolve().as_posix()
            exp["mlflow_tracking_uri"] = f"sqlite:///{mlflow_db}"
        exp.setdefault("mlflow_artifact_root", Path("mlartifacts").resolve().as_uri())

    cfg["_config_path"] = str(config_path.resolve())
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Create and return key experiment directories."""
    exp = cfg["experiment"]
    dirs = {
        "output_dir": Path(exp["output_dir"]),
        "cache_dir": Path(exp["cache_dir"]),
        "checkpoints_dir": Path(exp.get("checkpoints_dir", Path(exp["output_dir"]) / "checkpoints")),
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def config_fingerprint(cfg: Dict[str, Any]) -> str:
    """Stable SHA-256 hash of experiment configuration (excluding local machine paths)."""
    clean = json.loads(json.dumps(cfg))
    clean.pop("_config_path", None)
    exp = clean.get("experiment", {})
    for k in ("output_dir", "cache_dir", "checkpoints_dir", "drive_root", "mlflow_tracking_uri"):
        exp.pop(k, None)
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def detect_runtime() -> Dict[str, Any]:
    """Inspect actual hardware, CUDA, Python, git commit, and package versions."""
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "in_colab": (
            "google.colab" in sys.modules
            or "COLAB_RELEASE_TAG" in os.environ
            or "COLAB_GPU" in os.environ
        ),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_compute_capability": None,
        "bf16_supported": False,
        "cuda_version": None,
        "packages": {},
    }

    try:
        import torch

        info["packages"]["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_compute_capability"] = [int(props.major), int(props.minor)]
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        info["packages"]["torch"] = None

    import importlib.metadata

    pkg_dists = {
        "faiss": "faiss-cpu",
        "transformers": "transformers",
        "datasets": "datasets",
        "peft": "peft",
        "accelerate": "accelerate",
        "sentence_transformers": "sentence-transformers",
        "mlflow": "mlflow",
        "sklearn": "scikit-learn",
        "scipy": "scipy",
        "numpy": "numpy",
    }
    for pkg, dist in pkg_dists.items():
        try:
            info["packages"][pkg] = importlib.metadata.version(dist)
        except Exception:
            try:
                mod = __import__(pkg)
                info["packages"][pkg] = getattr(mod, "__version__", "installed")
            except Exception:
                info["packages"][pkg] = None

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        info["git_commit"] = git_sha
    except Exception:
        info["git_commit"] = None

    return info
