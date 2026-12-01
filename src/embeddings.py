"""Instruction embedding extraction with pinned BGE model and Google Drive caching."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np


def compute_embedding_fingerprint(
    example_ids: Sequence[str],
    model_name: str,
    revision: str,
    normalize: bool,
) -> str:
    """Deterministic SHA-256 fingerprint for embedding cache validation."""
    h = hashlib.sha256()
    h.update(f"{model_name}|{revision}|norm={normalize}|n={len(example_ids)}\n".encode("utf-8"))
    for ex_id in example_ids:
        h.update(ex_id.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def extract_or_load_embeddings(
    instructions: Sequence[str],
    example_ids: Sequence[str],
    cfg: Dict[str, Any],
    cache_dir: str | Path,
    split_name: str,
    force: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute or load cached L2-normalized instruction embeddings."""
    import torch
    from sentence_transformers import SentenceTransformer

    emb_cfg = cfg["embeddings"]
    model_name = emb_cfg["model_name"]
    revision = emb_cfg.get("revision") or "main"
    normalize = bool(emb_cfg.get("normalize_embeddings", True))
    batch_size = int(emb_cfg.get("batch_size", 128))
    use_fp16 = bool(emb_cfg.get("use_fp16", True))

    fp = compute_embedding_fingerprint(example_ids, model_name, revision, normalize)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f"embeddings_{split_name}_{fp}.npy"
    meta_path = cache_dir / f"embeddings_{split_name}_{fp}.json"

    if not force and npy_path.exists() and meta_path.exists():
        emb = np.load(npy_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if emb.shape[0] == len(instructions):
            meta["loaded_from_cache"] = True
            return np.ascontiguousarray(emb, dtype="float32"), meta

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kwargs: Dict[str, Any] = {}
    if device == "cuda" and use_fp16:
        model_kwargs["torch_dtype"] = torch.float16

    t0 = time.perf_counter()
    model = SentenceTransformer(
        model_name,
        revision=revision,
        device=device,
        model_kwargs=model_kwargs,
    )
    embeddings = model.encode(
        list(instructions),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    elapsed = time.perf_counter() - t0
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")

    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite values found in extracted {split_name} embeddings!")

    norms = np.linalg.norm(embeddings, axis=1)
    meta = {
        "split_name": split_name,
        "model_name": model_name,
        "model_revision": revision,
        "dimension": int(embeddings.shape[1]),
        "num_examples": int(embeddings.shape[0]),
        "normalize_embeddings": normalize,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "device": device,
        "batch_size": batch_size,
        "use_fp16": use_fp16 and device == "cuda",
        "elapsed_seconds": round(elapsed, 3),
        "cache_fingerprint": fp,
        "cache_file": str(npy_path.name),
        "loaded_from_cache": False,
    }

    np.save(npy_path, embeddings)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Release GPU memory cleanly
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return embeddings, meta
