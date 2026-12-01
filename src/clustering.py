"""Official Meta FAIR e-means clustering wrapper, stability check, and Lloyd appendix sanity check."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _import_official_emeans():
    """Import official faiss.contrib.e_means; never silently substitute Lloyd k-means."""
    try:
        import faiss
        from faiss.contrib.e_means import Emeans, NumpyEmeans, QuantizedEmeans
    except Exception as exc:
        raise ImportError(
            "Official Meta FAIR e-means (`faiss.contrib.e_means`) could not be imported. "
            "Install `faiss-cpu==1.16.0` (or newer). Refusing to silently fall back to k-means."
        ) from exc
    return faiss, Emeans, NumpyEmeans, QuantizedEmeans


def run_official_emeans(
    embeddings: np.ndarray,
    k: int,
    seed: int = 1234,
    nepochs: float = 5,
    spherical: bool = True,
    batch_law: str = "auto",
    assignment_backend: str = "auto",
    prefer_gpu: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run official Meta FAIR e-means and compute exact final-centroid assignments via `em.assign(x)`.

    Because `em.train(x)` returns moving last-pass training labels that may differ from exact
    nearest final centroids, this function ALWAYS calls `em.assign(x)` after training and
    returns BOTH `train_assignments` and `final_assignments` distinctly.
    """
    import torch

    faiss, Emeans, NumpyEmeans, QuantizedEmeans = _import_official_emeans()

    x = np.ascontiguousarray(embeddings, dtype="float32")
    if not np.isfinite(x).all():
        raise ValueError("Input embeddings contain NaN or Inf.")
    if spherical:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-12)
        x = np.ascontiguousarray(x, dtype="float32")

    n, d = x.shape
    if k <= 0 or k > n:
        raise ValueError(f"Invalid cluster count k={k} for n={n} vectors.")

    use_gpu = bool(prefer_gpu and torch.cuda.is_available())
    cc = torch.cuda.get_device_capability(0) if use_gpu else None

    t0 = time.perf_counter()
    em = None
    emeans_class_used = None
    backend_notes: List[str] = []

    if use_gpu:
        xg = torch.from_numpy(x).cuda()
        # Official e-means on CUDA:
        # - On SM80+ (A100, H100, L4, RTX 30/40/PRO 6000, RTX 2050), Emeans works with CuTe/Triton/native.
        # - On older GPUs (V100/T4, cc < 8.0), Emeans default BF16 is unsupported; use QuantizedEmeans(quantizer=None).
        # - On Windows where Triton is absent, Emeans(assignment_backend="auto") may fail; fall back to
        #   official Emeans(..., assignment_backend="native") on GPU, or official NumpyEmeans on CPU.
        try:
            if cc is not None and cc >= (8, 0):
                try:
                    em = Emeans(
                        d,
                        k,
                        nepochs=nepochs,
                        batch_law=batch_law,
                        seed=seed,
                        verbose=verbose,
                        spherical=spherical,
                        assignment_backend=assignment_backend,
                    )
                    centroids_t, train_labels_t = em.train(xg)
                    emeans_class_used = "faiss.contrib.e_means.Emeans"
                except Exception as gpu_err:
                    backend_notes.append(f"Emeans({assignment_backend}) on CUDA failed: {gpu_err}")
                    if assignment_backend == "auto":
                        em = QuantizedEmeans(
                            d,
                            k,
                            quantizer=None,
                            nepochs=nepochs,
                            batch_law=batch_law,
                            seed=seed,
                            verbose=verbose,
                            spherical=spherical,
                            assignment_backend="native",
                        )
                        centroids_t, train_labels_t = em.train(xg)
                        emeans_class_used = "faiss.contrib.e_means.QuantizedEmeans(quantizer=None,native)"
                    else:
                        raise
            else:
                em = QuantizedEmeans(
                    d,
                    k,
                    quantizer=None,
                    nepochs=nepochs,
                    batch_law=batch_law,
                    seed=seed,
                    verbose=verbose,
                    spherical=spherical,
                    assignment_backend="native",
                )
                centroids_t, train_labels_t = em.train(xg)
                emeans_class_used = "faiss.contrib.e_means.QuantizedEmeans(quantizer=None,native)"

            train_time = time.perf_counter() - t0
            t_assign = time.perf_counter()
            scores_t, final_labels_t = em.assign(xg)
            assign_time = time.perf_counter() - t_assign

            centroids = centroids_t.detach().cpu().numpy().astype("float32")
            train_assignments = train_labels_t.detach().cpu().numpy().astype("int64")
            final_scores = scores_t.detach().cpu().numpy().astype("float32")
            final_assignments = final_labels_t.detach().cpu().numpy().astype("int64")
            del xg
            torch.cuda.empty_cache()
        except Exception as exc:
            backend_notes.append(f"GPU e-means failed ({exc}); running official NumpyEmeans on CPU.")
            em = None

    if em is None:
        t0 = time.perf_counter()
        em = NumpyEmeans(
            d,
            k,
            nepochs=nepochs,
            batch_law=batch_law,
            seed=seed,
            verbose=verbose,
            spherical=spherical,
        )
        centroids, train_assignments = em.train(x)
        train_time = time.perf_counter() - t0
        t_assign = time.perf_counter()
        final_scores, final_assignments = em.assign(x)
        assign_time = time.perf_counter() - t_assign
        centroids = np.asarray(centroids, dtype="float32")
        train_assignments = np.asarray(train_assignments, dtype="int64")
        final_scores = np.asarray(final_scores, dtype="float32")
        final_assignments = np.asarray(final_assignments, dtype="int64")
        emeans_class_used = "faiss.contrib.e_means.NumpyEmeans"

    # Compute standardized non-negative centroid distance:
    # - spherical=True: final_scores is cosine similarity in [-1, 1] -> cosine_distance = 1 - sim, sq_chord = 2 - 2*sim
    # - spherical=False: final_scores is squared L2 distance
    if spherical:
        cosine_sim = np.clip(final_scores, -1.0, 1.0)
        centroid_distances = np.maximum(0.0, 1.0 - cosine_sim).astype("float32")
        final_objective = float(np.sum(2.0 - 2.0 * cosine_sim, dtype="float64"))
    else:
        centroid_distances = np.maximum(0.0, final_scores).astype("float32")
        final_objective = float(np.sum(centroid_distances, dtype="float64"))

    counts = np.bincount(final_assignments, minlength=k)
    empty_clusters = int((counts == 0).sum())
    nonempty_counts = counts[counts > 0]
    agreement_rate = float((train_assignments == final_assignments).mean())

    recipe_clean = {}
    if getattr(em, "recipe", None):
        for rk, rv in em.recipe.items():
            if isinstance(rv, (int, float, str, bool)) or rv is None:
                recipe_clean[rk] = rv
            elif isinstance(rv, (list, tuple)):
                recipe_clean[rk] = list(rv)
            else:
                recipe_clean[rk] = str(rv)

    stats = {
        "implementation": emeans_class_used,
        "faiss_version": str(faiss.__version__),
        "is_official_emeans": True,
        "n": int(n),
        "d": int(d),
        "k": int(k),
        "nepochs": float(nepochs),
        "spherical": bool(spherical),
        "seed": int(seed),
        "train_time_seconds": round(train_time, 4),
        "assign_time_seconds": round(assign_time, 4),
        "total_time_seconds": round(train_time + assign_time, 4),
        "n_splits_revived": int(getattr(em, "n_splits", 0)),
        "train_vs_final_assignment_agreement": round(agreement_rate, 6),
        "train_vs_final_assignment_changed": int((train_assignments != final_assignments).sum()),
        "final_objective": final_objective,
        "mean_final_loss": final_objective / max(1, n),
        "empty_clusters": empty_clusters,
        "nonempty_clusters": int(k - empty_clusters),
        "cluster_size_min_nonempty": int(nonempty_counts.min()) if len(nonempty_counts) else 0,
        "cluster_size_median": float(np.median(counts)),
        "cluster_size_mean": float(np.mean(counts)),
        "cluster_size_max": int(counts.max()),
        "cluster_size_std": float(np.std(counts)),
        "centroid_distance_metric": "cosine_distance" if spherical else "squared_l2",
        "centroid_distance_quantiles": {
            "p10": float(np.quantile(centroid_distances, 0.10)),
            "p50": float(np.quantile(centroid_distances, 0.50)),
            "p90": float(np.quantile(centroid_distances, 0.90)),
            "p99": float(np.quantile(centroid_distances, 0.99)),
        },
        "recipe": recipe_clean,
        "backend_notes": backend_notes,
        "nondeterminism_note": (
            "CUDA segmented-reduction / index_add_ can exhibit minor floating-point nondeterminism across runs; "
            "NumpyEmeans on CPU is deterministic for fixed thread count and seed."
        ),
    }

    return {
        "centroids": centroids,
        "train_assignments": train_assignments,
        "final_assignments": final_assignments,
        "final_scores": final_scores,
        "centroid_distances": centroid_distances,
        "cluster_counts": counts,
        "stats": stats,
    }


def run_clustering_stability_check(
    embeddings: np.ndarray,
    k: int,
    seeds: Sequence[int],
    nepochs: float = 5,
    spherical: bool = True,
    batch_law: str = "auto",
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Re-run official e-means across multiple clustering seeds and report pairwise ARI.

    No fine-tuning is performed on these stability seeds; this quantifies clustering
    variance isolated from training seed variance.
    """
    runs = {}
    for s in seeds:
        res = run_official_emeans(
            embeddings,
            k=k,
            seed=int(s),
            nepochs=nepochs,
            spherical=spherical,
            batch_law=batch_law,
            prefer_gpu=prefer_gpu,
        )
        runs[int(s)] = {
            "final_assignments": res["final_assignments"],
            "mean_final_loss": res["stats"]["mean_final_loss"],
            "empty_clusters": res["stats"]["empty_clusters"],
            "total_time_seconds": res["stats"]["total_time_seconds"],
        }

    seed_list = [int(s) for s in seeds]
    pairwise_ari: Dict[str, float] = {}
    ari_values: List[float] = []
    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            s1, s2 = seed_list[i], seed_list[j]
            ari = float(adjusted_rand_score(runs[s1]["final_assignments"], runs[s2]["final_assignments"]))
            pairwise_ari[f"seed_{s1}_vs_seed_{s2}"] = round(ari, 6)
            ari_values.append(ari)

    return {
        "seeds": seed_list,
        "k": int(k),
        "pairwise_ari": pairwise_ari,
        "mean_pairwise_ari": round(float(np.mean(ari_values)), 6) if ari_values else None,
        "min_pairwise_ari": round(float(np.min(ari_values)), 6) if ari_values else None,
        "max_pairwise_ari": round(float(np.max(ari_values)), 6) if ari_values else None,
        "per_seed_summary": {
            str(s): {
                "mean_final_loss": round(runs[s]["mean_final_loss"], 6),
                "empty_clusters": runs[s]["empty_clusters"],
                "total_time_seconds": runs[s]["total_time_seconds"],
            }
            for s in seed_list
        },
    }


def evaluate_cluster_source_alignment(
    final_assignments: np.ndarray,
    labels: Sequence[str],
    label_name: str = "source",
) -> Dict[str, Any]:
    """Quantify whether clusters recover metadata structure (NMI, ARI, purity)."""
    labels_arr = np.asarray(list(labels))
    n = len(labels_arr)
    if n == 0:
        return {"label_name": label_name, "n": 0, "nmi": None, "ari": None, "purity": None}

    nmi = float(normalized_mutual_info_score(labels_arr, final_assignments))
    ari = float(adjusted_rand_score(labels_arr, final_assignments))

    # Cluster purity: (1/N) * sum_c max_s |cluster_c intersect label_s|
    by_cluster: Dict[int, Counter] = {}
    for cid, lab in zip(final_assignments.tolist(), labels_arr.tolist()):
        by_cluster.setdefault(int(cid), Counter())[lab] += 1
    purity = sum(cnt.most_common(1)[0][1] for cnt in by_cluster.values()) / float(n)

    unknown_frac = float(np.mean(labels_arr == "unknown"))
    return {
        "label_name": label_name,
        "n": int(n),
        "num_unique_labels": int(len(set(labels_arr.tolist()))),
        "unknown_label_fraction": round(unknown_frac, 6),
        "nmi": round(nmi, 6),
        "ari": round(ari, 6),
        "purity": round(purity, 6),
    }


def run_lloyd_appendix_sanity_check(
    embeddings: np.ndarray,
    k: int,
    seed: int = 1234,
    sample_size: int = 10000,
    emeans_nepochs: float = 5,
    lloyd_niter: int = 25,
    spherical: bool = True,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Small appendix sanity check comparing official e-means vs faiss.Kmeans (Lloyd) on a fixed sample.

    Explicitly NOT a general clustering benchmark; verifies reasonable loss & runtime only.
    """
    import faiss

    x = np.ascontiguousarray(embeddings, dtype="float32")
    rng = np.random.default_rng(seed)
    n = len(x)
    if sample_size < n:
        idx = rng.choice(n, size=sample_size, replace=False)
        xs = np.ascontiguousarray(x[idx], dtype="float32")
    else:
        xs = x
    if spherical:
        xs = xs / np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-12)
        xs = np.ascontiguousarray(xs, dtype="float32")

    em_res = run_official_emeans(
        xs,
        k=k,
        seed=seed,
        nepochs=emeans_nepochs,
        spherical=spherical,
        prefer_gpu=prefer_gpu,
    )

    t0 = time.perf_counter()
    km = faiss.Kmeans(
        d=xs.shape[1],
        k=k,
        niter=lloyd_niter,
        spherical=spherical,
        seed=seed,
        verbose=False,
        max_points_per_centroid=max(10000, len(xs)),
    )
    km.train(xs)
    lloyd_train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores_l, labels_l = km.index.search(xs, 1)
    lloyd_assign_time = time.perf_counter() - t1
    scores_l = scores_l[:, 0]
    labels_l = labels_l[:, 0]

    if spherical:
        lloyd_obj = float(np.sum(2.0 - 2.0 * np.clip(scores_l, -1.0, 1.0), dtype="float64"))
    else:
        lloyd_obj = float(np.sum(np.maximum(0.0, scores_l), dtype="float64"))

    lloyd_counts = np.bincount(labels_l, minlength=k)
    ari_between = float(adjusted_rand_score(em_res["final_assignments"], labels_l))

    return {
        "note": "Appendix sanity check only (fixed sample); not a general clustering algorithm comparison.",
        "sample_size": int(len(xs)),
        "k": int(k),
        "spherical": bool(spherical),
        "seed": int(seed),
        "emeans": {
            "implementation": em_res["stats"]["implementation"],
            "nepochs": float(emeans_nepochs),
            "mean_final_loss": round(em_res["stats"]["mean_final_loss"], 6),
            "empty_clusters": int(em_res["stats"]["empty_clusters"]),
            "train_time_seconds": em_res["stats"]["train_time_seconds"],
            "total_time_seconds": em_res["stats"]["total_time_seconds"],
        },
        "lloyd_faiss_kmeans": {
            "implementation": "faiss.Kmeans (Lloyd baseline, CPU)",
            "niter": int(lloyd_niter),
            "mean_final_loss": round(lloyd_obj / max(1, len(xs)), 6),
            "empty_clusters": int((lloyd_counts == 0).sum()),
            "train_time_seconds": round(lloyd_train_time, 4),
            "total_time_seconds": round(lloyd_train_time + lloyd_assign_time, 4),
        },
        "ari_emeans_vs_lloyd": round(ari_between, 6),
    }


def save_clustering_artifacts(
    result: Dict[str, Any],
    cache_dir: str | Path,
    prefix: str = "emeans",
) -> Dict[str, str]:
    """Persist centroids, both train & final assignments, distances, and metadata."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "centroids": cache_dir / f"{prefix}_centroids.npy",
        "train_assignments": cache_dir / f"{prefix}_train_assignments.npy",
        "final_assignments": cache_dir / f"{prefix}_final_assignments.npy",
        "centroid_distances": cache_dir / f"{prefix}_centroid_distances.npy",
        "stats": cache_dir / f"{prefix}_stats.json",
    }
    np.save(paths["centroids"], result["centroids"])
    np.save(paths["train_assignments"], result["train_assignments"])
    np.save(paths["final_assignments"], result["final_assignments"])
    np.save(paths["centroid_distances"], result["centroid_distances"])
    paths["stats"].write_text(json.dumps(result["stats"], indent=2), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def load_clustering_artifacts(
    cache_dir: str | Path,
    prefix: str = "emeans",
) -> Optional[Dict[str, Any]]:
    """Load persisted clustering artifacts if all files exist."""
    cache_dir = Path(cache_dir)
    paths = {
        "centroids": cache_dir / f"{prefix}_centroids.npy",
        "train_assignments": cache_dir / f"{prefix}_train_assignments.npy",
        "final_assignments": cache_dir / f"{prefix}_final_assignments.npy",
        "centroid_distances": cache_dir / f"{prefix}_centroid_distances.npy",
        "stats": cache_dir / f"{prefix}_stats.json",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    final_assignments = np.load(paths["final_assignments"])
    stats = json.loads(paths["stats"].read_text(encoding="utf-8"))
    k = int(stats["k"])
    return {
        "centroids": np.load(paths["centroids"]),
        "train_assignments": np.load(paths["train_assignments"]),
        "final_assignments": final_assignments,
        "centroid_distances": np.load(paths["centroid_distances"]),
        "cluster_counts": np.bincount(final_assignments, minlength=k),
        "stats": stats,
    }
