"""Unit tests for official Meta FAIR faiss.contrib.e_means integration and cluster diagnostics."""

import numpy as np

from src.clustering import (
    evaluate_cluster_source_alignment,
    run_clustering_stability_check,
    run_official_emeans,
)


def test_official_emeans_runs_and_computes_final_assignments():
    rng = np.random.default_rng(42)
    # 4 well-separated clusters on the unit sphere
    d = 32
    centers = np.eye(4, d, dtype="float32")
    x = np.vstack([centers[i] + 0.08 * rng.standard_normal((125, d)).astype("float32") for i in range(4)])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    true_sources = [f"src_{i}" for i in range(4) for _ in range(125)]

    res = run_official_emeans(x, k=4, seed=1234, nepochs=3, spherical=True, prefer_gpu=False)
    assert res["stats"]["is_official_emeans"] is True
    assert res["centroids"].shape == (4, d)
    assert res["train_assignments"].shape == (500,)
    assert res["final_assignments"].shape == (500,)
    assert res["stats"]["empty_clusters"] == 0

    # Verify final_assignments actually match nearest final centroid
    sims = x @ res["centroids"].T
    expected = np.argmax(sims, axis=1)
    assert np.array_equal(res["final_assignments"], expected)

    align = evaluate_cluster_source_alignment(res["final_assignments"], true_sources, label_name="source")
    assert align["purity"] > 0.95
    assert align["nmi"] > 0.90


def test_clustering_stability_pairwise_ari():
    rng = np.random.default_rng(99)
    d = 16
    centers = np.eye(3, d, dtype="float32")
    x = np.vstack([centers[i] + 0.1 * rng.standard_normal((100, d)).astype("float32") for i in range(3)])
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    stab = run_clustering_stability_check(x, k=3, seeds=[1234, 2345, 3456], nepochs=3, spherical=True, prefer_gpu=False)
    assert len(stab["pairwise_ari"]) == 3
    assert stab["mean_pairwise_ari"] > 0.90
