"""Unit tests for selection strategies A, B, C: determinism, quotas, redistribution, and trusted region."""

import numpy as np

from src.selection import ClusterBalancedSelector, DiversityAwareSelector, RandomSelector


def _synthetic_pool(n=400, k=8, d=16, seed=0):
    rng = np.random.default_rng(seed)
    # Create skewed cluster sizes (cluster 0 has ~200 points; clusters 1..7 smaller)
    sizes = [200, 60, 40, 30, 25, 20, 15, 10]
    assert sum(sizes) == n
    assignments = np.concatenate([np.full(sz, cid, dtype="int64") for cid, sz in enumerate(sizes)])
    centers = rng.standard_normal((k, d)).astype("float32")
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    embs = np.empty((n, d), dtype="float32")
    for i in range(n):
        c = centers[assignments[i]]
        embs[i] = c + 0.15 * rng.standard_normal(d).astype("float32")
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    # Cosine distance to assigned centroid
    sims = np.einsum("ij,ij->i", embs, centers[assignments])
    centroid_dists = np.maximum(0.0, 1.0 - sims).astype("float32")

    # Inject explicit extreme outliers in cluster 0 (far from centroid & very long)
    centroid_dists[0:5] = 0.99
    instr_lens = rng.integers(50, 300, size=n).astype("int64")
    instr_lens[5:10] = 9999

    target_toks = rng.integers(80, 140, size=n).astype("int64")
    prompt_toks = rng.integers(30, 80, size=n).astype("int64")
    return np.arange(n, dtype="int64"), embs, assignments, centroid_dists, instr_lens, target_toks, prompt_toks


def test_all_strategies_deterministic_and_budget_matched():
    cand_idx, embs, assigns, cdists, ilens, ttoks, ptoks = _synthetic_pool()
    budget = 10000

    selectors = [
        RandomSelector(),
        ClusterBalancedSelector(quota_exponent=0.5),
        DiversityAwareSelector(quota_exponent=0.5, centroid_distance_quantile=0.90, length_quantile=0.95),
    ]
    results = {}
    for sel in selectors:
        r1, _ = sel.select(
            candidate_indices=cand_idx,
            target_tokens=ttoks,
            prompt_tokens=ptoks,
            target_token_budget=budget,
            seed=1,
            final_assignments=assigns,
            embeddings=embs,
            centroid_distances=cdists,
            instruction_lengths=ilens,
        )
        r2, _ = sel.select(
            candidate_indices=cand_idx,
            target_tokens=ttoks,
            prompt_tokens=ptoks,
            target_token_budget=budget,
            seed=1,
            final_assignments=assigns,
            embeddings=embs,
            centroid_distances=cdists,
            instruction_lengths=ilens,
        )
        # Same seed -> exact same indices & order
        assert r1.selected_indices == r2.selected_indices
        assert r1.selected_target_tokens <= budget
        assert r1.residual_target_tokens < int(ttoks.max())
        # No duplicate indices selected
        assert len(r1.selected_indices) == len(set(r1.selected_indices))
        results[sel.name] = set(r1.selected_indices)

    # Selected sets must differ materially across strategies
    assert results["random"] != results["cluster_balanced"]
    assert results["cluster_balanced"] != results["diversity_aware"]


def test_cluster_balanced_reduces_dominant_cluster_share_and_covers_all_clusters():
    cand_idx, embs, assigns, cdists, ilens, ttoks, ptoks = _synthetic_pool()
    budget = 10000
    r_rand, _ = RandomSelector().select(
        candidate_indices=cand_idx, target_tokens=ttoks, prompt_tokens=ptoks, target_token_budget=budget, seed=0
    )
    r_bal, _ = ClusterBalancedSelector(quota_exponent=0.5).select(
        candidate_indices=cand_idx,
        target_tokens=ttoks,
        prompt_tokens=ptoks,
        target_token_budget=budget,
        seed=0,
        final_assignments=assigns,
    )
    rand_c0_frac = np.mean(assigns[r_rand.selected_indices] == 0)
    bal_c0_frac = np.mean(assigns[r_bal.selected_indices] == 0)
    # Cluster 0 is 50% of the pool; sqrt-balanced selection must downweight it
    assert bal_c0_frac < rand_c0_frac
    # All 8 clusters should be covered by balanced selection
    assert len(set(assigns[r_bal.selected_indices].tolist())) == 8


def test_diversity_aware_excludes_trusted_region_outliers():
    cand_idx, embs, assigns, cdists, ilens, ttoks, ptoks = _synthetic_pool()
    budget = 12000
    r_div, meta = DiversityAwareSelector(
        quota_exponent=0.5, centroid_distance_quantile=0.90, length_quantile=0.95
    ).select(
        candidate_indices=cand_idx,
        target_tokens=ttoks,
        prompt_tokens=ptoks,
        target_token_budget=budget,
        seed=0,
        final_assignments=assigns,
        embeddings=embs,
        centroid_distances=cdists,
        instruction_lengths=ilens,
    )
    sel_set = set(r_div.selected_indices)
    # Extreme centroid-distance outliers (0..4) and extreme length outliers (5..9) must be excluded
    assert sel_set.isdisjoint({0, 1, 2, 3, 4})
    assert sel_set.isdisjoint({5, 6, 7, 8, 9})
    assert meta["excluded_by_distance_count"] > 0
    assert meta["excluded_by_length_count"] > 0
