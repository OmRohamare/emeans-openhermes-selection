"""Data selection strategies (A: Random, B: Cluster-Balanced, C: Diversity-Aware) & diagnostics."""

from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .token_budget import BudgetSelectionResult, build_token_budget_selection


class BaseSelector(ABC):
    """Common interface for all data selection strategies."""

    name: str = "base"

    @abstractmethod
    def select(
        self,
        *,
        candidate_indices: np.ndarray,
        target_tokens: np.ndarray,
        prompt_tokens: np.ndarray,
        target_token_budget: int,
        seed: int,
        final_assignments: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        centroid_distances: Optional[np.ndarray] = None,
        instruction_lengths: Optional[np.ndarray] = None,
        final_example_policy: str = "stop_before_exceeding",
    ) -> Tuple[BudgetSelectionResult, Dict[str, Any]]:
        """Return (BudgetSelectionResult, strategy_metadata)."""


class RandomSelector(BaseSelector):
    """Strategy A: Uniform random selection from the candidate pool."""

    name = "random"

    def select(
        self,
        *,
        candidate_indices: np.ndarray,
        target_tokens: np.ndarray,
        prompt_tokens: np.ndarray,
        target_token_budget: int,
        seed: int,
        final_assignments: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        centroid_distances: Optional[np.ndarray] = None,
        instruction_lengths: Optional[np.ndarray] = None,
        final_example_policy: str = "stop_before_exceeding",
    ) -> Tuple[BudgetSelectionResult, Dict[str, Any]]:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        order = rng.permutation(candidate_indices)
        res = build_token_budget_selection(
            ordered_indices=order,
            target_tokens_arr=target_tokens,
            prompt_tokens_arr=prompt_tokens,
            target_token_budget=target_token_budget,
            policy=final_example_policy,
        )
        meta = {
            "strategy": self.name,
            "seed": int(seed),
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }
        return res, meta


def _compute_cluster_weights(cluster_members: Dict[int, np.ndarray], quota_exponent: float) -> Dict[int, float]:
    """Compute normalized cluster weights proportional to (cluster_size ** quota_exponent)."""
    raw = {cid: float(len(members)) ** quota_exponent for cid, members in cluster_members.items() if len(members) > 0}
    total = sum(raw.values())
    if total <= 0:
        return {}
    return {cid: w / total for cid, w in raw.items()}


def _allocate_from_cluster_queues(
    cluster_queues: Dict[int, List[int]],
    cluster_weights: Dict[int, float],
    target_tokens: np.ndarray,
    prompt_tokens: np.ndarray,
    target_token_budget: int,
    seed: int,
    final_example_policy: str = "stop_before_exceeding",
) -> Tuple[BudgetSelectionResult, Dict[str, Any]]:
    """Deficit-driven token-budget allocation across cluster queues with redistribution.

    At each step, among active (non-exhausted) clusters, compute each cluster's normalized
    share of the remaining budget (automatic proportional redistribution when any cluster
    exhausts) and pick the cluster with the largest token deficit ``quota_c - spent_c``,
    breaking ties with a deterministic seeded random permutation of cluster IDs.
    Stops identically under ``stop_before_exceeding`` when the next candidate would exceed
    ``target_token_budget``.
    """
    if final_example_policy != "stop_before_exceeding":
        raise ValueError(f"Unsupported policy: {final_example_policy}")

    rng = np.random.default_rng(seed)
    cids = sorted(cid for cid, q in cluster_queues.items() if len(q) > 0 and cluster_weights.get(cid, 0.0) > 0)
    tie_order = {cid: rank for rank, cid in enumerate(rng.permutation(cids).tolist())}

    pointers = {cid: 0 for cid in cids}
    spent_tokens = {cid: 0 for cid in cids}
    selected_counts = {cid: 0 for cid in cids}
    active = set(cids)
    exhausted_clusters: List[int] = []

    selected: List[int] = []
    running_target = 0
    running_prompt = 0
    stopped_on_budget = False

    while active:
        active_weight_sum = sum(cluster_weights[cid] for cid in active)
        remaining_budget = target_token_budget - running_target
        if remaining_budget <= 0 or active_weight_sum <= 0:
            break

        # Target token share per active cluster if total budget were distributed proportionally
        # among active clusters plus already-spent tokens
        total_active_spent = sum(spent_tokens[cid] for cid in active)
        effective_pool_budget = total_active_spent + remaining_budget

        best_cid = None
        best_key = None
        for cid in active:
            desired = effective_pool_budget * (cluster_weights[cid] / active_weight_sum)
            deficit = desired - spent_tokens[cid]
            # Higher deficit wins; ties broken by seeded tie_order (lower rank wins)
            key = (deficit, -tie_order[cid])
            if best_key is None or key > best_key:
                best_key = key
                best_cid = cid

        assert best_cid is not None
        q = cluster_queues[best_cid]
        ptr = pointers[best_cid]
        if ptr >= len(q):
            active.remove(best_cid)
            exhausted_clusters.append(best_cid)
            continue

        ex_idx = int(q[ptr])
        pointers[best_cid] = ptr + 1
        if pointers[best_cid] >= len(q):
            active.remove(best_cid)
            exhausted_clusters.append(best_cid)

        t_tok = int(target_tokens[ex_idx])
        p_tok = int(prompt_tokens[ex_idx])
        if t_tok <= 0:
            continue

        if running_target + t_tok > target_token_budget:
            stopped_on_budget = True
            break

        selected.append(ex_idx)
        running_target += t_tok
        running_prompt += p_tok
        spent_tokens[best_cid] += t_tok
        selected_counts[best_cid] += 1

    res = BudgetSelectionResult(
        selected_indices=selected,
        target_token_budget=int(target_token_budget),
        selected_target_tokens=int(running_target),
        selected_prompt_tokens=int(running_prompt),
        selected_total_tokens=int(running_target + running_prompt),
        residual_target_tokens=int(target_token_budget - running_target),
        discarded_tokens=0,
        policy=final_example_policy,
        stopped_on_budget=stopped_on_budget,
    )
    meta = {
        "num_active_clusters_initial": len(cids),
        "num_clusters_with_selections": int(sum(1 for v in selected_counts.values() if v > 0)),
        "num_exhausted_clusters": len(exhausted_clusters),
        "selected_counts_per_cluster": {str(k): int(v) for k, v in selected_counts.items() if v > 0},
    }
    return res, meta


class ClusterBalancedSelector(BaseSelector):
    """Strategy B: E-Means Cluster-Balanced selection with quota proportional to n_c^gamma."""

    name = "cluster_balanced"

    def __init__(self, quota_exponent: float = 0.5):
        self.quota_exponent = float(quota_exponent)

    def select(
        self,
        *,
        candidate_indices: np.ndarray,
        target_tokens: np.ndarray,
        prompt_tokens: np.ndarray,
        target_token_budget: int,
        seed: int,
        final_assignments: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        centroid_distances: Optional[np.ndarray] = None,
        instruction_lengths: Optional[np.ndarray] = None,
        final_example_policy: str = "stop_before_exceeding",
    ) -> Tuple[BudgetSelectionResult, Dict[str, Any]]:
        if final_assignments is None:
            raise ValueError("ClusterBalancedSelector requires final_assignments.")
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        cluster_members: Dict[int, List[int]] = {}
        for idx in candidate_indices.tolist():
            cid = int(final_assignments[idx])
            cluster_members.setdefault(cid, []).append(idx)

        cluster_arrays = {cid: np.asarray(m, dtype="int64") for cid, m in cluster_members.items()}
        weights = _compute_cluster_weights(cluster_arrays, self.quota_exponent)

        # Within-cluster uniform shuffle controlled by training seed
        queues: Dict[int, List[int]] = {}
        for cid in sorted(cluster_arrays.keys()):
            queues[cid] = rng.permutation(cluster_arrays[cid]).tolist()

        res, alloc_meta = _allocate_from_cluster_queues(
            cluster_queues=queues,
            cluster_weights=weights,
            target_tokens=target_tokens,
            prompt_tokens=prompt_tokens,
            target_token_budget=target_token_budget,
            seed=seed,
            final_example_policy=final_example_policy,
        )
        alloc_meta.update(
            {
                "strategy": self.name,
                "seed": int(seed),
                "quota_exponent": self.quota_exponent,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
            }
        )
        return res, alloc_meta


def _farthest_first_cosine_order(
    member_indices: np.ndarray,
    embeddings: np.ndarray,
    centroid_distances: np.ndarray,
    rng: np.random.Generator,
    init_top_m_medoids: int = 5,
    max_items: Optional[int] = None,
) -> List[int]:
    """Deterministic farthest-first traversal (k-center greedy) under cosine distance.

    Initialization: choose starting point uniformly from the ``init_top_m_medoids`` points
    closest to the cluster centroid (using ``rng``), anchoring traversal in the cluster core
    while allowing controlled seed variation.
    Tie-breaking: seeded jitter order (fixed tie-break rank per point).
    """
    m = len(member_indices)
    if m <= 1:
        return member_indices.tolist()

    emb = embeddings[member_indices]
    # Ensure unit norm for exact cosine similarity via dot product
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    dists_to_centroid = centroid_distances[member_indices]
    # Stable order by centroid distance
    medoid_rank = np.argsort(dists_to_centroid, kind="stable")
    top_m = min(max(1, int(init_top_m_medoids)), m)
    start_local = int(medoid_rank[int(rng.integers(0, top_m))])

    # Seeded deterministic tie-breaker per local point
    tie_break = rng.permutation(m)

    limit = m if max_items is None else min(m, int(max_items))
    selected_local: List[int] = [start_local]
    chosen = np.zeros(m, dtype=bool)
    chosen[start_local] = True

    # Maintain minimum cosine distance = 1 - max_cosine_similarity to already-selected set
    max_sim = emb @ emb[start_local]
    min_dist = 1.0 - max_sim
    min_dist[start_local] = -np.inf

    for _ in range(1, limit):
        # Farthest point maximizes min_dist; break exact ties deterministically via tie_break
        best_dist = float(min_dist.max())
        if not np.isfinite(best_dist):
            break
        ties = np.flatnonzero((~chosen) & (np.abs(min_dist - best_dist) <= 1e-7))
        if len(ties) == 1:
            nxt = int(ties[0])
        else:
            nxt = int(ties[np.argmin(tie_break[ties])])

        selected_local.append(nxt)
        chosen[nxt] = True
        new_dist = 1.0 - (emb @ emb[nxt])
        min_dist = np.minimum(min_dist, new_dist)
        min_dist[chosen] = -np.inf

    return member_indices[selected_local].tolist()


class DiversityAwareSelector(BaseSelector):
    """Strategy C: Cluster-balanced quotas + trusted-region farthest-first cosine selection."""

    name = "diversity_aware"

    def __init__(
        self,
        quota_exponent: float = 0.5,
        centroid_distance_quantile: float = 0.90,
        length_quantile: float = 0.95,
        init_top_m_medoids: int = 5,
        min_trusted_per_cluster: int = 1,
    ):
        self.quota_exponent = float(quota_exponent)
        self.centroid_distance_quantile = float(centroid_distance_quantile)
        self.length_quantile = float(length_quantile)
        self.init_top_m_medoids = int(init_top_m_medoids)
        self.min_trusted_per_cluster = int(min_trusted_per_cluster)

    def select(
        self,
        *,
        candidate_indices: np.ndarray,
        target_tokens: np.ndarray,
        prompt_tokens: np.ndarray,
        target_token_budget: int,
        seed: int,
        final_assignments: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        centroid_distances: Optional[np.ndarray] = None,
        instruction_lengths: Optional[np.ndarray] = None,
        final_example_policy: str = "stop_before_exceeding",
    ) -> Tuple[BudgetSelectionResult, Dict[str, Any]]:
        if final_assignments is None or embeddings is None or centroid_distances is None or instruction_lengths is None:
            raise ValueError(
                "DiversityAwareSelector requires final_assignments, embeddings, "
                "centroid_distances, and instruction_lengths."
            )
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        cluster_members: Dict[int, List[int]] = {}
        for idx in candidate_indices.tolist():
            cid = int(final_assignments[idx])
            cluster_members.setdefault(cid, []).append(idx)

        cluster_arrays = {cid: np.asarray(m, dtype="int64") for cid, m in cluster_members.items()}
        # Use identical cluster weights to Strategy B so H3 isolates within-cluster diversity selection
        weights = _compute_cluster_weights(cluster_arrays, self.quota_exponent)

        # Estimate generous per-cluster item cap to keep farthest-first O(cap * cluster_size) fast
        avg_target_tok = max(1.0, float(np.mean(target_tokens[candidate_indices])))

        queues: Dict[int, List[int]] = {}
        total_before_trust = 0
        total_after_trust = 0
        excluded_by_distance = 0
        excluded_by_length = 0

        for cid in sorted(cluster_arrays.keys()):
            members = cluster_arrays[cid]
            total_before_trust += len(members)
            c_dists = centroid_distances[members]
            c_lens = instruction_lengths[members]

            dist_thresh = float(np.quantile(c_dists, self.centroid_distance_quantile))
            len_thresh = float(np.quantile(c_lens, self.length_quantile))

            dist_ok = c_dists <= dist_thresh
            len_ok = c_lens <= len_thresh
            excluded_by_distance += int((~dist_ok).sum())
            excluded_by_length += int((~len_ok).sum())
            trusted = members[dist_ok & len_ok]

            if len(trusted) < self.min_trusted_per_cluster:
                # Guarantee at least min_trusted_per_cluster closest points survive for tiny clusters
                order_by_dist = np.argsort(c_dists, kind="stable")
                trusted = members[order_by_dist[: max(self.min_trusted_per_cluster, 1)]]

            total_after_trust += len(trusted)

            # Upper bound on items this cluster could possibly consume (with 4x safety margin for redistribution)
            est_quota_tokens = target_token_budget * weights.get(cid, 0.0)
            est_cap = min(len(trusted), max(32, int(math.ceil((est_quota_tokens / avg_target_tok) * 4.0))))

            queues[cid] = _farthest_first_cosine_order(
                member_indices=trusted,
                embeddings=embeddings,
                centroid_distances=centroid_distances,
                rng=rng,
                init_top_m_medoids=self.init_top_m_medoids,
                max_items=est_cap,
            )

        res, alloc_meta = _allocate_from_cluster_queues(
            cluster_queues=queues,
            cluster_weights=weights,
            target_tokens=target_tokens,
            prompt_tokens=prompt_tokens,
            target_token_budget=target_token_budget,
            seed=seed,
            final_example_policy=final_example_policy,
        )
        alloc_meta.update(
            {
                "strategy": self.name,
                "seed": int(seed),
                "quota_exponent": self.quota_exponent,
                "distance_metric": "cosine",
                "centroid_distance_quantile": self.centroid_distance_quantile,
                "length_quantile": self.length_quantile,
                "init_top_m_medoids": self.init_top_m_medoids,
                "trusted_region_before": int(total_before_trust),
                "trusted_region_after": int(total_after_trust),
                "trusted_region_retained_fraction": round(total_after_trust / max(1, total_before_trust), 6),
                "excluded_by_distance_count": int(excluded_by_distance),
                "excluded_by_length_count": int(excluded_by_length),
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
            }
        )
        return res, alloc_meta


def make_selector(strategy_name: str, cfg: Dict[str, Any]) -> BaseSelector:
    """Instantiate a selection strategy by name from config."""
    sel_cfg = cfg.get("selection", {})
    if strategy_name == "random":
        return RandomSelector()
    if strategy_name == "cluster_balanced":
        cb = sel_cfg.get("cluster_balanced", {})
        return ClusterBalancedSelector(quota_exponent=float(cb.get("quota_exponent", 0.5)))
    if strategy_name == "diversity_aware":
        da = sel_cfg.get("diversity_aware", {})
        return DiversityAwareSelector(
            quota_exponent=float(da.get("quota_exponent", 0.5)),
            centroid_distance_quantile=float(da.get("centroid_distance_quantile", 0.90)),
            length_quantile=float(da.get("length_quantile", 0.95)),
            init_top_m_medoids=int(da.get("init_top_m_medoids", 5)),
            min_trusted_per_cluster=int(da.get("min_trusted_per_cluster", 1)),
        )
    raise ValueError(f"Unknown selection strategy: {strategy_name}")


def _shannon_entropy(counts: Dict[Any, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log(p)
    return float(ent)


def compute_near_duplicate_rate(
    selected_embeddings: np.ndarray,
    threshold: float = 0.95,
    max_check: int = 25000,
) -> Dict[str, Any]:
    """Fraction of selected examples having another selected example with cosine sim > threshold."""
    import faiss

    n = len(selected_embeddings)
    if n <= 1:
        return {"checked": n, "threshold": threshold, "near_duplicate_rate": 0.0, "near_duplicate_count": 0}

    emb = np.ascontiguousarray(selected_embeddings[:max_check], dtype="float32")
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    sims, idxs = index.search(emb, 2)  # rank-0 is self; rank-1 is nearest other point
    nearest_other = sims[:, 1]
    nd_count = int((nearest_other > threshold).sum())
    return {
        "checked": int(len(emb)),
        "threshold": float(threshold),
        "near_duplicate_count": nd_count,
        "near_duplicate_rate": round(nd_count / float(len(emb)), 6),
    }


def compute_selection_diagnostics(
    selected_indices: Sequence[int],
    candidates: Sequence[Dict[str, Any]],
    final_assignments: np.ndarray,
    centroid_distances: np.ndarray,
    embeddings: np.ndarray,
    k: int,
    near_dup_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Compute comprehensive Section 11 selection diagnostics for one selected set."""
    idxs = np.asarray(list(selected_indices), dtype="int64")
    n = len(idxs)
    if n == 0:
        return {"num_selected": 0}

    sel_examples = [candidates[int(i)] for i in idxs]
    sel_clusters = final_assignments[idxs]
    sel_dists = centroid_distances[idxs]
    sel_lens = np.asarray([ex["instruction_chars"] for ex in sel_examples], dtype="float64")
    sel_target_toks = np.asarray([ex["target_tokens"] for ex in sel_examples], dtype="int64")
    sel_prompt_toks = np.asarray([ex["prompt_tokens"] for ex in sel_examples], dtype="int64")

    source_counts = Counter(ex["source"] for ex in sel_examples)
    category_counts = Counter(ex["category"] for ex in sel_examples)
    pool_sources = set(ex["source"] for ex in candidates)
    pool_categories = set(ex["category"] for ex in candidates)

    cluster_counts = Counter(sel_clusters.tolist())
    nonempty_pool_clusters = int(len(set(final_assignments.tolist())))

    norm_instrs = [ex["instruction_norm"] for ex in sel_examples]
    unique_rate = len(set(norm_instrs)) / float(n)

    near_dup = compute_near_duplicate_rate(embeddings[idxs], threshold=near_dup_threshold)

    return {
        "num_selected_examples": int(n),
        "selected_target_tokens": int(sel_target_toks.sum()),
        "selected_prompt_tokens": int(sel_prompt_toks.sum()),
        "mean_target_tokens_per_example": round(float(sel_target_toks.mean()), 2),
        "cluster_coverage_count": int(len(cluster_counts)),
        "cluster_coverage_fraction": round(len(cluster_counts) / max(1, nonempty_pool_clusters), 6),
        "cluster_entropy": round(_shannon_entropy(cluster_counts), 6),
        "cluster_count_max": int(max(cluster_counts.values())),
        "cluster_count_min_selected": int(min(cluster_counts.values())),
        "source_coverage_count": int(len(source_counts)),
        "source_coverage_fraction": round(len(source_counts) / max(1, len(pool_sources)), 6),
        "source_entropy": round(_shannon_entropy(source_counts), 6),
        "source_effective_count_exp_entropy": round(math.exp(_shannon_entropy(source_counts)), 4),
        "source_distribution": dict(source_counts.most_common()),
        "category_coverage_count": int(len(category_counts)),
        "category_coverage_fraction": round(len(category_counts) / max(1, len(pool_categories)), 6),
        "category_entropy": round(_shannon_entropy(category_counts), 6),
        "top_categories": dict(category_counts.most_common(15)),
        "unique_instruction_rate": round(unique_rate, 6),
        "near_duplicate": near_dup,
        "instruction_length_chars": {
            "mean": round(float(sel_lens.mean()), 2),
            "std": round(float(sel_lens.std()), 2),
            "p10": float(np.quantile(sel_lens, 0.10)),
            "p50": float(np.quantile(sel_lens, 0.50)),
            "p90": float(np.quantile(sel_lens, 0.90)),
            "p99": float(np.quantile(sel_lens, 0.99)),
        },
        "centroid_distance_quantiles": {
            "mean": round(float(sel_dists.mean()), 6),
            "p10": round(float(np.quantile(sel_dists, 0.10)), 6),
            "p50": round(float(np.quantile(sel_dists, 0.50)), 6),
            "p90": round(float(np.quantile(sel_dists, 0.90)), 6),
            "p99": round(float(np.quantile(sel_dists, 0.99)), 6),
        },
    }


def compute_pairwise_overlap(selected_id_sets: Dict[str, Sequence[str]]) -> Dict[str, Dict[str, Any]]:
    """Compute pairwise Jaccard similarity and overlap counts between named selected example-ID sets."""
    names = list(selected_id_sets.keys())
    sets = {k: set(v) for k, v in selected_id_sets.items()}
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            out[f"{a}__vs__{b}"] = {
                "intersection": int(inter),
                "union": int(union),
                "jaccard": round(inter / max(1, union), 6),
                "overlap_frac_of_a": round(inter / max(1, len(sets[a])), 6),
                "overlap_frac_of_b": round(inter / max(1, len(sets[b])), 6),
            }
    return out


def export_inspection_samples(
    selected_indices: Sequence[int],
    candidates: Sequence[Dict[str, Any]],
    final_assignments: np.ndarray,
    centroid_distances: np.ndarray,
    output_path: str | Path,
    num_samples: int = 25,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Export a readable sample of selected examples (e.g., Strategy C) for manual quality inspection."""
    rng = np.random.default_rng(seed)
    idxs = np.asarray(list(selected_indices), dtype="int64")
    take = min(num_samples, len(idxs))
    chosen = rng.choice(idxs, size=take, replace=False) if take > 0 else np.array([], dtype="int64")
    samples: List[Dict[str, Any]] = []
    for idx in chosen.tolist():
        ex = candidates[idx]
        samples.append(
            {
                "example_id": ex["example_id"],
                "cluster_id": int(final_assignments[idx]),
                "centroid_distance": round(float(centroid_distances[idx]), 6),
                "source": ex["source"],
                "category": ex["category"],
                "instruction_chars": ex["instruction_chars"],
                "target_tokens": ex["target_tokens"],
                "instruction_preview": ex["instruction"][:400],
            }
        )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
    return samples
