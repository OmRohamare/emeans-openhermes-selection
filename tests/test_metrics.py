"""Unit tests for overall & macro-averaged NLL, paired bootstrap CIs, and hypothesis decisions."""

import math
import numpy as np

from src.analysis import evaluate_hypotheses
from src.evaluate import compute_metrics_from_per_example_nll, paired_bootstrap_comparison


def test_overall_and_macro_nll_with_insufficient_group():
    # Group A: 5 examples, 10 tokens each, NLL=1.0/token -> sum=10 each
    # Group B: 5 examples, 20 tokens each, NLL=2.0/token -> sum=40 each
    # Group C: 2 examples (insufficient when min_group_size=5), 10 tokens each, NLL=5.0/token -> sum=50 each
    nll_sums = np.array([10.0] * 5 + [40.0] * 5 + [50.0] * 2)
    tok_counts = np.array([10] * 5 + [20] * 5 + [10] * 2)
    sources = ["srcA"] * 5 + ["srcB"] * 5 + ["srcC"] * 2
    categories = ["cat1"] * 12
    lengths = [50] * 6 + [200] * 6

    m = compute_metrics_from_per_example_nll(
        nll_sums=nll_sums,
        target_token_counts=tok_counts,
        sources=sources,
        categories=categories,
        instruction_lengths=lengths,
        min_group_size=5,
    )
    # Exact token-weighted overall NLL: (50 + 200 + 100) / (50 + 100 + 20) = 350 / 170
    expected_overall = 350.0 / 170.0
    assert math.isclose(m["overall_nll"], expected_overall, rel_tol=1e-5)

    # Macro NLL must average ONLY srcA (1.0) and srcB (2.0), excluding srcC (<5) -> 1.5
    assert math.isclose(m["macro_nll"], 1.5, rel_tol=1e-5)
    assert m["sufficient_sources"] == ["srcA", "srcB"]
    assert m["insufficient_sources"] == ["srcC"]
    assert m["per_source"]["srcC"]["sufficient"] is False


def test_paired_bootstrap_detects_clear_macro_improvement():
    rng = np.random.default_rng(123)
    n_a, n_b = 100, 100
    sources = ["major"] * n_a + ["minor"] * n_b
    toks = np.full(n_a + n_b, 20, dtype="int64")

    # Model A (random): low loss on major (1.0), high loss on minor (2.5)
    # Model B (balanced): slightly higher loss on major (1.1), much lower on minor (1.8)
    nll_a = np.concatenate([
        toks[:n_a] * (1.0 + 0.05 * rng.standard_normal(n_a)),
        toks[n_a:] * (2.5 + 0.05 * rng.standard_normal(n_b)),
    ])
    nll_b = np.concatenate([
        toks[:n_a] * (1.1 + 0.05 * rng.standard_normal(n_a)),
        toks[n_a:] * (1.8 + 0.05 * rng.standard_normal(n_b)),
    ])

    comp = paired_bootstrap_comparison(
        nll_sums_a=nll_b,  # B - A
        nll_sums_b=nll_a,
        target_token_counts=toks,
        sources=sources,
        min_group_size=50,
        n_resamples=500,
        seed=42,
    )
    assert comp["macro_nll_diff"]["point"] < -0.2
    assert comp["macro_nll_diff"]["is_negative_and_excludes_zero"] is True
    assert comp["uncertainty_scope"] == "evaluation_set_noise_only"


def test_hypothesis_evaluator_verdicts():
    paired = {
        "cluster_balanced_vs_random": {
            "seed_0": {
                "overall_nll_diff": {"point": 0.02, "ci_low": 0.005, "ci_high": 0.035, "excludes_zero": True},
                "macro_nll_diff": {"point": -0.05, "ci_low": -0.07, "ci_high": -0.03, "is_negative_and_excludes_zero": True},
            },
            "seed_1": {
                "overall_nll_diff": {"point": 0.01, "ci_low": -0.005, "ci_high": 0.025, "excludes_zero": False},
                "macro_nll_diff": {"point": -0.04, "ci_low": -0.06, "ci_high": -0.02, "is_negative_and_excludes_zero": True},
            },
        },
        "diversity_aware_vs_cluster_balanced": {
            "seed_0": {
                "overall_nll_diff": {"point": 0.01, "ci_low": -0.01, "ci_high": 0.03, "excludes_zero": False},
                "macro_nll_diff": {"point": 0.01, "ci_low": -0.01, "ci_high": 0.03, "is_negative_and_excludes_zero": False},
            },
            "seed_1": {
                "overall_nll_diff": {"point": 0.02, "ci_low": 0.0, "ci_high": 0.04, "excludes_zero": False},
                "macro_nll_diff": {"point": 0.02, "ci_low": 0.0, "ci_high": 0.04, "is_negative_and_excludes_zero": False},
            },
        },
    }
    diags = {
        "random": [{"source_entropy": 1.5, "unique_instruction_rate": 0.99}, {"source_entropy": 1.51, "unique_instruction_rate": 0.99}],
        "cluster_balanced": [{"source_entropy": 1.9, "unique_instruction_rate": 1.0}, {"source_entropy": 1.92, "unique_instruction_rate": 1.0}],
        "diversity_aware": [{"source_entropy": 1.95, "unique_instruction_rate": 1.0}, {"source_entropy": 1.94, "unique_instruction_rate": 1.0}],
    }
    verdicts = {r["id"]: r["verdict"] for r in evaluate_hypotheses({}, paired, diags)}
    assert verdicts["H1"] == "supported"
    assert verdicts["H2"] == "supported"
    assert verdicts["H3"] == "not supported"
    assert verdicts["H4"] == "supported"
