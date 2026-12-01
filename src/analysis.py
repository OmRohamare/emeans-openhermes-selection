"""Aggregate saved results, evaluate pre-registered hypotheses H1-H4, and generate essential figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evaluate import paired_bootstrap_comparison


def load_completed_runs(results_dir: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load all completed run_result.json files under results_dir/runs/."""
    runs_root = Path(results_dir) / "runs"
    completed: Dict[str, Dict[str, Any]] = {}
    if not runs_root.exists():
        return completed
    for run_json in sorted(runs_root.glob("*/run_result.json")):
        data = json.loads(run_json.read_text(encoding="utf-8"))
        if data.get("status") == "completed":
            key = data["run_id_label"]
            data["_run_dir"] = str(run_json.parent)
            completed[key] = data
    return completed


def evaluate_hypotheses(
    strategy_runs: Dict[str, List[Dict[str, Any]]],
    paired_comparisons: Dict[str, Dict[str, Any]],
    selection_diagnostics_by_strategy: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Evaluate pre-registered hypotheses H1-H4 strictly from saved experimental data.

    Returns a list of dicts with verdict in {'supported', 'not supported', 'inconclusive'}.
    """
    rows: List[Dict[str, Any]] = []

    # Helper: aggregate paired per-seed bootstrap results
    def _check_macro_improvement(pair_key: str) -> Tuple[str, str]:
        per_seed = paired_comparisons.get(pair_key, {})
        if not per_seed:
            return "inconclusive", "Required paired runs not completed."
        points = []
        excl_neg = []
        details = []
        for seed_label, comp in sorted(per_seed.items()):
            md = comp.get("macro_nll_diff")
            if md is None:
                continue
            points.append(md["point"])
            excl_neg.append(bool(md["is_negative_and_excludes_zero"]))
            details.append(f"{seed_label}: {md['point']:+.4f} [{md['ci_low']:+.4f}, {md['ci_high']:+.4f}]")
        if not points:
            return "inconclusive", "No sufficient source groups met min_group_size for macro NLL."
        mean_pt = float(np.mean(points))
        if all(excl_neg):
            verdict = "supported"
        elif all(p >= 0.0 for p in points):
            verdict = "not supported"
        elif any(excl_neg):
            verdict = "inconclusive"
        else:
            verdict = "not supported" if mean_pt >= 0.0 else "inconclusive"
        return verdict, f"Mean diff={mean_pt:+.4f}; " + "; ".join(details)

    # H1: B lowers macro NLL relative to A
    h1_verdict, h1_ev = _check_macro_improvement("cluster_balanced_vs_random")
    rows.append(
        {
            "id": "H1",
            "hypothesis": "Cluster-balanced (B) lowers macro-averaged held-out NLL vs random (A).",
            "verdict": h1_verdict,
            "evidence": h1_ev,
        }
    )

    # H2: B does NOT lower overall held-out NLL relative to A
    ba_pairs = paired_comparisons.get("cluster_balanced_vs_random", {})
    if not ba_pairs:
        h2_verdict, h2_ev = "inconclusive", "Required paired runs not completed."
    else:
        details = []
        h2_holds = []
        for seed_label, comp in sorted(ba_pairs.items()):
            od = comp["overall_nll_diff"]
            holds = (od["point"] >= 0.0) or (not od["excludes_zero"])
            h2_holds.append(holds)
            details.append(f"{seed_label}: {od['point']:+.4f} [{od['ci_low']:+.4f}, {od['ci_high']:+.4f}]")
        if all(h2_holds):
            h2_verdict = "supported"
        elif not any(h2_holds):
            h2_verdict = "not supported"
        else:
            h2_verdict = "inconclusive"
        h2_ev = "; ".join(details)
    rows.append(
        {
            "id": "H2",
            "hypothesis": "Cluster-balanced (B) does not lower overall held-out NLL vs random (A).",
            "verdict": h2_verdict,
            "evidence": h2_ev,
        }
    )

    # H3: C lowers macro NLL relative to B
    h3_verdict, h3_ev = _check_macro_improvement("diversity_aware_vs_cluster_balanced")
    rows.append(
        {
            "id": "H3",
            "hypothesis": "Diversity-aware (C) lowers macro-averaged held-out NLL vs cluster-balanced (B).",
            "verdict": h3_verdict,
            "evidence": h3_ev,
        }
    )

    # H4: Both B and C increase source coverage and unique-instruction rate vs A across all seeds
    a_diags = selection_diagnostics_by_strategy.get("random", [])
    b_diags = selection_diagnostics_by_strategy.get("cluster_balanced", [])
    c_diags = selection_diagnostics_by_strategy.get("diversity_aware", [])
    if not (a_diags and b_diags and c_diags and len(a_diags) == len(b_diags) == len(c_diags)):
        h4_verdict, h4_ev = "inconclusive", "Incomplete selection diagnostics across strategies/seeds."
    else:
        all_cov_gt = True
        all_uniq_gt = True
        details = []
        for idx, (da, db, dc) in enumerate(zip(a_diags, b_diags, c_diags)):
            # Source coverage measured by effective source count (exp entropy) & active source count
            cov_a = da.get("source_entropy", 0.0)
            cov_b = db.get("source_entropy", 0.0)
            cov_c = dc.get("source_entropy", 0.0)
            u_a = da.get("unique_instruction_rate", 0.0)
            u_b = db.get("unique_instruction_rate", 0.0)
            u_c = dc.get("unique_instruction_rate", 0.0)
            if not (cov_b > cov_a and cov_c > cov_a):
                all_cov_gt = False
            if not (u_b > u_a and u_c > u_a):
                all_uniq_gt = False
            details.append(
                f"s{idx}: H_src(A={cov_a:.3f}, B={cov_b:.3f}, C={cov_c:.3f}), "
                f"uniq(A={u_a:.4f}, B={u_b:.4f}, C={u_c:.4f})"
            )
        if all_cov_gt and all_uniq_gt:
            h4_verdict = "supported"
        elif (not all_cov_gt) and (not all_uniq_gt):
            h4_verdict = "not supported"
        else:
            h4_verdict = "not supported"
        h4_ev = "; ".join(details)
    rows.append(
        {
            "id": "H4",
            "hypothesis": "Both B and C increase source coverage and unique-instruction rate vs A across all seeds.",
            "verdict": h4_verdict,
            "evidence": h4_ev,
        }
    )

    return rows


def aggregate_experiment_results(
    cfg: Dict[str, Any],
    heldout_examples: Sequence[Dict[str, Any]],
    results_dir: str | Path,
) -> Dict[str, Any]:
    """Aggregate all completed runs, compute paired bootstrap CIs, and evaluate hypotheses."""
    results_dir = Path(results_dir)
    completed = load_completed_runs(results_dir)
    sources = [ex["source"] for ex in heldout_examples]
    min_group_size = int(cfg["dataset"]["min_group_size"])
    eval_cfg = cfg["evaluation"]
    n_resamples = int(eval_cfg.get("bootstrap_resamples", 2000))
    conf = float(eval_cfg.get("confidence_level", 0.95))
    boot_seed = int(cfg["seeds"]["bootstrap_seed"])

    by_strategy: Dict[str, List[Dict[str, Any]]] = {}
    for rec in completed.values():
        by_strategy.setdefault(rec["strategy"], []).append(rec)
    for strat in by_strategy:
        by_strategy[strat].sort(key=lambda r: (-1 if r["seed"] is None else int(r["seed"])))

    summary_by_strategy: Dict[str, Any] = {}
    for strat, recs in by_strategy.items():
        ovs = [r["eval_metrics"]["overall_nll"] for r in recs]
        macs = [r["eval_metrics"]["macro_nll"] for r in recs if r["eval_metrics"].get("macro_nll") is not None]
        summary_by_strategy[strat] = {
            "num_runs": len(recs),
            "seeds": [r["seed"] for r in recs],
            "overall_nll_per_seed": ovs,
            "overall_nll_mean": round(float(np.mean(ovs)), 6),
            "overall_nll_std": round(float(np.std(ovs, ddof=1)), 6) if len(ovs) > 1 else 0.0,
            "macro_nll_per_seed": macs,
            "macro_nll_mean": round(float(np.mean(macs)), 6) if macs else None,
            "macro_nll_std": round(float(np.std(macs, ddof=1)), 6) if len(macs) > 1 else 0.0,
        }

    # Load per-example NLL arrays for paired comparisons
    def _load_per_ex(rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        npz = np.load(Path(rec["_run_dir"]) / "per_example_eval.npz")
        return npz["per_example_nll_sum"], npz["per_example_target_tokens"]

    paired: Dict[str, Dict[str, Any]] = {}
    pairs_to_compute = [
        ("cluster_balanced", "random"),
        ("diversity_aware", "random"),
        ("diversity_aware", "cluster_balanced"),
    ]
    for s_a, s_b in pairs_to_compute:
        recs_a = {r["seed"]: r for r in by_strategy.get(s_a, [])}
        recs_b = {r["seed"]: r for r in by_strategy.get(s_b, [])}
        common_seeds = sorted(set(recs_a.keys()) & set(recs_b.keys()))
        pair_key = f"{s_a}_vs_{s_b}"
        paired[pair_key] = {}
        for seed in common_seeds:
            nll_a, toks_a = _load_per_ex(recs_a[seed])
            nll_b, toks_b = _load_per_ex(recs_b[seed])
            assert np.array_equal(toks_a, toks_b), "Held-out target token counts mismatch between paired runs!"
            paired[pair_key][f"seed_{seed}"] = paired_bootstrap_comparison(
                nll_sums_a=nll_a,
                nll_sums_b=nll_b,
                target_token_counts=toks_a,
                sources=sources,
                min_group_size=min_group_size,
                n_resamples=n_resamples,
                confidence_level=conf,
                seed=boot_seed + int(seed),
            )

    # Load selection diagnostics if present
    sel_diag_path = results_dir / "selection_summary.json"
    sel_diag_by_strat: Dict[str, List[Dict[str, Any]]] = {}
    if sel_diag_path.exists():
        sel_summary = json.loads(sel_diag_path.read_text(encoding="utf-8"))
        for entry in sel_summary.get("runs", []):
            strat = entry["strategy"]
            sel_diag_by_strat.setdefault(strat, []).append(entry["diagnostics"])

    hypotheses = evaluate_hypotheses(by_strategy, paired, sel_diag_by_strat)

    agg = {
        "experiment_name": cfg["experiment"]["name"],
        "stage": cfg["experiment"]["stage"],
        "completed_runs": sorted(completed.keys()),
        "summary_by_strategy": summary_by_strategy,
        "paired_comparisons": paired,
        "hypotheses": hypotheses,
    }
    (results_dir / "aggregated_results.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    return agg


def generate_essential_plots(
    cfg: Dict[str, Any],
    results_dir: str | Path,
    cache_dir: str | Path,
) -> List[str]:
    """Generate all essential Section 12 figures strictly from saved experimental JSON/NPY artifacts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    cache_dir = Path(cache_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved_figs: List[str] = []

    stage = cfg["experiment"]["stage"]
    k = cfg["clustering"]["k"]
    budget_frac = cfg["token_budget"]["budget_fraction"]
    subtitle = f"Stage={stage} | k={k} | Budget={int(budget_frac * 100)}% target tokens | Qwen2.5-0.5B LoRA"

    agg_path = results_dir / "aggregated_results.json"
    completed = load_completed_runs(results_dir)
    agg = json.loads(agg_path.read_text(encoding="utf-8")) if agg_path.exists() else None

    strategies = ["random", "cluster_balanced", "diversity_aware"]
    strat_labels = {"random": "A: Random", "cluster_balanced": "B: Cluster-Balanced", "diversity_aware": "C: Diversity-Aware"}
    colors = {"random": "#4C72B0", "cluster_balanced": "#DD8452", "diversity_aware": "#55A868"}

    # Figures 1, 2, 3, 4 require completed fine-tuning/evaluation runs
    if agg and any(s in agg["summary_by_strategy"] for s in strategies):
        summ = agg["summary_by_strategy"]
        r0_ov = summ.get("R0_base", {}).get("overall_nll_mean")
        r1_ov = summ.get("R1_random_3x", {}).get("overall_nll_mean")
        r0_mac = summ.get("R0_base", {}).get("macro_nll_mean")
        r1_mac = summ.get("R1_random_3x", {}).get("macro_nll_mean")

        # Fig 1: Overall held-out NLL by strategy (per seed) + R0/R1 reference lines
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        present = [s for s in strategies if s in summ]
        for xi, s in enumerate(present):
            vals = summ[s]["overall_nll_per_seed"]
            xs = [xi + (j - (len(vals) - 1) / 2.0) * 0.08 for j in range(len(vals))]
            ax.scatter(xs, vals, s=70, color=colors[s], zorder=4, label=f"{strat_labels[s]} (seeds)")
            ax.hlines(np.mean(vals), xi - 0.18, xi + 0.18, colors=colors[s], linewidth=2.5, zorder=5)
        if r0_ov is not None:
            ax.axhline(r0_ov, color="#666666", linestyle="--", linewidth=1.5, label=f"R0 Base ({r0_ov:.4f})")
        if r1_ov is not None:
            ax.axhline(r1_ov, color="#8172B3", linestyle=":", linewidth=1.8, label=f"R1 Random 3x ({r1_ov:.4f})")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([strat_labels[s] for s in present])
        ax.set_ylabel("Overall Held-Out Target-Token NLL (nats/token)")
        ax.set_title(f"Overall Held-Out NLL by Selection Strategy\n{subtitle}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        p1 = fig_dir / "fig1_overall_nll.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=180)
        plt.close(fig)
        saved_figs.append(str(p1))

        # Fig 2: Macro-averaged held-out NLL by strategy (per seed) + R0/R1 reference lines
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for xi, s in enumerate(present):
            vals = summ[s]["macro_nll_per_seed"]
            if not vals:
                continue
            xs = [xi + (j - (len(vals) - 1) / 2.0) * 0.08 for j in range(len(vals))]
            ax.scatter(xs, vals, s=70, color=colors[s], zorder=4, label=f"{strat_labels[s]} (seeds)")
            ax.hlines(np.mean(vals), xi - 0.18, xi + 0.18, colors=colors[s], linewidth=2.5, zorder=5)
        if r0_mac is not None:
            ax.axhline(r0_mac, color="#666666", linestyle="--", linewidth=1.5, label=f"R0 Base ({r0_mac:.4f})")
        if r1_mac is not None:
            ax.axhline(r1_mac, color="#8172B3", linestyle=":", linewidth=1.8, label=f"R1 Random 3x ({r1_mac:.4f})")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([strat_labels[s] for s in present])
        ax.set_ylabel("Macro-Averaged Per-Source Held-Out NLL (nats/token)")
        ax.set_title(f"Macro-Averaged Held-Out NLL by Strategy\n{subtitle}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        p2 = fig_dir / "fig2_macro_nll.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=180)
        plt.close(fig)
        saved_figs.append(str(p2))

        # Fig 3: Per-seed paired difference relative to Random (with paired bootstrap 95% CI)
        paired = agg.get("paired_comparisons", {})
        rel_keys = [("cluster_balanced_vs_random", "B - A (Balanced vs Random)"), ("diversity_aware_vs_random", "C - A (Diversity vs Random)")]
        has_pairs = any(paired.get(k) for k, _ in rel_keys)
        if has_pairs:
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=False)
            for ax, metric_key, title_m in [
                (axes[0], "overall_nll_diff", "Overall NLL Diff vs Random"),
                (axes[1], "macro_nll_diff", "Macro NLL Diff vs Random"),
            ]:
                x_pos = 0
                xticks, xlabels = [], []
                for pkey, plab in rel_keys:
                    for seed_name, comp in sorted(paired.get(pkey, {}).items()):
                        m = comp.get(metric_key)
                        if not m:
                            continue
                        pt = m["point"]
                        err_lo = pt - m["ci_low"]
                        err_hi = m["ci_high"] - pt
                        col = colors["cluster_balanced"] if "cluster_balanced" in pkey else colors["diversity_aware"]
                        ax.errorbar(x_pos, pt, yerr=[[err_lo], [err_hi]], fmt="o", color=col, capsize=4)
                        xticks.append(x_pos)
                        xlabels.append(f"{plab.split()[0]}\n{seed_name}")
                        x_pos += 1
                ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
                ax.set_xticks(xticks)
                ax.set_xticklabels(xlabels, fontsize=8)
                ax.set_ylabel("Paired NLL Difference (nats/token; <0 better)")
                ax.set_title(title_m, fontsize=10)
                ax.grid(axis="y", alpha=0.3)
            fig.suptitle(f"Per-Seed Change Relative to Random (95% Paired Bootstrap CI = Eval Noise Only)\n{subtitle}", fontsize=10)
            p3 = fig_dir / "fig3_paired_diff_vs_random.png"
            fig.tight_layout()
            fig.savefig(p3, dpi=180)
            plt.close(fig)
            saved_figs.append(str(p3))

        # Fig 4: Held-out loss by source with sample counts
        # Average per-source NLL across seeds for each present strategy
        src_stats_ref = next(iter(completed.values()))["eval_metrics"]["per_source"]
        sorted_sources = sorted(src_stats_ref.keys(), key=lambda s: -src_stats_ref[s]["num_examples"])[:15]
        if sorted_sources:
            fig, ax = plt.subplots(figsize=(11, 5.2))
            x = np.arange(len(sorted_sources))
            width = 0.25
            for si, s in enumerate(present):
                recs = [r for r in completed.values() if r["strategy"] == s]
                means = [
                    float(np.mean([r["eval_metrics"]["per_source"][src]["nll"] for r in recs if src in r["eval_metrics"]["per_source"]]))
                    for src in sorted_sources
                ]
                ax.bar(x + (si - (len(present) - 1) / 2.0) * width, means, width=width, color=colors[s], label=strat_labels[s])
            ax.set_xticks(x)
            ax.set_xticklabels([f"{src}\n(n={src_stats_ref[src]['num_examples']})" for src in sorted_sources], rotation=35, ha="right", fontsize=8)
            ax.set_ylabel("Held-Out Target-Token NLL (nats/token)")
            ax.set_title(f"Per-Source Held-Out NLL with Sample Counts\n{subtitle}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            p4 = fig_dir / "fig4_per_source_nll.png"
            fig.tight_layout()
            fig.savefig(p4, dpi=180)
            plt.close(fig)
            saved_figs.append(str(p4))

    # Figures 5, 6, 7: Selection diagnostics & clustering structure (available immediately after Stage 2!)
    sel_path = results_dir / "selection_summary.json"
    if sel_path.exists():
        sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
        # Use seed 0 for clean visual distribution comparison
        seed0_runs = {r["strategy"]: r for r in sel_data.get("runs", []) if r.get("seed") == 0}
        if seed0_runs:
            # Fig 5: Selected-data source distribution by strategy
            all_src = {}
            for r in seed0_runs.values():
                for src, cnt in r["diagnostics"]["source_distribution"].items():
                    all_src[src] = all_src.get(src, 0) + cnt
            top_sources = sorted(all_src.keys(), key=lambda s: -all_src[s])[:12]
            fig, ax = plt.subplots(figsize=(10.5, 5.0))
            x = np.arange(len(top_sources))
            present_s = [s for s in strategies if s in seed0_runs]
            width = 0.25
            for si, s in enumerate(present_s):
                dist = seed0_runs[s]["diagnostics"]["source_distribution"]
                tot = max(1, seed0_runs[s]["diagnostics"]["num_selected_examples"])
                fracs = [100.0 * dist.get(src, 0) / tot for src in top_sources]
                ax.bar(x + (si - (len(present_s) - 1) / 2.0) * width, fracs, width=width, color=colors[s], label=strat_labels[s])
            ax.set_xticks(x)
            ax.set_xticklabels(top_sources, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel("Share of Selected Examples (%)")
            ax.set_title(f"Selected-Data Source Distribution by Strategy (Seed 0)\n{subtitle}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            p5 = fig_dir / "fig5_selected_source_distribution.png"
            fig.tight_layout()
            fig.savefig(p5, dpi=180)
            plt.close(fig)
            saved_figs.append(str(p5))

            # Fig 7: Instruction-length quantiles of selected sets
            fig, ax = plt.subplots(figsize=(7.8, 4.8))
            qs = ["p10", "p50", "p90", "p99"]
            x = np.arange(len(qs))
            width = 0.25
            for si, s in enumerate(present_s):
                il = seed0_runs[s]["diagnostics"]["instruction_length_chars"]
                vals = [il[q] for q in qs]
                ax.bar(x + (si - (len(present_s) - 1) / 2.0) * width, vals, width=width, color=colors[s], label=strat_labels[s])
            ax.set_xticks(x)
            ax.set_xticklabels([q.upper() for q in qs])
            ax.set_ylabel("Instruction Length (characters)")
            ax.set_title(f"Instruction-Length Quantiles of Selected Sets (Seed 0)\n{subtitle}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            p7 = fig_dir / "fig7_instruction_length_distribution.png"
            fig.tight_layout()
            fig.savefig(p7, dpi=180)
            plt.close(fig)
            saved_figs.append(str(p7))

    # Fig 6: Cluster size distribution and cluster coverage
    final_assign_path = cache_dir / "emeans_final_assignments.npy"
    if final_assign_path.exists():
        assigns = np.load(final_assign_path)
        counts = np.bincount(assigns, minlength=int(k))
        sorted_counts = np.sort(counts)[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
        axes[0].plot(np.arange(1, len(sorted_counts) + 1), sorted_counts, linewidth=2, color="#4C72B0")
        axes[0].set_xlabel("Cluster Rank (sorted by size)")
        axes[0].set_ylabel("Number of Candidate Examples")
        axes[0].set_title(f"Pool Cluster-Size Distribution (k={k})")
        axes[0].grid(alpha=0.3)

        if sel_path.exists():
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            seed0_runs = {r["strategy"]: r for r in sel_data.get("runs", []) if r.get("seed") == 0}
            present_s = [s for s in strategies if s in seed0_runs]
            covs = [100.0 * seed0_runs[s]["diagnostics"]["cluster_coverage_fraction"] for s in present_s]
            axes[1].bar([strat_labels[s] for s in present_s], covs, color=[colors[s] for s in present_s])
            axes[1].set_ylabel("Non-Empty Clusters Covered (%)")
            axes[1].set_ylim(0, 105)
            axes[1].set_title("Cluster Coverage by Strategy (Seed 0)")
            axes[1].grid(axis="y", alpha=0.3)
        fig.suptitle(f"E-Means Cluster-Size Distribution & Strategy Coverage\n{subtitle}", fontsize=10)
        p6 = fig_dir / "fig6_cluster_coverage_and_sizes.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=180)
        plt.close(fig)
        saved_figs.append(str(p6))

    # Fig 8 (Optional Appendix): E-Means vs Lloyd sanity check
    lloyd_path = results_dir / "lloyd_sanity_check.json"
    if lloyd_path.exists():
        ld = json.loads(lloyd_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0))
        labels = [f"e-means\n({ld['emeans']['nepochs']} ep)", f"Lloyd k-means\n({ld['lloyd_faiss_kmeans']['niter']} iter)"]
        losses = [ld["emeans"]["mean_final_loss"], ld["lloyd_faiss_kmeans"]["mean_final_loss"]]
        times = [ld["emeans"]["total_time_seconds"], ld["lloyd_faiss_kmeans"]["total_time_seconds"]]
        axes[0].bar(labels, losses, color=["#55A868", "#8C8C8C"])
        axes[0].set_ylabel("Mean Final Clustering Loss")
        axes[0].set_title("Final Objective (Lower is Better)")
        axes[0].grid(axis="y", alpha=0.3)
        axes[1].bar(labels, times, color=["#55A868", "#8C8C8C"])
        axes[1].set_ylabel("Total Wall-Clock Time (seconds)")
        axes[1].set_title("Wall-Clock Runtime")
        axes[1].grid(axis="y", alpha=0.3)
        fig.suptitle(f"Appendix Sanity Check: Official e-means vs Lloyd (n={ld['sample_size']}, k={ld['k']})", fontsize=10)
        p8 = fig_dir / "fig8_appendix_emeans_vs_lloyd.png"
        fig.tight_layout()
        fig.savefig(p8, dpi=180)
        plt.close(fig)
        saved_figs.append(str(p8))

    return saved_figs
