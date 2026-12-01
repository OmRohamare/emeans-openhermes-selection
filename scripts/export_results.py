"""Export aggregated markdown results tables, hypothesis verdicts, and plots strictly from saved artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import aggregate_experiment_results, generate_essential_plots, load_completed_runs
from src.config import ensure_dirs, load_config
from src.data import load_examples_jsonl


def build_markdown_summary(agg: dict, completed: dict) -> str:
    lines = [
        f"# Results Summary: {agg['experiment_name']} (`{agg['stage']}`)",
        "",
        "## Co-Primary Outcomes (Overall & Macro-Averaged Held-Out Target-Token NLL)",
        "",
        "| Strategy / Reference | Runs | Overall NLL (Mean ± SD) | Overall Per-Seed | Macro NLL (Mean ± SD) | Macro Per-Seed |",
        "|---|---:|---|---|---|---|",
    ]
    for strat, s in agg["summary_by_strategy"].items():
        ov_str = f"{s['overall_nll_mean']:.4f} ± {s['overall_nll_std']:.4f}"
        ov_seeds = ", ".join(f"{v:.4f}" for v in s["overall_nll_per_seed"])
        if s["macro_nll_mean"] is not None:
            mac_str = f"{s['macro_nll_mean']:.4f} ± {s['macro_nll_std']:.4f}"
            mac_seeds = ", ".join(f"{v:.4f}" for v in s["macro_nll_per_seed"])
        else:
            mac_str = "N/A"
            mac_seeds = "N/A"
        lines.append(f"| `{strat}` | {s['num_runs']} | {ov_str} | {ov_seeds} | {mac_str} | {mac_seeds} |")

    lines += [
        "",
        "## Paired Differences & Paired Bootstrap 95% CIs",
        "",
        "*Note: Paired bootstrap CIs capture held-out evaluation-set noise only, not training or clustering variance.*",
        "",
        "| Comparison | Seed | Overall NLL Diff (95% CI) | Macro NLL Diff (95% CI) |",
        "|---|---|---|---|",
    ]
    for pair_key, seeds_map in agg.get("paired_comparisons", {}).items():
        for seed_label, comp in sorted(seeds_map.items()):
            od = comp["overall_nll_diff"]
            md = comp.get("macro_nll_diff")
            od_s = f"{od['point']:+.4f} [{od['ci_low']:+.4f}, {od['ci_high']:+.4f}]"
            md_s = f"{md['point']:+.4f} [{md['ci_low']:+.4f}, {md['ci_high']:+.4f}]" if md else "N/A"
            lines.append(f"| `{pair_key}` | `{seed_label}` | {od_s} | {md_s} |")

    lines += [
        "",
        "## Pre-Registered Hypotheses (H1–H4)",
        "",
        "| ID | Hypothesis | Verdict | Evidence |",
        "|---|---|---|---|",
    ]
    for h in agg.get("hypotheses", []):
        lines.append(f"| **{h['id']}** | {h['hypothesis']} | **{h['verdict']}** | {h['evidence']} |")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Export results tables and plots from saved run artifacts")
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--drive-root", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, drive_root=args.drive_root)
    dirs = ensure_dirs(cfg)
    out_dir = dirs["output_dir"]
    cache_dir = dirs["cache_dir"]

    heldout = load_examples_jsonl(cache_dir / "heldout.jsonl")
    completed = load_completed_runs(out_dir)
    agg = aggregate_experiment_results(cfg, heldout, results_dir=out_dir)
    figs = generate_essential_plots(cfg, results_dir=out_dir, cache_dir=cache_dir)

    md = build_markdown_summary(agg, completed)
    md_path = out_dir / "results_summary.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Exported {md_path} and {len(figs)} figures.", flush=True)


if __name__ == "__main__":
    main()
