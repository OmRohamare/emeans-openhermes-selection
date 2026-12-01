"""Run Main Experiment (Stage 4: R0 + 3 strategies x 3 seeds + R1) with Google Drive resume support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_pilot import run_stage2_selection_pilot
from src.analysis import aggregate_experiment_results, generate_essential_plots
from src.config import config_fingerprint, ensure_dirs, load_config
from src.data import load_examples_jsonl
from src.tracking import log_artifact_if_exists, log_metrics_safe, start_tracked_run
from src.train import evaluate_reference_r0, finetune_and_evaluate_run


def run_main_experiment(cfg: dict, force: bool = False, skip_data_prep: bool = False) -> dict:
    dirs = ensure_dirs(cfg)
    out_dir = dirs["output_dir"]
    cache_dir = dirs["cache_dir"]
    ckpt_root = dirs["checkpoints_dir"]

    if not skip_data_prep or not (out_dir / "selection_summary.json").exists():
        run_stage2_selection_pilot(cfg, force=force)

    heldout = load_examples_jsonl(cache_dir / "heldout.jsonl")
    candidates = load_examples_jsonl(cache_dir / "candidates_clean.jsonl")
    manifests_dir = out_dir / "manifests"
    cfg_fp = config_fingerprint(cfg)

    # 1. R0: Base model evaluation (no fine-tuning)
    print("=== Running R0: Base Model Reference ===", flush=True)
    r0_rec = evaluate_reference_r0(cfg, heldout, run_dir=out_dir / "runs" / "R0_base_model", force=force)
    with start_tracked_run(
        cfg,
        run_name="R0_base_model",
        params={"strategy": "R0_base", "run_type": "reference", "config_fingerprint": cfg_fp},
        tags={"run_type": "reference"},
    ):
        log_metrics_safe(
            {
                "overall_nll": r0_rec["eval_metrics"]["overall_nll"],
                "macro_nll": r0_rec["eval_metrics"]["macro_nll"],
                "peak_gpu_memory_gb": r0_rec["peak_gpu_memory_gb"],
            }
        )
        log_artifact_if_exists(out_dir / "runs" / "R0_base_model" / "run_result.json")

    # 2. Main 9 runs: 3 strategies x 3 seeds (resume-safe)
    strategies = list(cfg["selection"]["strategies"])
    seeds = [int(s) for s in cfg["seeds"]["training_seeds"]]
    all_records = {"R0_base_model": r0_rec}

    for seed in seeds:
        for strat in strategies:
            run_label = f"{strat}_seed{seed}"
            mpath = manifests_dir / f"{run_label}.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            train_examples = [candidates[i] for i in manifest["selected_indices"]]

            print(
                f"=== Running {run_label} ({len(train_examples)} examples, "
                f"{manifest['budget_summary']['selected_target_tokens']:,} target tokens) ===",
                flush=True,
            )
            rec = finetune_and_evaluate_run(
                cfg=cfg,
                train_examples=train_examples,
                heldout_examples=heldout,
                run_id_label=run_label,
                strategy=strat,
                seed=seed,
                run_dir=out_dir / "runs" / run_label,
                checkpoint_dir=ckpt_root / run_label,
                run_type="main",
                selection_manifest_path=str(mpath),
                force=force,
            )
            all_records[run_label] = rec

            with start_tracked_run(
                cfg,
                run_name=run_label,
                params={
                    "strategy": strat,
                    "seed": seed,
                    "run_type": "main",
                    "config_fingerprint": cfg_fp,
                    "dataset_revision": cfg["dataset"]["revision"],
                    "dataset_fingerprint": manifest["dataset_fingerprint"],
                    "clustering_seed": cfg["seeds"]["clustering_seed"],
                    "k": cfg["clustering"]["k"],
                    "target_token_budget": manifest["budget_summary"]["target_token_budget"],
                    "selected_target_tokens": manifest["budget_summary"]["selected_target_tokens"],
                    "model_name": cfg["model"]["name"],
                    "model_revision": cfg["model"]["revision"],
                    "dtype": rec["dtype"],
                    "lora_r": cfg["lora"]["r"],
                    "learning_rate": cfg["training"]["learning_rate"],
                },
                tags={"run_type": "main", "strategy": strat},
            ):
                log_metrics_safe(
                    {
                        "train_initial_loss": rec["training_summary"]["initial_loss"],
                        "train_final_loss": rec["training_summary"]["final_loss"],
                        "overall_nll": rec["eval_metrics"]["overall_nll"],
                        "overall_perplexity": rec["eval_metrics"]["overall_perplexity"],
                        "macro_nll": rec["eval_metrics"]["macro_nll"],
                        "train_time_seconds": rec["training_summary"]["train_time_seconds"],
                        "peak_gpu_memory_gb": rec["training_summary"]["peak_gpu_memory_gb"],
                        "num_selected_examples": rec["training_data_counts"]["num_examples"],
                        "supervised_target_tokens": rec["training_data_counts"]["supervised_target_tokens"],
                    }
                )
                log_artifact_if_exists(out_dir / "runs" / run_label / "run_result.json")
                log_artifact_if_exists(mpath)

    # 3. R1: Larger-budget random reference (3x main token budget)
    r1_mpath = manifests_dir / "R1_random_3x_seed0.json"
    r1_manifest = json.loads(r1_mpath.read_text(encoding="utf-8"))
    r1_train = [candidates[i] for i in r1_manifest["selected_indices"]]
    print(
        f"=== Running R1_random_3x_seed0 ({len(r1_train)} examples, "
        f"{r1_manifest['budget_summary']['selected_target_tokens']:,} target tokens) ===",
        flush=True,
    )
    r1_rec = finetune_and_evaluate_run(
        cfg=cfg,
        train_examples=r1_train,
        heldout_examples=heldout,
        run_id_label="R1_random_3x_seed0",
        strategy="R1_random_3x",
        seed=0,
        run_dir=out_dir / "runs" / "R1_random_3x_seed0",
        checkpoint_dir=ckpt_root / "R1_random_3x_seed0",
        run_type="reference",
        selection_manifest_path=str(r1_mpath),
        force=force,
    )
    all_records["R1_random_3x_seed0"] = r1_rec

    with start_tracked_run(
        cfg,
        run_name="R1_random_3x_seed0",
        params={
            "strategy": "R1_random_3x",
            "seed": 0,
            "run_type": "reference",
            "config_fingerprint": cfg_fp,
            "target_token_budget": r1_manifest["budget_summary"]["target_token_budget"],
            "selected_target_tokens": r1_manifest["budget_summary"]["selected_target_tokens"],
        },
        tags={"run_type": "reference"},
    ):
        log_metrics_safe(
            {
                "overall_nll": r1_rec["eval_metrics"]["overall_nll"],
                "macro_nll": r1_rec["eval_metrics"]["macro_nll"],
                "train_time_seconds": r1_rec["training_summary"]["train_time_seconds"],
                "peak_gpu_memory_gb": r1_rec["training_summary"]["peak_gpu_memory_gb"],
            }
        )
        log_artifact_if_exists(out_dir / "runs" / "R1_random_3x_seed0" / "run_result.json")

    # 4. Aggregate & generate plots
    agg = aggregate_experiment_results(cfg, heldout, results_dir=out_dir)
    figs = generate_essential_plots(cfg, results_dir=out_dir, cache_dir=cache_dir)
    print(f"[OK] Main experiment complete. Generated {len(figs)} figures.", flush=True)
    return agg


def main():
    parser = argparse.ArgumentParser(description="Run E-Means Main Experiment (Stage 4)")
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-data-prep", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, drive_root=args.drive_root)
    run_main_experiment(cfg, force=args.force, skip_data_prep=args.skip_data_prep)


if __name__ == "__main__":
    main()
