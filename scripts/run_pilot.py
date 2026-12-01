"""Run Pilot Stages 1, 2, and 3 (Environment Smoke Test, Selection Pilot, Fine-Tuning Pilot)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import aggregate_experiment_results, generate_essential_plots
from src.clustering import (
    evaluate_cluster_source_alignment,
    load_clustering_artifacts,
    run_clustering_stability_check,
    run_lloyd_appendix_sanity_check,
    run_official_emeans,
    save_clustering_artifacts,
)
from src.config import config_fingerprint, detect_runtime, ensure_dirs, load_config
from src.data import (
    dataset_fingerprint,
    filter_semantic_leakage,
    load_examples_jsonl,
    prepare_and_cache_splits,
    save_examples_jsonl,
)
from src.embeddings import extract_or_load_embeddings
from src.selection import (
    compute_pairwise_overlap,
    compute_selection_diagnostics,
    export_inspection_samples,
    make_selector,
)
from src.token_budget import format_and_tokenize_conversation
from src.tracking import log_artifact_if_exists, log_metrics_safe, start_tracked_run, verify_mlflow_recovery
from src.train import evaluate_reference_r0, finetune_and_evaluate_run, load_tokenizer


def run_stage1_smoke(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 1: Environment, tokenizer, official e-means synthetic test, embedding batch, and MLflow recovery."""
    dirs = ensure_dirs(cfg)
    out_dir = dirs["output_dir"]
    cache_dir = dirs["cache_dir"]

    print("=== STAGE 1: Environment & Data Smoke Test ===", flush=True)
    runtime = detect_runtime()
    print(json.dumps(runtime, indent=2), flush=True)

    # 1. Verify Qwen2.5 tokenizer & response-only loss masking on a real multi-turn conversation
    tokenizer, template_src = load_tokenizer(cfg)
    sample_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the derivative of x^2?"},
        {"role": "assistant", "content": "The derivative of x^2 with respect to x is 2x."},
    ]
    tok_check = format_and_tokenize_conversation(sample_msgs, tokenizer)
    unmasked_text = tokenizer.decode([t for t in tok_check["labels"] if t != -100])
    assert "What is the derivative" not in unmasked_text, "Prompt leaked into supervised labels!"
    assert "2x" in unmasked_text, "Assistant response missing from supervised labels!"
    print(
        f"[OK] Tokenizer & response-only mask verified ({template_src}): "
        f"total={tok_check['total_tokens']}, prompt={tok_check['prompt_tokens']}, target={tok_check['target_tokens']}",
        flush=True,
    )

    # 2. Small real embedding batch check with pinned BGE model
    smoke_texts = [
        "Explain how photosynthesis converts light energy into chemical energy.",
        "Write a Python function to compute the nth Fibonacci number using dynamic programming.",
        "Summarize the causes of the French Revolution in three bullet points.",
        "Solve the quadratic equation x^2 - 5x + 6 = 0 step by step.",
    ]
    smoke_ids = [f"smoke_{i}" for i in range(len(smoke_texts))]
    smoke_emb, smoke_emb_meta = extract_or_load_embeddings(
        smoke_texts, smoke_ids, cfg, cache_dir=cache_dir / "smoke", split_name="smoke", force=True
    )
    assert smoke_emb.shape == (4, int(cfg["embeddings"]["dimension"]))
    print(f"[OK] BGE embedding batch verified: shape={smoke_emb.shape}, norms=[{smoke_emb_meta['norm_min']:.4f}, {smoke_emb_meta['norm_max']:.4f}]", flush=True)

    # 3. Official Meta FAIR e-means synthetic data test + train vs final assignment check
    rng = np.random.default_rng(1234)
    syn = rng.standard_normal((2000, 64)).astype("float32")
    syn /= np.linalg.norm(syn, axis=1, keepdims=True)
    em_syn = run_official_emeans(syn, k=20, seed=1234, nepochs=3, spherical=True)
    assert em_syn["stats"]["is_official_emeans"] is True
    assert em_syn["centroids"].shape == (20, 64)
    print(
        f"[OK] Official e-means synthetic test passed: impl={em_syn['stats']['implementation']}, "
        f"train_vs_final_agree={em_syn['stats']['train_vs_final_assignment_agreement']:.4f}, "
        f"empty={em_syn['stats']['empty_clusters']}, time={em_syn['stats']['total_time_seconds']:.3f}s",
        flush=True,
    )

    # 4. MLflow persistence & recovery check
    mlflow_check = verify_mlflow_recovery(cfg, temp_artifact_dir=out_dir / "smoke_artifacts")
    print(f"[OK] MLflow logging & recovery verified: uri={mlflow_check['tracking_uri']}, run_id={mlflow_check['run_id']}", flush=True)

    # 5. OpenHermes-2.5 schema & multi-source smoke check (fast API sample across two offsets,
    #    avoiding buffering the single 1.94 GB openhermes2_5.json array during a quick Stage 1 smoke test)
    import urllib.request
    from src.data import parse_conversation_record, preprocess_and_split_records

    sample_rows = []
    for offset in (0, 500000):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={cfg['dataset']['name']}&config=default&split=train&offset={offset}&length=50"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "emeans-stage1-smoke"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        sample_rows.extend(r["row"] for r in payload.get("rows", []))

    parsed_ok = 0
    for idx, row in enumerate(sample_rows):
        ex, _ = parse_conversation_record(row, raw_index=idx)
        if ex is not None:
            parsed_ok += 1
    assert parsed_ok >= 80, f"Too few valid rows in OpenHermes-2.5 smoke sample ({parsed_ok}/{len(sample_rows)})"

    # Also verify end-to-end split + dedup + token-length filter on this 100-row sample
    h_smoke, c_smoke, s_smoke = preprocess_and_split_records(
        records=sample_rows,
        tokenizer=tokenizer,
        heldout_size=20,
        candidate_pool_size=60,
        split_seed=int(cfg["seeds"]["dataset_split_seed"]),
        max_seq_length=int(cfg["dataset"]["max_seq_length"]),
    )
    assert len(h_smoke) == 20 and len(c_smoke) > 0
    print(
        f"[OK] OpenHermes-2.5 multi-offset smoke check passed: {parsed_ok}/{len(sample_rows)} valid, "
        f"sources={list(s_smoke['heldout_source_counts'].keys())}",
        flush=True,
    )

    report = {
        "stage": "stage1_smoke",
        "status": "passed",
        "config_fingerprint": config_fingerprint(cfg),
        "runtime": runtime,
        "tokenizer_check": {
            "chat_template_source": template_src,
            "total_tokens": tok_check["total_tokens"],
            "prompt_tokens": tok_check["prompt_tokens"],
            "target_tokens": tok_check["target_tokens"],
            "unmasked_preview": unmasked_text,
        },
        "embedding_smoke": smoke_emb_meta,
        "emeans_synthetic_test": em_syn["stats"],
        "mlflow_recovery_check": mlflow_check,
        "openhermes_stream_valid_of_100": parsed_ok,
    }
    (out_dir / "stage1_smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_stage2_selection_pilot(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Stage 2: Build pilot splits, embed, filter semantic leakage, cluster with e-means, and run A/B/C."""
    dirs = ensure_dirs(cfg)
    out_dir = dirs["output_dir"]
    cache_dir = dirs["cache_dir"]

    print("=== STAGE 2: Data, Embeddings, Official E-Means & Selection Pilot ===", flush=True)
    tokenizer, _ = load_tokenizer(cfg)

    # 1. Load & split OpenHermes-2.5 uniformly across full 1M corpus BEFORE embedding/clustering
    heldout, cand_pre, data_stats = prepare_and_cache_splits(cfg, tokenizer, cache_dir=cache_dir, force=force)
    print(
        f"[OK] Splits ready: heldout={len(heldout)} ({data_stats['heldout_target_tokens']:,} target toks), "
        f"candidates_pre_leakage={len(cand_pre)}",
        flush=True,
    )

    # 2. Extract/load BGE embeddings for held-out and pre-leakage candidate pool
    held_emb, held_emb_meta = extract_or_load_embeddings(
        [ex["instruction"] for ex in heldout],
        [ex["example_id"] for ex in heldout],
        cfg,
        cache_dir=cache_dir,
        split_name="heldout",
        force=force,
    )
    cand_pre_emb, cand_emb_meta = extract_or_load_embeddings(
        [ex["instruction"] for ex in cand_pre],
        [ex["example_id"] for ex in cand_pre],
        cfg,
        cache_dir=cache_dir,
        split_name="candidates_pre_leakage",
        force=force,
    )

    # 3. Held-out semantic near-duplicate leakage filter (cosine > 0.95)
    leak_thresh = float(cfg["dataset"].get("leakage_cosine_threshold", 0.95))
    keep_mask, max_sims, leak_stats = filter_semantic_leakage(cand_pre_emb, held_emb, threshold=leak_thresh)
    candidates = [ex for ex, keep in zip(cand_pre, keep_mask.tolist()) if keep]
    cand_emb = np.ascontiguousarray(cand_pre_emb[keep_mask], dtype="float32")
    cand_fp = dataset_fingerprint(candidates)
    save_examples_jsonl(candidates, cache_dir / "candidates_clean.jsonl")
    np.save(cache_dir / "candidates_clean_embeddings.npy", cand_emb)

    leak_stats["candidates_clean_fingerprint"] = cand_fp
    (out_dir / "leakage_filter_stats.json").write_text(json.dumps(leak_stats, indent=2), encoding="utf-8")
    print(
        f"[OK] Semantic leakage filter (cos>{leak_thresh}): removed={leak_stats['removed_semantic_near_duplicates']} "
        f"({leak_stats['removed_fraction']*100:.2f}%), clean_pool={len(candidates)}",
        flush=True,
    )

    # 4. Official e-means clustering (fixed clustering_seed shared by all strategies & training seeds)
    clust_cfg = cfg["clustering"]
    k = int(clust_cfg["k"])
    clustering_seed = int(cfg["seeds"]["clustering_seed"])

    clust_res = None if force else load_clustering_artifacts(cache_dir, prefix="emeans")
    if clust_res is None or len(clust_res["final_assignments"]) != len(candidates):
        clust_res = run_official_emeans(
            cand_emb,
            k=k,
            seed=clustering_seed,
            nepochs=float(clust_cfg.get("nepochs", 5)),
            spherical=bool(clust_cfg.get("spherical", True)),
            batch_law=str(clust_cfg.get("batch_law", "auto")),
            assignment_backend=str(clust_cfg.get("assignment_backend", "auto")),
        )
        save_clustering_artifacts(clust_res, cache_dir, prefix="emeans")

    # Quantify whether clusters recover source/category structure (NMI, ARI, purity)
    src_align = evaluate_cluster_source_alignment(
        clust_res["final_assignments"], [ex["source"] for ex in candidates], label_name="source"
    )
    cat_align = evaluate_cluster_source_alignment(
        clust_res["final_assignments"], [ex["category"] for ex in candidates], label_name="category"
    )
    clust_res["stats"]["source_alignment"] = src_align
    clust_res["stats"]["category_alignment"] = cat_align
    (out_dir / "clustering_stats.json").write_text(json.dumps(clust_res["stats"], indent=2), encoding="utf-8")
    print(
        f"[OK] Official e-means (k={k}): impl={clust_res['stats']['implementation']}, "
        f"empty={clust_res['stats']['empty_clusters']}, train_vs_final_agree={clust_res['stats']['train_vs_final_assignment_agreement']:.4f}, "
        f"source NMI={src_align['nmi']:.4f}, ARI={src_align['ari']:.4f}, purity={src_align['purity']:.4f}",
        flush=True,
    )

    # 5. Clustering stability check across 3 clustering seeds (no fine-tuning)
    stab_path = out_dir / "clustering_stability.json"
    if not force and stab_path.exists():
        stab_res = json.loads(stab_path.read_text(encoding="utf-8"))
    else:
        stab_res = run_clustering_stability_check(
            cand_emb,
            k=k,
            seeds=cfg["seeds"]["clustering_stability_seeds"],
            nepochs=float(clust_cfg.get("nepochs", 5)),
            spherical=bool(clust_cfg.get("spherical", True)),
            batch_law=str(clust_cfg.get("batch_law", "auto")),
        )
        stab_path.write_text(json.dumps(stab_res, indent=2), encoding="utf-8")
    print(f"[OK] Clustering stability check (3 seeds): mean pairwise ARI={stab_res['mean_pairwise_ari']:.4f}", flush=True)

    # 6. Optional appendix sanity check: e-means vs Lloyd k-means on fixed sample
    lloyd_path = out_dir / "lloyd_sanity_check.json"
    if not force and lloyd_path.exists():
        lloyd_res = json.loads(lloyd_path.read_text(encoding="utf-8"))
    else:
        lloyd_res = run_lloyd_appendix_sanity_check(
            cand_emb,
            k=k,
            seed=clustering_seed,
            sample_size=int(clust_cfg.get("lloyd_sanity_sample_size", 5000)),
            emeans_nepochs=float(clust_cfg.get("nepochs", 5)),
            lloyd_niter=int(clust_cfg.get("lloyd_niter", 25)),
            spherical=bool(clust_cfg.get("spherical", True)),
        )
        lloyd_path.write_text(json.dumps(lloyd_res, indent=2), encoding="utf-8")
    print(
        f"[OK] Appendix Lloyd sanity check: emeans_loss={lloyd_res['emeans']['mean_final_loss']:.4f} "
        f"({lloyd_res['emeans']['total_time_seconds']:.2f}s) vs lloyd_loss={lloyd_res['lloyd_faiss_kmeans']['mean_final_loss']:.4f} "
        f"({lloyd_res['lloyd_faiss_kmeans']['total_time_seconds']:.2f}s)",
        flush=True,
    )

    # 7. Token budget calculation & selection across all 3 strategies x 3 seeds + R1 (3x random)
    target_toks = np.asarray([ex["target_tokens"] for ex in candidates], dtype="int64")
    prompt_toks = np.asarray([ex["prompt_tokens"] for ex in candidates], dtype="int64")
    instr_lens = np.asarray([ex["instruction_chars"] for ex in candidates], dtype="int64")
    cand_indices = np.arange(len(candidates), dtype="int64")

    pool_total_target_tokens = int(target_toks.sum())
    budget_frac = float(cfg["token_budget"]["budget_fraction"])
    target_token_budget = int(cfg["token_budget"].get("target_token_budget") or round(pool_total_target_tokens * budget_frac))
    r1_budget = int(round(target_token_budget * float(cfg["token_budget"].get("r1_budget_multiplier", 3.0))))
    policy = str(cfg["token_budget"].get("final_example_policy", "stop_before_exceeding"))

    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    selection_runs: List[Dict[str, Any]] = []
    seed0_id_sets: Dict[str, List[str]] = {}

    strategies = list(cfg["selection"]["strategies"])
    training_seeds = [int(s) for s in cfg["seeds"]["training_seeds"]]

    for strat in strategies:
        selector = make_selector(strat, cfg)
        for seed in training_seeds:
            res, smeta = selector.select(
                candidate_indices=cand_indices,
                target_tokens=target_toks,
                prompt_tokens=prompt_toks,
                target_token_budget=target_token_budget,
                seed=seed,
                final_assignments=clust_res["final_assignments"],
                embeddings=cand_emb,
                centroid_distances=clust_res["centroid_distances"],
                instruction_lengths=instr_lens,
                final_example_policy=policy,
            )
            # Determinism verification on seed 0
            if seed == training_seeds[0]:
                res_check, _ = selector.select(
                    candidate_indices=cand_indices,
                    target_tokens=target_toks,
                    prompt_tokens=prompt_toks,
                    target_token_budget=target_token_budget,
                    seed=seed,
                    final_assignments=clust_res["final_assignments"],
                    embeddings=cand_emb,
                    centroid_distances=clust_res["centroid_distances"],
                    instruction_lengths=instr_lens,
                    final_example_policy=policy,
                )
                assert res.selected_indices == res_check.selected_indices, f"Non-deterministic selector: {strat}"

            diag = compute_selection_diagnostics(
                selected_indices=res.selected_indices,
                candidates=candidates,
                final_assignments=clust_res["final_assignments"],
                centroid_distances=clust_res["centroid_distances"],
                embeddings=cand_emb,
                k=k,
            )
            selected_ids = [candidates[i]["example_id"] for i in res.selected_indices]
            if seed == training_seeds[0]:
                seed0_id_sets[strat] = selected_ids

            manifest = {
                "run_id_label": f"{strat}_seed{seed}",
                "run_type": "main",
                "strategy": strat,
                "seed": seed,
                "dataset_fingerprint": cand_fp,
                "clustering_seed": clustering_seed,
                "budget_summary": res.to_summary_dict(),
                "selector_meta": smeta,
                "diagnostics": diag,
                "selected_indices": res.selected_indices,
                "selected_example_ids": selected_ids,
            }
            mpath = manifests_dir / f"{strat}_seed{seed}.json"
            mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            selection_runs.append(
                {
                    "run_id_label": f"{strat}_seed{seed}",
                    "strategy": strat,
                    "seed": seed,
                    "manifest_path": str(mpath),
                    "budget_summary": res.to_summary_dict(),
                    "diagnostics": diag,
                }
            )

            # Export Strategy C seed 0 samples for manual quality inspection
            if strat == "diversity_aware" and seed == training_seeds[0]:
                export_inspection_samples(
                    selected_indices=res.selected_indices,
                    candidates=candidates,
                    final_assignments=clust_res["final_assignments"],
                    centroid_distances=clust_res["centroid_distances"],
                    output_path=out_dir / "strategy_c_inspection_samples.json",
                    num_samples=25,
                    seed=0,
                )

    # Build R1 reference manifest (3x token budget, uniform random, seed 0)
    r1_selector = make_selector("random", cfg)
    r1_res, r1_meta = r1_selector.select(
        candidate_indices=cand_indices,
        target_tokens=target_toks,
        prompt_tokens=prompt_toks,
        target_token_budget=r1_budget,
        seed=0,
        final_example_policy=policy,
    )
    r1_diag = compute_selection_diagnostics(
        selected_indices=r1_res.selected_indices,
        candidates=candidates,
        final_assignments=clust_res["final_assignments"],
        centroid_distances=clust_res["centroid_distances"],
        embeddings=cand_emb,
        k=k,
    )
    r1_manifest = {
        "run_id_label": "R1_random_3x_seed0",
        "run_type": "reference",
        "strategy": "R1_random_3x",
        "seed": 0,
        "dataset_fingerprint": cand_fp,
        "budget_summary": r1_res.to_summary_dict(),
        "selector_meta": r1_meta,
        "diagnostics": r1_diag,
        "selected_indices": r1_res.selected_indices,
        "selected_example_ids": [candidates[i]["example_id"] for i in r1_res.selected_indices],
    }
    (manifests_dir / "R1_random_3x_seed0.json").write_text(json.dumps(r1_manifest, indent=2), encoding="utf-8")

    overlaps = compute_pairwise_overlap(seed0_id_sets)
    summary = {
        "stage": cfg["experiment"]["stage"],
        "pool_clean_examples": len(candidates),
        "pool_total_target_tokens": pool_total_target_tokens,
        "budget_fraction": budget_frac,
        "target_token_budget": target_token_budget,
        "r1_target_token_budget": r1_budget,
        "pairwise_overlap_seed0": overlaps,
        "runs": selection_runs,
        "r1_budget_summary": r1_res.to_summary_dict(),
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Log Stage 2 selection & clustering summary to MLflow
    with start_tracked_run(
        cfg,
        run_name=f"{cfg['experiment']['stage']}_selection_and_clustering",
        params={
            "stage": cfg["experiment"]["stage"],
            "dataset_revision": cfg["dataset"]["revision"],
            "pool_clean_examples": len(candidates),
            "k": k,
            "clustering_seed": clustering_seed,
            "budget_fraction": budget_frac,
            "target_token_budget": target_token_budget,
            "emeans_impl": clust_res["stats"]["implementation"],
        },
        tags={"run_type": "selection_and_clustering"},
    ):
        log_metrics_safe(
            {
                "leakage_removed_count": leak_stats["removed_semantic_near_duplicates"],
                "clustering_empty_clusters": clust_res["stats"]["empty_clusters"],
                "clustering_train_vs_final_agree": clust_res["stats"]["train_vs_final_assignment_agreement"],
                "clustering_stability_mean_ari": stab_res["mean_pairwise_ari"],
                "cluster_source_nmi": src_align["nmi"],
                "cluster_source_ari": src_align["ari"],
                "cluster_source_purity": src_align["purity"],
            }
        )
        log_artifact_if_exists(out_dir / "selection_summary.json")
        log_artifact_if_exists(out_dir / "clustering_stats.json")
        log_artifact_if_exists(out_dir / "leakage_filter_stats.json")
        log_artifact_if_exists(out_dir / "strategy_c_inspection_samples.json")

    generate_essential_plots(cfg, results_dir=out_dir, cache_dir=cache_dir)
    print("[OK] Stage 2 selection pilot & diagnostics complete. Pairwise seed-0 Jaccard overlaps:", flush=True)
    for k_ov, v_ov in overlaps.items():
        print(f"   {k_ov}: jaccard={v_ov['jaccard']:.4f} (intersection={v_ov['intersection']})", flush=True)
    return summary


def run_stage3_finetune_pilot(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Stage 3: Short fine-tuning pilot verifying loss decrease, reload exactness, eval, and cost estimate."""
    dirs = ensure_dirs(cfg)
    out_dir = dirs["output_dir"]
    cache_dir = dirs["cache_dir"]
    ckpt_root = dirs["checkpoints_dir"]

    print("=== STAGE 3: Fine-Tuning Pilot (R0 + Short LoRA Pilot + Cost Estimate) ===", flush=True)
    heldout = load_examples_jsonl(cache_dir / "heldout.jsonl")
    candidates = load_examples_jsonl(cache_dir / "candidates_clean.jsonl")

    # Use a fast subset of held-out for Stage 3 local/pilot sanity if configured, else full pilot held-out
    eval_heldout = heldout

    # 1. R0 base model evaluation
    r0_rec = evaluate_reference_r0(cfg, eval_heldout, run_dir=out_dir / "runs" / "R0_base_model", force=force)
    print(
        f"[OK] R0 Base Model eval: overall_nll={r0_rec['eval_metrics']['overall_nll']:.4f} "
        f"(ppl={r0_rec['eval_metrics']['overall_perplexity']:.2f}), "
        f"macro_nll={r0_rec['eval_metrics']['macro_nll']}, peak_mem={r0_rec['peak_gpu_memory_gb']} GB",
        flush=True,
    )

    # 2. Short fixed-budget fine-tuning pilot (Strategy A and Strategy B on seed 0)
    ft_budget = int(cfg["token_budget"].get("finetune_pilot_token_budget", 25000))
    pilot_runs_out = {}

    for strat in ("random", "cluster_balanced"):
        manifest = json.loads((out_dir / "manifests" / f"{strat}_seed0.json").read_text(encoding="utf-8"))
        # Slice prefix of selected indices to match the short Stage 3 fine-tuning pilot budget identically
        short_indices: List[int] = []
        acc_toks = 0
        for idx in manifest["selected_indices"]:
            t = int(candidates[idx]["target_tokens"])
            if acc_toks + t > ft_budget:
                break
            short_indices.append(idx)
            acc_toks += t

        train_examples = [candidates[i] for i in short_indices]
        run_label = f"pilot_{strat}_seed0"
        rec = finetune_and_evaluate_run(
            cfg=cfg,
            train_examples=train_examples,
            heldout_examples=eval_heldout,
            run_id_label=run_label,
            strategy=strat,
            seed=0,
            run_dir=out_dir / "runs" / run_label,
            checkpoint_dir=ckpt_root / run_label,
            run_type="pilot",
            selection_manifest_path=str(out_dir / "manifests" / f"{strat}_seed0.json"),
            force=force,
        )
        pilot_runs_out[strat] = rec

        with start_tracked_run(
            cfg,
            run_name=run_label,
            params={
                "stage": "stage3_finetune_pilot",
                "strategy": strat,
                "seed": 0,
                "supervised_target_tokens": rec["training_data_counts"]["supervised_target_tokens"],
                "num_examples": rec["training_data_counts"]["num_examples"],
                "model_revision": cfg["model"]["revision"],
                "dtype": rec["dtype"],
            },
            tags={"run_type": "pilot"},
        ):
            log_metrics_safe(
                {
                    "train_initial_loss": rec["training_summary"]["initial_loss"],
                    "train_final_loss": rec["training_summary"]["final_loss"],
                    "overall_nll": rec["eval_metrics"]["overall_nll"],
                    "macro_nll": rec["eval_metrics"]["macro_nll"],
                    "train_time_seconds": rec["training_summary"]["train_time_seconds"],
                    "peak_gpu_memory_gb": rec["training_summary"]["peak_gpu_memory_gb"],
                }
            )
            log_artifact_if_exists(out_dir / "runs" / run_label / "run_result.json")

        print(
            f"[OK] {run_label}: loss {rec['training_summary']['initial_loss']:.4f} -> "
            f"{rec['training_summary']['final_loss']:.4f} (decreased={rec['training_summary']['loss_decreased']}), "
            f"reload_diff={rec['checkpoint_reload_verification']['abs_diff']:.2e}, "
            f"overall_nll={rec['eval_metrics']['overall_nll']:.4f}, macro_nll={rec['eval_metrics']['macro_nll']}, "
            f"train_time={rec['training_summary']['train_time_seconds']:.1f}s, peak_mem={rec['training_summary']['peak_gpu_memory_gb']} GB",
            flush=True,
        )

    # 3. Estimate main-experiment compute cost from measured Stage 3 tokens/sec
    ref_run = pilot_runs_out["random"]
    pilot_toks = ref_run["training_data_counts"]["supervised_target_tokens"]
    pilot_train_sec = max(0.1, ref_run["training_summary"]["train_time_seconds"])
    toks_per_sec = pilot_toks / pilot_train_sec

    # Extrapolate to main experiment: 150k pool (~220 avg target tokens -> ~33M pool target tokens -> 15% = ~5M tokens/run)
    avg_target_per_ex = float(np.mean([ex["target_tokens"] for ex in candidates]))
    est_main_pool_toks = 150_000 * avg_target_per_ex
    est_main_run_toks = est_main_pool_toks * 0.15
    est_total_train_toks = est_main_run_toks * (9 + 3)  # 9 main runs + R1 (3x)
    est_hours_current_gpu = (est_total_train_toks / toks_per_sec) / 3600.0

    cost_estimate = {
        "measured_gpu": ref_run["runtime"]["gpu_name"],
        "measured_peak_vram_gb": ref_run["training_summary"]["peak_gpu_memory_gb"],
        "measured_pilot_supervised_tokens": pilot_toks,
        "measured_pilot_train_seconds": round(pilot_train_sec, 2),
        "measured_supervised_tokens_per_second": round(toks_per_sec, 1),
        "avg_target_tokens_per_example": round(avg_target_per_ex, 2),
        "estimated_main_150k_pool_target_tokens": int(round(est_main_pool_toks)),
        "estimated_main_single_run_target_tokens_15pct": int(round(est_main_run_toks)),
        "estimated_total_main_plus_r1_train_tokens": int(round(est_total_train_toks)),
        "estimated_hours_on_measured_gpu": round(est_hours_current_gpu, 2),
        "note": (
            "Extrapolation assumes linear scaling with supervised tokens on the measured GPU; "
            "Colab A100 (40/80GB) or H100 with batch_size=4 is typically 6x-15x faster than a 4GB laptop GPU."
        ),
    }
    (out_dir / "stage3_cost_estimate.json").write_text(json.dumps(cost_estimate, indent=2), encoding="utf-8")

    # Aggregate pilot results & regenerate plots
    agg = aggregate_experiment_results(cfg, eval_heldout, results_dir=out_dir)
    figs = generate_essential_plots(cfg, results_dir=out_dir, cache_dir=cache_dir)
    print(f"[OK] Stage 3 complete. Generated {len(figs)} plots. Cost estimate saved.", flush=True)
    return {"r0": r0_rec, "pilot_runs": pilot_runs_out, "cost_estimate": cost_estimate, "aggregated": agg}


def main():
    parser = argparse.ArgumentParser(description="Run E-Means Pilot Stages 1-3")
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config")
    parser.add_argument("--drive-root", default=None, help="Optional Google Drive persistence directory")
    parser.add_argument("--stage", choices=["stage1", "stage2", "stage3", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="Recompute cached artifacts")
    args = parser.parse_args()

    cfg = load_config(args.config, drive_root=args.drive_root)
    if args.stage in ("stage1", "all"):
        run_stage1_smoke(cfg)
    if args.stage in ("stage2", "all"):
        run_stage2_selection_pilot(cfg, force=args.force)
    if args.stage in ("stage3", "all"):
        run_stage3_finetune_pilot(cfg, force=args.force)


if __name__ == "__main__":
    main()
