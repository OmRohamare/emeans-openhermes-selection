"""Held-out NLL evaluation (overall & macro-averaged), paired bootstrap CIs, and IFEval wrapper."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .token_budget import format_and_tokenize_conversation


def compute_metrics_from_per_example_nll(
    nll_sums: np.ndarray,
    target_token_counts: np.ndarray,
    sources: Sequence[str],
    categories: Sequence[str],
    instruction_lengths: Sequence[int],
    min_group_size: int = 200,
    length_buckets: Sequence[int] = (0, 64, 128, 256, 512, 1024),
) -> Dict[str, Any]:
    """Compute co-primary metrics (overall & macro-averaged NLL) and breakdowns from per-example NLL sums.

    Note:
    - Overall NLL is exact token-weighted NLL across all supervised target tokens:
      ``sum(nll_sums) / sum(target_token_counts)``.
    - Macro-averaged NLL is the unweighted mean of per-source token-weighted NLL over all
      ``source`` groups with ``num_examples >= min_group_size``. Groups below ``min_group_size``
      are explicitly marked ``sufficient: False`` and excluded from the macro mean.
    """
    nll_sums = np.asarray(nll_sums, dtype="float64")
    tok_counts = np.asarray(target_token_counts, dtype="int64")
    if len(nll_sums) == 0 or tok_counts.sum() <= 0:
        raise ValueError("Cannot compute NLL metrics with zero supervised tokens.")

    total_nll = float(nll_sums.sum())
    total_tokens = int(tok_counts.sum())
    overall_nll = total_nll / float(total_tokens)
    overall_ppl = float(math.exp(min(overall_nll, 50.0)))

    def _group_breakdown(group_labels: Sequence[str]) -> Tuple[Dict[str, Dict[str, Any]], List[float], List[str], List[str]]:
        by_group: Dict[str, List[int]] = defaultdict(list)
        for idx, g in enumerate(group_labels):
            by_group[str(g)].append(idx)

        table: Dict[str, Dict[str, Any]] = {}
        sufficient_nlls: List[float] = []
        sufficient_groups: List[str] = []
        insufficient_groups: List[str] = []

        for g in sorted(by_group.keys()):
            idxs = np.asarray(by_group[g], dtype="int64")
            g_examples = int(len(idxs))
            g_tokens = int(tok_counts[idxs].sum())
            g_nll = float(nll_sums[idxs].sum() / max(1, g_tokens))
            sufficient = g_examples >= min_group_size and g_tokens > 0
            table[g] = {
                "num_examples": g_examples,
                "num_target_tokens": g_tokens,
                "nll": round(g_nll, 6),
                "perplexity": round(float(math.exp(min(g_nll, 50.0))), 4),
                "sufficient": bool(sufficient),
                "status": "sufficient" if sufficient else f"insufficient (<{min_group_size})",
            }
            if sufficient:
                sufficient_nlls.append(g_nll)
                sufficient_groups.append(g)
            else:
                insufficient_groups.append(g)
        return table, sufficient_nlls, sufficient_groups, insufficient_groups

    per_source, suff_src_nlls, suff_src_names, insuff_src_names = _group_breakdown(sources)
    per_category, suff_cat_nlls, suff_cat_names, insuff_cat_names = _group_breakdown(categories)

    macro_nll = float(np.mean(suff_src_nlls)) if suff_src_nlls else None
    macro_ppl = float(math.exp(min(macro_nll, 50.0))) if macro_nll is not None else None
    macro_category_nll = float(np.mean(suff_cat_nlls)) if suff_cat_nlls else None

    # Instruction-length bucket breakdown (character length)
    lens = np.asarray(list(instruction_lengths), dtype="int64")
    buckets = list(length_buckets)
    per_length_bucket: Dict[str, Dict[str, Any]] = {}
    for i in range(len(buckets)):
        lo = buckets[i]
        hi = buckets[i + 1] if i + 1 < len(buckets) else None
        if hi is not None:
            mask = (lens >= lo) & (lens < hi)
            label = f"{lo}-{hi}"
        else:
            mask = lens >= lo
            label = f"{lo}+"
        cnt = int(mask.sum())
        if cnt > 0:
            b_tok = int(tok_counts[mask].sum())
            b_nll = float(nll_sums[mask].sum() / max(1, b_tok))
            per_length_bucket[label] = {
                "num_examples": cnt,
                "num_target_tokens": b_tok,
                "nll": round(b_nll, 6),
            }
        else:
            per_length_bucket[label] = {"num_examples": 0, "num_target_tokens": 0, "nll": None}

    return {
        "num_examples": int(len(nll_sums)),
        "num_target_tokens": total_tokens,
        "overall_nll": round(overall_nll, 6),
        "overall_perplexity": round(overall_ppl, 4),
        "macro_nll": round(macro_nll, 6) if macro_nll is not None else None,
        "macro_perplexity": round(macro_ppl, 4) if macro_ppl is not None else None,
        "macro_category_nll": round(macro_category_nll, 6) if macro_category_nll is not None else None,
        "min_group_size": int(min_group_size),
        "sufficient_sources": suff_src_names,
        "insufficient_sources": insuff_src_names,
        "num_sufficient_sources": len(suff_src_names),
        "per_source": per_source,
        "per_category": per_category,
        "per_length_bucket": per_length_bucket,
    }


def paired_bootstrap_comparison(
    nll_sums_a: np.ndarray,
    nll_sums_b: np.ndarray,
    target_token_counts: np.ndarray,
    sources: Sequence[str],
    min_group_size: int = 200,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired bootstrap over held-out examples for difference ``(A - B)`` on overall and macro NLL.

    IMPORTANT (Seed / Uncertainty Semantics):
    This paired bootstrap resamples held-out examples ONLY. It quantifies evaluation-set
    uncertainty, NOT training seed variance or clustering variance.
    """
    a = np.asarray(nll_sums_a, dtype="float64")
    b = np.asarray(nll_sums_b, dtype="float64")
    toks = np.asarray(target_token_counts, dtype="float64")
    if not (len(a) == len(b) == len(toks) == len(sources)):
        raise ValueError("Paired bootstrap inputs must have identical length.")

    n = len(a)
    src_arr = np.asarray([str(s) for s in sources])
    unique_sources, inv = np.unique(src_arr, return_inverse=True)
    src_counts = np.bincount(inv)
    suff_mask = src_counts >= min_group_size
    suff_src_ids = np.flatnonzero(suff_mask)

    # Point estimates
    point_overall_a = float(a.sum() / toks.sum())
    point_overall_b = float(b.sum() / toks.sum())
    point_overall_diff = point_overall_a - point_overall_b

    def _macro_diff_for_weights(weights: np.ndarray) -> Optional[float]:
        if len(suff_src_ids) == 0:
            return None
        diffs: List[float] = []
        for sid in suff_src_ids:
            m = inv == sid
            w_tok = float(np.dot(weights[m], toks[m]))
            if w_tok <= 0:
                continue
            loss_a = float(np.dot(weights[m], a[m]) / w_tok)
            loss_b = float(np.dot(weights[m], b[m]) / w_tok)
            diffs.append(loss_a - loss_b)
        return float(np.mean(diffs)) if diffs else None

    ones = np.ones(n, dtype="float64")
    point_macro_diff = _macro_diff_for_weights(ones)

    rng = np.random.default_rng(seed)
    boot_overall = np.empty(n_resamples, dtype="float64")
    boot_macro: List[float] = []

    # Pre-group indices per sufficient source for fast vectorized resampling
    group_indices = [np.flatnonzero(inv == sid) for sid in suff_src_ids]

    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        counts = np.bincount(idx, minlength=n).astype("float64")
        tot_tok = float(np.dot(counts, toks))
        boot_overall[r] = float(np.dot(counts, a - b) / max(1.0, tot_tok))

        if group_indices:
            g_diffs = []
            for g_idx in group_indices:
                w = counts[g_idx]
                g_tok = float(np.dot(w, toks[g_idx]))
                if g_tok > 0:
                    g_diffs.append(float(np.dot(w, a[g_idx] - b[g_idx]) / g_tok))
            if g_diffs:
                boot_macro.append(float(np.mean(g_diffs)))

    alpha = 1.0 - confidence_level
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    ov_lo, ov_hi = float(np.quantile(boot_overall, lo_q)), float(np.quantile(boot_overall, hi_q))
    result: Dict[str, Any] = {
        "n_examples": int(n),
        "n_resamples": int(n_resamples),
        "confidence_level": float(confidence_level),
        "bootstrap_seed": int(seed),
        "uncertainty_scope": "evaluation_set_noise_only",
        "overall_nll_diff": {
            "point": round(point_overall_diff, 6),
            "ci_low": round(ov_lo, 6),
            "ci_high": round(ov_hi, 6),
            "excludes_zero": bool(ov_hi < 0.0 or ov_lo > 0.0),
            "is_negative_and_excludes_zero": bool(point_overall_diff < 0.0 and ov_hi < 0.0),
        },
        "macro_nll_diff": None,
    }

    if point_macro_diff is not None and len(boot_macro) > 0:
        bm = np.asarray(boot_macro, dtype="float64")
        m_lo, m_hi = float(np.quantile(bm, lo_q)), float(np.quantile(bm, hi_q))
        result["macro_nll_diff"] = {
            "point": round(point_macro_diff, 6),
            "ci_low": round(m_lo, 6),
            "ci_high": round(m_hi, 6),
            "excludes_zero": bool(m_hi < 0.0 or m_lo > 0.0),
            "is_negative_and_excludes_zero": bool(point_macro_diff < 0.0 and m_hi < 0.0),
            "num_sufficient_sources": int(len(suff_src_ids)),
        }
    return result


def evaluate_model_on_heldout(
    model: Any,
    tokenizer: Any,
    heldout_examples: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Run deterministic held-out NLL evaluation with identical response-only loss masking."""
    import torch
    import torch.nn.functional as F

    max_seq_len = int(cfg["token_budget"]["max_seq_length"])
    bs = int(batch_size or cfg["training"].get("eval_batch_size", 4))
    chunk_tokens = int(cfg["training"].get("loss_chunk_tokens", 512))
    min_group_size = int(cfg["dataset"]["min_group_size"])
    length_buckets = cfg["evaluation"].get("length_buckets", [0, 64, 128, 256, 512, 1024])

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    device = next(model.parameters()).device
    model.eval()

    tokenized = [
        format_and_tokenize_conversation(ex["messages"], tokenizer, max_seq_length=max_seq_len, truncate=True)
        for ex in heldout_examples
    ]

    n = len(tokenized)
    per_ex_nll_sum = np.zeros(n, dtype="float64")
    per_ex_tok_count = np.zeros(n, dtype="int64")

    # Sort by sequence length for minimal padding waste; restore exact original indices below.
    length_order = sorted(range(n), key=lambda i: len(tokenized[i]["input_ids"]))

    # Use backbone + chunked lm_head projection on supervised positions only:
    # avoids materializing [B, L, 151936] FP32 logits inside transformers 4.46 Qwen2ForCausalLM.forward.
    core_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(core_model, "model", None)
    lm_head = getattr(core_model, "lm_head", None)
    use_chunked_head = backbone is not None and lm_head is not None

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n, bs):
            batch_orig_idxs = length_order[start : start + bs]
            batch = [tokenized[i] for i in batch_orig_idxs]
            max_len = max(len(item["input_ids"]) for item in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)

            for i, item in enumerate(batch):
                L = len(item["input_ids"])
                input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
                attention_mask[i, :L] = 1
                labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long, device=device)

            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100

            if use_chunked_head:
                hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)[0][:, :-1, :]
                for i, orig_idx in enumerate(batch_orig_idxs):
                    vm = valid_mask[i]
                    cnt = int(vm.sum().item())
                    if cnt > 0:
                        pos_idx = torch.nonzero(vm, as_tuple=False).squeeze(-1)
                        ex_nll = 0.0
                        for c0 in range(0, cnt, chunk_tokens):
                            sl = pos_idx[c0 : c0 + chunk_tokens]
                            tok_logits = lm_head(hidden[i, sl, :]).float()
                            tok_targets = shift_labels[i, sl]
                            ex_nll += float(F.cross_entropy(tok_logits, tok_targets, reduction="sum").item())
                    else:
                        ex_nll = 0.0
                    per_ex_nll_sum[orig_idx] = ex_nll
                    per_ex_tok_count[orig_idx] = cnt
                del hidden
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                shift_logits = outputs.logits[:, :-1, :]
                for i, orig_idx in enumerate(batch_orig_idxs):
                    vm = valid_mask[i]
                    cnt = int(vm.sum().item())
                    if cnt > 0:
                        pos_idx = torch.nonzero(vm, as_tuple=False).squeeze(-1)
                        ex_nll = 0.0
                        for c0 in range(0, cnt, 128):
                            sl = pos_idx[c0 : c0 + 128]
                            tok_logits = shift_logits[i, sl, :].float()
                            tok_targets = shift_labels[i, sl]
                            ex_nll += float(F.cross_entropy(tok_logits, tok_targets, reduction="sum").item())
                    else:
                        ex_nll = 0.0
                    per_ex_nll_sum[orig_idx] = ex_nll
                    per_ex_tok_count[orig_idx] = cnt
                del outputs, shift_logits

            del shift_labels, valid_mask, input_ids, attention_mask, labels

    elapsed = time.perf_counter() - t0
    metrics = compute_metrics_from_per_example_nll(
        nll_sums=per_ex_nll_sum,
        target_token_counts=per_ex_tok_count,
        sources=[ex["source"] for ex in heldout_examples],
        categories=[ex["category"] for ex in heldout_examples],
        instruction_lengths=[ex["instruction_chars"] for ex in heldout_examples],
        min_group_size=min_group_size,
        length_buckets=length_buckets,
    )
    metrics["eval_time_seconds"] = round(elapsed, 3)

    return {
        "metrics": metrics,
        "example_ids": [ex["example_id"] for ex in heldout_examples],
        "per_example_nll_sum": per_ex_nll_sum,
        "per_example_target_tokens": per_ex_tok_count,
    }


def run_ifeval_if_available(
    model_name: str,
    model_revision: str,
    adapter_path: Optional[str | Path],
    output_dir: str | Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run IFEval via EleutherAI lm-evaluation-harness if installed; otherwise record unavailability cleanly."""
    try:
        import lm_eval
    except ImportError:
        return {
            "status": "skipped_lm_eval_not_installed",
            "note": "Install `lm-eval>=0.4.5` (and `langdetect`, `immutabledict`, `nltk`) to run IFEval.",
        }

    model_args = f"pretrained={model_name},revision={model_revision},dtype=auto"
    if adapter_path:
        model_args += f",peft={Path(adapter_path).resolve()}"

    t0 = time.perf_counter()
    try:
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=["ifeval"],
            limit=limit,
            batch_size="auto",
        )
        ifeval_res = results.get("results", {}).get("ifeval", {})
        payload = {
            "status": "completed",
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "limit": limit,
            "metrics": ifeval_res,
            "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        }
        out_path = Path(output_dir) / "ifeval_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    except Exception as exc:
        return {
            "status": "failed",
            "error": str(exc),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
