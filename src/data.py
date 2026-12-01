"""Dataset loading, robust OpenHermes-2.5 parsing, held-out splitting, and leakage filtering."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .token_budget import count_conversation_tokens

_WHITESPACE_RE = re.compile(r"\s+")

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "chatgpt": "assistant",
    "bard": "assistant",
}


def normalize_text(text: str) -> str:
    """Normalize instruction text for exact duplicate and cross-split leakage matching."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def stable_example_id(raw_index: int, instruction: str, response: str) -> str:
    """Create a deterministic stable example ID independent of Python hash randomization."""
    h = hashlib.sha256(f"{raw_index}|{instruction}|{response}".encode("utf-8")).hexdigest()[:16]
    return f"oh25_{raw_index:07d}_{h}"


def parse_conversation_record(
    record: Dict[str, Any],
    raw_index: int,
    min_instruction_chars: int = 10,
    min_response_chars: int = 1,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse a raw OpenHermes-2.5 record into a canonical example dict.

    Returns ``(parsed_example, None)`` on success or ``(None, rejection_reason)`` on failure.
    Preserves the full conversation for fine-tuning and extracts the first meaningful
    user message as the embedding instruction.
    """
    convs = record.get("conversations")
    if not isinstance(convs, list) or len(convs) == 0:
        return None, "missing_or_empty_conversations"

    messages: List[Dict[str, str]] = []
    top_sys = record.get("system_prompt")
    has_system_turn = False

    for turn in convs:
        if not isinstance(turn, dict):
            return None, "malformed_turn_not_dict"
        raw_role = turn.get("from", turn.get("role"))
        raw_val = turn.get("value", turn.get("content"))
        if raw_role is None or raw_val is None or not isinstance(raw_val, str):
            return None, "malformed_turn_fields"

        role = _ROLE_MAP.get(str(raw_role).strip().lower())
        if role is None:
            return None, f"unknown_role:{raw_role}"

        val = raw_val.strip()
        if role == "system":
            if val:
                messages.append({"role": "system", "content": val})
                has_system_turn = True
            continue

        if not val:
            return None, f"empty_{role}_turn"

        messages.append({"role": role, "content": val})

    # Prepend top-level system_prompt only if no system message appeared in conversations
    if not has_system_turn and isinstance(top_sys, str) and top_sys.strip():
        messages.insert(0, {"role": "system", "content": top_sys.strip()})

    # Extract first meaningful user message and first assistant message
    first_user = next((m["content"] for m in messages if m["role"] == "user"), None)
    first_assistant = next((m["content"] for m in messages if m["role"] == "assistant"), None)

    if first_user is None:
        return None, "no_user_turn"
    if first_assistant is None:
        return None, "no_assistant_turn"
    if len(first_user) < min_instruction_chars:
        return None, "instruction_too_short"
    if len(first_assistant) < min_response_chars:
        return None, "response_too_short"

    # Verify at least one assistant message occurs after a user message
    seen_user = False
    valid_pair = False
    for m in messages:
        if m["role"] == "user":
            seen_user = True
        elif m["role"] == "assistant" and seen_user:
            valid_pair = True
            break
    if not valid_pair:
        return None, "assistant_before_user"

    source = record.get("source")
    source_str = str(source).strip() if source is not None and str(source).strip() else "unknown"
    category = record.get("category")
    category_str = str(category).strip() if category is not None and str(category).strip() else "unknown"

    norm_instr = normalize_text(first_user)
    ex_id = stable_example_id(raw_index, first_user, first_assistant)

    return (
        {
            "example_id": ex_id,
            "raw_index": int(raw_index),
            "instruction": first_user,
            "instruction_norm": norm_instr,
            "instruction_chars": len(first_user),
            "messages": messages,
            "num_turns": len(messages),
            "source": source_str,
            "category": category_str,
        },
        None,
    )


def preprocess_and_split_records(
    records: Sequence[Dict[str, Any]],
    tokenizer: Any,
    heldout_size: int,
    candidate_pool_size: int,
    split_seed: int,
    max_seq_length: int = 1024,
    min_instruction_chars: int = 10,
    min_response_chars: int = 1,
    dedup_exact_normalized: bool = True,
    max_scan_rows: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Permute corpus indices with fixed seed, clean, deduplicate, filter by length, and split.

    Crucially, OpenHermes-2.5 is ordered by ``source`` in its upstream JSON file.
    Permuting indices across the ENTIRE dataset before scanning guarantees that both the
    held-out split and the candidate pool are uniform draws from the full corpus, so
    Strategy A (random selection) reproduces the held-out distribution by construction.
    The held-out split is carved out BEFORE embedding, clustering, or selection.
    """
    total_raw = len(records)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(total_raw)

    target_total = heldout_size + candidate_pool_size
    if max_scan_rows is not None:
        perm = perm[:max_scan_rows]

    counts = Counter()
    rejection_reasons = Counter()
    seen_norm_instructions = set()

    heldout: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []

    for pos, raw_idx in enumerate(perm):
        if len(heldout) >= heldout_size and len(candidates) >= candidate_pool_size:
            break
        counts["scanned"] += 1
        rec = records[int(raw_idx)]
        parsed, reason = parse_conversation_record(
            rec,
            raw_index=int(raw_idx),
            min_instruction_chars=min_instruction_chars,
            min_response_chars=min_response_chars,
        )
        if parsed is None:
            counts["rejected_parse"] += 1
            rejection_reasons[reason or "unknown"] += 1
            continue

        if dedup_exact_normalized:
            if parsed["instruction_norm"] in seen_norm_instructions:
                counts["rejected_exact_dup"] += 1
                continue

        total_tok, prompt_tok, target_tok = count_conversation_tokens(parsed["messages"], tokenizer)
        if target_tok <= 0:
            counts["rejected_zero_target_tokens"] += 1
            continue
        if total_tok > max_seq_length:
            counts["rejected_max_length"] += 1
            continue

        parsed["total_tokens"] = int(total_tok)
        parsed["prompt_tokens"] = int(prompt_tok)
        parsed["target_tokens"] = int(target_tok)

        if dedup_exact_normalized:
            seen_norm_instructions.add(parsed["instruction_norm"])

        counts["accepted_before_leakage_filter"] += 1
        if len(heldout) < heldout_size:
            heldout.append(parsed)
        else:
            candidates.append(parsed)

    # Extra safety check: guarantee zero exact-text overlap between held-out and candidates
    heldout_norms = {ex["instruction_norm"] for ex in heldout}
    heldout_ids = {ex["example_id"] for ex in heldout}
    before_safety = len(candidates)
    candidates = [
        ex
        for ex in candidates
        if ex["instruction_norm"] not in heldout_norms and ex["example_id"] not in heldout_ids
    ]
    counts["removed_cross_split_exact_dup"] = before_safety - len(candidates)

    stats = {
        "total_corpus_rows": int(total_raw),
        "split_seed": int(split_seed),
        "max_seq_length": int(max_seq_length),
        "min_instruction_chars": int(min_instruction_chars),
        "min_response_chars": int(min_response_chars),
        "dedup_exact_normalized": bool(dedup_exact_normalized),
        "counts": dict(counts),
        "rejection_reasons": dict(rejection_reasons),
        "heldout_count": len(heldout),
        "candidate_count_before_semantic_leakage": len(candidates),
        "heldout_source_counts": dict(Counter(ex["source"] for ex in heldout).most_common()),
        "candidate_source_counts_before_leakage": dict(
            Counter(ex["source"] for ex in candidates).most_common()
        ),
        "heldout_target_tokens": int(sum(ex["target_tokens"] for ex in heldout)),
        "candidate_target_tokens_before_leakage": int(sum(ex["target_tokens"] for ex in candidates)),
    }
    return heldout, candidates, stats


def filter_semantic_leakage(
    candidate_embeddings: np.ndarray,
    heldout_embeddings: np.ndarray,
    threshold: float = 0.95,
    chunk_size: int = 16384,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Remove candidate examples whose instruction cosine similarity to ANY held-out instruction exceeds threshold.

    Assumes both embedding matrices are L2-normalized float32 arrays (unit norm).
    Uses exact Faiss ``IndexFlatIP`` search so no near-duplicate is missed by ANN approximation.
    Returns ``(keep_mask, max_sim_to_heldout, leakage_stats)``.
    """
    import faiss

    cand = np.ascontiguousarray(candidate_embeddings, dtype="float32")
    held = np.ascontiguousarray(heldout_embeddings, dtype="float32")

    # Normalize defensively if norms drift slightly from 1.0
    cand_norms = np.linalg.norm(cand, axis=1, keepdims=True)
    held_norms = np.linalg.norm(held, axis=1, keepdims=True)
    cand = cand / np.maximum(cand_norms, 1e-12)
    held = held / np.maximum(held_norms, 1e-12)

    d = held.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(held)

    n = len(cand)
    max_sims = np.empty(n, dtype="float32")
    nearest_held_idx = np.empty(n, dtype="int64")

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims, idxs = index.search(cand[start:end], 1)
        max_sims[start:end] = sims[:, 0]
        nearest_held_idx[start:end] = idxs[:, 0]

    keep_mask = max_sims <= float(threshold)
    removed = int((~keep_mask).sum())

    stats = {
        "threshold": float(threshold),
        "candidates_before": int(n),
        "removed_semantic_near_duplicates": removed,
        "candidates_after": int(keep_mask.sum()),
        "removed_fraction": round(removed / max(1, n), 6),
        "max_similarity_kept": float(max_sims[keep_mask].max()) if keep_mask.any() else None,
        "max_similarity_removed": float(max_sims[~keep_mask].max()) if removed > 0 else None,
        "similarity_quantiles_all": {
            "p50": float(np.quantile(max_sims, 0.50)),
            "p90": float(np.quantile(max_sims, 0.90)),
            "p95": float(np.quantile(max_sims, 0.95)),
            "p99": float(np.quantile(max_sims, 0.99)),
        },
    }
    return keep_mask, max_sims, stats


def dataset_fingerprint(examples: Sequence[Dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint over ordered example IDs."""
    h = hashlib.sha256()
    for ex in examples:
        h.update(ex["example_id"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def save_examples_jsonl(examples: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return path


def load_examples_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_openhermes_dataset(cfg: Dict[str, Any]) -> Any:
    """Load teknium/OpenHermes-2.5 at its pinned revision."""
    from datasets import load_dataset

    ds_cfg = cfg["dataset"]
    return load_dataset(
        ds_cfg["name"],
        split=ds_cfg.get("split", "train"),
        revision=ds_cfg.get("revision"),
    )


def prepare_and_cache_splits(
    cfg: Dict[str, Any],
    tokenizer: Any,
    cache_dir: str | Path,
    force: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build or load cached pre-leakage held-out and candidate splits."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    heldout_path = cache_dir / "heldout.jsonl"
    cand_raw_path = cache_dir / "candidates_pre_leakage.jsonl"
    stats_path = cache_dir / "data_prep_stats.json"

    if not force and heldout_path.exists() and cand_raw_path.exists() and stats_path.exists():
        heldout = load_examples_jsonl(heldout_path)
        candidates = load_examples_jsonl(cand_raw_path)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        return heldout, candidates, stats

    ds = load_openhermes_dataset(cfg)
    ds_cfg = cfg["dataset"]
    heldout, candidates, stats = preprocess_and_split_records(
        records=ds,
        tokenizer=tokenizer,
        heldout_size=int(ds_cfg["heldout_size"]),
        candidate_pool_size=int(ds_cfg["candidate_pool_size"]),
        split_seed=int(cfg["seeds"]["dataset_split_seed"]),
        max_seq_length=int(ds_cfg["max_seq_length"]),
        min_instruction_chars=int(ds_cfg.get("min_instruction_chars", 10)),
        min_response_chars=int(ds_cfg.get("min_response_chars", 1)),
        dedup_exact_normalized=bool(ds_cfg.get("dedup_exact_normalized", True)),
    )
    stats["dataset_name"] = ds_cfg["name"]
    stats["dataset_revision"] = ds_cfg.get("revision")
    stats["heldout_fingerprint"] = dataset_fingerprint(heldout)
    stats["candidates_pre_leakage_fingerprint"] = dataset_fingerprint(candidates)

    save_examples_jsonl(heldout, heldout_path)
    save_examples_jsonl(candidates, cand_raw_path)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return heldout, candidates, stats
