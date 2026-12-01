"""Unit tests for dataset parsing, filtering, held-out splitting, and semantic leakage removal."""

import numpy as np
import pytest

from src.data import (
    filter_semantic_leakage,
    normalize_text,
    parse_conversation_record,
    preprocess_and_split_records,
)


class DummyTokenizer:
    """Deterministic whitespace + ChatML token counter for fast offline unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False):
        # Return deterministic integer token IDs based on word/piece splits
        tokens = text.replace("<|im_start|>", " <|im_start|> ").replace("<|im_end|>", " <|im_end|> ").split()
        return [abs(hash(t)) % 50000 + 1 for t in tokens]


def test_parse_valid_and_invalid_records():
    valid = {
        "conversations": [
            {"from": "system", "value": "You are helpful."},
            {"from": "human", "value": "Explain gradient descent clearly."},
            {"from": "gpt", "value": "Gradient descent minimizes loss iteratively."},
        ],
        "source": "SlimOrca",
        "category": "orca",
    }
    parsed, reason = parse_conversation_record(valid, raw_index=7)
    assert reason is None
    assert parsed is not None
    assert parsed["instruction"] == "Explain gradient descent clearly."
    assert parsed["source"] == "SlimOrca"
    assert parsed["num_turns"] == 3

    # Top-level system_prompt fallback when no system turn exists
    top_sys = {
        "system_prompt": "Be concise.",
        "conversations": [
            {"role": "user", "content": "What is 2 + 2 in arithmetic?"},
            {"role": "assistant", "content": "4"},
        ],
        "source": None,
    }
    parsed2, reason2 = parse_conversation_record(top_sys, raw_index=8)
    assert reason2 is None
    assert parsed2["messages"][0] == {"role": "system", "content": "Be concise."}
    assert parsed2["source"] == "unknown"

    # Malformed / empty / too short cases
    assert parse_conversation_record({"conversations": []}, 0)[1] == "missing_or_empty_conversations"
    assert (
        parse_conversation_record(
            {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]},
            1,
            min_instruction_chars=10,
        )[1]
        == "instruction_too_short"
    )
    assert (
        parse_conversation_record(
            {"conversations": [{"from": "human", "value": "A valid user prompt here."}]},
            2,
        )[1]
        == "no_assistant_turn"
    )
    assert (
        parse_conversation_record(
            {
                "conversations": [
                    {"from": "gpt", "value": "I speak first!"},
                    {"from": "human", "value": "A valid user prompt after gpt."},
                ]
            },
            3,
        )[1]
        == "assistant_before_user"
    )


def test_preprocess_split_dedup_and_length_filter():
    tok = DummyTokenizer()
    records = []
    for i in range(60):
        src = "srcA" if i < 30 else "srcB"
        records.append(
            {
                "conversations": [
                    {"from": "human", "value": f"Unique question number {i} about science and math?"},
                    {"from": "gpt", "value": f"Detailed answer for question {i}."},
                ],
                "source": src,
                "category": "general",
            }
        )
    # Add an exact duplicate (with different casing & extra whitespace)
    records.append(
        {
            "conversations": [
                {"from": "human", "value": "  UNIQUE   question number 0 about science and math?  "},
                {"from": "gpt", "value": "Another answer."},
            ],
            "source": "srcC",
        }
    )
    # Add an overly long example
    records.append(
        {
            "conversations": [
                {"from": "human", "value": " ".join(["word"] * 200)},
                {"from": "gpt", "value": " ".join(["reply"] * 200)},
            ],
            "source": "srcA",
        }
    )

    heldout, candidates, stats = preprocess_and_split_records(
        records=records,
        tokenizer=tok,
        heldout_size=15,
        candidate_pool_size=40,
        split_seed=42,
        max_seq_length=100,
    )
    assert len(heldout) == 15
    assert len(candidates) == 40
    # Zero exact-text or ID overlap across splits
    held_norms = {ex["instruction_norm"] for ex in heldout}
    cand_norms = {ex["instruction_norm"] for ex in candidates}
    assert held_norms.isdisjoint(cand_norms)
    assert {ex["example_id"] for ex in heldout}.isdisjoint({ex["example_id"] for ex in candidates})
    # Both sources appear in heldout because of full-corpus permutation
    assert len({ex["source"] for ex in heldout}) == 2
    assert stats["counts"].get("rejected_exact_dup", 0) >= 1 or stats["counts"].get("rejected_max_length", 0) >= 1


def test_semantic_leakage_filter():
    rng = np.random.default_rng(7)
    d = 32
    held = rng.standard_normal((10, d)).astype("float32")
    held /= np.linalg.norm(held, axis=1, keepdims=True)

    # Candidate 0 is identical to held[0]; Candidate 1 is very close (cos ~ 0.99); others random
    cand = rng.standard_normal((20, d)).astype("float32")
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)
    cand[0] = held[0]
    cand[1] = held[2] + 0.05 * cand[1]
    cand[1] /= np.linalg.norm(cand[1])

    keep_mask, max_sims, stats = filter_semantic_leakage(cand, held, threshold=0.95)
    assert not keep_mask[0]
    assert not keep_mask[1]
    assert stats["removed_semantic_near_duplicates"] >= 2
    assert stats["max_similarity_kept"] <= 0.95 + 1e-6
