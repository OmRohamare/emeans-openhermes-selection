"""Unit tests for response-only loss masking, token counting, and budget enforcement."""

import numpy as np
import pytest

from src.token_budget import build_token_budget_selection, format_and_tokenize_conversation


class DeterministicWordTokenizer:
    """Simple injective word tokenizer with stable IDs for testing exact mask alignment."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text: str, add_special_tokens: bool = False):
        pieces = text.replace("\n", " \n ").split(" ")
        ids = []
        for p in pieces:
            if not p:
                continue
            if p not in self.vocab:
                self.vocab[p] = len(self.vocab) + 10
            ids.append(self.vocab[p])
        return ids


def test_response_only_loss_masking_exactness():
    tok = DeterministicWordTokenizer()
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "And Germany?"},
        {"role": "assistant", "content": "Berlin."},
    ]
    out = format_and_tokenize_conversation(messages, tok)
    assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])
    assert out["total_tokens"] == out["prompt_tokens"] + out["target_tokens"]

    # Every unmasked label must match input_ids at the same position
    unmasked_positions = [i for i, lab in enumerate(out["labels"]) if lab != -100]
    assert len(unmasked_positions) == out["target_tokens"]
    for pos in unmasked_positions:
        assert out["labels"][pos] == out["input_ids"][pos]

    # Verify assistant headers and user/system content are strictly masked (-100)
    asst_1_ids = tok.encode("The capital of France is Paris.<|im_end|>\n")
    asst_2_ids = tok.encode("Berlin.<|im_end|>\n")
    assert out["target_tokens"] == len(asst_1_ids) + len(asst_2_ids)

    # First token (<|im_start|>system) must be masked
    assert out["labels"][0] == -100
    # Unmasked tokens concatenated must equal exact assistant bodies
    unmasked_ids = [lab for lab in out["labels"] if lab != -100]
    assert unmasked_ids == asst_1_ids + asst_2_ids


def test_token_budget_stop_before_exceeding():
    target_tokens = np.array([100, 150, 200, 80, 50], dtype="int64")
    prompt_tokens = np.array([40, 50, 60, 30, 20], dtype="int64")

    # Budget = 300 -> takes idx 0 (100) + idx 1 (150) = 250; next is idx 2 (200 -> 450 > 300) so MUST STOP
    # Must NOT skip idx 2 to pick idx 4 (50) which would introduce short-example bias
    res = build_token_budget_selection(
        ordered_indices=[0, 1, 2, 3, 4],
        target_tokens_arr=target_tokens,
        prompt_tokens_arr=prompt_tokens,
        target_token_budget=300,
        policy="stop_before_exceeding",
    )
    assert res.selected_indices == [0, 1]
    assert res.selected_target_tokens == 250
    assert res.selected_prompt_tokens == 90
    assert res.residual_target_tokens == 50
    assert res.stopped_on_budget is True
    assert res.discarded_tokens == 0
