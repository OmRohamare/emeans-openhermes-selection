"""Exact Qwen2.5 ChatML tokenization, response-only loss masking, and token-budget builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Official Qwen2.5 ChatML template (matches Qwen/Qwen2.5-0.5B tokenizer_config.json)
QWEN25_CHAT_TEMPLATE = (
    "{%- if tools %}"
    "{{- '<|im_start|>system\\n' }}"
    "{%- if messages[0]['role'] == 'system' %}{{- messages[0]['content'] }}{%- else %}{{- 'You are a helpful assistant.' }}{%- endif %}"
    "{{- '<|im_end|>\\n' }}"
    "{%- else %}"
    "{%- if messages[0]['role'] == 'system' %}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message['role'] != 'system' %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)


def ensure_chat_template(tokenizer: Any) -> str:
    """Ensure tokenizer has the official Qwen2.5 chat template and return which template is active."""
    if getattr(tokenizer, "chat_template", None):
        return "tokenizer_official"
    tokenizer.chat_template = QWEN25_CHAT_TEMPLATE
    return "qwen25_chatml_explicit"


def format_and_tokenize_conversation(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any,
    max_seq_length: Optional[int] = None,
    truncate: bool = False,
) -> Dict[str, Any]:
    """Tokenize a multi-turn conversation with exact response-only loss masking.

    Every token belonging to system turns, user turns, and role headers
    (``<|im_start|>assistant\\n``) receives ``label = -100``.
    Every token belonging to an assistant response and its closing ``<|im_end|>\\n``
    receives ``label = token_id``.

    Tokenization is performed turn-by-turn using the exact Qwen2.5 ChatML structure
    so mask boundaries are exact without brittle substring search.
    """
    input_ids: List[int] = []
    labels: List[int] = []
    prompt_tokens = 0
    target_tokens = 0

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        header_text = f"<|im_start|>{role}\n"
        body_text = f"{content}<|im_end|>\n"

        header_ids = tokenizer.encode(header_text, add_special_tokens=False)
        body_ids = tokenizer.encode(body_text, add_special_tokens=False)

        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))
        prompt_tokens += len(header_ids)

        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
            target_tokens += len(body_ids)
        else:
            labels.extend([-100] * len(body_ids))
            prompt_tokens += len(body_ids)

    total_tokens = len(input_ids)
    discarded_tokens = 0

    if max_seq_length is not None and total_tokens > max_seq_length:
        if truncate:
            discarded_tokens = total_tokens - max_seq_length
            input_ids = input_ids[:max_seq_length]
            labels = labels[:max_seq_length]
            target_tokens = sum(1 for x in labels if x != -100)
            prompt_tokens = len(labels) - target_tokens
            total_tokens = len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
        "discarded_tokens": discarded_tokens,
    }


def count_conversation_tokens(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any,
) -> Tuple[int, int, int]:
    """Return (total_tokens, prompt_tokens, target_tokens) without truncation."""
    tok = format_and_tokenize_conversation(messages, tokenizer, max_seq_length=None, truncate=False)
    return tok["total_tokens"], tok["prompt_tokens"], tok["target_tokens"]


@dataclass
class BudgetSelectionResult:
    selected_indices: List[int]
    target_token_budget: int
    selected_target_tokens: int
    selected_prompt_tokens: int
    selected_total_tokens: int
    residual_target_tokens: int
    discarded_tokens: int
    policy: str
    stopped_on_budget: bool

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "num_selected_examples": len(self.selected_indices),
            "target_token_budget": int(self.target_token_budget),
            "selected_target_tokens": int(self.selected_target_tokens),
            "selected_prompt_tokens": int(self.selected_prompt_tokens),
            "selected_total_tokens": int(self.selected_total_tokens),
            "residual_target_tokens": int(self.residual_target_tokens),
            "residual_fraction": round(
                self.residual_target_tokens / max(1, self.target_token_budget), 6
            ),
            "discarded_tokens": int(self.discarded_tokens),
            "policy": self.policy,
            "stopped_on_budget": bool(self.stopped_on_budget),
        }


def build_token_budget_selection(
    ordered_indices: Sequence[int],
    target_tokens_arr: np.ndarray,
    prompt_tokens_arr: np.ndarray,
    target_token_budget: int,
    policy: str = "stop_before_exceeding",
) -> BudgetSelectionResult:
    """Select prefix of ordered_indices under an exact supervised target-token budget.

    Policy ``stop_before_exceeding`` (default):
      Iterate over ``ordered_indices`` in order, accepting each example if
      ``running_target_tokens + ex_target_tokens <= target_token_budget``,
      and stopping immediately at the first example that would exceed the budget.
      Never skips ahead to hunt for shorter examples (which would introduce a length bias).
    """
    if target_token_budget <= 0:
        raise ValueError(f"target_token_budget must be positive, got {target_token_budget}")
    if policy != "stop_before_exceeding":
        raise ValueError(f"Unsupported final_example_policy: {policy}")

    selected: List[int] = []
    seen = set()
    running_target = 0
    running_prompt = 0
    stopped_on_budget = False

    for raw_idx in ordered_indices:
        idx = int(raw_idx)
        if idx in seen:
            continue
        t_tok = int(target_tokens_arr[idx])
        p_tok = int(prompt_tokens_arr[idx])
        if t_tok <= 0:
            continue
        if running_target + t_tok > target_token_budget:
            stopped_on_budget = True
            break
        seen.add(idx)
        selected.append(idx)
        running_target += t_tok
        running_prompt += p_tok

    residual = target_token_budget - running_target
    return BudgetSelectionResult(
        selected_indices=selected,
        target_token_budget=int(target_token_budget),
        selected_target_tokens=int(running_target),
        selected_prompt_tokens=int(running_prompt),
        selected_total_tokens=int(running_target + running_prompt),
        residual_target_tokens=int(residual),
        discarded_tokens=0,
        policy=policy,
        stopped_on_budget=stopped_on_budget,
    )
