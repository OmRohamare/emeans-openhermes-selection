"""Qwen2.5-0.5B LoRA fine-tuning, response-only loss masking, checkpoint reload verification, and R0 evaluation."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import detect_runtime, set_global_seed
from .evaluate import evaluate_model_on_heldout, run_ifeval_if_available
from .token_budget import ensure_chat_template, format_and_tokenize_conversation


def resolve_torch_dtype(cfg: Dict[str, Any]):
    """Resolve model dtype: bf16 default on Ampere+/Hopper/Blackwell, safe fallback when dtype='auto'."""
    import torch

    req = str(cfg["model"].get("dtype", "bfloat16")).lower()
    if not torch.cuda.is_available():
        return torch.float32, "float32"
    if req == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, "bfloat16"
        return torch.float16, "float16_fallback_no_bf16"
    if req == "float16":
        return torch.float16, "float16"
    if req == "float32":
        return torch.float32, "float32"
    # auto
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def load_tokenizer(cfg: Dict[str, Any]) -> Tuple[Any, str]:
    """Load pinned Qwen2.5 tokenizer with verified ChatML template and pad token."""
    from transformers import AutoTokenizer

    m_cfg = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        m_cfg["name"],
        revision=m_cfg.get("revision"),
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    template_source = ensure_chat_template(tokenizer)
    return tokenizer, template_source


def load_base_model(cfg: Dict[str, Any]) -> Tuple[Any, str]:
    """Load pinned Qwen2.5-0.5B base model in configured precision."""
    import torch
    from transformers import AutoModelForCausalLM

    m_cfg = cfg["model"]
    dtype, dtype_label = resolve_torch_dtype(cfg)
    kwargs: Dict[str, Any] = {
        "revision": m_cfg.get("revision"),
        "torch_dtype": dtype,
    }
    attn_impl = m_cfg.get("attn_implementation")
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    model = AutoModelForCausalLM.from_pretrained(m_cfg["name"], **kwargs)
    if torch.cuda.is_available():
        model = model.cuda()
    return model, dtype_label


def _collate_tokenized_batch(
    items: Sequence[Dict[str, Any]],
    pad_id: int,
    device: Any,
):
    import torch

    max_len = max(len(x["input_ids"]) for x in items)
    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    labels = torch.full((bs, max_len), -100, dtype=torch.long, device=device)
    for i, item in enumerate(items):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long, device=device)
    return input_ids, attention_mask, labels


def _forward_chunked_causal_lm_loss(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    chunk_tokens: int = 128,
):
    """Exact response-only causal LM mean NLL using backbone + chunked lm_head projection.

    Avoids materializing full [B, L, 151936] FP32 logits for Qwen2.5 while remaining
    mathematically identical to standard CausalLM response-only cross-entropy.
    """
    import torch
    import torch.nn.functional as F

    core_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(core_model, "model", None)
    lm_head = getattr(core_model, "lm_head", None)

    shift_labels = labels[:, 1:].reshape(-1)
    valid_pos = torch.nonzero(shift_labels != -100, as_tuple=False).squeeze(-1)
    n_valid = int(valid_pos.numel())

    if backbone is not None and lm_head is not None:
        hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)[0]
        shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
        if n_valid == 0:
            return shift_hidden.sum() * 0.0
        total_loss = None
        for c0 in range(0, n_valid, chunk_tokens):
            sl = valid_pos[c0 : c0 + chunk_tokens]
            chunk_logits = lm_head(shift_hidden[sl]).float()
            chunk_loss = F.cross_entropy(chunk_logits, shift_labels[sl], reduction="sum")
            total_loss = chunk_loss if total_loss is None else (total_loss + chunk_loss)
        return total_loss / float(n_valid)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    shift_logits = outputs.logits[:, :-1, :].reshape(-1, outputs.logits.size(-1))
    if n_valid == 0:
        return shift_logits.sum() * 0.0
    total_loss = None
    for c0 in range(0, n_valid, chunk_tokens):
        sl = valid_pos[c0 : c0 + chunk_tokens]
        chunk_loss = F.cross_entropy(shift_logits[sl].float(), shift_labels[sl], reduction="sum")
        total_loss = chunk_loss if total_loss is None else (total_loss + chunk_loss)
    return total_loss / float(n_valid)


def _compute_probe_loss(
    model: Any,
    probe_items: Sequence[Dict[str, Any]],
    pad_id: int,
) -> float:
    import torch

    device = next(model.parameters()).device
    model.eval()
    total_nll = 0.0
    total_toks = 0
    with torch.inference_mode():
        for item in probe_items:
            input_ids, attention_mask, labels = _collate_tokenized_batch([item], pad_id, device)
            n_valid = int((labels[:, 1:] != -100).sum().item())
            if n_valid > 0:
                mean_loss = float(
                    _forward_chunked_causal_lm_loss(model, input_ids, attention_mask, labels, chunk_tokens=128)
                    .detach()
                    .cpu()
                    .item()
                )
                total_nll += mean_loss * n_valid
                total_toks += n_valid
            del input_ids, attention_mask, labels
    return total_nll / max(1, total_toks)


def verify_checkpoint_reload(
    cfg: Dict[str, Any],
    adapter_dir: Path,
    probe_items: Sequence[Dict[str, Any]],
    expected_probe_loss: float,
    pad_id: int,
    atol: float = 5e-3,
) -> Dict[str, Any]:
    """Reload saved LoRA adapter onto a fresh base model and verify identical probe loss."""
    import torch
    from peft import PeftModel

    base_model, _ = load_base_model(cfg)
    reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))
    reloaded_loss = _compute_probe_loss(reloaded, probe_items, pad_id)
    abs_diff = abs(reloaded_loss - expected_probe_loss)

    del reloaded
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ok = math.isfinite(reloaded_loss) and abs_diff <= atol
    if not ok:
        raise RuntimeError(
            f"Checkpoint reload verification FAILED! expected={expected_probe_loss:.6f}, "
            f"reloaded={reloaded_loss:.6f}, diff={abs_diff:.6f} > atol={atol}"
        )
    return {
        "verified": True,
        "pre_save_probe_loss": round(expected_probe_loss, 6),
        "reloaded_probe_loss": round(reloaded_loss, 6),
        "abs_diff": round(abs_diff, 8),
        "atol": atol,
    }


def evaluate_reference_r0(
    cfg: Dict[str, Any],
    heldout_examples: Sequence[Dict[str, Any]],
    run_dir: str | Path,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluate R0 (base Qwen2.5-0.5B without fine-tuning) on the exact held-out split."""
    import torch

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "run_result.json"
    per_ex_path = run_dir / "per_example_eval.npz"

    if not force and result_path.exists() and per_ex_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return existing

    tokenizer, template_src = load_tokenizer(cfg)
    model, dtype_label = load_base_model(cfg)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    eval_out = evaluate_model_on_heldout(model, tokenizer, heldout_examples, cfg)
    peak_mem_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ifeval_res = None
    if cfg["evaluation"].get("run_ifeval", False):
        ifeval_res = run_ifeval_if_available(
            model_name=cfg["model"]["name"],
            model_revision=cfg["model"]["revision"],
            adapter_path=None,
            output_dir=run_dir,
            limit=cfg["evaluation"].get("ifeval_num_samples"),
        )

    np.savez_compressed(
        per_ex_path,
        per_example_nll_sum=eval_out["per_example_nll_sum"],
        per_example_target_tokens=eval_out["per_example_target_tokens"],
    )

    record = {
        "run_id_label": "R0_base_model",
        "run_type": "reference",
        "strategy": "R0_base",
        "seed": None,
        "status": "completed",
        "model_name": cfg["model"]["name"],
        "model_revision": cfg["model"]["revision"],
        "dtype": dtype_label,
        "chat_template_source": template_src,
        "peak_gpu_memory_gb": peak_mem_gb,
        "eval_metrics": eval_out["metrics"],
        "ifeval": ifeval_res,
        "runtime": detect_runtime(),
    }
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def finetune_and_evaluate_run(
    cfg: Dict[str, Any],
    train_examples: Sequence[Dict[str, Any]],
    heldout_examples: Sequence[Dict[str, Any]],
    run_id_label: str,
    strategy: str,
    seed: int,
    run_dir: str | Path,
    checkpoint_dir: str | Path,
    run_type: str = "main",
    selection_manifest_path: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Fine-tune Qwen2.5-0.5B with LoRA on selected examples, verify checkpoint reload, and evaluate.

    Resume-safe: if ``run_result.json`` already exists with ``status == "completed"``,
    returns immediately without re-training. Never marks a run complete unless checkpoint
    reload verification AND held-out evaluation both succeed.
    """
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    result_path = run_dir / "run_result.json"
    per_ex_path = run_dir / "per_example_eval.npz"

    if not force and result_path.exists() and per_ex_path.exists() and (checkpoint_dir / "adapter_config.json").exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return existing

    set_global_seed(seed)
    tokenizer, template_src = load_tokenizer(cfg)
    pad_id = tokenizer.pad_token_id
    max_seq_len = int(cfg["token_budget"]["max_seq_length"])

    # Tokenize training set with identical response-only loss mask
    tokenized_train = [
        format_and_tokenize_conversation(ex["messages"], tokenizer, max_seq_length=max_seq_len, truncate=True)
        for ex in train_examples
    ]
    total_supervised_tokens = int(sum(item["target_tokens"] for item in tokenized_train))
    total_prompt_tokens = int(sum(item["prompt_tokens"] for item in tokenized_train))
    total_discarded_tokens = int(sum(item["discarded_tokens"] for item in tokenized_train))

    if total_supervised_tokens <= 0:
        raise ValueError(f"Training set for {run_id_label} has zero supervised tokens!")

    # Load base model and apply LoRA (initialized under `seed`)
    model, dtype_label = load_base_model(cfg)
    if cfg["model"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias=str(lora_cfg.get("bias", "none")),
    )
    model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    tr_cfg = cfg["training"]
    epochs = int(tr_cfg.get("num_train_epochs", 1))
    micro_bs = int(tr_cfg.get("per_device_train_batch_size", 4))
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 8))
    chunk_tokens = int(tr_cfg.get("loss_chunk_tokens", 512))
    lr = float(tr_cfg.get("learning_rate", 2e-4))
    wd = float(tr_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.05))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    logging_steps = int(tr_cfg.get("logging_steps", 20))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=wd,
    )

    n_train = len(tokenized_train)
    steps_per_epoch = max(1, math.ceil(math.ceil(n_train / micro_bs) / grad_accum))
    total_opt_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    device = next(model.parameters()).device
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Probe batch (first 4 examples) for exact checkpoint reload verification
    probe_items = tokenized_train[: min(4, n_train)]

    rng = np.random.default_rng(seed)
    loss_history: List[Dict[str, Any]] = []
    grad_norms: List[float] = []
    global_step = 0
    invalid_grad_count = 0

    from tqdm.auto import tqdm

    t_train_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        order = rng.permutation(n_train).tolist()
        accum_loss_sum = 0.0
        accum_micro_steps = 0
        pbar = tqdm(total=total_opt_steps, desc=f"{run_id_label} (ep {epoch+1}/{epochs})", unit="step")

        for mb_idx, start in enumerate(range(0, n_train, micro_bs)):
            batch_indices = order[start : start + micro_bs]
            batch_items = [tokenized_train[i] for i in batch_indices]
            input_ids, attention_mask, labels = _collate_tokenized_batch(batch_items, pad_id, device)

            raw_loss = _forward_chunked_causal_lm_loss(
                model, input_ids, attention_mask, labels, chunk_tokens=chunk_tokens
            )
            if not torch.isfinite(raw_loss):
                raise RuntimeError(f"Non-finite training loss ({raw_loss.item()}) at step {global_step}")

            is_last_mb = (start + micro_bs) >= n_train
            scaled_loss = raw_loss / float(grad_accum)
            scaled_loss.backward()

            accum_loss_sum += float(raw_loss.detach().float().cpu().item())
            accum_micro_steps += 1

            if accum_micro_steps >= grad_accum or is_last_mb:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_grad_norm,
                    ).detach().float().cpu().item()
                )
                if not math.isfinite(grad_norm):
                    invalid_grad_count += 1
                    raise RuntimeError(f"Non-finite gradient norm ({grad_norm}) at step {global_step}")

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss_sum / float(accum_micro_steps)
                grad_norms.append(grad_norm)
                pbar.update(1)
                pbar.set_postfix(loss=f"{step_loss:.4f}", refresh=False)
                if global_step == 1 or global_step % logging_steps == 0 or is_last_mb:
                    loss_history.append(
                        {
                            "step": global_step,
                            "epoch": epoch + (start + len(batch_indices)) / float(n_train),
                            "loss": round(step_loss, 6),
                            "grad_norm": round(grad_norm, 6),
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                    )
                accum_loss_sum = 0.0
                accum_micro_steps = 0
        pbar.close()

    train_time = time.perf_counter() - t_train_start
    peak_mem_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    )

    # Save LoRA adapter and verify exact checkpoint reload
    pre_save_probe_loss = _compute_probe_loss(model, probe_items, pad_id)
    model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    # Evaluate on held-out set BEFORE freeing model
    eval_out = evaluate_model_on_heldout(model, tokenizer, heldout_examples, cfg)

    del model
    del optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reload_check = verify_checkpoint_reload(
        cfg=cfg,
        adapter_dir=checkpoint_dir,
        probe_items=probe_items,
        expected_probe_loss=pre_save_probe_loss,
        pad_id=pad_id,
    )

    ifeval_res = None
    if cfg["evaluation"].get("run_ifeval", False):
        ifeval_res = run_ifeval_if_available(
            model_name=cfg["model"]["name"],
            model_revision=cfg["model"]["revision"],
            adapter_path=checkpoint_dir,
            output_dir=run_dir,
            limit=cfg["evaluation"].get("ifeval_num_samples"),
        )

    np.savez_compressed(
        per_ex_path,
        per_example_nll_sum=eval_out["per_example_nll_sum"],
        per_example_target_tokens=eval_out["per_example_target_tokens"],
    )

    first_loss = loss_history[0]["loss"] if loss_history else None
    last_loss = loss_history[-1]["loss"] if loss_history else None

    record = {
        "run_id_label": run_id_label,
        "run_type": run_type,
        "strategy": strategy,
        "seed": int(seed),
        "status": "completed",
        "model_name": cfg["model"]["name"],
        "model_revision": cfg["model"]["revision"],
        "dtype": dtype_label,
        "chat_template_source": template_src,
        "checkpoint_dir": str(checkpoint_dir),
        "selection_manifest_path": selection_manifest_path,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "training_data_counts": {
            "num_examples": int(n_train),
            "prompt_tokens": total_prompt_tokens,
            "supervised_target_tokens": total_supervised_tokens,
            "discarded_tokens": total_discarded_tokens,
        },
        "training_summary": {
            "epochs": epochs,
            "optimizer_steps": int(global_step),
            "micro_batch_size": micro_bs,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": micro_bs * grad_accum,
            "initial_loss": first_loss,
            "final_loss": last_loss,
            "loss_decreased": bool(first_loss is not None and last_loss is not None and last_loss < first_loss),
            "invalid_grad_count": int(invalid_grad_count),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 6) if grad_norms else None,
            "max_grad_norm_observed": round(float(np.max(grad_norms)), 6) if grad_norms else None,
            "train_time_seconds": round(train_time, 3),
            "peak_gpu_memory_gb": peak_mem_gb,
        },
        "loss_history": loss_history,
        "checkpoint_reload_verification": reload_check,
        "eval_metrics": eval_out["metrics"],
        "ifeval": ifeval_res,
        "runtime": detect_runtime(),
    }
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
