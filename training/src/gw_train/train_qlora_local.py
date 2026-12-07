"""Track A: Local RTX 5060 (8 GB Blackwell) 4-bit QLoRA SFT trainer.

Enforces strict 8 GB VRAM safety bounds (`max_seq_length <= 2048`,
`per_device_train_batch_size == 1`, `gradient_accumulation_steps >= 16`,
`lora_r <= 16`, `lora_alpha == 32`, `optim == "adamw_8bit"` default) and applies
`filter_training_leakage` against `eval/held_out.jsonl` before any training step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gw_train.common import (
    DEFAULT_SIMILARITY_THRESHOLD,
    apply_chat_template_no_thinking,
    build_sft_config,
    extract_sft_messages,
    filter_supported_kwargs,
    filter_training_leakage,
    load_jsonl,
    sha256_file,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
MAX_SEQ_LENGTH = 2048
REQUIRED_BATCH_SIZE = 1
MIN_GRAD_ACCUM_STEPS = 16
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_OPTIM = "adamw_8bit"
REQUIRED_OPTIM = DEFAULT_OPTIM
ALLOWED_OPTIMS = frozenset({"adamw_8bit", "paged_adamw_8bit", "adamw_torch_fused"})
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class QLoRALocalConfig:
    """Validated configuration for Track A 4-bit QLoRA on RTX 5060 8 GB."""

    model_name: str = DEFAULT_MODEL
    dataset_path: str = "eval/dev.jsonl"
    held_out_path: str = "eval/held_out.jsonl"
    output_dir: str = "training/artifacts/qwen35-4b-qlora"
    max_seq_length: int = MAX_SEQ_LENGTH
    per_device_train_batch_size: int = REQUIRED_BATCH_SIZE
    gradient_accumulation_steps: int = MIN_GRAD_ACCUM_STEPS
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    optim: str = DEFAULT_OPTIM
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def validate_rtx5060_config(cfg: QLoRALocalConfig) -> None:
    """Reject VRAM-unsafe hyperparameters for RTX 5060 8 GB QLoRA training."""
    if not cfg.model_name.strip():
        raise ValueError("model_name must not be empty")
    max_seq = _require_int(cfg.max_seq_length, "max_seq_length")
    if not (1 <= max_seq <= MAX_SEQ_LENGTH):
        raise ValueError(
            f"max_seq_length ({cfg.max_seq_length}) exceeds RTX 5060 safe bound (1..={MAX_SEQ_LENGTH})"
        )
    batch = _require_int(cfg.per_device_train_batch_size, "per_device_train_batch_size")
    if batch != REQUIRED_BATCH_SIZE:
        raise ValueError(
            f"per_device_train_batch_size ({cfg.per_device_train_batch_size}) must equal "
            f"{REQUIRED_BATCH_SIZE} for RTX 5060 8 GB VRAM safety"
        )
    grad_accum = _require_int(cfg.gradient_accumulation_steps, "gradient_accumulation_steps")
    if grad_accum < MIN_GRAD_ACCUM_STEPS:
        raise ValueError(
            f"gradient_accumulation_steps ({cfg.gradient_accumulation_steps}) must be >= "
            f"{MIN_GRAD_ACCUM_STEPS} to preserve effective batch size"
        )
    lora_r = _require_int(cfg.lora_r, "lora_r")
    if not (1 <= lora_r <= DEFAULT_LORA_R):
        raise ValueError(
            f"lora_r ({cfg.lora_r}) must be within 1..={DEFAULT_LORA_R} for Track A QLoRA"
        )
    lora_alpha = _require_int(cfg.lora_alpha, "lora_alpha")
    if lora_alpha != DEFAULT_LORA_ALPHA:
        raise ValueError(
            f"lora_alpha ({cfg.lora_alpha}) must equal {DEFAULT_LORA_ALPHA} for Track A QLoRA"
        )
    lora_dropout = _require_finite_float(cfg.lora_dropout, "lora_dropout")
    if not (0.0 <= lora_dropout < 1.0):
        raise ValueError(f"lora_dropout ({lora_dropout}) must be in [0, 1)")
    if cfg.optim not in ALLOWED_OPTIMS:
        raise ValueError(
            f"optim ({cfg.optim!r}) must be one of {sorted(ALLOWED_OPTIMS)} to keep optimizer states within 8 GB VRAM"
        )
    lr = _require_finite_float(cfg.learning_rate, "learning_rate")
    if lr <= 0.0:
        raise ValueError("learning_rate must be positive")
    epochs = _require_int(cfg.num_train_epochs, "num_train_epochs")
    if epochs < 1:
        raise ValueError("num_train_epochs must be >= 1")
    sim_thresh = _require_finite_float(cfg.similarity_threshold, "similarity_threshold")
    if not (0.0 < sim_thresh <= 1.0):
        raise ValueError(f"similarity_threshold ({sim_thresh}) must be in (0, 1]")


def prepare_qlora_dataset(
    dataset_path: Path | str,
    held_out_path: Path | str,
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[str, int], str, str]:
    """Load training JSONL, enforce held_out anti-leakage guard, and compute checksums."""
    raw_rows = load_jsonl(dataset_path)
    stats: dict[str, int] = {}
    clean_rows = filter_training_leakage(
        raw_rows,
        held_out_path,
        similarity_threshold=similarity_threshold,
        stats_out=stats,
    )
    if not clean_rows:
        raise ValueError(
            f"Dataset {dataset_path} has 0 remaining samples after held_out leakage filtering"
        )
    return clean_rows, stats, sha256_file(dataset_path), sha256_file(held_out_path)


def _maybe_apply_cut_cross_entropy(model: Any) -> tuple[Any, bool]:
    """Hook optional ``cut_cross_entropy`` onto ``model`` if installed and signature-compatible."""
    if importlib.util.find_spec("cut_cross_entropy") is None:
        return model, False

    patch_fn = None
    for mod_name in ("cut_cross_entropy.transformers", "cut_cross_entropy"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        candidate = getattr(mod, "cce_patch", None)
        if callable(candidate):
            patch_fn = candidate
            break
    if patch_fn is None:
        return model, False

    try:
        params = list(inspect.signature(patch_fn).parameters.values())
        accepts_positional = any(
            p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
            for p in params
        )
        if not accepts_positional:
            return model, False
    except (TypeError, ValueError):
        pass

    try:
        patched = patch_fn(model)
    except Exception as exc:
        _LOGGER.warning("Skipping cut_cross_entropy patch: %s", exc)
        return model, False
    return (model if patched is None else patched), True


def _run_gpu_qlora_training(
    cfg: QLoRALocalConfig,
    clean_rows: list[dict[str, Any]],
) -> None:
    """Execute 4-bit NF4 QLoRA SFT using lazy ML library imports."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    cuda_available = hasattr(torch, "cuda") and bool(torch.cuda.is_available())
    if cuda_available:
        cuda_backends = getattr(getattr(torch, "backends", None), "cuda", None)
        matmul_backend = getattr(cuda_backends, "matmul", None)
        if matmul_backend is not None and hasattr(matmul_backend, "allow_tf32"):
            matmul_backend.allow_tf32 = True
        cudnn_backend = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
            cudnn_backend.allow_tf32 = True

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_extra_kwargs = filter_supported_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {"attn_implementation": "sdpa"},
    )
    device_map: dict[str, int] | str = {"": 0} if cuda_available else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        **model_extra_kwargs,
    )
    model.config.use_cache = False
    kbit_extra_kwargs = filter_supported_kwargs(
        prepare_model_for_kbit_training,
        {"gradient_checkpointing_kwargs": {"use_reentrant": False}},
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        **kbit_extra_kwargs,
    )
    model, _ = _maybe_apply_cut_cross_entropy(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    formatted_rows = []
    for row in clean_rows:
        messages = extract_sft_messages(row, require_assistant=True)
        raw_tools = row.get("tools")
        tools = [dict(t) for t in raw_tools] if isinstance(raw_tools, list) and raw_tools else None
        formatted_rows.append(
            {
                "text": apply_chat_template_no_thinking(
                    tokenizer,
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    tools=tools,
                )
            }
        )
    dataset = Dataset.from_list(formatted_rows)

    optional_sft_kwargs: dict[str, Any] = {
        "tf32": True,
        "packing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": True,
    }
    if importlib.util.find_spec("liger_kernel") is not None:
        optional_sft_kwargs["use_liger_kernel"] = True

    training_args = build_sft_config(
        SFTConfig,
        max_seq_length=cfg.max_seq_length,
        optional_kwargs=optional_sft_kwargs,
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        optim=cfg.optim,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=lora_config,
        args=training_args,
    )
    trainer.train()
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)


def run_local_qlora(
    cfg: QLoRALocalConfig,
    *,
    dry_run: bool = False,
    out_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate config & dataset leakage guard, then run or dry-run Track A QLoRA."""
    validate_rtx5060_config(cfg)
    clean_rows, stats, raw_sha, held_out_sha = prepare_qlora_dataset(
        cfg.dataset_path,
        cfg.held_out_path,
        similarity_threshold=cfg.similarity_threshold,
    )

    canonical_filtered = "\n".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) for row in clean_rows
    ).encode("utf-8")
    filtered_sha = hashlib.sha256(canonical_filtered).hexdigest()

    summary: dict[str, Any] = {
        "track": "track_a_rtx5060_qlora",
        "dry_run": dry_run,
        "config": asdict(cfg),
        "dataset_sha256": raw_sha,
        "filtered_dataset_sha256": filtered_sha,
        "held_out_sha256": held_out_sha,
        "sample_count": len(clean_rows),
        "leakage_stats": stats,
    }

    if out_config_path is not None:
        target = Path(out_config_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not dry_run:
        _run_gpu_qlora_training(cfg, clean_rows)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track A: RTX 5060 8 GB 4-bit QLoRA SFT pipeline."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="eval/dev.jsonl")
    parser.add_argument("--held-out", default="eval/held_out.jsonl")
    parser.add_argument("--output-dir", default="training/artifacts/qwen35-4b-qlora")
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=REQUIRED_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=MIN_GRAD_ACCUM_STEPS)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--optim", default=DEFAULT_OPTIM)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--out-config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = QLoRALocalConfig(
        model_name=args.model,
        dataset_path=args.dataset,
        held_out_path=args.held_out,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        optim=args.optim,
        similarity_threshold=args.similarity_threshold,
    )
    summary = run_local_qlora(cfg, dry_run=args.dry_run, out_config_path=args.out_config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
