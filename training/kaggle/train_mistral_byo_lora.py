"""Kaggle T4/P100 4-bit NF4 QLoRA trainer exporting an unquantized Cloudflare BYO-LoRA adapter.

Self-contained script with ZERO top-level third-party imports so ``--dry-run`` and
offline tests work with stdlib only and Kaggle script execution runs without extra
local packages.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
DEFAULT_SFT_DATASET = "/kaggle/input/edge-gw-distill-v1/train_sft.jsonl"
DEFAULT_OUTPUT_DIR = "/kaggle/working/mistral7b-byo-lora"

CF_BYO_LORA_MAX_RANK = 32
CF_BYO_LORA_MAX_BYTES = 300 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024
TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class KaggleByoLoraConfig:
    """Hyperparameters and paths for Mistral-7B CF BYO-LoRA QLoRA training."""

    base_model: str = DEFAULT_BASE_MODEL
    sft_dataset_path: str = DEFAULT_SFT_DATASET
    output_dir: str = DEFAULT_OUTPUT_DIR
    hf_repo: str | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 1536
    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True


def validate_config(cfg: KaggleByoLoraConfig) -> None:
    """Validate CF BYO-LoRA and Kaggle T4/P100 safety bounds."""
    if cfg.base_model != DEFAULT_BASE_MODEL:
        raise ValueError(
            f"CF BYO-LoRA base_model must be {DEFAULT_BASE_MODEL!r}, got {cfg.base_model!r}"
        )
    if not isinstance(cfg.sft_dataset_path, str) or not cfg.sft_dataset_path.strip():
        raise ValueError("sft_dataset_path must not be empty")
    if not isinstance(cfg.output_dir, str) or not cfg.output_dir.strip():
        raise ValueError("output_dir must not be empty")
    resolved_out = Path(cfg.output_dir).resolve()
    if resolved_out == resolved_out.parent:
        raise ValueError(f"output_dir must not be filesystem root: {cfg.output_dir!r}")
    if isinstance(cfg.lora_r, bool) or not isinstance(cfg.lora_r, int) or not (1 <= cfg.lora_r <= CF_BYO_LORA_MAX_RANK):
        raise ValueError(f"lora_r must be in 1..{CF_BYO_LORA_MAX_RANK}, got {cfg.lora_r!r}")
    if isinstance(cfg.lora_alpha, bool) or not isinstance(cfg.lora_alpha, int) or cfg.lora_alpha < 1:
        raise ValueError(f"lora_alpha must be >= 1, got {cfg.lora_alpha!r}")
    if not isinstance(cfg.fp16, bool) or not isinstance(cfg.bf16, bool):
        raise ValueError("fp16 and bf16 must be booleans")
    if not cfg.fp16 or cfg.bf16:
        raise ValueError("Kaggle T4/P100 config requires fp16=True and bf16=False")
    if not isinstance(cfg.gradient_checkpointing, bool):
        raise ValueError("gradient_checkpointing must be a boolean")
    if isinstance(cfg.max_seq_length, bool) or not isinstance(cfg.max_seq_length, int) or cfg.max_seq_length < 1:
        raise ValueError(f"max_seq_length must be >= 1, got {cfg.max_seq_length!r}")
    if isinstance(cfg.per_device_train_batch_size, bool) or cfg.per_device_train_batch_size != 1:
        raise ValueError("per_device_train_batch_size must be 1 for 16 GB Kaggle GPU safety")
    if isinstance(cfg.gradient_accumulation_steps, bool) or cfg.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1")
    if isinstance(cfg.num_train_epochs, bool) or not isinstance(cfg.num_train_epochs, int) or cfg.num_train_epochs < 1:
        raise ValueError(f"num_train_epochs must be >= 1, got {cfg.num_train_epochs!r}")
    if (
        isinstance(cfg.learning_rate, bool)
        or not isinstance(cfg.learning_rate, (int, float))
        or not math.isfinite(float(cfg.learning_rate))
        or float(cfg.learning_rate) <= 0.0
    ):
        raise ValueError(f"learning_rate must be a finite positive number, got {cfg.learning_rate!r}")
    if (
        isinstance(cfg.lora_dropout, bool)
        or not isinstance(cfg.lora_dropout, (int, float))
        or not math.isfinite(float(cfg.lora_dropout))
        or not (0.0 <= float(cfg.lora_dropout) < 1.0)
    ):
        raise ValueError(f"lora_dropout must be finite and in [0, 1), got {cfg.lora_dropout!r}")
    if cfg.hf_repo is not None:
        if not isinstance(cfg.hf_repo, str) or any(ch.isspace() for ch in cfg.hf_repo):
            raise ValueError(
                f"hf_repo must be 'owner/repo' without whitespace, got {cfg.hf_repo!r}"
            )
        segments = cfg.hf_repo.split("/")
        if (
            any(seg in {"", ".", ".."} or ".." in seg for seg in segments)
            or not _HF_REPO_RE.fullmatch(cfg.hf_repo)
        ):
            raise ValueError(
                f"hf_repo must be 'owner/repo' without '.', '..', or empty segments, got {cfg.hf_repo!r}"
            )


def _extract_messages_without_tools(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract standard chat messages, ignoring any `tools` field for CF BYO-LoRA."""
    raw_messages = row.get("messages")
    messages: list[dict[str, Any]] = []
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if isinstance(msg, Mapping):
                role = msg.get("role")
                content = msg.get("content")
                if isinstance(role, str) and isinstance(content, str):
                    messages.append({"role": role, "content": content})
    elif "input_redacted_json" in row:
        redacted = row.get("input_redacted_json")
        if isinstance(redacted, str):
            try:
                redacted = json.loads(redacted)
            except json.JSONDecodeError:
                redacted = [{"role": "user", "content": redacted}]
        if isinstance(redacted, list):
            for msg in redacted:
                if isinstance(msg, Mapping) and isinstance(msg.get("role"), str) and isinstance(msg.get("content"), str):
                    messages.append({"role": msg["role"], "content": msg["content"]})
        out_val = row.get("output_json")
        if out_val is not None:
            out_text = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
            if out_text.strip():
                messages.append({"role": "assistant", "content": out_text})

    if not messages:
        raise ValueError("SFT record missing valid messages")
    has_assistant = any(
        m.get("role") == "assistant" and isinstance(m.get("content"), str) and bool(m["content"].strip())
        for m in messages
    )
    if not has_assistant:
        raise ValueError("SFT json_extract record missing non-empty assistant turn")
    return messages


def load_json_extract_sft_rows(sft_path: Path | str) -> tuple[list[dict[str, Any]], int]:
    """Load SFT JSONL and retain only ``task_type == 'json_extract'`` rows (ignoring ``tools``)."""
    path = Path(sft_path)
    total = 0
    filtered: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            trimmed = raw_line.strip()
            if not trimmed:
                continue
            parsed = json.loads(trimmed)
            if not isinstance(parsed, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            total += 1
            if parsed.get("task_type") != "json_extract":
                continue
            msgs = _extract_messages_without_tools(parsed)
            filtered.append(
                {
                    "id": parsed.get("id", f"row-{line_no}"),
                    "task_type": "json_extract",
                    "messages": msgs,
                }
            )
    return filtered, total


def sanitize_cf_adapter_config(adapter_dir: Path | str) -> dict[str, Any]:
    """Rewrite ``adapter_config.json`` for unquantized Cloudflare BYO-LoRA Mistral-7B."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(adapter_cfg, dict):
        raise ValueError("adapter_config.json must decode to a JSON object")

    adapter_cfg["model_type"] = "mistral"
    adapter_cfg["quantization"] = "none"
    adapter_cfg.pop("quantization_config", None)
    adapter_cfg.pop("load_in_4bit", None)
    adapter_cfg.pop("load_in_8bit", None)
    cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    return adapter_cfg


def _validate_safetensors_file(weights_path: Path) -> dict[str, Any]:
    file_size = weights_path.stat().st_size
    if file_size < 8:
        raise ValueError("adapter_model.safetensors is too small to contain a valid header")
    with weights_path.open("rb") as handle:
        prefix = handle.read(8)
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len}")
        header_obj = json.loads(handle.read(header_len).decode("utf-8"))

    if not isinstance(header_obj, dict):
        raise ValueError("Safetensors header must be a JSON object")
    tensor_entries = [(k, v) for k, v in header_obj.items() if k != "__metadata__"]
    if not tensor_entries:
        raise ValueError("Safetensors header must contain at least one tensor")

    data_len = file_size - 8 - header_len
    intervals: list[tuple[int, int, str]] = []
    for name, meta in tensor_entries:
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry {name!r}")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for {name!r}")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Invalid data_offsets for {name!r}")
        begin, end = offsets
        if isinstance(begin, bool) or isinstance(end, bool) or not isinstance(begin, int) or not isinstance(end, int):
            raise ValueError(f"Non-integer data_offsets for {name!r}")
        if begin < 0 or end < begin or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets [{begin}, {end}] for {name!r}")
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        if expected_bytes != (end - begin):
            raise ValueError(f"Byte length mismatch for {name!r}")
        intervals.append((begin, end, name))

    intervals.sort()
    for idx in range(1, len(intervals)):
        if intervals[idx][0] < intervals[idx - 1][1]:
            raise ValueError(
                f"Overlapping safetensors data_offsets between {intervals[idx - 1][2]!r} and {intervals[idx][2]!r}"
            )
    return {"tensor_count": len(tensor_entries), "adapter_safetensors_bytes": file_size}


def validate_cf_adapter_dir(adapter_dir: Path | str) -> dict[str, Any]:
    """Validate exported CF BYO-LoRA directory (config, safetensors bounds, rank <= 32, < 300 MiB)."""
    root = Path(adapter_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Adapter directory is missing or symlinked: {root}")
    resolved_root = root.resolve(strict=True)

    cfg_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise ValueError(f"Missing adapter_config.json in {root}")
    if not weights_path.is_file():
        raise ValueError(f"Missing adapter_model.safetensors in {root}")
    if cfg_path.is_symlink() or weights_path.is_symlink():
        raise ValueError("Symlinks are not allowed inside CF BYO-LoRA adapter directory")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, Mapping):
        raise ValueError("adapter_config.json must be a JSON object")
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or model_type.strip().lower() != "mistral":
        raise ValueError(f"Expected model_type='mistral', got {model_type!r}")
    quantization = cfg.get("quantization")
    if not isinstance(quantization, str) or quantization.strip().lower() != "none":
        raise ValueError(f"Expected quantization='none', got {quantization!r}")
    if cfg.get("quantization_config") is not None or cfg.get("load_in_4bit") or cfg.get("load_in_8bit"):
        raise ValueError("Quantization metadata must be absent from CF BYO-LoRA adapter_config.json")

    rank = cfg.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int) or not (1 <= rank <= CF_BYO_LORA_MAX_RANK):
        raise ValueError(f"CF BYO-LoRA rank r must be in 1..{CF_BYO_LORA_MAX_RANK}, got {rank!r}")

    lora_alpha = cfg.get("lora_alpha")
    if (
        isinstance(lora_alpha, bool)
        or not isinstance(lora_alpha, (int, float))
        or not math.isfinite(float(lora_alpha))
        or lora_alpha <= 0
    ):
        raise ValueError(f"CF BYO-LoRA requires positive finite lora_alpha, got {lora_alpha!r}")

    st_info = _validate_safetensors_file(weights_path)

    total_bytes = 0
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"Symlink not allowed inside adapter dir: {entry}")
        resolved_entry = entry.resolve(strict=True)
        if not resolved_entry.is_relative_to(resolved_root):
            raise ValueError(f"Path escapes adapter dir: {entry}")
        if resolved_entry.is_file():
            total_bytes += resolved_entry.stat().st_size

    if total_bytes >= CF_BYO_LORA_MAX_BYTES:
        raise ValueError(
            f"Adapter total size {total_bytes} bytes exceeds CF BYO-LoRA limit (< {CF_BYO_LORA_MAX_BYTES})"
        )

    digest = hashlib.sha256()
    with weights_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    sha256 = digest.hexdigest()
    return {
        "valid": True,
        "adapter_dir": str(resolved_root),
        "model_type": "mistral",
        "quantization": "none",
        "r": rank,
        "lora_alpha": cfg.get("lora_alpha"),
        "tensor_count": st_info["tensor_count"],
        "adapter_safetensors_bytes": st_info["adapter_safetensors_bytes"],
        "adapter_safetensors_sha256": sha256,
        "total_bytes": total_bytes,
    }


def _filter_supported_kwargs(fn_or_cls: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn_or_cls).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _build_sft_config(
    sft_config_cls: Any,
    *,
    max_seq_length: int,
    optional_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    params = inspect.signature(sft_config_cls).parameters
    cfg_kwargs = dict(kwargs)
    if optional_kwargs:
        cfg_kwargs.update(_filter_supported_kwargs(sft_config_cls, optional_kwargs))
    if "max_length" in params:
        cfg_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        cfg_kwargs["max_seq_length"] = max_seq_length
    else:
        cfg_kwargs["max_length"] = max_seq_length
    return sft_config_cls(**cfg_kwargs)


def _maybe_push_hf_hub(out_dir: Path, hf_repo: str | None) -> dict[str, Any] | None:
    repo_id = (hf_repo or "").strip()
    if not repo_id:
        return None
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"uploaded": False, "repo_id": repo_id, "reason": "HF_TOKEN not set"}

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if hasattr(api, "create_repo"):
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Mistral-7B CF BYO-LoRA adapter",
    )
    return {"uploaded": True, "repo_id": repo_id}


def _run_kaggle_qlora_training(
    cfg: KaggleByoLoraConfig,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute 4-bit NF4 QLoRA training and export unquantized CF BYO-LoRA adapter."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(cfg.output_dir).resolve()
    if out_dir == out_dir.parent:
        raise ValueError(f"output_dir must not be filesystem root: {cfg.output_dir!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir.parent / f".{out_dir.name}-checkpoints"
    if checkpoint_dir.resolve().is_relative_to(out_dir):
        raise ValueError(
            f"checkpoint_dir {checkpoint_dir} must not be inside output_dir {out_dir}"
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model: Any = None
    trainer: Any = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_extra_kwargs = _filter_supported_kwargs(
            AutoModelForCausalLM.from_pretrained,
            {"attn_implementation": "sdpa"},
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=False,
            **model_extra_kwargs,
        )
        model.config.use_cache = False
        kbit_extra_kwargs = _filter_supported_kwargs(
            prepare_model_for_kbit_training,
            {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
            if cfg.gradient_checkpointing
            else {},
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
            **kbit_extra_kwargs,
        )

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(TARGET_MODULES),
        )

        texts = [
            {
                "text": tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            }
            for row in rows
        ]
        dataset = Dataset.from_list(texts)

        optional_sft_kwargs: dict[str, Any] = {
            "packing": True,
            "dataloader_num_workers": 2,
            "dataloader_pin_memory": True,
        }
        if cfg.gradient_checkpointing:
            optional_sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

        sft_args = _build_sft_config(
            SFTConfig,
            max_seq_length=cfg.max_seq_length,
            optional_kwargs=optional_sft_kwargs,
            output_dir=str(checkpoint_dir),
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.num_train_epochs,
            fp16=cfg.fp16,
            bf16=cfg.bf16,
            gradient_checkpointing=cfg.gradient_checkpointing,
            optim="paged_adamw_8bit",
            save_strategy="no",
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            peft_config=lora_cfg,
            args=sft_args,
        )
        trainer.train()
        trainer.model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
    finally:
        if trainer is not None:
            del trainer
        if model is not None:
            del model
        gc.collect()
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(checkpoint_dir, ignore_errors=True)

    sanitize_cf_adapter_config(out_dir)
    cf_validation = validate_cf_adapter_dir(out_dir)
    hf_upload = _maybe_push_hf_hub(out_dir, cfg.hf_repo)

    return {
        "output_dir": str(out_dir),
        "trained_samples": len(rows),
        "cf_validation": cf_validation,
        "hf_upload": hf_upload,
    }


def get_kaggle_training_spec(cfg: KaggleByoLoraConfig) -> dict[str, Any]:
    """Return a pure-Python spec description for dry-run and auditability."""
    return {
        "track": "track_c_kaggle_byo_lora",
        "base_model": cfg.base_model,
        "quantization_training": "4bit_nf4_qlora",
        "quantization_export": "none",
        "cf_target_model_type": "mistral",
        "cf_max_rank": CF_BYO_LORA_MAX_RANK,
        "cf_max_bytes": CF_BYO_LORA_MAX_BYTES,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": list(TARGET_MODULES),
        "fp16": cfg.fp16,
        "bf16": cfg.bf16,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "max_seq_length": cfg.max_seq_length,
        "output_dir": cfg.output_dir,
        "hf_repo": cfg.hf_repo,
    }


def run_kaggle_byo_lora(
    cfg: KaggleByoLoraConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate configuration, inspect/filter SFT dataset, and run or dry-run training."""
    validate_config(cfg)
    sft_path = Path(cfg.sft_dataset_path)

    if sft_path.is_file():
        rows, total_rows = load_json_extract_sft_rows(sft_path)
        dataset_exists = True
    elif dry_run:
        rows, total_rows = [], 0
        dataset_exists = False
    else:
        raise FileNotFoundError(f"SFT dataset not found: {sft_path}")

    if not dry_run and not rows:
        raise ValueError(f"SFT dataset {sft_path} contains 0 task_type=='json_extract' rows")

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "spec": get_kaggle_training_spec(cfg),
        "config": asdict(cfg),
        "dataset_exists": dataset_exists,
        "total_sft_rows": total_rows,
        "json_extract_rows": len(rows),
    }

    if not dry_run:
        summary["training_result"] = _run_kaggle_qlora_training(cfg, rows)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kaggle Mistral-7B 4-bit NF4 QLoRA trainer exporting unquantized CF BYO-LoRA."
    )
    parser.add_argument(
        "--sft-dataset",
        default=os.environ.get("SFT_DATASET_PATH", DEFAULT_SFT_DATASET),
        help=f"Path to SFT JSONL (default: {DEFAULT_SFT_DATASET})",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
        help=f"Output adapter directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--hf-repo", default=os.environ.get("HF_REPO"))
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = KaggleByoLoraConfig(
        base_model=args.base_model,
        sft_dataset_path=args.sft_dataset,
        output_dir=args.output_dir,
        hf_repo=(args.hf_repo or "").strip() or None,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_seq_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
    )
    summary = run_kaggle_byo_lora(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
