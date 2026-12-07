"""Offline PEFT LoRA merge to BF16 + leakage-guarded llmcompressor FP8 calibration on Modal L4.

Zero top-level third-party imports (except optional ``modal`` gated cleanly like
``train_modal_bf16_dpo.py``) so ``--dry-run`` and offline unit tests run with
standard library Python only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gw_train.common import (
    DEFAULT_SIMILARITY_THRESHOLD,
    apply_chat_template_no_thinking,
    extract_sft_messages,
    filter_supported_kwargs,
    filter_training_leakage,
    load_jsonl,
    sha256_file,
)

APP_NAME = "gw-merge-and-quantize"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_ADAPTER_PATH = "/artifacts/qwen35-4b-bf16-dpo/final"
DEFAULT_MERGED_OUTPUT_DIR = "/artifacts/qwen35-4b-dpo-merged-bf16"
DEFAULT_FP8_OUTPUT_DIR = "/artifacts/qwen35-4b-dpo-fp8"
DEFAULT_CALIBRATION_FILE = "eval/dev.jsonl"
DEFAULT_HELD_OUT_FILE = "eval/held_out.jsonl"
DEFAULT_NUM_CALIBRATION_SAMPLES = 256
DEFAULT_MAX_SEQ_LENGTH = 2048
DEFAULT_SCHEME = "FP8_DYNAMIC"
SUPPORTED_FP8_SCHEMES = frozenset({"FP8_DYNAMIC", "FP8"})
DEFAULT_IGNORE_MODULES: tuple[str, ...] = (
    "re:.*lm_head",
    "re:.*visual.*",
    "re:.*linear_attn.*",
    "re:.*mtp.*",
)
DEFAULT_KV_CACHE_SCHEME: dict[str, Any] = {
    "num_bits": 8,
    "type": "float",
    "symmetric": True,
    "dynamic": False,
    "strategy": "tensor",
}
MODAL_GPU = "L4"
MODAL_MAX_CONTAINERS = 1
HF_CACHE_VOLUME_NAME = "gw-hf-cache"
ARTIFACTS_VOLUME_NAME = "gw-train-artifacts"
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MergeQuantConfig:
    """Validated configuration for BF16 LoRA merge and FP8 calibration."""

    base_model: str = DEFAULT_BASE_MODEL
    adapter_path: str = DEFAULT_ADAPTER_PATH
    merged_output_dir: str = DEFAULT_MERGED_OUTPUT_DIR
    fp8_output_dir: str = DEFAULT_FP8_OUTPUT_DIR
    calibration_file: str = DEFAULT_CALIBRATION_FILE
    held_out_file: str = DEFAULT_HELD_OUT_FILE
    num_calibration_samples: int = DEFAULT_NUM_CALIBRATION_SAMPLES
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    scheme: str = DEFAULT_SCHEME
    calibrate_kv: bool = False
    strip_vision_tower: bool = False
    ignore_modules: tuple[str, ...] = DEFAULT_IGNORE_MODULES
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    hf_repo: str | None = None
    gpu: str = MODAL_GPU
    max_containers: int = MODAL_MAX_CONTAINERS


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _require_hf_repo(hf_repo: str | None) -> str | None:
    if hf_repo is None:
        return None
    if not isinstance(hf_repo, str) or any(ch.isspace() for ch in hf_repo):
        raise ValueError(
            f"hf_repo must be a valid Hugging Face repo id (e.g. 'org/model'), got {hf_repo!r}"
        )
    cleaned = hf_repo.strip()
    if not cleaned:
        return None
    segments = cleaned.split("/")
    if any(seg in {"", ".", ".."} or ".." in seg for seg in segments) or not _HF_REPO_RE.fullmatch(
        cleaned
    ):
        raise ValueError(
            f"hf_repo must be a valid Hugging Face repo id (e.g. 'org/model'), got {hf_repo!r}"
        )
    return cleaned


def resolve_merge_quant_config(
    *,
    base_model: str | None = None,
    adapter_path: str | None = None,
    merged_output_dir: str | None = None,
    fp8_output_dir: str | None = None,
    calibration_file: str | None = None,
    held_out_file: str | None = None,
    leakage_check_file: str | None = None,
    num_calibration_samples: int | None = None,
    max_seq_length: int | None = None,
    scheme: str | None = None,
    calibrate_kv: bool = False,
    strip_vision_tower: bool = False,
    ignore_modules: Sequence[str] | None = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    hf_repo: str | None = None,
    gpu: str = MODAL_GPU,
    max_containers: int = MODAL_MAX_CONTAINERS,
) -> dict[str, Any]:
    """Resolve and validate configuration for LoRA merge + FP8 quantization."""
    resolved_base = _require_non_empty_str(
        base_model if base_model is not None else os.environ.get("GW_MERGE_BASE_MODEL", DEFAULT_BASE_MODEL),
        "base_model",
    )
    resolved_adapter = _require_non_empty_str(
        adapter_path if adapter_path is not None else os.environ.get("GW_MERGE_ADAPTER_PATH", DEFAULT_ADAPTER_PATH),
        "adapter_path",
    )
    resolved_merged_dir = _require_non_empty_str(
        merged_output_dir
        if merged_output_dir is not None
        else os.environ.get("GW_MERGE_BF16_DIR", DEFAULT_MERGED_OUTPUT_DIR),
        "merged_output_dir",
    )
    resolved_fp8_dir = _require_non_empty_str(
        fp8_output_dir if fp8_output_dir is not None else os.environ.get("GW_MERGE_FP8_DIR", DEFAULT_FP8_OUTPUT_DIR),
        "fp8_output_dir",
    )
    resolved_calib = _require_non_empty_str(
        calibration_file
        if calibration_file is not None
        else os.environ.get("GW_MERGE_CALIBRATION_FILE", DEFAULT_CALIBRATION_FILE),
        "calibration_file",
    )
    if held_out_file is not None and leakage_check_file is not None and held_out_file != leakage_check_file:
        raise ValueError("Pass only one of held_out_file or leakage_check_file")
    raw_held_out = (
        held_out_file
        if held_out_file is not None
        else (
            leakage_check_file
            if leakage_check_file is not None
            else os.environ.get("GW_MERGE_HELD_OUT_FILE", DEFAULT_HELD_OUT_FILE)
        )
    )
    resolved_held_out = _require_non_empty_str(raw_held_out, "held_out_file")

    resolved_num_samples = _require_pos_int(
        DEFAULT_NUM_CALIBRATION_SAMPLES if num_calibration_samples is None else num_calibration_samples,
        "num_calibration_samples",
    )
    resolved_max_seq = _require_pos_int(
        DEFAULT_MAX_SEQ_LENGTH if max_seq_length is None else max_seq_length,
        "max_seq_length",
    )

    resolved_scheme = _require_non_empty_str(
        scheme if scheme is not None else os.environ.get("GW_MERGE_FP8_SCHEME", DEFAULT_SCHEME),
        "scheme",
    ).upper()
    if resolved_scheme not in SUPPORTED_FP8_SCHEMES:
        raise ValueError(
            f"Unsupported FP8 scheme {resolved_scheme!r}; expected one of {sorted(SUPPORTED_FP8_SCHEMES)}"
        )

    resolved_calibrate_kv = _require_bool(calibrate_kv, "calibrate_kv")
    resolved_strip_vision = _require_bool(strip_vision_tower, "strip_vision_tower")

    if ignore_modules is None:
        resolved_ignore = list(DEFAULT_IGNORE_MODULES)
    else:
        if isinstance(ignore_modules, (str, bytes)):
            raise ValueError("ignore_modules must be a sequence of module patterns")
        resolved_ignore = [_require_non_empty_str(item, "ignore_modules[]") for item in ignore_modules]
        if not resolved_ignore:
            raise ValueError("ignore_modules must not be empty")

    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(float(similarity_threshold))
        or not (0.0 < float(similarity_threshold) <= 1.0)
    ):
        raise ValueError(
            f"similarity_threshold must be a finite number in (0, 1], got {similarity_threshold!r}"
        )

    if gpu != MODAL_GPU:
        raise ValueError(f"Modal GPU must be {MODAL_GPU!r}, got {gpu!r}")
    checked_max_containers = _require_pos_int(max_containers, "max_containers")
    if checked_max_containers != MODAL_MAX_CONTAINERS:
        raise ValueError(
            f"max_containers must be {MODAL_MAX_CONTAINERS} for free-credit safety"
        )
    resolved_hf_repo = _require_hf_repo(hf_repo)

    cfg = MergeQuantConfig(
        base_model=resolved_base,
        adapter_path=resolved_adapter,
        merged_output_dir=resolved_merged_dir,
        fp8_output_dir=resolved_fp8_dir,
        calibration_file=resolved_calib,
        held_out_file=resolved_held_out,
        num_calibration_samples=resolved_num_samples,
        max_seq_length=resolved_max_seq,
        scheme=resolved_scheme,
        calibrate_kv=resolved_calibrate_kv,
        strip_vision_tower=resolved_strip_vision,
        ignore_modules=tuple(resolved_ignore),
        similarity_threshold=float(similarity_threshold),
        hf_repo=resolved_hf_repo,
        gpu=gpu,
        max_containers=checked_max_containers,
    )
    out = asdict(cfg)
    out["ignore_modules"] = list(cfg.ignore_modules)
    out["leakage_check_file"] = cfg.held_out_file
    return out


def prepare_calibration_dataset(
    calibration_file: Path | str,
    held_out_file: Path | str,
    *,
    num_samples: int = DEFAULT_NUM_CALIBRATION_SAMPLES,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[str, int], str, str]:
    """Load calibration rows and enforce ``filter_training_leakage`` against held-out eval."""
    checked_num = _require_pos_int(num_samples, "num_samples")
    raw_rows = load_jsonl(calibration_file)
    stats: dict[str, int] = {}
    clean_rows = filter_training_leakage(
        raw_rows,
        held_out_file,
        similarity_threshold=similarity_threshold,
        stats_out=stats,
    )
    if not clean_rows:
        raise ValueError(
            f"Calibration dataset {calibration_file} has 0 remaining samples after held_out leakage filtering"
        )
    selected = clean_rows[:checked_num]
    return selected, stats, sha256_file(calibration_file), sha256_file(held_out_file)


def _format_calibration_row(tokenizer: Any, row: Mapping[str, Any]) -> str:
    messages = extract_sft_messages(row, require_assistant=False)
    has_assistant = any(m.get("role") == "assistant" for m in messages)
    if not has_assistant:
        if row.get("task_type") == "tool_call" and isinstance(row.get("expected_tool_call"), Mapping):
            tc = row["expected_tool_call"]
            messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_calib_0",
                            "type": "function",
                            "function": {
                                "name": tc.get("name", ""),
                                "arguments": tc.get("arguments") or {},
                            },
                        }
                    ],
                },
            ]
            has_assistant = True
        elif row.get("expected_json") is not None:
            messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": json.dumps(row["expected_json"], ensure_ascii=False),
                },
            ]
            has_assistant = True

    raw_tools = row.get("tools")
    tools = [dict(t) for t in raw_tools] if isinstance(raw_tools, list) and raw_tools else None
    return str(
        apply_chat_template_no_thinking(
            tokenizer,
            messages,
            tokenize=False,
            add_generation_prompt=not has_assistant,
            tools=tools,
        )
    )


def merge_lora_to_bf16(
    *,
    base_model: str,
    adapter_path: Path | str,
    merged_output_dir: Path | str,
    strip_vision_tower: bool = False,
) -> dict[str, Any]:
    """Load base model in BF16, merge PEFT LoRA via ``merge_and_unload()``, and save cleanly."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(adapter_path)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"PEFT adapter directory does not exist: {adapter_dir}")

    out_dir = Path(merged_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_source = (
        str(adapter_dir)
        if (adapter_dir / "tokenizer_config.json").is_file()
        else base_model
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = filter_supported_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": False,
        },
    )
    base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    stripped = False
    if strip_vision_tower:
        if hasattr(merged_model, "visual"):
            try:
                delattr(merged_model, "visual")
                stripped = True
            except AttributeError:
                pass
        inner = getattr(merged_model, "model", None)
        if inner is not None and hasattr(inner, "visual"):
            try:
                delattr(inner, "visual")
                stripped = True
            except AttributeError:
                pass
        cfg_obj = getattr(merged_model, "config", None)
        if cfg_obj is not None and hasattr(cfg_obj, "vision_config"):
            cfg_obj.vision_config = None

    save_kwargs = filter_supported_kwargs(merged_model.save_pretrained, {"safe_serialization": True})
    merged_model.save_pretrained(str(out_dir), **save_kwargs)
    tokenizer.save_pretrained(str(out_dir))

    del peft_model, base, merged_model
    gc.collect()
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "merged_output_dir": str(out_dir),
        "base_model": base_model,
        "adapter_path": str(adapter_dir),
        "stripped_vision_tower": stripped,
    }


def _run_forward_sanity_check(
    model: Any,
    tokenizer: Any,
    torch_mod: Any,
    *,
    prompt: str = 'Xin chào, trả về JSON {"ok": true}.',
) -> dict[str, Any]:
    """Run a 1-prompt forward pass and assert logits are non-empty and finite."""
    encoded = tokenizer(prompt, return_tensors="pt")
    device = getattr(model, "device", None)
    if device is not None and isinstance(encoded, Mapping):
        moved: dict[str, Any] = {}
        for k, v in encoded.items():
            moved[k] = v.to(device) if hasattr(v, "to") else v
        encoded = moved

    no_grad_ctx = torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else None
    if no_grad_ctx is not None:
        with no_grad_ctx:
            outputs = model(**encoded)
    else:
        outputs = model(**encoded)

    logits = getattr(outputs, "logits", None)
    if logits is not None and hasattr(torch_mod, "isfinite"):
        finite_res = torch_mod.isfinite(logits)
        all_finite = finite_res.all() if hasattr(finite_res, "all") else finite_res
        if hasattr(all_finite, "item"):
            all_finite = all_finite.item()
        if not bool(all_finite):
            raise RuntimeError("FP8 quantized model forward sanity check produced non-finite logits")
    shape = list(logits.shape) if logits is not None and hasattr(logits, "shape") else None
    return {"passed": True, "logits_shape": shape}


def quantize_fp8_calibrated(
    *,
    merged_model_dir: Path | str,
    fp8_output_dir: Path | str,
    calibration_rows: Sequence[Mapping[str, Any]] | None = None,
    calibration_file: Path | str = DEFAULT_CALIBRATION_FILE,
    held_out_file: Path | str = DEFAULT_HELD_OUT_FILE,
    num_calibration_samples: int = DEFAULT_NUM_CALIBRATION_SAMPLES,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    scheme: str = DEFAULT_SCHEME,
    calibrate_kv: bool = False,
    ignore_modules: Sequence[str] = DEFAULT_IGNORE_MODULES,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Quantize a merged BF16 model to FP8 via ``llmcompressor.oneshot`` with leakage guard."""
    checked_scheme = _require_non_empty_str(scheme, "scheme").upper()
    if checked_scheme not in SUPPORTED_FP8_SCHEMES:
        raise ValueError(
            f"Unsupported FP8 scheme {checked_scheme!r}; expected one of {sorted(SUPPORTED_FP8_SCHEMES)}"
        )
    checked_calibrate_kv = _require_bool(calibrate_kv, "calibrate_kv")
    checked_num = _require_pos_int(num_calibration_samples, "num_calibration_samples")
    checked_max_seq = _require_pos_int(max_seq_length, "max_seq_length")
    ignore_list = [_require_non_empty_str(p, "ignore_modules[]") for p in ignore_modules]

    # Always enforce anti-leakage against held_out_file before calibrating.
    leakage_stats: dict[str, int] = {}
    raw_rows = (
        list(calibration_rows)
        if calibration_rows is not None
        else load_jsonl(calibration_file)
    )
    clean_rows = filter_training_leakage(
        raw_rows,
        held_out_file,
        similarity_threshold=similarity_threshold,
        stats_out=leakage_stats,
    )
    if not clean_rows:
        raise ValueError(
            "Calibration dataset has 0 remaining samples after held_out leakage filtering"
        )
    selected_rows = clean_rows[:checked_num]

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from llmcompressor import oneshot
    except ImportError:
        from llmcompressor.transformers import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    merged_dir = Path(merged_model_dir)
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged BF16 directory does not exist: {merged_dir}")
    out_dir = Path(fp8_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir), trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    calib_texts = [{"text": _format_calibration_row(tokenizer, row)} for row in selected_rows]
    calib_ds = Dataset.from_list(calib_texts)

    load_kwargs = filter_supported_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": False,
        },
    )
    model = AutoModelForCausalLM.from_pretrained(str(merged_dir), **load_kwargs)

    # Ignore lm_head, visual, linear_attn (Gated DeltaNet), and mtp.
    # Only calibrate KV cache (self_attn; linear_attn is excluded in ignore) when calibrate_kv=True.
    modifier_kwargs: dict[str, Any] = {
        "targets": "Linear",
        "scheme": checked_scheme,
        "ignore": ignore_list,
    }
    if checked_calibrate_kv:
        modifier_kwargs["kv_cache_scheme"] = dict(DEFAULT_KV_CACHE_SCHEME)
    recipe = [QuantizationModifier(**modifier_kwargs)]

    oneshot_kwargs: dict[str, Any] = {
        "model": model,
        "dataset": calib_ds,
        "recipe": recipe,
        "output_dir": str(out_dir),
        "max_seq_length": checked_max_seq,
        "num_calibration_samples": len(selected_rows),
    }
    oneshot_kwargs.update(filter_supported_kwargs(oneshot, {"tokenizer": tokenizer}))
    quantized_model = oneshot(**oneshot_kwargs)

    if not (out_dir / "tokenizer_config.json").is_file():
        tokenizer.save_pretrained(str(out_dir))

    check_model = quantized_model if quantized_model is not None else model
    sanity_result = _run_forward_sanity_check(check_model, tokenizer, torch)

    del model, quantized_model, check_model
    gc.collect()
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "fp8_output_dir": str(out_dir),
        "scheme": checked_scheme,
        "calibrate_kv": checked_calibrate_kv,
        "ignore_modules": ignore_list,
        "calibration_samples": len(selected_rows),
        "leakage_stats": leakage_stats,
        "sanity_check": sanity_result,
    }


def _merge_and_quantize_remote(
    cfg_dict: dict[str, Any],
    calibration_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute BF16 LoRA merge followed by leakage-guarded FP8 quantization inside Modal."""
    merge_res = merge_lora_to_bf16(
        base_model=cfg_dict["base_model"],
        adapter_path=cfg_dict["adapter_path"],
        merged_output_dir=cfg_dict["merged_output_dir"],
        strip_vision_tower=bool(cfg_dict.get("strip_vision_tower", False)),
    )
    quant_res = quantize_fp8_calibrated(
        merged_model_dir=cfg_dict["merged_output_dir"],
        fp8_output_dir=cfg_dict["fp8_output_dir"],
        calibration_rows=calibration_rows,
        held_out_file=cfg_dict["held_out_file"],
        num_calibration_samples=int(cfg_dict["num_calibration_samples"]),
        max_seq_length=int(cfg_dict["max_seq_length"]),
        scheme=cfg_dict["scheme"],
        calibrate_kv=bool(cfg_dict.get("calibrate_kv", False)),
        ignore_modules=cfg_dict["ignore_modules"],
        similarity_threshold=float(cfg_dict.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)),
    )
    return {
        "merge": merge_res,
        "quantize": quant_res,
        "output_dir": quant_res["fp8_output_dir"],
    }


def _maybe_upload_to_hf_hub(
    *,
    output_dir: Path,
    hf_repo: str | None,
) -> dict[str, Any] | None:
    """Upload merged FP8 checkpoint to Hugging Face Hub if ``hf_repo`` and ``HF_TOKEN`` are set."""
    if not isinstance(hf_repo, str) or not hf_repo.strip():
        return None
    repo_id = hf_repo.strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"uploaded": False, "repo_id": repo_id, "reason": "HF_TOKEN not set"}

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if hasattr(api, "create_repo"):
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(output_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {output_dir.name} FP8 quantized checkpoint",
    )
    return {"uploaded": True, "repo_id": repo_id}


def get_modal_spec(cfg_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a pure-Python description of the Modal L4 merge+quantize job."""
    return {
        "app_name": APP_NAME,
        "gpu": cfg_dict.get("gpu", MODAL_GPU),
        "max_containers": cfg_dict.get("max_containers", MODAL_MAX_CONTAINERS),
        "volumes": {
            "/root/.cache/huggingface": HF_CACHE_VOLUME_NAME,
            "/artifacts": ARTIFACTS_VOLUME_NAME,
        },
        "base_model": cfg_dict["base_model"],
        "scheme": cfg_dict["scheme"],
        "calibrate_kv": bool(cfg_dict.get("calibrate_kv", False)),
        "ignore_modules": list(cfg_dict["ignore_modules"]),
    }


try:
    import modal as _modal
except ImportError:
    _modal = None

if _modal is not None:
    app = _modal.App(APP_NAME)
    hf_cache_vol = _modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    artifacts_vol = _modal.Volume.from_name(ARTIFACTS_VOLUME_NAME, create_if_missing=True)
    image = _modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch>=2.5.0",
        "transformers>=5.2.0",
        "huggingface_hub>=0.28.0",
        "peft>=0.15.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "llmcompressor>=0.5.0",
        "compressed-tensors>=0.9.0",
        "hf-transfer>=0.1.9",
    )
    _hf_secret_name = os.environ.get("MODAL_HF_SECRET_NAME", "").strip()
    if hasattr(image, "env"):
        image = image.env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "MODAL_HF_SECRET_NAME": _hf_secret_name,
            }
        )
    if hasattr(image, "add_local_python_source"):
        image = image.add_local_python_source("gw_train")
    _local_held_out = Path(DEFAULT_HELD_OUT_FILE)
    if _local_held_out.is_file() and hasattr(image, "add_local_file"):
        image = image.add_local_file(str(_local_held_out), "/root/eval/held_out.jsonl")

    _modal_secrets: list[Any] = []
    if _hf_secret_name and hasattr(_modal, "Secret") and hasattr(_modal.Secret, "from_name"):
        _modal_secrets.append(_modal.Secret.from_name(_hf_secret_name))

    @app.function(
        image=image,
        gpu=MODAL_GPU,
        max_containers=MODAL_MAX_CONTAINERS,
        timeout=7200,
        volumes={
            "/root/.cache/huggingface": hf_cache_vol,
            "/artifacts": artifacts_vol,
        },
        **({"secrets": _modal_secrets} if _modal_secrets else {}),
    )
    def run_merge_and_quantize_job(
        cfg_dict: dict[str, Any],
        calibration_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        merge_res = merge_lora_to_bf16(
            base_model=cfg_dict["base_model"],
            adapter_path=cfg_dict["adapter_path"],
            merged_output_dir=cfg_dict["merged_output_dir"],
            strip_vision_tower=bool(cfg_dict.get("strip_vision_tower", False)),
        )
        if artifacts_vol is not None and hasattr(artifacts_vol, "commit"):
            artifacts_vol.commit()

        remote_held_out = cfg_dict["held_out_file"]
        if not Path(remote_held_out).is_file() and Path("/root/eval/held_out.jsonl").is_file():
            remote_held_out = "/root/eval/held_out.jsonl"
        remote_cfg = dict(cfg_dict)
        remote_cfg["held_out_file"] = remote_held_out

        quant_res = quantize_fp8_calibrated(
            merged_model_dir=remote_cfg["merged_output_dir"],
            fp8_output_dir=remote_cfg["fp8_output_dir"],
            calibration_rows=calibration_rows,
            held_out_file=remote_cfg["held_out_file"],
            num_calibration_samples=int(remote_cfg["num_calibration_samples"]),
            max_seq_length=int(remote_cfg["max_seq_length"]),
            scheme=remote_cfg["scheme"],
            calibrate_kv=bool(remote_cfg.get("calibrate_kv", False)),
            ignore_modules=remote_cfg["ignore_modules"],
            similarity_threshold=float(remote_cfg.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)),
        )
        if artifacts_vol is not None and hasattr(artifacts_vol, "commit"):
            artifacts_vol.commit()
        result: dict[str, Any] = {
            "merge": merge_res,
            "quantize": quant_res,
            "output_dir": quant_res["fp8_output_dir"],
        }
        hf_upload = _maybe_upload_to_hf_hub(
            output_dir=Path(result["output_dir"]),
            hf_repo=cfg_dict.get("hf_repo"),
        )
        if hf_upload is not None:
            result["hf_upload"] = hf_upload
        return result

    if hasattr(app, "local_entrypoint"):
        @app.local_entrypoint()
        def local_entrypoint(
            base_model: str = DEFAULT_BASE_MODEL,
            adapter_path: str = DEFAULT_ADAPTER_PATH,
            merged_output_dir: str = DEFAULT_MERGED_OUTPUT_DIR,
            fp8_output_dir: str = DEFAULT_FP8_OUTPUT_DIR,
            calibration_file: str = DEFAULT_CALIBRATION_FILE,
            held_out: str = DEFAULT_HELD_OUT_FILE,
            num_calibration_samples: int = DEFAULT_NUM_CALIBRATION_SAMPLES,
            scheme: str = DEFAULT_SCHEME,
            calibrate_kv: bool = False,
            strip_vision_tower: bool = False,
            hf_repo: str = "",
        ) -> None:
            cfg = resolve_merge_quant_config(
                base_model=base_model,
                adapter_path=adapter_path,
                merged_output_dir=merged_output_dir,
                fp8_output_dir=fp8_output_dir,
                calibration_file=calibration_file,
                held_out_file=held_out,
                num_calibration_samples=num_calibration_samples,
                scheme=scheme,
                calibrate_kv=calibrate_kv,
                strip_vision_tower=strip_vision_tower,
                hf_repo=hf_repo or None,
            )
            summary = run_merge_and_quantize_pipeline(cfg, dry_run=False, use_app_run=False)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
else:
    app = None
    hf_cache_vol = None
    artifacts_vol = None
    image = None
    run_merge_and_quantize_job = None


def create_modal_app() -> tuple[Any, Any, Any, Any]:
    """Return module-level Modal App, GPU L4 function, and Volumes (Modal >= 1.6.4)."""
    if app is None or run_merge_and_quantize_job is None:
        raise ModuleNotFoundError("The 'modal' package (>= 1.6.4) is required for live Modal runs.")
    return app, run_merge_and_quantize_job, hf_cache_vol, artifacts_vol


def run_merge_and_quantize_pipeline(
    cfg_dict: dict[str, Any],
    *,
    dry_run: bool = False,
    out_config_path: Path | str | None = None,
    use_app_run: bool = True,
) -> dict[str, Any]:
    """Enforce anti-leakage on calibration data and run (or dry-run) Modal merge+FP8 quant."""
    clean_calib, leakage_stats, calib_sha, held_out_sha = prepare_calibration_dataset(
        cfg_dict["calibration_file"],
        cfg_dict["held_out_file"],
        num_samples=int(cfg_dict["num_calibration_samples"]),
        similarity_threshold=float(cfg_dict.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)),
    )
    filtered_sha = hashlib.sha256(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in clean_calib).encode(
            "utf-8"
        )
    ).hexdigest()

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "modal_spec": get_modal_spec(cfg_dict),
        "config": dict(cfg_dict),
        "calibration_dataset_sha256": calib_sha,
        "filtered_calibration_sha256": filtered_sha,
        "held_out_sha256": held_out_sha,
        "calibration_count": len(clean_calib),
        "leakage_stats": leakage_stats,
    }

    if out_config_path is not None:
        target = Path(out_config_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not dry_run:
        if cfg_dict.get("hf_repo") and not os.environ.get("MODAL_HF_SECRET_NAME", "").strip():
            _LOGGER.warning(
                "hf_repo=%r is set while MODAL_HF_SECRET_NAME is unset; "
                "Modal remote job will not mount an HF_TOKEN secret.",
                cfg_dict["hf_repo"],
            )
        modal_app, modal_fn, _, _ = create_modal_app()
        if not use_app_run or getattr(modal_app, "_running_app", None):
            summary["remote_result"] = modal_fn.remote(cfg_dict, clean_calib)
        else:
            with modal_app.run():
                summary["remote_result"] = modal_fn.remote(cfg_dict, clean_calib)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge BF16 LoRA adapter and quantize to calibrated FP8 via Modal L4."
    )
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--merged-output-dir", default=None)
    parser.add_argument("--fp8-output-dir", default=None)
    parser.add_argument("--calibration-file", default=None)
    parser.add_argument("--held-out", default=None)
    parser.add_argument("--num-calibration-samples", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--scheme", choices=sorted(SUPPORTED_FP8_SCHEMES), default=None)
    parser.add_argument("--calibrate-kv", action="store_true")
    parser.add_argument("--strip-vision-tower", action="store_true")
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--out-config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = resolve_merge_quant_config(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        merged_output_dir=args.merged_output_dir,
        fp8_output_dir=args.fp8_output_dir,
        calibration_file=args.calibration_file,
        held_out_file=args.held_out,
        num_calibration_samples=args.num_calibration_samples,
        max_seq_length=args.max_seq_length,
        scheme=args.scheme,
        calibrate_kv=args.calibrate_kv,
        strip_vision_tower=args.strip_vision_tower,
        similarity_threshold=args.similarity_threshold,
        hf_repo=args.hf_repo,
    )
    summary = run_merge_and_quantize_pipeline(
        cfg,
        dry_run=args.dry_run,
        out_config_path=args.out_config,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
