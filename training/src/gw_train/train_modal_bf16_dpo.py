"""Track B (Modal L4 24 GB BF16 LoRA SFT + DPO) & Track C (Cloudflare BYO-LoRA builder).

Uses modern Modal ``>= 1.6.4`` idioms (``gpu="L4"``, ``max_containers=1``,
``modal.Volume.from_name(..., create_if_missing=True)``, and ``.aio()`` for async
calls), imported lazily so ``--dry-run`` and offline unit tests run with zero
third-party dependencies.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gw_train.common import (
    CF_BYO_LORA_MAX_BYTES,
    CF_BYO_LORA_MAX_RANK,
    CF_BYO_LORA_MODEL_TYPES,
    DEFAULT_SIMILARITY_THRESHOLD,
    _normalize_messages_for_chat_template,
    apply_chat_template_no_thinking,
    build_sft_config,
    extract_sft_messages,
    filter_supported_kwargs,
    filter_training_leakage,
    load_jsonl,
    sha256_file,
    validate_cf_byo_lora_adapter,
)

TRACK_B_MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
DEFAULT_TRACK_B_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_TRACK_C_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
QWEN35_9B_MAX_SEQ_LENGTH = 1536

DEFAULT_DPO_BETA = 0.1
DEFAULT_DPO_LR = 5e-5
DEFAULT_DPO_STAGE_LR = 2e-6
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05

MODAL_GPU = "L4"
MODAL_MAX_CONTAINERS = 1
HF_CACHE_VOLUME_NAME = "gw-hf-cache"
ARTIFACTS_VOLUME_NAME = "gw-train-artifacts"
_OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModalTrainingConfig:
    """Configuration for Track B (BF16 LoRA SFT+DPO) and Track C (CF BYO-LoRA)."""

    track: str = "track_b"
    base_model: str = DEFAULT_TRACK_B_MODEL
    sft_dataset_path: str = "eval/dev.jsonl"
    dpo_dataset_path: str | None = None
    held_out_path: str = "eval/held_out.jsonl"
    output_name: str = "qwen35-4b-bf16-dpo"
    hf_repo: str | None = None
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    dpo_beta: float = DEFAULT_DPO_BETA
    learning_rate: float = DEFAULT_DPO_LR
    dpo_learning_rate: float = DEFAULT_DPO_STAGE_LR
    max_seq_length: int = 2048
    num_sft_epochs: int = 2
    num_dpo_epochs: int = 1
    gpu: str = MODAL_GPU
    max_containers: int = MODAL_MAX_CONTAINERS
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    resume_sft: bool = False
    no_dpo: bool = False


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


def validate_modal_config(cfg: ModalTrainingConfig) -> None:
    """Validate Track B or Track C training parameters."""
    if cfg.track not in {"track_b", "track_c"}:
        raise ValueError(f"Unsupported track {cfg.track!r}; expected 'track_b' or 'track_c'")
    if cfg.track == "track_c" and cfg.dpo_dataset_path is not None:
        raise ValueError("Track C (CF BYO-LoRA) does not support --dpo-dataset; use track_b")
    if cfg.track == "track_b" and cfg.base_model not in TRACK_B_MODELS:
        raise ValueError(
            f"Track B base_model {cfg.base_model!r} must be one of {TRACK_B_MODELS}"
        )
    if (
        not isinstance(cfg.output_name, str)
        or not _OUTPUT_NAME_RE.fullmatch(cfg.output_name)
        or cfg.output_name in {".", ".."}
    ):
        raise ValueError(
            f"output_name must be a single-segment name matching {_OUTPUT_NAME_RE.pattern}, got {cfg.output_name!r}"
        )

    lora_r = _require_int(cfg.lora_r, "lora_r")
    lora_alpha = _require_int(cfg.lora_alpha, "lora_alpha")
    if lora_alpha < 1:
        raise ValueError(f"lora_alpha must be >= 1, got {lora_alpha}")
    lora_dropout = _require_finite_float(cfg.lora_dropout, "lora_dropout")
    if not (0.0 <= lora_dropout < 1.0):
        raise ValueError(f"lora_dropout ({lora_dropout}) must be in [0, 1)")

    max_seq = _require_int(cfg.max_seq_length, "max_seq_length")
    if max_seq < 1:
        raise ValueError(f"max_seq_length must be >= 1, got {max_seq}")
    if cfg.base_model == "Qwen/Qwen3.5-9B" and max_seq > QWEN35_9B_MAX_SEQ_LENGTH:
        raise ValueError(
            f"max_seq_length ({max_seq}) exceeds L4 24 GB safe limit ({QWEN35_9B_MAX_SEQ_LENGTH}) for Qwen/Qwen3.5-9B"
        )

    if cfg.track == "track_c":
        if cfg.base_model != DEFAULT_TRACK_C_MODEL:
            raise ValueError(
                f"Track C base_model must be {DEFAULT_TRACK_C_MODEL!r} for CF BYO-LoRA"
            )
        if not (1 <= lora_r <= CF_BYO_LORA_MAX_RANK):
            raise ValueError(
                f"Track C lora_r ({cfg.lora_r}) must be <= {CF_BYO_LORA_MAX_RANK} for CF BYO-LoRA"
            )
    elif lora_r < 1:
        raise ValueError("lora_r must be >= 1")

    sft_epochs = _require_int(cfg.num_sft_epochs, "num_sft_epochs")
    if sft_epochs < 1:
        raise ValueError(f"num_sft_epochs must be >= 1, got {sft_epochs}")
    dpo_epochs = _require_int(cfg.num_dpo_epochs, "num_dpo_epochs")
    if dpo_epochs < 1:
        raise ValueError(f"num_dpo_epochs must be >= 1, got {dpo_epochs}")

    if cfg.gpu != MODAL_GPU:
        raise ValueError(f"Modal GPU must be {MODAL_GPU!r}, got {cfg.gpu!r}")
    max_containers = _require_int(cfg.max_containers, "max_containers")
    if max_containers != MODAL_MAX_CONTAINERS:
        raise ValueError(
            f"max_containers must be {MODAL_MAX_CONTAINERS} for free-credit safety"
        )
    dpo_beta = _require_finite_float(cfg.dpo_beta, "dpo_beta")
    if dpo_beta <= 0.0:
        raise ValueError("dpo_beta must be positive")
    lr = _require_finite_float(cfg.learning_rate, "learning_rate")
    if lr <= 0.0:
        raise ValueError("learning_rate must be positive")
    dpo_lr = _require_finite_float(cfg.dpo_learning_rate, "dpo_learning_rate")
    if dpo_lr <= 0.0:
        raise ValueError("dpo_learning_rate must be positive")
    sim_thresh = _require_finite_float(cfg.similarity_threshold, "similarity_threshold")
    if not (0.0 < sim_thresh <= 1.0):
        raise ValueError(f"similarity_threshold ({sim_thresh}) must be in (0, 1]")
    if cfg.hf_repo is not None:
        if not isinstance(cfg.hf_repo, str) or any(ch.isspace() for ch in cfg.hf_repo):
            raise ValueError(
                f"hf_repo must be a valid Hugging Face repo id (e.g. 'org/model'), got {cfg.hf_repo!r}"
            )
        segments = cfg.hf_repo.split("/")
        if (
            not cfg.hf_repo
            or any(seg in {"", ".", ".."} or ".." in seg for seg in segments)
            or not _HF_REPO_RE.fullmatch(cfg.hf_repo)
        ):
            raise ValueError(
                f"hf_repo must be a valid Hugging Face repo id (e.g. 'org/model'), got {cfg.hf_repo!r}"
            )


def _extract_assistant_body_from_template(
    full_rendered: Any,
    prompt_rendered: Any,
    fallback: str,
) -> str:
    if (
        not isinstance(full_rendered, str)
        or not isinstance(prompt_rendered, str)
        or not full_rendered.startswith(prompt_rendered)
    ):
        return fallback
    suffix = full_rendered[len(prompt_rendered) :]
    for stop_tok in ("<|im_end|>\n", "<|im_end|>", "</s>\n", "</s>"):
        if suffix.endswith(stop_tok):
            suffix = suffix[: -len(stop_tok)]
            break
    return suffix or fallback


def _extract_dpo_turn(value: Any) -> tuple[str, Mapping[str, Any] | None]:
    """Safely extract display text and optional message mapping from a DPO turn."""
    if value is None:
        return "", None
    if isinstance(value, str):
        return value, None
    if isinstance(value, Mapping):
        msg: Mapping[str, Any] = value
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if not value:
            return "", None
        first = value[0]
        if not isinstance(first, Mapping):
            return (str(first) if first is not None else ""), None
        msg = first
    else:
        return str(value), None

    raw_content = msg.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif raw_content is None:
        text = ""
    elif isinstance(raw_content, (Mapping, list)):
        text = json.dumps(raw_content, ensure_ascii=False)
    else:
        text = str(raw_content)

    if not text and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
        text = json.dumps({"tool_calls": msg["tool_calls"]}, ensure_ascii=False)
    return text, msg


def _build_tool_call_assistant_msg(
    raw_text: str,
    turn_msg: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Build an assistant message with normalized ``tool_calls`` if valid non-empty tool calls exist."""
    raw_tcs: Any = None
    if turn_msg is not None and isinstance(turn_msg.get("tool_calls"), list) and turn_msg["tool_calls"]:
        raw_tcs = turn_msg["tool_calls"]
    elif raw_text:
        try:
            parsed = json.loads(raw_text)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, Mapping):
            raw_tcs = parsed.get("tool_calls")

    if not isinstance(raw_tcs, list) or not raw_tcs:
        return None

    formatted_tcs: list[dict[str, Any]] = []
    for i, tc in enumerate(raw_tcs):
        if not isinstance(tc, Mapping):
            continue
        fn_obj = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        tc_name = tc.get("name") or fn_obj.get("name")
        if not isinstance(tc_name, str) or not tc_name.strip():
            continue
        tc_args = (
            tc.get("arguments")
            if "arguments" in tc and tc.get("arguments") is not None
            else fn_obj.get("arguments", {})
        )
        formatted_tcs.append(
            {
                "id": str(tc.get("id") or f"call_{i}"),
                "type": "function",
                "function": {
                    "name": tc_name,
                    "arguments": tc_args,
                },
            }
        )
    if not formatted_tcs:
        return None
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": formatted_tcs,
    }


def format_dpo_examples(
    tokenizer: Any,
    sft_rows: Sequence[Mapping[str, Any]],
    dpo_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Format DPO prompt/chosen/rejected triples aligned with SFT chat templates and tools."""
    sft_by_id: dict[str, Mapping[str, Any]] = {}
    for row in sft_rows:
        rid = row.get("id")
        if isinstance(rid, str) and rid:
            sft_by_id[rid] = row

    formatted: list[dict[str, str]] = []
    for row in dpo_rows:
        raw_prompt = row.get("prompt", "")
        row_id = str(row.get("id") or "")
        sft_key = row_id[:-4] if row_id.endswith("-dpo") else row_id
        matched_sft = sft_by_id.get(sft_key)
        raw_tools = row.get("tools") or (matched_sft.get("tools") if matched_sft else None)
        tools = [dict(t) for t in raw_tools] if isinstance(raw_tools, list) and raw_tools else None

        prompt_str = (
            apply_chat_template_no_thinking(
                tokenizer,
                raw_prompt,
                tokenize=False,
                add_generation_prompt=True,
                tools=tools,
            )
            if isinstance(raw_prompt, list)
            else ("" if raw_prompt is None else str(raw_prompt))
        )
        chosen_str, chosen_turn_msg = _extract_dpo_turn(row.get("chosen"))
        rejected_str, rejected_turn_msg = _extract_dpo_turn(row.get("rejected"))

        # Render tool_call responses via the model chat template so DPO contrasts
        # native tool_call formatting (e.g. Qwen3.5 <tool_call> XML) cleanly.
        if row.get("task_type") == "tool_call" and isinstance(raw_prompt, list):
            chosen_msg: dict[str, Any] | None = None
            if matched_sft and isinstance(matched_sft.get("messages"), list):
                for msg in reversed(matched_sft["messages"]):
                    if isinstance(msg, Mapping) and msg.get("role") == "assistant" and msg.get("tool_calls"):
                        chosen_msg = dict(msg)
                        break
            if chosen_msg is None:
                chosen_msg = _build_tool_call_assistant_msg(chosen_str, chosen_turn_msg)
            if chosen_msg and chosen_msg.get("tool_calls"):
                full_chosen = apply_chat_template_no_thinking(
                    tokenizer,
                    [*raw_prompt, chosen_msg],
                    tokenize=False,
                    add_generation_prompt=False,
                    tools=tools,
                )
                chosen_str = _extract_assistant_body_from_template(full_chosen, prompt_str, chosen_str)

            rejected_msg = _build_tool_call_assistant_msg(rejected_str, rejected_turn_msg)
            if rejected_msg and rejected_msg.get("tool_calls"):
                full_rejected = apply_chat_template_no_thinking(
                    tokenizer,
                    [*raw_prompt, rejected_msg],
                    tokenize=False,
                    add_generation_prompt=False,
                    tools=tools,
                )
                rejected_str = _extract_assistant_body_from_template(
                    full_rejected, prompt_str, rejected_str
                )

        formatted.append(
            {"prompt": prompt_str, "chosen": chosen_str, "rejected": rejected_str}
        )
    return formatted


def get_modal_spec(cfg: ModalTrainingConfig) -> dict[str, Any]:
    """Return a pure-Python description of the Modal L4 job specification."""
    return {
        "app_name": "gw-train-bf16-dpo",
        "gpu": cfg.gpu,
        "max_containers": cfg.max_containers,
        "volumes": {
            "/root/.cache/huggingface": HF_CACHE_VOLUME_NAME,
            "/artifacts": ARTIFACTS_VOLUME_NAME,
        },
        "precision": "bf16",
        "track": cfg.track,
        "base_model": cfg.base_model,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "dpo_beta": cfg.dpo_beta,
        "learning_rate": cfg.learning_rate,
    }


def _train_bf16_sft_and_dpo_remote(
    cfg_dict: dict[str, Any],
    sft_rows: list[dict[str, Any]],
    dpo_rows: list[dict[str, Any]],
    *,
    on_sft_saved: Any | None = None,
) -> dict[str, Any]:
    """GPU training body executed inside the Modal L4 container (lazy ML imports)."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    if hasattr(torch, "cuda") and torch.cuda.is_available():
        cuda_backends = getattr(getattr(torch, "backends", None), "cuda", None)
        matmul_backend = getattr(cuda_backends, "matmul", None)
        if matmul_backend is not None and hasattr(matmul_backend, "allow_tf32"):
            matmul_backend.allow_tf32 = True
        cudnn_backend = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
            cudnn_backend.allow_tf32 = True

    use_liger = importlib.util.find_spec("liger_kernel") is not None
    base_model = cfg_dict["base_model"]
    sft_grad_ckpt = not (use_liger and "4b" in str(base_model).lower())
    track = cfg_dict["track"]
    effective_sft_rows = (
        [r for r in sft_rows if r.get("task_type") in (None, "json_extract")]
        if track == "track_c"
        else list(sft_rows)
    )
    if not effective_sft_rows:
        raise ValueError("SFT dataset has 0 eligible rows for training")

    out_dir = Path("/artifacts") / cfg_dict["output_name"]
    sft_dir = out_dir / "sft"
    final_dir = out_dir / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sft_ready = (
        bool(cfg_dict.get("resume_sft"))
        and (sft_dir / "adapter_config.json").is_file()
        and (sft_dir / "adapter_model.safetensors").is_file()
    )

    model: Any = None
    sft_trainer: Any = None
    model_extra_kwargs = filter_supported_kwargs(
        AutoModelForCausalLM.from_pretrained,
        {"attn_implementation": "sdpa"},
    )
    if not sft_ready:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
            **model_extra_kwargs,
        )
        model.config.use_cache = False

        lora_cfg = LoraConfig(
            r=int(cfg_dict["lora_r"]),
            lora_alpha=int(cfg_dict["lora_alpha"]),
            lora_dropout=float(cfg_dict.get("lora_dropout", DEFAULT_LORA_DROPOUT)),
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

        sft_texts = [
            {
                "text": apply_chat_template_no_thinking(
                    tokenizer,
                    extract_sft_messages(row, require_assistant=True),
                    tokenize=False,
                    add_generation_prompt=False,
                    tools=(
                        None
                        if track == "track_c"
                        else (row.get("tools") if isinstance(row.get("tools"), list) and row.get("tools") else None)
                    ),
                )
            }
            for row in effective_sft_rows
        ]
        sft_ds = Dataset.from_list(sft_texts)
        optional_sft_kwargs: dict[str, Any] = {
            "tf32": True,
            "packing": True,
            "optim": "adamw_torch_fused",
            "dataloader_num_workers": 2,
            "dataloader_pin_memory": True,
        }
        if sft_grad_ckpt:
            optional_sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if use_liger:
            optional_sft_kwargs["use_liger_kernel"] = True

        sft_args = build_sft_config(
            SFTConfig,
            max_seq_length=int(cfg_dict["max_seq_length"]),
            optional_kwargs=optional_sft_kwargs,
            output_dir=str(sft_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=float(cfg_dict["learning_rate"]),
            num_train_epochs=int(cfg_dict["num_sft_epochs"]),
            bf16=True,
            gradient_checkpointing=sft_grad_ckpt,
            save_strategy="no",
            report_to="none",
        )
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=sft_ds,
            peft_config=lora_cfg,
            args=sft_args,
        )
        sft_trainer.train()
        sft_trainer.model.save_pretrained(str(sft_dir))
        if on_sft_saved is not None:
            on_sft_saved()

    ran_dpo = bool(dpo_rows and track == "track_b" and not cfg_dict.get("no_dpo"))
    if ran_dpo:
        dpo_formatted = format_dpo_examples(tokenizer, effective_sft_rows, dpo_rows)
        dpo_ds = Dataset.from_list(dpo_formatted)

        dpo_params = inspect.signature(DPOConfig).parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in dpo_params.values()
        )
        supports_adapter_names = (
            "model_adapter_name" in dpo_params and "ref_adapter_name" in dpo_params
        ) or has_var_kw

        dpo_kwargs: dict[str, Any] = {
            "output_dir": str(final_dir),
            "beta": float(cfg_dict["dpo_beta"]),
            "learning_rate": float(cfg_dict.get("dpo_learning_rate", DEFAULT_DPO_STAGE_LR)),
            "max_length": int(cfg_dict["max_seq_length"]),
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_train_epochs": int(cfg_dict["num_dpo_epochs"]),
            "bf16": True,
            "gradient_checkpointing": True,
            "save_strategy": "no",
            "report_to": "none",
        }
        if supports_adapter_names:
            dpo_kwargs["model_adapter_name"] = "default"
            dpo_kwargs["ref_adapter_name"] = "sft_ref"
        optional_dpo_kwargs: dict[str, Any] = {
            "tf32": True,
            "optim": "adamw_torch_fused",
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "precompute_ref_log_probs": True,
            "dataloader_num_workers": 2,
            "dataloader_pin_memory": True,
        }
        if use_liger:
            optional_dpo_kwargs["use_liger_kernel"] = True
        dpo_kwargs.update(filter_supported_kwargs(DPOConfig, optional_dpo_kwargs))
        dpo_args = DPOConfig(**dpo_kwargs)

        # Free SFT model memory before loading the fresh unadapted base model for DPO.
        if sft_trainer is not None:
            del sft_trainer
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dpo_base_model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
            **model_extra_kwargs,
        )
        dpo_base_model.config.use_cache = False
        policy_model = PeftModel.from_pretrained(
            dpo_base_model,
            str(sft_dir),
            adapter_name="default",
            is_trainable=True,
        )
        if supports_adapter_names:
            policy_model.load_adapter(str(sft_dir), adapter_name="sft_ref", is_trainable=False)
        policy_model.set_adapter("default")
        dpo_trainer = DPOTrainer(
            model=policy_model,
            ref_model=None,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_trainer.model.set_adapter("default")
        if supports_adapter_names:
            dpo_trainer.model.delete_adapter("sft_ref")
        elif "ref" in getattr(dpo_trainer.model, "peft_config", {}):
            dpo_trainer.model.delete_adapter("ref")
        dpo_trainer.model.save_pretrained(str(final_dir))
        del dpo_trainer, policy_model, dpo_base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        if sft_ready:
            if final_dir.exists():
                shutil.rmtree(final_dir)
            shutil.copytree(sft_dir, final_dir)
        elif sft_trainer is not None:
            final_dir.mkdir(parents=True, exist_ok=True)
            sft_trainer.model.save_pretrained(str(final_dir))

    tokenizer.save_pretrained(str(final_dir))

    # Ensure unquantized CF BYO-LoRA metadata on Track C export.
    adapter_cfg_path = final_dir / "adapter_config.json"
    if track == "track_c" and adapter_cfg_path.is_file():
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        adapter_cfg["model_type"] = "mistral"
        adapter_cfg["quantization"] = "none"
        adapter_cfg.pop("quantization_config", None)
        adapter_cfg.pop("load_in_4bit", None)
        adapter_cfg.pop("load_in_8bit", None)
        adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        cf_validation = validate_cf_byo_lora_adapter(final_dir)
    else:
        cf_validation = None

    return {
        "output_dir": str(final_dir),
        "sft_samples": len(effective_sft_rows),
        "dpo_samples": len(dpo_rows) if ran_dpo else 0,
        "cf_validation": cf_validation,
    }


def _maybe_upload_to_hf_hub(
    *,
    final_dir: Path,
    hf_repo: str | None,
) -> dict[str, Any] | None:
    """Upload exported adapter folder to Hugging Face Hub if ``hf_repo`` and ``HF_TOKEN`` are set."""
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
    adapter_name = final_dir.parent.name or final_dir.name
    api.upload_folder(
        folder_path=str(final_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {adapter_name} adapter",
    )
    return {"uploaded": True, "repo_id": repo_id}


def _warn_if_missing_modal_hf_secret(cfg: ModalTrainingConfig) -> None:
    if cfg.hf_repo and not os.environ.get("MODAL_HF_SECRET_NAME", "").strip():
        _LOGGER.warning(
            "hf_repo=%r is set while MODAL_HF_SECRET_NAME is unset; "
            "Modal remote job will not mount an HF_TOKEN secret.",
            cfg.hf_repo,
        )


def _prepare_clean_datasets(
    cfg: ModalTrainingConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], dict[str, int], str | None]:
    """Validate config and run held_out anti-leakage filtering on SFT and optional DPO datasets."""
    validate_modal_config(cfg)

    raw_sft = load_jsonl(cfg.sft_dataset_path)
    sft_stats: dict[str, int] = {}
    clean_sft = filter_training_leakage(
        raw_sft,
        cfg.held_out_path,
        similarity_threshold=cfg.similarity_threshold,
        stats_out=sft_stats,
    )
    if cfg.track == "track_c":
        filtered_c: list[dict[str, Any]] = []
        for row in clean_sft:
            if row.get("task_type") not in (None, "json_extract"):
                continue
            row_copy = dict(row)
            row_copy.pop("tools", None)
            filtered_c.append(row_copy)
        clean_sft = filtered_c
    if not clean_sft:
        raise ValueError(
            f"SFT dataset {cfg.sft_dataset_path} has 0 remaining samples after filtering"
        )

    clean_dpo: list[dict[str, Any]] = []
    dpo_stats: dict[str, int] = {}
    dpo_sha: str | None = None
    if cfg.dpo_dataset_path is not None and not cfg.no_dpo:
        raw_dpo = load_jsonl(cfg.dpo_dataset_path)
        clean_dpo = filter_training_leakage(
            raw_dpo,
            cfg.held_out_path,
            similarity_threshold=cfg.similarity_threshold,
            stats_out=dpo_stats,
        )
        dpo_sha = sha256_file(cfg.dpo_dataset_path)

    return clean_sft, clean_dpo, sft_stats, dpo_stats, dpo_sha


def _build_modal_config_from_cli_values(
    *,
    track: str = "track_b",
    base_model: str | None = None,
    sft_dataset: str = "eval/dev.jsonl",
    dpo_dataset: str | None = None,
    held_out: str = "eval/held_out.jsonl",
    output_name: str | None = None,
    hf_repo: str | None = None,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lora_dropout: float = DEFAULT_LORA_DROPOUT,
    dpo_beta: float = DEFAULT_DPO_BETA,
    learning_rate: float = DEFAULT_DPO_LR,
    dpo_learning_rate: float = DEFAULT_DPO_STAGE_LR,
    max_seq_length: int | None = None,
    num_sft_epochs: int = 2,
    num_dpo_epochs: int = 1,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    resume_sft: bool = False,
    no_dpo: bool = False,
) -> ModalTrainingConfig:
    default_model = DEFAULT_TRACK_B_MODEL if track == "track_b" else DEFAULT_TRACK_C_MODEL
    resolved_model = (base_model or "").strip() or default_model
    default_output = "qwen35-4b-bf16-dpo" if track == "track_b" else "mistral-7b-cf-byo-lora"
    resolved_output = (output_name or "").strip() or default_output
    resolved_dpo = (dpo_dataset or "").strip() or None
    resolved_hf_repo = (hf_repo or "").strip() or None
    default_max_seq = QWEN35_9B_MAX_SEQ_LENGTH if resolved_model == "Qwen/Qwen3.5-9B" else 2048
    return ModalTrainingConfig(
        track=track,
        base_model=resolved_model,
        sft_dataset_path=sft_dataset,
        dpo_dataset_path=resolved_dpo,
        held_out_path=held_out,
        output_name=resolved_output,
        hf_repo=resolved_hf_repo,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        dpo_beta=dpo_beta,
        learning_rate=learning_rate,
        dpo_learning_rate=dpo_learning_rate,
        max_seq_length=default_max_seq if max_seq_length is None else max_seq_length,
        num_sft_epochs=num_sft_epochs,
        num_dpo_epochs=num_dpo_epochs,
        similarity_threshold=similarity_threshold,
        resume_sft=resume_sft,
        no_dpo=no_dpo,
    )


try:
    import modal as _modal
except ImportError:
    _modal = None

if _modal is not None:
    app = _modal.App("gw-train-bf16-dpo")
    hf_cache_vol = _modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    artifacts_vol = _modal.Volume.from_name(ARTIFACTS_VOLUME_NAME, create_if_missing=True)
    image = _modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch>=2.5.0",
        "transformers>=5.2.0",
        "huggingface_hub>=0.28.0",
        "peft>=0.15.0",
        "trl>=0.15.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "bitsandbytes>=0.45.3",
        "liger-kernel>=0.5.0",
        "flash-linear-attention>=0.1.0",
        "causal-conv1d>=1.4.0",
    )
    if hasattr(image, "env"):
        image = image.env(
            {
                "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/huggingface/torchinductor_cache",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            }
        )
    if hasattr(image, "add_local_python_source"):
        image = image.add_local_python_source("gw_train")

    _modal_secrets: list[Any] = []
    _hf_secret_name = os.environ.get("MODAL_HF_SECRET_NAME", "").strip()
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
    def run_bf16_dpo_job(
        cfg_dict: dict[str, Any],
        sft_rows: list[dict[str, Any]],
        dpo_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        fn_params = inspect.signature(_train_bf16_sft_and_dpo_remote).parameters
        if "on_sft_saved" in fn_params:
            result = _train_bf16_sft_and_dpo_remote(
                cfg_dict,
                sft_rows,
                dpo_rows,
                on_sft_saved=artifacts_vol.commit,
            )
        else:
            result = _train_bf16_sft_and_dpo_remote(cfg_dict, sft_rows, dpo_rows)
        artifacts_vol.commit()
        hf_upload = _maybe_upload_to_hf_hub(
            final_dir=Path(result["output_dir"]),
            hf_repo=cfg_dict.get("hf_repo"),
        )
        if hf_upload is not None:
            result["hf_upload"] = hf_upload
        return result

    if hasattr(app, "local_entrypoint"):
        @app.local_entrypoint()
        def local_entrypoint(
            track: str = "track_b",
            base_model: str = "",
            sft_dataset: str = "eval/dev.jsonl",
            dpo_dataset: str = "",
            held_out: str = "eval/held_out.jsonl",
            output_name: str = "",
            hf_repo: str = "",
            dpo_lr: float = DEFAULT_DPO_STAGE_LR,
            resume_sft: bool = False,
            no_dpo: bool = False,
        ) -> None:
            cfg = _build_modal_config_from_cli_values(
                track=track,
                base_model=base_model,
                sft_dataset=sft_dataset,
                dpo_dataset=dpo_dataset,
                held_out=held_out,
                output_name=output_name,
                hf_repo=hf_repo,
                dpo_learning_rate=dpo_lr,
                resume_sft=resume_sft,
                no_dpo=no_dpo,
            )
            clean_sft, clean_dpo, sft_stats, dpo_stats, _ = _prepare_clean_datasets(cfg)
            _warn_if_missing_modal_hf_secret(cfg)
            remote_result = run_bf16_dpo_job.remote(asdict(cfg), clean_sft, clean_dpo)
            print(
                json.dumps(
                    {
                        "track": cfg.track,
                        "base_model": cfg.base_model,
                        "output_name": cfg.output_name,
                        "sft_count": len(clean_sft),
                        "dpo_count": len(clean_dpo),
                        "sft_leakage_stats": sft_stats,
                        "dpo_leakage_stats": dpo_stats,
                        "remote_result": remote_result,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
else:
    app = None
    hf_cache_vol = None
    artifacts_vol = None
    image = None
    run_bf16_dpo_job = None


def create_modal_app() -> tuple[Any, Any, Any, Any]:
    """Return module-level Modal App, GPU L4 function, and Volumes (Modal >= 1.6.4)."""
    if app is None or run_bf16_dpo_job is None:
        raise ModuleNotFoundError("The 'modal' package (>= 1.6.4) is required for live Modal runs.")
    return app, run_bf16_dpo_job, hf_cache_vol, artifacts_vol


async def run_modal_job_async(
    cfg_dict: dict[str, Any],
    sft_rows: list[dict[str, Any]],
    dpo_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Async launcher using Modal >= 1.6.4 `.aio()` interface."""
    modal_app, modal_fn, _, _ = create_modal_app()
    async with modal_app.run.aio():
        return await modal_fn.remote.aio(cfg_dict, sft_rows, dpo_rows)


def run_modal_pipeline(
    cfg: ModalTrainingConfig,
    *,
    dry_run: bool = False,
    validate_adapter_dir: Path | str | None = None,
    out_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate config & held_out anti-leakage, optionally validate CF adapter, and run/dry-run."""
    clean_sft, clean_dpo, sft_stats, dpo_stats, dpo_sha = _prepare_clean_datasets(cfg)

    cf_validation: dict[str, Any] | None = None
    if validate_adapter_dir is not None:
        cf_validation = validate_cf_byo_lora_adapter(validate_adapter_dir)

    sft_filtered_sha = hashlib.sha256(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in clean_sft).encode("utf-8")
    ).hexdigest()

    summary: dict[str, Any] = {
        "track": cfg.track,
        "dry_run": dry_run,
        "modal_spec": get_modal_spec(cfg),
        "config": asdict(cfg),
        "sft_dataset_sha256": sha256_file(cfg.sft_dataset_path),
        "filtered_sft_sha256": sft_filtered_sha,
        "dpo_dataset_sha256": dpo_sha,
        "held_out_sha256": sha256_file(cfg.held_out_path),
        "sft_count": len(clean_sft),
        "dpo_count": len(clean_dpo),
        "sft_leakage_stats": sft_stats,
        "dpo_leakage_stats": dpo_stats,
        "cf_adapter_validation": cf_validation,
    }

    if out_config_path is not None:
        target = Path(out_config_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not dry_run:
        _warn_if_missing_modal_hf_secret(cfg)
        app, run_bf16_dpo_job, _, _ = create_modal_app()
        with app.run():
            summary["remote_result"] = run_bf16_dpo_job.remote(
                asdict(cfg), clean_sft, clean_dpo
            )

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track B (Modal L4 BF16 LoRA+DPO) & Track C (CF BYO-LoRA builder)."
    )
    parser.add_argument("--track", choices=["track_b", "track_c"], default="track_b")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--sft-dataset", default="eval/dev.jsonl")
    parser.add_argument("--dpo-dataset", default=None)
    parser.add_argument("--held-out", default="eval/held_out.jsonl")
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    parser.add_argument("--dpo-beta", type=float, default=DEFAULT_DPO_BETA)
    parser.add_argument("--lr", type=float, default=DEFAULT_DPO_LR)
    parser.add_argument("--dpo-lr", type=float, default=DEFAULT_DPO_STAGE_LR)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--num-sft-epochs", type=int, default=2)
    parser.add_argument("--num-dpo-epochs", type=int, default=1)
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--validate-cf-adapter", default=None)
    parser.add_argument("--out-config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-sft", action="store_true")
    parser.add_argument("--no-dpo", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = _build_modal_config_from_cli_values(
        track=args.track,
        base_model=args.base_model,
        sft_dataset=args.sft_dataset,
        dpo_dataset=args.dpo_dataset,
        held_out=args.held_out,
        output_name=args.output_name,
        hf_repo=args.hf_repo,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        dpo_beta=args.dpo_beta,
        learning_rate=args.lr,
        dpo_learning_rate=args.dpo_lr,
        max_seq_length=args.max_seq_length,
        num_sft_epochs=args.num_sft_epochs,
        num_dpo_epochs=args.num_dpo_epochs,
        similarity_threshold=args.similarity_threshold,
        resume_sft=args.resume_sft,
        no_dpo=args.no_dpo,
    )
    summary = run_modal_pipeline(
        cfg,
        dry_run=args.dry_run,
        validate_adapter_dir=args.validate_cf_adapter,
        out_config_path=args.out_config,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
