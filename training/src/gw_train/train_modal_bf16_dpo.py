"""Track B (Modal L4 24 GB BF16 LoRA SFT + DPO) & Track C (Cloudflare BYO-LoRA builder).

Uses modern Modal ``>= 1.6.4`` idioms (``gpu="L4"``, ``max_containers=1``,
``modal.Volume.from_name(..., create_if_missing=True)``, and ``.aio()`` for async
calls), imported lazily so ``--dry-run`` and offline unit tests run with zero
third-party dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gw_train.common import (
    DEFAULT_SIMILARITY_THRESHOLD,
    filter_training_leakage,
    load_jsonl,
    sha256_file,
)

TRACK_B_MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
DEFAULT_TRACK_B_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_TRACK_C_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

DEFAULT_DPO_BETA = 0.1
DEFAULT_DPO_LR = 5e-5
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32

MODAL_GPU = "L4"
MODAL_MAX_CONTAINERS = 1
HF_CACHE_VOLUME_NAME = "gw-hf-cache"
ARTIFACTS_VOLUME_NAME = "gw-train-artifacts"

CF_BYO_LORA_MODEL_TYPES = frozenset({"mistral", "gemma", "gemma2", "llama"})
CF_BYO_LORA_MAX_RANK = 32
CF_BYO_LORA_MAX_BYTES = 300 * 1024 * 1024


@dataclass(frozen=True)
class ModalTrainingConfig:
    """Configuration for Track B (BF16 LoRA SFT+DPO) and Track C (CF BYO-LoRA)."""

    track: str = "track_b"
    base_model: str = DEFAULT_TRACK_B_MODEL
    sft_dataset_path: str = "eval/dev.jsonl"
    dpo_dataset_path: str | None = None
    held_out_path: str = "eval/held_out.jsonl"
    output_name: str = "qwen35-4b-bf16-dpo"
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    dpo_beta: float = DEFAULT_DPO_BETA
    learning_rate: float = DEFAULT_DPO_LR
    max_seq_length: int = 2048
    num_sft_epochs: int = 2
    num_dpo_epochs: int = 1
    gpu: str = MODAL_GPU
    max_containers: int = MODAL_MAX_CONTAINERS
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def validate_modal_config(cfg: ModalTrainingConfig) -> None:
    """Validate Track B or Track C training parameters."""
    if cfg.track not in {"track_b", "track_c"}:
        raise ValueError(f"Unsupported track {cfg.track!r}; expected 'track_b' or 'track_c'")
    if cfg.track == "track_b" and cfg.base_model not in TRACK_B_MODELS:
        raise ValueError(
            f"Track B base_model {cfg.base_model!r} must be one of {TRACK_B_MODELS}"
        )
    lora_r = _require_int(cfg.lora_r, "lora_r")
    _require_int(cfg.lora_alpha, "lora_alpha")
    _require_int(cfg.max_seq_length, "max_seq_length")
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
    if cfg.gpu != MODAL_GPU:
        raise ValueError(f"Modal GPU must be {MODAL_GPU!r}, got {cfg.gpu!r}")
    max_containers = _require_int(cfg.max_containers, "max_containers")
    if max_containers != MODAL_MAX_CONTAINERS:
        raise ValueError(
            f"max_containers must be {MODAL_MAX_CONTAINERS} for free-credit safety"
        )
    if isinstance(cfg.dpo_beta, bool) or cfg.dpo_beta <= 0:
        raise ValueError("dpo_beta must be positive")
    if isinstance(cfg.learning_rate, bool) or cfg.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")


def validate_cf_byo_lora_adapter(adapter_dir: Path | str) -> dict[str, Any]:
    """Validate an exported adapter directory for Cloudflare Workers AI BYO-LoRA.

    Checks:
      1. ``adapter_config.json`` exists and is valid JSON.
      2. Unquantized: ``quantization`` (if set) is ``"none"``/``None``, no
         ``quantization_config``, and ``load_in_4bit``/``load_in_8bit`` are falsy.
      3. Rank ``1 <= r <= 32``.
      4. ``model_type`` in ``{"mistral", "gemma", "gemma2", "llama"}``.
      5. ``adapter_model.safetensors`` exists and is non-empty.
      6. Total adapter directory size is strictly ``< 300 * 1024 * 1024`` bytes.
    """
    root = Path(adapter_dir)
    if not root.is_dir():
        raise ValueError(f"Adapter directory does not exist: {root}")

    config_path = root / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing required adapter_config.json in {root}")

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(config, Mapping):
        raise ValueError(f"{config_path} must contain a JSON object")

    quant_val = config.get("quantization")
    if quant_val is not None and str(quant_val).strip().lower() != "none":
        raise ValueError(
            f"CF BYO-LoRA requires unquantized adapter (quantization='none'), got {quant_val!r}"
        )
    if config.get("quantization_config") is not None:
        raise ValueError("CF BYO-LoRA rejects adapters with quantization_config")
    if config.get("load_in_4bit") or config.get("load_in_8bit"):
        raise ValueError("CF BYO-LoRA rejects 4-bit/8-bit quantized adapters")

    rank = config.get("r")
    if isinstance(rank, bool) or not isinstance(rank, int) or not (1 <= rank <= CF_BYO_LORA_MAX_RANK):
        raise ValueError(
            f"CF BYO-LoRA requires integer LoRA rank 1 <= r <= {CF_BYO_LORA_MAX_RANK}, got {rank!r}"
        )

    raw_model_type = config.get("model_type")
    if not isinstance(raw_model_type, str) or not raw_model_type.strip():
        raise ValueError("adapter_config.json must specify 'model_type' for CF BYO-LoRA")
    model_type = raw_model_type.strip().lower()
    if model_type not in CF_BYO_LORA_MODEL_TYPES:
        raise ValueError(
            f"Unsupported CF BYO-LoRA model_type {model_type!r}; allowed: "
            f"{sorted(CF_BYO_LORA_MODEL_TYPES)}"
        )

    weights_path = root / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise ValueError(f"Missing required adapter_model.safetensors in {root}")
    weights_size = weights_path.stat().st_size
    if weights_size <= 0:
        raise ValueError(f"adapter_model.safetensors in {root} must not be empty")

    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total_bytes >= CF_BYO_LORA_MAX_BYTES:
        raise ValueError(
            f"CF BYO-LoRA adapter total size ({total_bytes} bytes) exceeds limit "
            f"(< {CF_BYO_LORA_MAX_BYTES} bytes)"
        )

    return {
        "valid": True,
        "adapter_dir": str(root),
        "model_type": model_type,
        "r": rank,
        "quantization": "none",
        "adapter_safetensors_bytes": weights_size,
        "total_bytes": total_bytes,
    }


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
) -> dict[str, Any]:
    """GPU training body executed inside the Modal L4 container (lazy ML imports)."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    base_model = cfg_dict["base_model"]
    out_dir = Path("/artifacts") / cfg_dict["output_name"]
    sft_dir = out_dir / "sft"
    final_dir = out_dir / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=int(cfg_dict["lora_r"]),
        lora_alpha=int(cfg_dict["lora_alpha"]),
        lora_dropout=0.05,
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
            "text": tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        }
        for row in sft_rows
    ]
    sft_ds = Dataset.from_list(sft_texts)
    sft_args = SFTConfig(
        output_dir=str(sft_dir),
        max_seq_length=int(cfg_dict["max_seq_length"]),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=float(cfg_dict["learning_rate"]),
        num_train_epochs=int(cfg_dict["num_sft_epochs"]),
        bf16=True,
        gradient_checkpointing=True,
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

    if dpo_rows and cfg_dict["track"] == "track_b":
        dpo_formatted = []
        for row in dpo_rows:
            prompt_str = tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            )
            chosen_str = row["chosen"][0]["content"] if isinstance(row["chosen"], list) else str(row["chosen"])
            rejected_str = (
                row["rejected"][0]["content"] if isinstance(row["rejected"], list) else str(row["rejected"])
            )
            dpo_formatted.append(
                {"prompt": prompt_str, "chosen": chosen_str, "rejected": rejected_str}
            )
        dpo_ds = Dataset.from_list(dpo_formatted)
        dpo_args = DPOConfig(
            output_dir=str(final_dir),
            beta=float(cfg_dict["dpo_beta"]),
            learning_rate=float(cfg_dict["learning_rate"]),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=int(cfg_dict["num_dpo_epochs"]),
            bf16=True,
            gradient_checkpointing=True,
            save_strategy="no",
            report_to="none",
        )
        # Reload a fresh unadapted base model before wrapping with SFT LoRA for DPO,
        # avoiding double-PEFT wrapping on SFTTrainer's in-place mutated model.
        del sft_trainer
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dpo_base_model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
        )
        dpo_base_model.config.use_cache = False
        policy_model = PeftModel.from_pretrained(dpo_base_model, str(sft_dir), is_trainable=True)
        dpo_trainer = DPOTrainer(
            model=policy_model,
            ref_model=None,
            args=dpo_args,
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_trainer.model.save_pretrained(str(final_dir))
    else:
        final_dir.mkdir(parents=True, exist_ok=True)
        sft_trainer.model.save_pretrained(str(final_dir))

    tokenizer.save_pretrained(str(final_dir))

    # Ensure unquantized CF BYO-LoRA metadata on Track C export.
    adapter_cfg_path = final_dir / "adapter_config.json"
    if cfg_dict["track"] == "track_c" and adapter_cfg_path.is_file():
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        adapter_cfg["model_type"] = "mistral"
        adapter_cfg["quantization"] = "none"
        adapter_cfg.pop("quantization_config", None)
        adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        cf_validation = validate_cf_byo_lora_adapter(final_dir)
    else:
        cf_validation = None

    return {
        "output_dir": str(final_dir),
        "sft_samples": len(sft_rows),
        "dpo_samples": len(dpo_rows),
        "cf_validation": cf_validation,
    }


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
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "trl>=0.14.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "bitsandbytes>=0.45.0",
    )

    @app.function(
        image=image,
        gpu=MODAL_GPU,
        max_containers=MODAL_MAX_CONTAINERS,
        timeout=7200,
        volumes={
            "/root/.cache/huggingface": hf_cache_vol,
            "/artifacts": artifacts_vol,
        },
    )
    def run_bf16_dpo_job(
        cfg_dict: dict[str, Any],
        sft_rows: list[dict[str, Any]],
        dpo_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        result = _train_bf16_sft_and_dpo_remote(cfg_dict, sft_rows, dpo_rows)
        artifacts_vol.commit()
        return result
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
    validate_modal_config(cfg)

    raw_sft = load_jsonl(cfg.sft_dataset_path)
    sft_stats: dict[str, int] = {}
    clean_sft = filter_training_leakage(
        raw_sft,
        cfg.held_out_path,
        similarity_threshold=cfg.similarity_threshold,
        stats_out=sft_stats,
    )
    if not clean_sft:
        raise ValueError(
            f"SFT dataset {cfg.sft_dataset_path} has 0 remaining samples after held_out filtering"
        )

    clean_dpo: list[dict[str, Any]] = []
    dpo_stats: dict[str, int] = {}
    dpo_sha: str | None = None
    if cfg.dpo_dataset_path is not None:
        raw_dpo = load_jsonl(cfg.dpo_dataset_path)
        clean_dpo = filter_training_leakage(
            raw_dpo,
            cfg.held_out_path,
            similarity_threshold=cfg.similarity_threshold,
            stats_out=dpo_stats,
        )
        dpo_sha = sha256_file(cfg.dpo_dataset_path)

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
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--dpo-beta", type=float, default=DEFAULT_DPO_BETA)
    parser.add_argument("--lr", type=float, default=DEFAULT_DPO_LR)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--validate-cf-adapter", default=None)
    parser.add_argument("--out-config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    default_model = DEFAULT_TRACK_B_MODEL if args.track == "track_b" else DEFAULT_TRACK_C_MODEL
    default_output = "qwen35-4b-bf16-dpo" if args.track == "track_b" else "mistral-7b-cf-byo-lora"
    cfg = ModalTrainingConfig(
        track=args.track,
        base_model=args.base_model or default_model,
        sft_dataset_path=args.sft_dataset,
        dpo_dataset_path=args.dpo_dataset,
        held_out_path=args.held_out,
        output_name=args.output_name or default_output,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        dpo_beta=args.dpo_beta,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
        similarity_threshold=args.similarity_threshold,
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
