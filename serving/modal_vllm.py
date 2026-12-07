"""Modal Serverless vLLM V1 + XGrammar + GPU Memory Snapshots ($30/mo free credit).

Uses Modal >= 1.6.4 ``@app.cls`` with ``enable_memory_snapshot=True`` and
``experimental_options={"enable_gpu_snapshot": True}``:
  - ``@modal.enter(snap=True)`` boots ``vllm serve`` with sleep mode, LoRA, and
    XGrammar guided decoding, warms up CUDA graphs, and sleeps at level 1 before
    capturing the GPU snapshot.
  - ``@modal.enter()`` calls ``POST /wake_up`` on snapshot restore.
  - ``@modal.asgi_app()`` exposes ``GET /health`` (probing local vLLM liveness)
    and Bearer-authenticated ``POST /v1/chat/completions`` (JSON + SSE).

Zero top-level third-party imports (except optional ``modal``) so ``--dry-run``
and offline unit tests run with standard library Python only.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import inspect
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

APP_NAME = "gw-modal-vllm"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_QUANTIZATION = "fp8"
SUPPORTED_QUANTIZATIONS = frozenset({"none", "fp8", "awq"})
DEFAULT_GPU = "L4"
DEFAULT_CPU = (4.0, 8.0)
DEFAULT_MEMORY_MB = 16384
DEFAULT_MAX_CONTAINERS = 1
DEFAULT_SCALEDOWN_WINDOW = 300
DEFAULT_MAX_LORAS = 4
DEFAULT_ENABLE_LORA = True
DEFAULT_LANGUAGE_MODEL_ONLY = False
DEFAULT_ENABLE_PREFIX_CACHING = True
DEFAULT_MAMBA_CACHE_MODE = "align"
DEFAULT_SLEEP_OFFLOAD_CUDAGRAPH = False
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_MAX_NUM_SEQS = 32
DEFAULT_MAX_NUM_BATCHED_TOKENS = 4096
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
DEFAULT_MAX_LORA_RANK = 16
DEFAULT_LORA_DTYPE = "bfloat16"
DEFAULT_CHAT_TEMPLATE_KWARGS_JSON = '{"enable_thinking":false}'
DEFAULT_COMPILATION_CONFIG_JSON = (
    '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16]}'
)
DEFAULT_TOOL_CALL_PARSER = "qwen3_coder"
DEFAULT_STRUCTURED_OUTPUTS_BACKEND = "xgrammar"
SUPPORTED_STRUCTURED_OUTPUTS_BACKENDS = frozenset({"auto", "xgrammar", "guidance", "llguidance"})
STRUCTURED_OUTPUTS_BACKEND_ALIASES = {"llguidance": "guidance"}
SUPPORTED_LOAD_FORMATS = frozenset({"auto", "fastsafetensors"})
DEFAULT_GUIDED_DECODING_BACKEND = DEFAULT_STRUCTURED_OUTPUTS_BACKEND
VLLM_HOST = "127.0.0.1"
VLLM_PORT = 8000
HF_CACHE_VOLUME_NAME = "gw-hf-cache"
VLLM_COMPILE_CACHE_VOLUME_NAME = "gw-vllm-compile-cache"
ARTIFACTS_VOLUME_NAME = "gw-train-artifacts"
HF_CACHE_MOUNT = "/root/.cache/huggingface"
VLLM_COMPILE_CACHE_MOUNT = "/root/.cache/vllm_compile"
ARTIFACTS_MOUNT = "/artifacts"
VLLM_READY_TIMEOUT_SEC = 480.0
LOCAL_HEALTH_PROBE_TIMEOUT_SEC = 1.5
MAX_REQUEST_BYTES = 1024 * 1024
_BLOCKED_FORWARD_HEADERS = frozenset(
    {
        "authorization",
        "cookie",
        "host",
        "content-length",
        "content-type",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "upgrade",
        "te",
        "trailer",
        "proxy-authorization",
        "proxy-connection",
        "x-api-key",
        "x-auth-token",
    }
)
_EXPLICIT_FORWARD_HEADERS = frozenset({"traceparent", "tracestate", "idempotency-key"})


def _resolve_bool_flag(
    value: bool | None,
    env_var: str,
    default: bool,
    name: str,
) -> bool:
    if value is not None:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean, got {value!r}")
        return value
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{env_var} must be a boolean (true/false/1/0), got {raw!r}")


def _resolve_optional_positive_int(
    value: int | None,
    env_var: str,
    name: str,
) -> int | None:
    if value is None:
        raw = os.environ.get(env_var)
        if raw is None or not raw.strip():
            return None
        try:
            resolved = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{env_var} must be a positive integer, got {raw!r}") from exc
    else:
        resolved = value

    if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
        raise ValueError(f"{name} must be a positive integer, got {resolved!r}")
    return resolved


def _resolve_region(value: str | Sequence[str] | None) -> str | list[str] | None:
    if value is None:
        raw = os.environ.get("MODAL_VLLM_REGION")
        if raw is None or not raw.strip():
            return None
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else parts
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else parts
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts = [str(part).strip() for part in value if str(part).strip()]
        return parts or None
    raise ValueError(f"region must be a string or sequence of strings, got {value!r}")


def _resolve_speculative_config(
    value: str | Mapping[str, Any] | None,
) -> str | None:
    if value is None:
        raw = os.environ.get("MODAL_VLLM_SPECULATIVE_CONFIG")
        if raw is None or not raw.strip():
            return None
        source = raw.strip()
        if source.lower() == "none":
            return None
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"MODAL_VLLM_SPECULATIVE_CONFIG must be valid JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError("MODAL_VLLM_SPECULATIVE_CONFIG must decode to a JSON object")
        return json.dumps(parsed, separators=(",", ":"))

    if isinstance(value, Mapping):
        return json.dumps(dict(value), separators=(",", ":"))
    if isinstance(value, str):
        source = value.strip()
        if not source or source.lower() == "none":
            return None
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(f"speculative_config must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("speculative_config must decode to a JSON object")
        return json.dumps(parsed, separators=(",", ":"))
    raise ValueError(f"speculative_config must be a JSON string or mapping, got {value!r}")


def resolve_serving_config(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    gpu: str | None = None,
    max_model_len: int | None = None,
    tool_call_parser: str | None = None,
    kv_cache_dtype: str | None = None,
    language_model_only: bool | None = None,
    enable_prefix_caching: bool | None = None,
    enable_lora: bool | None = None,
    served_model_name: str | None = None,
    structured_outputs_backend: str | None = None,
    load_format: str | None = None,
    attention_backend: str | None = None,
    block_size: int | None = None,
    sleep_offload_cudagraph: bool | None = None,
    speculative_config: str | Mapping[str, Any] | None = None,
    region: str | Sequence[str] | None = None,
    routing_region: str | None = None,
) -> dict[str, Any]:
    """Resolve and validate Modal vLLM serving configuration."""
    resolved_model = (model or os.environ.get("MODAL_VLLM_MODEL") or DEFAULT_MODEL).strip()
    if not resolved_model:
        raise ValueError("MODAL_VLLM_MODEL must not be empty")

    resolved_quant = (
        quantization or os.environ.get("MODAL_VLLM_QUANTIZATION") or DEFAULT_QUANTIZATION
    ).strip().lower()
    if resolved_quant not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {resolved_quant!r}; expected one of "
            f"{sorted(SUPPORTED_QUANTIZATIONS)}"
        )

    if isinstance(max_loras, bool) or not isinstance(max_loras, int) or max_loras < 1:
        raise ValueError(f"max_loras must be a positive integer, got {max_loras!r}")

    resolved_gpu = (gpu or os.environ.get("MODAL_VLLM_GPU") or DEFAULT_GPU).strip()
    if not resolved_gpu:
        raise ValueError("MODAL_VLLM_GPU must not be empty")

    if max_model_len is None:
        raw_max_model_len = os.environ.get("MODAL_VLLM_MAX_MODEL_LEN")
        if raw_max_model_len is None or raw_max_model_len == "":
            resolved_max_model_len = DEFAULT_MAX_MODEL_LEN
        else:
            try:
                resolved_max_model_len = int(raw_max_model_len.strip())
            except ValueError as exc:
                raise ValueError(
                    f"MODAL_VLLM_MAX_MODEL_LEN must be a positive integer, got {raw_max_model_len!r}"
                ) from exc
    else:
        resolved_max_model_len = max_model_len

    if (
        isinstance(resolved_max_model_len, bool)
        or not isinstance(resolved_max_model_len, int)
        or resolved_max_model_len < 1
    ):
        raise ValueError(
            f"max_model_len must be a positive integer, got {resolved_max_model_len!r}"
        )

    if tool_call_parser is None:
        raw_parser = os.environ.get("MODAL_VLLM_TOOL_CALL_PARSER")
        parser_val = DEFAULT_TOOL_CALL_PARSER if raw_parser is None else raw_parser.strip()
    else:
        parser_val = tool_call_parser.strip()
    resolved_tool_call_parser: str | None
    if not parser_val or parser_val.lower() == "none":
        resolved_tool_call_parser = None
    else:
        resolved_tool_call_parser = parser_val

    secret_name = os.environ.get("MODAL_VLLM_SECRET_NAME", "").strip() or None

    raw_kv_dtype = (
        kv_cache_dtype
        if kv_cache_dtype is not None
        else os.environ.get("MODAL_VLLM_KV_CACHE_DTYPE")
    )
    if raw_kv_dtype is not None and raw_kv_dtype.strip():
        resolved_kv_cache_dtype = raw_kv_dtype.strip().lower()
    else:
        # Default to BF16 KV cache ("auto"): live held_out.jsonl evaluation on Qwen3.5-4B
        # (3:1 hybrid Gated DeltaNet + Attention) showed uncalibrated --kv-cache-dtype fp8
        # dropped schema_pass_rate from 0.9545 -> 0.9318. Opt in via MODAL_VLLM_KV_CACHE_DTYPE=fp8.
        resolved_kv_cache_dtype = "auto"

    resolved_language_model_only = _resolve_bool_flag(
        language_model_only,
        "MODAL_VLLM_LANGUAGE_MODEL_ONLY",
        DEFAULT_LANGUAGE_MODEL_ONLY,
        "language_model_only",
    )
    resolved_enable_prefix_caching = _resolve_bool_flag(
        enable_prefix_caching,
        "MODAL_VLLM_ENABLE_PREFIX_CACHING",
        DEFAULT_ENABLE_PREFIX_CACHING,
        "enable_prefix_caching",
    )
    resolved_enable_lora = _resolve_bool_flag(
        enable_lora,
        "MODAL_VLLM_ENABLE_LORA",
        DEFAULT_ENABLE_LORA,
        "enable_lora",
    )
    resolved_sleep_offload = _resolve_bool_flag(
        sleep_offload_cudagraph,
        "MODAL_VLLM_SLEEP_OFFLOAD_CUDAGRAPH",
        DEFAULT_SLEEP_OFFLOAD_CUDAGRAPH,
        "sleep_offload_cudagraph",
    )

    if served_model_name is not None:
        if not isinstance(served_model_name, str):
            raise ValueError(f"served_model_name must be a string, got {served_model_name!r}")
        resolved_served_model_name = served_model_name.strip() or None
    else:
        raw_served = os.environ.get("MODAL_VLLM_SERVED_MODEL_NAME", "")
        resolved_served_model_name = raw_served.strip() or None

    if structured_outputs_backend is not None:
        if not isinstance(structured_outputs_backend, str) or not structured_outputs_backend.strip():
            raise ValueError(
                f"structured_outputs_backend must be one of {sorted(SUPPORTED_STRUCTURED_OUTPUTS_BACKENDS)}, "
                f"got {structured_outputs_backend!r}"
            )
        resolved_structured_backend = structured_outputs_backend.strip().lower()
    else:
        raw_structured = os.environ.get("MODAL_VLLM_STRUCTURED_BACKEND")
        resolved_structured_backend = (
            raw_structured.strip().lower()
            if raw_structured is not None and raw_structured.strip()
            else DEFAULT_STRUCTURED_OUTPUTS_BACKEND
        )
    if resolved_structured_backend not in SUPPORTED_STRUCTURED_OUTPUTS_BACKENDS:
        raise ValueError(
            f"Unsupported structured_outputs_backend {resolved_structured_backend!r}; expected one of "
            f"{sorted(SUPPORTED_STRUCTURED_OUTPUTS_BACKENDS)}"
        )
    resolved_structured_backend = STRUCTURED_OUTPUTS_BACKEND_ALIASES.get(
        resolved_structured_backend, resolved_structured_backend
    )

    if load_format is not None:
        if not isinstance(load_format, str) or not load_format.strip():
            raise ValueError(
                f"Unsupported load_format {load_format!r}; expected one of "
                f"{sorted(SUPPORTED_LOAD_FORMATS)}"
            )
        resolved_load_format: str | None = load_format.strip().lower()
    else:
        raw_load_format = os.environ.get("MODAL_VLLM_LOAD_FORMAT")
        resolved_load_format = (
            raw_load_format.strip().lower()
            if raw_load_format is not None and raw_load_format.strip()
            else None
        )
    if resolved_load_format is not None and resolved_load_format not in SUPPORTED_LOAD_FORMATS:
        raise ValueError(
            f"Unsupported load_format {resolved_load_format!r}; expected one of "
            f"{sorted(SUPPORTED_LOAD_FORMATS)}"
        )

    if attention_backend is not None:
        if not isinstance(attention_backend, str):
            raise ValueError(f"attention_backend must be a string, got {attention_backend!r}")
        attn_val = attention_backend.strip()
    else:
        raw_attn = os.environ.get("MODAL_VLLM_ATTENTION_BACKEND")
        attn_val = "" if raw_attn is None else raw_attn.strip()
    resolved_attention_backend = (
        None if (not attn_val or attn_val.lower() == "none") else attn_val
    )

    resolved_block_size = _resolve_optional_positive_int(
        block_size,
        "MODAL_VLLM_BLOCK_SIZE",
        "block_size",
    )
    resolved_speculative_config = _resolve_speculative_config(speculative_config)
    resolved_region = _resolve_region(region)
    if routing_region is not None:
        if not isinstance(routing_region, str):
            raise ValueError(f"routing_region must be a string, got {routing_region!r}")
        resolved_routing_region = routing_region.strip() or None
    else:
        resolved_routing_region = os.environ.get("MODAL_VLLM_ROUTING_REGION", "").strip() or None

    return {
        "model": resolved_model,
        "quantization": resolved_quant,
        "kv_cache_dtype": resolved_kv_cache_dtype,
        "max_loras": max_loras,
        "gpu": resolved_gpu,
        "max_model_len": resolved_max_model_len,
        "tool_call_parser": resolved_tool_call_parser,
        "secret_name": secret_name,
        "language_model_only": resolved_language_model_only,
        "enable_prefix_caching": resolved_enable_prefix_caching,
        "enable_lora": resolved_enable_lora,
        "served_model_name": resolved_served_model_name,
        "structured_outputs_backend": resolved_structured_backend,
        "load_format": resolved_load_format,
        "attention_backend": resolved_attention_backend,
        "block_size": resolved_block_size,
        "sleep_offload_cudagraph": resolved_sleep_offload,
        "speculative_config": resolved_speculative_config,
        "region": resolved_region,
        "routing_region": resolved_routing_region,
    }


def build_vllm_command(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    lora_modules: list[str] | None = None,
    gpu: str | None = None,
    max_model_len: int | None = None,
    tool_call_parser: str | None = None,
    kv_cache_dtype: str | None = None,
    language_model_only: bool | None = None,
    enable_prefix_caching: bool | None = None,
    enable_lora: bool | None = None,
    served_model_name: str | None = None,
    structured_outputs_backend: str | None = None,
    load_format: str | None = None,
    attention_backend: str | None = None,
    block_size: int | None = None,
    sleep_offload_cudagraph: bool | None = None,
    speculative_config: str | Mapping[str, Any] | None = None,
) -> list[str]:
    """Build the ``vllm serve`` CLI command with sleep mode, optional LoRA, and guided decoding."""
    cfg = resolve_serving_config(
        model=model,
        quantization=quantization,
        max_loras=max_loras,
        gpu=gpu,
        max_model_len=max_model_len,
        tool_call_parser=tool_call_parser,
        kv_cache_dtype=kv_cache_dtype,
        language_model_only=language_model_only,
        enable_prefix_caching=enable_prefix_caching,
        enable_lora=enable_lora,
        served_model_name=served_model_name,
        structured_outputs_backend=structured_outputs_backend,
        load_format=load_format,
        attention_backend=attention_backend,
        block_size=block_size,
        sleep_offload_cudagraph=sleep_offload_cudagraph,
        speculative_config=speculative_config,
    )
    cmd = [
        "vllm",
        "serve",
        cfg["model"],
    ]
    if cfg["served_model_name"]:
        cmd.extend(["--served-model-name", cfg["served_model_name"]])
    if cfg["quantization"] != "none":
        cmd.extend(["--quantization", cfg["quantization"]])
    if cfg["load_format"] is not None:
        cmd.extend(["--load-format", cfg["load_format"]])
    # CRITICAL GUARD: NEVER pass --calculate-kv-scales (Qwen3.5-4B is a 3:1 hybrid
    # Gated DeltaNet + Gated Attention model; dummy calibration corrupts GDN states).
    cmd.extend(
        [
            "--kv-cache-dtype",
            cfg["kv_cache_dtype"],
            "--max-model-len",
            str(cfg["max_model_len"]),
            "--max-num-seqs",
            str(DEFAULT_MAX_NUM_SEQS),
            "--max-num-batched-tokens",
            str(DEFAULT_MAX_NUM_BATCHED_TOKENS),
            "--gpu-memory-utilization",
            str(DEFAULT_GPU_MEMORY_UTILIZATION),
        ]
    )
    if cfg["language_model_only"]:
        cmd.append("--language-model-only")
    if cfg["enable_prefix_caching"]:
        cmd.extend(["--enable-prefix-caching", "--mamba-cache-mode", DEFAULT_MAMBA_CACHE_MODE])
    if cfg["attention_backend"]:
        cmd.extend(["--attention-backend", cfg["attention_backend"]])
    if cfg["block_size"] is not None:
        cmd.extend(["--block-size", str(cfg["block_size"])])
    if cfg["enable_lora"]:
        cmd.extend(
            [
                "--enable-lora",
                "--max-loras",
                str(cfg["max_loras"]),
                "--max-lora-rank",
                str(DEFAULT_MAX_LORA_RANK),
                "--lora-dtype",
                DEFAULT_LORA_DTYPE,
            ]
        )
    cmd.extend(
        [
            "--structured-outputs-config.backend",
            cfg["structured_outputs_backend"],
            "--async-scheduling",
            "--default-chat-template-kwargs",
            DEFAULT_CHAT_TEMPLATE_KWARGS_JSON,
            "--compilation-config",
            DEFAULT_COMPILATION_CONFIG_JSON,
            "--enable-sleep-mode",
        ]
    )
    if cfg["sleep_offload_cudagraph"]:
        cmd.append("--sleep-mode-offload-cudagraph")
    if cfg["speculative_config"] is not None:
        cmd.extend(["--speculative-config", cfg["speculative_config"]])
    cmd.extend(
        [
            "--host",
            VLLM_HOST,
            "--port",
            str(VLLM_PORT),
        ]
    )
    if cfg["tool_call_parser"]:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", cfg["tool_call_parser"]])
    if cfg["enable_lora"] and lora_modules:
        cmd.extend(["--lora-modules", *lora_modules])
    return cmd


def get_serving_spec(
    model: str | None = None,
    quantization: str | None = None,
    max_loras: int = DEFAULT_MAX_LORAS,
    gpu: str | None = None,
    max_model_len: int | None = None,
    tool_call_parser: str | None = None,
    kv_cache_dtype: str | None = None,
    language_model_only: bool | None = None,
    enable_prefix_caching: bool | None = None,
    enable_lora: bool | None = None,
    served_model_name: str | None = None,
    structured_outputs_backend: str | None = None,
    load_format: str | None = None,
    attention_backend: str | None = None,
    block_size: int | None = None,
    sleep_offload_cudagraph: bool | None = None,
    speculative_config: str | Mapping[str, Any] | None = None,
    region: str | Sequence[str] | None = None,
    routing_region: str | None = None,
) -> dict[str, Any]:
    """Return a pure-Python specification of the Modal vLLM GPU snapshot deployment."""
    cfg = resolve_serving_config(
        model=model,
        quantization=quantization,
        max_loras=max_loras,
        gpu=gpu,
        max_model_len=max_model_len,
        tool_call_parser=tool_call_parser,
        kv_cache_dtype=kv_cache_dtype,
        language_model_only=language_model_only,
        enable_prefix_caching=enable_prefix_caching,
        enable_lora=enable_lora,
        served_model_name=served_model_name,
        structured_outputs_backend=structured_outputs_backend,
        load_format=load_format,
        attention_backend=attention_backend,
        block_size=block_size,
        sleep_offload_cudagraph=sleep_offload_cudagraph,
        speculative_config=speculative_config,
        region=region,
        routing_region=routing_region,
    )
    vllm_cmd = build_vllm_command(
        model=cfg["model"],
        quantization=cfg["quantization"],
        max_loras=cfg["max_loras"],
        gpu=cfg["gpu"],
        max_model_len=cfg["max_model_len"],
        tool_call_parser=cfg["tool_call_parser"] or "none",
        kv_cache_dtype=cfg["kv_cache_dtype"],
        language_model_only=cfg["language_model_only"],
        enable_prefix_caching=cfg["enable_prefix_caching"],
        enable_lora=cfg["enable_lora"],
        served_model_name=cfg["served_model_name"] or "",
        structured_outputs_backend=cfg["structured_outputs_backend"],
        load_format=cfg["load_format"],
        attention_backend=cfg["attention_backend"] or "none",
        block_size=cfg["block_size"],
        sleep_offload_cudagraph=cfg["sleep_offload_cudagraph"],
        speculative_config=cfg["speculative_config"] or "none",
    )
    return {
        "app_name": APP_NAME,
        "gpu": cfg["gpu"],
        "cpu": DEFAULT_CPU,
        "memory": DEFAULT_MEMORY_MB,
        "max_containers": DEFAULT_MAX_CONTAINERS,
        "scaledown_window": DEFAULT_SCALEDOWN_WINDOW,
        "region": cfg["region"],
        "routing_region": cfg["routing_region"],
        "enable_memory_snapshot": True,
        "enable_gpu_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
        "secret_name": cfg["secret_name"],
        "volumes": {
            HF_CACHE_MOUNT: HF_CACHE_VOLUME_NAME,
            VLLM_COMPILE_CACHE_MOUNT: VLLM_COMPILE_CACHE_VOLUME_NAME,
            ARTIFACTS_MOUNT: ARTIFACTS_VOLUME_NAME,
        },
        "model": cfg["model"],
        "served_model_name": cfg["served_model_name"],
        "quantization": cfg["quantization"],
        "load_format": cfg["load_format"],
        "kv_cache_dtype": cfg["kv_cache_dtype"],
        "max_model_len": cfg["max_model_len"],
        "max_num_seqs": DEFAULT_MAX_NUM_SEQS,
        "max_num_batched_tokens": DEFAULT_MAX_NUM_BATCHED_TOKENS,
        "gpu_memory_utilization": DEFAULT_GPU_MEMORY_UTILIZATION,
        "language_model_only": cfg["language_model_only"],
        "enable_prefix_caching": cfg["enable_prefix_caching"],
        "mamba_cache_mode": DEFAULT_MAMBA_CACHE_MODE if cfg["enable_prefix_caching"] else None,
        "attention_backend": cfg["attention_backend"],
        "block_size": cfg["block_size"],
        "enable_lora": cfg["enable_lora"],
        "max_loras": cfg["max_loras"],
        "max_lora_rank": DEFAULT_MAX_LORA_RANK,
        "lora_dtype": DEFAULT_LORA_DTYPE,
        "async_scheduling": True,
        "enable_auto_tool_choice": bool(cfg["tool_call_parser"]),
        "tool_call_parser": cfg["tool_call_parser"],
        "structured_outputs_backend": cfg["structured_outputs_backend"],
        "guided_decoding_backend": cfg["structured_outputs_backend"],
        "enable_sleep_mode": True,
        "sleep_offload_cudagraph": cfg["sleep_offload_cudagraph"],
        "speculative_config": cfg["speculative_config"],
        "vllm_host": VLLM_HOST,
        "vllm_port": VLLM_PORT,
        "vllm_cmd": vllm_cmd,
    }


def verify_bearer_token(auth_header: str | None, expected_token: str | None) -> bool:
    """Constant-time Bearer token check using ``hmac.compare_digest`` (fail-closed)."""
    expected = (expected_token or "").strip()
    if not expected or not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _local_http_request(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 10.0,
) -> tuple[int, bytes]:
    url = f"http://{VLLM_HOST}:{VLLM_PORT}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        with exc:
            err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Local vLLM {method} {path} returned HTTP {exc.code}: {err_body}") from exc


def _wait_for_vllm_ready(proc: subprocess.Popen[Any], timeout_sec: float = VLLM_READY_TIMEOUT_SEC) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            status, _ = _local_http_request("GET", "/health", timeout_sec=2.0)
            if status == 200:
                return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for local vLLM /health after {timeout_sec}s: {last_err}")


def _discover_lora_modules(
    artifacts_dir: Path = Path("/artifacts"),
    max_loras: int = DEFAULT_MAX_LORAS,
    base_model: str | None = None,
) -> list[str]:
    """Discover final PEFT LoRA adapters matching ``base_model`` (when given)."""
    if not artifacts_dir.is_dir() or max_loras < 1:
        return []
    artifacts_root = artifacts_dir.resolve()
    expected_base = (base_model or "").strip()
    modules: list[str] = []
    for cfg_path in sorted(artifacts_dir.glob("*/final/adapter_config.json")):
        if not cfg_path.is_file():
            continue
        adapter_dir = cfg_path.parent
        name = adapter_dir.parent.name
        if not name or name.startswith(".") or "=" in name or any(ch.isspace() for ch in name):
            continue
        try:
            resolved_dir = adapter_dir.resolve(strict=True)
            resolved_cfg = cfg_path.resolve(strict=True)
        except OSError:
            continue
        if not resolved_dir.is_relative_to(artifacts_root) or not resolved_cfg.is_relative_to(resolved_dir):
            continue
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(cfg_data, dict):
            continue
        if expected_base:
            adapter_base = str(cfg_data.get("base_model_name_or_path") or "").strip()
            if adapter_base != expected_base:
                continue
        modules.append(f"{name}={adapter_dir}")
    return modules[:max_loras]


async def probe_local_vllm_health(
    vllm_base_url: str,
    gpu: str = DEFAULT_GPU,
    is_vllm_alive: Callable[[], bool] | None = None,
    client: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Probe local vLLM subprocess and HTTP /health liveness (lazily imports httpx)."""
    if is_vllm_alive is not None and not is_vllm_alive():
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": "vLLM subprocess is not running",
        }

    import httpx

    async def _do_get(http_client: Any) -> Any:
        url = f"{vllm_base_url}/health"
        try:
            params = inspect.signature(http_client.get).parameters
            accepts_timeout = "timeout" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_timeout = False
        if accepts_timeout:
            return await http_client.get(url, timeout=LOCAL_HEALTH_PROBE_TIMEOUT_SEC)
        return await http_client.get(url)

    try:
        if client is not None:
            resp = await _do_get(client)
        else:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(LOCAL_HEALTH_PROBE_TIMEOUT_SEC)
            ) as temp_client:
                resp = await temp_client.get(f"{vllm_base_url}/health")
        if resp.status_code == 200:
            return 200, {
                "status": "ok",
                "gpu": gpu,
                "snapshot_warm": True,
            }
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": f"Local vLLM /health returned HTTP {resp.status_code}",
        }
    except (httpx.HTTPError, OSError):
        return 503, {
            "status": "unhealthy",
            "gpu": gpu,
            "snapshot_warm": False,
            "detail": "Local vLLM /health probe failed",
        }


def create_fastapi_app(
    served_model: str,
    gpu: str = DEFAULT_GPU,
    is_vllm_alive: Callable[[], bool] | None = None,
    available_loras: Collection[str] | None = None,
) -> Any:
    """Create the FastAPI ASGI proxy app (imports fastapi, httpx, and optional orjson lazily)."""
    import fastapi
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    try:
        import orjson as _orjson
    except ImportError:
        _orjson = None

    def _loads_json(raw: bytes) -> Any:
        if _orjson is not None:
            return _orjson.loads(raw)
        return json.loads(raw.decode("utf-8"))

    def _dumps_json_bytes(obj: dict[str, Any]) -> bytes:
        if _orjson is not None:
            return _orjson.dumps(obj)
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    background_task_cls = getattr(fastapi, "BackgroundTask", None)
    if background_task_cls is None:
        try:
            from starlette.background import BackgroundTask as _StarletteBackgroundTask

            background_task_cls = _StarletteBackgroundTask
        except ImportError:
            background_task_cls = None

    vllm_base_url = f"http://{VLLM_HOST}:{VLLM_PORT}"
    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
    }
    if hasattr(httpx, "Limits"):
        client_kwargs["limits"] = httpx.Limits(
            keepalive_expiry=60.0,
            max_connections=100,
            max_keepalive_connections=20,
        )
    pooled_client = httpx.AsyncClient(**client_kwargs)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> Any:
        try:
            yield
        finally:
            await pooled_client.aclose()

    app_kwargs: dict[str, Any] = {"title": "gw-modal-vllm", "version": "0.1.0"}
    try:
        fastapi_sig = inspect.signature(FastAPI)
        supports_lifespan = "lifespan" in fastapi_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fastapi_sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_lifespan = True

    if supports_lifespan:
        app_kwargs["lifespan"] = lifespan
    fastapi_app = FastAPI(**app_kwargs)
    if not supports_lifespan and hasattr(fastapi_app, "add_event_handler"):
        fastapi_app.add_event_handler("shutdown", pooled_client.aclose)

    def _build_forward_headers(raw_headers: Any) -> dict[str, str]:
        forwarded: dict[str, str] = {"content-type": "application/json"}
        if not hasattr(raw_headers, "items"):
            return forwarded
        for raw_key, raw_val in raw_headers.items():
            key = str(raw_key).strip().lower()
            if not key or key in _BLOCKED_FORWARD_HEADERS:
                continue
            if not (key.startswith("x-") or key in _EXPLICIT_FORWARD_HEADERS):
                continue
            cleaned_val = str(raw_val).replace("\r", "").replace("\n", "").strip()
            if cleaned_val:
                forwarded[key] = cleaned_val
        return forwarded

    async def health() -> Response:
        status_code, body = await probe_local_vllm_health(
            vllm_base_url,
            gpu=gpu,
            is_vllm_alive=is_vllm_alive,
            client=pooled_client,
        )
        return JSONResponse(status_code=status_code, content=body)

    async def chat_completions(request: Request) -> Response:
        expected_token = os.environ.get("MODAL_VLLM_AUTH_TOKEN", "")
        if not verify_bearer_token(request.headers.get("authorization"), expected_token):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Invalid or missing Bearer token.",
                        "type": "authentication_error",
                        "code": "unauthorized",
                    }
                },
            )

        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "message": "Invalid Content-Length header.",
                            "type": "invalid_request_error",
                            "code": "invalid_content_length",
                        }
                    },
                )
            if content_length > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                            "type": "invalid_request_error",
                            "code": "payload_too_large",
                        }
                    },
                )

        if hasattr(request, "stream"):
            chunks = bytearray()
            async for chunk in request.stream():
                chunks.extend(chunk)
                if len(chunks) > MAX_REQUEST_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                                "type": "invalid_request_error",
                                "code": "payload_too_large",
                            }
                        },
                    )
            raw_body = bytes(chunks)
        else:
            raw_body = await request.body()
            if len(raw_body) > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "message": f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
                            "type": "invalid_request_error",
                            "code": "payload_too_large",
                        }
                    },
                )

        try:
            payload = _loads_json(raw_body)
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body must be valid JSON.",
                        "type": "invalid_request_error",
                        "code": "invalid_json",
                    }
                },
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Request body must be a JSON object.",
                        "type": "invalid_request_error",
                        "code": "invalid_request",
                    }
                },
            )

        modified = False
        default_lora = os.environ.get("MODAL_VLLM_DEFAULT_LORA", "").strip()
        if payload.get("model") in (None, "", "default"):
            if default_lora and (available_loras is None or default_lora in available_loras):
                payload["model"] = default_lora
            else:
                payload["model"] = served_model
            modified = True

        disable_thinking = os.environ.get("MODAL_VLLM_DISABLE_THINKING", "true").strip().lower()
        if disable_thinking not in ("false", "0", "no") and "chat_template_kwargs" not in payload:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            modified = True

        forward_body = _dumps_json_bytes(payload) if modified else raw_body
        forward_headers = _build_forward_headers(request.headers)
        is_stream = bool(payload.get("stream"))
        upstream_url = f"{vllm_base_url}/v1/chat/completions"

        def _timeout_response() -> Response:
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": "Upstream vLLM request timed out.",
                        "type": "timeout_error",
                        "code": "gateway_timeout",
                    }
                },
            )

        def _bad_gateway_response() -> Response:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream vLLM request failed.",
                        "type": "upstream_error",
                        "code": "bad_gateway",
                    }
                },
            )

        if is_stream:
            stream_ctx = pooled_client.stream(
                "POST",
                upstream_url,
                content=forward_body,
                headers=forward_headers,
            )
            try:
                upstream_resp = await stream_ctx.__aenter__()
            except httpx.TimeoutException:
                return _timeout_response()
            except httpx.HTTPError:
                return _bad_gateway_response()

            stream_closed = False
            stream_closing = False

            async def close_stream() -> None:
                nonlocal stream_closed, stream_closing
                if stream_closed or stream_closing:
                    return
                stream_closing = True
                try:
                    try:
                        import anyio

                        cancel_scope_factory = getattr(anyio, "CancelScope", None)
                    except ImportError:
                        cancel_scope_factory = None

                    scope_ctx = (
                        cancel_scope_factory(shield=True)
                        if cancel_scope_factory is not None
                        else contextlib.nullcontext()
                    )
                    with scope_ctx:
                        await stream_ctx.__aexit__(None, None, None)
                        stream_closed = True
                finally:
                    stream_closing = False

            async def iter_sse() -> Any:
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        yield chunk
                finally:
                    await close_stream()

            stream_kwargs: dict[str, Any] = {
                "status_code": upstream_resp.status_code,
                "media_type": upstream_resp.headers.get("content-type", "text/event-stream"),
            }
            if background_task_cls is not None:
                stream_kwargs["background"] = background_task_cls(close_stream)

            return StreamingResponse(iter_sse(), **stream_kwargs)

        try:
            upstream_resp = await pooled_client.post(
                upstream_url,
                content=forward_body,
                headers=forward_headers,
            )
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
            )
        except httpx.TimeoutException:
            return _timeout_response()
        except httpx.HTTPError:
            return _bad_gateway_response()

    # Bind concrete Request/Response annotations before route registration because
    # `from __future__ import annotations` stringifies lazy local imports.
    health.__annotations__ = {"return": Response}
    chat_completions.__annotations__ = {"request": Request, "return": Response}
    fastapi_app.get("/health")(health)
    fastapi_app.post("/v1/chat/completions")(chat_completions)

    return fastapi_app


def _create_modal_volume(name: str, *, version: int | None = None) -> Any:
    vol_kwargs: dict[str, Any] = {"create_if_missing": True}
    if version is not None:
        try:
            vol_params = inspect.signature(modal.Volume.from_name).parameters
            if "version" in vol_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in vol_params.values()
            ):
                vol_kwargs["version"] = version
        except (TypeError, ValueError):
            pass
    return modal.Volume.from_name(name, **vol_kwargs)


def _cls_supports_param(cls_sig: inspect.Signature, name: str) -> bool:
    return name in cls_sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in cls_sig.parameters.values()
    )


if modal is not None:
    _module_cfg = resolve_serving_config()
    _app_name = os.environ.get("MODAL_VLLM_APP_NAME", "").strip() or APP_NAME
    app = modal.App(_app_name)
    hf_cache_vol = _create_modal_volume(HF_CACHE_VOLUME_NAME)
    compile_cache_vol = _create_modal_volume(VLLM_COMPILE_CACHE_VOLUME_NAME, version=2)
    artifacts_vol = _create_modal_volume(ARTIFACTS_VOLUME_NAME)

    _vllm_packages = (
        "vllm>=0.17.0",
        "transformers>=5.2.0",
        "xgrammar>=0.1.11",
        "llguidance",
        "fastsafetensors",
        "flashinfer-cubin",
        "ninja>=1.11",
        "fastapi>=0.115.0",
        "httpx>=0.28.0",
        "orjson>=3.10.0",
        "uvloop>=0.21.0",
        "httptools>=0.6.4",
        "hf-transfer>=0.1.9",
    )
    if hasattr(modal.Image, "from_registry"):
        vllm_image = modal.Image.from_registry(
            "nvidia/cuda:12.9.0-devel-ubuntu22.04",
            add_python="3.11",
        )
        if hasattr(vllm_image, "entrypoint"):
            vllm_image = vllm_image.entrypoint([])
    else:
        vllm_image = modal.Image.debian_slim(python_version="3.11")
    if hasattr(vllm_image, "uv_pip_install"):
        vllm_image = vllm_image.uv_pip_install(*_vllm_packages)
    else:
        vllm_image = vllm_image.pip_install(*_vllm_packages)
    if hasattr(vllm_image, "env"):
        vllm_image = vllm_image.env(
            {
                "CUDA_HOME": "/usr/local/cuda",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "VLLM_USE_V1": "1",
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "120",
                "TORCHINDUCTOR_COMPILE_THREADS": "1",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                "VLLM_CACHE_ROOT": f"{VLLM_COMPILE_CACHE_MOUNT}/vllm_cache",
                "TORCHINDUCTOR_CACHE_DIR": f"{VLLM_COMPILE_CACHE_MOUNT}/torchinductor_cache",
                "TRITON_CACHE_DIR": f"{VLLM_COMPILE_CACHE_MOUNT}/triton",
                "FLASHINFER_WORKSPACE_DIR": f"{VLLM_COMPILE_CACHE_MOUNT}/flashinfer",
                "MODAL_VLLM_APP_NAME": _app_name,
                "MODAL_VLLM_MODEL": _module_cfg["model"],
                "MODAL_VLLM_QUANTIZATION": _module_cfg["quantization"],
                "MODAL_VLLM_KV_CACHE_DTYPE": _module_cfg["kv_cache_dtype"],
                "MODAL_VLLM_GPU": _module_cfg["gpu"],
                "MODAL_VLLM_MAX_MODEL_LEN": str(_module_cfg["max_model_len"]),
                "MODAL_VLLM_TOOL_CALL_PARSER": _module_cfg["tool_call_parser"] or "none",
                "MODAL_VLLM_SECRET_NAME": _module_cfg["secret_name"] or "",
                "MODAL_VLLM_LANGUAGE_MODEL_ONLY": (
                    "true" if _module_cfg["language_model_only"] else "false"
                ),
                "MODAL_VLLM_ENABLE_PREFIX_CACHING": (
                    "true" if _module_cfg["enable_prefix_caching"] else "false"
                ),
                "MODAL_VLLM_ENABLE_LORA": "true" if _module_cfg["enable_lora"] else "false",
                "MODAL_VLLM_SERVED_MODEL_NAME": _module_cfg["served_model_name"] or "",
                "MODAL_VLLM_STRUCTURED_BACKEND": _module_cfg["structured_outputs_backend"],
                "MODAL_VLLM_LOAD_FORMAT": _module_cfg["load_format"] or "",
                "MODAL_VLLM_ATTENTION_BACKEND": _module_cfg["attention_backend"] or "",
                "MODAL_VLLM_BLOCK_SIZE": (
                    str(_module_cfg["block_size"]) if _module_cfg["block_size"] is not None else ""
                ),
                "MODAL_VLLM_SLEEP_OFFLOAD_CUDAGRAPH": (
                    "true" if _module_cfg["sleep_offload_cudagraph"] else "false"
                ),
                "MODAL_VLLM_SPECULATIVE_CONFIG": _module_cfg["speculative_config"] or "",
                "MODAL_VLLM_COMMIT_CACHE_ON_SNAP": (
                    os.environ.get("MODAL_VLLM_COMMIT_CACHE_ON_SNAP", "").strip()
                ),
                "MODAL_VLLM_DEFAULT_LORA": os.environ.get("MODAL_VLLM_DEFAULT_LORA", "").strip(),
                "MODAL_VLLM_DISABLE_THINKING": (
                    os.environ.get("MODAL_VLLM_DISABLE_THINKING", "true").strip() or "true"
                ),
            }
        )

    _cls_kwargs: dict[str, Any] = {
        "image": vllm_image,
        "gpu": _module_cfg["gpu"],
        "max_containers": DEFAULT_MAX_CONTAINERS,
        "scaledown_window": DEFAULT_SCALEDOWN_WINDOW,
        "timeout": 600,
        "enable_memory_snapshot": True,
        "experimental_options": {"enable_gpu_snapshot": True},
        "volumes": {
            HF_CACHE_MOUNT: hf_cache_vol,
            VLLM_COMPILE_CACHE_MOUNT: compile_cache_vol,
            ARTIFACTS_MOUNT: artifacts_vol,
        },
    }
    _cls_sig = inspect.signature(app.cls)
    if _cls_supports_param(_cls_sig, "cpu"):
        _cls_kwargs["cpu"] = DEFAULT_CPU
    if _cls_supports_param(_cls_sig, "memory"):
        _cls_kwargs["memory"] = DEFAULT_MEMORY_MB
    if _cls_supports_param(_cls_sig, "startup_timeout"):
        _cls_kwargs["startup_timeout"] = 600
    if _module_cfg["region"] is not None and _cls_supports_param(_cls_sig, "region"):
        _cls_kwargs["region"] = _module_cfg["region"]
    if _module_cfg["routing_region"] is not None and _cls_supports_param(_cls_sig, "routing_region"):
        _cls_kwargs["routing_region"] = _module_cfg["routing_region"]
    if _module_cfg["secret_name"] and hasattr(modal, "Secret"):
        _cls_kwargs["secrets"] = [modal.Secret.from_name(_module_cfg["secret_name"])]

    _concurrent_dec = (
        modal.concurrent(max_inputs=16)
        if hasattr(modal, "concurrent")
        else (lambda cls: cls)
    )

    @app.cls(**_cls_kwargs)
    @_concurrent_dec
    class VllmStudentServer:
        """Modal GPU Memory Snapshot vLLM V1 server for Qwen3.5-4B + optional LoRA + XGrammar."""

        _vllm_proc: subprocess.Popen[Any] | None = None
        _served_model: str = _module_cfg["served_model_name"] or _module_cfg["model"]
        _gpu: str = _module_cfg["gpu"]

        def _start_vllm_and_wait(
            self,
            cfg: dict[str, Any],
            lora_modules: list[str],
        ) -> subprocess.Popen[Any]:
            effective_max_loras = max(
                1, min(cfg["max_loras"], len(lora_modules) if lora_modules else 1)
            )
            cmd = build_vllm_command(
                model=cfg["model"],
                quantization=cfg["quantization"],
                kv_cache_dtype=cfg["kv_cache_dtype"],
                max_loras=effective_max_loras,
                lora_modules=lora_modules or None,
                gpu=cfg["gpu"],
                max_model_len=cfg["max_model_len"],
                tool_call_parser=cfg["tool_call_parser"] or "none",
                language_model_only=cfg["language_model_only"],
                enable_prefix_caching=cfg["enable_prefix_caching"],
                enable_lora=cfg["enable_lora"],
                served_model_name=cfg["served_model_name"] or "",
                structured_outputs_backend=cfg["structured_outputs_backend"],
                load_format=cfg["load_format"],
                attention_backend=cfg["attention_backend"] or "none",
                block_size=cfg["block_size"],
                sleep_offload_cudagraph=cfg["sleep_offload_cudagraph"],
                speculative_config=cfg["speculative_config"] or "none",
            )
            env = os.environ.copy()
            env.setdefault("VLLM_USE_V1", "1")
            env.setdefault("VLLM_SERVER_DEV_MODE", "1")
            self._vllm_proc = subprocess.Popen(cmd, env=env)
            _wait_for_vllm_ready(self._vllm_proc)
            return self._vllm_proc

        @modal.enter(snap=True)
        def snap_enter(self) -> None:
            import importlib

            for _mod_name in ("fastapi", "httpx", "orjson"):
                try:
                    importlib.import_module(_mod_name)
                except ImportError:
                    pass

            cfg = resolve_serving_config()
            self._served_model = cfg["served_model_name"] or cfg["model"]
            self._gpu = cfg["gpu"]
            if cfg["enable_lora"]:
                lora_modules = _discover_lora_modules(
                    max_loras=cfg["max_loras"],
                    base_model=cfg["model"],
                )
            else:
                lora_modules = []
            self._loaded_loras = tuple(m.split("=", 1)[0] for m in lora_modules)
            try:
                self._start_vllm_and_wait(cfg, lora_modules)
                # Warm up served model and first LoRA (if present) with structured JSON schema
                # so Punica LoRA + guided decoding bitmasks + CUDA graphs initialize inside the snapshot.
                warmup_models = [self._served_model]
                if self._loaded_loras:
                    warmup_models.append(self._loaded_loras[0])
                warmup_schema = {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": False,
                }
                for warmup_model in warmup_models:
                    try:
                        _local_http_request(
                            "POST",
                            "/v1/chat/completions",
                            payload={
                                "model": warmup_model,
                                "messages": [{"role": "user", "content": "ok"}],
                                "max_tokens": 8,
                                "temperature": 0.0,
                                "chat_template_kwargs": {"enable_thinking": False},
                                "response_format": {
                                    "type": "json_schema",
                                    "json_schema": {
                                        "name": "warmup_schema",
                                        "strict": True,
                                        "schema": warmup_schema,
                                    },
                                },
                            },
                            timeout_sec=120.0,
                        )
                    except Exception as warmup_exc:
                        print(f"snap_enter warmup skipped for {warmup_model}: {warmup_exc}")
                _local_http_request("POST", "/sleep?level=1", timeout_sec=30.0)
                commit_hf_cache = (
                    os.environ.get("MODAL_VLLM_COMMIT_CACHE_ON_SNAP", "").strip().lower()
                    in {"1", "true", "yes"}
                )
                try:
                    if commit_hf_cache and hf_cache_vol is not None and hasattr(hf_cache_vol, "commit"):
                        hf_cache_vol.commit()
                except Exception:
                    pass
                try:
                    if compile_cache_vol is not None and hasattr(compile_cache_vol, "commit"):
                        compile_cache_vol.commit()
                except Exception:
                    pass
            except Exception:
                self._terminate_vllm_proc()
                raise

        def _terminate_vllm_proc(self) -> None:
            proc = getattr(self, "_vllm_proc", None)
            if proc is None:
                return
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            self._vllm_proc = None

        @modal.enter()
        def wake_up_enter(self) -> None:
            proc = getattr(self, "_vllm_proc", None)
            if proc is None or proc.poll() is not None:
                rc = None if proc is None else proc.returncode
                raise RuntimeError(
                    f"vllm serve subprocess is not running on snapshot wake-up (returncode={rc})"
                )
            _local_http_request("POST", "/wake_up", timeout_sec=30.0)
            _wait_for_vllm_ready(proc, timeout_sec=60.0)

        @modal.exit()
        def shutdown_vllm(self) -> None:
            self._terminate_vllm_proc()

        @modal.asgi_app()
        def serve(self) -> Any:
            def is_alive() -> bool:
                proc = getattr(self, "_vllm_proc", None)
                return proc is not None and proc.poll() is None

            return create_fastapi_app(
                getattr(self, "_served_model", DEFAULT_MODEL),
                gpu=getattr(self, "_gpu", DEFAULT_GPU),
                is_vllm_alive=is_alive,
                available_loras=getattr(self, "_loaded_loras", None),
            )

else:
    app = None
    hf_cache_vol = None
    compile_cache_vol = None
    artifacts_vol = None
    vllm_image = None
    VllmStudentServer = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modal vLLM V1 + XGrammar + GPU Snapshot serving spec and CLI."
    )
    parser.add_argument("--model", default=None, help=f"Base model (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--quantization",
        default=None,
        choices=sorted(SUPPORTED_QUANTIZATIONS),
        help=f"Quantization mode (default: {DEFAULT_QUANTIZATION})",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default=None,
        help="vLLM KV cache dtype (default: auto)",
    )
    parser.add_argument(
        "--max-loras",
        type=int,
        default=DEFAULT_MAX_LORAS,
        help=f"Max concurrent LoRA adapters (default: {DEFAULT_MAX_LORAS})",
    )
    parser.add_argument(
        "--enable-lora",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable dynamic PEFT LoRA serving flags (default: true)",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional OpenAI --served-model-name alias",
    )
    parser.add_argument(
        "--language-model-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --language-model-only to skip multimodal vision tower (default: true)",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass --enable-prefix-caching --mamba-cache-mode align (default: true)",
    )
    parser.add_argument(
        "--structured-outputs-backend",
        default=None,
        choices=sorted(SUPPORTED_STRUCTURED_OUTPUTS_BACKENDS),
        help=f"Guided decoding backend (default: {DEFAULT_STRUCTURED_OUTPUTS_BACKEND})",
    )
    parser.add_argument(
        "--load-format",
        default=None,
        choices=sorted(SUPPORTED_LOAD_FORMATS),
        help="vLLM weight load format (auto or fastsafetensors)",
    )
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="Optional vLLM attention backend override",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Optional vLLM KV cache block size",
    )
    parser.add_argument(
        "--sleep-offload-cudagraph",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit --sleep-mode-offload-cudagraph during sleep",
    )
    parser.add_argument(
        "--speculative-config",
        default=None,
        help="Optional JSON object string for --speculative-config",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help=f"Modal GPU type (default: {DEFAULT_GPU})",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help=f"Max sequence length for vLLM KV cache (default: {DEFAULT_MAX_MODEL_LEN})",
    )
    parser.add_argument(
        "--tool-call-parser",
        default=None,
        help=f"vLLM tool-call parser or 'none' to disable (default: {DEFAULT_TOOL_CALL_PARSER})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print Modal GPU snapshot & vLLM CLI specification JSON offline without deploying.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        spec = get_serving_spec(
            model=args.model,
            quantization=args.quantization,
            max_loras=args.max_loras,
            gpu=args.gpu,
            max_model_len=args.max_model_len,
            tool_call_parser=args.tool_call_parser,
            kv_cache_dtype=args.kv_cache_dtype,
            language_model_only=args.language_model_only,
            enable_prefix_caching=args.enable_prefix_caching,
            enable_lora=args.enable_lora,
            served_model_name=args.served_model_name,
            structured_outputs_backend=args.structured_outputs_backend,
            load_format=args.load_format,
            attention_backend=args.attention_backend,
            block_size=args.block_size,
            sleep_offload_cudagraph=args.sleep_offload_cudagraph,
            speculative_config=args.speculative_config,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return 0

    if modal is None:
        print(
            "Error: 'modal' (>= 1.6.4) is not installed. Run with --dry-run offline or install serving dependencies.",
            file=sys.stderr,
        )
        return 1

    print(
        "Deploy with `modal deploy serving/modal_vllm.py`. Dry-run spec:\n"
        + json.dumps(spec, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
