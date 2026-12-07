"""Task 5: Quantization Lab & Benchmark Matrix for edge-llm-gateway.

Evaluates the 6 documented student/quantized variants (``fp16``, ``nvfp4``,
``gguf_dynamic_2_0``, ``awq_4bit``, ``fp8``, ``unquantized_lora``) against
frozen ``eval/held_out.jsonl`` using ``gw_train.common.evaluate_predictions``,
enforces the hard quantization regression gate (``delta_f1_vs_fp16 <= 0.02`` and
``schema_pass_rate >= 0.95``), renders a Markdown comparison table, and emits
``model_versions`` registration payloads compatible with ``POST /admin/models``
and ``gw-cli model register``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from gw_train.common import (
    PooledHttpClient,
    evaluate_predictions,
    load_jsonl,
    sha256_file,
    sha256_text,
    validate_http_post_url,
)

MAX_QUANTIZATION_F1_DROP = 0.02
MIN_SCHEMA_PASS_RATE = 0.95
DEFAULT_MAX_TOKENS = 512

VALID_MODEL_METHODS = frozenset({"qlora_sft", "bf16_lora_sft", "dpo", "grpo"})
VALID_QUANTIZATIONS = frozenset(
    {
        "unquantized_lora",
        "nvfp4",
        "gguf_dynamic_2_0",
        "gguf_q4_k_m",
        "gguf_iq3_s",
        "awq_4bit",
        "fp8",
        "fp16",
    }
)
VALID_SERVING_TARGETS = frozenset({"cf-byo-lora", "modal-vllm", "local-llama-server"})
VALID_MODEL_STATUSES = frozenset({"candidate", "canary", "active", "archived"})
MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")
_PROTECTED_EVAL_PAYLOAD_KEYS = frozenset(
    {"model", "messages", "stream", "response_format", "tools"}
)


def _validate_extra_body(
    extra_body: Any,
    *,
    source: str = "extra_body",
) -> dict[str, Any] | None:
    if extra_body is None:
        return None
    if not isinstance(extra_body, Mapping):
        raise ValueError(f"{source} must be a JSON object/mapping")
    blocked = sorted(str(k) for k in extra_body if k in _PROTECTED_EVAL_PAYLOAD_KEYS)
    if blocked:
        raise ValueError(
            f"{source} cannot override protected payload keys: {', '.join(blocked)}"
        )
    return dict(extra_body)


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None and num < min_val:
        raise ValueError(f"{name} ({num}) must be >= {min_val}")
    if max_val is not None and num > max_val:
        raise ValueError(f"{name} ({num}) must be <= {max_val}")
    return num


@dataclass(frozen=True)
class VariantSpec:
    """Static definition of a documented quantization/serving variant."""

    variant: str
    label: str
    quantization: str
    serving_target: str
    default_base_model: str
    default_method: str
    artifact_format: str
    notes: str


VARIANT_SPECS: dict[str, VariantSpec] = {
    "fp16": VariantSpec(
        variant="fp16",
        label="FP16/BF16 Merged",
        quantization="fp16",
        serving_target="modal-vllm",
        default_base_model="Qwen/Qwen3.5-4B",
        default_method="dpo",
        artifact_format="safetensors",
        notes="Unquantized merged FP16/BF16 safetensors baseline",
    ),
    "nvfp4": VariantSpec(
        variant="nvfp4",
        label="Dynamic NVFP4",
        quantization="nvfp4",
        serving_target="local-llama-server",
        default_base_model="Qwen/Qwen3.5-4B",
        default_method="dpo",
        artifact_format="nvfp4",
        notes="Dynamic NVFP4 for RTX 5060 Blackwell sm_120",
    ),
    "gguf_dynamic_2_0": VariantSpec(
        variant="gguf_dynamic_2_0",
        label="Dynamic 2.0 GGUF (UD-Q4_K_XL)",
        quantization="gguf_dynamic_2_0",
        serving_target="local-llama-server",
        default_base_model="Qwen/Qwen3.5-4B",
        default_method="dpo",
        artifact_format="gguf",
        notes="Unsloth Dynamic 2.0 GGUF UD-Q4_K_XL via llama-quantize / llama-server",
    ),
    "awq_4bit": VariantSpec(
        variant="awq_4bit",
        label="AWQ 4-bit",
        quantization="awq_4bit",
        serving_target="modal-vllm",
        default_base_model="Qwen/Qwen3.5-4B",
        default_method="dpo",
        artifact_format="awq",
        notes="AWQ 4-bit for Modal vLLM L4",
    ),
    "fp8": VariantSpec(
        variant="fp8",
        label="FP8",
        quantization="fp8",
        serving_target="modal-vllm",
        default_base_model="Qwen/Qwen3.5-4B",
        default_method="dpo",
        artifact_format="fp8",
        notes="FP8 for Modal vLLM L4 + XGrammar",
    ),
    "unquantized_lora": VariantSpec(
        variant="unquantized_lora",
        label="CF BYO-LoRA (Mistral-7B)",
        quantization="unquantized_lora",
        serving_target="cf-byo-lora",
        default_base_model="mistralai/Mistral-7B-Instruct-v0.2",
        default_method="bf16_lora_sft",
        artifact_format="peft_lora",
        notes="Cloudflare Workers AI unquantized Mistral-7B LoRA adapter",
    ),
}

DOCUMENTED_VARIANTS: tuple[str, ...] = (
    "fp16",
    "nvfp4",
    "gguf_dynamic_2_0",
    "awq_4bit",
    "fp8",
    "unquantized_lora",
)


@dataclass(frozen=True)
class _DryRunProfile:
    """Deterministic offline benchmark profile for --dry-run."""

    perturb_count: int
    p50_ttft_ms: float
    p95_ttft_ms: float
    tokens_per_sec: float
    vram_mb: float | None
    disk_gb: float | None


_DRY_RUN_PROFILES: dict[str, _DryRunProfile] = {
    "fp16": _DryRunProfile(0, 290.0, 520.0, 62.5, 8600.0, 8.1),
    "nvfp4": _DryRunProfile(1, 145.0, 260.0, 128.0, 3450.0, 2.7),
    "gguf_dynamic_2_0": _DryRunProfile(2, 165.0, 310.0, 94.0, 3820.0, 2.9),
    "awq_4bit": _DryRunProfile(1, 175.0, 330.0, 112.0, 3600.0, 2.8),
    "fp8": _DryRunProfile(1, 185.0, 340.0, 108.0, 5100.0, 4.4),
    "unquantized_lora": _DryRunProfile(2, 210.0, 410.0, 85.0, None, 0.08),
}


@dataclass(frozen=True)
class BenchmarkVariantTarget:
    """Configuration for one benchmarked model variant."""

    variant: str
    endpoint_url: str | None = None
    model: str | None = None
    base_model: str | None = None
    method: str | None = None
    quantization: str | None = None
    serving_target: str | None = None
    model_id: str | None = None
    artifact_uri: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    api_key: str | None = None
    vram_mb: float | None = None
    disk_gb: float | None = None
    extra_body: Mapping[str, Any] | None = None


def resolve_variant_spec(variant_name: str) -> VariantSpec:
    """Resolve a canonical variant spec (accepting gguf_q4_k_m alias)."""
    key = variant_name.strip()
    if key == "gguf_q4_k_m":
        base = VARIANT_SPECS["gguf_dynamic_2_0"]
        return VariantSpec(
            variant="gguf_q4_k_m",
            label="GGUF Q4_K_M",
            quantization="gguf_q4_k_m",
            serving_target=base.serving_target,
            default_base_model=base.default_base_model,
            default_method=base.default_method,
            artifact_format=base.artifact_format,
            notes=base.notes,
        )
    if key not in VARIANT_SPECS:
        supported = ", ".join(DOCUMENTED_VARIANTS)
        raise ValueError(f"Unsupported variant {variant_name!r}; expected one of: {supported}")
    return VARIANT_SPECS[key]


def build_llama_quantize_command(
    input_f16_gguf: str | Path,
    output_gguf: str | Path,
    *,
    quant_type: str = "Q4_K_M",
    binary: str = "llama-quantize",
    imatrix_path: str | Path | None = None,
) -> list[str]:
    """Build a ``llama-quantize`` CLI command for Unsloth Dynamic 2.0 GGUF / Q4_K_M."""
    cmd = [binary]
    if imatrix_path is not None and str(imatrix_path).strip():
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend([str(input_f16_gguf), str(output_gguf), quant_type])
    return cmd


def _require_pos_int(value: Any, name: str, *, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")
    return value


def build_llama_server_command(
    model_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 4096,
    n_gpu_layers: int = 99,
    flash_attn: bool = True,
    cache_type_k: str | None = "q8_0",
    cache_type_v: str | None = "q8_0",
    n_cpu_moe: int | None = None,
    threads: int | None = None,
    batch_size: int | None = None,
    ubatch_size: int | None = None,
    parallel: int | None = None,
    mmap: bool | None = None,
    binary: str = "llama-server",
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a ``llama-server`` OpenAI-compatible serving command for GGUF variants."""
    cmd = [
        binary,
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-ngl",
        str(n_gpu_layers),
    ]
    if flash_attn:
        cmd.extend(["-fa", "on"])
    if cache_type_k is not None and str(cache_type_k).strip():
        cmd.extend(["-ctk", str(cache_type_k).strip()])
    if cache_type_v is not None and str(cache_type_v).strip():
        cmd.extend(["-ctv", str(cache_type_v).strip()])
    if n_cpu_moe is not None:
        cmd.extend(["--n-cpu-moe", str(_require_pos_int(n_cpu_moe, "n_cpu_moe", min_val=0))])
    if threads is not None:
        cmd.extend(["-t", str(_require_pos_int(threads, "threads"))])
    if batch_size is not None:
        cmd.extend(["-b", str(_require_pos_int(batch_size, "batch_size"))])
    if ubatch_size is not None:
        cmd.extend(["-ub", str(_require_pos_int(ubatch_size, "ubatch_size"))])
    if parallel is not None:
        cmd.extend(["-np", str(_require_pos_int(parallel, "parallel"))])
    if mmap is not None:
        if not isinstance(mmap, bool):
            raise ValueError(f"mmap must be a boolean or None, got {mmap!r}")
        cmd.append("--mmap" if mmap else "--no-mmap")
    cmd.extend(str(arg) for arg in extra_args)
    return cmd


def _build_chat_completions_url(endpoint_url: str) -> str:
    trimmed = endpoint_url.strip().rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1") or trimmed.endswith("/v1beta/openai"):
        return f"{trimmed}/chat/completions"
    return f"{trimmed}/v1/chat/completions"


def _sanitize_schema_name(row_id: str) -> str:
    cleaned = _SCHEMA_NAME_RE.sub("_", row_id.strip())
    return (cleaned or "eval_schema")[:64]


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile (matching `gw-cli eval`)."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(len(sorted_values) * pct)
    idx = min(max(rank - 1, 0), len(sorted_values) - 1)
    return float(sorted_values[idx])


def _extract_completion_tokens(resp_json: Mapping[str, Any]) -> int:
    usage = resp_json.get("usage")
    if isinstance(usage, Mapping):
        comp = usage.get("completion_tokens")
        if isinstance(comp, int) and not isinstance(comp, bool) and comp >= 0:
            return comp
    timings = resp_json.get("timings")
    if isinstance(timings, Mapping):
        pred_n = timings.get("predicted_n")
        if isinstance(pred_n, int) and not isinstance(pred_n, bool) and pred_n >= 0:
            return pred_n
    choices = resp_json.get("choices")
    if isinstance(choices, list) and choices:
        serialized = json.dumps(choices[0], ensure_ascii=False)
        return max(1, len(serialized) // 4)
    return 0


def _build_eval_payload(
    row: Mapping[str, Any],
    model: str,
    extra_body: Mapping[str, Any] | None = None,
    *,
    stream: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    checked_max_tokens = _require_pos_int(max_tokens, "max_tokens")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(m) for m in row.get("messages", [])],
        "temperature": 0.0,
        "max_tokens": checked_max_tokens,
        "stream": bool(stream),
    }
    json_schema = row.get("json_schema")
    if isinstance(json_schema, Mapping):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": _sanitize_schema_name(str(row.get("id") or "eval_schema")),
                "strict": True,
                "schema": dict(json_schema),
            },
        }
    tools = row.get("tools")
    if isinstance(tools, list) and tools:
        payload["tools"] = [dict(t) for t in tools]
    if extra_body is not None:
        validated_extra = _validate_extra_body(extra_body, source="extra_body")
        if validated_extra:
            for key, value in validated_extra.items():
                payload[key] = value
    return payload


def eval_variant_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any] | Mapping[str, Any],
    *,
    latencies_ms: Sequence[float] = (),
    tpot_ms_values: Sequence[float] = (),
    p50_ttft_ms: float | None = None,
    p95_ttft_ms: float | None = None,
    p50_tpot_ms: float | None = None,
    p95_tpot_ms: float | None = None,
    tokens_per_sec: float = 0.0,
    vram_mb: float | None = None,
    disk_gb: float | None = None,
) -> dict[str, Any]:
    """Score pre-collected predictions against eval rows and summarize latency/throughput."""
    if not rows:
        raise ValueError("rows must not be empty")
    sorted_lat = sorted(_require_finite_float(v, "latencies_ms", min_val=0.0) for v in latencies_ms)
    sorted_tpot = sorted(_require_finite_float(v, "tpot_ms_values", min_val=0.0) for v in tpot_ms_values)
    validated_tps = _require_finite_float(tokens_per_sec, "tokens_per_sec", min_val=0.0)
    validated_p50 = (
        _require_finite_float(p50_ttft_ms, "p50_ttft_ms", min_val=0.0)
        if p50_ttft_ms is not None
        else _percentile(sorted_lat, 0.50)
    )
    validated_p95 = (
        _require_finite_float(p95_ttft_ms, "p95_ttft_ms", min_val=0.0)
        if p95_ttft_ms is not None
        else _percentile(sorted_lat, 0.95)
    )
    validated_p50_tpot = (
        _require_finite_float(p50_tpot_ms, "p50_tpot_ms", min_val=0.0)
        if p50_tpot_ms is not None
        else _percentile(sorted_tpot, 0.50)
    )
    validated_p95_tpot = (
        _require_finite_float(p95_tpot_ms, "p95_tpot_ms", min_val=0.0)
        if p95_tpot_ms is not None
        else _percentile(sorted_tpot, 0.95)
    )
    validated_vram = None if vram_mb is None else _require_finite_float(vram_mb, "vram_mb", min_val=0.0)
    validated_disk = None if disk_gb is None else _require_finite_float(disk_gb, "disk_gb", min_val=0.0)

    scores = evaluate_predictions(rows, predictions)
    return {
        **scores,
        "p50_ttft_ms": round(validated_p50, 2),
        "p95_ttft_ms": round(validated_p95, 2),
        "p50_tpot_ms": round(validated_p50_tpot, 2),
        "p95_tpot_ms": round(validated_p95_tpot, 2),
        "tokens_per_sec": round(validated_tps, 2),
        "vram_mb": None if validated_vram is None else round(validated_vram, 1),
        "disk_gb": None if validated_disk is None else round(validated_disk, 2),
    }


def _collect_sse_completion(
    client: PooledHttpClient,
    endpoint: str,
    payload: Mapping[str, Any],
    *,
    api_key: str | None,
    timeout_s: float,
) -> tuple[dict[str, Any], float, float | None, float, int]:
    """Stream SSE chat completion chunks and measure true TTFT, decode duration, and tokens."""
    started = time.perf_counter()
    first_token_at: float | None = None
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    usage_obj: dict[str, Any] | None = None
    timings_obj: dict[str, Any] | None = None
    token_chunks = 0

    for raw_line in client.post_sse_lines(
        endpoint,
        payload,
        api_key=api_key,
        timeout_s=timeout_s,
    ):
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        chunk = json.loads(data_str)
        if not isinstance(chunk, Mapping):
            continue

        if isinstance(chunk.get("usage"), Mapping):
            usage_obj = dict(chunk["usage"])
        if isinstance(chunk.get("timings"), Mapping):
            timings_obj = dict(chunk["timings"])

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            continue
        delta = first_choice.get("delta")
        if not isinstance(delta, Mapping):
            delta = first_choice.get("message") if isinstance(first_choice.get("message"), Mapping) else None
        if not isinstance(delta, Mapping):
            continue

        saw_token_delta = False
        delta_content = delta.get("content")
        if isinstance(delta_content, str) and delta_content:
            content_parts.append(delta_content)
            saw_token_delta = True
        delta_reasoning = delta.get("reasoning_content")
        if isinstance(delta_reasoning, str) and delta_reasoning:
            saw_token_delta = True

        delta_tcs = delta.get("tool_calls")
        if isinstance(delta_tcs, list) and delta_tcs:
            saw_token_delta = True
            for pos, tc in enumerate(delta_tcs):
                if not isinstance(tc, Mapping):
                    continue
                tc_idx = tc.get("index")
                idx = tc_idx if isinstance(tc_idx, int) and not isinstance(tc_idx, bool) else pos
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if isinstance(tc.get("id"), str) and tc["id"]:
                    entry["id"] = tc["id"]
                if isinstance(tc.get("type"), str) and tc["type"]:
                    entry["type"] = tc["type"]
                fn = tc.get("function")
                if isinstance(fn, Mapping):
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        entry["function"]["name"] = fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        entry["function"]["arguments"] += fn["arguments"]

        if saw_token_delta:
            token_chunks += 1
            if first_token_at is None:
                first_token_at = time.perf_counter()

    ended = time.perf_counter()
    if first_token_at is None:
        first_token_at = ended

    message: dict[str, Any] = {"role": "assistant"}
    if content_parts:
        message["content"] = "".join(content_parts)
    elif not tool_calls_by_idx:
        message["content"] = ""
    if tool_calls_by_idx:
        message["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]

    resp_obj: dict[str, Any] = {"choices": [{"index": 0, "message": message}]}
    if usage_obj is not None:
        resp_obj["usage"] = usage_obj
    if timings_obj is not None:
        resp_obj["timings"] = timings_obj

    ttft_ms = max(0.0, (first_token_at - started) * 1000.0)
    decode_ms = max(0.0, (ended - first_token_at) * 1000.0)
    elapsed_ms = max(0.0, (ended - started) * 1000.0)

    has_explicit_usage = (
        isinstance(usage_obj, Mapping)
        and isinstance(usage_obj.get("completion_tokens"), int)
        and not isinstance(usage_obj.get("completion_tokens"), bool)
    ) or (
        isinstance(timings_obj, Mapping)
        and isinstance(timings_obj.get("predicted_n"), int)
        and not isinstance(timings_obj.get("predicted_n"), bool)
    )
    comp_tokens = (
        _extract_completion_tokens(resp_obj)
        if has_explicit_usage
        else (token_chunks if token_chunks > 0 else _extract_completion_tokens(resp_obj))
    )

    tpot_ms: float | None = None
    if comp_tokens > 1 and decode_ms > 0.0:
        tpot_ms = decode_ms / (comp_tokens - 1)

    gen_ms = decode_ms if (comp_tokens > 1 and decode_ms > 0.0) else elapsed_ms
    if isinstance(timings_obj, Mapping):
        raw_pred_ms = timings_obj.get("predicted_ms")
        if (
            not isinstance(raw_pred_ms, bool)
            and isinstance(raw_pred_ms, (int, float))
            and math.isfinite(float(raw_pred_ms))
            and float(raw_pred_ms) > 0.0
        ):
            gen_ms = float(raw_pred_ms)
    return resp_obj, ttft_ms, tpot_ms, gen_ms, comp_tokens


def eval_variant_http(
    rows: Sequence[Mapping[str, Any]],
    endpoint_url: str,
    *,
    model: str,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    extra_body: Mapping[str, Any] | None = None,
    vram_mb: float | None = None,
    disk_gb: float | None = None,
    stream: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Evaluate a variant via live/local OpenAI-compatible HTTP `/chat/completions`."""
    if not rows:
        raise ValueError("rows must not be empty")

    endpoint = validate_http_post_url(
        _build_chat_completions_url(endpoint_url),
        allow_loopback_http=True,
    )
    checked_timeout = _require_finite_float(timeout_s, "timeout_s", min_val=0.0)
    if checked_timeout <= 0.0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
    checked_max_tokens = _require_pos_int(max_tokens, "max_tokens")
    checked_concurrency = _require_pos_int(concurrency, "concurrency")
    validated_extra = _validate_extra_body(extra_body, source="extra_body")

    def _run_one(
        client: PooledHttpClient,
        row: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, float, float | None, float, int, bool]:
        payload = _build_eval_payload(
            row,
            model,
            extra_body=validated_extra,
            stream=stream,
            max_tokens=checked_max_tokens,
        )
        if stream:
            started = time.perf_counter()
            try:
                resp_obj, ttft_ms, tpot_ms, gen_ms, comp_tokens = _collect_sse_completion(
                    client,
                    endpoint,
                    payload,
                    api_key=api_key,
                    timeout_s=checked_timeout,
                )
                return resp_obj, ttft_ms, tpot_ms, gen_ms, comp_tokens, False
            except (RuntimeError, OSError, ValueError, json.JSONDecodeError):
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return None, elapsed_ms, None, 0.0, 0, True

        started = time.perf_counter()
        resp_obj: dict[str, Any] | None = None
        had_err = False
        try:
            resp_obj = client.post_json(
                endpoint,
                payload,
                api_key=api_key,
                timeout_s=checked_timeout,
            )
        except (RuntimeError, OSError, ValueError, json.JSONDecodeError):
            had_err = True

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        comp_tokens = 0
        gen_ms = 0.0
        if resp_obj is not None:
            comp_tokens = _extract_completion_tokens(resp_obj)
            timings = resp_obj.get("timings")
            raw_pred_ms = timings.get("predicted_ms") if isinstance(timings, Mapping) else None
            if (
                not isinstance(raw_pred_ms, bool)
                and isinstance(raw_pred_ms, (int, float))
                and math.isfinite(float(raw_pred_ms))
                and float(raw_pred_ms) > 0.0
            ):
                gen_ms = float(raw_pred_ms)
            else:
                gen_ms = elapsed_ms
        return resp_obj, elapsed_ms, None, gen_ms, comp_tokens, had_err

    predictions: list[Any] = [None] * len(rows)
    latencies_ms: list[float] = [0.0] * len(rows)
    tpot_values_ms: list[float] = []
    total_tokens = 0
    total_decode_tokens = 0
    total_gen_ms = 0.0
    http_errors = 0

    with PooledHttpClient(
        timeout_s=checked_timeout,
        max_connections=max(16, checked_concurrency * 2),
        max_keepalive_connections=max(8, checked_concurrency),
    ) as client:
        if checked_concurrency == 1:
            results = [_run_one(client, row) for row in rows]
        else:
            results = [None] * len(rows)  # type: ignore[list-item]
            with concurrent.futures.ThreadPoolExecutor(max_workers=checked_concurrency) as pool:
                future_map = {
                    pool.submit(_run_one, client, row): idx for idx, row in enumerate(rows)
                }
                for fut in concurrent.futures.as_completed(future_map):
                    idx = future_map[fut]
                    results[idx] = fut.result()

    for idx, (resp_obj, ttft_ms, tpot_ms, gen_ms, comp_tokens, had_err) in enumerate(results):
        predictions[idx] = resp_obj
        latencies_ms[idx] = ttft_ms
        if had_err:
            http_errors += 1
        if tpot_ms is not None:
            tpot_values_ms.append(tpot_ms)
        if resp_obj is not None:
            total_tokens += comp_tokens
            if stream and comp_tokens > 1 and tpot_ms is not None:
                total_decode_tokens += comp_tokens - 1
            total_gen_ms += gen_ms

    tok_numerator = total_decode_tokens if (stream and total_decode_tokens > 0) else total_tokens
    tok_per_sec = (tok_numerator / (total_gen_ms / 1000.0)) if total_gen_ms > 0 and tok_numerator > 0 else 0.0
    metrics = eval_variant_predictions(
        rows,
        predictions,
        latencies_ms=latencies_ms,
        tpot_ms_values=tpot_values_ms,
        tokens_per_sec=tok_per_sec,
        vram_mb=vram_mb,
        disk_gb=disk_gb,
    )
    metrics["http_errors"] = http_errors
    return metrics


def _build_dry_run_prediction(row: Mapping[str, Any], *, perturb: bool) -> dict[str, Any]:
    task_type = str(row.get("task_type") or "json_extract")
    should_abstain = bool(row.get("should_abstain", False))

    if task_type == "tool_call":
        if should_abstain:
            return {"content": "Cannot call tool without required parameters.", "tool_calls": []}
        expected_tc = row.get("expected_tool_call") or {}
        return {
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": expected_tc.get("name", ""),
                        "arguments": json.dumps(expected_tc.get("arguments") or {}, ensure_ascii=False),
                    },
                }
            ]
        }

    expected_json = dict(row.get("expected_json") or {})
    if perturb and not should_abstain:
        for key, value in list(expected_json.items()):
            if isinstance(value, str):
                expected_json[key] = f"{value}_dryrun"
                break
            if isinstance(value, int) and not isinstance(value, bool):
                expected_json[key] = value + 1
                break
    return {"content": json.dumps(expected_json, ensure_ascii=False)}


def _eval_variant_dry_run(
    rows: Sequence[Mapping[str, Any]],
    target: BenchmarkVariantTarget,
) -> dict[str, Any]:
    profile = _DRY_RUN_PROFILES.get(
        target.variant,
        _DryRunProfile(1, 200.0, 380.0, 90.0, None, None),
    )
    # Keep dry-run perturbations safely inside the 2% F1 gate even if --limit is small.
    max_perturb = profile.perturb_count if len(rows) >= 20 else 0
    perturbed_so_far = 0
    predictions: list[dict[str, Any]] = []

    for row in rows:
        can_perturb = (
            row.get("task_type") == "json_extract"
            and not row.get("should_abstain", False)
            and perturbed_so_far < max_perturb
        )
        if can_perturb:
            perturbed_so_far += 1
        predictions.append(_build_dry_run_prediction(row, perturb=can_perturb))

    return eval_variant_predictions(
        rows,
        predictions,
        p50_ttft_ms=profile.p50_ttft_ms,
        p95_ttft_ms=profile.p95_ttft_ms,
        tokens_per_sec=profile.tokens_per_sec,
        vram_mb=target.vram_mb if target.vram_mb is not None else profile.vram_mb,
        disk_gb=target.disk_gb if target.disk_gb is not None else profile.disk_gb,
    )


def _require_non_neg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def evaluate_quantization_gate(
    *,
    variant: str,
    quantization: str,
    schema_pass_rate: float,
    delta_f1_vs_fp16: float | None,
    errors: int = 0,
    http_errors: int = 0,
) -> tuple[bool, list[str]]:
    """Enforce docs/06 §3 hard regression gate across all variants (and delta F1 for non-FP16)."""
    checked_schema = _require_finite_float(
        schema_pass_rate,
        "schema_pass_rate",
        min_val=0.0,
        max_val=1.0,
    )
    checked_errors = _require_non_neg_int(errors, "errors")
    checked_http_errors = _require_non_neg_int(http_errors, "http_errors")
    checked_delta: float | None = None
    if delta_f1_vs_fp16 is not None:
        checked_delta = _require_finite_float(
            delta_f1_vs_fp16,
            "delta_f1_vs_fp16",
            min_val=-1.0,
            max_val=1.0,
        )

    reasons: list[str] = []
    if checked_schema + 1e-12 < MIN_SCHEMA_PASS_RATE:
        reasons.append(
            f"schema_pass_rate ({checked_schema:.4f}) < {MIN_SCHEMA_PASS_RATE:.2f}"
        )
    if checked_errors > 0:
        reasons.append(f"errors ({checked_errors}) must be 0")
    if checked_http_errors > 0:
        reasons.append(f"http_errors ({checked_http_errors}) must be 0")

    is_fp16_baseline = variant == "fp16" and quantization == "fp16"
    if not is_fp16_baseline:
        if checked_delta is None:
            reasons.append("missing FP16 reference field_f1 to compute delta_f1_vs_fp16")
        elif checked_delta > MAX_QUANTIZATION_F1_DROP + 1e-12:
            delta_fmt = (
                f"{checked_delta:.4f}"
                if abs(checked_delta - round(checked_delta, 4)) < 1e-9
                else f"{checked_delta:.5f}"
            )
            reasons.append(
                f"delta_f1_vs_fp16 ({delta_fmt}) > {MAX_QUANTIZATION_F1_DROP:.2f}"
            )
    return len(reasons) == 0, reasons


def _sanitize_model_id(base_model: str, variant: str, explicit_id: str | None) -> str:
    if explicit_id is not None:
        cleaned = explicit_id.strip()
        if not MODEL_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid model id {explicit_id!r}: must match {MODEL_ID_RE.pattern}"
            )
        return cleaned

    raw_slug = base_model.split("/")[-1].lower()
    safe_base = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_slug).strip("-._") or "student"
    candidate = f"mv-{safe_base}-{variant}"
    return candidate[:128]


def _resolve_artifact_sha256(
    artifact_path: str | None,
    artifact_uri: str,
    fallback_seed: str,
) -> str:
    if artifact_path is not None:
        cleaned = str(artifact_path).strip()
        if not cleaned:
            raise ValueError("artifact_path must not be empty when provided")
        path = Path(cleaned)
        if not path.is_file():
            raise FileNotFoundError(f"Artifact file does not exist: {path}")
        return sha256_file(path)
    return sha256_text(f"{artifact_uri}:{fallback_seed}")


def build_model_version_payload(
    *,
    model_id: str,
    base_model: str,
    method: str,
    quantization: str,
    serving_target: str,
    artifact_uri: str,
    artifact_sha256: str,
    eval_dataset_sha256: str,
    schema_pass_rate: float,
    field_f1: float,
    abstention_accuracy: float,
    p95_ttft_ms: float | int,
    teacher_field_f1: float | None,
    status: str = "candidate",
) -> dict[str, Any]:
    """Build and validate a `POST /admin/models` registration payload."""
    clean_id = model_id.strip()
    if not MODEL_ID_RE.fullmatch(clean_id):
        raise ValueError(f"Invalid model_versions id {model_id!r}")
    clean_base = base_model.strip()
    if not clean_base:
        raise ValueError("base_model must be non-empty")
    if method not in VALID_MODEL_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {sorted(VALID_MODEL_METHODS)}")
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"Unsupported quantization {quantization!r}; expected one of {sorted(VALID_QUANTIZATIONS)}"
        )
    if serving_target not in VALID_SERVING_TARGETS:
        raise ValueError(
            f"Unsupported serving_target {serving_target!r}; expected one of {sorted(VALID_SERVING_TARGETS)}"
        )
    if status not in VALID_MODEL_STATUSES:
        raise ValueError(f"Unsupported status {status!r}")

    clean_uri = artifact_uri.strip()
    if not clean_uri:
        raise ValueError("artifact_uri must be non-empty")
    clean_art_sha = artifact_sha256.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(clean_art_sha):
        raise ValueError("artifact_sha256 must be a 64-char hex SHA-256 digest")
    clean_eval_sha = eval_dataset_sha256.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(clean_eval_sha):
        raise ValueError("eval_dataset_sha256 must be a 64-char hex SHA-256 digest")

    checked_schema = _require_finite_float(schema_pass_rate, "schema_pass_rate", min_val=0.0, max_val=1.0)
    checked_f1 = _require_finite_float(field_f1, "field_f1", min_val=0.0, max_val=1.0)
    checked_abstain = _require_finite_float(abstention_accuracy, "abstention_accuracy", min_val=0.0, max_val=1.0)
    checked_p95 = _require_finite_float(p95_ttft_ms, "p95_ttft_ms", min_val=0.0)
    checked_teacher_f1 = (
        None
        if teacher_field_f1 is None
        else _require_finite_float(teacher_field_f1, "teacher_field_f1", min_val=0.0, max_val=1.0)
    )

    p95_int = int(round(checked_p95))
    return {
        "id": clean_id,
        "base_model": clean_base,
        "method": method,
        "quantization": quantization,
        "serving_target": serving_target,
        "artifact_uri": clean_uri,
        "artifact_sha256": clean_art_sha,
        "eval_dataset_sha256": clean_eval_sha,
        "schema_pass_rate": round(checked_schema, 4),
        "field_f1": round(checked_f1, 4),
        "abstention_accuracy": round(checked_abstain, 4),
        "p95_ttft_ms": p95_int,
        "teacher_field_f1": None if checked_teacher_f1 is None else round(checked_teacher_f1, 4),
        "status": status,
    }


def format_markdown_table(variant_results: Sequence[Mapping[str, Any]]) -> str:
    """Format the Quantization Lab comparison matrix as a GitHub Markdown table."""
    lines = [
        "| Variant | Quantization | Target | Schema Pass % | Field F1 | Delta F1 vs FP16 | Abstain Acc | P95 TTFT ms | tok/s | Gate |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in variant_results:
        delta = item.get("delta_f1_vs_fp16")
        delta_str = "n/a" if delta is None else f"{float(delta):.4f}"
        p95_str = str(int(round(float(item.get("p95_ttft_ms", 0.0)))))
        tps_str = f"{float(item.get('tokens_per_sec', 0.0)):.1f}"
        gate_str = "PASS" if item.get("gate_passed") else "FAIL"
        lines.append(
            "| {variant} | {quant} | {target} | {schema_pct:.1f}% | {f1:.4f} | {delta} | {abstain:.1f}% | {p95} | {tps} | {gate} |".format(
                variant=item["variant"],
                quant=item["quantization"],
                target=item["serving_target"],
                schema_pct=float(item["schema_pass_rate"]) * 100.0,
                f1=float(item["field_f1"]),
                delta=delta_str,
                abstain=float(item["abstention_accuracy"]) * 100.0,
                p95=p95_str,
                tps=tps_str,
                gate=gate_str,
            )
        )
    return "\n".join(lines)


def _load_teacher_field_f1(
    baseline_path: Path | str | None,
    override: float | None,
) -> float | None:
    if override is not None:
        return _require_finite_float(override, "teacher_field_f1", min_val=0.0, max_val=1.0)
    if baseline_path is None:
        return None
    path = Path(baseline_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping) and data.get("teacher_field_f1") is not None:
        return _require_finite_float(data["teacher_field_f1"], "teacher_field_f1", min_val=0.0, max_val=1.0)
    return None


def _build_default_targets(variants: Sequence[str] | None = None) -> list[BenchmarkVariantTarget]:
    selected = list(variants) if variants else list(DOCUMENTED_VARIANTS)
    return [BenchmarkVariantTarget(variant=v) for v in selected]


def _variant_commands(spec: VariantSpec, target: BenchmarkVariantTarget) -> dict[str, list[str]]:
    if spec.quantization == "nvfp4":
        model_id = target.artifact_path or target.model or spec.default_base_model
        return {
            "nvfp4_quantize": [
                "python3",
                "-m",
                "modelopt.torch.quantization",
                "--model",
                spec.default_base_model,
                "--qformat",
                "nvfp4",
                "--output-dir",
                f"training/artifacts/{spec.variant}",
            ],
            "nvfp4_sm120_serve": [
                "env",
                "TORCH_CUDA_ARCH_LIST=12.0",
                "vllm",
                "serve",
                model_id,
                "--quantization",
                "modelopt_fp4",
                "--kv-cache-dtype",
                "fp8",
                "--gpu-memory-utilization",
                "0.85",
                "--max-model-len",
                "4096",
                "--block-size",
                "32",
                "--language-model-only",
                "--enable-prefix-caching",
                "--mamba-cache-mode",
                "align",
                "--structured-outputs-config.backend",
                "xgrammar",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
            ],
        }
    if spec.quantization not in {"gguf_dynamic_2_0", "gguf_q4_k_m"}:
        return {}
    gguf_file = target.artifact_path or f"training/artifacts/{spec.variant}.gguf"
    quant_type = "UD-Q4_K_XL" if spec.quantization == "gguf_dynamic_2_0" else "Q4_K_M"
    return {
        "llama_quantize": build_llama_quantize_command(
            "training/artifacts/student-f16.gguf",
            gguf_file,
            quant_type=quant_type,
        ),
        "llama_server": build_llama_server_command(gguf_file),
    }


def run_quantization_benchmark(
    *,
    held_out_path: Path | str = "eval/held_out.jsonl",
    targets: Sequence[BenchmarkVariantTarget] | None = None,
    baseline_path: Path | str | None = "eval/baseline.json",
    teacher_field_f1: float | None = None,
    fp16_field_f1_override: float | None = None,
    limit: int | None = None,
    timeout_s: float = 60.0,
    dry_run: bool = False,
    stream: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Run the Quantization Lab benchmark matrix and enforce the regression gate."""
    checked_max_tokens = _require_pos_int(max_tokens, "max_tokens")
    checked_concurrency = _require_pos_int(concurrency, "concurrency")
    held_out = Path(held_out_path)
    rows = load_jsonl(held_out)
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"{held_out} has 0 evaluation rows")

    eval_dataset_sha256 = sha256_file(held_out)
    resolved_teacher_f1 = _load_teacher_field_f1(baseline_path, teacher_field_f1)
    effective_targets = list(targets) if targets is not None else _build_default_targets()
    if not effective_targets:
        raise ValueError("At least one benchmark target must be provided")

    raw_results: list[tuple[VariantSpec, BenchmarkVariantTarget, dict[str, Any]]] = []
    for target in effective_targets:
        spec = resolve_variant_spec(target.variant)
        endpoint = (target.endpoint_url or "").strip()
        if dry_run or not endpoint:
            if not dry_run and not endpoint:
                raise ValueError(
                    f"Variant {target.variant!r} requires non-empty endpoint_url unless --dry-run is enabled"
                )
            metrics = _eval_variant_dry_run(rows, target)
        else:
            metrics = eval_variant_http(
                rows,
                endpoint,
                model=target.model or spec.default_base_model,
                api_key=target.api_key,
                timeout_s=timeout_s,
                extra_body=target.extra_body,
                vram_mb=target.vram_mb,
                disk_gb=target.disk_gb,
                stream=stream,
                max_tokens=checked_max_tokens,
                concurrency=checked_concurrency,
            )
        raw_results.append((spec, target, metrics))

    fp16_f1: float | None = (
        None
        if fp16_field_f1_override is None
        else _require_finite_float(fp16_field_f1_override, "fp16_field_f1_override", min_val=0.0, max_val=1.0)
    )
    for spec, target, metrics in raw_results:
        effective_quant = target.quantization or spec.quantization
        if spec.variant == "fp16" and effective_quant == "fp16":
            fp16_schema = float(metrics["schema_pass_rate"])
            fp16_errs = int(metrics.get("errors", 0))
            fp16_http_errs = int(metrics.get("http_errors", 0))
            if (
                fp16_schema + 1e-12 >= MIN_SCHEMA_PASS_RATE
                and fp16_errs == 0
                and fp16_http_errs == 0
            ):
                fp16_f1 = _require_finite_float(
                    metrics["field_f1"], "fp16 field_f1", min_val=0.0, max_val=1.0
                )
                break

    variant_reports: list[dict[str, Any]] = []
    model_versions: list[dict[str, Any]] = []
    failed_variants: list[str] = []

    for spec, target, metrics in raw_results:
        quantization = target.quantization or spec.quantization
        serving_target = target.serving_target or spec.serving_target
        base_model = target.base_model or spec.default_base_model
        method = target.method or spec.default_method

        field_f1 = float(metrics["field_f1"])
        schema_pass_rate = float(metrics["schema_pass_rate"])
        err_count = int(metrics.get("errors", 0))
        http_err_count = int(metrics.get("http_errors", 0))
        if spec.variant == "fp16" and quantization == "fp16":
            raw_delta_f1: float | None = 0.0
            delta_f1: float | None = 0.0
        elif fp16_f1 is not None:
            raw_delta_f1 = fp16_f1 - field_f1
            delta_f1 = round(raw_delta_f1, 4)
        else:
            raw_delta_f1 = None
            delta_f1 = None

        gate_ok, gate_reasons = evaluate_quantization_gate(
            variant=spec.variant,
            quantization=quantization,
            schema_pass_rate=schema_pass_rate,
            delta_f1_vs_fp16=raw_delta_f1,
            errors=err_count,
            http_errors=http_err_count,
        )
        if not gate_ok:
            failed_variants.append(spec.variant)

        model_id = _sanitize_model_id(base_model, spec.variant, target.model_id)
        artifact_uri = target.artifact_uri or f"r2://models/{model_id}"
        artifact_sha256 = target.artifact_sha256 or _resolve_artifact_sha256(
            target.artifact_path,
            artifact_uri,
            f"{spec.variant}:{eval_dataset_sha256}",
        )

        payload = build_model_version_payload(
            model_id=model_id,
            base_model=base_model,
            method=method,
            quantization=quantization,
            serving_target=serving_target,
            artifact_uri=artifact_uri,
            artifact_sha256=artifact_sha256,
            eval_dataset_sha256=eval_dataset_sha256,
            schema_pass_rate=schema_pass_rate,
            field_f1=field_f1,
            abstention_accuracy=float(metrics["abstention_accuracy"]),
            p95_ttft_ms=metrics["p95_ttft_ms"],
            teacher_field_f1=resolved_teacher_f1,
            status="candidate",
        )
        model_versions.append(payload)

        entry: dict[str, Any] = {
            "variant": spec.variant,
            "label": spec.label,
            "base_model": base_model,
            "method": method,
            "quantization": quantization,
            "serving_target": serving_target,
            "sample_count": metrics["sample_count"],
            "schema_pass_rate": schema_pass_rate,
            "field_f1": field_f1,
            "delta_f1_vs_fp16": delta_f1,
            "abstention_accuracy": float(metrics["abstention_accuracy"]),
            "tool_accuracy": float(metrics["tool_accuracy"]),
            "p50_ttft_ms": float(metrics["p50_ttft_ms"]),
            "p95_ttft_ms": float(metrics["p95_ttft_ms"]),
            "p50_tpot_ms": float(metrics.get("p50_tpot_ms", 0.0)),
            "p95_tpot_ms": float(metrics.get("p95_tpot_ms", 0.0)),
            "tokens_per_sec": float(metrics["tokens_per_sec"]),
            "errors": int(metrics["errors"]),
            "http_errors": int(metrics.get("http_errors", 0)),
            "vram_mb": metrics["vram_mb"],
            "disk_gb": metrics["disk_gb"],
            "gate_passed": gate_ok,
            "gate_reasons": gate_reasons,
            "notes": spec.notes,
        }
        cmds = _variant_commands(spec, target)
        if cmds:
            entry["commands"] = cmds
        variant_reports.append(entry)

    markdown_table = format_markdown_table(variant_reports)
    return {
        "dry_run": dry_run,
        "eval_dataset": str(held_out),
        "eval_dataset_sha256": eval_dataset_sha256,
        "sample_count": len(rows),
        "teacher_field_f1": resolved_teacher_f1,
        "fp16_field_f1": fp16_f1,
        "max_delta_f1": MAX_QUANTIZATION_F1_DROP,
        "min_schema_pass_rate": MIN_SCHEMA_PASS_RATE,
        "gate_passed": len(failed_variants) == 0,
        "failed_variants": failed_variants,
        "variants": variant_reports,
        "model_versions": model_versions,
        "markdown_table": markdown_table,
    }


def _load_targets_from_json(path: Path | str) -> list[BenchmarkVariantTarget]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        items = raw.get("targets")
        if not isinstance(items, list):
            items = [
                {"variant": k, **v} if isinstance(v, Mapping) else {"variant": k}
                for k, v in raw.items()
            ]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Targets file {path} must contain a JSON array or object")

    targets: list[BenchmarkVariantTarget] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Each target entry in {path} must be a JSON object")
        validated_extra = _validate_extra_body(
            item.get("extra_body"),
            source=f"{path} target[{idx}].extra_body",
        )
        targets.append(
            BenchmarkVariantTarget(
                variant=str(item["variant"]),
                endpoint_url=item.get("endpoint_url") or item.get("url"),
                model=item.get("model"),
                base_model=item.get("base_model"),
                method=item.get("method"),
                quantization=item.get("quantization"),
                serving_target=item.get("serving_target"),
                model_id=item.get("model_id") or item.get("id"),
                artifact_uri=item.get("artifact_uri"),
                artifact_path=item.get("artifact_path"),
                artifact_sha256=item.get("artifact_sha256"),
                api_key=item.get("api_key"),
                vram_mb=item.get("vram_mb"),
                disk_gb=item.get("disk_gb"),
                extra_body=validated_extra,
            )
        )
    return targets


def _parse_variant_list(raw: str | None) -> list[str] | None:
    if not raw or not raw.strip():
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_extra_body_json(raw: str | None) -> dict[str, Any] | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--extra-body-json must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--extra-body-json must decode to a JSON object")
    return _validate_extra_body(parsed, source="--extra-body-json")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantization Lab benchmark matrix & hard regression gate on eval/held_out.jsonl."
    )
    parser.add_argument("--held-out", default="eval/held_out.jsonl")
    parser.add_argument("--baseline", default="eval/baseline.json")
    parser.add_argument("--teacher-field-f1", type=float, default=None)
    parser.add_argument("--fp16-field-f1", type=float, default=None)
    parser.add_argument(
        "--variants",
        default=None,
        help=f"Comma-separated variants (default: {','.join(DOCUMENTED_VARIANTS)})",
    )
    parser.add_argument(
        "--targets-json",
        default=None,
        help="Path to JSON array/object mapping variants to live/local OpenAI endpoints",
    )
    parser.add_argument("--endpoint", default=None, help="Single OpenAI-compat endpoint URL")
    parser.add_argument("--model", default=None, help="Model name for --endpoint")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--extra-body-json",
        default=None,
        help='Optional JSON object merged into /chat/completions request bodies (e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\')',
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use SSE streaming to measure true TTFT and decode TPOT",
    )
    parser.add_argument(
        "--max_tokens",
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum completion tokens per eval request (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Bounded concurrent HTTP worker count (default: 1)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-markdown", default=None)
    parser.add_argument(
        "--format",
        choices=["both", "json", "markdown"],
        default="both",
    )
    parser.add_argument(
        "--no-fail-on-gate",
        action="store_true",
        help="Return exit code 0 even when a quantized variant fails the regression gate",
    )
    return parser


def _write_text_output(path: str | None, content: str) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content.rstrip() + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    variant_names = _parse_variant_list(args.variants)
    extra_body = _parse_extra_body_json(args.extra_body_json)

    targets: list[BenchmarkVariantTarget] | None = None
    if args.targets_json:
        targets = _load_targets_from_json(args.targets_json)
        if extra_body is not None:
            targets = [
                replace(t, extra_body={**extra_body, **(dict(t.extra_body) if t.extra_body else {})})
                for t in targets
            ]
    elif args.endpoint:
        selected = variant_names or ["fp16"]
        targets = [
            BenchmarkVariantTarget(
                variant=v,
                endpoint_url=args.endpoint,
                model=args.model,
                api_key=args.api_key,
                extra_body=extra_body,
            )
            for v in selected
        ]
    elif variant_names:
        targets = [BenchmarkVariantTarget(variant=v, extra_body=extra_body) for v in variant_names]

    report = run_quantization_benchmark(
        held_out_path=args.held_out,
        targets=targets,
        baseline_path=args.baseline,
        teacher_field_f1=args.teacher_field_f1,
        fp16_field_f1_override=args.fp16_field_f1,
        limit=args.limit,
        timeout_s=args.timeout_s,
        dry_run=args.dry_run,
        stream=args.stream,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
    )

    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    md_text = report["markdown_table"]

    _write_text_output(args.out_json, json_text)
    _write_text_output(args.out_markdown, md_text)

    if args.format == "markdown":
        print(md_text)
    elif args.format == "json":
        print(json_text)
    else:
        print(md_text)
        print()
        print(json_text)

    if not report["gate_passed"] and not args.no_fail_on_gate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
