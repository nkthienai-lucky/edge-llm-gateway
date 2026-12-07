"""Teacher data synthesis pipeline for SFT and DPO preference pairs.

Targets any OpenAI-compatible Teacher endpoint (default ``http://127.0.0.1:8080/v1``
such as ``llama-server b12611+`` running ``ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF``
IQ3_S or ``Qwen/Qwen3.6-35B-A3B``), validates outputs against JSON Schema / tool
schemas, constructs ``chosen``/``rejected`` DPO pairs from failed JSON or stripped
Vietnamese diacritic attempts vs repaired valid outputs, and filters out all
``eval/held_out.jsonl`` leakage before writing ``train_sft.jsonl`` and ``train_dpo.jsonl``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from gw_train._seed_bank import generate_bilingual_seeds
from gw_train.common import (
    DEFAULT_SIMILARITY_THRESHOLD,
    PooledHttpClient,
    extract_prompt_text,
    filter_training_leakage,
    load_jsonl,
    safe_http_post_json,
    validate_http_post_url,
    validate_json_against_schema,
    validate_json_against_schema_reason,
    write_jsonl,
)

DEFAULT_TEACHER_URL = "http://127.0.0.1:8080/v1"
DEFAULT_TEACHER_MODEL = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
ALT_TEACHER_MODEL = "Qwen/Qwen3.6-35B-A3B"

_VIETNAMESE_DIACRITIC_CHARS = frozenset(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

# Built-in offline fixtures with zero overlap with eval/held_out.jsonl.
OFFLINE_SYNTH_FIXTURES: tuple[dict[str, Any], ...] = (
    {
        "id": "synth-vn-json-01",
        "task_type": "json_extract",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Trích xuất thông tin có cấu trúc từ văn bản tiếng Việt đúng theo JSON Schema. "
                    "Nếu thiếu dữ liệu bắt buộc, đặt abstain=true và liệt kê missing_fields."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Hợp đồng vận chuyển VC-2026-812 tại Bắc Ninh: đơn vị giao nhận Sao Mai "
                    "nhận 15 kiện linh kiện điện tử nặng 340 kg, cước phí 4250000 VND, giao hỏa tốc."
                ),
            },
        ],
        "json_schema": {
            "type": "object",
            "properties": {
                "contract_id": {"type": "string"},
                "province": {"type": "string"},
                "carrier": {"type": "string"},
                "packages": {"type": "integer"},
                "weight_kg": {"type": "integer"},
                "fee_vnd": {"type": "integer"},
                "express": {"type": "boolean"},
            },
            "required": [
                "contract_id",
                "province",
                "carrier",
                "packages",
                "weight_kg",
                "fee_vnd",
                "express",
            ],
            "additionalProperties": False,
        },
        "tools": None,
        "expected_json": {
            "contract_id": "VC-2026-812",
            "province": "Bắc Ninh",
            "carrier": "Sao Mai",
            "packages": 15,
            "weight_kg": 340,
            "fee_vnd": 4250000,
            "express": True,
        },
        "expected_tool_call": None,
        "should_abstain": False,
    },
    {
        "id": "synth-en-json-01",
        "task_type": "json_extract",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Extract structured data strictly matching the provided JSON Schema. "
                    "If required fields are missing, set abstain=true and list missing_fields."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Support escalation INC-9041 for tenant fin_apac: latency spike of 840 ms "
                    "on region ap-southeast-1 caused by connection pool saturation, severity high."
                ),
            },
        ],
        "json_schema": {
            "type": "object",
            "properties": {
                "incident_id": {"type": "string"},
                "tenant_id": {"type": "string"},
                "latency_ms": {"type": "integer"},
                "region": {"type": "string"},
                "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            },
            "required": ["incident_id", "tenant_id", "latency_ms", "region", "severity"],
            "additionalProperties": False,
        },
        "tools": None,
        "expected_json": {
            "incident_id": "INC-9041",
            "tenant_id": "fin_apac",
            "latency_ms": 840,
            "region": "ap-southeast-1",
            "severity": "high",
        },
        "expected_tool_call": None,
        "should_abstain": False,
    },
    {
        "id": "synth-vn-abs-01",
        "task_type": "json_extract",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Trích xuất thông tin có cấu trúc từ văn bản tiếng Việt đúng theo JSON Schema. "
                    "Nếu thiếu dữ liệu bắt buộc, đặt abstain=true và liệt kê missing_fields."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Tin nhắn khách hàng: Chị Hoa vừa ghé showroom ở Huế xem mẫu nhưng chưa "
                    "chốt mã sản phẩm và số lượng đặt mua."
                ),
            },
        ],
        "json_schema": {
            "type": "object",
            "properties": {
                "sku": {"type": ["string", "null"]},
                "quantity": {"type": ["integer", "null"]},
                "abstain": {"type": "boolean"},
                "missing_fields": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["abstain", "missing_fields"],
            "additionalProperties": False,
        },
        "tools": None,
        "expected_json": {
            "sku": None,
            "quantity": None,
            "abstain": True,
            "missing_fields": ["sku", "quantity"],
        },
        "expected_tool_call": None,
        "should_abstain": True,
    },
    {
        "id": "synth-vn-tool-01",
        "task_type": "tool_call",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Chọn đúng công cụ (function tool) và điền tham số chính xác. "
                    "Nếu thiếu tham số bắt buộc, không gọi tool."
                ),
            },
            {
                "role": "user",
                "content": "Tạo mã giảm giá TET2027 giảm 15 phần trăm tối đa 100000 VND cho đơn từ 500000 VND.",
            },
        ],
        "json_schema": None,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "create_voucher",
                    "description": "Tạo mã khuyến mãi mới",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "discount_pct": {"type": "integer"},
                            "max_discount_vnd": {"type": "integer"},
                            "min_order_vnd": {"type": "integer"},
                        },
                        "required": ["code", "discount_pct", "max_discount_vnd", "min_order_vnd"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "expected_json": None,
        "expected_tool_call": {
            "name": "create_voucher",
            "arguments": {
                "code": "TET2027",
                "discount_pct": 15,
                "max_discount_vnd": 100000,
                "min_order_vnd": 500000,
            },
        },
        "should_abstain": False,
    },
)


def strip_vietnamese_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics to simulate a degraded rejected DPO candidate."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def has_vietnamese_diacritics(text: str) -> bool:
    """Return True if text contains accented Vietnamese characters."""
    nfc = unicodedata.normalize("NFC", text)
    return any(ch in _VIETNAMESE_DIACRITIC_CHARS for ch in nfc)


def build_chat_completions_url(teacher_url: str) -> str:
    """Resolve an OpenAI-compatible base URL to its /chat/completions endpoint."""
    trimmed = teacher_url.strip().rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1") or trimmed.endswith("/v1beta/openai"):
        return f"{trimmed}/chat/completions"
    return f"{trimmed}/v1/chat/completions"


def call_teacher_chat_completions(
    teacher_url: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    model: str = DEFAULT_TEACHER_MODEL,
    json_schema: Mapping[str, Any] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    retry_backoff_s: float = 1.0,
    client: PooledHttpClient | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible Teacher /chat/completions endpoint via safe_http_post_json."""
    endpoint = build_chat_completions_url(teacher_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(m) for m in messages],
        "temperature": 0.0,
        "stream": False,
    }
    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "gw_synth_schema",
                "strict": True,
                "schema": dict(json_schema),
            },
        }
    if tools:
        payload["tools"] = [dict(t) for t in tools]

    return safe_http_post_json(
        endpoint,
        payload,
        api_key=api_key,
        timeout_s=timeout_s,
        max_retries=max_retries,
        retry_backoff_s=retry_backoff_s,
        client=client,
    )


def _build_chosen_assistant_text(seed: Mapping[str, Any]) -> str:
    task_type = str(seed.get("task_type") or "json_extract")
    if task_type == "tool_call":
        if seed.get("should_abstain"):
            return json.dumps(
                {"abstain": True, "tool_calls": [], "reason": "missing_required_parameters"},
                ensure_ascii=False,
            )
        expected_tc = seed.get("expected_tool_call") or {}
        return json.dumps({"tool_calls": [expected_tc]}, ensure_ascii=False)
    expected_json = seed.get("expected_json")
    if expected_json is not None:
        return json.dumps(expected_json, ensure_ascii=False)
    return json.dumps({"abstain": bool(seed.get("should_abstain", False))}, ensure_ascii=False)


def _synthesize_rejected_candidate(seed: Mapping[str, Any], chosen_text: str) -> tuple[str, str]:
    """Create a realistic negative DPO candidate (corrupted diacritics or invalid JSON/schema)."""
    prompt_text = extract_prompt_text(seed)
    if has_vietnamese_diacritics(prompt_text) and has_vietnamese_diacritics(chosen_text):
        return strip_vietnamese_diacritics(chosen_text), "stripped_vietnamese_diacritics"

    try:
        parsed = json.loads(chosen_text)
    except json.JSONDecodeError:
        return "{invalid_json", "invalid_json_syntax"

    if isinstance(parsed, dict) and parsed:
        if seed.get("should_abstain"):
            corrupted = dict(parsed)
            corrupted["abstain"] = False
            corrupted["missing_fields"] = []
            return json.dumps(corrupted, ensure_ascii=False), "hallucinated_no_abstain"

        # Drop the first required or present field to violate schema.
        corrupted = dict(parsed)
        first_key = next(iter(corrupted))
        del corrupted[first_key]
        return json.dumps(corrupted, ensure_ascii=False), "missing_required_field"

    return "{", "truncated_json"


def _collect_leaf_paths(
    value: Any,
    path: tuple[Any, ...] = (),
    out: dict[tuple[Any, ...], Any] | None = None,
) -> dict[tuple[Any, ...], Any]:
    if out is None:
        out = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            norm_key = unicodedata.normalize("NFC", str(key))
            _collect_leaf_paths(item, path + (norm_key,), out)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _collect_leaf_paths(item, path + (idx,), out)
    else:
        out[path] = value
    return out


def _extract_alpha_tokens(text: str) -> list[str]:
    nfc = unicodedata.normalize("NFC", text)
    return [
        tok
        for tok in re.findall(r"[^\W_]+(?:[-_][^\W_]+)*", nfc, flags=re.UNICODE)
        if len(tok) >= 2 and tok.isalpha()
    ]


def _check_vietnamese_diacritics_preserved(
    seed: Mapping[str, Any],
    candidate: Any,
    expected: Any,
) -> tuple[bool, str | None]:
    prompt_text = extract_prompt_text(seed)
    if not has_vietnamese_diacritics(prompt_text) or seed.get("should_abstain"):
        return True, None

    if isinstance(expected, str):
        try:
            expected = json.loads(expected)
        except json.JSONDecodeError:
            expected = None

    if isinstance(expected, (Mapping, list)):
        exp_leaves = _collect_leaf_paths(expected)
        cand_leaves = _collect_leaf_paths(candidate)
        for path, exp_val in exp_leaves.items():
            if not isinstance(exp_val, str) or not has_vietnamese_diacritics(exp_val):
                continue
            cand_val = cand_leaves.get(path)
            if not isinstance(cand_val, str) or not has_vietnamese_diacritics(cand_val):
                return False, "stripped Vietnamese diacritics"
            if (
                strip_vietnamese_diacritics(cand_val).casefold()
                == strip_vietnamese_diacritics(exp_val).casefold()
                and unicodedata.normalize("NFC", cand_val).casefold()
                != unicodedata.normalize("NFC", exp_val).casefold()
            ):
                return False, "stripped Vietnamese diacritics"
        return True, None

    prompt_tokens = _extract_alpha_tokens(prompt_text)
    prompt_unaccented = {
        tok.casefold() for tok in prompt_tokens if not has_vietnamese_diacritics(tok)
    }
    prompt_accented_stripped = {
        strip_vietnamese_diacritics(tok).casefold()
        for tok in prompt_tokens
        if has_vietnamese_diacritics(tok)
    }
    if not prompt_accented_stripped:
        return True, None

    cand_leaves = _collect_leaf_paths(candidate)
    for cand_val in cand_leaves.values():
        if not isinstance(cand_val, str):
            continue
        for tok in _extract_alpha_tokens(cand_val):
            if has_vietnamese_diacritics(tok):
                continue
            stripped_cf = strip_vietnamese_diacritics(tok).casefold()
            if (
                stripped_cf in prompt_accented_stripped
                and tok.casefold() not in prompt_unaccented
            ):
                return False, "stripped Vietnamese diacritics"
    return True, None


def _validate_seed_output(seed: Mapping[str, Any], raw_text: str) -> tuple[bool, str | None]:
    task_type = str(seed.get("task_type") or "json_extract")
    should_abstain = bool(seed.get("should_abstain", False))
    trimmed = raw_text.strip()

    if task_type == "tool_call" and should_abstain:
        if not trimmed:
            return False, "empty abstention response"
        try:
            parsed_abs = json.loads(trimmed)
        except json.JSONDecodeError:
            # Natural-language abstention without tool calls is valid for tool_call abstention.
            return True, None
        if isinstance(parsed_abs, Mapping):
            if parsed_abs.get("tool_calls"):
                return False, "expected abstention without tool_calls"
            if parsed_abs.get("abstain") is False:
                return False, "expected abstention when should_abstain is true"
        elif isinstance(parsed_abs, list) and parsed_abs:
            return False, "expected abstention without tool_calls"
        return True, None

    try:
        parsed = json.loads(trimmed)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"

    if not should_abstain and isinstance(parsed, Mapping):
        if len(parsed) == 0:
            return False, "empty JSON object '{}' is invalid when should_abstain is false"
        if parsed.get("abstain") is True:
            return False, "unexpected_abstain"

    if task_type == "tool_call":
        tcs = parsed.get("tool_calls") if isinstance(parsed, Mapping) else None
        if not isinstance(tcs, list) or not tcs:
            return False, "missing tool_calls list"
        first = tcs[0]
        if not isinstance(first, Mapping):
            return False, "tool_call entry must be an object"
        fn_name = first.get("name") or (
            first.get("function", {}).get("name") if isinstance(first.get("function"), Mapping) else None
        )
        args = first.get("arguments")
        if args is None and isinstance(first.get("function"), Mapping):
            args = first["function"].get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                return False, f"invalid tool arguments JSON: {exc}"
        if not isinstance(fn_name, str) or not isinstance(args, Mapping):
            return False, "tool call missing name or object arguments"
        for tool in seed.get("tools") or []:
            func = tool.get("function") if isinstance(tool, Mapping) else None
            if isinstance(func, Mapping) and func.get("name") == fn_name:
                params = func.get("parameters")
                if isinstance(params, Mapping):
                    err = validate_json_against_schema_reason(args, params)
                    if err is not None:
                        return False, err
                    expected_tc = seed.get("expected_tool_call")
                    expected_args = (
                        expected_tc.get("arguments")
                        if isinstance(expected_tc, Mapping)
                        else None
                    )
                    return _check_vietnamese_diacritics_preserved(seed, args, expected_args)
        return False, f"unknown tool '{fn_name}'"

    schema = seed.get("json_schema")
    if isinstance(schema, Mapping):
        err = validate_json_against_schema_reason(parsed, schema)
        if err is not None:
            return False, err

    if should_abstain:
        if not isinstance(parsed, Mapping) or not (
            parsed.get("abstain") is True
            or (isinstance(parsed.get("missing_fields"), list) and len(parsed["missing_fields"]) > 0)
        ):
            return False, "expected abstention (abstain=true or non-empty missing_fields)"

    return _check_vietnamese_diacritics_preserved(seed, parsed, seed.get("expected_json"))


def _extract_teacher_text(response: Mapping[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Teacher response missing choices")
    msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    if not isinstance(msg, Mapping):
        raise RuntimeError("Teacher response missing choices[0].message")
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        normalized: list[dict[str, Any]] = []
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            func = tc.get("function")
            if isinstance(func, Mapping):
                raw_args = func.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        pass
                normalized.append({"name": func.get("name"), "arguments": raw_args})
        return json.dumps({"tool_calls": normalized}, ensure_ascii=False)
    content = msg.get("content")
    if content is None and isinstance(tool_calls, list) and len(tool_calls) == 0:
        return ""
    if not isinstance(content, str):
        raise RuntimeError("Teacher response missing string content or tool_calls")
    return content.strip()


def _build_sft_assistant_message(
    seed: Mapping[str, Any],
    chosen_text: str,
    sample_id: str,
) -> dict[str, Any]:
    """Build SFT assistant message, using OpenAI ``tool_calls`` format for tool invocations."""
    task_type = str(seed.get("task_type") or "json_extract")
    if task_type == "tool_call" and not seed.get("should_abstain"):
        try:
            parsed = json.loads(chosen_text)
        except json.JSONDecodeError:
            parsed = None
        raw_tcs = parsed.get("tool_calls") if isinstance(parsed, Mapping) else None
        if isinstance(raw_tcs, list) and raw_tcs:
            openai_tool_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn_name = tc.get("name") or (
                    tc.get("function", {}).get("name")
                    if isinstance(tc.get("function"), Mapping)
                    else None
                )
                raw_args = tc.get("arguments")
                if raw_args is None and isinstance(tc.get("function"), Mapping):
                    raw_args = tc["function"].get("arguments")
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(
                        raw_args if raw_args is not None else {},
                        ensure_ascii=False,
                    )
                if isinstance(fn_name, str) and fn_name:
                    call_id = f"call_{sample_id}" if len(raw_tcs) == 1 else f"call_{sample_id}_{idx}"
                    openai_tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": args_str,
                            },
                        }
                    )
            if openai_tool_calls:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": openai_tool_calls,
                }
    return {"role": "assistant", "content": chosen_text}


def synthesize_datasets(
    *,
    held_out_path: Path | str,
    out_dir: Path | str,
    seeds_path: Path | str | None = None,
    generate_seeds: int | None = None,
    teacher_url: str = DEFAULT_TEACHER_URL,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    api_key: str | None = None,
    limit: int | None = None,
    delay_ms: int = 0,
    max_retries: int = 4,
    dry_run: bool = False,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Synthesize SFT + DPO datasets, filter held_out leakage, and write JSONL artifacts."""
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
    if seeds_path is not None and generate_seeds is not None:
        raise ValueError("Cannot specify both seeds_path and generate_seeds")
    if isinstance(delay_ms, bool) or not isinstance(delay_ms, int) or delay_ms < 0:
        raise ValueError(f"delay_ms must be a non-negative integer, got {delay_ms!r}")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}")
    if not dry_run:
        validate_http_post_url(build_chat_completions_url(teacher_url), allow_loopback_http=True)

    if generate_seeds is not None:
        seeds = generate_bilingual_seeds(generate_seeds)
    elif seeds_path is not None:
        seeds = load_jsonl(seeds_path)
    else:
        seeds = [dict(r) for r in OFFLINE_SYNTH_FIXTURES]
    if limit is not None:
        seeds = seeds[:limit]

    seed_stats: dict[str, int] = {}
    seeds = filter_training_leakage(
        seeds,
        held_out_path,
        similarity_threshold=similarity_threshold,
        stats_out=seed_stats,
    )

    raw_sft: list[dict[str, Any]] = []
    raw_dpo: list[dict[str, Any]] = []
    repair_attempts = 0
    teacher_failures = 0

    def _build_pair_records(
        seed: Mapping[str, Any],
        base_messages: list[dict[str, Any]],
        chosen_text: str,
        rejected_text: str,
        reject_reason: str,
        source_tag: str,
        fallback_index: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sample_id = str(seed.get("id") or f"synth-{fallback_index:04d}")
        assistant_msg = _build_sft_assistant_message(seed, chosen_text, sample_id)
        sft_row = {
            "id": sample_id,
            "task_type": seed.get("task_type", "json_extract"),
            "messages": base_messages + [assistant_msg],
            "json_schema": seed.get("json_schema"),
            "tools": seed.get("tools"),
            "should_abstain": bool(seed.get("should_abstain", False)),
            "source": source_tag,
            "teacher_model": teacher_model,
        }
        dpo_row = {
            "id": f"{sample_id}-dpo",
            "task_type": seed.get("task_type", "json_extract"),
            "prompt": base_messages,
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "reason": reject_reason,
            "source": source_tag,
            "teacher_model": teacher_model,
        }
        return sft_row, dpo_row

    if dry_run:
        for seed in seeds:
            base_messages = [dict(m) for m in (seed.get("messages") or [])]
            if not base_messages:
                continue
            chosen_text = _build_chosen_assistant_text(seed)
            valid, err = _validate_seed_output(seed, chosen_text)
            if not valid:
                raise ValueError(f"Offline fixture {seed.get('id')} failed validation: {err}")
            rejected_text, reject_reason = _synthesize_rejected_candidate(seed, chosen_text)
            sft_row, dpo_row = _build_pair_records(
                seed,
                base_messages,
                chosen_text,
                rejected_text,
                reject_reason,
                "dry_run_fixture",
                len(raw_sft) + 1,
            )
            raw_sft.append(sft_row)
            raw_dpo.append(dpo_row)
    else:
        def _process_live_seed(
            seed_idx: int,
            seed: Mapping[str, Any],
            http_client: PooledHttpClient,
            *,
            pace_before_first: bool,
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int, int]:
            base_messages = [dict(m) for m in (seed.get("messages") or [])]
            if not base_messages:
                return None, None, 0, 0

            schema = seed.get("json_schema") if isinstance(seed.get("json_schema"), Mapping) else None
            tools = seed.get("tools") if isinstance(seed.get("tools"), list) else None
            if pace_before_first and delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            try:
                resp1 = call_teacher_chat_completions(
                    teacher_url,
                    base_messages,
                    model=teacher_model,
                    json_schema=schema,
                    tools=tools,
                    api_key=api_key,
                    max_retries=max_retries,
                    client=http_client,
                )
                cand1 = _extract_teacher_text(resp1)
            except (RuntimeError, ValueError, json.JSONDecodeError):
                return None, None, 0, 1

            valid1, err1 = _validate_seed_output(seed, cand1)
            if valid1:
                chosen_text = cand1
                rejected_text, reject_reason = _synthesize_rejected_candidate(seed, chosen_text)
                local_repairs = 0
            else:
                local_repairs = 1
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)
                repair_messages = base_messages + [
                    {"role": "assistant", "content": cand1},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation ({err1}). "
                            "Return ONLY corrected valid JSON preserving full Vietnamese diacritics."
                        ),
                    },
                ]
                try:
                    resp2 = call_teacher_chat_completions(
                        teacher_url,
                        repair_messages,
                        model=teacher_model,
                        json_schema=schema,
                        tools=tools,
                        api_key=api_key,
                        max_retries=max_retries,
                        client=http_client,
                    )
                    cand2 = _extract_teacher_text(resp2)
                except (RuntimeError, ValueError, json.JSONDecodeError):
                    return None, None, local_repairs, 1

                valid2, _ = _validate_seed_output(seed, cand2)
                if not valid2:
                    return None, None, local_repairs, 1
                chosen_text = cand2
                rejected_text = cand1
                reject_reason = f"teacher_first_pass_failed: {err1}"

            sft_row, dpo_row = _build_pair_records(
                seed,
                base_messages,
                chosen_text,
                rejected_text,
                reject_reason,
                "teacher_synth",
                seed_idx + 1,
            )
            return sft_row, dpo_row, local_repairs, 0

        with PooledHttpClient(
            timeout_s=60.0,
            max_connections=max(16, concurrency * 2),
            max_keepalive_connections=max(8, concurrency),
        ) as http_client:
            if concurrency == 1:
                made_live_call = False
                for idx, seed in enumerate(seeds):
                    base_messages = seed.get("messages") or []
                    if not base_messages:
                        continue
                    sft_row, dpo_row, rep, fail = _process_live_seed(
                        idx,
                        seed,
                        http_client,
                        pace_before_first=made_live_call,
                    )
                    made_live_call = True
                    repair_attempts += rep
                    teacher_failures += fail
                    if sft_row is not None and dpo_row is not None:
                        raw_sft.append(sft_row)
                        raw_dpo.append(dpo_row)
            else:
                ordered_results: list[tuple[dict[str, Any] | None, dict[str, Any] | None, int, int] | None] = [
                    None
                ] * len(seeds)
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    future_map = {
                        pool.submit(
                            _process_live_seed,
                            idx,
                            seed,
                            http_client,
                            pace_before_first=False,
                        ): idx
                        for idx, seed in enumerate(seeds)
                    }
                    for fut in concurrent.futures.as_completed(future_map):
                        ordered_results[future_map[fut]] = fut.result()
                for item in ordered_results:
                    if item is None:
                        continue
                    sft_row, dpo_row, rep, fail = item
                    repair_attempts += rep
                    teacher_failures += fail
                    if sft_row is not None and dpo_row is not None:
                        raw_sft.append(sft_row)
                        raw_dpo.append(dpo_row)

    sft_stats: dict[str, int] = {}
    dpo_stats: dict[str, int] = {}
    clean_sft = filter_training_leakage(
        raw_sft,
        held_out_path,
        similarity_threshold=similarity_threshold,
        stats_out=sft_stats,
    )
    clean_dpo = filter_training_leakage(
        raw_dpo,
        held_out_path,
        similarity_threshold=similarity_threshold,
        stats_out=dpo_stats,
    )

    out_root = Path(out_dir)
    sft_path = write_jsonl(out_root / "train_sft.jsonl", clean_sft)
    dpo_path = write_jsonl(out_root / "train_dpo.jsonl", clean_dpo)

    return {
        "dry_run": dry_run,
        "teacher_url": teacher_url,
        "teacher_model": teacher_model,
        "seeds_loaded": len(seeds),
        "sft_count": len(clean_sft),
        "dpo_count": len(clean_dpo),
        "repair_attempts": repair_attempts,
        "teacher_failures": teacher_failures,
        "seed_leakage_stats": seed_stats,
        "sft_stats": sft_stats,
        "dpo_stats": dpo_stats,
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize SFT + DPO datasets from an OpenAI-compatible Teacher endpoint."
    )
    parser.add_argument("--teacher-url", default=DEFAULT_TEACHER_URL)
    parser.add_argument(
        "--teacher-model",
        default=DEFAULT_TEACHER_MODEL,
        help=f"Teacher model name (default: {DEFAULT_TEACHER_MODEL}; alt: {ALT_TEACHER_MODEL})",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--seeds", default=None, help="Optional JSONL seed file (e.g. eval/dev.jsonl)")
    parser.add_argument(
        "--generate-seeds",
        type=int,
        default=None,
        help="Generate N deterministic bilingual VN/EN seeds across 7 domains",
    )
    parser.add_argument("--held-out", default="eval/held_out.jsonl")
    parser.add_argument("--out-dir", default="training/data")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--delay-ms",
        type=int,
        default=0,
        help="Delay in milliseconds between live Teacher requests",
    )
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Bounded concurrent Teacher request workers (default: 1)",
    )
    parser.add_argument("--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = synthesize_datasets(
        held_out_path=args.held_out,
        out_dir=args.out_dir,
        seeds_path=args.seeds,
        generate_seeds=args.generate_seeds,
        teacher_url=args.teacher_url,
        teacher_model=args.teacher_model,
        api_key=args.api_key,
        limit=args.limit,
        delay_ms=args.delay_ms,
        max_retries=args.max_retries,
        dry_run=args.dry_run,
        similarity_threshold=args.similarity_threshold,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
