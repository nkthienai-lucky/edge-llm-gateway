"""Shared dataset I/O, anti-leakage filtering, JSON Schema validation, and eval scoring."""

from __future__ import annotations

import copy
import hashlib
import http.client
import inspect
import json
import math
import re
import struct
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_SCHEMA_DEPTH = 16
DEFAULT_SIMILARITY_THRESHOLD = 0.85
DEFAULT_MAX_HTTP_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_HTTP_USER_AGENT = "edge-llm-gateway-train/0.1"
_TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 502, 503, 504})
_MAX_RETRY_DELAY_S = 60.0

CF_BYO_LORA_MODEL_TYPES = frozenset({"mistral", "gemma", "gemma2", "llama"})
CF_BYO_LORA_MAX_RANK = 32
CF_BYO_LORA_MAX_BYTES = 300 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024
SUPPORTED_CF_BASE_MODELS: dict[str, frozenset[str]] = {
    "@cf/mistral/mistral-7b-instruct-v0.2-lora": frozenset({"mistral"}),
    "@cf/google/gemma-2b-it-lora": frozenset({"gemma", "gemma2"}),
    "@cf/google/gemma-7b-it-lora": frozenset({"gemma", "gemma2"}),
    "@cf/meta/llama-2-7b-chat-hf-lora": frozenset({"llama"}),
}
DEFAULT_CF_BASE_MODEL = "@cf/mistral/mistral-7b-instruct-v0.2-lora"

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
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

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_FOLD_RE = re.compile(r"[^\w\s]|_")


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file into a list of dictionaries."""
    target = Path(path)
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            trimmed = raw_line.strip()
            if not trimmed:
                continue
            parsed = json.loads(trimmed)
            if not isinstance(parsed, dict):
                raise ValueError(f"{target}:{line_no} must be a JSON object")
            rows.append(parsed)
    return rows


def write_jsonl(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write rows as UTF-8 JSONL (preserving Vietnamese diacritics), creating parent dirs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return target


def sha256_file(path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """Compute the SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_prompt_text(text: str) -> str:
    """Normalize prompt text using Unicode NFC, Vietnamese-safe lowercase, and whitespace collapse."""
    nfc = unicodedata.normalize("NFC", text)
    lowered = nfc.lower()
    return _WHITESPACE_RE.sub(" ", lowered).strip()


def normalize_leakage_text(text: str) -> str:
    """Normalize prompt text for anti-leakage checks (đ->d, NFD mark strip, punctuation folding)."""
    nfc = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    nfd = unicodedata.normalize("NFD", nfc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    folded = _PUNCT_FOLD_RE.sub(" ", stripped)
    return _WHITESPACE_RE.sub(" ", folded).strip()


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return ""


def _extract_from_messages(messages: Sequence[Any]) -> str:
    user_parts: list[str] = []
    untyped_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        text = _message_content_to_text(msg.get("content"))
        if not text:
            continue
        if role == "user":
            user_parts.append(text)
        elif role is None:
            untyped_parts.append(text)
    selected = user_parts if user_parts else untyped_parts
    return "\n".join(selected)


def _extract_from_mapping(obj: Mapping[str, Any]) -> str:
    if isinstance(obj.get("messages"), list):
        extracted = _extract_from_messages(obj["messages"])
        if extracted:
            return extracted

    if "prompt" in obj:
        prompt = obj.get("prompt")
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            extracted = _extract_from_messages(prompt)
            if extracted:
                return extracted
        if isinstance(prompt, Mapping):
            extracted = _extract_from_mapping(prompt)
            if extracted:
                return extracted

    if "input_redacted_json" in obj:
        return extract_prompt_text({"input_redacted_json": obj["input_redacted_json"]})

    if "role" in obj:
        if obj.get("role") in (None, "user"):
            return _message_content_to_text(obj.get("content"))
        return ""

    for key in ("content", "text", "input", "query", "user"):
        val = obj.get(key)
        text = _message_content_to_text(val)
        if text:
            return text

    if obj:
        return json.dumps(dict(obj), ensure_ascii=False, sort_keys=True)
    return ""


def extract_prompt_text(sample: Mapping[str, Any]) -> str:
    """Extract the user prompt string from an SFT, DPO, eval, or flywheel sample."""
    messages = sample.get("messages")
    if isinstance(messages, list):
        return _extract_from_messages(messages)

    prompt = sample.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return _extract_from_messages(prompt)
    if isinstance(prompt, Mapping):
        return _extract_from_mapping(prompt)

    redacted = sample.get("input_redacted_json")
    if isinstance(redacted, str):
        try:
            redacted = json.loads(redacted)
        except json.JSONDecodeError:
            return redacted
    if isinstance(redacted, list):
        return _extract_from_messages(redacted)
    if isinstance(redacted, Mapping):
        return _extract_from_mapping(redacted)

    return ""


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    if not text:
        return set()
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def _token_set(text: str) -> set[str]:
    if not text:
        return set()
    return set(text.split())


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _token_containment(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _build_fingerprint(raw_text: str) -> tuple[str, str, set[str], set[str]]:
    norm = normalize_leakage_text(raw_text)
    return norm, sha256_text(norm), _char_ngrams(norm, 3), _token_set(norm)


def _is_similar_to_any(
    norm: str,
    digest: str,
    grams: set[str],
    tokens: set[str],
    hashes: set[str],
    fingerprints: list[tuple[str, set[str], set[str]]],
    threshold: float,
) -> bool:
    if digest in hashes:
        return True
    for ref_norm, ref_grams, ref_tokens in fingerprints:
        if norm == ref_norm:
            return True
        char_sim = _jaccard_similarity(grams, ref_grams)
        tok_sim = _jaccard_similarity(tokens, ref_tokens)
        tok_contain = _token_containment(tokens, ref_tokens)
        if max(char_sim, tok_sim, tok_contain) >= threshold:
            return True
    return False


def filter_training_leakage(
    samples: Sequence[Mapping[str, Any]],
    held_out_path: Path | str,
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    stats_out: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Remove any candidate sample leaking held_out prompts or duplicating earlier prompts.

    Checks exact normalized SHA-256 hash, symmetric character 3-gram / token Jaccard
    similarity, and token containment overlap (>= similarity_threshold) against
    `held_out_path`, plus deduplicates internal repeats.
    """
    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
        or not math.isfinite(float(similarity_threshold))
        or not (0.0 < float(similarity_threshold) <= 1.0)
    ):
        raise ValueError(
            f"similarity_threshold must be a finite number in (0, 1], got {similarity_threshold!r}"
        )
    held_out_rows = load_jsonl(held_out_path)
    held_out_hashes: set[str] = set()
    held_out_fps: list[tuple[str, set[str], set[str]]] = []
    for row in held_out_rows:
        raw = extract_prompt_text(row)
        norm, digest, grams, tokens = _build_fingerprint(raw)
        if not norm:
            continue
        held_out_hashes.add(digest)
        held_out_fps.append((norm, grams, tokens))

    seen_hashes: set[str] = set()
    seen_fps: list[tuple[str, set[str], set[str]]] = []
    kept: list[dict[str, Any]] = []

    removed_held_out = 0
    removed_duplicates = 0
    removed_empty = 0

    for sample in samples:
        raw = extract_prompt_text(sample)
        norm, digest, grams, tokens = _build_fingerprint(raw)
        if not norm:
            removed_empty += 1
            continue
        if _is_similar_to_any(
            norm, digest, grams, tokens, held_out_hashes, held_out_fps, similarity_threshold
        ):
            removed_held_out += 1
            continue
        if _is_similar_to_any(
            norm, digest, grams, tokens, seen_hashes, seen_fps, similarity_threshold
        ):
            removed_duplicates += 1
            continue

        seen_hashes.add(digest)
        seen_fps.append((norm, grams, tokens))
        kept.append(dict(sample))

    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            {
                "input_count": len(samples),
                "kept_count": len(kept),
                "removed_held_out": removed_held_out,
                "removed_duplicates": removed_duplicates,
                "removed_empty": removed_empty,
                "held_out_count": len(held_out_rows),
            }
        )

    return kept


def _matches_single_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "integer":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, float):
            return math.isfinite(value) and value.is_integer()
        return False
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _json_values_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, str) and isinstance(b, str):
        return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= 1e-9
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        return all(k in b and _json_values_equal(v, b[k]) for k, v in a.items())
    return False


def validate_json_against_schema_reason(
    value: Any,
    schema: Mapping[str, Any],
    depth: int = 0,
) -> str | None:
    """Validate a JSON value against a JSON Schema subset, returning an error string or None."""
    if depth > MAX_SCHEMA_DEPTH:
        return f"Schema nesting depth exceeds maximum of {MAX_SCHEMA_DEPTH}."

    if "type" in schema:
        type_val = schema["type"]
        if isinstance(type_val, str):
            if not _matches_single_type(value, type_val):
                return f"Expected type '{type_val}'."
        elif isinstance(type_val, list) and type_val and all(isinstance(t, str) for t in type_val):
            if not any(_matches_single_type(value, t) for t in type_val):
                return "Value does not match any allowed schema union type."
        else:
            return "Invalid 'type' constraint in schema."

    if "enum" in schema:
        candidates = schema["enum"]
        if not isinstance(candidates, list):
            return "Invalid 'enum' constraint in schema."
        if not any(_json_values_equal(value, c) for c in candidates):
            return "Value is not included in allowed enum values."

    if isinstance(value, dict):
        if "required" in schema:
            req_arr = schema["required"]
            if not isinstance(req_arr, list):
                return "Invalid 'required' constraint in schema."
            for key in req_arr:
                if not isinstance(key, str):
                    return "Invalid non-string entry in 'required'."
                if key not in value:
                    return f"Missing required property '{key}'."

        props: Mapping[str, Any] | None = None
        if "properties" in schema:
            raw_props = schema["properties"]
            if not isinstance(raw_props, Mapping):
                return "Invalid 'properties' definition in schema."
            props = raw_props
            for prop_key, prop_schema in props.items():
                if prop_key in value:
                    if not isinstance(prop_schema, Mapping):
                        return f"Invalid schema for property '{prop_key}'."
                    err = validate_json_against_schema_reason(
                        value[prop_key], prop_schema, depth + 1
                    )
                    if err is not None:
                        return f"Property '{prop_key}': {err}"

        if schema.get("additionalProperties") is False:
            for key in value:
                if props is None or key not in props:
                    return f"Additional property '{key}' is not allowed."

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        if not isinstance(item_schema, Mapping):
            return "Invalid 'items' definition in schema."
        for idx, item in enumerate(value):
            err = validate_json_against_schema_reason(item, item_schema, depth + 1)
            if err is not None:
                return f"Item [{idx}]: {err}"

    return None


def validate_json_against_schema(
    value: Any,
    schema: Mapping[str, Any],
    depth: int = 0,
) -> bool:
    """Return True if `value` conforms to the supported JSON Schema subset."""
    return validate_json_against_schema_reason(value, schema, depth) is None


def _flatten_json_fields(value: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        if not value and prefix:
            out[prefix] = {}
            return
        for key, item in value.items():
            norm_key = unicodedata.normalize("NFC", str(key))
            next_prefix = norm_key if not prefix else f"{prefix}.{norm_key}"
            _flatten_json_fields(item, next_prefix, out)
        return
    if isinstance(value, list):
        if not value:
            out[prefix] = []
            return
        for idx, item in enumerate(value):
            _flatten_json_fields(item, f"{prefix}[{idx}]", out)
        return
    out[prefix] = value


def compute_field_f1(expected: Any, predicted: Any) -> float:
    """Compute flattened leaf Field F1 matching `gw-cli eval`."""
    exp_fields: dict[str, Any] = {}
    pred_fields: dict[str, Any] = {}
    _flatten_json_fields(expected, "", exp_fields)
    _flatten_json_fields(predicted, "", pred_fields)

    if not exp_fields and not pred_fields:
        return 1.0
    if not exp_fields or not pred_fields:
        return 0.0

    tp = sum(
        1
        for key, exp_val in exp_fields.items()
        if key in pred_fields and _json_values_equal(exp_val, pred_fields[key])
    )
    if tp == 0:
        return 0.0
    precision = tp / len(pred_fields)
    recall = tp / len(exp_fields)
    return (2.0 * precision * recall) / (precision + recall)


def _extract_message_from_prediction(pred: Any, task_type: str) -> dict[str, Any] | None:
    if not isinstance(pred, Mapping):
        if isinstance(pred, str):
            return {"content": pred}
        return None

    if "error" in pred:
        return None

    if "choices" in pred:
        choices = pred.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping) and isinstance(first.get("message"), Mapping):
                msg = dict(first["message"])
                if "error" in msg:
                    return None
                return msg
        return None

    if any(k in pred for k in ("content", "tool_calls", "refusal")):
        return dict(pred)

    if task_type == "tool_call" and isinstance(pred.get("name"), str) and "arguments" in pred:
        return {
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": pred["name"],
                        "arguments": pred.get("arguments", {}),
                    },
                }
            ]
        }

    return None


def _find_tool_parameters(tools: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any] | None:
    for tool in tools:
        func = tool.get("function") if isinstance(tool, Mapping) else None
        if isinstance(func, Mapping) and func.get("name") == name:
            params = func.get("parameters")
            if isinstance(params, Mapping):
                return params
    return None


def _evaluate_json_extract_response(
    row: Mapping[str, Any], msg: Mapping[str, Any]
) -> tuple[bool, float, bool]:
    should_abstain = bool(row.get("should_abstain", False))
    refusal = msg.get("refusal")
    refusal_abstained = isinstance(refusal, str) and bool(refusal.strip())

    raw_content = msg.get("content")
    if isinstance(raw_content, (dict, list)):
        parsed: Any = raw_content
    elif isinstance(raw_content, str):
        trimmed = raw_content.strip()
        if not trimmed:
            return False, 0.0, refusal_abstained == should_abstain
        try:
            parsed = json.loads(trimmed)
        except json.JSONDecodeError:
            return False, 0.0, refusal_abstained == should_abstain
    else:
        return False, 0.0, refusal_abstained == should_abstain

    schema = row.get("json_schema")
    if isinstance(schema, Mapping):
        schema_ok = validate_json_against_schema(parsed, schema)
    else:
        schema_ok = isinstance(parsed, dict)

    json_abstained = False
    if isinstance(parsed, Mapping):
        missing_fields = parsed.get("missing_fields")
        json_abstained = parsed.get("abstain") is True or (
            isinstance(missing_fields, list) and len(missing_fields) > 0
        )
    model_abstained = refusal_abstained or json_abstained
    abstention_ok = model_abstained == should_abstain

    expected = row.get("expected_json")
    if expected is not None:
        f1 = compute_field_f1(expected, parsed)
    else:
        f1 = 1.0 if (should_abstain and model_abstained) else 0.0

    return schema_ok, f1, abstention_ok


def _evaluate_tool_call_response(
    row: Mapping[str, Any], msg: Mapping[str, Any]
) -> tuple[bool, float, bool, bool | None]:
    should_abstain = bool(row.get("should_abstain", False))
    raw_tool_calls = msg.get("tool_calls")
    tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []

    if should_abstain:
        abstained = len(tool_calls) == 0
        f1 = 1.0 if abstained else 0.0
        return abstained, f1, abstained, None

    if not tool_calls:
        return False, 0.0, False, False

    first_tc = tool_calls[0]
    func = first_tc.get("function") if isinstance(first_tc, Mapping) else None
    if not isinstance(func, Mapping):
        return False, 0.0, True, False
    fn_name = func.get("name")
    if not isinstance(fn_name, str):
        return False, 0.0, True, False

    raw_args = func.get("arguments")
    if isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return False, 0.0, True, False
        if not isinstance(parsed_args, dict):
            return False, 0.0, True, False
    elif isinstance(raw_args, Mapping):
        parsed_args = dict(raw_args)
    else:
        return False, 0.0, True, False

    tools = row.get("tools")
    schema_ok = False
    if isinstance(tools, list):
        param_schema = _find_tool_parameters(tools, fn_name)
        if param_schema is not None:
            schema_ok = validate_json_against_schema(parsed_args, param_schema)

    expected_tc = row.get("expected_tool_call")
    if isinstance(expected_tc, Mapping) and expected_tc.get("name") == fn_name:
        exp_args = expected_tc.get("arguments")
        if exp_args is None:
            exp_args = {}
        name_match = True
        f1 = compute_field_f1(exp_args, parsed_args)
    else:
        name_match = False
        f1 = 0.0

    return schema_ok, f1, True, name_match


def evaluate_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Sequence[Any] | Mapping[str, Any],
) -> dict[str, Any]:
    """Score predictions against eval rows with parity to `gw-cli eval`.

    Returns dict with `sample_count`, `schema_pass_rate`, `field_f1`,
    `abstention_accuracy`, `tool_accuracy`, and `errors`.
    """
    if not rows:
        raise ValueError("rows must not be empty")

    row_ids = {str(row["id"]) for row in rows if row.get("id") is not None}
    pred_by_id: dict[str, Any] = {}
    pred_list: Sequence[Any] | None = None
    if isinstance(predictions, Mapping):
        pred_by_id = dict(predictions)
    else:
        pred_list = predictions
        has_matching_row_id = bool(row_ids) and any(
            isinstance(p, Mapping) and isinstance(p.get("id"), str) and p["id"] in row_ids
            for p in pred_list
        )
        all_have_str_id = bool(pred_list) and all(
            isinstance(p, Mapping) and isinstance(p.get("id"), str) for p in pred_list
        )
        if has_matching_row_id or (len(pred_list) != len(rows) and all_have_str_id):
            pred_by_id = {
                p["id"]: p
                for p in pred_list
                if isinstance(p, Mapping) and isinstance(p.get("id"), str)
            }
            pred_list = None

    schema_passes = 0
    f1_sum = 0.0
    abstention_corrects = 0
    tool_total = 0
    tool_matches = 0
    errors = 0

    for idx, row in enumerate(rows):
        task_type = str(row.get("task_type") or "json_extract")
        row_id = row.get("id")
        if pred_list is not None:
            pred = pred_list[idx] if idx < len(pred_list) else None
        else:
            pred = pred_by_id.get(str(row_id)) if row_id is not None else None

        msg = _extract_message_from_prediction(pred, task_type)
        if msg is None:
            errors += 1
            if task_type == "tool_call" and not row.get("should_abstain", False):
                tool_total += 1
            continue

        if task_type == "tool_call":
            schema_ok, f1, abstention_ok, maybe_tool_match = _evaluate_tool_call_response(row, msg)
            if schema_ok:
                schema_passes += 1
            if abstention_ok:
                abstention_corrects += 1
            if maybe_tool_match is not None:
                tool_total += 1
                if maybe_tool_match:
                    tool_matches += 1
            f1_sum += f1
        else:
            schema_ok, f1, abstention_ok = _evaluate_json_extract_response(row, msg)
            if schema_ok:
                schema_passes += 1
            if abstention_ok:
                abstention_corrects += 1
            f1_sum += f1

    n = len(rows)
    schema_pass_rate = round(schema_passes / n, 4)
    field_f1 = round(f1_sum / n, 4)
    abstention_accuracy = round(abstention_corrects / n, 4)
    tool_accuracy = 1.0 if tool_total == 0 else round(tool_matches / tool_total, 4)

    return {
        "sample_count": n,
        "schema_pass_rate": schema_pass_rate,
        "field_f1": field_f1,
        "abstention_accuracy": abstention_accuracy,
        "tool_accuracy": tool_accuracy,
        "errors": errors,
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP 30x redirects so Authorization headers never leak."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Mapping[str, Any],
        newurl: str,
    ) -> Any:
        if fp is not None:
            fp.close()
        raise RuntimeError(f"HTTP redirects are disallowed (HTTP {code} -> {newurl})")

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Mapping[str, Any],
    ) -> Any:
        if fp is not None:
            fp.close()
        location = headers.get("Location") or headers.get("location") or "<missing>"
        raise RuntimeError(f"HTTP redirects are disallowed (HTTP {code} -> {location})")

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def validate_http_post_url(url: str, *, allow_loopback_http: bool = True) -> str:
    """Validate an HTTP(S) POST endpoint URL, rejecting userinfo, query/fragment, and remote http://."""
    raw = url.strip()
    parts = urllib.parse.urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme {parts.scheme!r}; expected http or https")
    if not parts.hostname or not parts.netloc:
        raise ValueError(f"URL must include a valid hostname: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URL must not contain embedded userinfo credentials")
    if parts.query or parts.fragment:
        raise ValueError("URL must not contain query parameters or fragments")

    host = parts.hostname.lower()
    if scheme == "http" and (not allow_loopback_http or host not in _LOOPBACK_HOSTS):
        raise ValueError(
            f"Plaintext http:// is disallowed for non-loopback host {parts.hostname!r}"
        )
    return raw


def _compute_retry_delay_s(
    attempt: int,
    retry_backoff_s: float,
    retry_after_raw: str | None = None,
) -> float:
    """Compute bounded retry delay, honoring numeric Retry-After when provided."""
    if isinstance(retry_after_raw, str) and retry_after_raw.strip():
        try:
            parsed = float(retry_after_raw.strip())
        except ValueError:
            parsed = float("nan")
        if math.isfinite(parsed) and parsed >= 0.0:
            return min(parsed, _MAX_RETRY_DELAY_S)
    return min(float(retry_backoff_s) * (2**attempt), _MAX_RETRY_DELAY_S)


def _validate_http_request_args(
    url: str,
    *,
    timeout_s: float,
    max_response_bytes: int,
    allow_loopback_http: bool,
    max_retries: int,
    retry_backoff_s: float,
) -> str:
    target_url = validate_http_post_url(url, allow_loopback_http=allow_loopback_http)
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0.0
    ):
        raise ValueError(f"timeout_s must be a finite number > 0, got {timeout_s!r}")
    if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or max_response_bytes < 1:
        raise ValueError(
            f"max_response_bytes must be a positive integer, got {max_response_bytes!r}"
        )
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}")
    if (
        isinstance(retry_backoff_s, bool)
        or not isinstance(retry_backoff_s, (int, float))
        or not math.isfinite(float(retry_backoff_s))
        or float(retry_backoff_s) < 0.0
    ):
        raise ValueError(f"retry_backoff_s must be a finite number >= 0, got {retry_backoff_s!r}")
    return target_url


class PooledHttpClient:
    """Thread-safe connection-pooled HTTP(S) client (lazy httpx.Client with stdlib http.client fallback)."""

    def __init__(
        self,
        *,
        timeout_s: float = 60.0,
        max_connections: int = 32,
        max_keepalive_connections: int = 16,
        keepalive_expiry: float = 60.0,
    ) -> None:
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._local = threading.local()
        self._stdlib_conns: list[http.client.HTTPConnection] = []
        self._closed = False
        self._httpx_mod: Any = None
        self._httpx_client: Any = None

        try:
            import httpx

            self._httpx_mod = httpx
            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(
                    connect=min(10.0, self._timeout_s),
                    read=self._timeout_s,
                    write=30.0,
                    pool=10.0,
                )
                if hasattr(httpx, "Timeout")
                else self._timeout_s,
                "follow_redirects": False,
            }
            if hasattr(httpx, "Limits"):
                client_kwargs["limits"] = httpx.Limits(
                    max_connections=max_connections,
                    max_keepalive_connections=max_keepalive_connections,
                    keepalive_expiry=keepalive_expiry,
                )
            self._httpx_client = httpx.Client(**client_kwargs)
        except ImportError:
            self._httpx_mod = None
            self._httpx_client = None

    def __enter__(self) -> PooledHttpClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            httpx_client = self._httpx_client
            self._httpx_client = None
            conns = list(self._stdlib_conns)
            self._stdlib_conns.clear()
        if httpx_client is not None:
            httpx_client.close()
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass

    def _get_stdlib_conn(
        self,
        scheme: str,
        host: str,
        port: int,
        timeout_s: float,
    ) -> tuple[http.client.HTTPConnection, bool]:
        conns_map: dict[tuple[str, str, int], http.client.HTTPConnection] | None = getattr(
            self._local, "conns", None
        )
        if conns_map is None:
            conns_map = {}
            self._local.conns = conns_map
        key = (scheme, host, port)
        existing = conns_map.get(key)
        if existing is not None:
            existing.timeout = timeout_s
            if existing.sock is not None:
                try:
                    existing.sock.settimeout(timeout_s)
                except OSError:
                    pass
            return existing, True
        conn_cls = (
            http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=timeout_s)
        conns_map[key] = conn
        with self._lock:
            if not self._closed:
                self._stdlib_conns.append(conn)
        return conn, False

    def _drop_stdlib_conn(
        self,
        scheme: str,
        host: str,
        port: int,
        conn: http.client.HTTPConnection,
    ) -> None:
        conns_map: dict[tuple[str, str, int], http.client.HTTPConnection] | None = getattr(
            self._local, "conns", None
        )
        if conns_map is not None and conns_map.get((scheme, host, port)) is conn:
            conns_map.pop((scheme, host, port), None)
        try:
            conn.close()
        except OSError:
            pass

    def _stdlib_open_post(
        self,
        target_url: str,
        body: bytes,
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, str, str, int]:
        parts = urllib.parse.urlsplit(target_url)
        scheme = parts.scheme.lower()
        host = parts.hostname or ""
        port = parts.port or (443 if scheme == "https" else 80)
        path = parts.path or "/"

        for retry_stale in (True, False):
            conn, reused = self._get_stdlib_conn(scheme, host, port, timeout_s)
            try:
                conn.request("POST", path, body=body, headers=dict(headers))
                resp = conn.getresponse()
                return conn, resp, scheme, host, port
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                self._drop_stdlib_conn(scheme, host, port, conn)
                if reused and retry_stale:
                    continue
                raise

        raise RuntimeError(f"HTTP request to {target_url} failed")

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
        allow_loopback_http: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        max_retries: int = 0,
        retry_backoff_s: float = 1.0,
    ) -> dict[str, Any]:
        """POST JSON via pooled HTTP connection with redirect blocking, size cap, and retries."""
        target_url = _validate_http_request_args(
            url,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
            allow_loopback_http=allow_loopback_http,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
        )
        body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_HTTP_USER_AGENT,
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[str(k)] = str(v)
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        raw_text = ""
        if self._httpx_client is not None:
            httpx = self._httpx_mod
            httpx_retry_excs = tuple(
                c
                for c in (
                    getattr(httpx, "TimeoutException", None),
                    getattr(httpx, "TransportError", None),
                    TimeoutError,
                )
                if isinstance(c, type) and issubclass(c, BaseException)
            )
            httpx_err_excs = tuple(
                c
                for c in (
                    getattr(httpx, "HTTPError", None),
                    UnicodeDecodeError,
                    OSError,
                )
                if isinstance(c, type) and issubclass(c, BaseException)
            )
            for attempt in range(max_retries + 1):
                retry_delay_s: float | None = None
                try:
                    with self._httpx_client.stream(
                        "POST",
                        target_url,
                        content=body,
                        headers=headers,
                        timeout=float(timeout_s),
                    ) as resp:
                        if 300 <= resp.status_code < 400:
                            location = resp.headers.get("location") or "<missing>"
                            raise RuntimeError(
                                f"HTTP redirects are disallowed (HTTP {resp.status_code} -> {location})"
                            )
                        chunks = bytearray()
                        for chunk in resp.iter_bytes():
                            chunks.extend(chunk)
                            if len(chunks) > max_response_bytes:
                                if resp.status_code >= 400:
                                    break
                                raise RuntimeError(
                                    f"HTTP response from {target_url} exceeded max_response_bytes ({max_response_bytes})"
                                )
                        raw_bytes = bytes(chunks)
                        if resp.status_code >= 400:
                            err_body = raw_bytes[:max_response_bytes].decode("utf-8", errors="replace")
                            if resp.status_code in _TRANSIENT_HTTP_STATUS_CODES and attempt < max_retries:
                                retry_after_raw = resp.headers.get("retry-after")
                                retry_delay_s = _compute_retry_delay_s(
                                    attempt, float(retry_backoff_s), retry_after_raw
                                )
                            else:
                                raise RuntimeError(f"HTTP {resp.status_code} from {target_url}: {err_body}")
                        else:
                            raw_text = raw_bytes.decode("utf-8")
                            break
                except httpx_retry_excs as exc:
                    if attempt < max_retries:
                        retry_delay_s = _compute_retry_delay_s(attempt, float(retry_backoff_s))
                    else:
                        raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc
                except httpx_err_excs as exc:
                    raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc

                if retry_delay_s is not None:
                    if retry_delay_s > 0.0:
                        time.sleep(retry_delay_s)
                    continue
        else:
            for attempt in range(max_retries + 1):
                conn: http.client.HTTPConnection | None = None
                scheme = host = ""
                port = 0
                try:
                    conn, resp, scheme, host, port = self._stdlib_open_post(
                        target_url, body, headers, float(timeout_s)
                    )
                    if 300 <= resp.status < 400:
                        location = resp.getheader("Location") or "<missing>"
                        self._drop_stdlib_conn(scheme, host, port, conn)
                        raise RuntimeError(
                            f"HTTP redirects are disallowed (HTTP {resp.status} -> {location})"
                        )
                    raw_bytes = resp.read(max_response_bytes + 1)
                    if resp.will_close:
                        self._drop_stdlib_conn(scheme, host, port, conn)
                    if resp.status >= 400:
                        err_body = raw_bytes[:max_response_bytes].decode("utf-8", errors="replace")
                        if resp.status in _TRANSIENT_HTTP_STATUS_CODES and attempt < max_retries:
                            retry_after_raw = resp.getheader("Retry-After")
                            delay_s = _compute_retry_delay_s(
                                attempt, float(retry_backoff_s), retry_after_raw
                            )
                            if delay_s > 0.0:
                                time.sleep(delay_s)
                            continue
                        raise RuntimeError(f"HTTP {resp.status} from {target_url}: {err_body}")
                    if len(raw_bytes) > max_response_bytes:
                        raise RuntimeError(
                            f"HTTP response from {target_url} exceeded max_response_bytes ({max_response_bytes})"
                        )
                    raw_text = raw_bytes.decode("utf-8")
                    break
                except (TimeoutError, OSError) as exc:
                    if conn is not None:
                        self._drop_stdlib_conn(scheme, host, port, conn)
                    if attempt < max_retries:
                        delay_s = _compute_retry_delay_s(attempt, float(retry_backoff_s))
                        if delay_s > 0.0:
                            time.sleep(delay_s)
                        continue
                    raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc
                except (http.client.HTTPException, UnicodeDecodeError) as exc:
                    if conn is not None:
                        self._drop_stdlib_conn(scheme, host, port, conn)
                    raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc

        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Endpoint {target_url} returned non-object JSON")
        return parsed

    def post_sse_lines(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_response_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
        allow_loopback_http: bool = True,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Iterator[str]:
        """POST JSON and yield SSE response lines via pooled HTTP connection."""
        target_url = _validate_http_request_args(
            url,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
            allow_loopback_http=allow_loopback_http,
            max_retries=0,
            retry_backoff_s=0.0,
        )
        body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": DEFAULT_HTTP_USER_AGENT,
        }
        if extra_headers:
            for k, v in extra_headers.items():
                headers[str(k)] = str(v)
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        if self._httpx_client is not None:
            httpx = self._httpx_mod
            httpx_err_excs = tuple(
                c
                for c in (
                    getattr(httpx, "HTTPError", None),
                    UnicodeDecodeError,
                    OSError,
                    TimeoutError,
                )
                if isinstance(c, type) and issubclass(c, BaseException)
            )
            try:
                with self._httpx_client.stream(
                    "POST",
                    target_url,
                    content=body,
                    headers=headers,
                    timeout=float(timeout_s),
                ) as resp:
                    if 300 <= resp.status_code < 400:
                        location = resp.headers.get("location") or "<missing>"
                        raise RuntimeError(
                            f"HTTP redirects are disallowed (HTTP {resp.status_code} -> {location})"
                        )
                    if resp.status_code >= 400:
                        err_body = resp.read()[:max_response_bytes].decode("utf-8", errors="replace")
                        raise RuntimeError(f"HTTP {resp.status_code} from {target_url}: {err_body}")
                    seen_bytes = 0
                    for line in resp.iter_lines():
                        seen_bytes += len(line.encode("utf-8")) + 1
                        if seen_bytes > max_response_bytes:
                            raise RuntimeError(
                                f"HTTP response from {target_url} exceeded max_response_bytes ({max_response_bytes})"
                            )
                        yield line
            except httpx_err_excs as exc:
                raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc
            return

        conn: http.client.HTTPConnection | None = None
        scheme = host = ""
        port = 0
        completed = False
        try:
            conn, resp, scheme, host, port = self._stdlib_open_post(
                target_url, body, headers, float(timeout_s)
            )
            if 300 <= resp.status < 400:
                location = resp.getheader("Location") or "<missing>"
                self._drop_stdlib_conn(scheme, host, port, conn)
                raise RuntimeError(
                    f"HTTP redirects are disallowed (HTTP {resp.status} -> {location})"
                )
            if resp.status >= 400:
                err_bytes = resp.read(max_response_bytes + 1)
                err_body = err_bytes[:max_response_bytes].decode("utf-8", errors="replace")
                if resp.will_close:
                    self._drop_stdlib_conn(scheme, host, port, conn)
                raise RuntimeError(f"HTTP {resp.status} from {target_url}: {err_body}")

            seen_bytes = 0
            while True:
                raw_line = resp.readline(max_response_bytes + 1)
                if not raw_line:
                    break
                seen_bytes += len(raw_line)
                if seen_bytes > max_response_bytes:
                    raise RuntimeError(
                        f"HTTP response from {target_url} exceeded max_response_bytes ({max_response_bytes})"
                    )
                yield raw_line.decode("utf-8").rstrip("\r\n")
            completed = True
            if resp.will_close:
                self._drop_stdlib_conn(scheme, host, port, conn)
        except (http.client.HTTPException, UnicodeDecodeError, TimeoutError, OSError) as exc:
            if conn is not None:
                self._drop_stdlib_conn(scheme, host, port, conn)
            raise RuntimeError(f"HTTP request to {target_url} failed: {exc}") from exc
        finally:
            if not completed and conn is not None:
                self._drop_stdlib_conn(scheme, host, port, conn)


def safe_http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    max_response_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    allow_loopback_http: bool = True,
    extra_headers: Mapping[str, str] | None = None,
    max_retries: int = 0,
    retry_backoff_s: float = 1.0,
    client: PooledHttpClient | None = None,
) -> dict[str, Any]:
    """POST JSON safely with redirect blocking, size cap, User-Agent, and optional transient retries."""
    if client is not None:
        return client.post_json(
            url,
            payload,
            api_key=api_key,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
            allow_loopback_http=allow_loopback_http,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
        )
    with PooledHttpClient(timeout_s=float(timeout_s)) as tmp_client:
        return tmp_client.post_json(
            url,
            payload,
            api_key=api_key,
            timeout_s=timeout_s,
            max_response_bytes=max_response_bytes,
            allow_loopback_http=allow_loopback_http,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff_s=retry_backoff_s,
        )


def extract_sft_messages(
    row: Mapping[str, Any],
    *,
    require_assistant: bool = True,
) -> list[dict[str, Any]]:
    """Extract chat messages from standard `messages` or flywheel `input_redacted_json`+`output_json`."""
    messages: list[dict[str, Any]] = []
    raw_messages = row.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if isinstance(msg, Mapping):
                messages.append(dict(msg))
    elif "input_redacted_json" in row:
        redacted = row.get("input_redacted_json")
        if isinstance(redacted, str):
            try:
                redacted = json.loads(redacted)
            except json.JSONDecodeError:
                redacted = [{"role": "user", "content": redacted}]
        if isinstance(redacted, list):
            for msg in redacted:
                if isinstance(msg, Mapping):
                    messages.append(dict(msg))
        elif isinstance(redacted, Mapping):
            if isinstance(redacted.get("messages"), list):
                messages.extend(dict(m) for m in redacted["messages"] if isinstance(m, Mapping))
            elif "role" in redacted and "content" in redacted:
                messages.append(dict(redacted))
            else:
                prompt_text = extract_prompt_text({"input_redacted_json": redacted})
                if prompt_text:
                    messages.append({"role": "user", "content": prompt_text})

        if "output_json" in row and row.get("output_json") is not None:
            out_val = row.get("output_json")
            if isinstance(out_val, str):
                out_text = out_val
            elif isinstance(out_val, (Mapping, list)):
                out_text = json.dumps(out_val, ensure_ascii=False)
            else:
                out_text = str(out_val)
            if out_text.strip():
                messages.append({"role": "assistant", "content": out_text})

    if not messages:
        raise ValueError(
            "SFT record must contain non-empty 'messages' or flywheel 'input_redacted_json'"
        )

    if require_assistant:
        has_assistant = any(
            m.get("role") == "assistant"
            and (
                (isinstance(m.get("content"), str) and bool(m["content"].strip()))
                or bool(m.get("tool_calls"))
            )
            for m in messages
        )
        if not has_assistant:
            raise ValueError("SFT record is missing a non-empty assistant turn")

    return messages


def _parse_tool_arguments_dict(raw_args: Any) -> dict[str, Any]:
    """Coerce OpenAI JSON-string tool arguments into a mapping for Jinja chat templates."""
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            pass
        return {"_raw": raw_args}
    if raw_args is not None:
        return {"_raw": raw_args}
    return {}


def _normalize_messages_for_chat_template(messages: Any) -> Any:
    """Return a copy of chat messages with mapping ``tool_calls[].function.arguments``.

    Qwen3.5 Jinja templates iterate ``tool_call.arguments|items``, which raises
    ``TypeError: Can only get item pairs from a mapping`` if OpenAI JSON-string
    arguments are passed verbatim.
    """
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return messages

    normalized: list[Any] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            normalized.append(copy.deepcopy(msg))
            continue
        msg_copy = copy.deepcopy(dict(msg))
        raw_tcs = msg_copy.get("tool_calls")
        if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes)):
            tcs_copy: list[Any] = []
            for tc in raw_tcs:
                if not isinstance(tc, Mapping):
                    tcs_copy.append(tc)
                    continue
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, Mapping):
                    fn_copy = dict(fn)
                    if "arguments" in fn_copy:
                        fn_copy["arguments"] = _parse_tool_arguments_dict(fn_copy.get("arguments"))
                    tc_copy["function"] = fn_copy
                elif "arguments" in tc_copy:
                    tc_copy["arguments"] = _parse_tool_arguments_dict(tc_copy.get("arguments"))
                tcs_copy.append(tc_copy)
            msg_copy["tool_calls"] = tcs_copy
        normalized.append(msg_copy)
    return normalized


def apply_chat_template_no_thinking(
    tokenizer: Any,
    messages: Any,
    *,
    tokenize: bool = False,
    add_generation_prompt: bool = False,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> Any:
    """Render chat messages while disabling Qwen3.5 thinking mode when supported."""
    normalized_messages = _normalize_messages_for_chat_template(messages)
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        params = inspect.signature(tokenizer.apply_chat_template).parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        accepts_thinking = "enable_thinking" in params or accepts_var_kw
        accepts_tools = "tools" in params or accepts_var_kw
    except (TypeError, ValueError):
        accepts_thinking = True
        accepts_tools = bool(tools)

    if tools and accepts_tools:
        kwargs["tools"] = [copy.deepcopy(dict(t)) for t in tools]
    if accepts_thinking:
        kwargs["enable_thinking"] = False

    def _is_kwarg_type_error(exc: TypeError) -> bool:
        msg = str(exc).lower()
        return (
            "unexpected" in msg
            or "keyword argument" in msg
            or "multiple values" in msg
        )

    while True:
        try:
            return tokenizer.apply_chat_template(normalized_messages, **kwargs)
        except TypeError as exc:
            if not _is_kwarg_type_error(exc):
                raise
            msg_lower = str(exc).lower()
            if "tools" in kwargs and ("tools" in msg_lower or "enable_thinking" not in kwargs):
                kwargs.pop("tools", None)
            elif "enable_thinking" in kwargs:
                kwargs.pop("enable_thinking", None)
            elif "tools" in kwargs:
                kwargs.pop("tools", None)
            else:
                raise


def filter_supported_kwargs(fn_or_cls: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter ``kwargs`` to parameters accepted by ``fn_or_cls`` via ``inspect.signature``."""
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn_or_cls).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def build_sft_config(
    sft_config_cls: Any,
    *,
    max_seq_length: int,
    optional_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiate TRL SFTConfig dynamically handling `max_length` vs `max_seq_length`."""
    params = inspect.signature(sft_config_cls).parameters
    cfg_kwargs = dict(kwargs)
    if optional_kwargs:
        cfg_kwargs.update(filter_supported_kwargs(sft_config_cls, optional_kwargs))
    if "max_length" in params:
        cfg_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        cfg_kwargs["max_seq_length"] = max_seq_length
    else:
        cfg_kwargs["max_length"] = max_seq_length
    return sft_config_cls(**cfg_kwargs)


def _assert_contained_non_symlink(path: Path, resolved_root: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"Symlinks are not allowed inside adapter directory: {path}")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes adapter directory {resolved_root}: {path}")
    return resolved


def validate_safetensors_header(weights_path: Path, file_size: int) -> dict[str, Any]:
    """Validate safetensors binary header length, JSON structure, dtypes, shapes, and byte offsets."""
    if file_size < 8:
        raise ValueError("adapter_model.safetensors is too small to contain a valid header")

    with weights_path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Failed to read 8-byte safetensors header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header length {header_len}; expected 1..{MAX_SAFETENSORS_HEADER_BYTES}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"Safetensors header length ({header_len}) exceeds file size ({file_size})"
            )
        raw_header = handle.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError("Truncated safetensors header")

    try:
        header_obj = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header: {exc}") from exc

    if not isinstance(header_obj, dict):
        raise ValueError("Safetensors header must decode to a JSON object")

    tensor_entries = [(k, v) for k, v in header_obj.items() if k != "__metadata__"]
    if not tensor_entries:
        raise ValueError("Safetensors header must contain at least one tensor entry")

    data_section_len = file_size - 8 - header_len
    intervals: list[tuple[int, int, str]] = []

    for name, meta in tensor_entries:
        if not isinstance(meta, dict):
            raise ValueError(f"Safetensors tensor entry {name!r} must be an object")

        dtype = meta.get("dtype")
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Safetensors tensor {name!r} has unsupported dtype {dtype!r}")

        shape = meta.get("shape")
        if not isinstance(shape, list) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
        ):
            raise ValueError(f"Safetensors tensor {name!r} has invalid shape {shape!r}")

        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Safetensors tensor {name!r} must have 2-element data_offsets")
        begin, end = offsets
        if (
            isinstance(begin, bool)
            or not isinstance(begin, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
        ):
            raise ValueError(f"Safetensors tensor {name!r} data_offsets must be integers")
        if begin < 0 or end < begin or end > data_section_len:
            raise ValueError(
                f"Safetensors tensor {name!r} data_offsets [{begin}, {end}] out of bounds "
                f"(0..{data_section_len})"
            )

        expected_bytes = math.prod(shape) * SAFETENSORS_DTYPE_BYTES[dtype]
        if expected_bytes != (end - begin):
            raise ValueError(
                f"Safetensors tensor {name!r} byte length {end - begin} does not match "
                f"shape {shape} * {dtype} ({expected_bytes})"
            )
        intervals.append((begin, end, name))

    intervals.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(intervals)):
        prev_begin, prev_end, prev_name = intervals[idx - 1]
        cur_begin, cur_end, cur_name = intervals[idx]
        if cur_begin < prev_end:
            raise ValueError(
                f"Overlapping safetensors data_offsets between {prev_name!r} [{prev_begin}, {prev_end}] "
                f"and {cur_name!r} [{cur_begin}, {cur_end}]"
            )

    return {"tensor_count": len(tensor_entries), "header_bytes": header_len}


def validate_cf_byo_lora_adapter(
    adapter_dir: Path | str,
    base_model: str = DEFAULT_CF_BASE_MODEL,
) -> dict[str, Any]:
    """Validate an exported LoRA adapter directory and target Cloudflare base model."""
    resolved_base = base_model.strip()
    if resolved_base not in SUPPORTED_CF_BASE_MODELS:
        raise ValueError(
            f"Unsupported CF BYO-LoRA base model {resolved_base!r}; supported: "
            f"{sorted(SUPPORTED_CF_BASE_MODELS)}"
        )

    root = Path(adapter_dir)
    if root.is_symlink():
        raise ValueError(f"Adapter directory must not be a symlink: {root}")
    if not root.is_dir():
        raise ValueError(f"Adapter directory does not exist: {root}")
    resolved_root = root.resolve(strict=True)

    config_path = root / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing required adapter_config.json in {root}")
    resolved_config = _assert_contained_non_symlink(config_path, resolved_root)

    try:
        config = json.loads(resolved_config.read_text(encoding="utf-8"))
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

    lora_alpha = config.get("lora_alpha")
    if (
        isinstance(lora_alpha, bool)
        or not isinstance(lora_alpha, (int, float))
        or not math.isfinite(float(lora_alpha))
        or lora_alpha <= 0
    ):
        raise ValueError(
            f"CF BYO-LoRA requires positive finite lora_alpha, got {lora_alpha!r}"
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

    allowed_types = SUPPORTED_CF_BASE_MODELS[resolved_base]
    if model_type not in allowed_types:
        raise ValueError(
            f"Adapter model_type {model_type!r} is incompatible with CF base model "
            f"{resolved_base!r} (expected {sorted(allowed_types)})"
        )

    weights_path = root / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise ValueError(f"Missing required adapter_model.safetensors in {root}")
    resolved_weights = _assert_contained_non_symlink(weights_path, resolved_root)
    weights_size = resolved_weights.stat().st_size
    if weights_size <= 0:
        raise ValueError(f"adapter_model.safetensors in {root} must not be empty")
    safetensors_info = validate_safetensors_header(resolved_weights, weights_size)

    files_info: list[dict[str, Any]] = []
    total_bytes = 0
    for entry in sorted(root.rglob("*")):
        resolved_entry = _assert_contained_non_symlink(entry, resolved_root)
        if resolved_entry.is_file():
            size = resolved_entry.stat().st_size
            total_bytes += size
            files_info.append(
                {
                    "path": resolved_entry.relative_to(resolved_root).as_posix(),
                    "bytes": size,
                }
            )

    if total_bytes >= CF_BYO_LORA_MAX_BYTES:
        raise ValueError(
            f"CF BYO-LoRA adapter total size ({total_bytes} bytes) exceeds limit "
            f"(< {CF_BYO_LORA_MAX_BYTES} bytes)"
        )

    weights_sha256 = sha256_file(resolved_weights)
    return {
        "valid": True,
        "adapter_dir": str(resolved_root),
        "base_model": resolved_base,
        "model_type": model_type,
        "r": rank,
        "lora_alpha": lora_alpha,
        "quantization": "none",
        "tensor_count": safetensors_info["tensor_count"],
        "adapter_safetensors_bytes": weights_size,
        "adapter_safetensors_sha256": weights_sha256,
        "total_bytes": total_bytes,
        "files": files_info,
    }
