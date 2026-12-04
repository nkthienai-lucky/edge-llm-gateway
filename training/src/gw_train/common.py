"""Shared dataset I/O, anti-leakage filtering, JSON Schema validation, and eval scoring."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_SCHEMA_DEPTH = 16
DEFAULT_SIMILARITY_THRESHOLD = 0.85

_WHITESPACE_RE = re.compile(r"\s+")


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
    all_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        text = _message_content_to_text(msg.get("content"))
        if not text:
            continue
        all_parts.append(text)
        if msg.get("role") == "user":
            user_parts.append(text)
    selected = user_parts if user_parts else all_parts
    return "\n".join(selected)


def extract_prompt_text(sample: Mapping[str, Any]) -> str:
    """Extract the user prompt string from an SFT, DPO, eval, or flywheel sample."""
    messages = sample.get("messages")
    if isinstance(messages, list):
        extracted = _extract_from_messages(messages)
        if extracted:
            return extracted

    prompt = sample.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        extracted = _extract_from_messages(prompt)
        if extracted:
            return extracted

    redacted = sample.get("input_redacted_json")
    if isinstance(redacted, str):
        try:
            redacted = json.loads(redacted)
        except json.JSONDecodeError:
            return redacted
    if isinstance(redacted, list):
        return _extract_from_messages(redacted)
    if isinstance(redacted, Mapping):
        return extract_prompt_text(redacted)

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


def _build_fingerprint(raw_text: str) -> tuple[str, str, set[str], set[str]]:
    norm = normalize_prompt_text(raw_text)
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
        if max(char_sim, tok_sim) >= threshold:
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

    Checks exact normalized SHA-256 hash AND character 3-gram / token Jaccard similarity
    (>= similarity_threshold) against `held_out_path`, plus deduplicates internal repeats.
    """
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

    choices = pred.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping) and isinstance(first.get("message"), Mapping):
            return dict(first["message"])

    if any(k in pred for k in ("content", "tool_calls", "refusal")):
        return dict(pred)

    if task_type == "tool_call":
        if isinstance(pred.get("name"), str):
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
        return {"tool_calls": []}

    return {"content": json.dumps(dict(pred), ensure_ascii=False)}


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

    pred_by_id: dict[str, Any] = {}
    pred_list: Sequence[Any] | None = None
    if isinstance(predictions, Mapping):
        pred_by_id = dict(predictions)
    else:
        pred_list = predictions
        if len(pred_list) != len(rows) and all(
            isinstance(p, Mapping) and isinstance(p.get("id"), str) for p in pred_list
        ):
            pred_by_id = {p["id"]: p for p in pred_list}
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
