"""Cloudflare Workers AI BYO-LoRA validator & uploader (0 ms cold-start student).

Validates exported LoRA adapter directories against Cloudflare Workers AI
BYO-LoRA constraints:
  - Unquantized (``quantization == "none"`` or unset, no ``quantization_config``,
    ``load_in_4bit``/``load_in_8bit`` falsy)
  - Rank ``1 <= r <= 32`` and positive finite ``lora_alpha``
  - ``model_type`` in ``{"mistral", "gemma", "gemma2", "llama"}``
  - Supported CF base model:
      * ``@cf/mistral/mistral-7b-instruct-v0.2-lora``
      * ``@cf/google/gemma-2b-it-lora``
      * ``@cf/google/gemma-7b-it-lora``
      * ``@cf/meta/llama-2-7b-chat-hf-lora``
  - Non-empty, structurally valid ``adapter_model.safetensors`` (valid 8-byte
    header length + JSON tensor metadata), no symlinks or directory escapes,
    and total directory size ``< 300 MB``

Zero top-level third-party imports (``httpx`` is imported lazily only for live
uploads) so ``--dry-run`` and offline unit tests run with stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CF_BYO_LORA_MODEL_TYPES = frozenset({"mistral", "gemma", "gemma2", "llama"})
CF_BYO_LORA_MAX_RANK = 32
CF_BYO_LORA_MAX_BYTES = 300 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024
ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

SUPPORTED_CF_BASE_MODELS: dict[str, frozenset[str]] = {
    "@cf/mistral/mistral-7b-instruct-v0.2-lora": frozenset({"mistral"}),
    "@cf/google/gemma-2b-it-lora": frozenset({"gemma", "gemma2"}),
    "@cf/google/gemma-7b-it-lora": frozenset({"gemma", "gemma2"}),
    "@cf/meta/llama-2-7b-chat-hf-lora": frozenset({"llama"}),
}
DEFAULT_CF_BASE_MODEL = "@cf/mistral/mistral-7b-instruct-v0.2-lora"
CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using fixed-size streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_account_id(account_id: str) -> str:
    """Validate Cloudflare account ID strictly against path/query injection."""
    resolved = account_id.strip()
    if not ACCOUNT_ID_RE.fullmatch(resolved):
        raise ValueError(
            "Invalid Cloudflare account_id; expected 1-128 alphanumeric/'-'/'_' characters."
        )
    return resolved


def validate_api_base(api_base: str) -> str:
    """Validate Cloudflare API base URL (strict HTTPS, host present, no userinfo)."""
    raw = api_base.strip()
    parts = urlsplit(raw)
    if parts.scheme.lower() != "https":
        raise ValueError(f"api_base must use HTTPS, got {api_base!r}")
    if not parts.hostname or not parts.netloc:
        raise ValueError(f"api_base must include a valid hostname, got {api_base!r}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("api_base must not contain embedded userinfo credentials")
    if parts.query or parts.fragment:
        raise ValueError("api_base must not contain query parameters or fragments")
    return raw.rstrip("/")


def _assert_contained_non_symlink(path: Path, resolved_root: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"Symlinks are not allowed inside adapter directory: {path}")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes adapter directory {resolved_root}: {path}")
    return resolved


def validate_safetensors_header(weights_path: Path, file_size: int) -> dict[str, Any]:
    """Validate safetensors binary header length, JSON structure, and tensor entries."""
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

    for name, meta in tensor_entries:
        if not isinstance(meta, dict):
            raise ValueError(f"Safetensors tensor entry {name!r} must be an object")
        if (
            not isinstance(meta.get("dtype"), str)
            or not meta["dtype"]
            or not isinstance(meta.get("shape"), list)
            or not isinstance(meta.get("data_offsets"), list)
            or len(meta["data_offsets"]) != 2
        ):
            raise ValueError(
                f"Safetensors tensor entry {name!r} must include valid dtype, shape, and data_offsets"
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


def build_upload_manifest(
    adapter_dir: Path | str,
    base_model: str = DEFAULT_CF_BASE_MODEL,
    name: str | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Validate adapter directory and build an upload manifest with SHA-256."""
    validation = validate_cf_byo_lora_adapter(adapter_dir, base_model=base_model)
    resolved_name = (name or Path(adapter_dir).name or "gw-student-lora").strip()
    if not resolved_name:
        raise ValueError("Finetune upload name must not be empty")

    return {
        **validation,
        "name": resolved_name,
        "description": description.strip(),
        "model": validation["base_model"],
    }


def upload_cf_byo_lora(
    adapter_dir: Path | str,
    base_model: str = DEFAULT_CF_BASE_MODEL,
    name: str | None = None,
    description: str = "",
    account_id: str | None = None,
    api_token: str | None = None,
    api_base: str = CLOUDFLARE_API_BASE,
) -> dict[str, Any]:
    """Validate and upload an unquantized LoRA adapter to Cloudflare Workers AI."""
    manifest = build_upload_manifest(
        adapter_dir=adapter_dir,
        base_model=base_model,
        name=name,
        description=description,
    )
    raw_account = (
        account_id
        or os.environ.get("CF_ACCOUNT_ID")
        or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        or ""
    ).strip()
    resolved_token = (
        api_token
        or os.environ.get("CF_API_TOKEN")
        or os.environ.get("CLOUDFLARE_API_TOKEN")
        or ""
    ).strip()
    if not raw_account:
        raise ValueError("Cloudflare account_id (or CF_ACCOUNT_ID) is required for live upload")
    if not resolved_token:
        raise ValueError("Cloudflare api_token (or CF_API_TOKEN) is required for live upload")

    resolved_account = validate_account_id(raw_account)
    validated_base = validate_api_base(api_base)

    resolved_root = Path(manifest["adapter_dir"])
    config_path = _assert_contained_non_symlink(
        resolved_root / "adapter_config.json", resolved_root
    )
    weights_path = _assert_contained_non_symlink(
        resolved_root / "adapter_model.safetensors", resolved_root
    )

    import httpx

    endpoint = f"{validated_base}/accounts/{resolved_account}/ai/finetunes"
    headers = {"Authorization": f"Bearer {resolved_token}"}
    form_data = {
        "model": manifest["base_model"],
        "name": manifest["name"],
        "description": manifest["description"],
    }

    try:
        with (
            config_path.open("rb") as cfg_fp,
            weights_path.open("rb") as weights_fp,
            httpx.Client(timeout=120.0, follow_redirects=False) as client,
        ):
            files = [
                ("files", ("adapter_config.json", cfg_fp, "application/json")),
                ("files", ("adapter_model.safetensors", weights_fp, "application/octet-stream")),
            ]
            response = client.post(endpoint, headers=headers, data=form_data, files=files)
            response.raise_for_status()
            body = response.json()
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError)):
            raise
        raise RuntimeError(f"Cloudflare BYO-LoRA upload request failed: {exc}") from exc

    if not isinstance(body, Mapping) or not body.get("success"):
        raise RuntimeError(f"Cloudflare BYO-LoRA upload failed: {body!r}")
    result = body.get("result")
    finetune_id = result.get("id") if isinstance(result, Mapping) else None
    return {
        "dry_run": False,
        "finetune_id": finetune_id,
        "endpoint": endpoint,
        "manifest": manifest,
        "response": body,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and upload a Cloudflare Workers AI BYO-LoRA adapter."
    )
    parser.add_argument("--adapter-dir", required=True, help="Directory with adapter_config.json & adapter_model.safetensors")
    parser.add_argument(
        "--base-model",
        default=DEFAULT_CF_BASE_MODEL,
        help=f"Cloudflare supported -lora base model (default: {DEFAULT_CF_BASE_MODEL})",
    )
    parser.add_argument("--name", default=None, help="Finetune adapter name in Cloudflare")
    parser.add_argument("--description", default="", help="Optional finetune description")
    parser.add_argument("--account-id", default=None, help="Cloudflare Account ID (or CF_ACCOUNT_ID env)")
    parser.add_argument("--api-token", default=None, help="Cloudflare API Token (or CF_API_TOKEN env)")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate adapter and print upload manifest + SHA-256 without network calls.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.dry_run:
            manifest = build_upload_manifest(
                adapter_dir=args.adapter_dir,
                base_model=args.base_model,
                name=args.name,
                description=args.description,
            )
            payload: dict[str, Any] = {"dry_run": True, **manifest}
        else:
            payload = upload_cf_byo_lora(
                adapter_dir=args.adapter_dir,
                base_model=args.base_model,
                name=args.name,
                description=args.description,
                account_id=args.account_id,
                api_token=args.api_token,
            )

        rendered = json.dumps(payload, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
