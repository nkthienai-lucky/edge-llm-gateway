"""Offline unit tests for serving/ (Modal vLLM GPU Snapshots + CF BYO-LoRA uploader)."""

from __future__ import annotations

import ast
import asyncio
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

SERVING_DIR = Path(__file__).resolve().parents[1]
STDLIB_MODULES = sys.stdlib_module_names


def _build_minimal_safetensors(
    tensor_name: str = "lora_A.weight",
    dtype: str = "F16",
    shape: tuple[int, ...] = (16, 8),
    pad_total_size: int | None = None,
) -> bytes:
    """Build a valid minimal safetensors binary buffer with an 8-byte header length."""
    num_elems = 1
    for dim in shape:
        num_elems *= dim
    byte_len = num_elems * 2  # F16 = 2 bytes
    header = {
        tensor_name: {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [0, byte_len],
        }
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<Q", len(header_bytes))
    payload = b"\x00" * byte_len
    blob = prefix + header_bytes + payload
    if pad_total_size is not None and pad_total_size > len(blob):
        blob += b"\x00" * (pad_total_size - len(blob))
    return blob


def _write_adapter_dir(
    root: Path,
    cfg: dict[str, Any],
    weights_bytes: bytes | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if weights_bytes is not None:
        (root / "adapter_model.safetensors").write_bytes(weights_bytes)
    return root


class ServingSpecTests(unittest.TestCase):
    def test_zero_top_level_third_party_imports(self) -> None:
        for filename in ("modal_vllm.py", "cf_byo_lora_upload.py"):
            source = (SERVING_DIR / filename).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=filename)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        self.assertIn(
                            root_pkg,
                            STDLIB_MODULES,
                            f"{filename} has top-level third-party import {alias.name!r}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.module is None:
                        continue
                    root_pkg = node.module.split(".")[0]
                    self.assertIn(
                        root_pkg,
                        STDLIB_MODULES,
                        f"{filename} has top-level third-party import from {node.module!r}",
                    )
                elif isinstance(node, ast.Try):
                    for inner in node.body:
                        if isinstance(inner, ast.Import):
                            for alias in inner.names:
                                self.assertEqual(alias.name.split(".")[0], "modal")
                        elif isinstance(inner, ast.ImportFrom) and inner.module:
                            self.assertEqual(inner.module.split(".")[0], "modal")

    def test_get_serving_spec_and_dry_run_cli(self) -> None:
        import modal_vllm

        spec = modal_vllm.get_serving_spec()
        self.assertEqual(spec["gpu"], "L4")
        self.assertEqual(spec["max_containers"], 1)
        self.assertEqual(spec["scaledown_window"], 120)
        self.assertTrue(spec["enable_memory_snapshot"])
        self.assertEqual(spec["experimental_options"], {"enable_gpu_snapshot": True})
        self.assertTrue(spec["enable_gpu_snapshot"])
        self.assertEqual(
            spec["volumes"],
            {
                "/root/.cache/huggingface": "gw-hf-cache",
                "/artifacts": "gw-train-artifacts",
            },
        )
        self.assertTrue(spec["enable_lora"])
        self.assertEqual(spec["max_loras"], 4)
        self.assertEqual(spec["guided_decoding_backend"], "xgrammar")
        self.assertTrue(spec["enable_sleep_mode"])

        vllm_cmd = spec["vllm_cmd"]
        self.assertIn("--enable-sleep-mode", vllm_cmd)
        self.assertIn("--enable-lora", vllm_cmd)
        self.assertIn("--max-loras", vllm_cmd)
        self.assertIn("4", vllm_cmd)
        self.assertIn("--guided-decoding-backend", vllm_cmd)
        self.assertIn("xgrammar", vllm_cmd)
        self.assertIn("--quantization", vllm_cmd)
        self.assertIn("--host", vllm_cmd)
        self.assertIn("127.0.0.1", vllm_cmd)
        self.assertIn("--port", vllm_cmd)
        self.assertIn("8000", vllm_cmd)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(SERVING_DIR)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "modal_vllm", "--dry-run", "--gpu", "L4"],
            cwd=str(SERVING_DIR.parent),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_spec = json.loads(proc.stdout)
        self.assertEqual(cli_spec["gpu"], "L4")
        self.assertEqual(cli_spec["max_containers"], 1)
        self.assertEqual(cli_spec["scaledown_window"], 120)
        self.assertTrue(cli_spec["enable_memory_snapshot"])
        self.assertEqual(cli_spec["experimental_options"], {"enable_gpu_snapshot": True})
        self.assertIn("--enable-sleep-mode", cli_spec["vllm_cmd"])
        self.assertIn("--enable-lora", cli_spec["vllm_cmd"])
        self.assertIn("--guided-decoding-backend", cli_spec["vllm_cmd"])
        self.assertIn("xgrammar", cli_spec["vllm_cmd"])

    def test_modal_vllm_config_validation_and_lora_discovery_limit(self) -> None:
        import modal_vllm

        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(max_loras=0)
        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(max_loras=-2)
        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(max_loras=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(quantization="int4")
        with self.assertRaises(ValueError):
            with patch.dict(os.environ, {"MODAL_VLLM_MODEL": "   "}):
                modal_vllm.resolve_serving_config()
        with self.assertRaises(ValueError):
            with patch.dict(os.environ, {"MODAL_VLLM_GPU": "   "}):
                modal_vllm.resolve_serving_config()

        self.assertEqual(modal_vllm.main(["--dry-run", "--max-loras", "0"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp)
            for idx in range(5):
                adapter = artifacts / f"adapter_{idx}" / "final"
                adapter.mkdir(parents=True)
                (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            discovered = modal_vllm._discover_lora_modules(artifacts_dir=artifacts, max_loras=2)
            self.assertEqual(len(discovered), 2)

    def test_modal_cls_registers_module_level_with_optional_secret(self) -> None:
        import modal_vllm

        captured_cls_kwargs: dict[str, Any] = {}
        captured_methods: dict[str, Any] = {}

        fake_modal = types.ModuleType("modal")

        class FakeVolume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> dict[str, Any]:
                return {"name": name, "create_if_missing": create_if_missing}

        class FakeSecret:
            @staticmethod
            def from_name(name: str) -> dict[str, Any]:
                return {"secret_name": name}

        class FakeImage:
            @staticmethod
            def debian_slim(python_version: str = "3.11") -> FakeImage:
                return FakeImage()

            def pip_install(self, *pkgs: str) -> FakeImage:
                return self

            def env(self, env_vars: dict[str, str]) -> FakeImage:
                return self

        class FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def cls(self, **kwargs: Any):
                captured_cls_kwargs.update(kwargs)

                def decorator(klass: type) -> type:
                    return klass

                return decorator

        def fake_enter(*, snap: bool = False):
            def decorator(fn: Any) -> Any:
                captured_methods.setdefault("enter", []).append((fn.__name__, snap))
                return fn

            return decorator

        def fake_exit():
            def decorator(fn: Any) -> Any:
                captured_methods["exit"] = fn.__name__
                return fn

            return decorator

        def fake_asgi_app():
            def decorator(fn: Any) -> Any:
                captured_methods["asgi_app"] = fn.__name__
                return fn

            return decorator

        fake_modal.App = FakeApp  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
        fake_modal.Secret = FakeSecret  # type: ignore[attr-defined]
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]
        fake_modal.enter = fake_enter  # type: ignore[attr-defined]
        fake_modal.exit = fake_exit  # type: ignore[attr-defined]
        fake_modal.asgi_app = fake_asgi_app  # type: ignore[attr-defined]

        prev = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        try:
            with patch.dict(
                os.environ,
                {"MODAL_VLLM_SECRET_NAME": "gw-modal-vllm-auth", "MODAL_VLLM_GPU": "L4"},
            ):
                reloaded = importlib.reload(modal_vllm)
                self.assertIsNotNone(reloaded.app)
                self.assertEqual(reloaded.app.name, "gw-modal-vllm")
                self.assertIsNotNone(reloaded.VllmStudentServer)
                self.assertEqual(reloaded.VllmStudentServer.__qualname__, "VllmStudentServer")
                self.assertNotIn("<locals>", reloaded.VllmStudentServer.__qualname__)

                self.assertEqual(captured_cls_kwargs["gpu"], "L4")
                self.assertEqual(captured_cls_kwargs["max_containers"], 1)
                self.assertEqual(captured_cls_kwargs["scaledown_window"], 120)
                self.assertTrue(captured_cls_kwargs["enable_memory_snapshot"])
                self.assertEqual(
                    captured_cls_kwargs["experimental_options"],
                    {"enable_gpu_snapshot": True},
                )
                self.assertEqual(
                    captured_cls_kwargs["secrets"],
                    [{"secret_name": "gw-modal-vllm-auth"}],
                )
                self.assertEqual(
                    set(captured_cls_kwargs["volumes"].keys()),
                    {"/root/.cache/huggingface", "/artifacts"},
                )
                self.assertIn(("snap_enter", True), captured_methods["enter"])
                self.assertIn(("wake_up_enter", False), captured_methods["enter"])
                self.assertEqual(captured_methods["exit"], "shutdown_vllm")
                self.assertEqual(captured_methods["asgi_app"], "serve")
        finally:
            if prev is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev
            importlib.reload(modal_vllm)

    def test_probe_local_vllm_health_returns_200_or_503(self) -> None:
        import modal_vllm

        # 1. Dead subprocess immediately returns 503 without hitting HTTP
        status_dead, body_dead = asyncio.run(
            modal_vllm.probe_local_vllm_health(
                "http://127.0.0.1:8000",
                gpu="L4",
                is_vllm_alive=lambda: False,
            )
        )
        self.assertEqual(status_dead, 503)
        self.assertEqual(body_dead["status"], "unhealthy")
        self.assertFalse(body_dead["snapshot_warm"])

        # 2. Live subprocess + local HTTP 200 -> 200 ok; local HTTP 503 / error -> 503
        next_status = 200
        raise_err = False

        class FakeHTTPError(Exception):
            pass

        class FakeResp:
            def __init__(self, code: int) -> None:
                self.status_code = code

        class FakeAsyncClient:
            def __init__(self, timeout: Any = None) -> None:
                self.timeout = timeout

            async def __aenter__(self) -> FakeAsyncClient:
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def get(self, url: str) -> FakeResp:
                if raise_err:
                    raise FakeHTTPError("connection refused")
                return FakeResp(next_status)

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
        fake_httpx.Timeout = lambda v: v  # type: ignore[attr-defined]
        fake_httpx.HTTPError = FakeHTTPError  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"httpx": fake_httpx}):
            status_ok, body_ok = asyncio.run(
                modal_vllm.probe_local_vllm_health(
                    "http://127.0.0.1:8000",
                    gpu="L4",
                    is_vllm_alive=lambda: True,
                )
            )
            self.assertEqual(status_ok, 200)
            self.assertEqual(body_ok, {"status": "ok", "gpu": "L4", "snapshot_warm": True})

            next_status = 503
            status_503, body_503 = asyncio.run(
                modal_vllm.probe_local_vllm_health(
                    "http://127.0.0.1:8000",
                    gpu="L4",
                    is_vllm_alive=lambda: True,
                )
            )
            self.assertEqual(status_503, 503)
            self.assertFalse(body_503["snapshot_warm"])

            raise_err = True
            status_err, body_err = asyncio.run(
                modal_vllm.probe_local_vllm_health(
                    "http://127.0.0.1:8000",
                    gpu="L4",
                    is_vllm_alive=lambda: True,
                )
            )
            self.assertEqual(status_err, 503)
            self.assertFalse(body_err["snapshot_warm"])

    def test_verify_bearer_token_constant_time(self) -> None:
        import modal_vllm

        self.assertTrue(modal_vllm.verify_bearer_token("Bearer secret-123", "secret-123"))
        self.assertFalse(modal_vllm.verify_bearer_token("Bearer wrong-123", "secret-123"))
        self.assertFalse(modal_vllm.verify_bearer_token("Basic secret-123", "secret-123"))
        self.assertFalse(modal_vllm.verify_bearer_token(None, "secret-123"))
        self.assertFalse(modal_vllm.verify_bearer_token("Bearer ", ""))
        self.assertFalse(modal_vllm.verify_bearer_token("Bearer anything", None))

    def test_cf_byo_lora_validator_accepts_compliant_mistral_and_dry_run_cli(self) -> None:
        import cf_byo_lora_upload

        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = _write_adapter_dir(
                Path(tmp) / "mistral-vn-lora",
                {
                    "model_type": "mistral",
                    "r": 16,
                    "lora_alpha": 32,
                    "quantization": "none",
                },
                _build_minimal_safetensors(),
            )

            result = cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                adapter_dir,
                base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
            )
            self.assertTrue(result["valid"])
            self.assertEqual(result["model_type"], "mistral")
            self.assertEqual(result["r"], 16)
            self.assertEqual(result["lora_alpha"], 32)
            self.assertEqual(result["quantization"], "none")
            self.assertEqual(result["tensor_count"], 1)
            self.assertEqual(len(result["adapter_safetensors_sha256"]), 64)
            self.assertLess(result["total_bytes"], 300 * 1024 * 1024)

            env = os.environ.copy()
            env["PYTHONPATH"] = str(SERVING_DIR)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "cf_byo_lora_upload",
                    "--adapter-dir",
                    str(adapter_dir),
                    "--base-model",
                    "@cf/mistral/mistral-7b-instruct-v0.2-lora",
                    "--name",
                    "gw-student-mistral-v1",
                    "--dry-run",
                ],
                cwd=str(SERVING_DIR.parent),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            manifest = json.loads(proc.stdout)
            self.assertTrue(manifest["valid"])
            self.assertTrue(manifest["dry_run"])
            self.assertEqual(manifest["name"], "gw-student-mistral-v1")
            self.assertEqual(manifest["base_model"], "@cf/mistral/mistral-7b-instruct-v0.2-lora")
            self.assertEqual(
                manifest["adapter_safetensors_sha256"],
                result["adapter_safetensors_sha256"],
            )

    def test_cf_byo_lora_validator_rejects_invalid_adapters_and_security_violations(self) -> None:
        import cf_byo_lora_upload

        valid_weights = _build_minimal_safetensors()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Quantized (quantization != none, quantization_config, load_in_4bit, load_in_8bit)
            for idx, bad_cfg in enumerate(
                [
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "4bit"},
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none", "quantization_config": {"bits": 4}},
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none", "load_in_4bit": True},
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none", "load_in_8bit": True},
                ]
            ):
                bad_dir = _write_adapter_dir(tmp_path / f"quant_{idx}", bad_cfg, valid_weights)
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 2. Rank > 32 or < 1
            for idx, bad_r in enumerate([33, 64, 0, -1, True]):
                bad_dir = _write_adapter_dir(
                    tmp_path / f"rank_{idx}",
                    {"model_type": "mistral", "r": bad_r, "lora_alpha": 32, "quantization": "none"},
                    valid_weights,
                )
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 3. Missing / zero / negative / boolean / NaN lora_alpha
            for idx, bad_alpha in enumerate([None, 0, -4, True, float("nan"), "32"]):
                cfg: dict[str, Any] = {"model_type": "mistral", "r": 16, "quantization": "none"}
                if bad_alpha is not None:
                    cfg["lora_alpha"] = bad_alpha
                if isinstance(bad_alpha, float):
                    # json.dumps allows NaN by default; test direct validation
                    pass
                bad_dir = _write_adapter_dir(tmp_path / f"alpha_{idx}", cfg, valid_weights)
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 4. Unsupported model_type and unsupported/mismatched CF base model
            bad_type_dir = _write_adapter_dir(
                tmp_path / "bad_type",
                {"model_type": "qwen2", "r": 16, "lora_alpha": 32, "quantization": "none"},
                valid_weights,
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    bad_type_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            good_mistral_dir = _write_adapter_dir(
                tmp_path / "good_mistral",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                valid_weights,
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    good_mistral_dir, base_model="@cf/qwen/qwen3.5-4b-lora"
                )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    good_mistral_dir, base_model="@cf/meta/llama-2-7b-chat-hf-lora"
                )

            # 5. Missing adapter files & empty / malformed safetensors header
            missing_weights_dir = _write_adapter_dir(
                tmp_path / "missing_weights",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                weights_bytes=None,
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    missing_weights_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            missing_cfg_dir = tmp_path / "missing_cfg"
            missing_cfg_dir.mkdir(parents=True)
            (missing_cfg_dir / "adapter_model.safetensors").write_bytes(valid_weights)
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    missing_cfg_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            for idx, bad_blob in enumerate(
                [
                    b"",
                    b"SHORT",
                    struct.pack("<Q", 999999) + b"{}",  # header length > file size
                    struct.pack("<Q", 2) + b"[]",  # non-object JSON header
                    struct.pack("<Q", 15) + b'{"__metadata__":{}}',  # no tensor entries
                    struct.pack("<Q", 15) + b"not-valid-json!",  # malformed JSON
                ]
            ):
                bad_st_dir = _write_adapter_dir(
                    tmp_path / f"bad_st_{idx}",
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                    bad_blob,
                )
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_st_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 6. Oversized (>= 300 MB) using sparse file with valid safetensors prefix
            oversized_dir = _write_adapter_dir(
                tmp_path / "oversized",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                valid_weights,
            )
            with (oversized_dir / "adapter_model.safetensors").open("r+b") as handle:
                handle.truncate(300 * 1024 * 1024)
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    oversized_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            # 7. Symlink escape inside adapter directory
            outside_file = tmp_path / "outside_secret.txt"
            outside_file.write_text("secret", encoding="utf-8")
            symlink_dir = _write_adapter_dir(
                tmp_path / "symlink_escape",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                valid_weights,
            )
            (symlink_dir / "extra.txt").symlink_to(outside_file)
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    symlink_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            # 8. Account ID traversal & non-HTTPS api_base rejected before upload
            for bad_acct in ["../evil", "acct/../../other", "acct?x=1", "acct#frag", "acct space"]:
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.upload_cf_byo_lora(
                        adapter_dir=good_mistral_dir,
                        base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                        name="gw-test",
                        account_id=bad_acct,
                        api_token="cf_tok_123",
                    )

            for bad_base in [
                "http://api.cloudflare.com/client/v4",
                "https://user:pass@api.cloudflare.com/client/v4",
                "https:///client/v4",
                "https://api.cloudflare.com/client/v4?foo=bar",
            ]:
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.upload_cf_byo_lora(
                        adapter_dir=good_mistral_dir,
                        base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                        name="gw-test",
                        account_id="acct_valid_123",
                        api_token="cf_tok_123",
                        api_base=bad_base,
                    )

    def test_cf_byo_lora_live_upload_uses_httpx_lazily(self) -> None:
        import cf_byo_lora_upload

        recorded_calls: list[dict[str, Any]] = []

        class FakeResponse:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {"success": True, "result": {"id": "ft_cf_lora_001"}}

        class FakeClient:
            def __init__(self, timeout: float = 60.0, follow_redirects: bool = True) -> None:
                self.timeout = timeout
                self.follow_redirects = follow_redirects

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, **kwargs: Any) -> FakeResponse:
                recorded_calls.append(
                    {
                        "url": url,
                        "follow_redirects": self.follow_redirects,
                        "kwargs": kwargs,
                    }
                )
                return FakeResponse()

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.Client = FakeClient  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = _write_adapter_dir(
                Path(tmp) / "mistral-live",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                _build_minimal_safetensors(),
            )

            with patch.dict(sys.modules, {"httpx": fake_httpx}):
                res = cf_byo_lora_upload.upload_cf_byo_lora(
                    adapter_dir=adapter_dir,
                    base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                    name="gw-mistral-canary",
                    account_id="acct_xyz",
                    api_token="cf_tok_123",
                )

        self.assertEqual(res["finetune_id"], "ft_cf_lora_001")
        self.assertEqual(len(recorded_calls), 1)
        self.assertFalse(recorded_calls[0]["follow_redirects"])
        self.assertEqual(
            recorded_calls[0]["url"],
            "https://api.cloudflare.com/client/v4/accounts/acct_xyz/ai/finetunes",
        )
        self.assertEqual(
            recorded_calls[0]["kwargs"]["headers"]["Authorization"],
            "Bearer cf_tok_123",
        )


if __name__ == "__main__":
    unittest.main()
