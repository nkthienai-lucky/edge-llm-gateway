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
    dtype_bytes = {"BOOL": 1, "U8": 1, "I8": 1, "F16": 2, "BF16": 2, "F32": 4, "F64": 8}.get(dtype, 2)
    num_elems = 1
    for dim in shape:
        num_elems *= dim
    byte_len = num_elems * dtype_bytes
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
        self.assertEqual(spec["cpu"], (4.0, 8.0))
        self.assertEqual(spec["memory"], 16384)
        self.assertEqual(spec["max_containers"], 1)
        self.assertEqual(spec["scaledown_window"], 300)
        self.assertTrue(spec["enable_memory_snapshot"])
        self.assertEqual(spec["experimental_options"], {"enable_gpu_snapshot": True})
        self.assertTrue(spec["enable_gpu_snapshot"])
        self.assertEqual(
            spec["volumes"],
            {
                "/root/.cache/huggingface": "gw-hf-cache",
                "/root/.cache/vllm_compile": "gw-vllm-compile-cache",
                "/artifacts": "gw-train-artifacts",
            },
        )
        self.assertFalse(spec["language_model_only"])
        self.assertTrue(spec["enable_prefix_caching"])
        self.assertEqual(spec["mamba_cache_mode"], "align")
        self.assertTrue(spec["enable_lora"])
        self.assertEqual(spec["max_loras"], 4)
        self.assertEqual(spec["max_model_len"], 4096)
        self.assertTrue(spec["enable_auto_tool_choice"])
        self.assertEqual(spec["tool_call_parser"], "qwen3_coder")
        self.assertEqual(spec["structured_outputs_backend"], "xgrammar")
        self.assertEqual(spec["guided_decoding_backend"], "xgrammar")
        self.assertTrue(spec["enable_sleep_mode"])

        vllm_cmd = spec["vllm_cmd"]
        self.assertIn("--enable-sleep-mode", vllm_cmd)
        self.assertNotIn("--language-model-only", vllm_cmd)
        self.assertIn("--enable-prefix-caching", vllm_cmd)
        self.assertEqual(vllm_cmd[vllm_cmd.index("--mamba-cache-mode") + 1], "align")
        self.assertIn("--enable-lora", vllm_cmd)
        self.assertIn("--max-loras", vllm_cmd)
        self.assertIn("4", vllm_cmd)
        self.assertIn("--max-model-len", vllm_cmd)
        self.assertIn("4096", vllm_cmd)
        self.assertIn("--enable-auto-tool-choice", vllm_cmd)
        self.assertIn("--tool-call-parser", vllm_cmd)
        self.assertIn("qwen3_coder", vllm_cmd)
        self.assertIn("--structured-outputs-config.backend", vllm_cmd)
        self.assertNotIn("--guided-decoding-backend", vllm_cmd)
        self.assertIn("xgrammar", vllm_cmd)
        self.assertIn("--quantization", vllm_cmd)
        self.assertIn("fp8", vllm_cmd)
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
        self.assertEqual(cli_spec["cpu"], [4.0, 8.0])
        self.assertEqual(cli_spec["memory"], 16384)
        self.assertEqual(cli_spec["max_containers"], 1)
        self.assertEqual(cli_spec["scaledown_window"], 300)
        self.assertTrue(cli_spec["enable_memory_snapshot"])
        self.assertEqual(cli_spec["experimental_options"], {"enable_gpu_snapshot": True})
        self.assertIn("--enable-sleep-mode", cli_spec["vllm_cmd"])
        self.assertNotIn("--language-model-only", cli_spec["vllm_cmd"])
        self.assertIn("--enable-prefix-caching", cli_spec["vllm_cmd"])
        self.assertIn("--mamba-cache-mode", cli_spec["vllm_cmd"])
        self.assertIn("--enable-lora", cli_spec["vllm_cmd"])
        self.assertIn("--structured-outputs-config.backend", cli_spec["vllm_cmd"])
        self.assertNotIn("--guided-decoding-backend", cli_spec["vllm_cmd"])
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

    def test_quantization_none_max_model_len_and_tool_call_parser(self) -> None:
        import modal_vllm

        # quantization="none" omits --quantization; fp8 and awq include it
        cmd_none = modal_vllm.build_vllm_command(quantization="none")
        self.assertNotIn("--quantization", cmd_none)
        spec_none = modal_vllm.get_serving_spec(quantization="none")
        self.assertEqual(spec_none["quantization"], "none")
        self.assertNotIn("--quantization", spec_none["vllm_cmd"])

        for quant in ("fp8", "awq"):
            cmd_q = modal_vllm.build_vllm_command(quantization=quant)
            q_idx = cmd_q.index("--quantization")
            self.assertEqual(cmd_q[q_idx + 1], quant)

        # max_model_len validation and env/param resolution
        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(max_model_len=0)
        with self.assertRaises(ValueError):
            modal_vllm.resolve_serving_config(max_model_len=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            with patch.dict(os.environ, {"MODAL_VLLM_MAX_MODEL_LEN": "not-an-int"}):
                modal_vllm.resolve_serving_config()
        with self.assertRaises(ValueError):
            with patch.dict(os.environ, {"MODAL_VLLM_MAX_MODEL_LEN": "-512"}):
                modal_vllm.resolve_serving_config()

        with patch.dict(os.environ, {"MODAL_VLLM_MAX_MODEL_LEN": "8192"}):
            cmd_len = modal_vllm.build_vllm_command()
            len_idx = cmd_len.index("--max-model-len")
            self.assertEqual(cmd_len[len_idx + 1], "8192")

        # tool_call_parser env/param and "none" / empty disablement
        with patch.dict(os.environ, {"MODAL_VLLM_TOOL_CALL_PARSER": "hermes"}):
            cmd_hermes = modal_vllm.build_vllm_command()
            self.assertIn("--enable-auto-tool-choice", cmd_hermes)
            p_idx = cmd_hermes.index("--tool-call-parser")
            self.assertEqual(cmd_hermes[p_idx + 1], "hermes")

        for disabled in ("none", "NONE", "", "   "):
            spec_no_tc = modal_vllm.get_serving_spec(tool_call_parser=disabled)
            self.assertIsNone(spec_no_tc["tool_call_parser"])
            self.assertFalse(spec_no_tc["enable_auto_tool_choice"])
            self.assertNotIn("--enable-auto-tool-choice", spec_no_tc["vllm_cmd"])
            self.assertNotIn("--tool-call-parser", spec_no_tc["vllm_cmd"])

        # CLI dry-run supports --quantization none, --max-model-len, and --tool-call-parser
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SERVING_DIR)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "modal_vllm",
                "--dry-run",
                "--quantization",
                "none",
                "--max-model-len",
                "2048",
                "--tool-call-parser",
                "none",
            ],
            cwd=str(SERVING_DIR.parent),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_spec = json.loads(proc.stdout)
        self.assertEqual(cli_spec["quantization"], "none")
        self.assertEqual(cli_spec["max_model_len"], 2048)
        self.assertIsNone(cli_spec["tool_call_parser"])
        self.assertNotIn("--quantization", cli_spec["vllm_cmd"])
        self.assertIn("--max-model-len", cli_spec["vllm_cmd"])
        self.assertIn("2048", cli_spec["vllm_cmd"])
        self.assertNotIn("--enable-auto-tool-choice", cli_spec["vllm_cmd"])
        self.assertNotIn("--tool-call-parser", cli_spec["vllm_cmd"])

    def test_modal_cls_registers_module_level_with_optional_secret(self) -> None:
        import modal_vllm

        captured_cls_kwargs: dict[str, Any] = {}
        captured_methods: dict[str, Any] = {}
        captured_image: dict[str, Any] = {}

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
                captured_image["pkgs"] = pkgs
                return self

            def env(self, env_vars: dict[str, str]) -> FakeImage:
                captured_image["env"] = env_vars
                return self

        class FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def cls(self, **kwargs: Any):
                captured_cls_kwargs.update(kwargs)

                def decorator(klass: type) -> type:
                    return klass

                return decorator

        def fake_concurrent(*, max_inputs: int):
            captured_methods["concurrent"] = max_inputs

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
        fake_modal.concurrent = fake_concurrent  # type: ignore[attr-defined]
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

                self.assertIn("vllm>=0.17.0", captured_image["pkgs"])
                self.assertIn("transformers>=5.2.0", captured_image["pkgs"])
                self.assertIn("llguidance", captured_image["pkgs"])
                self.assertIn("fastsafetensors", captured_image["pkgs"])
                self.assertIn("orjson>=3.10.0", captured_image["pkgs"])
                self.assertIn("uvloop>=0.21.0", captured_image["pkgs"])
                self.assertIn("httptools>=0.6.4", captured_image["pkgs"])
                self.assertEqual(captured_image["env"]["VLLM_NO_USAGE_STATS"], "1")
                self.assertEqual(captured_image["env"]["TORCHINDUCTOR_COMPILE_THREADS"], "1")
                self.assertEqual(captured_image["env"]["TORCHINDUCTOR_FX_GRAPH_CACHE"], "1")
                self.assertEqual(
                    captured_image["env"]["VLLM_CACHE_ROOT"],
                    "/root/.cache/vllm_compile/vllm_cache",
                )
                self.assertEqual(
                    captured_image["env"]["TORCHINDUCTOR_CACHE_DIR"],
                    "/root/.cache/vllm_compile/torchinductor_cache",
                )
                self.assertEqual(
                    captured_image["env"]["TRITON_CACHE_DIR"],
                    "/root/.cache/vllm_compile/triton",
                )
                self.assertEqual(
                    captured_image["env"]["FLASHINFER_WORKSPACE_DIR"],
                    "/root/.cache/vllm_compile/flashinfer",
                )
                self.assertEqual(captured_image["env"]["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"], "120")
                self.assertEqual(captured_image["env"]["HF_XET_HIGH_PERFORMANCE"], "1")
                self.assertEqual(captured_cls_kwargs["gpu"], "L4")
                self.assertEqual(captured_cls_kwargs["cpu"], (4.0, 8.0))
                self.assertEqual(captured_cls_kwargs["memory"], 16384)
                self.assertEqual(captured_cls_kwargs["max_containers"], 1)
                self.assertEqual(captured_cls_kwargs["scaledown_window"], 300)
                self.assertEqual(captured_cls_kwargs["timeout"], 600)
                self.assertEqual(captured_cls_kwargs["startup_timeout"], 600)
                self.assertEqual(captured_methods["concurrent"], 16)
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
                    {"/root/.cache/huggingface", "/root/.cache/vllm_compile", "/artifacts"},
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
        fail_step: str | None = None

        class FakeResponse:
            def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
                self._payload = payload
                self.status_code = status_code

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self) -> dict[str, Any]:
                return self._payload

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
                if url.endswith("/ai/finetunes"):
                    if fail_step == "create_false":
                        return FakeResponse({"success": False, "errors": ["bad"]})
                    if fail_step == "create_no_id":
                        return FakeResponse({"success": True, "result": {}})
                    return FakeResponse({"success": True, "result": {"id": "ft_cf_lora_001"}})
                if fail_step == "asset_false" and len(recorded_calls) == 2:
                    return FakeResponse({"success": False, "errors": ["asset failed"]})
                if fail_step == "asset_http" and len(recorded_calls) >= 3:
                    return FakeResponse({"success": False}, status_code=500)
                return FakeResponse({"success": True, "result": {"uploaded": True}})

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
                    description="canary adapter",
                    account_id="acct_xyz",
                    api_token="cf_tok_123",
                )

                self.assertEqual(res["finetune_id"], "ft_cf_lora_001")
                self.assertEqual(len(recorded_calls), 3)
                self.assertFalse(recorded_calls[0]["follow_redirects"])
                self.assertEqual(
                    recorded_calls[0]["url"],
                    "https://api.cloudflare.com/client/v4/accounts/acct_xyz/ai/finetunes",
                )
                self.assertEqual(
                    recorded_calls[0]["kwargs"]["json"],
                    {
                        "model": "@cf/mistral/mistral-7b-instruct-v0.2-lora",
                        "name": "gw-mistral-canary",
                        "description": "canary adapter",
                    },
                )
                self.assertEqual(
                    recorded_calls[0]["kwargs"]["headers"]["Authorization"],
                    "Bearer cf_tok_123",
                )
                self.assertEqual(
                    recorded_calls[1]["url"],
                    "https://api.cloudflare.com/client/v4/accounts/acct_xyz/ai/finetunes/ft_cf_lora_001/finetune-assets",
                )
                self.assertEqual(recorded_calls[1]["kwargs"]["data"], {"file_name": "adapter_config.json"})
                self.assertIn("file", recorded_calls[1]["kwargs"]["files"])
                self.assertEqual(recorded_calls[2]["kwargs"]["data"], {"file_name": "adapter_model.safetensors"})
                self.assertIn("file", recorded_calls[2]["kwargs"]["files"])

                # Failure modes on Step 1 and Step 2
                for mode in ("create_false", "create_no_id", "asset_false", "asset_http"):
                    recorded_calls.clear()
                    fail_step = mode
                    with self.assertRaises(RuntimeError):
                        cf_byo_lora_upload.upload_cf_byo_lora(
                            adapter_dir=adapter_dir,
                            base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                            name="gw-mistral-canary",
                            account_id="acct_xyz",
                            api_token="cf_tok_123",
                        )

    def test_safetensors_bounds_api_base_ip_blocking_empty_name_and_output_mkdir(self) -> None:
        import cf_byo_lora_upload

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def write_st(name: str, header_obj: dict[str, Any], payload: bytes) -> Path:
                raw_h = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
                blob = struct.pack("<Q", len(raw_h)) + raw_h + payload
                return _write_adapter_dir(
                    tmp_path / name,
                    {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                    blob,
                )

            bad_headers = [
                ("bad_dtype", {"w": {"dtype": "UNKNOWN", "shape": [2], "data_offsets": [0, 4]}}, b"\x00" * 4),
                ("bad_shape_neg", {"w": {"dtype": "F16", "shape": [-1, 2], "data_offsets": [0, 4]}}, b"\x00" * 4),
                ("bad_shape_bool", {"w": {"dtype": "F16", "shape": [True], "data_offsets": [0, 2]}}, b"\x00" * 2),
                ("oob_offsets", {"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}, b"\x00" * 2),
                ("len_mismatch", {"w": {"dtype": "F16", "shape": [4], "data_offsets": [0, 4]}}, b"\x00" * 4),
                (
                    "overlap",
                    {
                        "a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
                        "b": {"dtype": "F16", "shape": [2], "data_offsets": [2, 6]},
                    },
                    b"\x00" * 6,
                ),
            ]
            for name, hdr, payload in bad_headers:
                bad_dir = write_st(name, hdr, payload)
                with self.assertRaises(ValueError, msg=name):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(bad_dir)

            ok_dir = _write_adapter_dir(
                tmp_path / "ok",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                _build_minimal_safetensors(),
            )
            for bad_name in ("", "   "):
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.build_upload_manifest(ok_dir, name=bad_name)

            for bad_base in (
                "https://127.0.0.1/client/v4",
                "https://[::1]/client/v4",
                "https://localhost/client/v4",
                "https://10.0.0.5/client/v4",
                "https://169.254.169.254/client/v4",
                "https://192.168.1.10/client/v4",
            ):
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_api_base(bad_base)

            nested_out = tmp_path / "nested" / "dir" / "manifest.json"
            rc = cf_byo_lora_upload.main(
                [
                    "--adapter-dir",
                    str(ok_dir),
                    "--name",
                    "gw-nested",
                    "--output",
                    str(nested_out),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(nested_out.is_file())

    def test_modal_vllm_asgi_proxy_error_mapping_and_lifecycle_reliability(self) -> None:
        import modal_vllm

        # 1. is_alive(), snap_enter cleanup, and wake_up_enter checks
        fake_proc = types.SimpleNamespace(
            returncode=None,
            terminated=False,
            poll=lambda: fake_proc.returncode,
            terminate=lambda: setattr(fake_proc, "terminated", True) or setattr(fake_proc, "returncode", 0),
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        # Build a standalone fake VllmStudentServer class by reloading with fake_modal
        fake_modal = types.ModuleType("modal")
        fake_modal.App = lambda name: types.SimpleNamespace(cls=lambda **kw: (lambda c: c))  # type: ignore[attr-defined]
        fake_modal.Volume = types.SimpleNamespace(from_name=lambda n, create_if_missing=False: None)  # type: ignore[attr-defined]
        fake_modal.Image = types.SimpleNamespace(debian_slim=lambda **kw: types.SimpleNamespace(pip_install=lambda *a: types.SimpleNamespace(env=lambda e: None)))  # type: ignore[attr-defined]
        fake_modal.concurrent = lambda **kw: (lambda c: c)  # type: ignore[attr-defined]
        fake_modal.enter = lambda **kw: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.exit = lambda: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.asgi_app = lambda: (lambda f: f)  # type: ignore[attr-defined]

        prev_modal = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        try:
            reloaded = importlib.reload(modal_vllm)
            srv = reloaded.VllmStudentServer()

            # Failed snap_enter cleans up _vllm_proc
            with (
                patch.object(reloaded.subprocess, "Popen", return_value=fake_proc),
                patch.object(reloaded, "_wait_for_vllm_ready", side_effect=RuntimeError("boot fail")),
            ):
                with self.assertRaisesRegex(RuntimeError, "boot fail"):
                    srv.snap_enter()
            self.assertTrue(fake_proc.terminated)
            self.assertIsNone(srv._vllm_proc)

            # wake_up_enter rejects dead/missing proc and polls /health on live proc
            with self.assertRaisesRegex(RuntimeError, "not running"):
                srv.wake_up_enter()

            fake_proc.returncode = None
            srv._vllm_proc = fake_proc
            calls: list[str] = []
            with (
                patch.object(reloaded, "_local_http_request", side_effect=lambda m, p, **kw: calls.append(p) or (200, b"{}")),
                patch.object(reloaded, "_wait_for_vllm_ready", side_effect=lambda proc, **kw: calls.append("wait_ready")),
            ):
                srv.wake_up_enter()
            self.assertEqual(calls, ["/wake_up", "wait_ready"])

            # is_alive() checks proc is not None and poll() is None
            routes: dict[str, Any] = {}
            event_handlers: dict[str, list[Any]] = {}
            client_state: dict[str, Any] = {
                "inits": 0,
                "aclose_calls": 0,
                "post_calls": 0,
                "stream_calls": 0,
                "stream_exits": 0,
                "limits": None,
                "exited_while_shielded": [],
                "scope_events": [],
            }
            shield_state = {"active": False}
            fake_fastapi_mod = types.ModuleType("fastapi")
            fake_fastapi_resp = types.ModuleType("fastapi.responses")

            class FakeFastAPI:
                def __init__(self, **kw: Any) -> None:
                    self.lifespan = kw.get("lifespan")

                def get(self, path: str):
                    return lambda fn: routes.setdefault(f"GET {path}", fn)

                def post(self, path: str):
                    return lambda fn: routes.setdefault(f"POST {path}", fn)

                def add_event_handler(self, event: str, fn: Any) -> None:
                    event_handlers.setdefault(event, []).append(fn)

            class FakeBackgroundTask:
                def __init__(self, func: Any, *args: Any, **kwargs: Any) -> None:
                    self.func = func
                    self.args = args
                    self.kwargs = kwargs

                async def __call__(self) -> None:
                    res = self.func(*self.args, **self.kwargs)
                    if hasattr(res, "__await__"):
                        await res

            class FakeRespBase:
                def __init__(
                    self,
                    *,
                    content: Any = None,
                    status_code: int = 200,
                    media_type: str = "application/json",
                    background: Any = None,
                ) -> None:
                    self.content = content
                    self.status_code = status_code
                    self.media_type = media_type
                    self.background = background

            fake_fastapi_mod.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
            fake_fastapi_mod.Request = object  # type: ignore[attr-defined]
            fake_fastapi_mod.BackgroundTask = FakeBackgroundTask  # type: ignore[attr-defined]
            fake_fastapi_resp.JSONResponse = FakeRespBase  # type: ignore[attr-defined]
            fake_fastapi_resp.Response = FakeRespBase  # type: ignore[attr-defined]
            fake_fastapi_resp.StreamingResponse = lambda it, **kw: FakeRespBase(content=it, **kw)  # type: ignore[attr-defined]

            class FakeHTTPError(Exception):
                pass

            class FakeTimeoutException(FakeHTTPError):
                pass

            upstream_mode = {"kind": "ok"}

            class FakeCancelScope:
                def __init__(self, *, shield: bool = False) -> None:
                    self.shield = shield

                def __enter__(self) -> FakeCancelScope:
                    client_state["scope_events"].append(("enter", self.shield))
                    shield_state["active"] = self.shield
                    return self

                def __exit__(self, *args: Any) -> None:
                    client_state["scope_events"].append(("exit", self.shield))
                    shield_state["active"] = False

            fake_anyio = types.ModuleType("anyio")
            fake_anyio.CancelScope = FakeCancelScope  # type: ignore[attr-defined]

            class FakeUpstreamResp:
                def __init__(self, status_code: int = 200, content: bytes = b'{"ok":true}') -> None:
                    self.status_code = status_code
                    self.content = content
                    self.headers = {"content-type": "application/json"}

                async def aiter_raw(self):
                    if upstream_mode["kind"] == "stream_cancel":
                        yield b"data: chunk1\n\n"
                        raise asyncio.CancelledError()
                    yield b"data: {}\n\n"

            class FakeStreamCtx:
                async def __aenter__(self):
                    if upstream_mode["kind"] == "timeout":
                        raise FakeTimeoutException("read timeout")
                    if upstream_mode["kind"] == "http_err":
                        raise FakeHTTPError("conn reset")
                    return FakeUpstreamResp()

                async def __aexit__(self, *args: Any) -> None:
                    client_state["exited_while_shielded"].append(shield_state["active"])
                    await asyncio.sleep(0)
                    client_state["stream_exits"] += 1
                    return None

            class FakeAsyncClient:
                def __init__(self, **kw: Any) -> None:
                    client_state["inits"] += 1
                    client_state["limits"] = kw.get("limits")

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args: Any) -> None:
                    return None

                async def aclose(self) -> None:
                    client_state["aclose_calls"] += 1
                    return None

                def stream(self, *args: Any, **kwargs: Any):
                    client_state["stream_calls"] += 1
                    return FakeStreamCtx()

                async def post(self, *args: Any, **kwargs: Any):
                    client_state["post_calls"] += 1
                    if upstream_mode["kind"] == "timeout":
                        raise FakeTimeoutException("read timeout")
                    if upstream_mode["kind"] == "http_err":
                        raise FakeHTTPError("conn reset")
                    return FakeUpstreamResp()

            fake_httpx = types.ModuleType("httpx")
            fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
            fake_httpx.Timeout = lambda *a, **kw: kw  # type: ignore[attr-defined]
            fake_httpx.Limits = lambda *a, **kw: kw  # type: ignore[attr-defined]
            fake_httpx.HTTPError = FakeHTTPError  # type: ignore[attr-defined]
            fake_httpx.TimeoutException = FakeTimeoutException  # type: ignore[attr-defined]

            with patch.dict(
                sys.modules,
                {
                    "anyio": fake_anyio,
                    "fastapi": fake_fastapi_mod,
                    "fastapi.responses": fake_fastapi_resp,
                    "httpx": fake_httpx,
                },
            ):
                srv._vllm_proc = None
                asgi_app = srv.serve()
                self.assertEqual(
                    client_state["limits"],
                    {
                        "keepalive_expiry": 60.0,
                        "max_connections": 100,
                        "max_keepalive_connections": 20,
                    },
                )
                health_none = asyncio.run(routes["GET /health"]())
                self.assertEqual(health_none.status_code, 503)

                fake_proc.returncode = 1
                srv._vllm_proc = fake_proc
                health_dead = asyncio.run(routes["GET /health"]())
                self.assertEqual(health_dead.status_code, 503)

                def make_req(body: bytes, auth: str = "Bearer tok-ok", headers: dict[str, str] | None = None):
                    hdrs = {"authorization": auth}
                    if headers:
                        hdrs.update(headers)

                    async def _stream():
                        if body:
                            yield body

                    return types.SimpleNamespace(headers=hdrs, stream=_stream)

                chat_fn = routes["POST /v1/chat/completions"]
                with patch.dict(os.environ, {"MODAL_VLLM_AUTH_TOKEN": "tok-ok"}):
                    unauth = asyncio.run(chat_fn(make_req(b"{}", auth="Bearer wrong")))
                    self.assertEqual(unauth.status_code, 401)

                    too_big_hdr = asyncio.run(
                        chat_fn(make_req(b"{}", headers={"content-length": str(reloaded.MAX_REQUEST_BYTES + 1)}))
                    )
                    self.assertEqual(too_big_hdr.status_code, 413)

                    too_big_stream = asyncio.run(
                        chat_fn(make_req(b"x" * (reloaded.MAX_REQUEST_BYTES + 1)))
                    )
                    self.assertEqual(too_big_stream.status_code, 413)

                    bad_json = asyncio.run(chat_fn(make_req(b"{bad")))
                    self.assertEqual(bad_json.status_code, 400)

                    upstream_mode["kind"] = "timeout"
                    r504 = asyncio.run(chat_fn(make_req(b'{"messages":[]}')))
                    self.assertEqual(r504.status_code, 504)
                    r504_sse = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))
                    self.assertEqual(r504_sse.status_code, 504)

                    upstream_mode["kind"] = "http_err"
                    r502 = asyncio.run(chat_fn(make_req(b'{"messages":[]}')))
                    self.assertEqual(r502.status_code, 502)
                    r502_sse = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))
                    self.assertEqual(r502_sse.status_code, 502)

                    upstream_mode["kind"] = "ok"
                    r200 = asyncio.run(chat_fn(make_req(b'{"messages":[]}')))
                    self.assertEqual(r200.status_code, 200)

                    # Pooled client reuse across multiple requests
                    r200_second = asyncio.run(chat_fn(make_req(b'{"messages":[]}')))
                    self.assertEqual(r200_second.status_code, 200)
                    self.assertEqual(client_state["inits"], 1)
                    self.assertGreaterEqual(client_state["post_calls"], 2)

                    # Streaming: disconnect before iterating iter_sse closes stream once via background task
                    client_state["stream_exits"] = 0
                    r_sse_early_disc = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))
                    self.assertEqual(r_sse_early_disc.status_code, 200)
                    self.assertIsNotNone(r_sse_early_disc.background)
                    async def _concurrent_early_close() -> None:
                        await asyncio.gather(
                            r_sse_early_disc.background(),
                            r_sse_early_disc.background(),
                        )

                    asyncio.run(_concurrent_early_close())
                    self.assertEqual(client_state["stream_exits"], 1)

                    # Streaming: normal iteration + background task closes stream idempotently (once)
                    r_sse_iter = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))
                    async def _drain_and_bg() -> list[bytes]:
                        chunks = [c async for c in r_sse_iter.content]
                        await r_sse_iter.background()
                        return chunks
                    chunks = asyncio.run(_drain_and_bg())
                    self.assertEqual(chunks, [b"data: {}\n\n"])
                    self.assertEqual(client_state["stream_exits"], 2)
                    self.assertEqual(client_state["inits"], 1)

                    # Streaming: mid-stream cancellation shields stream_ctx.__aexit__ via anyio.CancelScope(shield=True)
                    client_state["stream_exits"] = 0
                    client_state["exited_while_shielded"].clear()
                    client_state["scope_events"].clear()
                    upstream_mode["kind"] = "stream_cancel"
                    r_sse_cancel = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))

                    async def _cancel_mid_stream_and_bg() -> list[bytes]:
                        collected: list[bytes] = []
                        try:
                            async for chunk in r_sse_cancel.content:
                                collected.append(chunk)
                        except asyncio.CancelledError:
                            await asyncio.gather(
                                r_sse_cancel.background(),
                                r_sse_cancel.background(),
                            )
                            return collected
                        self.fail("Expected asyncio.CancelledError from aborted stream")

                    cancel_chunks = asyncio.run(_cancel_mid_stream_and_bg())
                    self.assertEqual(cancel_chunks, [b"data: chunk1\n\n"])
                    self.assertEqual(client_state["stream_exits"], 1)
                    self.assertEqual(client_state["exited_while_shielded"], [True])
                    self.assertEqual(
                        client_state["scope_events"],
                        [("enter", True), ("exit", True)],
                    )

                    # Streaming fallback: works cleanly when anyio is unavailable
                    with patch.dict(sys.modules, {"anyio": None}):
                        r_sse_no_anyio = asyncio.run(chat_fn(make_req(b'{"messages":[],"stream":true}')))

                        async def _cancel_without_anyio() -> None:
                            try:
                                async for _chunk in r_sse_no_anyio.content:
                                    pass
                            except asyncio.CancelledError:
                                await r_sse_no_anyio.background()

                        asyncio.run(_cancel_without_anyio())
                    self.assertEqual(client_state["stream_exits"], 2)
                    upstream_mode["kind"] = "ok"

                    # FastAPI lifespan closes pooled client without calling deprecated add_event_handler
                    self.assertEqual(event_handlers, {})
                    self.assertIsNotNone(asgi_app.lifespan)

                    async def _run_lifespan() -> None:
                        async with asgi_app.lifespan(asgi_app):
                            self.assertEqual(client_state["aclose_calls"], 0)

                    asyncio.run(_run_lifespan())
                    self.assertEqual(client_state["aclose_calls"], 1)

                    # Minimal FastAPI constructor without lifespan falls back to shutdown event handler
                    class MinimalFastAPI:
                        def __init__(self, title: str = "", version: str = "") -> None:
                            self.title = title
                            self.version = version

                        def get(self, path: str):
                            return lambda fn: fn

                        def post(self, path: str):
                            return lambda fn: fn

                        def add_event_handler(self, event: str, fn: Any) -> None:
                            event_handlers.setdefault(event, []).append(fn)

                    fake_fastapi_mod.FastAPI = MinimalFastAPI  # type: ignore[attr-defined]
                    _ = srv.serve()
                    self.assertEqual(len(event_handlers.get("shutdown", [])), 1)
                    for shutdown_fn in event_handlers["shutdown"]:
                        asyncio.run(shutdown_fn())
                    self.assertEqual(client_state["aclose_calls"], 2)
        finally:
            if prev_modal is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev_modal
            importlib.reload(modal_vllm)

    def test_proxy_default_lora_and_disable_thinking_payload_rewrites(self) -> None:
        import modal_vllm

        routes: dict[str, Any] = {}
        forwarded_payloads: list[dict[str, Any]] = []

        fake_fastapi_mod = types.ModuleType("fastapi")
        fake_fastapi_resp = types.ModuleType("fastapi.responses")

        class FakeFastAPI:
            def __init__(self, **kw: Any) -> None:
                pass

            def get(self, path: str):
                return lambda fn: routes.setdefault(f"GET {path}", fn)

            def post(self, path: str):
                return lambda fn: routes.setdefault(f"POST {path}", fn)

        class FakeRespBase:
            def __init__(self, *, content: Any = None, status_code: int = 200, media_type: str = "application/json") -> None:
                self.content = content
                self.status_code = status_code
                self.media_type = media_type

        fake_fastapi_mod.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
        fake_fastapi_mod.Request = object  # type: ignore[attr-defined]
        fake_fastapi_resp.JSONResponse = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.Response = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.StreamingResponse = lambda it, **kw: FakeRespBase(content=it, **kw)  # type: ignore[attr-defined]

        class FakeHTTPError(Exception):
            pass

        class FakeTimeoutException(FakeHTTPError):
            pass

        class FakeUpstreamResp:
            status_code = 200
            content = b'{"ok":true}'
            headers = {"content-type": "application/json"}

            async def aiter_raw(self):
                yield b"data: {}\n\n"

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeUpstreamResp()

            async def __aexit__(self, *args: Any) -> None:
                return None

        class FakeAsyncClient:
            def __init__(self, **kw: Any) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def aclose(self) -> None:
                return None

            def stream(self, method: str, url: str, **kwargs: Any):
                raw_content = kwargs["content"]
                forwarded_payloads.append(json.loads(raw_content.decode("utf-8")))
                return FakeStreamCtx()

            async def post(self, url: str, **kwargs: Any):
                raw_content = kwargs["content"]
                forwarded_payloads.append(json.loads(raw_content.decode("utf-8")))
                return FakeUpstreamResp()

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
        fake_httpx.Timeout = lambda *a, **kw: kw  # type: ignore[attr-defined]
        fake_httpx.HTTPError = FakeHTTPError  # type: ignore[attr-defined]
        fake_httpx.TimeoutException = FakeTimeoutException  # type: ignore[attr-defined]

        def make_req(payload: dict[str, Any]):
            raw = json.dumps(payload).encode("utf-8")

            async def _stream():
                yield raw

            return types.SimpleNamespace(headers={"authorization": "Bearer tok-ok"}, stream=_stream)

        with patch.dict(
            sys.modules,
            {
                "fastapi": fake_fastapi_mod,
                "fastapi.responses": fake_fastapi_resp,
                "httpx": fake_httpx,
            },
        ):
            modal_vllm.create_fastapi_app("Qwen/Qwen3.5-4B")
            chat_fn = routes["POST /v1/chat/completions"]

            with patch.dict(os.environ, {"MODAL_VLLM_AUTH_TOKEN": "tok-ok"}, clear=False):
                os.environ.pop("MODAL_VLLM_DEFAULT_LORA", None)
                os.environ.pop("MODAL_VLLM_DISABLE_THINKING", None)

                # Default: no default LoRA -> base model; thinking disabled by default
                asyncio.run(chat_fn(make_req({"model": "default", "messages": []})))
                self.assertEqual(forwarded_payloads[-1]["model"], "Qwen/Qwen3.5-4B")
                self.assertEqual(
                    forwarded_payloads[-1]["chat_template_kwargs"],
                    {"enable_thinking": False},
                )

                # Explicit LoRA and explicit chat_template_kwargs are preserved
                asyncio.run(
                    chat_fn(
                        make_req(
                            {
                                "model": "explicit-lora",
                                "messages": [],
                                "chat_template_kwargs": {"enable_thinking": True},
                            }
                        )
                    )
                )
                self.assertEqual(forwarded_payloads[-1]["model"], "explicit-lora")
                self.assertEqual(
                    forwarded_payloads[-1]["chat_template_kwargs"],
                    {"enable_thinking": True},
                )

            # MODAL_VLLM_DEFAULT_LORA overrides default/empty/missing model, preserves explicit
            with patch.dict(
                os.environ,
                {
                    "MODAL_VLLM_AUTH_TOKEN": "tok-ok",
                    "MODAL_VLLM_DEFAULT_LORA": "qwen35-vn-v1",
                    "MODAL_VLLM_DISABLE_THINKING": "false",
                },
            ):
                for req_payload in (
                    {"model": "default", "messages": []},
                    {"model": "", "messages": []},
                    {"messages": []},
                    {"model": "default", "messages": [], "stream": True},
                ):
                    asyncio.run(chat_fn(make_req(req_payload)))
                    self.assertEqual(forwarded_payloads[-1]["model"], "qwen35-vn-v1")
                    self.assertNotIn("chat_template_kwargs", forwarded_payloads[-1])

                asyncio.run(chat_fn(make_req({"model": "other-lora", "messages": []})))
                self.assertEqual(forwarded_payloads[-1]["model"], "other-lora")

            # When available_loras is provided and does not include MODAL_VLLM_DEFAULT_LORA, fallback to served_model
            routes.clear()
            modal_vllm.create_fastapi_app(
                "Qwen/Qwen3.5-4B",
                available_loras=("loaded-lora-a",),
            )
            scoped_chat_fn = routes["POST /v1/chat/completions"]
            with patch.dict(
                os.environ,
                {
                    "MODAL_VLLM_AUTH_TOKEN": "tok-ok",
                    "MODAL_VLLM_DEFAULT_LORA": "missing-lora",
                },
            ):
                asyncio.run(scoped_chat_fn(make_req({"model": "default", "messages": []})))
                self.assertEqual(forwarded_payloads[-1]["model"], "Qwen/Qwen3.5-4B")

            with patch.dict(
                os.environ,
                {
                    "MODAL_VLLM_AUTH_TOKEN": "tok-ok",
                    "MODAL_VLLM_DEFAULT_LORA": "loaded-lora-a",
                },
            ):
                asyncio.run(scoped_chat_fn(make_req({"model": "default", "messages": []})))
                self.assertEqual(forwarded_payloads[-1]["model"], "loaded-lora-a")

    def test_discover_lora_modules_filters_mismatched_base_model(self) -> None:
        import modal_vllm

        with tempfile.TemporaryDirectory() as tmp:
            base_tmp = Path(tmp)
            root = base_tmp / "artifacts"
            root.mkdir()
            for name, base in (
                ("mistral-7b-cf-byo-lora", "mistralai/Mistral-7B-Instruct-v0.2"),
                ("qwen35-4b-bf16-dpo", "Qwen/Qwen3.5-4B"),
            ):
                final_dir = root / name / "final"
                final_dir.mkdir(parents=True, exist_ok=True)
                (final_dir / "adapter_config.json").write_text(
                    json.dumps({"base_model_name_or_path": base}),
                    encoding="utf-8",
                )
            bad_dir = root / "corrupt-lora" / "final"
            bad_dir.mkdir(parents=True, exist_ok=True)
            (bad_dir / "adapter_config.json").write_text("{not-json", encoding="utf-8")

            non_dict_dir = root / "nondict-lora" / "final"
            non_dict_dir.mkdir(parents=True, exist_ok=True)
            (non_dict_dir / "adapter_config.json").write_text('["not-a-dict"]', encoding="utf-8")

            missing_base_dir = root / "missing-base-lora" / "final"
            missing_base_dir.mkdir(parents=True, exist_ok=True)
            (missing_base_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")

            # Invalid adapter directory names (=, whitespace, dot-prefix) & directory config
            for bad_name in ("bad=name", "bad space", "bad\ttab", ".hidden-lora"):
                d = root / bad_name / "final"
                d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_config.json").write_text(
                    json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B"}),
                    encoding="utf-8",
                )
            cfg_is_dir = root / "dir-config-lora" / "final" / "adapter_config.json"
            cfg_is_dir.mkdir(parents=True, exist_ok=True)

            # Symlink escape outside artifacts_dir (directory symlink and config file symlink)
            outside_adapter = base_tmp / "outside-lora"
            outside_final = outside_adapter / "final"
            outside_final.mkdir(parents=True, exist_ok=True)
            (outside_final / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B"}),
                encoding="utf-8",
            )
            (root / "symlink-dir-escape").symlink_to(outside_adapter)
            cfg_escape_dir = root / "symlink-cfg-escape" / "final"
            cfg_escape_dir.mkdir(parents=True, exist_ok=True)
            (cfg_escape_dir / "adapter_config.json").symlink_to(outside_final / "adapter_config.json")

            discovered = modal_vllm._discover_lora_modules(
                artifacts_dir=root,
                max_loras=10,
                base_model="Qwen/Qwen3.5-4B",
            )
            self.assertEqual(
                discovered,
                [f"qwen35-4b-bf16-dpo={root / 'qwen35-4b-bf16-dpo' / 'final'}"],
            )

            # With base_model=None, valid dict JSON still passes while non-dict/corrupt/invalid names/symlinks are rejected
            discovered_any_base = modal_vllm._discover_lora_modules(
                artifacts_dir=root,
                max_loras=10,
                base_model=None,
            )
            self.assertEqual(
                discovered_any_base,
                [
                    f"missing-base-lora={root / 'missing-base-lora' / 'final'}",
                    f"mistral-7b-cf-byo-lora={root / 'mistral-7b-cf-byo-lora' / 'final'}",
                    f"qwen35-4b-bf16-dpo={root / 'qwen35-4b-bf16-dpo' / 'final'}",
                ],
            )

    def test_vllm_v1_flags_and_never_calculate_kv_scales_guard(self) -> None:
        import modal_vllm

        for quant in ("fp8", "awq", "none"):
            cmd = modal_vllm.build_vllm_command(model="Qwen/Qwen3.5-4B", quantization=quant)
            self.assertNotIn("--calculate-kv-scales", cmd)
            kv_idx = cmd.index("--kv-cache-dtype")
            self.assertEqual(cmd[kv_idx + 1], "auto")
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "32")
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "4096")
            self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.85")
            self.assertEqual(cmd[cmd.index("--max-lora-rank") + 1], "16")
            self.assertEqual(cmd[cmd.index("--lora-dtype") + 1], "bfloat16")
            self.assertIn("--async-scheduling", cmd)
            tmpl_raw = cmd[cmd.index("--default-chat-template-kwargs") + 1]
            self.assertEqual(json.loads(tmpl_raw), {"enable_thinking": False})
            comp_raw = cmd[cmd.index("--compilation-config") + 1]
            self.assertEqual(
                json.loads(comp_raw),
                {
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
                },
            )

            spec = modal_vllm.get_serving_spec(model="Qwen/Qwen3.5-4B", quantization=quant)
            self.assertEqual(spec["kv_cache_dtype"], "auto")
            self.assertNotIn("--calculate-kv-scales", spec["vllm_cmd"])

        cmd_fp8_kv = modal_vllm.build_vllm_command(
            model="Qwen/Qwen3.5-4B", quantization="fp8", kv_cache_dtype="fp8"
        )
        self.assertEqual(cmd_fp8_kv[cmd_fp8_kv.index("--kv-cache-dtype") + 1], "fp8")
        self.assertNotIn("--calculate-kv-scales", cmd_fp8_kv)

    def test_runtime_max_loras_cap_snap_enter_warmup_and_commit(self) -> None:
        import modal_vllm

        committed = {"calls": 0, "raise": False}
        popen_cmds: list[list[str]] = []
        http_calls: list[tuple[str, str, dict[str, Any] | None]] = []

        class FakeVol:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> FakeVol:
                return FakeVol()

            def commit(self) -> None:
                committed["calls"] += 1
                if committed["raise"]:
                    raise RuntimeError("transient commit fail")

        fake_modal = types.ModuleType("modal")
        fake_modal.App = lambda name: types.SimpleNamespace(cls=lambda **kw: (lambda c: c))  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVol  # type: ignore[attr-defined]
        fake_modal.Image = types.SimpleNamespace(  # type: ignore[attr-defined]
            debian_slim=lambda **kw: types.SimpleNamespace(
                pip_install=lambda *a: types.SimpleNamespace(env=lambda e: None)
            )
        )
        fake_modal.concurrent = lambda **kw: (lambda c: c)  # type: ignore[attr-defined]
        fake_modal.enter = lambda **kw: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.exit = lambda: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.asgi_app = lambda: (lambda f: f)  # type: ignore[attr-defined]

        fake_proc = types.SimpleNamespace(
            returncode=None,
            poll=lambda: fake_proc.returncode,
            terminate=lambda: setattr(fake_proc, "returncode", 0),
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        prev_modal = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        try:
            reloaded = importlib.reload(modal_vllm)
            srv = reloaded.VllmStudentServer()

            def fake_popen(cmd: list[str], **kw: Any) -> Any:
                popen_cmds.append(cmd)
                return fake_proc

            with (
                patch.object(reloaded.subprocess, "Popen", side_effect=fake_popen),
                patch.object(reloaded, "_wait_for_vllm_ready", return_value=None),
            ):
                # 0 LoRAs -> capped to 1
                cfg = reloaded.resolve_serving_config(max_loras=4)
                srv._start_vllm_and_wait(cfg, [])
                self.assertEqual(popen_cmds[-1][popen_cmds[-1].index("--max-loras") + 1], "1")

                # 2 LoRAs -> capped to 2
                srv._start_vllm_and_wait(cfg, ["lora_a=/a", "lora_b=/b"])
                self.assertEqual(popen_cmds[-1][popen_cmds[-1].index("--max-loras") + 1], "2")

                # snap_enter warms up base model AND loaded_loras[0] with structured response_format
                def fake_local_http(method: str, path: str, payload: dict[str, Any] | None = None, **kw: Any):
                    http_calls.append((method, path, payload))
                    return 200, b"{}"

                with (
                    patch.object(
                        reloaded,
                        "_discover_lora_modules",
                        return_value=["lora_a=/artifacts/lora_a/final", "lora_b=/artifacts/lora_b/final"],
                    ),
                    patch.object(reloaded, "_local_http_request", side_effect=fake_local_http),
                ):
                    committed["raise"] = True  # verify commit exception does not crash snap_enter
                    srv.snap_enter()

            self.assertEqual(committed["calls"], 1)
            chat_calls = [c for c in http_calls if c[1] == "/v1/chat/completions"]
            self.assertEqual(len(chat_calls), 2)
            self.assertEqual(chat_calls[0][2]["model"], "Qwen/Qwen3.5-4B")
            self.assertEqual(chat_calls[1][2]["model"], "lora_a")
            for _, _, body in chat_calls:
                self.assertEqual(body["response_format"]["type"], "json_schema")
                self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertEqual(http_calls[-1][1], "/sleep?level=1")
        finally:
            if prev_modal is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev_modal
            importlib.reload(modal_vllm)

    def test_proxy_zero_copy_raw_bytes_and_pooled_health_client(self) -> None:
        import modal_vllm

        routes: dict[str, Any] = {}
        client_events: dict[str, Any] = {
            "inits": 0,
            "get_urls": [],
            "post_calls": [],
            "stream_calls": [],
            "orjson_loads": 0,
            "orjson_dumps": 0,
        }

        fake_orjson = types.ModuleType("orjson")

        def _fake_orjson_loads(raw: bytes) -> Any:
            client_events["orjson_loads"] += 1
            return json.loads(raw.decode("utf-8"))

        def _fake_orjson_dumps(obj: Any) -> bytes:
            client_events["orjson_dumps"] += 1
            return json.dumps(obj, separators=(",", ":")).encode("utf-8")

        fake_orjson.loads = _fake_orjson_loads  # type: ignore[attr-defined]
        fake_orjson.dumps = _fake_orjson_dumps  # type: ignore[attr-defined]

        fake_fastapi_mod = types.ModuleType("fastapi")
        fake_fastapi_resp = types.ModuleType("fastapi.responses")

        class FakeFastAPI:
            def __init__(self, **kw: Any) -> None:
                pass

            def get(self, path: str):
                return lambda fn: routes.setdefault(f"GET {path}", fn)

            def post(self, path: str):
                return lambda fn: routes.setdefault(f"POST {path}", fn)

        class FakeRespBase:
            def __init__(self, *, content: Any = None, status_code: int = 200, media_type: str = "application/json") -> None:
                self.content = content
                self.status_code = status_code
                self.media_type = media_type

        fake_fastapi_mod.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
        fake_fastapi_mod.Request = object  # type: ignore[attr-defined]
        fake_fastapi_resp.JSONResponse = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.Response = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.StreamingResponse = lambda it, **kw: FakeRespBase(content=it, **kw)  # type: ignore[attr-defined]

        class FakeHTTPError(Exception):
            pass

        class FakeTimeoutException(FakeHTTPError):
            pass

        class FakeUpstreamResp:
            status_code = 200
            content = b'{"ok":true}'
            headers = {"content-type": "application/json"}

            async def aiter_raw(self):
                yield b"data: {}\n\n"

        class FakeStreamCtx:
            async def __aenter__(self):
                return FakeUpstreamResp()

            async def __aexit__(self, *args: Any) -> None:
                return None

        class FakeAsyncClient:
            def __init__(self, **kw: Any) -> None:
                client_events["inits"] += 1

            async def get(self, url: str, **kwargs: Any) -> FakeUpstreamResp:
                client_events["get_urls"].append((url, kwargs.get("timeout")))
                return FakeUpstreamResp()

            def stream(self, method: str, url: str, **kwargs: Any):
                client_events["stream_calls"].append(kwargs)
                return FakeStreamCtx()

            async def post(self, url: str, **kwargs: Any):
                client_events["post_calls"].append(kwargs)
                return FakeUpstreamResp()

            async def aclose(self) -> None:
                return None

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
        fake_httpx.Timeout = lambda *a, **kw: kw  # type: ignore[attr-defined]
        fake_httpx.Limits = lambda *a, **kw: kw  # type: ignore[attr-defined]
        fake_httpx.HTTPError = FakeHTTPError  # type: ignore[attr-defined]
        fake_httpx.TimeoutException = FakeTimeoutException  # type: ignore[attr-defined]

        with patch.dict(
            sys.modules,
            {
                "fastapi": fake_fastapi_mod,
                "fastapi.responses": fake_fastapi_resp,
                "httpx": fake_httpx,
                "orjson": fake_orjson,
            },
        ):
            modal_vllm.create_fastapi_app(
                "Qwen/Qwen3.5-4B",
                is_vllm_alive=lambda: True,
            )
            health_fn = routes["GET /health"]
            chat_fn = routes["POST /v1/chat/completions"]

            # Multiple /health calls reuse the single pooled_client (inits stays 1)
            h1 = asyncio.run(health_fn())
            h2 = asyncio.run(health_fn())
            self.assertEqual(h1.status_code, 200)
            self.assertEqual(h2.status_code, 200)
            self.assertEqual(client_events["inits"], 1)
            self.assertEqual(len(client_events["get_urls"]), 2)
            self.assertEqual(client_events["get_urls"][0][1], modal_vllm.LOCAL_HEALTH_PROBE_TIMEOUT_SEC)

            def make_raw_req(raw: bytes):
                async def _stream():
                    yield raw

                return types.SimpleNamespace(headers={"authorization": "Bearer tok-ok"}, stream=_stream)

            with patch.dict(os.environ, {"MODAL_VLLM_AUTH_TOKEN": "tok-ok"}, clear=False):
                os.environ.pop("MODAL_VLLM_DEFAULT_LORA", None)
                os.environ.pop("MODAL_VLLM_DISABLE_THINKING", None)

                # Unmodified payload (explicit model + explicit chat_template_kwargs):
                # exact raw_body bytes object passed through without orjson.dumps re-serialization
                raw_unmodified = b'{  "model" : "Qwen/Qwen3.5-4B", "chat_template_kwargs": {"enable_thinking": false}, "messages": [] }'
                asyncio.run(chat_fn(make_raw_req(raw_unmodified)))
                self.assertEqual(client_events["post_calls"][-1]["content"], raw_unmodified)
                self.assertEqual(
                    client_events["post_calls"][-1]["headers"],
                    {"content-type": "application/json"},
                )
                self.assertEqual(client_events["orjson_loads"], 1)
                self.assertEqual(client_events["orjson_dumps"], 0)

                # Also zero-copy on streaming requests when unmodified
                raw_stream_unmodified = b'{ "model" : "Qwen/Qwen3.5-4B", "chat_template_kwargs": {"enable_thinking": false}, "stream": true, "messages": [] }'
                asyncio.run(chat_fn(make_raw_req(raw_stream_unmodified)))
                self.assertEqual(client_events["stream_calls"][-1]["content"], raw_stream_unmodified)
                self.assertEqual(client_events["orjson_dumps"], 0)

                # Modified payload (missing model -> rewritten) uses orjson.dumps
                asyncio.run(chat_fn(make_raw_req(b'{"messages":[]}')))
                self.assertEqual(client_events["orjson_dumps"], 1)
                rewritten = json.loads(client_events["post_calls"][-1]["content"].decode("utf-8"))
                self.assertEqual(rewritten["model"], "Qwen/Qwen3.5-4B")
                self.assertEqual(rewritten["chat_template_kwargs"], {"enable_thinking": False})

    def test_cf_byo_lora_timeout_and_step2_transient_retries(self) -> None:
        import cf_byo_lora_upload

        captured_timeouts: list[Any] = []
        attempts: list[str] = []

        class FakeTransportError(Exception):
            pass

        class FakeResponse:
            def __init__(self, payload: dict[str, Any], status_code: int = 200, headers: dict[str, str] | None = None) -> None:
                self._payload = payload
                self.status_code = status_code
                self.headers = headers or {}

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self) -> dict[str, Any]:
                return self._payload

        mode = {"kind": "recover"}

        class FakeClient:
            def __init__(self, timeout: Any = None, follow_redirects: bool = True) -> None:
                captured_timeouts.append(timeout)

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, **kwargs: Any) -> FakeResponse:
                if url.endswith("/ai/finetunes"):
                    attempts.append("create")
                    return FakeResponse({"success": True, "result": {"id": "ft_retry_001"}})
                fname = kwargs["data"]["file_name"]
                attempts.append(fname)
                if fname == "adapter_model.safetensors":
                    n_weights_calls = sum(1 for a in attempts if a == "adapter_model.safetensors")
                    if mode["kind"] == "recover":
                        if n_weights_calls == 1:
                            return FakeResponse({"success": False}, status_code=429, headers={"Retry-After": "0"})
                        if n_weights_calls == 2:
                            raise FakeTransportError("socket reset")
                    elif mode["kind"] == "exhaust":
                        return FakeResponse({"success": False}, status_code=503)
                return FakeResponse({"success": True})

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.Client = FakeClient  # type: ignore[attr-defined]
        fake_httpx.Timeout = lambda **kw: ("Timeout", kw)  # type: ignore[attr-defined]
        fake_httpx.TransportError = FakeTransportError  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = _write_adapter_dir(
                Path(tmp) / "mistral-retry",
                {"model_type": "mistral", "r": 16, "lora_alpha": 32, "quantization": "none"},
                _build_minimal_safetensors(),
            )

            with (
                patch.dict(sys.modules, {"httpx": fake_httpx}),
                patch.object(cf_byo_lora_upload.time, "sleep", return_value=None),
            ):
                res = cf_byo_lora_upload.upload_cf_byo_lora(
                    adapter_dir=adapter_dir,
                    base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                    name="gw-retry",
                    account_id="acct_xyz",
                    api_token="cf_tok_123",
                )
                self.assertEqual(res["finetune_id"], "ft_retry_001")
                self.assertEqual(
                    captured_timeouts[-1],
                    ("Timeout", {"connect": 10.0, "read": 60.0, "write": 300.0, "pool": 10.0}),
                )
                self.assertEqual(attempts.count("adapter_model.safetensors"), 3)

                attempts.clear()
                mode["kind"] = "exhaust"
                with self.assertRaises(RuntimeError):
                    cf_byo_lora_upload.upload_cf_byo_lora(
                        adapter_dir=adapter_dir,
                        base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
                        name="gw-retry",
                        account_id="acct_xyz",
                        api_token="cf_tok_123",
                    )
                self.assertEqual(attempts.count("adapter_model.safetensors"), 3)

    def test_wave_c_serving_flags_enable_lora_false_llguidance_fastsafetensors_and_validation(self) -> None:
        import modal_vllm

        # 1. enable_lora=False + served_model_name omits all LoRA flags & --lora-modules
        cmd_merged = modal_vllm.build_vllm_command(
            model="/artifacts/qwen35-4b-dpo-fp8",
            quantization="none",
            enable_lora=False,
            served_model_name="qwen35-4b-merged-fp8",
            lora_modules=["ignored=/artifacts/ignored/final"],
            structured_outputs_backend="llguidance",
            load_format="fastsafetensors",
            attention_backend="FLASHINFER",
            block_size=32,
            sleep_offload_cudagraph=True,
            language_model_only=True,
            speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        )
        self.assertNotIn("--calculate-kv-scales", cmd_merged)
        self.assertNotIn("--enable-lora", cmd_merged)
        self.assertNotIn("--max-loras", cmd_merged)
        self.assertNotIn("--max-lora-rank", cmd_merged)
        self.assertNotIn("--lora-dtype", cmd_merged)
        self.assertNotIn("--lora-modules", cmd_merged)
        self.assertEqual(cmd_merged[cmd_merged.index("--served-model-name") + 1], "qwen35-4b-merged-fp8")
        self.assertEqual(cmd_merged[cmd_merged.index("--structured-outputs-config.backend") + 1], "guidance")
        self.assertEqual(cmd_merged[cmd_merged.index("--load-format") + 1], "fastsafetensors")
        self.assertEqual(cmd_merged[cmd_merged.index("--attention-backend") + 1], "FLASHINFER")
        self.assertEqual(cmd_merged[cmd_merged.index("--block-size") + 1], "32")
        self.assertIn("--sleep-mode-offload-cudagraph", cmd_merged)
        self.assertIn("--language-model-only", cmd_merged)
        self.assertIn("--enable-prefix-caching", cmd_merged)
        self.assertEqual(cmd_merged[cmd_merged.index("--mamba-cache-mode") + 1], "align")
        spec_json = json.loads(cmd_merged[cmd_merged.index("--speculative-config") + 1])
        self.assertEqual(spec_json, {"method": "mtp", "num_speculative_tokens": 2})

        # 2. Disabling language_model_only and enable_prefix_caching omits those flags
        cmd_disabled = modal_vllm.build_vllm_command(
            language_model_only=False,
            enable_prefix_caching=False,
        )
        self.assertNotIn("--language-model-only", cmd_disabled)
        self.assertNotIn("--enable-prefix-caching", cmd_disabled)
        self.assertNotIn("--mamba-cache-mode", cmd_disabled)
        self.assertNotIn("--load-format", cmd_disabled)
        self.assertNotIn("--sleep-mode-offload-cudagraph", cmd_disabled)

        # 3. Environment variable configuration & strict validation
        with patch.dict(
            os.environ,
            {
                "MODAL_VLLM_ENABLE_LORA": "false",
                "MODAL_VLLM_SERVED_MODEL_NAME": "env-merged-model",
                "MODAL_VLLM_LANGUAGE_MODEL_ONLY": "0",
                "MODAL_VLLM_ENABLE_PREFIX_CACHING": "no",
                "MODAL_VLLM_STRUCTURED_BACKEND": "llguidance",
                "MODAL_VLLM_LOAD_FORMAT": "fastsafetensors",
                "MODAL_VLLM_ATTENTION_BACKEND": "TRITON_ATTN",
                "MODAL_VLLM_BLOCK_SIZE": "16",
                "MODAL_VLLM_SLEEP_OFFLOAD_CUDAGRAPH": "true",
                "MODAL_VLLM_SPECULATIVE_CONFIG": '{"method":"ngram","num_speculative_tokens":3}',
            },
        ):
            env_spec = modal_vllm.get_serving_spec()
            self.assertFalse(env_spec["enable_lora"])
            self.assertEqual(env_spec["served_model_name"], "env-merged-model")
            self.assertFalse(env_spec["language_model_only"])
            self.assertFalse(env_spec["enable_prefix_caching"])
            self.assertIsNone(env_spec["mamba_cache_mode"])
            self.assertEqual(env_spec["structured_outputs_backend"], "guidance")
            self.assertEqual(env_spec["load_format"], "fastsafetensors")
            self.assertEqual(env_spec["attention_backend"], "TRITON_ATTN")
            self.assertEqual(env_spec["block_size"], 16)
            self.assertTrue(env_spec["sleep_offload_cudagraph"])
            self.assertNotIn("--enable-lora", env_spec["vllm_cmd"])
            self.assertIn("--served-model-name", env_spec["vllm_cmd"])

        for bad_kwargs in (
            {"structured_outputs_backend": "outlines"},
            {"load_format": "pt"},
            {"load_format": ""},
            {"block_size": 0},
            {"block_size": True},
            {"speculative_config": "[1, 2]"},
            {"speculative_config": "{bad-json"},
            {"enable_lora": "yes"},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kwargs)):
                modal_vllm.resolve_serving_config(**bad_kwargs)  # type: ignore[arg-type]

        # 4. Dry-run CLI supports new Wave C flags
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SERVING_DIR)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "modal_vllm",
                "--dry-run",
                "--no-enable-lora",
                "--served-model-name",
                "cli-merged",
                "--structured-outputs-backend",
                "llguidance",
                "--load-format",
                "fastsafetensors",
                "--block-size",
                "32",
                "--sleep-offload-cudagraph",
            ],
            cwd=str(SERVING_DIR.parent),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_spec = json.loads(proc.stdout)
        self.assertFalse(cli_spec["enable_lora"])
        self.assertEqual(cli_spec["served_model_name"], "cli-merged")
        self.assertEqual(cli_spec["structured_outputs_backend"], "guidance")
        self.assertEqual(cli_spec["load_format"], "fastsafetensors")
        self.assertEqual(cli_spec["block_size"], 32)
        self.assertTrue(cli_spec["sleep_offload_cudagraph"])
        self.assertNotIn("--enable-lora", cli_spec["vllm_cmd"])
        self.assertIn("--sleep-mode-offload-cudagraph", cli_spec["vllm_cmd"])

    def test_wave_c_volume_v2_region_commit_guard_and_forward_headers(self) -> None:
        import modal_vllm

        volume_calls: list[tuple[str, bool, int | None]] = []
        vol_commits: dict[str, int] = {}
        cls_kwargs_captured: dict[str, Any] = {}

        class FakeVolumeV2:
            def __init__(self, name: str) -> None:
                self.name = name

            @staticmethod
            def from_name(
                name: str,
                create_if_missing: bool = False,
                version: int | None = None,
            ) -> "FakeVolumeV2":
                volume_calls.append((name, create_if_missing, version))
                return FakeVolumeV2(name)

            def commit(self) -> None:
                vol_commits[self.name] = vol_commits.get(self.name, 0) + 1

        class FakeImage:
            @staticmethod
            def debian_slim(python_version: str = "3.11") -> "FakeImage":
                return FakeImage()

            def pip_install(self, *pkgs: str) -> "FakeImage":
                return self

            def env(self, env_vars: dict[str, str]) -> "FakeImage":
                return self

        class FakeAppRegion:
            def __init__(self, name: str) -> None:
                self.name = name

            def cls(
                self,
                *,
                image: Any = None,
                gpu: Any = None,
                cpu: Any = None,
                memory: Any = None,
                max_containers: Any = None,
                scaledown_window: Any = None,
                timeout: Any = None,
                startup_timeout: Any = None,
                enable_memory_snapshot: Any = None,
                experimental_options: Any = None,
                volumes: Any = None,
                region: Any = None,
                routing_region: Any = None,
                secrets: Any = None,
            ):
                cls_kwargs_captured.update(
                    {
                        "cpu": cpu,
                        "memory": memory,
                        "region": region,
                        "routing_region": routing_region,
                        "volumes": volumes,
                    }
                )
                return lambda klass: klass

        fake_modal = types.ModuleType("modal")
        fake_modal.App = FakeAppRegion  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVolumeV2  # type: ignore[attr-defined]
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]
        fake_modal.concurrent = lambda **kw: (lambda c: c)  # type: ignore[attr-defined]
        fake_modal.enter = lambda **kw: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.exit = lambda: (lambda f: f)  # type: ignore[attr-defined]
        fake_modal.asgi_app = lambda: (lambda f: f)  # type: ignore[attr-defined]

        fake_proc = types.SimpleNamespace(
            returncode=None,
            poll=lambda: fake_proc.returncode,
            terminate=lambda: setattr(fake_proc, "returncode", 0),
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        prev_modal = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        try:
            with patch.dict(
                os.environ,
                {
                    "MODAL_VLLM_REGION": "us-east, us-west",
                    "MODAL_VLLM_ROUTING_REGION": "us-east",
                },
            ):
                reloaded = importlib.reload(modal_vllm)

                # Volume v2 only passed for compile cache volume
                self.assertIn(("gw-hf-cache", True, None), volume_calls)
                self.assertIn(("gw-vllm-compile-cache", True, 2), volume_calls)
                self.assertIn(("gw-train-artifacts", True, None), volume_calls)

                # cpu=(4.0, 8.0), memory=16384, region, and routing_region forwarded when supported
                self.assertEqual(cls_kwargs_captured["cpu"], (4.0, 8.0))
                self.assertEqual(cls_kwargs_captured["memory"], 16384)
                self.assertEqual(cls_kwargs_captured["region"], ["us-east", "us-west"])
                self.assertEqual(cls_kwargs_captured["routing_region"], "us-east")

                # snap_enter with MODAL_VLLM_COMMIT_CACHE_ON_SNAP unset skips hf_cache_vol commit
                srv = reloaded.VllmStudentServer()
                popen_cmds: list[list[str]] = []
                warmup_payloads: list[dict[str, Any]] = []
                discover_calls = {"count": 0}

                def fake_discover(**kw: Any) -> list[str]:
                    discover_calls["count"] += 1
                    return []

                def fake_popen(cmd: list[str], **kw: Any) -> Any:
                    popen_cmds.append(cmd)
                    return fake_proc

                def fake_http(method: str, path: str, payload: dict[str, Any] | None = None, **kw: Any):
                    if path == "/v1/chat/completions" and payload is not None:
                        warmup_payloads.append(payload)
                    return 200, b"{}"

                with (
                    patch.object(reloaded.subprocess, "Popen", side_effect=fake_popen),
                    patch.object(reloaded, "_wait_for_vllm_ready", return_value=None),
                    patch.object(reloaded, "_local_http_request", side_effect=fake_http),
                    patch.object(reloaded, "_discover_lora_modules", side_effect=fake_discover),
                ):
                    with patch.dict(
                        os.environ,
                        {
                            "MODAL_VLLM_ENABLE_LORA": "false",
                            "MODAL_VLLM_SERVED_MODEL_NAME": "merged-fp8",
                        },
                    ):
                        os.environ.pop("MODAL_VLLM_COMMIT_CACHE_ON_SNAP", None)
                        srv.snap_enter()
                        self.assertEqual(discover_calls["count"], 0)
                        self.assertEqual(warmup_payloads[-1]["model"], "merged-fp8")
                        self.assertNotIn("--enable-lora", popen_cmds[-1])
                        self.assertEqual(vol_commits.get("gw-hf-cache", 0), 0)
                        self.assertEqual(vol_commits.get("gw-vllm-compile-cache", 0), 1)

                    with patch.dict(os.environ, {"MODAL_VLLM_COMMIT_CACHE_ON_SNAP": "true"}):
                        srv.snap_enter()
                        self.assertEqual(vol_commits.get("gw-hf-cache", 0), 1)
                        self.assertEqual(vol_commits.get("gw-vllm-compile-cache", 0), 2)
        finally:
            if prev_modal is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev_modal
            importlib.reload(modal_vllm)

        # Forwarded custom headers in create_fastapi_app while stripping auth/hop-by-hop headers
        routes: dict[str, Any] = {}
        seen_headers: list[dict[str, str]] = []
        fake_fastapi_mod = types.ModuleType("fastapi")
        fake_fastapi_resp = types.ModuleType("fastapi.responses")

        class FakeFastAPI:
            def __init__(self, **kw: Any) -> None:
                pass

            def get(self, path: str):
                return lambda fn: routes.setdefault(f"GET {path}", fn)

            def post(self, path: str):
                return lambda fn: routes.setdefault(f"POST {path}", fn)

        class FakeRespBase:
            def __init__(self, *, content: Any = None, status_code: int = 200, media_type: str = "application/json") -> None:
                self.content = content
                self.status_code = status_code
                self.media_type = media_type

        fake_fastapi_mod.FastAPI = FakeFastAPI  # type: ignore[attr-defined]
        fake_fastapi_mod.Request = object  # type: ignore[attr-defined]
        fake_fastapi_resp.JSONResponse = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.Response = FakeRespBase  # type: ignore[attr-defined]
        fake_fastapi_resp.StreamingResponse = lambda it, **kw: FakeRespBase(content=it, **kw)  # type: ignore[attr-defined]

        class FakeAsyncClient:
            def __init__(self, **kw: Any) -> None:
                pass

            async def aclose(self) -> None:
                return None

            async def post(self, url: str, **kwargs: Any):
                seen_headers.append(dict(kwargs["headers"]))
                return types.SimpleNamespace(
                    status_code=200,
                    content=b'{"ok":true}',
                    headers={"content-type": "application/json"},
                )

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
        fake_httpx.Timeout = lambda *a, **kw: kw  # type: ignore[attr-defined]
        fake_httpx.HTTPError = Exception  # type: ignore[attr-defined]
        fake_httpx.TimeoutException = Exception  # type: ignore[attr-defined]

        with patch.dict(
            sys.modules,
            {
                "fastapi": fake_fastapi_mod,
                "fastapi.responses": fake_fastapi_resp,
                "httpx": fake_httpx,
            },
        ):
            modal_vllm.create_fastapi_app("Qwen/Qwen3.5-4B")
            chat_fn = routes["POST /v1/chat/completions"]
            raw = b'{"model":"Qwen/Qwen3.5-4B","chat_template_kwargs":{"enable_thinking":false},"messages":[]}'

            async def _stream():
                yield raw

            req = types.SimpleNamespace(
                headers={
                    "authorization": "Bearer tok-ok",
                    "host": "modal.example",
                    "x-api-key": "secret-leak",
                    "x-request-id": "req-123\r\nEvil: injected",
                    "x-custom-tenant": "vn-prod",
                    "traceparent": "00-abc-def-01",
                },
                stream=_stream,
            )
            with patch.dict(os.environ, {"MODAL_VLLM_AUTH_TOKEN": "tok-ok"}):
                resp = asyncio.run(chat_fn(req))
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                seen_headers[-1],
                {
                    "content-type": "application/json",
                    "x-request-id": "req-123Evil: injected",
                    "x-custom-tenant": "vn-prod",
                    "traceparent": "00-abc-def-01",
                },
            )


if __name__ == "__main__":
    unittest.main()
