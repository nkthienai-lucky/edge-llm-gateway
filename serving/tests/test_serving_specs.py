"""Offline unit tests for serving/ (Modal vLLM GPU Snapshots + CF BYO-LoRA uploader)."""

from __future__ import annotations

import ast
import importlib
import json
import os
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
                    # Only optional `try: import modal except ImportError:` is allowed.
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
            [sys.executable, "-B", "-m", "modal_vllm", "--dry-run"],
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

    def test_modal_cls_registers_module_level_when_modal_available(self) -> None:
        import modal_vllm

        captured_cls_kwargs: dict[str, Any] = {}
        captured_methods: dict[str, Any] = {}

        fake_modal = types.ModuleType("modal")

        class FakeVolume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> dict[str, Any]:
                return {"name": name, "create_if_missing": create_if_missing}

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
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]
        fake_modal.enter = fake_enter  # type: ignore[attr-defined]
        fake_modal.exit = fake_exit  # type: ignore[attr-defined]
        fake_modal.asgi_app = fake_asgi_app  # type: ignore[attr-defined]

        prev = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        try:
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
            adapter_dir = Path(tmp) / "mistral-vn-lora"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "model_type": "mistral",
                        "r": 16,
                        "lora_alpha": 32,
                        "quantization": "none",
                    }
                ),
                encoding="utf-8",
            )
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"SAFETENSORS_FAKE_WEIGHTS")

            result = cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                adapter_dir,
                base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora",
            )
            self.assertTrue(result["valid"])
            self.assertEqual(result["model_type"], "mistral")
            self.assertEqual(result["r"], 16)
            self.assertEqual(result["quantization"], "none")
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

    def test_cf_byo_lora_validator_rejects_invalid_adapters(self) -> None:
        import cf_byo_lora_upload

        def make_adapter(
            root: Path,
            cfg: dict[str, Any],
            weights_size: int = 128,
        ) -> Path:
            root.mkdir(parents=True, exist_ok=True)
            (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            weights = root / "adapter_model.safetensors"
            with weights.open("wb") as handle:
                if weights_size > 0:
                    handle.seek(weights_size - 1)
                    handle.write(b"\x00")
            return root

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Quantized (quantization != none, quantization_config, load_in_4bit, load_in_8bit)
            for idx, bad_cfg in enumerate(
                [
                    {"model_type": "mistral", "r": 16, "quantization": "4bit"},
                    {"model_type": "mistral", "r": 16, "quantization": "none", "quantization_config": {"bits": 4}},
                    {"model_type": "mistral", "r": 16, "quantization": "none", "load_in_4bit": True},
                    {"model_type": "mistral", "r": 16, "quantization": "none", "load_in_8bit": True},
                ]
            ):
                bad_dir = make_adapter(tmp_path / f"quant_{idx}", bad_cfg)
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 2. Rank > 32 or < 1
            for idx, bad_r in enumerate([33, 64, 0, -1, True]):
                bad_dir = make_adapter(
                    tmp_path / f"rank_{idx}",
                    {"model_type": "mistral", "r": bad_r, "quantization": "none"},
                )
                with self.assertRaises(ValueError):
                    cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                        bad_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                    )

            # 3. Unsupported model_type and unsupported/mismatched CF base model
            bad_type_dir = make_adapter(
                tmp_path / "bad_type",
                {"model_type": "qwen2", "r": 16, "quantization": "none"},
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    bad_type_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            good_mistral_dir = make_adapter(
                tmp_path / "good_mistral",
                {"model_type": "mistral", "r": 16, "quantization": "none"},
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    good_mistral_dir, base_model="@cf/qwen/qwen3.5-4b-lora"
                )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    good_mistral_dir, base_model="@cf/meta/llama-2-7b-chat-hf-lora"
                )

            # 4. Empty adapter_model.safetensors
            empty_dir = make_adapter(
                tmp_path / "empty_weights",
                {"model_type": "mistral", "r": 16, "quantization": "none"},
                weights_size=0,
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    empty_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
                )

            # 5. Oversized (>= 300 MB)
            oversized_dir = make_adapter(
                tmp_path / "oversized",
                {"model_type": "mistral", "r": 16, "quantization": "none"},
                weights_size=300 * 1024 * 1024,
            )
            with self.assertRaises(ValueError):
                cf_byo_lora_upload.validate_cf_byo_lora_adapter(
                    oversized_dir, base_model="@cf/mistral/mistral-7b-instruct-v0.2-lora"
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
            def __init__(self, timeout: float = 60.0) -> None:
                self.timeout = timeout

            def __enter__(self) -> FakeClient:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, **kwargs: Any) -> FakeResponse:
                recorded_calls.append({"url": url, "kwargs": kwargs})
                return FakeResponse()

        fake_httpx = types.ModuleType("httpx")
        fake_httpx.Client = FakeClient  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "mistral-live"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"model_type": "mistral", "r": 16, "quantization": "none"}),
                encoding="utf-8",
            )
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"LIVE_WEIGHTS")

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
