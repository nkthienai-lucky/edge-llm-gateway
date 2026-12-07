"""Offline unit tests for BF16 LoRA merge + leakage-guarded FP8 quantization."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

from gw_train.common import load_jsonl, write_jsonl
from gw_train.merge_and_quantize_modal import (
    DEFAULT_BASE_MODEL,
    DEFAULT_IGNORE_MODULES,
    main as merge_quant_main,
    merge_lora_to_bf16,
    prepare_calibration_dataset,
    quantize_fp8_calibrated,
    resolve_merge_quant_config,
    run_merge_and_quantize_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_JSONL = REPO_ROOT / "eval" / "dev.jsonl"
HELD_OUT_JSONL = REPO_ROOT / "eval" / "held_out.jsonl"


class MergeAndQuantizeTests(unittest.TestCase):
    def test_resolve_config_defaults_and_validation(self) -> None:
        cfg = resolve_merge_quant_config()
        self.assertEqual(cfg["base_model"], DEFAULT_BASE_MODEL)
        self.assertEqual(cfg["calibration_file"], "eval/dev.jsonl")
        self.assertEqual(cfg["held_out_file"], "eval/held_out.jsonl")
        self.assertEqual(cfg["leakage_check_file"], "eval/held_out.jsonl")
        self.assertGreaterEqual(cfg["num_calibration_samples"], 256)
        self.assertLessEqual(cfg["num_calibration_samples"], 512)
        self.assertEqual(cfg["scheme"], "FP8_DYNAMIC")
        self.assertFalse(cfg["calibrate_kv"])
        self.assertEqual(
            cfg["ignore_modules"],
            ["re:.*lm_head", "re:.*visual.*", "re:.*linear_attn.*", "re:.*mtp.*"],
        )
        self.assertEqual(tuple(cfg["ignore_modules"]), DEFAULT_IGNORE_MODULES)

        cfg_fp8 = resolve_merge_quant_config(
            scheme="fp8",
            calibrate_kv=True,
            num_calibration_samples=512,
            leakage_check_file="eval/custom_held_out.jsonl",
            hf_repo="kymthin/qwen35-4b-dpo-fp8",
        )
        self.assertEqual(cfg_fp8["scheme"], "FP8")
        self.assertTrue(cfg_fp8["calibrate_kv"])
        self.assertEqual(cfg_fp8["num_calibration_samples"], 512)
        self.assertEqual(cfg_fp8["held_out_file"], "eval/custom_held_out.jsonl")
        self.assertEqual(cfg_fp8["hf_repo"], "kymthin/qwen35-4b-dpo-fp8")

        for bad_kwargs in (
            {"scheme": "INT4"},
            {"num_calibration_samples": 0},
            {"num_calibration_samples": True},
            {"calibrate_kv": "yes"},
            {"strip_vision_tower": 1},
            {"ignore_modules": []},
            {"ignore_modules": "re:.*lm_head"},
            {"gpu": "A100"},
            {"max_containers": 2},
            {"hf_repo": "owner/../bad"},
            {"similarity_threshold": 0.0},
            {"held_out_file": "a.jsonl", "leakage_check_file": "b.jsonl"},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kwargs)):
                resolve_merge_quant_config(**bad_kwargs)  # type: ignore[arg-type]

    def test_calibration_leakage_guard_strips_held_out_and_rejects_empty(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        held_out_rows = load_jsonl(HELD_OUT_JSONL)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mixed_calib = tmp_path / "mixed_calib.jsonl"
            write_jsonl(mixed_calib, dev_rows[:6] + [held_out_rows[0], held_out_rows[1], dev_rows[0]])

            selected, stats, _, _ = prepare_calibration_dataset(
                mixed_calib,
                HELD_OUT_JSONL,
                num_samples=4,
            )
            self.assertEqual(len(selected), 4)
            self.assertEqual(stats["removed_held_out"], 2)
            self.assertEqual(stats["removed_duplicates"], 1)
            self.assertEqual(stats["kept_count"], 6)

            only_leaks = tmp_path / "only_leaks.jsonl"
            write_jsonl(only_leaks, [held_out_rows[0]])
            with self.assertRaisesRegex(ValueError, "0 remaining samples"):
                prepare_calibration_dataset(only_leaks, HELD_OUT_JSONL)

            with self.assertRaises(FileNotFoundError):
                prepare_calibration_dataset(mixed_calib, tmp_path / "missing_held_out.jsonl")

    def test_merge_lora_to_bf16_and_quantize_fp8_with_mocked_ml_stack(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)[:4]
        held_out_rows = load_jsonl(HELD_OUT_JSONL)

        captured: dict[str, Any] = {
            "model_loads": [],
            "peft_loads": [],
            "merge_calls": 0,
            "modifiers": [],
            "oneshot_calls": [],
            "forward_prompts": [],
        }

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                return None

        class FakeNoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> None:
                return None

        class FakeFiniteResult:
            def __init__(self, ok: bool) -> None:
                self._ok = ok

            def all(self) -> "FakeFiniteResult":
                return self

            def item(self) -> bool:
                return self._ok

        class FakeTensor:
            def __init__(self, values: list[float]) -> None:
                self.values = values
                self.shape = (1, 4, len(values))

            def to(self, device: Any) -> "FakeTensor":
                return self

        logits_mode = {"finite": True}

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]
        fake_torch.no_grad = lambda: FakeNoGrad()  # type: ignore[attr-defined]
        fake_torch.isfinite = lambda tensor: FakeFiniteResult(logits_mode["finite"])  # type: ignore[attr-defined]

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = types.SimpleNamespace(from_list=lambda rows: rows)  # type: ignore[attr-defined]

        class FakeBaseModel:
            def __init__(self) -> None:
                self.device = "cuda:0"
                self.visual = object()
                self.config = types.SimpleNamespace(vision_config={"hidden_size": 1024})

            def save_pretrained(self, out_dir: str, **kwargs: Any) -> None:
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "config.json").write_text("{}", encoding="utf-8")

            def __call__(self, **kwargs: Any) -> Any:
                captured["forward_prompts"].append(kwargs)
                return types.SimpleNamespace(logits=FakeTensor([0.1, -0.2, 0.3]))

        class FakePeftWrapper:
            def __init__(self, base: FakeBaseModel) -> None:
                self.base = base

            def merge_and_unload(self) -> FakeBaseModel:
                captured["merge_calls"] += 1
                return self.base

        class FakePeftModel:
            @staticmethod
            def from_pretrained(base: FakeBaseModel, adapter_dir: str) -> FakePeftWrapper:
                captured["peft_loads"].append(adapter_dir)
                return FakePeftWrapper(base)

        fake_peft = types.ModuleType("peft")
        fake_peft.PeftModel = FakePeftModel  # type: ignore[attr-defined]

        class FakeTokenizer:
            pad_token = None
            eos_token = "</s>"

            @staticmethod
            def from_pretrained(source: str, **kwargs: Any) -> "FakeTokenizer":
                return FakeTokenizer()

            def apply_chat_template(
                self,
                msgs: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                return json.dumps({"msgs": msgs, "enable_thinking": enable_thinking}, ensure_ascii=False)

            def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
                return {"input_ids": FakeTensor([1.0, 2.0])}

            def save_pretrained(self, out_dir: str) -> None:
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "tokenizer_config.json").write_text("{}", encoding="utf-8")

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(source: str, **kwargs: Any) -> FakeBaseModel:
                captured["model_loads"].append((source, kwargs))
                return FakeBaseModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]

        def fake_quantization_modifier(**kwargs: Any) -> dict[str, Any]:
            captured["modifiers"].append(kwargs)
            return {"modifier": "QuantizationModifier", **kwargs}

        def fake_oneshot(**kwargs: Any) -> FakeBaseModel:
            captured["oneshot_calls"].append(kwargs)
            out = Path(kwargs["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "config.json").write_text('{"quantization_config":{"format":"fp8"}}', encoding="utf-8")
            return kwargs["model"]

        fake_llmcompressor = types.ModuleType("llmcompressor")
        fake_llmcompressor.oneshot = fake_oneshot  # type: ignore[attr-defined]
        fake_llmcompressor_mods = types.ModuleType("llmcompressor.modifiers")
        fake_llmcompressor_quant = types.ModuleType("llmcompressor.modifiers.quantization")
        fake_llmcompressor_quant.QuantizationModifier = fake_quantization_modifier  # type: ignore[attr-defined]

        mock_mods = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "llmcompressor": fake_llmcompressor,
            "llmcompressor.modifiers": fake_llmcompressor_mods,
            "llmcompressor.modifiers.quantization": fake_llmcompressor_quant,
        }
        prev = {k: sys.modules.get(k) for k in mock_mods}
        sys.modules.update(mock_mods)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                adapter_dir = tmp_path / "adapter"
                adapter_dir.mkdir()
                (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

                merged_dir = tmp_path / "merged_bf16"
                fp8_dir = tmp_path / "fp8_out"

                merge_res = merge_lora_to_bf16(
                    base_model="Qwen/Qwen3.5-4B",
                    adapter_path=adapter_dir,
                    merged_output_dir=merged_dir,
                    strip_vision_tower=True,
                )
                self.assertTrue(merge_res["stripped_vision_tower"])
                self.assertEqual(captured["merge_calls"], 1)
                self.assertEqual(captured["model_loads"][0][1]["torch_dtype"], "bf16")
                self.assertTrue((merged_dir / "config.json").is_file())
                self.assertTrue((merged_dir / "tokenizer_config.json").is_file())

                # Calibration with 1 leaked held_out row strips it before oneshot, default calibrate_kv=False
                quant_res = quantize_fp8_calibrated(
                    merged_model_dir=merged_dir,
                    fp8_output_dir=fp8_dir,
                    calibration_rows=dev_rows + [held_out_rows[0]],
                    held_out_file=HELD_OUT_JSONL,
                    scheme="FP8",
                    calibrate_kv=False,
                )
                self.assertEqual(quant_res["leakage_stats"]["removed_held_out"], 1)
                self.assertEqual(quant_res["calibration_samples"], len(dev_rows))
                self.assertTrue(quant_res["sanity_check"]["passed"])
                self.assertEqual(len(captured["forward_prompts"]), 1)
                mod0 = captured["modifiers"][-1]
                self.assertEqual(mod0["scheme"], "FP8")
                self.assertEqual(mod0["ignore"], list(DEFAULT_IGNORE_MODULES))
                self.assertNotIn("kv_cache_scheme", mod0)
                self.assertEqual(len(captured["oneshot_calls"][-1]["dataset"]), len(dev_rows))

                # calibrate_kv=True adds kv_cache_scheme while keeping linear_attn ignored
                quant_kv_res = quantize_fp8_calibrated(
                    merged_model_dir=merged_dir,
                    fp8_output_dir=tmp_path / "fp8_kv_out",
                    calibration_rows=dev_rows,
                    held_out_file=HELD_OUT_JSONL,
                    scheme="FP8_DYNAMIC",
                    calibrate_kv=True,
                )
                self.assertTrue(quant_kv_res["calibrate_kv"])
                mod_kv = captured["modifiers"][-1]
                self.assertIn("kv_cache_scheme", mod_kv)
                self.assertIn("re:.*linear_attn.*", mod_kv["ignore"])

                # Non-finite logits fail sanity check loudly
                logits_mode["finite"] = False
                with self.assertRaisesRegex(RuntimeError, "non-finite logits"):
                    quantize_fp8_calibrated(
                        merged_model_dir=merged_dir,
                        fp8_output_dir=tmp_path / "fp8_bad",
                        calibration_rows=dev_rows,
                        held_out_file=HELD_OUT_JSONL,
                    )
        finally:
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

    def test_dry_run_pipeline_and_cli_and_modal_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_cfg = Path(tmp) / "merge_quant_dry_run.json"
            cfg = resolve_merge_quant_config(
                calibration_file=str(DEV_JSONL),
                held_out_file=str(HELD_OUT_JSONL),
                num_calibration_samples=32,
            )
            summary = run_merge_and_quantize_pipeline(cfg, dry_run=True, out_config_path=out_cfg)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["calibration_count"], 32)
            self.assertEqual(summary["leakage_stats"]["removed_held_out"], 0)
            self.assertEqual(summary["modal_spec"]["gpu"], "L4")
            self.assertEqual(summary["modal_spec"]["ignore_modules"], list(DEFAULT_IGNORE_MODULES))
            self.assertTrue(out_cfg.is_file())

        # In-process CLI --dry-run runs cleanly and writes --out-config
        with tempfile.TemporaryDirectory() as tmp:
            cli_out_path = Path(tmp) / "cli_cfg.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = merge_quant_main(
                    [
                        "--dry-run",
                        "--calibration-file",
                        str(DEV_JSONL),
                        "--held-out",
                        str(HELD_OUT_JSONL),
                        "--num-calibration-samples",
                        "16",
                        "--out-config",
                        str(cli_out_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out_path.is_file())
            inproc_out = json.loads(buf.getvalue())
            self.assertEqual(inproc_out["calibration_count"], 16)

        # Subprocess CLI --dry-run runs with stdlib only
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "training" / "src")
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gw_train.merge_and_quantize_modal",
                "--dry-run",
                "--scheme",
                "FP8",
                "--calibrate-kv",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        cli_out = json.loads(proc.stdout)
        self.assertTrue(cli_out["dry_run"])
        self.assertEqual(cli_out["config"]["scheme"], "FP8")
        self.assertTrue(cli_out["config"]["calibrate_kv"])
        self.assertEqual(cli_out["leakage_stats"]["removed_held_out"], 0)
        self.assertEqual(cli_out["calibration_count"], 64)

        # Modal module-level registration with FakeModal
        fake_modal = types.ModuleType("modal")
        captured_fn_kwargs: dict[str, Any] = {}

        class FakeVolume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> dict[str, Any]:
                return {"name": name}

        class FakeImage:
            @staticmethod
            def debian_slim(python_version: str = "3.11") -> "FakeImage":
                return FakeImage()

            def pip_install(self, *pkgs: str) -> "FakeImage":
                captured_fn_kwargs["pkgs"] = pkgs
                return self

            def env(self, env_vars: dict[str, str]) -> "FakeImage":
                return self

        class FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def function(self, **kwargs: Any):
                captured_fn_kwargs["fn_kwargs"] = kwargs
                return lambda fn: fn

            def local_entrypoint(self):
                return lambda fn: fn

        fake_modal.App = FakeApp  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]

        import gw_train.merge_and_quantize_modal as mq_mod

        prev_modal = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        mod_name = "gw_train._test_merge_quant_modal"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, mq_mod.__file__)
            assert spec is not None and spec.loader is not None
            reloaded = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = reloaded
            spec.loader.exec_module(reloaded)
            app_obj, fn_obj, _, _ = reloaded.create_modal_app()
            self.assertEqual(app_obj.name, "gw-merge-and-quantize")
            self.assertEqual(fn_obj.__qualname__, "run_merge_and_quantize_job")
            self.assertIn("llmcompressor>=0.5.0", captured_fn_kwargs["pkgs"])
            self.assertEqual(captured_fn_kwargs["fn_kwargs"]["gpu"], "L4")
            self.assertEqual(captured_fn_kwargs["fn_kwargs"]["max_containers"], 1)
        finally:
            sys.modules.pop(mod_name, None)
            if prev_modal is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev_modal


if __name__ == "__main__":
    unittest.main()
