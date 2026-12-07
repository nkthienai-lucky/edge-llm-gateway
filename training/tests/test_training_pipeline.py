"""Offline unit tests for the M3 training & data synthesis pipeline (stdlib unittest)."""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import inspect
import io
import json
import os
import struct
import sys
import tempfile
import threading
import types
import unicodedata
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import gw_train.train_modal_bf16_dpo as modal_mod
from gw_train.common import (
    DEFAULT_HTTP_USER_AGENT,
    apply_chat_template_no_thinking as common_apply_chat_template_no_thinking,
    compute_field_f1,
    evaluate_predictions,
    extract_sft_messages,
    filter_training_leakage,
    load_jsonl,
    normalize_prompt_text,
    safe_http_post_json,
    validate_json_against_schema,
    write_jsonl,
)
from gw_train.synth_teacher import (
    _extract_teacher_text,
    _validate_seed_output,
    call_teacher_chat_completions,
    generate_bilingual_seeds,
    main as synth_main,
    strip_vietnamese_diacritics,
    synthesize_datasets,
)
from gw_train.train_modal_bf16_dpo import (
    CF_BYO_LORA_MAX_BYTES,
    ModalTrainingConfig,
    _train_bf16_sft_and_dpo_remote,
    apply_chat_template_no_thinking,
    format_dpo_examples,
    main as modal_main,
    run_modal_pipeline,
    validate_cf_byo_lora_adapter,
    validate_modal_config,
)
from gw_train.train_qlora_local import (
    DEFAULT_MODEL,
    QLoRALocalConfig,
    _run_gpu_qlora_training,
    main as qlora_main,
    run_local_qlora,
    validate_rtx5060_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_JSONL = REPO_ROOT / "eval" / "dev.jsonl"
HELD_OUT_JSONL = REPO_ROOT / "eval" / "held_out.jsonl"


def _oracle_prediction_for_row(row: dict[str, Any]) -> dict[str, Any]:
    """Construct an OpenAI-style response dict representing the exact ground truth."""
    task_type = row["task_type"]
    if task_type == "tool_call":
        if row.get("should_abstain"):
            msg: dict[str, Any] = {"role": "assistant", "content": "Cannot call tool without required params.", "tool_calls": []}
        else:
            tc = row["expected_tool_call"]
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{row['id']}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                ],
            }
    else:
        msg = {
            "role": "assistant",
            "content": json.dumps(row["expected_json"], ensure_ascii=False),
        }
    return {"choices": [{"index": 0, "message": msg}]}


class LeakageGuardTests(unittest.TestCase):
    def test_strips_exact_case_nfd_whitespace_and_paraphrase_and_deduplicates(self) -> None:
        held_out_rows = load_jsonl(HELD_OUT_JSONL)
        dev_rows = load_jsonl(DEV_JSONL)
        self.assertGreaterEqual(len(held_out_rows), 40)
        self.assertGreaterEqual(len(dev_rows), 60)

        leaked_row = held_out_rows[0]
        leaked_user = leaked_row["messages"][1]["content"]

        # 1. Exact duplicate of held_out
        cand_exact = {
            "id": "leak-exact",
            "messages": [
                {"role": "system", "content": "Different system prompt."},
                {"role": "user", "content": leaked_user},
            ],
        }
        # 2. Case + extra whitespace + Unicode NFD variant of held_out
        cand_nfd_ws = {
            "id": "leak-nfd-ws",
            "messages": [
                {
                    "role": "user",
                    "content": "  " + unicodedata.normalize("NFD", leaked_user).upper().replace(" ", "   ") + "  ",
                }
            ],
        }
        # 3. Slight paraphrase (>= 0.85 similarity) of held_out[1]
        leaked_user_2 = held_out_rows[1]["messages"][1]["content"]
        paraphrased = leaked_user_2.replace("xe máy", "xe gắn máy").replace("đã cấp", "có")
        cand_paraphrase = {
            "id": "leak-paraphrase",
            "messages": [{"role": "user", "content": paraphrased}],
        }

        # 4. Two genuine dev rows, with internal duplicate & near-duplicate
        clean_1 = dev_rows[0]
        clean_1_dup = {
            "id": "dup-dev-0",
            "messages": [
                {
                    "role": "user",
                    "content": "  " + dev_rows[0]["messages"][1]["content"].lower() + " ",
                }
            ],
        }
        clean_2 = dev_rows[1]

        stats: dict[str, int] = {}
        kept = filter_training_leakage(
            [cand_exact, cand_nfd_ws, cand_paraphrase, clean_1, clean_1_dup, clean_2],
            HELD_OUT_JSONL,
            stats_out=stats,
        )
        kept_ids = [r["id"] for r in kept]
        self.assertEqual(kept_ids, [dev_rows[0]["id"], dev_rows[1]["id"]])
        self.assertEqual(stats["removed_held_out"], 3)
        self.assertEqual(stats["removed_duplicates"], 1)
        self.assertEqual(stats["kept_count"], 2)

    def test_extract_prompt_and_filter_flywheel_input_redacted_list_and_missing_held_out(self) -> None:
        held_out_rows = load_jsonl(HELD_OUT_JSONL)
        dev_rows = load_jsonl(DEV_JSONL)
        leaked_flywheel = {
            "id": "flw-leaked",
            "input_redacted_json": json.dumps(held_out_rows[0]["messages"], ensure_ascii=False),
            "output_json": "{}",
        }
        clean_flywheel = {
            "id": "flw-clean",
            "input_redacted_json": json.dumps(dev_rows[0]["messages"], ensure_ascii=False),
            "output_json": "{}",
        }
        stats: dict[str, int] = {}
        kept = filter_training_leakage([leaked_flywheel, clean_flywheel], HELD_OUT_JSONL, stats_out=stats)
        self.assertEqual([r["id"] for r in kept], ["flw-clean"])
        self.assertEqual(stats["removed_held_out"], 1)
        self.assertEqual(stats["removed_empty"], 0)

        with self.assertRaises(FileNotFoundError):
            filter_training_leakage([clean_flywheel], Path("/nonexistent/held_out.jsonl"))

        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(lora_r=True))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_modal_config(ModalTrainingConfig(lora_r=True))  # type: ignore[arg-type]

    def test_modal_app_registers_module_level_function_when_modal_available(self) -> None:
        fake_modal = types.ModuleType("modal")

        class FakeVolume:
            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> dict[str, Any]:
                return {"name": name, "create_if_missing": create_if_missing}

        class FakeImage:
            @staticmethod
            def debian_slim(python_version: str = "3.11") -> "FakeImage":
                return FakeImage()

            def pip_install(self, *pkgs: str) -> "FakeImage":
                return self

        class FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def function(self, **kwargs: Any):
                def decorator(fn: Any) -> Any:
                    return fn
                return decorator

        fake_modal.App = FakeApp  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]

        prev = sys.modules.get("modal")
        sys.modules["modal"] = fake_modal
        mod_name = "gw_train._test_modal_app_reg"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, modal_mod.__file__)
            assert spec is not None and spec.loader is not None
            reloaded = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = reloaded
            spec.loader.exec_module(reloaded)
            app_obj, fn_obj, _, _ = reloaded.create_modal_app()
            self.assertEqual(app_obj.name, "gw-train-bf16-dpo")
            self.assertEqual(fn_obj.__qualname__, "run_bf16_dpo_job")
            self.assertNotIn("<locals>", fn_obj.__qualname__)
        finally:
            sys.modules.pop(mod_name, None)
            if prev is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev
            self.assertIs(modal_mod.ModalTrainingConfig, ModalTrainingConfig)

    def test_dev_split_has_zero_leakage_against_held_out(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        stats: dict[str, int] = {}
        kept = filter_training_leakage(dev_rows, HELD_OUT_JSONL, stats_out=stats)
        self.assertEqual(len(kept), len(dev_rows))
        self.assertEqual(stats["removed_held_out"], 0)
        self.assertEqual(stats["removed_duplicates"], 0)

    def test_normalize_prompt_text_vietnamese_nfc(self) -> None:
        nfd = unicodedata.normalize("NFD", "  HỒ   Chí   Minh  ")
        self.assertEqual(normalize_prompt_text(nfd), "hồ chí minh")


class QLoRALocalTests(unittest.TestCase):
    def test_rejects_unsafe_rtx5060_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(per_device_train_batch_size=2))
        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(max_seq_length=4096))
        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(gradient_accumulation_steps=8))
        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(lora_r=32))
        with self.assertRaises(ValueError):
            validate_rtx5060_config(QLoRALocalConfig(optim="adamw_torch"))
        # Allowed RTX 5060 optimizers (adamw_8bit default avoids PCIe Unified Memory thrashing)
        self.assertEqual(QLoRALocalConfig().optim, "adamw_8bit")
        for ok_optim in ("adamw_8bit", "paged_adamw_8bit", "adamw_torch_fused"):
            validate_rtx5060_config(QLoRALocalConfig(optim=ok_optim))

    def test_dry_run_strips_held_out_and_passes_on_dev_fixture(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        held_out_rows = load_jsonl(HELD_OUT_JSONL)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mixed_dataset = tmp_path / "mixed_train.jsonl"
            out_cfg = tmp_path / "qlora_dry_run.json"
            # Mix all dev rows + 2 held_out leaks + 1 internal duplicate
            write_jsonl(mixed_dataset, dev_rows + [held_out_rows[0], held_out_rows[1], dev_rows[0]])

            summary = run_local_qlora(
                QLoRALocalConfig(
                    model_name=DEFAULT_MODEL,
                    dataset_path=str(mixed_dataset),
                    held_out_path=str(HELD_OUT_JSONL),
                ),
                dry_run=True,
                out_config_path=out_cfg,
            )
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["config"]["model_name"], "Qwen/Qwen3.5-4B")
            self.assertEqual(summary["sample_count"], len(dev_rows))
            self.assertEqual(summary["leakage_stats"]["removed_held_out"], 2)
            self.assertEqual(summary["leakage_stats"]["removed_duplicates"], 1)
            self.assertEqual(len(summary["dataset_sha256"]), 64)
            self.assertTrue(out_cfg.is_file())

            rc = qlora_main(
                [
                    "--dry-run",
                    "--dataset",
                    str(DEV_JSONL),
                    "--held-out",
                    str(HELD_OUT_JSONL),
                    "--out-config",
                    str(tmp_path / "cli_cfg.json"),
                ]
            )
            self.assertEqual(rc, 0)

    def test_wave_c_rtx5060_cuda_device_map_alloc_conf_and_cut_cross_entropy(self) -> None:
        from unittest.mock import patch

        from gw_train.train_qlora_local import _maybe_apply_cut_cross_entropy

        sentinel_model = object()
        # 1. Degrades cleanly when cut_cross_entropy is not installed
        with patch("importlib.util.find_spec", return_value=None):
            out_model, patched = _maybe_apply_cut_cross_entropy(sentinel_model)
            self.assertIs(out_model, sentinel_model)
            self.assertFalse(patched)

        # 2. Hooks cut_cross_entropy.transformers.cce_patch when installed
        cce_calls: list[Any] = []
        fake_cce_root = types.ModuleType("cut_cross_entropy")
        fake_cce_tx = types.ModuleType("cut_cross_entropy.transformers")

        def fake_cce_patch(model: Any) -> Any:
            cce_calls.append(model)
            return ("patched", model)

        fake_cce_tx.cce_patch = fake_cce_patch  # type: ignore[attr-defined]
        with (
            patch.dict(
                sys.modules,
                {
                    "cut_cross_entropy": fake_cce_root,
                    "cut_cross_entropy.transformers": fake_cce_tx,
                },
            ),
            patch("importlib.util.find_spec", side_effect=lambda name: object() if name == "cut_cross_entropy" else None),
        ):
            out_model, patched = _maybe_apply_cut_cross_entropy(sentinel_model)
            self.assertEqual(out_model, ("patched", sentinel_model))
            self.assertTrue(patched)
            self.assertEqual(cce_calls, [sentinel_model])

            # 3. Degrades cleanly if cce_patch raises or has incompatible signature
            fake_cce_tx.cce_patch = lambda: None  # type: ignore[attr-defined]
            out_bad_sig, patched_bad_sig = _maybe_apply_cut_cross_entropy(sentinel_model)
            self.assertIs(out_bad_sig, sentinel_model)
            self.assertFalse(patched_bad_sig)

            def failing_cce_patch(model: Any) -> Any:
                raise RuntimeError("unsupported arch")

            fake_cce_tx.cce_patch = failing_cce_patch  # type: ignore[attr-defined]
            out_err, patched_err = _maybe_apply_cut_cross_entropy(sentinel_model)
            self.assertIs(out_err, sentinel_model)
            self.assertFalse(patched_err)

        # 4. CUDA available -> device_map={"": 0}, PYTORCH_CUDA_ALLOC_CONF set, and cce_patch applied
        seen_model_kwargs: list[dict[str, Any]] = []
        seen_trainer_models: list[Any] = []
        cuda_flag = {"available": True}

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return cuda_flag["available"]

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = types.SimpleNamespace(from_list=lambda x: x)  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = lambda m, **kw: m  # type: ignore[attr-defined]

        class FakeTok:
            pad_token = None
            eos_token = "</s>"

            @staticmethod
            def from_pretrained(*a: Any, **kw: Any) -> "FakeTok":
                return FakeTok()

            def apply_chat_template(self, msgs: Any, **kw: Any) -> str:
                return json.dumps(msgs)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        def fake_from_pretrained(*a: Any, **kw: Any) -> FakeModel:
            seen_model_kwargs.append(kw)
            return FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTok  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=fake_from_pretrained)  # type: ignore[attr-defined]
        fake_transformers.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

        class FakeTrainer:
            def __init__(self, *, model: Any, **kw: Any) -> None:
                seen_trainer_models.append(model)
                self.model = FakeModel()

            def train(self) -> None:
                return None

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]

        def tagging_cce_patch(model: Any) -> Any:
            model.cce_patched = True
            return model

        fake_cce_tx.cce_patch = tagging_cce_patch  # type: ignore[attr-defined]
        mock_mods = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
            "cut_cross_entropy": fake_cce_root,
            "cut_cross_entropy.transformers": fake_cce_tx,
        }
        prev = {k: sys.modules.get(k) for k in mock_mods}
        prev_alloc = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        sys.modules.update(mock_mods)
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch("importlib.util.find_spec", side_effect=lambda name: object() if name == "cut_cross_entropy" else None),
            ):
                row = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "{}"}]}
                _run_gpu_qlora_training(QLoRALocalConfig(output_dir=str(Path(tmp) / "cuda_run")), [row])
                self.assertEqual(seen_model_kwargs[-1]["device_map"], {"": 0})
                self.assertEqual(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")
                self.assertTrue(getattr(seen_trainer_models[-1], "cce_patched", False))

                cuda_flag["available"] = False
                _run_gpu_qlora_training(QLoRALocalConfig(output_dir=str(Path(tmp) / "cpu_run")), [row])
                self.assertEqual(seen_model_kwargs[-1]["device_map"], "auto")
        finally:
            if prev_alloc is None:
                os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            else:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = prev_alloc
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


class ModalAndCFByoLoraTests(unittest.TestCase):
    def _write_adapter(
        self,
        root: Path,
        config: dict[str, Any],
        *,
        create_safetensors: bool = True,
        safetensors_bytes: int = 1024,
    ) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        if create_safetensors:
            weights = root / "adapter_model.safetensors"
            shape = [16, 8]
            byte_len = 16 * 8 * 2  # F16
            header = json.dumps(
                {"lora_A.weight": {"dtype": "F16", "shape": shape, "data_offsets": [0, byte_len]}},
                separators=(",", ":"),
            ).encode("utf-8")
            prefix = struct.pack("<Q", len(header))
            min_len = 8 + len(header) + byte_len
            if safetensors_bytes <= 0:
                weights.write_bytes(b"")
            else:
                with weights.open("wb") as handle:
                    handle.write(prefix)
                    handle.write(header)
                    handle.write(b"\x00" * byte_len)
                    if safetensors_bytes > min_len:
                        handle.truncate(safetensors_bytes)
        return root

    def test_validate_cf_byo_lora_accepts_compliant_and_rejects_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Compliant unquantized mistral r=16 (< 300 MB)
            ok_dir = self._write_adapter(
                tmp_path / "ok_mistral",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization": "none"},
                safetensors_bytes=4096,
            )
            res = validate_cf_byo_lora_adapter(ok_dir)
            self.assertTrue(res["valid"])
            self.assertEqual(res["model_type"], "mistral")
            self.assertEqual(res["r"], 16)

            # Reject quantized adapter (quantization != "none")
            q1 = self._write_adapter(
                tmp_path / "quant_str",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization": "4bit"},
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(q1)

            # Reject quantization_config present
            q2 = self._write_adapter(
                tmp_path / "quant_cfg",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization_config": {"load_in_4bit": True}},
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(q2)

            # Reject r > 32
            bad_r = self._write_adapter(
                tmp_path / "bad_r",
                {"r": 64, "lora_alpha": 32, "model_type": "mistral", "quantization": "none"},
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(bad_r)

            # Reject size >= 300 MB
            oversized = self._write_adapter(
                tmp_path / "oversized",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization": "none"},
                safetensors_bytes=CF_BYO_LORA_MAX_BYTES,
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(oversized)

            # Reject missing adapter_model.safetensors
            missing_weights = self._write_adapter(
                tmp_path / "missing_weights",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization": "none"},
                create_safetensors=False,
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(missing_weights)

            # Reject unsupported model_type (e.g. qwen3)
            bad_model = self._write_adapter(
                tmp_path / "bad_model",
                {"r": 16, "lora_alpha": 32, "model_type": "qwen3", "quantization": "none"},
            )
            with self.assertRaises(ValueError):
                validate_cf_byo_lora_adapter(bad_model)

    def test_modal_dry_run_track_b_and_track_c(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            synth = synthesize_datasets(
                held_out_path=HELD_OUT_JSONL,
                out_dir=tmp_path / "synth",
                dry_run=True,
            )

            track_b = run_modal_pipeline(
                ModalTrainingConfig(
                    track="track_b",
                    base_model="Qwen/Qwen3.5-9B",
                    sft_dataset_path=synth["sft_path"],
                    dpo_dataset_path=synth["dpo_path"],
                    held_out_path=str(HELD_OUT_JSONL),
                    max_seq_length=1536,
                ),
                dry_run=True,
            )
            self.assertEqual(track_b["modal_spec"]["gpu"], "L4")
            self.assertEqual(track_b["modal_spec"]["max_containers"], 1)
            self.assertEqual(track_b["modal_spec"]["dpo_beta"], 0.1)
            self.assertEqual(track_b["sft_count"], synth["sft_count"])
            self.assertEqual(track_b["dpo_count"], synth["dpo_count"])

            ok_dir = self._write_adapter(
                tmp_path / "cf_ok",
                {"r": 16, "lora_alpha": 32, "model_type": "mistral", "quantization": "none"},
                safetensors_bytes=2048,
            )
            rc = modal_main(
                [
                    "--track",
                    "track_c",
                    "--sft-dataset",
                    synth["sft_path"],
                    "--held-out",
                    str(HELD_OUT_JSONL),
                    "--validate-cf-adapter",
                    str(ok_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)


class SynthTeacherTests(unittest.TestCase):
    def test_dry_run_generates_clean_sft_and_dpo_pairs(self) -> None:
        held_out_rows = load_jsonl(HELD_OUT_JSONL)
        dev_rows = load_jsonl(DEV_JSONL)[:4]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            seeds_file = tmp_path / "seeds.jsonl"
            out_dir = tmp_path / "out"
            # Inject 1 held_out sample into seeds to prove anti-leakage guard strips it.
            write_jsonl(seeds_file, dev_rows + [held_out_rows[0]])

            rc = synth_main(
                [
                    "--dry-run",
                    "--seeds",
                    str(seeds_file),
                    "--held-out",
                    str(HELD_OUT_JSONL),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            sft_rows = load_jsonl(out_dir / "train_sft.jsonl")
            dpo_rows = load_jsonl(out_dir / "train_dpo.jsonl")
            self.assertEqual(len(sft_rows), len(dev_rows))
            self.assertEqual(len(dpo_rows), len(dev_rows))

            # Verify DPO chosen vs rejected structure and zero held_out overlap
            for row in dpo_rows:
                chosen_text = row["chosen"][0]["content"]
                rejected_text = row["rejected"][0]["content"]
                self.assertNotEqual(chosen_text, rejected_text)
                self.assertTrue(json.loads(chosen_text))

            # Double-check leakage filter finds 0 held_out matches in written SFT/DPO
            sft_stats: dict[str, int] = {}
            filter_training_leakage(sft_rows, HELD_OUT_JSONL, stats_out=sft_stats)
            self.assertEqual(sft_stats["removed_held_out"], 0)

    def test_mock_http_teacher_repair_loop_builds_dpo_from_failed_attempt(self) -> None:
        seed = {
            "id": "mock-vn-01",
            "task_type": "json_extract",
            "messages": [
                {"role": "system", "content": "Trích xuất JSON đúng schema."},
                {
                    "role": "user",
                    "content": "Đơn hàng DH-MOCK-77 của chị Lê Thị Mai tại Cần Thơ trị giá 550000 VND.",
                },
            ],
            "json_schema": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "city": {"type": "string"},
                    "total_vnd": {"type": "integer"},
                },
                "required": ["order_id", "customer_name", "city", "total_vnd"],
                "additionalProperties": False,
            },
            "expected_json": {
                "order_id": "DH-MOCK-77",
                "customer_name": "Lê Thị Mai",
                "city": "Cần Thơ",
                "total_vnd": 550000,
            },
            "should_abstain": False,
        }
        valid_json = json.dumps(seed["expected_json"], ensure_ascii=False)
        # First pass fails schema (missing total_vnd) and strips diacritics
        bad_first_pass = strip_vietnamese_diacritics(
            json.dumps({"order_id": "DH-MOCK-77", "customer_name": "Lê Thị Mai", "city": "Cần Thơ"}, ensure_ascii=False)
        )
        call_counter = {"count": 0}

        class MockTeacherHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                call_counter["count"] += 1
                reply = bad_first_pass if call_counter["count"] == 1 else valid_json
                payload = json.dumps(
                    {"choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockTeacherHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                seeds_path = tmp_path / "seeds.jsonl"
                write_jsonl(seeds_path, [seed])
                summary = synthesize_datasets(
                    held_out_path=HELD_OUT_JSONL,
                    out_dir=tmp_path / "out",
                    seeds_path=seeds_path,
                    teacher_url=f"http://127.0.0.1:{server.server_port}/v1",
                    dry_run=False,
                )
                self.assertEqual(call_counter["count"], 2)
                self.assertEqual(summary["repair_attempts"], 1)
                self.assertEqual(summary["sft_count"], 1)
                self.assertEqual(summary["dpo_count"], 1)

                dpo_rows = load_jsonl(summary["dpo_path"])
                self.assertEqual(dpo_rows[0]["chosen"][0]["content"], valid_json)
                self.assertEqual(dpo_rows[0]["rejected"][0]["content"], bad_first_pass)
                self.assertIn("teacher_first_pass_failed", dpo_rows[0]["reason"])
        finally:
            server.shutdown()
            server.server_close()


class EvalScoringTests(unittest.TestCase):
    def test_bool_is_not_treated_as_integer_in_schema(self) -> None:
        schema = {"type": "object", "properties": {"qty": {"type": "integer"}}, "required": ["qty"]}
        self.assertTrue(validate_json_against_schema({"qty": 3}, schema))
        self.assertFalse(validate_json_against_schema({"qty": True}, schema))
        self.assertEqual(compute_field_f1({"qty": 1}, {"qty": True}), 0.0)

    def test_oracle_predictions_score_perfectly_on_dev_jsonl(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        preds = [_oracle_prediction_for_row(r) for r in dev_rows]
        metrics = evaluate_predictions(dev_rows, preds)
        self.assertEqual(metrics["sample_count"], 64)
        self.assertEqual(metrics["schema_pass_rate"], 1.0)
        self.assertEqual(metrics["field_f1"], 1.0)
        self.assertEqual(metrics["abstention_accuracy"], 1.0)
        self.assertEqual(metrics["tool_accuracy"], 1.0)
        self.assertEqual(metrics["errors"], 0)

    def test_evaluate_predictions_mixed_outcomes(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        # Pick 4 rows: 1 json_extract, 1 json abstain, 1 tool_call, 1 tool abstain
        json_row = next(r for r in dev_rows if r["task_type"] == "json_extract" and not r["should_abstain"])
        json_abs = next(r for r in dev_rows if r["task_type"] == "json_extract" and r["should_abstain"])
        tool_row = next(r for r in dev_rows if r["task_type"] == "tool_call" and not r["should_abstain"])
        tool_abs = next(r for r in dev_rows if r["task_type"] == "tool_call" and r["should_abstain"])

        rows = [json_row, json_abs, tool_row, tool_abs]
        preds = [
            _oracle_prediction_for_row(json_row),  # schema=1, f1=1.0, abs=1
            {"choices": [{"message": {"content": "{}"}}]},  # schema=0, f1=0.0, abs=0 (missed abstain)
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "wrong_tool", "arguments": "{}"}}
                            ]
                        }
                    }
                ]
            },  # schema=0, f1=0.0, abs=1, tool=0
            _oracle_prediction_for_row(tool_abs),  # schema=1, f1=1.0, abs=1
        ]
        metrics = evaluate_predictions(rows, preds)
        self.assertEqual(metrics["sample_count"], 4)
        self.assertEqual(metrics["schema_pass_rate"], 0.5)
        self.assertEqual(metrics["field_f1"], 0.5)
        self.assertEqual(metrics["abstention_accuracy"], 0.75)
        self.assertEqual(metrics["tool_accuracy"], 0.0)


class HardeningRegressionTests(unittest.TestCase):
    def test_safe_http_post_json_url_validation_redirect_and_size_cap(self) -> None:
        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/v1",
            "http://example.com/v1/chat/completions",
            "https://user:secret@127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1?x=1",
            "http://127.0.0.1:8080/v1#frag",
        ):
            with self.assertRaises(ValueError):
                safe_http_post_json(bad_url, {"ok": True})

        with self.assertRaises(ValueError):
            safe_http_post_json("http://127.0.0.1:8080/v1", {}, allow_loopback_http=False)
        for bad_timeout in (0, -1.0, True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                safe_http_post_json("http://127.0.0.1:8080/v1", {}, timeout_s=bad_timeout)  # type: ignore[arg-type]

        seen_auth_on_target: list[str | None] = []

        class TargetHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                seen_auth_on_target.append(self.headers.get("Authorization"))
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                seen_auth_on_target.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format: str, *args: Any) -> None:
                return

        target_srv = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
        threading.Thread(target=target_srv.serve_forever, daemon=True).start()

        class RedirectOrBigHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/redirect":
                    self.send_response(307)
                    self.send_header("Location", f"http://127.0.0.1:{target_srv.server_port}/")
                    self.end_headers()
                    return
                if self.path == "/big":
                    payload = b'{"data":"' + (b"x" * 256) + b'"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectOrBigHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with self.assertRaisesRegex(RuntimeError, "redirects are disallowed"):
                safe_http_post_json(
                    f"http://127.0.0.1:{srv.server_port}/redirect",
                    {"a": 1},
                    api_key="super-secret-token",
                )
            self.assertEqual(seen_auth_on_target, [])

            with self.assertRaisesRegex(RuntimeError, "max_response_bytes"):
                safe_http_post_json(
                    f"http://127.0.0.1:{srv.server_port}/big",
                    {"a": 1},
                    max_response_bytes=64,
                )

            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                safe_http_post_json(f"http://127.0.0.1:{srv.server_port}/err", {"a": 1})
        finally:
            srv.shutdown()
            srv.server_close()
            target_srv.shutdown()
            target_srv.server_close()

    def test_leakage_guard_catches_diacritic_stripped_wrapped_and_single_dict_flywheel(self) -> None:
        held_out_rows = load_jsonl(HELD_OUT_JSONL)
        dev_rows = load_jsonl(DEV_JSONL)
        ho_user = held_out_rows[0]["messages"][1]["content"]
        ho_system = held_out_rows[0]["messages"][0]["content"]

        # 1. Diacritic-stripped + đ->d + punctuation altered
        stripped_leaked = {
            "id": "leak-stripped",
            "messages": [{"role": "user", "content": strip_vietnamese_diacritics(ho_user).replace(":", " ").replace(";", " ")}],
        }
        # 2. Prefix + suffix wrapped held_out prompt (containment >= 0.85)
        wrapped_leaked = {
            "id": "leak-wrapped",
            "messages": [{"role": "user", "content": f"Xin hãy trích xuất JSON cho văn bản sau đây nhé: {ho_user} Cảm ơn."}],
        }
        # 3. Single-dict input_redacted_json flywheel record leaking held_out
        single_dict_leaked = {
            "id": "leak-single-dict",
            "input_redacted_json": json.dumps({"role": "user", "content": ho_user}, ensure_ascii=False),
            "output_json": "{}",
        }
        # 4. System-only / assistant-only record must NOT falsely match held_out via shared system prompt
        system_assistant_only = {
            "id": "sys-asst-only",
            "messages": [
                {"role": "system", "content": ho_system},
                {"role": "assistant", "content": "{\"ok\": true}"},
            ],
        }
        # 5. Genuine dev sample sharing the same system prompt must be kept
        clean_dev = dev_rows[0]

        stats: dict[str, int] = {}
        kept = filter_training_leakage(
            [stripped_leaked, wrapped_leaked, single_dict_leaked, system_assistant_only, clean_dev],
            HELD_OUT_JSONL,
            stats_out=stats,
        )
        self.assertEqual([r["id"] for r in kept], [clean_dev["id"]])
        self.assertEqual(stats["removed_held_out"], 3)
        self.assertEqual(stats["removed_empty"], 1)
        self.assertEqual(stats["kept_count"], 1)

    def test_evaluate_predictions_rejects_error_dicts_and_matches_by_row_id(self) -> None:
        dev_rows = load_jsonl(DEV_JSONL)
        r0 = dev_rows[0]
        r1 = dev_rows[1]
        # Shuffled predictions with matching row IDs (same length as rows)
        p0 = {**_oracle_prediction_for_row(r0), "id": r0["id"]}
        p1 = {**_oracle_prediction_for_row(r1), "id": r1["id"]}
        by_id_metrics = evaluate_predictions([r0, r1], [p1, p0])
        self.assertEqual(by_id_metrics["schema_pass_rate"], 1.0)
        self.assertEqual(by_id_metrics["field_f1"], 1.0)
        self.assertEqual(by_id_metrics["errors"], 0)

        # Error dicts & dicts missing choices/content/tool_calls/refusal increment errors
        tool_abs = next(r for r in dev_rows if r["task_type"] == "tool_call" and r["should_abstain"])
        bad_metrics = evaluate_predictions(
            [r0, tool_abs, r1],
            [
                {"error": {"message": "upstream timeout"}},
                {"unexpected": "not a tool call"},
                {"choices": []},
            ],
        )
        self.assertEqual(bad_metrics["errors"], 3)
        self.assertEqual(bad_metrics["schema_pass_rate"], 0.0)
        self.assertEqual(bad_metrics["field_f1"], 0.0)

    def test_synth_teacher_abstention_empty_json_and_limit_validation(self) -> None:
        tool_abs_seed = {
            "id": "tool-abs-1",
            "task_type": "tool_call",
            "should_abstain": True,
            "tools": [],
        }
        ok_nl, err_nl = _validate_seed_output(tool_abs_seed, "Xin lỗi, thiếu mã đơn hàng nên không thể gọi công cụ.")
        self.assertTrue(ok_nl, err_nl)
        bad_tc, _ = _validate_seed_output(tool_abs_seed, json.dumps({"tool_calls": [{"name": "foo", "arguments": {}}]}))
        self.assertFalse(bad_tc)

        json_seed = {"id": "json-1", "task_type": "json_extract", "should_abstain": False}
        ok_empty, _ = _validate_seed_output(json_seed, "{}")
        self.assertFalse(ok_empty)

        with tempfile.TemporaryDirectory() as tmp:
            for bad_limit in (True, False, 0, -2):
                with self.assertRaises(ValueError):
                    synthesize_datasets(
                        held_out_path=HELD_OUT_JSONL,
                        out_dir=Path(tmp) / "out",
                        limit=bad_limit,  # type: ignore[arg-type]
                        dry_run=True,
                    )
            with self.assertRaises(ValueError):
                synthesize_datasets(
                    held_out_path=HELD_OUT_JSONL,
                    out_dir=Path(tmp) / "out",
                    teacher_url="http://remote.example.com/v1",
                    dry_run=False,
                )

    def test_sft_flywheel_assistant_check_config_validation_and_dpo_ref_policy(self) -> None:
        # Flywheel NDJSON conversion & missing assistant rejection
        flywheel_row = {
            "input_redacted_json": json.dumps([{"role": "user", "content": "Hello"}], ensure_ascii=False),
            "output_json": {"ok": True},
        }
        msgs = extract_sft_messages(flywheel_row, require_assistant=True)
        self.assertEqual(msgs[-1], {"role": "assistant", "content": '{"ok": true}'})

        with self.assertRaises(ValueError):
            extract_sft_messages({"messages": [{"role": "user", "content": "No assistant"}]}, require_assistant=True)

        # Track A & Track B/C validation edge cases
        for bad_qlora in (
            QLoRALocalConfig(learning_rate=float("nan")),
            QLoRALocalConfig(learning_rate=0.0),
            QLoRALocalConfig(lora_dropout=-0.1),
            QLoRALocalConfig(lora_dropout=1.0),
            QLoRALocalConfig(similarity_threshold=0.0),
            QLoRALocalConfig(similarity_threshold=1.5),
            QLoRALocalConfig(num_train_epochs=0),
        ):
            with self.assertRaises(ValueError):
                validate_rtx5060_config(bad_qlora)

        for bad_modal in (
            ModalTrainingConfig(track="track_c", base_model="mistralai/Mistral-7B-Instruct-v0.2", dpo_dataset_path="dpo.jsonl"),
            ModalTrainingConfig(base_model="Qwen/Qwen3.5-9B", max_seq_length=2048),
            ModalTrainingConfig(output_name="../escape"),
            ModalTrainingConfig(output_name="bad/name"),
            ModalTrainingConfig(lora_alpha=0),
            ModalTrainingConfig(lora_dropout=1.0),
            ModalTrainingConfig(num_sft_epochs=0),
            ModalTrainingConfig(num_dpo_epochs=0),
            ModalTrainingConfig(dpo_beta=float("inf")),
            ModalTrainingConfig(learning_rate=True),  # type: ignore[arg-type]
            ModalTrainingConfig(similarity_threshold=float("nan")),
        ):
            with self.assertRaises(ValueError):
                validate_modal_config(bad_modal)

        # Mocked ML stack verifies: SFTConfig dynamic max_length vs max_seq_length,
        # assistant-turn enforcement, and DPO frozen SFT reference adapter policy.
        captured: dict[str, Any] = {"peft_calls": [], "dpo_args": None, "deleted_adapters": []}

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]

        class FakeDataset:
            @staticmethod
            def from_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return items

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = FakeDataset  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

            def load_adapter(self, path: str, *, adapter_name: str, is_trainable: bool) -> None:
                captured["peft_calls"].append(("load_adapter", adapter_name, is_trainable))

            def set_adapter(self, adapter_name: str) -> None:
                captured["peft_calls"].append(("set_adapter", adapter_name))

            def delete_adapter(self, adapter_name: str) -> None:
                captured["deleted_adapters"].append(adapter_name)

        class FakePeftModel:
            @staticmethod
            def from_pretrained(model: Any, path: str, **kwargs: Any) -> FakeModel:
                captured["peft_calls"].append(("from_pretrained", kwargs))
                return FakeModel()

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.PeftModel = FakePeftModel  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = lambda m, **kw: m  # type: ignore[attr-defined]

        class FakeTokenizer:
            pad_token = None
            eos_token = "<eos>"

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> "FakeTokenizer":
                return FakeTokenizer()

            def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
                return json.dumps(msgs)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> FakeModel:
                return FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]
        fake_transformers.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

        class FakeSFTConfigNew:
            def __init__(self, *, max_length: int, **kwargs: Any) -> None:
                captured["sft_max_length_kw"] = max_length

        class FakeDPOConfig:
            def __init__(self, **kwargs: Any) -> None:
                captured["dpo_args"] = kwargs

        class FakeTrainer:
            def __init__(self, *, model: Any, **kwargs: Any) -> None:
                self.model = FakeModel()

            def train(self) -> None:
                return None

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = FakeSFTConfigNew  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]
        fake_trl.DPOConfig = FakeDPOConfig  # type: ignore[attr-defined]
        fake_trl.DPOTrainer = FakeTrainer  # type: ignore[attr-defined]

        mock_modules = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
        }
        prev_modules = {k: sys.modules.get(k) for k in mock_modules}
        sys.modules.update(mock_modules)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # 1. Live QLoRA rejects missing assistant turn
                with self.assertRaisesRegex(ValueError, "assistant"):
                    _run_gpu_qlora_training(
                        QLoRALocalConfig(output_dir=str(Path(tmp) / "qlora")),
                        [{"messages": [{"role": "user", "content": "no assistant"}]}],
                    )

                # 2. Live QLoRA succeeds with flywheel NDJSON & max_length SFTConfig
                _run_gpu_qlora_training(
                    QLoRALocalConfig(output_dir=str(Path(tmp) / "qlora_ok"), max_seq_length=1024),
                    [flywheel_row],
                )
                self.assertEqual(captured["sft_max_length_kw"], 1024)

                # 3. Modal BF16 SFT + DPO uses frozen sft_ref adapter and DPOConfig.max_length
                orig_path_cls = modal_mod.Path
                modal_mod.Path = lambda p: (Path(tmp) / p.lstrip("/")) if str(p).startswith("/artifacts") else orig_path_cls(p)  # type: ignore[assignment]
                try:
                    _train_bf16_sft_and_dpo_remote(
                        {
                            "track": "track_b",
                            "base_model": "Qwen/Qwen3.5-4B",
                            "output_name": "run1",
                            "lora_r": 16,
                            "lora_alpha": 32,
                            "lora_dropout": 0.05,
                            "dpo_beta": 0.1,
                            "learning_rate": 5e-5,
                            "max_seq_length": 1536,
                            "num_sft_epochs": 1,
                            "num_dpo_epochs": 1,
                        },
                        [flywheel_row],
                        [
                            {
                                "prompt": [{"role": "user", "content": "Hello"}],
                                "chosen": [{"role": "assistant", "content": '{"ok": true}'}],
                                "rejected": [{"role": "assistant", "content": "{}"}],
                            }
                        ],
                    )
                finally:
                    modal_mod.Path = orig_path_cls  # type: ignore[misc]

                self.assertEqual(captured["dpo_args"]["max_length"], 1536)
                self.assertEqual(captured["dpo_args"]["model_adapter_name"], "default")
                self.assertEqual(captured["dpo_args"]["ref_adapter_name"], "sft_ref")
                self.assertIn(("load_adapter", "sft_ref", False), captured["peft_calls"])
                self.assertIn("sft_ref", captured["deleted_adapters"])
        finally:
            for k, old in prev_modules.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


class Wave1PipelineTests(unittest.TestCase):
    def test_zero_top_level_third_party_imports_in_gw_train_and_kaggle(self) -> None:
        stdlib = sys.stdlib_module_names
        scan_dirs = (
            REPO_ROOT / "training" / "src" / "gw_train",
            REPO_ROOT / "training" / "kaggle",
        )
        for root_dir in scan_dirs:
            for py_file in sorted(root_dir.glob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertTrue(
                                top in stdlib or top == "gw_train",
                                f"{py_file.name} has disallowed top-level import {top!r}",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertTrue(
                            top in stdlib or top == "gw_train",
                            f"{py_file.name} has disallowed top-level from-import {top!r}",
                        )

    def test_safe_http_post_json_user_agent_extra_headers_and_retries(self) -> None:
        seen_headers: list[dict[str, str]] = []
        state = {"calls": 0}

        class RetryHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                seen_headers.append(
                    {
                        "user_agent": self.headers.get("User-Agent", ""),
                        "x_custom": self.headers.get("X-Custom", ""),
                    }
                )
                state["calls"] += 1
                if self.path == "/flaky":
                    if state["calls"] == 1:
                        self.send_response(429)
                        self.send_header("Retry-After", "0.01")
                        self.end_headers()
                        self.wfile.write(b"rate limited")
                        return
                    if state["calls"] == 2:
                        self.send_response(503)
                        self.end_headers()
                        self.wfile.write(b"unavailable")
                        return
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"bad request")

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RetryHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            # Backwards-compatible default max_retries=0 does not retry 429
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                safe_http_post_json(f"{base}/flaky", {"ping": 1})
            self.assertEqual(seen_headers[0]["user_agent"], DEFAULT_HTTP_USER_AGENT)

            # With max_retries=3, 429 + 503 recover cleanly and extra_headers are sent
            state["calls"] = 0
            seen_headers.clear()
            res = safe_http_post_json(
                f"{base}/flaky",
                {"ping": 2},
                extra_headers={"X-Custom": "cf-edge"},
                max_retries=3,
                retry_backoff_s=0.0,
            )
            self.assertEqual(res, {"ok": True})
            self.assertEqual(state["calls"], 3)
            self.assertEqual(seen_headers[0]["x_custom"], "cf-edge")

            # Non-transient 400 is not retried
            state["calls"] = 0
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                safe_http_post_json(f"{base}/bad", {"ping": 3}, max_retries=3, retry_backoff_s=0.0)
            self.assertEqual(state["calls"], 1)

            for bad_retry in (-1, True):
                with self.assertRaises(ValueError):
                    safe_http_post_json(f"{base}/flaky", {}, max_retries=bad_retry)  # type: ignore[arg-type]
            for bad_backoff in (-0.1, True, float("nan")):
                with self.assertRaises(ValueError):
                    safe_http_post_json(f"{base}/flaky", {}, retry_backoff_s=bad_backoff)  # type: ignore[arg-type]
        finally:
            srv.shutdown()
            srv.server_close()

    def test_generate_bilingual_seeds_balanced_disjoint_and_openai_tool_calls_sft(self) -> None:
        seeds_a = generate_bilingual_seeds(360)
        seeds_b = generate_bilingual_seeds(360)
        self.assertEqual(len(seeds_a), 360)
        self.assertEqual(seeds_a, seeds_b)

        domains = {s["domain"] for s in seeds_a}
        self.assertEqual(
            domains,
            {"logistics", "ecommerce", "fintech", "it_sre", "booking", "hr", "customer_support"},
        )
        langs = {s["language"] for s in seeds_a}
        self.assertEqual(langs, {"vi", "en"})

        n_json = sum(1 for s in seeds_a if s["task_type"] == "json_extract" and not s["should_abstain"])
        n_tool = sum(1 for s in seeds_a if s["task_type"] == "tool_call" and not s["should_abstain"])
        n_abs = sum(1 for s in seeds_a if s["should_abstain"])
        self.assertAlmostEqual(n_json / 360, 0.55, delta=0.02)
        self.assertAlmostEqual(n_tool / 360, 0.30, delta=0.02)
        self.assertAlmostEqual(n_abs / 360, 0.15, delta=0.02)

        stats: dict[str, int] = {}
        kept = filter_training_leakage(seeds_a, HELD_OUT_JSONL, stats_out=stats)
        self.assertEqual(len(kept), 360)
        self.assertEqual(stats["removed_held_out"], 0)
        self.assertEqual(stats["removed_duplicates"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "synth_gen"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = synth_main(
                    [
                        "--dry-run",
                        "--generate-seeds",
                        "40",
                        "--held-out",
                        str(HELD_OUT_JSONL),
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            sft_rows = load_jsonl(out_dir / "train_sft.jsonl")
            dpo_rows = load_jsonl(out_dir / "train_dpo.jsonl")
            self.assertEqual(len(sft_rows), 40)
            self.assertEqual(len(dpo_rows), 40)

            tool_sft_rows = [
                r for r in sft_rows if r["task_type"] == "tool_call" and not r["should_abstain"]
            ]
            self.assertGreater(len(tool_sft_rows), 0)
            for r in tool_sft_rows:
                msgs = extract_sft_messages(r, require_assistant=True)
                asst = msgs[-1]
                self.assertEqual(asst["role"], "assistant")
                self.assertIsInstance(asst.get("tool_calls"), list)
                self.assertGreater(len(asst["tool_calls"]), 0)
                tc0 = asst["tool_calls"][0]
                self.assertEqual(tc0["type"], "function")
                self.assertIsInstance(tc0["function"]["name"], str)
                parsed_args = json.loads(tc0["function"]["arguments"])
                self.assertIsInstance(parsed_args, dict)

            # Without --seeds or --generate-seeds, default remains OFFLINE_SYNTH_FIXTURES (4)
            default_out = Path(tmp) / "synth_default"
            default_summary = synthesize_datasets(
                held_out_path=HELD_OUT_JSONL,
                out_dir=default_out,
                dry_run=True,
            )
            self.assertEqual(default_summary["seeds_loaded"], 4)

            with self.assertRaises(ValueError):
                synthesize_datasets(
                    held_out_path=HELD_OUT_JSONL,
                    out_dir=default_out,
                    seeds_path=DEV_JSONL,
                    generate_seeds=10,
                    dry_run=True,
                )

    def test_call_teacher_retries_on_429_and_503(self) -> None:
        attempts = {"count": 0}

        class FlakyTeacherHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                attempts["count"] += 1
                if attempts["count"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0.01")
                    self.end_headers()
                    self.wfile.write(b"busy")
                    return
                if attempts["count"] == 2:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"starting")
                    return
                payload = json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FlakyTeacherHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            resp = call_teacher_chat_completions(
                f"http://127.0.0.1:{srv.server_port}/v1",
                [{"role": "user", "content": "hi"}],
                retry_backoff_s=0.0,
            )
            self.assertEqual(attempts["count"], 3)
            self.assertEqual(resp["choices"][0]["message"]["content"], '{"ok":true}')
        finally:
            srv.shutdown()
            srv.server_close()

    def test_modal_no_thinking_helper_image_pkgs_secret_local_entrypoint_and_hf_upload(self) -> None:
        # 1. apply_chat_template_no_thinking signature inspection & TypeError fallback
        captured_calls: list[dict[str, Any]] = []

        class QwenTokenizer:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                captured_calls.append(
                    {"cls": "qwen", "enable_thinking": enable_thinking, "tools": tools}
                )
                return "qwen-rendered"

        class MistralTokenizer:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
            ) -> str:
                captured_calls.append({"cls": "mistral"})
                return "mistral-rendered"

        class StrictKwargsTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                if "enable_thinking" in kwargs:
                    raise TypeError("unexpected enable_thinking")
                captured_calls.append({"cls": "strict", "kwargs": dict(kwargs)})
                return "strict-rendered"

        self.assertEqual(
            apply_chat_template_no_thinking(
                QwenTokenizer(),
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "f"}}],
            ),
            "qwen-rendered",
        )
        self.assertIs(captured_calls[-1]["enable_thinking"], False)
        self.assertIsNotNone(captured_calls[-1]["tools"])
        self.assertIs(apply_chat_template_no_thinking, common_apply_chat_template_no_thinking)

        self.assertEqual(
            apply_chat_template_no_thinking(MistralTokenizer(), [{"role": "user", "content": "hi"}]),
            "mistral-rendered",
        )
        self.assertEqual(
            apply_chat_template_no_thinking(StrictKwargsTokenizer(), [{"role": "user", "content": "hi"}]),
            "strict-rendered",
        )

        # 2. Fake Modal with Secret + local_entrypoint + Fake HfApi
        modal_capture: dict[str, Any] = {"pip_pkgs": [], "secrets": [], "commit_count": 0, "hf_uploads": []}

        class FakeSecret:
            @staticmethod
            def from_name(name: str) -> dict[str, str]:
                return {"secret_name": name}

        class FakeVolume:
            def __init__(self, name: str) -> None:
                self.name = name

            @staticmethod
            def from_name(name: str, create_if_missing: bool = False) -> "FakeVolume":
                return FakeVolume(name)

            def commit(self) -> None:
                modal_capture["commit_count"] += 1

        class FakeImage:
            @staticmethod
            def debian_slim(python_version: str = "3.11") -> "FakeImage":
                return FakeImage()

            def pip_install(self, *pkgs: str) -> "FakeImage":
                modal_capture["pip_pkgs"].extend(pkgs)
                return self

            def env(self, env_vars: dict[str, str]) -> "FakeImage":
                modal_capture["env"] = dict(env_vars)
                return self

        class FakeRemoteFn:
            def __init__(self, fn: Any) -> None:
                self.fn = fn

            def remote(self, *args: Any, **kwargs: Any) -> Any:
                modal_capture["remote_args"] = args
                return self.fn(*args, **kwargs)

        class FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def function(self, **kwargs: Any):
                modal_capture["secrets"].extend(kwargs.get("secrets") or [])

                def decorator(fn: Any) -> FakeRemoteFn:
                    return FakeRemoteFn(fn)

                return decorator

            def local_entrypoint(self):
                def decorator(fn: Any) -> Any:
                    return fn

                return decorator

        fake_modal = types.ModuleType("modal")
        fake_modal.App = FakeApp  # type: ignore[attr-defined]
        fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
        fake_modal.Image = FakeImage  # type: ignore[attr-defined]
        fake_modal.Secret = FakeSecret  # type: ignore[attr-defined]

        class FakeHfApi:
            def __init__(self, token: str | None = None) -> None:
                self.token = token

            def create_repo(self, **kwargs: Any) -> None:
                modal_capture["hf_created"] = kwargs

            def upload_folder(self, **kwargs: Any) -> None:
                modal_capture["hf_uploads"].append({"token": self.token, **kwargs})

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.HfApi = FakeHfApi  # type: ignore[attr-defined]

        prev_modal = sys.modules.get("modal")
        prev_hf = sys.modules.get("huggingface_hub")
        prev_env_token = os.environ.get("HF_TOKEN")
        prev_secret_name = os.environ.get("MODAL_HF_SECRET_NAME")
        sys.modules["modal"] = fake_modal
        sys.modules["huggingface_hub"] = fake_hf
        os.environ["HF_TOKEN"] = "hf_test_token_123"
        os.environ.pop("MODAL_HF_SECRET_NAME", None)
        mod_name = "gw_train._test_modal_secret_upload"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, modal_mod.__file__)
            assert spec is not None and spec.loader is not None
            reloaded = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = reloaded
            spec.loader.exec_module(reloaded)
            self.assertEqual(modal_capture["secrets"], [])

            modal_capture["pip_pkgs"].clear()
            modal_capture["secrets"].clear()
            os.environ["MODAL_HF_SECRET_NAME"] = "gw-hf-token"
            spec2 = importlib.util.spec_from_file_location(mod_name, modal_mod.__file__)
            assert spec2 is not None and spec2.loader is not None
            reloaded = importlib.util.module_from_spec(spec2)
            sys.modules[mod_name] = reloaded
            spec2.loader.exec_module(reloaded)
            self.assertIn("transformers>=5.2.0", modal_capture["pip_pkgs"])
            self.assertIn("huggingface_hub>=0.28.0", modal_capture["pip_pkgs"])
            self.assertIn("peft>=0.15.0", modal_capture["pip_pkgs"])
            self.assertIn("trl>=0.15.0", modal_capture["pip_pkgs"])
            self.assertIn("bitsandbytes>=0.45.3", modal_capture["pip_pkgs"])
            self.assertIn("liger-kernel>=0.5.0", modal_capture["pip_pkgs"])
            self.assertIn("flash-linear-attention>=0.1.0", modal_capture["pip_pkgs"])
            self.assertIn("causal-conv1d>=1.4.0", modal_capture["pip_pkgs"])
            self.assertEqual(
                modal_capture["env"],
                {
                    "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/huggingface/torchinductor_cache",
                    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                },
            )
            self.assertEqual(modal_capture["secrets"], [{"secret_name": "gw-hf-token"}])

            orig_train = reloaded._train_bf16_sft_and_dpo_remote
            reloaded._train_bf16_sft_and_dpo_remote = lambda cfg_d, sft_r, dpo_r: {  # type: ignore[assignment]
                "output_dir": "/artifacts/qwen35-test/final",
                "sft_samples": len(sft_r),
                "dpo_samples": len(dpo_r),
                "cf_validation": None,
            }
            try:
                held_out_rows = load_jsonl(HELD_OUT_JSONL)
                dev_rows = load_jsonl(DEV_JSONL)[:2]
                with tempfile.TemporaryDirectory() as tmp:
                    sft_file = Path(tmp) / "sft.jsonl"
                    write_jsonl(sft_file, dev_rows + [held_out_rows[0]])
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        reloaded.local_entrypoint(
                            track="track_b",
                            base_model="Qwen/Qwen3.5-4B",
                            sft_dataset=str(sft_file),
                            held_out=str(HELD_OUT_JSONL),
                            output_name="qwen35-test",
                            hf_repo="kymthin/edge-gw-qwen35-4b",
                        )
                    out_json = json.loads(buf.getvalue())
                    self.assertEqual(out_json["sft_count"], 2)
                    self.assertEqual(out_json["sft_leakage_stats"]["removed_held_out"], 1)
                    self.assertEqual(modal_capture["commit_count"], 1)
                    self.assertEqual(len(modal_capture["hf_uploads"]), 1)
                    self.assertEqual(
                        modal_capture["hf_uploads"][0]["repo_id"],
                        "kymthin/edge-gw-qwen35-4b",
                    )
                    self.assertEqual(
                        modal_capture["hf_uploads"][0]["commit_message"],
                        "Upload qwen35-test adapter",
                    )
                    self.assertEqual(
                        out_json["remote_result"]["hf_upload"]["uploaded"],
                        True,
                    )

                    # Warning logged when hf_repo set while MODAL_HF_SECRET_NAME is unset
                    os.environ.pop("MODAL_HF_SECRET_NAME", None)
                    buf_warn = io.StringIO()
                    with self.assertLogs("gw_train", level="WARNING") as log_cm:
                        with contextlib.redirect_stdout(buf_warn):
                            reloaded.local_entrypoint(
                                track="track_b",
                                base_model="Qwen/Qwen3.5-4B",
                                sft_dataset=str(sft_file),
                                held_out=str(HELD_OUT_JSONL),
                                output_name="qwen35-test",
                                hf_repo="kymthin/edge-gw-qwen35-4b",
                            )
                    self.assertTrue(any("MODAL_HF_SECRET_NAME" in m for m in log_cm.output))
            finally:
                reloaded._train_bf16_sft_and_dpo_remote = orig_train  # type: ignore[assignment]
        finally:
            sys.modules.pop(mod_name, None)
            if prev_secret_name is None:
                os.environ.pop("MODAL_HF_SECRET_NAME", None)
            else:
                os.environ["MODAL_HF_SECRET_NAME"] = prev_secret_name
            if prev_env_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = prev_env_token
            if prev_hf is None:
                sys.modules.pop("huggingface_hub", None)
            else:
                sys.modules["huggingface_hub"] = prev_hf
            if prev_modal is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev_modal
            self.assertIs(modal_mod._train_bf16_sft_and_dpo_remote, _train_bf16_sft_and_dpo_remote)

    def test_kaggle_mistral_byo_lora_script_metadata_dry_run_and_mocked_export(self) -> None:
        kaggle_dir = REPO_ROOT / "training" / "kaggle"
        meta_path = kaggle_dir / "kernel-metadata.json"
        script_path = kaggle_dir / "train_mistral_byo_lora.py"
        self.assertTrue(meta_path.is_file())
        self.assertTrue(script_path.is_file())

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "kymthin/edge-gw-mistral7b-byo-lora")
        self.assertEqual(meta["title"], "edge-gw-mistral7b-byo-lora")
        self.assertEqual(meta["code_file"], "train_mistral_byo_lora.py")
        self.assertEqual(meta["language"], "python")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertEqual(meta["is_private"], "true")
        self.assertEqual(meta["enable_gpu"], "true")
        self.assertEqual(meta["enable_tpu"], "false")
        self.assertEqual(meta["enable_internet"], "true")
        self.assertEqual(meta["dataset_sources"], ["kymthin/edge-gw-distill-v1"])
        self.assertEqual(meta["competition_sources"], [])
        self.assertEqual(meta["kernel_sources"], [])
        self.assertEqual(meta["model_sources"], [])

        spec = importlib.util.spec_from_file_location("train_mistral_byo_lora", script_path)
        assert spec is not None and spec.loader is not None
        kaggle_mod = importlib.util.module_from_spec(spec)
        sys.modules["train_mistral_byo_lora"] = kaggle_mod
        try:
            spec.loader.exec_module(kaggle_mod)

            # 1. Offline dry-run without existing input file returns valid spec JSON
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = kaggle_mod.main(
                    ["--dry-run", "--sft-dataset", "/nonexistent/train_sft.jsonl"]
                )
            self.assertEqual(rc, 0)
            dry_json = json.loads(buf.getvalue())
            self.assertTrue(dry_json["dry_run"])
            self.assertFalse(dry_json["dataset_exists"])
            self.assertEqual(dry_json["spec"]["base_model"], "mistralai/Mistral-7B-Instruct-v0.2")
            self.assertTrue(dry_json["spec"]["fp16"])
            self.assertFalse(dry_json["spec"]["bf16"])
            self.assertEqual(dry_json["spec"]["lora_r"], 16)
            self.assertEqual(dry_json["spec"]["lora_alpha"], 32)
            self.assertEqual(dry_json["spec"]["max_seq_length"], 1536)

            # 2. Filters only task_type == json_extract (ignoring tools) & mocked GPU export
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                synth = synthesize_datasets(
                    held_out_path=HELD_OUT_JSONL,
                    out_dir=tmp_path / "synth",
                    dry_run=True,
                )
                filtered_rows, total_rows = kaggle_mod.load_json_extract_sft_rows(synth["sft_path"])
                self.assertEqual(total_rows, 4)
                self.assertEqual(len(filtered_rows), 3)  # 3 json_extract, 1 tool_call excluded

                captured: dict[str, Any] = {}

                fake_torch = types.ModuleType("torch")
                fake_torch.float16 = "fp16"  # type: ignore[attr-defined]

                class FakeDataset:
                    @staticmethod
                    def from_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                        return items

                fake_datasets = types.ModuleType("datasets")
                fake_datasets.Dataset = FakeDataset  # type: ignore[attr-defined]

                class FakeModel:
                    def __init__(self) -> None:
                        self.config = types.SimpleNamespace(use_cache=True)

                    def save_pretrained(self, out_dir: str) -> None:
                        root = Path(out_dir)
                        root.mkdir(parents=True, exist_ok=True)
                        # Simulate PEFT writing quantization_config that must be stripped
                        (root / "adapter_config.json").write_text(
                            json.dumps(
                                {
                                    "r": 16,
                                    "lora_alpha": 32,
                                    "quantization_config": {"load_in_4bit": True},
                                    "load_in_4bit": True,
                                    "load_in_8bit": False,
                                }
                            ),
                            encoding="utf-8",
                        )
                        shape = [8, 4]
                        byte_len = 8 * 4 * 2
                        header = json.dumps(
                            {"lora_A.weight": {"dtype": "F16", "shape": shape, "data_offsets": [0, byte_len]}},
                            separators=(",", ":"),
                        ).encode("utf-8")
                        (root / "adapter_model.safetensors").write_bytes(
                            struct.pack("<Q", len(header)) + header + (b"\x00" * byte_len)
                        )

                fake_peft = types.ModuleType("peft")
                fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
                fake_peft.prepare_model_for_kbit_training = lambda m, **kw: m  # type: ignore[attr-defined]

                class FakeTokenizer:
                    pad_token = None
                    eos_token = "</s>"

                    @staticmethod
                    def from_pretrained(*args: Any, **kwargs: Any) -> "FakeTokenizer":
                        return FakeTokenizer()

                    def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
                        return json.dumps(msgs, ensure_ascii=False)

                    def save_pretrained(self, out_dir: str) -> None:
                        Path(out_dir).mkdir(parents=True, exist_ok=True)

                class FakeAutoModel:
                    @staticmethod
                    def from_pretrained(*args: Any, **kwargs: Any) -> FakeModel:
                        captured["model_kwargs"] = kwargs
                        return FakeModel()

                fake_transformers = types.ModuleType("transformers")
                fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
                fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]
                fake_transformers.BitsAndBytesConfig = lambda **kw: captured.setdefault("bnb", kw)  # type: ignore[attr-defined]

                class FakeSFTConfig:
                    def __init__(self, *, max_length: int, **kwargs: Any) -> None:
                        captured["sft_cfg"] = {"max_length": max_length, **kwargs}

                class FakeSFTTrainer:
                    def __init__(self, *, model: Any, **kwargs: Any) -> None:
                        self.model = model

                    def train(self) -> None:
                        return None

                fake_trl = types.ModuleType("trl")
                fake_trl.SFTConfig = FakeSFTConfig  # type: ignore[attr-defined]
                fake_trl.SFTTrainer = FakeSFTTrainer  # type: ignore[attr-defined]

                class FakeHfApi:
                    def __init__(self, token: str | None = None) -> None:
                        self.token = token

                    def create_repo(self, **kwargs: Any) -> None:
                        return None

                    def upload_folder(self, **kwargs: Any) -> None:
                        captured["hf_upload"] = kwargs

                fake_hf = types.ModuleType("huggingface_hub")
                fake_hf.HfApi = FakeHfApi  # type: ignore[attr-defined]

                mock_mods = {
                    "torch": fake_torch,
                    "datasets": fake_datasets,
                    "peft": fake_peft,
                    "transformers": fake_transformers,
                    "trl": fake_trl,
                    "huggingface_hub": fake_hf,
                }
                prev = {k: sys.modules.get(k) for k in mock_mods}
                prev_token = os.environ.get("HF_TOKEN")
                sys.modules.update(mock_mods)
                os.environ["HF_TOKEN"] = "hf_kaggle_test"
                try:
                    out_adapter = tmp_path / "mistral7b-byo-lora"
                    buf2 = io.StringIO()
                    with contextlib.redirect_stdout(buf2):
                        rc2 = kaggle_mod.main(
                            [
                                "--sft-dataset",
                                synth["sft_path"],
                                "--output-dir",
                                str(out_adapter),
                                "--hf-repo",
                                "kymthin/edge-gw-mistral7b-byo-lora",
                            ]
                        )
                    self.assertEqual(rc2, 0)
                    run_json = json.loads(buf2.getvalue())
                    self.assertEqual(run_json["json_extract_rows"], 3)
                    self.assertEqual(captured["bnb"]["bnb_4bit_quant_type"], "nf4")
                    self.assertTrue(captured["sft_cfg"]["fp16"])
                    self.assertFalse(captured["sft_cfg"]["bf16"])
                    self.assertEqual(captured["sft_cfg"]["max_length"], 1536)
                    self.assertEqual(captured["sft_cfg"]["per_device_train_batch_size"], 1)
                    self.assertEqual(captured["sft_cfg"]["gradient_accumulation_steps"], 8)
                    self.assertEqual(
                        captured["sft_cfg"]["output_dir"],
                        str(out_adapter.parent / f".{out_adapter.name}-checkpoints"),
                    )

                    # validate_config bounds & validate_cf_adapter_dir lora_alpha checks
                    kaggle_mod.validate_config(
                        kaggle_mod.KaggleByoLoraConfig(hf_repo="kymthin/edge-gw-mistral7b-byo-lora")
                    )
                    for bad_kcfg in (
                        kaggle_mod.KaggleByoLoraConfig(num_train_epochs=0),
                        kaggle_mod.KaggleByoLoraConfig(num_train_epochs=True),  # type: ignore[arg-type]
                        kaggle_mod.KaggleByoLoraConfig(learning_rate=0.0),
                        kaggle_mod.KaggleByoLoraConfig(learning_rate=float("nan")),
                        kaggle_mod.KaggleByoLoraConfig(learning_rate=True),  # type: ignore[arg-type]
                        kaggle_mod.KaggleByoLoraConfig(lora_dropout=-0.1),
                        kaggle_mod.KaggleByoLoraConfig(lora_dropout=1.0),
                        kaggle_mod.KaggleByoLoraConfig(lora_dropout=float("nan")),
                        kaggle_mod.KaggleByoLoraConfig(hf_repo="only-repo"),
                        kaggle_mod.KaggleByoLoraConfig(hf_repo="owner/bad repo"),
                        kaggle_mod.KaggleByoLoraConfig(hf_repo=" owner/repo"),
                        kaggle_mod.KaggleByoLoraConfig(hf_repo="owner/../repo"),
                        kaggle_mod.KaggleByoLoraConfig(hf_repo=""),
                    ):
                        with self.assertRaises(ValueError):
                            kaggle_mod.validate_config(bad_kcfg)

                    for idx, bad_alpha in enumerate([None, 0, -4, True, float("nan"), "32"]):
                        alpha_dir = tmp_path / f"k_bad_alpha_{idx}"
                        alpha_dir.mkdir(parents=True, exist_ok=True)
                        acfg: dict[str, Any] = {
                            "model_type": "mistral",
                            "r": 16,
                            "quantization": "none",
                        }
                        if bad_alpha is not None:
                            acfg["lora_alpha"] = bad_alpha
                        (alpha_dir / "adapter_config.json").write_text(
                            json.dumps(acfg), encoding="utf-8"
                        )
                        (alpha_dir / "adapter_model.safetensors").write_bytes(
                            (out_adapter / "adapter_model.safetensors").read_bytes()
                        )
                        with self.assertRaises(ValueError):
                            kaggle_mod.validate_cf_adapter_dir(alpha_dir)

                    exported_cfg = json.loads(
                        (out_adapter / "adapter_config.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(exported_cfg["model_type"], "mistral")
                    self.assertEqual(exported_cfg["quantization"], "none")
                    self.assertNotIn("quantization_config", exported_cfg)
                    self.assertNotIn("load_in_4bit", exported_cfg)
                    self.assertNotIn("load_in_8bit", exported_cfg)

                    # Also verify shared common validator accepts the exported directory!
                    shared_val = validate_cf_byo_lora_adapter(out_adapter)
                    self.assertTrue(shared_val["valid"])
                    self.assertEqual(captured["hf_upload"]["repo_id"], "kymthin/edge-gw-mistral7b-byo-lora")
                finally:
                    if prev_token is None:
                        os.environ.pop("HF_TOKEN", None)
                    else:
                        os.environ["HF_TOKEN"] = prev_token
                    for k, old in prev.items():
                        if old is None:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = old
        finally:
            sys.modules.pop("train_mistral_byo_lora", None)

    def test_qwen35_tool_calls_dict_normalization_and_dpo_formatting(self) -> None:
        raw_messages = [
            {"role": "system", "content": "Select a tool."},
            {"role": "user", "content": "Check container CNT-1."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "check_hold",
                            "arguments": '{"container_id": "CNT-1", "count": 2}',
                        },
                    }
                ],
            },
        ]
        tools = [{"type": "function", "function": {"name": "check_hold"}}]

        class ItemsTemplateTokenizer:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                out: list[str] = []
                if tools:
                    out.append(f"<tools={len(tools)}>")
                for msg in messages:
                    if msg["role"] == "assistant":
                        out.append(f"<assistant:think={enable_thinking}>")
                    else:
                        out.append(f"<{msg['role']}>{msg.get('content', '')}")
                    for tc in msg.get("tool_calls", []):
                        fn = tc["function"]
                        # Mirrors Qwen3.5 Jinja `tool_call.arguments|items` check.
                        pairs = list(fn["arguments"].items())
                        out.append(f"<tool_call:{fn['name']}:{pairs}>")
                    if msg["role"] == "assistant":
                        out.append("<|im_end|>\n")
                if add_generation_prompt:
                    out.append(f"<assistant:think={enable_thinking}>")
                return "".join(out)

        tok = ItemsTemplateTokenizer()
        rendered = apply_chat_template_no_thinking(
            tok,
            raw_messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
        )
        self.assertIn("<tool_call:check_hold:[('container_id', 'CNT-1'), ('count', 2)]>", rendered)
        # Original JSON string argument on caller message must remain untouched.
        self.assertIsInstance(raw_messages[2]["tool_calls"][0]["function"]["arguments"], str)

        # Non-kwarg Jinja TypeError must not be swallowed by the kwargs fallback.
        class BadTemplateTokenizer:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                raise TypeError("Can only get item pairs from a mapping.")

        with self.assertRaises(TypeError):
            apply_chat_template_no_thinking(BadTemplateTokenizer(), [{"role": "user", "content": "hi"}])

        sft_rows = [{"id": "row-1", "task_type": "tool_call", "messages": raw_messages, "tools": tools}]
        dpo_rows = [
            {
                "id": "row-1-dpo",
                "task_type": "tool_call",
                "prompt": raw_messages[:2],
                "chosen": [{"role": "assistant", "content": '{"tool_calls": [{"name": "check_hold", "arguments": {"container_id": "CNT-1"}}]}'}],
                "rejected": [{"role": "assistant", "content": "{}"}],
            }
        ]
        formatted_dpo = format_dpo_examples(tok, sft_rows, dpo_rows)
        self.assertEqual(len(formatted_dpo), 1)
        self.assertIn("<tools=1>", formatted_dpo[0]["prompt"])
        self.assertIn("<tool_call:check_hold:[('container_id', 'CNT-1'), ('count', 2)]>", formatted_dpo[0]["chosen"])
        self.assertEqual(formatted_dpo[0]["rejected"], "{}")

    def test_modern_trl_dpo_config_and_resume_sft_skip(self) -> None:
        import gw_train.train_modal_bf16_dpo as modal_mod

        calls: dict[str, Any] = {"sft_trains": 0, "dpo_trains": 0, "deleted": [], "peft_calls": []}

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]

        class FakeDataset:
            @staticmethod
            def from_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return items

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = FakeDataset  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)
                self.peft_config = {"default": object(), "ref": object()}

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
                (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"ok")

            def load_adapter(self, path: str, *, adapter_name: str, is_trainable: bool) -> None:
                calls["peft_calls"].append(("load_adapter", adapter_name))

            def set_adapter(self, adapter_name: str) -> None:
                calls["peft_calls"].append(("set_adapter", adapter_name))

            def delete_adapter(self, adapter_name: str) -> None:
                calls["deleted"].append(adapter_name)

        class FakePeftModel:
            @staticmethod
            def from_pretrained(model: Any, path: str, **kwargs: Any) -> FakeModel:
                calls["peft_calls"].append(("from_pretrained", kwargs))
                return FakeModel()

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.PeftModel = FakePeftModel  # type: ignore[attr-defined]

        class FakeTokenizer:
            pad_token = None
            eos_token = "<eos>"

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> "FakeTokenizer":
                return FakeTokenizer()

            def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
                return json.dumps(msgs)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> FakeModel:
                return FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]

        class StrictModernDPOConfig:
            def __init__(
                self,
                *,
                output_dir: str,
                beta: float,
                learning_rate: float,
                max_length: int,
                per_device_train_batch_size: int,
                gradient_accumulation_steps: int,
                num_train_epochs: int,
                bf16: bool,
                gradient_checkpointing: bool,
                save_strategy: str,
                report_to: str,
            ) -> None:
                self.output_dir = output_dir
                calls["dpo_lr"] = learning_rate

        class FakeSFTConfig:
            def __init__(self, *, max_length: int, **kwargs: Any) -> None:
                pass

        class FakeSFTTrainer:
            def __init__(self, *, model: Any, **kwargs: Any) -> None:
                self.model = model

            def train(self) -> None:
                calls["sft_trains"] += 1

        class FakeDPOTrainer:
            def __init__(self, *, model: Any, **kwargs: Any) -> None:
                self.model = model

            def train(self) -> None:
                calls["dpo_trains"] += 1

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = FakeSFTConfig  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeSFTTrainer  # type: ignore[attr-defined]
        fake_trl.DPOConfig = StrictModernDPOConfig  # type: ignore[attr-defined]
        fake_trl.DPOTrainer = FakeDPOTrainer  # type: ignore[attr-defined]

        mock_modules = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
        }
        prev = {k: sys.modules.get(k) for k in mock_modules}
        sys.modules.update(mock_modules)
        orig_path_cls = modal_mod.Path
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sft_dir = Path(tmp) / "artifacts" / "run2" / "sft"
                sft_dir.mkdir(parents=True, exist_ok=True)
                (sft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                (sft_dir / "adapter_model.safetensors").write_bytes(b"weights")
                modal_mod.Path = lambda p: (Path(tmp) / p.lstrip("/")) if str(p).startswith("/artifacts") else orig_path_cls(p)  # type: ignore[assignment]
                res = _train_bf16_sft_and_dpo_remote(
                    {
                        "track": "track_b",
                        "base_model": "Qwen/Qwen3.5-4B",
                        "output_name": "run2",
                        "lora_r": 16,
                        "lora_alpha": 32,
                        "lora_dropout": 0.05,
                        "dpo_beta": 0.1,
                        "learning_rate": 5e-5,
                        "max_seq_length": 2048,
                        "num_sft_epochs": 2,
                        "num_dpo_epochs": 1,
                        "resume_sft": True,
                    },
                    [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{}"}]}],
                    [
                        {
                            "prompt": [{"role": "user", "content": "hi"}],
                            "chosen": [{"role": "assistant", "content": "{}"}],
                            "rejected": [{"role": "assistant", "content": "bad"}],
                        }
                    ],
                )
                self.assertEqual(calls["sft_trains"], 0)
                self.assertEqual(calls["dpo_trains"], 1)
                self.assertAlmostEqual(calls["dpo_lr"], 2e-6)
                self.assertEqual(calls["deleted"], ["ref"])
                self.assertFalse(any(c[0] == "load_adapter" for c in calls["peft_calls"]))
                self.assertTrue((Path(tmp) / "artifacts" / "run2" / "final" / "adapter_model.safetensors").is_file())
                self.assertTrue(res["output_dir"].endswith("/run2/final"))
        finally:
            modal_mod.Path = orig_path_cls
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

    def test_synth_teacher_json_abstain_tool_diacritics_and_empty_tool_calls(self) -> None:
        # 1. json_extract should_abstain=True requires abstain=True or non-empty missing_fields
        abs_seed = {
            "id": "abs-json-1",
            "task_type": "json_extract",
            "should_abstain": True,
            "json_schema": {
                "type": "object",
                "properties": {
                    "abstain": {"type": "boolean"},
                    "missing_fields": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["abstain", "missing_fields"],
                "additionalProperties": False,
            },
        }
        ok_abs1, err_abs1 = _validate_seed_output(
            abs_seed, json.dumps({"abstain": True, "missing_fields": []})
        )
        self.assertTrue(ok_abs1, err_abs1)
        ok_abs2, err_abs2 = _validate_seed_output(
            abs_seed, json.dumps({"abstain": False, "missing_fields": ["sku"]})
        )
        self.assertTrue(ok_abs2, err_abs2)
        bad_abs, _ = _validate_seed_output(
            abs_seed, json.dumps({"abstain": False, "missing_fields": []})
        )
        self.assertFalse(bad_abs)

        # 2. should_abstain=False rejects abstain=True with unexpected_abstain
        non_abs_seed = {
            "id": "non-abs-json-1",
            "task_type": "json_extract",
            "should_abstain": False,
            "json_schema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "abstain": {"type": "boolean"}},
            },
        }
        bad_unexp, reason_unexp = _validate_seed_output(
            non_abs_seed, json.dumps({"order_id": "DH-1", "abstain": True})
        )
        self.assertFalse(bad_unexp)
        self.assertEqual(reason_unexp, "unexpected_abstain")

        # 3. tool_call enforces Vietnamese diacritic preservation on args string values
        vn_tool_seed = {
            "id": "vn-tool-diacritic-1",
            "task_type": "tool_call",
            "should_abstain": False,
            "messages": [
                {"role": "system", "content": "Chọn công cụ phù hợp."},
                {"role": "user", "content": "Tạo phiếu giao hàng cho Nguyễn Minh Tuấn tại Cần Thơ."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "create_shipment",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "recipient": {"type": "string"},
                                "city": {"type": "string"},
                            },
                            "required": ["recipient", "city"],
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            "expected_tool_call": {
                "name": "create_shipment",
                "arguments": {"recipient": "Nguyễn Minh Tuấn", "city": "Cần Thơ"},
            },
        }
        ok_tc, err_tc = _validate_seed_output(
            vn_tool_seed,
            json.dumps(
                {"tool_calls": [{"name": "create_shipment", "arguments": {"recipient": "Nguyễn Minh Tuấn", "city": "Cần Thơ"}}]},
                ensure_ascii=False,
            ),
        )
        self.assertTrue(ok_tc, err_tc)

        bad_tc_diac, err_tc_diac = _validate_seed_output(
            vn_tool_seed,
            json.dumps(
                {"tool_calls": [{"name": "create_shipment", "arguments": {"recipient": "Nguyen Minh Tuan", "city": "Can Tho"}}]},
                ensure_ascii=False,
            ),
        )
        self.assertFalse(bad_tc_diac)
        self.assertEqual(err_tc_diac, "stripped Vietnamese diacritics")

        # 4. _extract_teacher_text handles content=None with empty tool_calls=[] cleanly
        self.assertEqual(
            _extract_teacher_text(
                {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": []}}]}
            ),
            "",
        )
        with self.assertRaises(RuntimeError):
            _extract_teacher_text(
                {"choices": [{"message": {"role": "assistant", "content": None}}]}
            )

    def test_qlora_tool_calls_normalization_nested_dpo_and_no_dpo_flag(self) -> None:
        # 1. Track A QLoRA normalizes OpenAI JSON-string tool_calls.function.arguments and passes tools
        captured_qlora: dict[str, Any] = {"texts": []}

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]

        class FakeDataset:
            @staticmethod
            def from_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                captured_qlora["texts"] = items
                return items

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = FakeDataset  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = lambda m, **kw: m  # type: ignore[attr-defined]

        class ItemsTemplateTokenizer:
            pad_token = None
            eos_token = "<eos>"

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> "ItemsTemplateTokenizer":
                return ItemsTemplateTokenizer()

            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                out: list[str] = []
                if tools:
                    out.append(f"<tools={len(tools)}>")
                for msg in messages:
                    if msg["role"] == "assistant":
                        out.append(f"<assistant:think={enable_thinking}>")
                    for tc in msg.get("tool_calls", []):
                        fn = tc["function"]
                        pairs = list(fn["arguments"].items())
                        out.append(f"<tool_call:{fn['name']}:{pairs}>")
                if add_generation_prompt:
                    out.append(f"<assistant:think={enable_thinking}>")
                return "".join(out)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = ItemsTemplateTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())  # type: ignore[attr-defined]
        fake_transformers.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

        class FakeSFTConfig:
            def __init__(self, **kwargs: Any) -> None:
                pass

        class FakeDPOConfig:
            def __init__(self, **kwargs: Any) -> None:
                raise AssertionError("DPOConfig must not be constructed when no_dpo=True")

        class FakeTrainer:
            def __init__(self, *, model: Any, **kwargs: Any) -> None:
                self.model = model
                captured_qlora["sft_trains"] = captured_qlora.get("sft_trains", 0) + 1

            def train(self) -> None:
                return None

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = FakeSFTConfig  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]
        fake_trl.DPOConfig = FakeDPOConfig  # type: ignore[attr-defined]
        fake_trl.DPOTrainer = FakeTrainer  # type: ignore[attr-defined]

        mock_modules = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
        }
        prev_mods = {k: sys.modules.get(k) for k in mock_modules}
        sys.modules.update(mock_modules)
        orig_path_cls = modal_mod.Path
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tool_sft_row = {
                    "id": "qlora-tc-1",
                    "task_type": "tool_call",
                    "tools": [{"type": "function", "function": {"name": "check_hold"}}],
                    "messages": [
                        {"role": "user", "content": "Check CNT-1"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "check_hold",
                                        "arguments": '{"container_id": "CNT-1"}',
                                    },
                                }
                            ],
                        },
                    ],
                }
                _run_gpu_qlora_training(
                    QLoRALocalConfig(output_dir=str(Path(tmp) / "qlora_tc")),
                    [tool_sft_row],
                )
                rendered_text = captured_qlora["texts"][0]["text"]
                self.assertIn("<tools=1>", rendered_text)
                self.assertIn("<assistant:think=False>", rendered_text)
                self.assertIn("<tool_call:check_hold:[('container_id', 'CNT-1')]>", rendered_text)

                # 2. _train_bf16_sft_and_dpo_remote with no_dpo=True skips DPO even if dpo_rows non-empty
                modal_mod.Path = lambda p: (Path(tmp) / p.lstrip("/")) if str(p).startswith("/artifacts") else orig_path_cls(p)  # type: ignore[assignment]
                res_no_dpo = _train_bf16_sft_and_dpo_remote(
                    {
                        "track": "track_b",
                        "base_model": "Qwen/Qwen3.5-4B",
                        "output_name": "run-no-dpo",
                        "lora_r": 16,
                        "lora_alpha": 32,
                        "lora_dropout": 0.05,
                        "dpo_beta": 0.1,
                        "learning_rate": 5e-5,
                        "max_seq_length": 1536,
                        "num_sft_epochs": 1,
                        "num_dpo_epochs": 1,
                        "no_dpo": True,
                    },
                    [tool_sft_row],
                    [{"prompt": [{"role": "user", "content": "x"}], "chosen": "{}", "rejected": "bad"}],
                )
                self.assertTrue((Path(tmp) / "artifacts" / "run-no-dpo" / "final" / "adapter_config.json").is_file())
                self.assertTrue(res_no_dpo["output_dir"].endswith("/run-no-dpo/final"))
        finally:
            modal_mod.Path = orig_path_cls
            for k, old in prev_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

        # 3. format_dpo_examples handles OpenAI nested tc["function"] without matched_sft
        tok = ItemsTemplateTokenizer()
        nested_dpo_rows = [
            {
                "id": "unmatched-dpo",
                "task_type": "tool_call",
                "tools": [{"type": "function", "function": {"name": "check_hold"}}],
                "prompt": [{"role": "user", "content": "Check CNT-2"}],
                "chosen": [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "tool_calls": [
                                    {
                                        "id": "call_0",
                                        "type": "function",
                                        "function": {
                                            "name": "check_hold",
                                            "arguments": '{"container_id": "CNT-2"}',
                                        },
                                    }
                                ]
                            }
                        ),
                    }
                ],
                "rejected": [{"role": "assistant", "content": "{}"}],
            }
        ]
        formatted_nested = format_dpo_examples(tok, [], nested_dpo_rows)
        self.assertEqual(len(formatted_nested), 1)
        self.assertIn("<tools=1>", formatted_nested[0]["prompt"])
        self.assertIn("<tool_call:check_hold:[('container_id', 'CNT-2')]>", formatted_nested[0]["chosen"])

        # 4. --no-dpo CLI flag + dry-run skips DPO dataset loading completely
        with tempfile.TemporaryDirectory() as tmp:
            sft_path = Path(tmp) / "sft.jsonl"
            write_jsonl(sft_path, load_jsonl(DEV_JSONL)[:2])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = modal_main(
                    [
                        "--track",
                        "track_b",
                        "--sft-dataset",
                        str(sft_path),
                        "--dpo-dataset",
                        "/nonexistent/should_not_load_dpo.jsonl",
                        "--held-out",
                        str(HELD_OUT_JSONL),
                        "--no-dpo",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertTrue(cli_out["config"]["no_dpo"])
            self.assertEqual(cli_out["dpo_count"], 0)
            self.assertIsNone(cli_out["dpo_dataset_sha256"])

    def test_vietnamese_diacritic_checker_leaf_and_token_precision(self) -> None:
        # 1. Expected provided: catches short strings, nested lists, and partial stripping
        short_seed = {
            "id": "vn-short",
            "task_type": "json_extract",
            "should_abstain": False,
            "messages": [
                {"role": "user", "content": "Giao hàng từ Hà Nội qua Huế tới Đà Lạt, Quận 7, carrier Sao Mai."}
            ],
            "expected_json": {
                "origin": "Hà Nội",
                "stop": "Huế",
                "dest": "Đà Lạt",
                "district": "Quận 7",
                "carrier": "Sao Mai",
                "waypoints": ["Vũng Tàu", "Đồng Nai"],
            },
        }
        self.assertTrue(_validate_seed_output(short_seed, json.dumps(short_seed["expected_json"], ensure_ascii=False))[0])

        # NFD vs NFC equivalence should pass
        nfd_cand = {
            **short_seed["expected_json"],
            "origin": unicodedata.normalize("NFD", "Hà Nội"),
        }
        self.assertTrue(_validate_seed_output(short_seed, json.dumps(nfd_cand, ensure_ascii=False))[0])

        # Short stripped string ("Ha Noi", "Hue", "Quan 7") must fail
        for bad_field, bad_val in (
            ("origin", "Ha Noi"),
            ("stop", "Hue"),
            ("dest", "Da Lat"),
            ("district", "Quan 7"),
            ("waypoints", ["Vũng Tàu", "Dong Nai"]),
        ):
            bad_cand = {**short_seed["expected_json"], bad_field: bad_val}
            ok, err = _validate_seed_output(short_seed, json.dumps(bad_cand, ensure_ascii=False))
            self.assertFalse(ok, msg=f"Expected {bad_field}={bad_val!r} to be rejected")
            self.assertEqual(err, "stripped Vietnamese diacritics")

        # Partial stripping ("Nguyễn Minh Tuan" vs "Nguyễn Minh Tuấn") must fail
        partial_seed = {
            "id": "vn-partial",
            "task_type": "json_extract",
            "should_abstain": False,
            "messages": [{"role": "user", "content": "Khách hàng Nguyễn Minh Tuấn đặt đơn."}],
            "expected_json": {"customer": "Nguyễn Minh Tuấn"},
        }
        ok_partial, err_partial = _validate_seed_output(
            partial_seed,
            json.dumps({"customer": "Nguyễn Minh Tuan"}, ensure_ascii=False),
        )
        self.assertFalse(ok_partial)
        self.assertEqual(err_partial, "stripped Vietnamese diacritics")

        # Unaccented field only ("carrier": "Sao Mai") must NOT false-positive
        unaccented_expected_seed = {
            "id": "vn-unaccented-field",
            "task_type": "json_extract",
            "should_abstain": False,
            "messages": [{"role": "user", "content": "Đơn hàng của đơn vị Sao Mai."}],
            "expected_json": {"carrier": "Sao Mai"},
        }
        self.assertTrue(_validate_seed_output(unaccented_expected_seed, json.dumps({"carrier": "Sao Mai"}))[0])

        # 2. Expected is None: token-level check vs prompt_text (ignores IDs & legitimate unaccented tokens)
        no_exp_seed = {
            "id": "vn-no-exp",
            "task_type": "json_extract",
            "should_abstain": False,
            "messages": [
                {
                    "role": "user",
                    "content": "Vận đơn VC-2026-812 và mã CAN-99 gửi từ Cần Thơ bởi Sao Mai cho Nguyễn Minh Tuấn.",
                }
            ],
        }
        self.assertTrue(
            _validate_seed_output(
                no_exp_seed,
                json.dumps(
                    {
                        "id": "VC-2026-812",
                        "code": "CAN-99",
                        "carrier": "Sao Mai",
                        "city": "Cần Thơ",
                        "name": "Nguyễn Minh Tuấn",
                    },
                    ensure_ascii=False,
                ),
            )[0]
        )
        ok_no_exp_bad, err_no_exp_bad = _validate_seed_output(
            no_exp_seed,
            json.dumps(
                {
                    "id": "VC-2026-812",
                    "carrier": "Sao Mai",
                    "city": "Can Tho",
                    "name": "Nguyễn Minh Tuấn",
                },
                ensure_ascii=False,
            ),
        )
        self.assertFalse(ok_no_exp_bad)
        self.assertEqual(err_no_exp_bad, "stripped Vietnamese diacritics")

        ok_no_exp_partial, err_no_exp_partial = _validate_seed_output(
            no_exp_seed,
            json.dumps({"name": "Nguyễn Minh Tuan"}, ensure_ascii=False),
        )
        self.assertFalse(ok_no_exp_partial)
        self.assertEqual(err_no_exp_partial, "stripped Vietnamese diacritics")

    def test_common_deepcopy_parse_tool_args_and_fallback_order(self) -> None:
        from gw_train.common import _parse_tool_arguments_dict

        self.assertEqual(_parse_tool_arguments_dict(None), {})
        self.assertEqual(_parse_tool_arguments_dict(""), {})
        self.assertEqual(_parse_tool_arguments_dict([1, 2]), {"_raw": [1, 2]})
        self.assertEqual(_parse_tool_arguments_dict(42), {"_raw": 42})

        # Deepcopy protects nested structures in messages and tools from in-place mutation
        nested_messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "check"}],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "check_hold",
                            "arguments": {"nested": {"flag": True}},
                        },
                    }
                ],
            },
        ]
        nested_tools = [
            {
                "type": "function",
                "function": {
                    "name": "check_hold",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
                },
            }
        ]

        class MutatingTokenizer:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                messages[0]["content"][0]["text"] = "MUTATED"
                messages[1]["tool_calls"][0]["function"]["arguments"]["nested"]["flag"] = False
                tools[0]["function"]["parameters"]["properties"]["x"]["type"] = "MUTATED"
                return "ok"

        self.assertEqual(
            common_apply_chat_template_no_thinking(
                MutatingTokenizer(), nested_messages, tools=nested_tools
            ),
            "ok",
        )
        self.assertEqual(nested_messages[0]["content"][0]["text"], "check")
        self.assertTrue(nested_messages[1]["tool_calls"][0]["function"]["arguments"]["nested"]["flag"])
        self.assertEqual(nested_tools[0]["function"]["parameters"]["properties"]["x"]["type"], "string")

        # TypeError rejecting `tools` pops `tools` FIRST while preserving `enable_thinking=False`
        seen_calls: list[dict[str, Any]] = []

        class RejectToolsKeepThinkingTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                seen_calls.append(dict(kwargs))
                if "tools" in kwargs:
                    raise TypeError("apply_chat_template() got an unexpected keyword argument 'tools'")
                return "ok-tools-dropped"

        res1 = common_apply_chat_template_no_thinking(
            RejectToolsKeepThinkingTokenizer(),
            [{"role": "user", "content": "hi"}],
            tools=nested_tools,
        )
        self.assertEqual(res1, "ok-tools-dropped")
        self.assertIs(seen_calls[-1]["enable_thinking"], False)
        self.assertNotIn("tools", seen_calls[-1])

        # TypeError rejecting `enable_thinking` then `tools` drops both cleanly
        seen_both: list[dict[str, Any]] = []

        class RejectBothTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                seen_both.append(dict(kwargs))
                if "enable_thinking" in kwargs:
                    raise TypeError("unexpected keyword argument 'enable_thinking'")
                if "tools" in kwargs:
                    raise TypeError("unexpected keyword argument 'tools'")
                return "ok-both-dropped"

        res2 = common_apply_chat_template_no_thinking(
            RejectBothTokenizer(),
            [{"role": "user", "content": "hi"}],
            tools=nested_tools,
        )
        self.assertEqual(res2, "ok-both-dropped")
        self.assertEqual(len(seen_both), 3)
        self.assertNotIn("enable_thinking", seen_both[-1])
        self.assertNotIn("tools", seen_both[-1])

    def test_modal_dpo_safety_track_c_filtering_gc_and_kaggle_hardening(self) -> None:
        # 1. format_dpo_examples handles empty lists, missing content, content=None+tool_calls,
        # and renders valid rejected tool_calls via chat template while leaving "{}" untouched.
        class ToolRenderTok:
            def apply_chat_template(
                self,
                messages: Any,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
                enable_thinking: bool = True,
                tools: Any = None,
            ) -> str:
                out: list[str] = []
                for m in messages:
                    if m["role"] == "assistant":
                        out.append("<assistant>")
                    else:
                        out.append(f"<{m['role']}>{m.get('content', '')}")
                    for tc in m.get("tool_calls", []):
                        fn = tc["function"]
                        out.append(f"<tool_call:{fn['name']}:{json.dumps(fn['arguments'], sort_keys=True, ensure_ascii=False)}>")
                    if m["role"] == "assistant":
                        out.append("<|im_end|>\n")
                if add_generation_prompt:
                    out.append("<assistant>")
                return "".join(out)

        tok = ToolRenderTok()
        dpo_edge_rows = [
            {
                "id": "edge-empty-chosen",
                "task_type": "json_extract",
                "prompt": [{"role": "user", "content": "hi"}],
                "chosen": [],
                "rejected": [{"role": "assistant"}],
            },
            {
                "id": "edge-tool-none-content",
                "task_type": "tool_call",
                "tools": [{"type": "function", "function": {"name": "ship"}}],
                "prompt": [{"role": "user", "content": "Gửi tới Cần Thơ"}],
                "chosen": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"type": "function", "function": {"name": "ship", "arguments": '{"city":"Cần Thơ"}'}}
                        ],
                    }
                ],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": json.dumps({"tool_calls": [{"name": "ship", "arguments": {"city": "Can Tho"}}]}),
                    }
                ],
            },
            {
                "id": "edge-tool-non-tool-reject",
                "task_type": "tool_call",
                "prompt": [{"role": "user", "content": "hi"}],
                "chosen": [{"role": "assistant", "content": '{"tool_calls":[{"name":"ship","arguments":{}}]}'}],
                "rejected": [{"role": "assistant", "content": "{}"}],
            },
        ]
        formatted = format_dpo_examples(tok, [], dpo_edge_rows)
        self.assertEqual(formatted[0]["chosen"], "")
        self.assertEqual(formatted[0]["rejected"], "")
        self.assertIn('<tool_call:ship:{"city": "Cần Thơ"}>', formatted[1]["chosen"])
        self.assertIn('<tool_call:ship:{"city": "Can Tho"}>', formatted[1]["rejected"])
        self.assertEqual(formatted[2]["rejected"], "{}")

        # 2. hf_repo segment validation in validate_modal_config
        for bad_repo in (".", "..", "owner/.", "./repo", "owner/a..b", "owner//repo", "/repo", "owner/", " owner/repo"):
            with self.assertRaises(ValueError):
                validate_modal_config(ModalTrainingConfig(hf_repo=bad_repo))

        # 3. Track C filters tool_call rows, pops load_in_4bit/8bit, cleans stale final_dir on resume_sft,
        # reports dpo_samples=0, and calls gc.collect() before cuda.empty_cache().
        import gc as _gc

        events: list[str] = []
        orig_gc_collect = _gc.collect

        def spy_gc_collect(*args: Any, **kwargs: Any) -> int:
            events.append("gc.collect")
            return orig_gc_collect(*args, **kwargs)

        class SpyCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                events.append("cuda.empty_cache")

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.cuda = SpyCuda  # type: ignore[attr-defined]

        class FakeDataset:
            @staticmethod
            def from_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return items

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = FakeDataset  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)
                self.peft_config = {"default": object(), "sft_ref": object()}

            def save_pretrained(self, out_dir: str) -> None:
                root = Path(out_dir)
                root.mkdir(parents=True, exist_ok=True)
                (root / "adapter_config.json").write_text(
                    json.dumps(
                        {
                            "r": 16,
                            "lora_alpha": 32,
                            "quantization_config": {"load_in_4bit": True},
                            "load_in_4bit": True,
                            "load_in_8bit": True,
                        }
                    ),
                    encoding="utf-8",
                )
                shape = [4, 2]
                byte_len = 4 * 2 * 2
                header = json.dumps(
                    {"w": {"dtype": "F16", "shape": shape, "data_offsets": [0, byte_len]}},
                    separators=(",", ":"),
                ).encode("utf-8")
                (root / "adapter_model.safetensors").write_bytes(
                    struct.pack("<Q", len(header)) + header + (b"\x00" * byte_len)
                )

            def load_adapter(self, *args: Any, **kwargs: Any) -> None:
                return None

            def set_adapter(self, *args: Any, **kwargs: Any) -> None:
                return None

            def delete_adapter(self, *args: Any, **kwargs: Any) -> None:
                return None

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())  # type: ignore[attr-defined]

        seen_template_tools: list[Any] = []

        class SpyTokenizer:
            pad_token = None
            eos_token = "</s>"

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> "SpyTokenizer":
                return SpyTokenizer()

            def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
                seen_template_tools.append(kwargs.get("tools"))
                return json.dumps(msgs)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = SpyTokenizer  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())  # type: ignore[attr-defined]

        class FakeTrainer:
            def __init__(self, *, model: Any, **kwargs: Any) -> None:
                self.model = FakeModel()

            def train(self) -> None:
                return None

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]
        fake_trl.DPOConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_trl.DPOTrainer = FakeTrainer  # type: ignore[attr-defined]

        mock_modules = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
        }
        prev = {k: sys.modules.get(k) for k in mock_modules}
        sys.modules.update(mock_modules)
        orig_path_cls = modal_mod.Path
        _gc.collect = spy_gc_collect  # type: ignore[assignment]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                modal_mod.Path = lambda p: (tmp_path / p.lstrip("/")) if str(p).startswith("/artifacts") else orig_path_cls(p)  # type: ignore[assignment]

                # 3a. Track C filters out tool_call rows, strips tools, pops load_in_4bit/8bit, dpo_samples=0
                sft_mixed = [
                    {"id": "j1", "task_type": "json_extract", "tools": [{"type": "function", "function": {"name": "x"}}], "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "{}"}]},
                    {"id": "t1", "task_type": "tool_call", "tools": [{"type": "function", "function": {"name": "x"}}], "messages": [{"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]},
                ]
                res_c = _train_bf16_sft_and_dpo_remote(
                    {
                        "track": "track_c",
                        "base_model": "mistralai/Mistral-7B-Instruct-v0.2",
                        "output_name": "track-c-run",
                        "lora_r": 16,
                        "lora_alpha": 32,
                        "learning_rate": 5e-5,
                        "max_seq_length": 1536,
                        "num_sft_epochs": 1,
                    },
                    sft_mixed,
                    [{"prompt": [{"role": "user", "content": "x"}], "chosen": "{}", "rejected": "bad"}],
                )
                self.assertEqual(res_c["sft_samples"], 1)
                self.assertEqual(res_c["dpo_samples"], 0)
                self.assertEqual(seen_template_tools, [None])
                self.assertTrue(res_c["cf_validation"]["valid"])
                exported_c = json.loads((tmp_path / "artifacts" / "track-c-run" / "final" / "adapter_config.json").read_text(encoding="utf-8"))
                self.assertNotIn("load_in_4bit", exported_c)
                self.assertNotIn("load_in_8bit", exported_c)
                self.assertNotIn("quantization_config", exported_c)

                # 3b. resume_sft cleans stale files in final_dir before copying sft_dir
                stale_final = tmp_path / "artifacts" / "track-c-run" / "final"
                (stale_final / "stale_garbage.bin").write_bytes(b"stale")
                res_resume = _train_bf16_sft_and_dpo_remote(
                    {
                        "track": "track_c",
                        "base_model": "mistralai/Mistral-7B-Instruct-v0.2",
                        "output_name": "track-c-run",
                        "lora_r": 16,
                        "lora_alpha": 32,
                        "max_seq_length": 1536,
                        "num_sft_epochs": 1,
                        "resume_sft": True,
                    },
                    sft_mixed,
                    [],
                )
                self.assertFalse((stale_final / "stale_garbage.bin").exists())
                self.assertTrue(res_resume["cf_validation"]["valid"])

                # 3c. Track B DPO calls gc.collect before cuda.empty_cache both between SFT/DPO and after DPO
                events.clear()
                res_b = _train_bf16_sft_and_dpo_remote(
                    {
                        "track": "track_b",
                        "base_model": "Qwen/Qwen3.5-4B",
                        "output_name": "track-b-gc",
                        "lora_r": 16,
                        "lora_alpha": 32,
                        "dpo_beta": 0.1,
                        "learning_rate": 5e-5,
                        "max_seq_length": 1536,
                        "num_sft_epochs": 1,
                        "num_dpo_epochs": 1,
                    },
                    sft_mixed[:1],
                    [{"prompt": [{"role": "user", "content": "hi"}], "chosen": [{"role": "assistant", "content": "{}"}], "rejected": [{"role": "assistant", "content": "bad"}]}],
                )
                self.assertEqual(res_b["dpo_samples"], 1)
                self.assertEqual(events, ["gc.collect", "cuda.empty_cache", "gc.collect", "cuda.empty_cache"])
        finally:
            _gc.collect = orig_gc_collect  # type: ignore[assignment]
            modal_mod.Path = orig_path_cls
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

        # 4. Kaggle script hardening: validate_config, quantization=null, checkpoint cleanup on failure
        script_path = REPO_ROOT / "training" / "kaggle" / "train_mistral_byo_lora.py"
        spec = importlib.util.spec_from_file_location("train_mistral_byo_lora_hardening", script_path)
        assert spec is not None and spec.loader is not None
        kaggle_mod = importlib.util.module_from_spec(spec)
        sys.modules["train_mistral_byo_lora_hardening"] = kaggle_mod
        try:
            spec.loader.exec_module(kaggle_mod)
            for bad_kcfg in (
                kaggle_mod.KaggleByoLoraConfig(output_dir=""),
                kaggle_mod.KaggleByoLoraConfig(output_dir="   "),
                kaggle_mod.KaggleByoLoraConfig(output_dir="/"),
                kaggle_mod.KaggleByoLoraConfig(sft_dataset_path="  "),
                kaggle_mod.KaggleByoLoraConfig(fp16=1),  # type: ignore[arg-type]
                kaggle_mod.KaggleByoLoraConfig(bf16=0),  # type: ignore[arg-type]
                kaggle_mod.KaggleByoLoraConfig(hf_repo="./repo"),
                kaggle_mod.KaggleByoLoraConfig(hf_repo="owner/."),
                kaggle_mod.KaggleByoLoraConfig(hf_repo="owner/a..b"),
                kaggle_mod.KaggleByoLoraConfig(hf_repo="owner//repo"),
            ):
                with self.assertRaises(ValueError):
                    kaggle_mod.validate_config(bad_kcfg)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                null_q_dir = tmp_path / "null_quant"
                null_q_dir.mkdir()
                (null_q_dir / "adapter_config.json").write_text(
                    json.dumps({"model_type": "mistral", "quantization": None, "r": 16, "lora_alpha": 32}),
                    encoding="utf-8",
                )
                shape = [4, 2]
                byte_len = 4 * 2 * 2
                header = json.dumps(
                    {"w": {"dtype": "F16", "shape": shape, "data_offsets": [0, byte_len]}},
                    separators=(",", ":"),
                ).encode("utf-8")
                (null_q_dir / "adapter_model.safetensors").write_bytes(
                    struct.pack("<Q", len(header)) + header + (b"\x00" * byte_len)
                )
                with self.assertRaises(ValueError):
                    kaggle_mod.validate_cf_adapter_dir(null_q_dir)

                # Verify checkpoint_dir cleanup in finally: even when trainer.train() raises
                out_dir = tmp_path / "kaggle_fail_out"
                ckpt_dir = out_dir.parent / f".{out_dir.name}-checkpoints"

                class FailingTrainer:
                    def __init__(self, **kwargs: Any) -> None:
                        Path(kwargs["args"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                        (Path(kwargs["args"]["output_dir"]) / "tmp.ckpt").write_text("x", encoding="utf-8")

                    def train(self) -> None:
                        raise RuntimeError("simulated OOM")

                fake_torch_k = types.ModuleType("torch")
                fake_torch_k.float16 = "fp16"  # type: ignore[attr-defined]
                fake_datasets_k = types.ModuleType("datasets")
                fake_datasets_k.Dataset = types.SimpleNamespace(from_list=lambda x: x)  # type: ignore[attr-defined]
                fake_peft_k = types.ModuleType("peft")
                fake_peft_k.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
                fake_peft_k.prepare_model_for_kbit_training = lambda m, **kw: m  # type: ignore[attr-defined]
                fake_tok = types.SimpleNamespace(pad_token=None, eos_token="</s>", apply_chat_template=lambda m, **kw: "t")
                fake_transformers_k = types.ModuleType("transformers")
                fake_transformers_k.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tok)  # type: ignore[attr-defined]
                fake_transformers_k.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: types.SimpleNamespace(config=types.SimpleNamespace(use_cache=True)))  # type: ignore[attr-defined]
                fake_transformers_k.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]
                fake_trl_k = types.ModuleType("trl")
                fake_trl_k.SFTConfig = lambda **kw: kw  # type: ignore[attr-defined]
                fake_trl_k.SFTTrainer = FailingTrainer  # type: ignore[attr-defined]
                k_mods = {
                    "torch": fake_torch_k,
                    "datasets": fake_datasets_k,
                    "peft": fake_peft_k,
                    "transformers": fake_transformers_k,
                    "trl": fake_trl_k,
                }
                prev_k = {k: sys.modules.get(k) for k in k_mods}
                sys.modules.update(k_mods)
                try:
                    with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
                        kaggle_mod._run_kaggle_qlora_training(
                            kaggle_mod.KaggleByoLoraConfig(output_dir=str(out_dir)),
                            [{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "{}"}]}],
                        )
                    self.assertFalse(ckpt_dir.exists())
                finally:
                    for k, old in prev_k.items():
                        if old is None:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = old
        finally:
            sys.modules.pop("train_mistral_byo_lora_hardening", None)

    def test_wave3_training_signature_guards_liger_sdpa_dpo_and_pooled_concurrency(self) -> None:
        from unittest.mock import patch

        from gw_train.common import PooledHttpClient

        captured: dict[str, Any] = {
            "qlora_model_kw": [],
            "qlora_kbit_kw": [],
            "qlora_sft_kw": [],
            "modal_model_kw": [],
            "modal_sft_kw": [],
            "modal_dpo_kw": [],
        }

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def empty_cache() -> None:
                return None

        fake_matmul = types.SimpleNamespace(allow_tf32=False)
        fake_cudnn = types.SimpleNamespace(allow_tf32=False)
        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]
        fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
            cuda=types.SimpleNamespace(matmul=fake_matmul),
            cudnn=fake_cudnn,
        )

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.Dataset = types.SimpleNamespace(from_list=lambda x: x)  # type: ignore[attr-defined]

        class FakeModel:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(use_cache=True)
                self.peft_config = {"default": object(), "sft_ref": object()}

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_config.json").write_text("{}", encoding="utf-8")
                (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"ok")

            def load_adapter(self, *a: Any, **kw: Any) -> None:
                return None

            def set_adapter(self, *a: Any, **kw: Any) -> None:
                return None

            def delete_adapter(self, *a: Any, **kw: Any) -> None:
                return None

        def fake_prepare_kbit(model: Any, *, use_gradient_checkpointing: bool = True, **kw: Any) -> Any:
            captured["qlora_kbit_kw"].append(kw)
            return model

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())  # type: ignore[attr-defined]
        fake_peft.prepare_model_for_kbit_training = fake_prepare_kbit  # type: ignore[attr-defined]

        class FakeTok:
            pad_token = None
            eos_token = "</s>"

            @staticmethod
            def from_pretrained(*a: Any, **kw: Any) -> "FakeTok":
                return FakeTok()

            def apply_chat_template(self, msgs: Any, **kw: Any) -> str:
                return json.dumps(msgs)

            def save_pretrained(self, out_dir: str) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(*a: Any, **kw: Any) -> FakeModel:
                captured["modal_model_kw"].append(kw)
                captured["qlora_model_kw"].append(kw)
                return FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = FakeTok  # type: ignore[attr-defined]
        fake_transformers.AutoModelForCausalLM = FakeAutoModel  # type: ignore[attr-defined]
        fake_transformers.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

        class FakeSFTConfig:
            def __init__(self, *, max_length: int, **kw: Any) -> None:
                captured["qlora_sft_kw"].append({"max_length": max_length, **kw})
                captured["modal_sft_kw"].append({"max_length": max_length, **kw})

        class FakeDPOConfig:
            def __init__(self, **kw: Any) -> None:
                captured["modal_dpo_kw"].append(kw)

        class FakeTrainer:
            def __init__(self, *, model: Any, **kw: Any) -> None:
                self.model = model

            def train(self) -> None:
                return None

        fake_trl = types.ModuleType("trl")
        fake_trl.SFTConfig = FakeSFTConfig  # type: ignore[attr-defined]
        fake_trl.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]
        fake_trl.DPOConfig = FakeDPOConfig  # type: ignore[attr-defined]
        fake_trl.DPOTrainer = FakeTrainer  # type: ignore[attr-defined]

        mock_mods = {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "peft": fake_peft,
            "transformers": fake_transformers,
            "trl": fake_trl,
        }
        prev = {k: sys.modules.get(k) for k in mock_mods}
        sys.modules.update(mock_mods)
        orig_path_cls = modal_mod.Path
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                sft_row = {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "{}"}]}
                dpo_row = {
                    "prompt": [{"role": "user", "content": "u"}],
                    "chosen": [{"role": "assistant", "content": "{}"}],
                    "rejected": [{"role": "assistant", "content": "bad"}],
                }
                modal_mod.Path = lambda p: (tmp_path / p.lstrip("/")) if str(p).startswith("/artifacts") else orig_path_cls(p)  # type: ignore[assignment]

                # 1. With liger_kernel present: use_liger_kernel=True and 4B Modal SFT skips gradient_checkpointing
                with patch("importlib.util.find_spec", side_effect=lambda name: object() if name == "liger_kernel" else None):
                    _run_gpu_qlora_training(
                        QLoRALocalConfig(output_dir=str(tmp_path / "qlora_liger"), optim="adamw_8bit"),
                        [sft_row],
                    )
                    self.assertTrue(fake_matmul.allow_tf32)
                    self.assertTrue(fake_cudnn.allow_tf32)
                    self.assertEqual(captured["qlora_model_kw"][-1]["device_map"], {"": 0})
                    self.assertEqual(captured["qlora_model_kw"][-1]["attn_implementation"], "sdpa")
                    self.assertEqual(
                        captured["qlora_kbit_kw"][-1]["gradient_checkpointing_kwargs"],
                        {"use_reentrant": False},
                    )
                    q_sft = captured["qlora_sft_kw"][-1]
                    self.assertTrue(q_sft["tf32"])
                    self.assertTrue(q_sft["packing"])
                    self.assertTrue(q_sft["use_liger_kernel"])
                    self.assertEqual(q_sft["optim"], "adamw_8bit")
                    self.assertEqual(q_sft["dataloader_num_workers"], 2)
                    self.assertTrue(q_sft["dataloader_pin_memory"])
                    self.assertTrue(q_sft["dataloader_persistent_workers"])
                    self.assertEqual(q_sft["gradient_checkpointing_kwargs"], {"use_reentrant": False})

                    _train_bf16_sft_and_dpo_remote(
                        {
                            "track": "track_b",
                            "base_model": "Qwen/Qwen3.5-4B",
                            "output_name": "run-4b-liger",
                            "lora_r": 16,
                            "lora_alpha": 32,
                            "dpo_beta": 0.1,
                            "learning_rate": 5e-5,
                            "max_seq_length": 2048,
                            "num_sft_epochs": 1,
                            "num_dpo_epochs": 1,
                        },
                        [sft_row],
                        [dpo_row],
                    )
                    m_sft_4b = captured["modal_sft_kw"][-1]
                    self.assertFalse(m_sft_4b["gradient_checkpointing"])
                    self.assertTrue(m_sft_4b["use_liger_kernel"])
                    self.assertTrue(m_sft_4b["packing"])
                    self.assertEqual(m_sft_4b["optim"], "adamw_torch_fused")
                    m_dpo_4b = captured["modal_dpo_kw"][-1]
                    self.assertTrue(m_dpo_4b["precompute_ref_log_probs"])
                    self.assertTrue(m_dpo_4b["use_liger_kernel"])
                    self.assertEqual(m_dpo_4b["optim"], "adamw_torch_fused")
                    self.assertEqual(m_dpo_4b["dataloader_num_workers"], 2)
                    self.assertTrue(m_dpo_4b["dataloader_pin_memory"])

                    # 9B keeps gradient_checkpointing=True even when Liger is active
                    _train_bf16_sft_and_dpo_remote(
                        {
                            "track": "track_b",
                            "base_model": "Qwen/Qwen3.5-9B",
                            "output_name": "run-9b-liger",
                            "lora_r": 16,
                            "lora_alpha": 32,
                            "dpo_beta": 0.1,
                            "learning_rate": 5e-5,
                            "max_seq_length": 1536,
                            "num_sft_epochs": 1,
                            "num_dpo_epochs": 1,
                            "no_dpo": True,
                        },
                        [sft_row],
                        [],
                    )
                    m_sft_9b = captured["modal_sft_kw"][-1]
                    self.assertTrue(m_sft_9b["gradient_checkpointing"])
                    self.assertEqual(m_sft_9b["gradient_checkpointing_kwargs"], {"use_reentrant": False})

                # 2. Strict stubs without **kwargs never receive unsupported parameters
                class StrictSFTConfig:
                    def __init__(
                        self,
                        *,
                        max_length: int,
                        output_dir: str,
                        per_device_train_batch_size: int,
                        gradient_accumulation_steps: int,
                        learning_rate: float,
                        num_train_epochs: int,
                        optim: str,
                        bf16: bool,
                        gradient_checkpointing: bool,
                        logging_steps: int,
                        save_strategy: str,
                        report_to: str,
                    ) -> None:
                        self.output_dir = output_dir

                class StrictAutoModel:
                    @staticmethod
                    def from_pretrained(
                        model_name: str,
                        *,
                        quantization_config: Any,
                        device_map: str | dict[str, int],
                        torch_dtype: Any,
                        trust_remote_code: bool,
                    ) -> FakeModel:
                        return FakeModel()

                fake_trl.SFTConfig = StrictSFTConfig  # type: ignore[attr-defined]
                fake_transformers.AutoModelForCausalLM = StrictAutoModel  # type: ignore[attr-defined]
                fake_peft.prepare_model_for_kbit_training = lambda model, *, use_gradient_checkpointing=True: model  # type: ignore[attr-defined]
                _run_gpu_qlora_training(
                    QLoRALocalConfig(output_dir=str(tmp_path / "qlora_strict")),
                    [sft_row],
                )

                # 3. Kaggle script passes packing, sdpa, gradient_checkpointing_kwargs, dataloader flags
                kaggle_path = REPO_ROOT / "training" / "kaggle" / "train_mistral_byo_lora.py"
                kspec = importlib.util.spec_from_file_location("train_mistral_wave3", kaggle_path)
                assert kspec is not None and kspec.loader is not None
                kmod = importlib.util.module_from_spec(kspec)
                sys.modules["train_mistral_wave3"] = kmod
                try:
                    kspec.loader.exec_module(kmod)
                    k_captured: dict[str, Any] = {}

                    class KModel(FakeModel):
                        def save_pretrained(self, out_dir: str) -> None:
                            root = Path(out_dir)
                            root.mkdir(parents=True, exist_ok=True)
                            (root / "adapter_config.json").write_text('{"r":16,"lora_alpha":32}', encoding="utf-8")
                            shape = [4, 2]
                            byte_len = 4 * 2 * 2
                            hdr = json.dumps({"w": {"dtype": "F16", "shape": shape, "data_offsets": [0, byte_len]}}, separators=(",", ":")).encode("utf-8")
                            (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * byte_len)

                    fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(  # type: ignore[attr-defined]
                        from_pretrained=lambda *a, **kw: k_captured.setdefault("model_kw", kw) and KModel()
                    )
                    fake_peft.prepare_model_for_kbit_training = lambda m, **kw: k_captured.setdefault("kbit_kw", kw) and m  # type: ignore[attr-defined]
                    fake_trl.SFTConfig = lambda **kw: k_captured.setdefault("sft_kw", kw) or kw  # type: ignore[attr-defined]
                    fake_trl.SFTTrainer = lambda *, model, **kw: types.SimpleNamespace(model=model, train=lambda: None)  # type: ignore[attr-defined]
                    kmod._run_kaggle_qlora_training(
                        kmod.KaggleByoLoraConfig(output_dir=str(tmp_path / "k_wave3")),
                        [{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "{}"}]}],
                    )
                    self.assertEqual(k_captured["model_kw"]["attn_implementation"], "sdpa")
                    self.assertEqual(k_captured["kbit_kw"]["gradient_checkpointing_kwargs"], {"use_reentrant": False})
                    self.assertTrue(k_captured["sft_kw"]["packing"])
                    self.assertEqual(k_captured["sft_kw"]["gradient_checkpointing_kwargs"], {"use_reentrant": False})
                    self.assertEqual(k_captured["sft_kw"]["dataloader_num_workers"], 2)
                    self.assertTrue(k_captured["sft_kw"]["dataloader_pin_memory"])
                finally:
                    sys.modules.pop("train_mistral_wave3", None)
        finally:
            modal_mod.Path = orig_path_cls
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

        # 4. Concurrent synth_teacher + HTTP/1.1 connection pooling preserves deterministic order
        seen_ports: set[int] = set()
        port_lock = threading.Lock()

        class PoolTeacherHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                with port_lock:
                    seen_ports.add(self.client_address[1])
                user_text = next((m["content"] for m in req.get("messages", []) if m.get("role") == "user"), "")
                reply_obj = {"ok": True, "echo": user_text[:20]}
                payload = json.dumps(
                    {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(reply_obj, ensure_ascii=False)}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        pool_srv = ThreadingHTTPServer(("127.0.0.1", 0), PoolTeacherHandler)
        threading.Thread(target=pool_srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{pool_srv.server_port}/v1/chat/completions"
            with PooledHttpClient(timeout_s=10.0) as client:
                for _ in range(4):
                    r = client.post_json(url, {"messages": [{"role": "user", "content": "ping"}]})
                    self.assertIn("choices", r)
            self.assertEqual(len(seen_ports), 1)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                seeds = [
                    {
                        "id": f"conc-{i}",
                        "task_type": "json_extract",
                        "messages": [{"role": "user", "content": f"Prompt unique item #{i} for concurrency"}],
                        "json_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                        "should_abstain": False,
                    }
                    for i in range(6)
                ]
                seeds_file = tmp_path / "conc_seeds.jsonl"
                write_jsonl(seeds_file, seeds)
                res_conc = synthesize_datasets(
                    held_out_path=HELD_OUT_JSONL,
                    out_dir=tmp_path / "conc_out",
                    seeds_path=seeds_file,
                    teacher_url=f"http://127.0.0.1:{pool_srv.server_port}/v1",
                    concurrency=3,
                    dry_run=False,
                )
                self.assertEqual(res_conc["sft_count"], 6)
                sft_loaded = load_jsonl(res_conc["sft_path"])
                self.assertEqual([r["id"] for r in sft_loaded], [f"conc-{i}" for i in range(6)])
        finally:
            pool_srv.shutdown()
            pool_srv.server_close()


if __name__ == "__main__":
    unittest.main()
