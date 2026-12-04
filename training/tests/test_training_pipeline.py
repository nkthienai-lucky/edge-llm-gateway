"""Offline unit tests for the M3 training & data synthesis pipeline (stdlib unittest)."""

from __future__ import annotations

import importlib
import inspect
import json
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
    _validate_seed_output,
    main as synth_main,
    strip_vietnamese_diacritics,
    synthesize_datasets,
)
from gw_train.train_modal_bf16_dpo import (
    CF_BYO_LORA_MAX_BYTES,
    ModalTrainingConfig,
    _train_bf16_sft_and_dpo_remote,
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
        try:
            reloaded = importlib.reload(modal_mod)
            app_obj, fn_obj, _, _ = reloaded.create_modal_app()
            self.assertEqual(app_obj.name, "gw-train-bf16-dpo")
            self.assertEqual(fn_obj.__qualname__, "run_bf16_dpo_job")
            self.assertNotIn("<locals>", fn_obj.__qualname__)
        finally:
            if prev is None:
                sys.modules.pop("modal", None)
            else:
                sys.modules["modal"] = prev
            importlib.reload(modal_mod)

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



if __name__ == "__main__":
    unittest.main()
