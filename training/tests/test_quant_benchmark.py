"""Unit tests for Task 5: Quantization Lab & Benchmark Matrix (`gw_train.quant_benchmark`)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gw_train.common import load_jsonl, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
HELD_OUT_PATH = REPO_ROOT / "eval" / "held_out.jsonl"
BASELINE_PATH = REPO_ROOT / "eval" / "baseline.json"

VALID_QUANTIZATIONS = {
    "unquantized_lora",
    "nvfp4",
    "gguf_dynamic_2_0",
    "gguf_q4_k_m",
    "gguf_iq3_s",
    "awq_4bit",
    "fp8",
    "fp16",
}
VALID_SERVING_TARGETS = {"cf-byo-lora", "modal-vllm", "local-llama-server"}
VALID_MODEL_METHODS = {"qlora_sft", "bf16_lora_sft", "dpo", "grpo"}
MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def _oracle_openai_response(row: dict[str, Any], *, perturb_field: bool = False, invalid_json: bool = False) -> dict[str, Any]:
    """Build an OpenAI /v1/chat/completions response dict for a held-out row."""
    task_type = row.get("task_type") or "json_extract"
    should_abstain = bool(row.get("should_abstain", False))

    if task_type == "tool_call":
        if should_abstain:
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "Insufficient required parameters to invoke any tool.",
                "tool_calls": [],
            }
        else:
            expected_tc = dict(row["expected_tool_call"])
            args = dict(expected_tc.get("arguments") or {})
            if perturb_field and args:
                first_key = next(iter(args))
                if isinstance(args[first_key], str):
                    args[first_key] = f"{args[first_key]}_perturbed"
                elif isinstance(args[first_key], (int, float)) and not isinstance(args[first_key], bool):
                    args[first_key] = args[first_key] + 1
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{row['id']}",
                        "type": "function",
                        "function": {
                            "name": expected_tc["name"],
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
            }
    else:
        if invalid_json:
            message = {
                "role": "assistant",
                "content": "{not_valid_json",
            }
        else:
            expected_json = dict(row["expected_json"])
            if perturb_field and not should_abstain:
                for key, val in list(expected_json.items()):
                    if isinstance(val, str):
                        expected_json[key] = f"{val}_perturbed"
                        break
                    if isinstance(val, int) and not isinstance(val, bool):
                        expected_json[key] = val + 1
                        break
            message = {
                "role": "assistant",
                "content": json.dumps(expected_json, ensure_ascii=False),
            }

    return {
        "id": f"chatcmpl-{row['id']}",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 64, "completion_tokens": 24, "total_tokens": 88},
    }


def _start_mock_variant_server(
    rows: list[dict[str, Any]],
    *,
    perturb_ids: set[str] | None = None,
    invalid_ids: set[str] | None = None,
    delay_s: float = 0.0,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start a local OpenAI-compatible HTTP mock server keyed by user message text."""
    perturb_set = perturb_ids or set()
    invalid_set = invalid_ids or set()

    response_by_user_prompt: dict[str, dict[str, Any]] = {}
    for row in rows:
        user_text = next(
            (m["content"] for m in row.get("messages", []) if m.get("role") == "user"),
            "",
        )
        row_id = row["id"]
        response_by_user_prompt[user_text] = _oracle_openai_response(
            row,
            perturb_field=(row_id in perturb_set),
            invalid_json=(row_id in invalid_set),
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            req_json = json.loads(body)
            user_text = ""
            for msg in req_json.get("messages", []):
                if msg.get("role") == "user":
                    user_text = msg.get("content", "")
                    break

            if delay_s > 0:
                time.sleep(delay_s)

            resp_payload = response_by_user_prompt.get(user_text)
            if resp_payload is None:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error":"unknown prompt"}')
                return

            encoded = json.dumps(resp_payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}/v1"


class QuantBenchmarkTests(unittest.TestCase):
    """Tests for Quantization Lab matrix, hard regression gate, and admin payloads."""

    def test_eval_http_matrix_metrics_against_held_out(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            run_quantization_benchmark,
        )

        rows = load_jsonl(HELD_OUT_PATH)
        self.assertEqual(len(rows), 44)

        # Pick 1 non-abstaining json_extract row to perturb (5 fields -> row F1 = 0.80,
        # average drop across 44 rows = 0.20 / 44 = 0.0045 <= 0.02, schema still passes).
        perturb_one = {"ho-vn-json-01"}

        servers: list[tuple[ThreadingHTTPServer, threading.Thread]] = []
        try:
            srv_fp16, th_fp16, url_fp16 = _start_mock_variant_server(rows)
            servers.append((srv_fp16, th_fp16))

            srv_nvfp4, th_nvfp4, url_nvfp4 = _start_mock_variant_server(
                rows, perturb_ids=perturb_one, delay_s=0.004
            )
            servers.append((srv_nvfp4, th_nvfp4))

            srv_gguf, th_gguf, url_gguf = _start_mock_variant_server(
                rows, perturb_ids={"ho-vn-json-01", "ho-vn-json-02"}
            )
            servers.append((srv_gguf, th_gguf))

            srv_awq, th_awq, url_awq = _start_mock_variant_server(rows, perturb_ids=perturb_one)
            servers.append((srv_awq, th_awq))

            srv_fp8, th_fp8, url_fp8 = _start_mock_variant_server(rows)
            servers.append((srv_fp8, th_fp8))

            targets = [
                BenchmarkVariantTarget(variant="fp16", endpoint_url=url_fp16, model="qwen35-4b-fp16"),
                BenchmarkVariantTarget(variant="nvfp4", endpoint_url=url_nvfp4, model="qwen35-4b-nvfp4"),
                BenchmarkVariantTarget(
                    variant="gguf_dynamic_2_0",
                    endpoint_url=url_gguf,
                    model="qwen35-4b-q4_k_m.gguf",
                ),
                BenchmarkVariantTarget(variant="awq_4bit", endpoint_url=url_awq, model="qwen35-4b-awq"),
                BenchmarkVariantTarget(variant="fp8", endpoint_url=url_fp8, model="qwen35-4b-fp8"),
            ]

            report = run_quantization_benchmark(
                held_out_path=HELD_OUT_PATH,
                targets=targets,
                baseline_path=BASELINE_PATH,
            )
        finally:
            for srv, th in servers:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

        self.assertTrue(report["gate_passed"])
        self.assertEqual(report["eval_dataset_sha256"], sha256_file(HELD_OUT_PATH))
        self.assertEqual(len(report["variants"]), 5)

        by_variant = {item["variant"]: item for item in report["variants"]}
        fp16 = by_variant["fp16"]
        self.assertEqual(fp16["schema_pass_rate"], 1.0)
        self.assertEqual(fp16["field_f1"], 1.0)
        self.assertEqual(fp16["abstention_accuracy"], 1.0)
        self.assertEqual(fp16["delta_f1_vs_fp16"], 0.0)

        nvfp4 = by_variant["nvfp4"]
        self.assertEqual(nvfp4["schema_pass_rate"], 1.0)
        self.assertEqual(nvfp4["abstention_accuracy"], 1.0)
        self.assertAlmostEqual(
            nvfp4["delta_f1_vs_fp16"],
            round(fp16["field_f1"] - nvfp4["field_f1"], 4),
            places=4,
        )
        self.assertGreater(nvfp4["delta_f1_vs_fp16"], 0.0)
        self.assertLessEqual(nvfp4["delta_f1_vs_fp16"], 0.02)
        self.assertGreater(nvfp4["p95_ttft_ms"], 0.0)
        self.assertGreater(nvfp4["tokens_per_sec"], 0.0)

        gguf = by_variant["gguf_dynamic_2_0"]
        self.assertGreater(gguf["delta_f1_vs_fp16"], nvfp4["delta_f1_vs_fp16"])
        self.assertLessEqual(gguf["delta_f1_vs_fp16"], 0.02)

    def test_hard_gate_rejects_f1_drop_over_2pct_and_schema_under_95pct(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            evaluate_quantization_gate,
            main as qb_main,
            run_quantization_benchmark,
        )

        # Direct gate boundary checks
        pass_ok, pass_reasons = evaluate_quantization_gate(
            variant="nvfp4",
            quantization="nvfp4",
            schema_pass_rate=0.95,
            delta_f1_vs_fp16=0.02,
        )
        self.assertTrue(pass_ok, pass_reasons)

        drop_fail, drop_reasons = evaluate_quantization_gate(
            variant="nvfp4",
            quantization="nvfp4",
            schema_pass_rate=0.98,
            delta_f1_vs_fp16=0.03,
        )
        self.assertFalse(drop_fail)
        self.assertTrue(any("0.02" in r for r in drop_reasons))

        schema_fail, schema_reasons = evaluate_quantization_gate(
            variant="awq_4bit",
            quantization="awq_4bit",
            schema_pass_rate=0.94,
            delta_f1_vs_fp16=0.005,
        )
        self.assertFalse(schema_fail)
        self.assertTrue(any("0.95" in r for r in schema_reasons))

        # End-to-end HTTP server verification for both failure modes and CLI exit code 1
        rows = load_jsonl(HELD_OUT_PATH)
        # 7 perturbed non-abstaining json_extract rows (each loses ~0.20 F1 -> ~0.0318 > 0.02 drop)
        drop_ids = {f"ho-vn-json-0{i}" for i in range(1, 8)}
        # 3 invalid JSON rows -> 41/44 = 0.9318 < 0.95 schema_pass_rate
        invalid_ids = {"ho-vn-json-01", "ho-vn-json-02", "ho-vn-json-03"}

        servers: list[tuple[ThreadingHTTPServer, threading.Thread]] = []
        try:
            s1, t1, u1 = _start_mock_variant_server(rows)
            s2, t2, u2 = _start_mock_variant_server(rows, perturb_ids=drop_ids)
            s3, t3, u3 = _start_mock_variant_server(rows, invalid_ids=invalid_ids)
            servers.extend([(s1, t1), (s2, t2), (s3, t3)])

            report = run_quantization_benchmark(
                held_out_path=HELD_OUT_PATH,
                targets=[
                    BenchmarkVariantTarget(variant="fp16", endpoint_url=u1, model="fp16"),
                    BenchmarkVariantTarget(variant="nvfp4", endpoint_url=u2, model="nvfp4-bad-f1"),
                    BenchmarkVariantTarget(variant="awq_4bit", endpoint_url=u3, model="awq-bad-schema"),
                ],
                baseline_path=BASELINE_PATH,
            )

            self.assertFalse(report["gate_passed"])
            self.assertEqual(set(report["failed_variants"]), {"nvfp4", "awq_4bit"})

            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "targets.json"
                cfg_path.write_text(
                    json.dumps(
                        [
                            {"variant": "fp16", "endpoint_url": u1, "model": "fp16"},
                            {"variant": "nvfp4", "endpoint_url": u2, "model": "nvfp4-bad-f1"},
                        ]
                    ),
                    encoding="utf-8",
                )
                out_json = Path(tmpdir) / "report.json"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exit_code = qb_main(
                        [
                            "--held-out",
                            str(HELD_OUT_PATH),
                            "--baseline",
                            str(BASELINE_PATH),
                            "--targets-json",
                            str(cfg_path),
                            "--out-json",
                            str(out_json),
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(exit_code, 1)
                written = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertFalse(written["gate_passed"])

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    no_fail_code = qb_main(
                        [
                            "--held-out",
                            str(HELD_OUT_PATH),
                            "--baseline",
                            str(BASELINE_PATH),
                            "--targets-json",
                            str(cfg_path),
                            "--format",
                            "json",
                            "--no-fail-on-gate",
                        ]
                    )
                self.assertEqual(no_fail_code, 0)
        finally:
            for srv, th in servers:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

    def test_markdown_table_and_model_versions_payload_schema(self) -> None:
        from gw_train.quant_benchmark import DOCUMENTED_VARIANTS, run_quantization_benchmark

        report = run_quantization_benchmark(
            held_out_path=HELD_OUT_PATH,
            baseline_path=BASELINE_PATH,
            dry_run=True,
        )

        markdown = report["markdown_table"]
        for expected_header in (
            "Variant",
            "Quantization",
            "Target",
            "Schema Pass %",
            "Field F1",
            "Delta F1 vs FP16",
            "Abstain Acc",
            "P95 TTFT ms",
            "tok/s",
            "Gate",
        ):
            self.assertIn(expected_header, markdown)

        for variant_key in DOCUMENTED_VARIANTS:
            self.assertIn(variant_key, markdown)
        self.assertIn("PASS", markdown)

        model_versions = report["model_versions"]
        self.assertEqual(len(model_versions), len(DOCUMENTED_VARIANTS))

        required_fields = {
            "id",
            "base_model",
            "method",
            "quantization",
            "serving_target",
            "artifact_uri",
            "artifact_sha256",
            "eval_dataset_sha256",
            "schema_pass_rate",
            "field_f1",
            "abstention_accuracy",
            "p95_ttft_ms",
            "teacher_field_f1",
            "status",
        }

        expected_eval_sha = sha256_file(HELD_OUT_PATH)
        for payload in model_versions:
            self.assertEqual(set(payload.keys()), required_fields)
            self.assertRegex(payload["id"], MODEL_ID_RE)
            self.assertTrue(payload["base_model"].strip())
            self.assertIn(payload["method"], VALID_MODEL_METHODS)
            self.assertIn(payload["quantization"], VALID_QUANTIZATIONS)
            self.assertIn(payload["serving_target"], VALID_SERVING_TARGETS)
            self.assertTrue(payload["artifact_uri"].strip())
            self.assertRegex(payload["artifact_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(payload["eval_dataset_sha256"], expected_eval_sha)
            self.assertGreaterEqual(payload["schema_pass_rate"], 0.0)
            self.assertLessEqual(payload["schema_pass_rate"], 1.0)
            self.assertGreaterEqual(payload["field_f1"], 0.0)
            self.assertLessEqual(payload["field_f1"], 1.0)
            self.assertGreaterEqual(payload["abstention_accuracy"], 0.0)
            self.assertLessEqual(payload["abstention_accuracy"], 1.0)
            self.assertIsInstance(payload["p95_ttft_ms"], int)
            self.assertNotIsInstance(payload["p95_ttft_ms"], bool)
            self.assertGreaterEqual(payload["p95_ttft_ms"], 0)
            self.assertEqual(payload["teacher_field_f1"], 0.9)
            self.assertEqual(payload["status"], "candidate")

    def test_dry_run_cli_exits_zero_offline_and_command_builders(self) -> None:
        from gw_train.quant_benchmark import (
            build_llama_quantize_command,
            build_llama_server_command,
        )

        q_cmd = build_llama_quantize_command(
            "model-f16.gguf",
            "model-dynamic-q4_k_m.gguf",
            imatrix_path="imatrix.dat",
        )
        self.assertEqual(
            q_cmd,
            [
                "llama-quantize",
                "--imatrix",
                "imatrix.dat",
                "model-f16.gguf",
                "model-dynamic-q4_k_m.gguf",
                "Q4_K_M",
            ],
        )

        s_cmd = build_llama_server_command("model-dynamic-q4_k_m.gguf", port=8089, n_gpu_layers=33)
        self.assertEqual(
            s_cmd,
            [
                "llama-server",
                "-m",
                "model-dynamic-q4_k_m.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8089",
                "-c",
                "4096",
                "-ngl",
                "33",
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
            ],
        )

        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "training" / "src")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "quant_report.json"
            out_md = Path(tmpdir) / "quant_report.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gw_train.quant_benchmark",
                    "--dry-run",
                    "--held-out",
                    str(HELD_OUT_PATH),
                    "--baseline",
                    str(BASELINE_PATH),
                    "--out-json",
                    str(out_json),
                    "--out-markdown",
                    str(out_md),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertIn("| Variant |", proc.stdout)
            self.assertIn('"gate_passed": true', proc.stdout)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["eval_dataset_sha256"], sha256_file(HELD_OUT_PATH))
            self.assertEqual(len(report["variants"]), 6)
            self.assertEqual(len(report["model_versions"]), 6)

    def test_edge_cases_missing_fp16_bool_nan_negatives_and_http_errors(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            build_model_version_payload,
            eval_variant_http,
            eval_variant_predictions,
            evaluate_quantization_gate,
            run_quantization_benchmark,
        )

        # 1. Missing FP16 baseline fails gate & CLI returns exit code 1
        no_fp16 = run_quantization_benchmark(
            held_out_path=HELD_OUT_PATH,
            targets=[BenchmarkVariantTarget(variant="nvfp4")],
            baseline_path=BASELINE_PATH,
            dry_run=True,
        )
        self.assertFalse(no_fp16["gate_passed"])
        self.assertIsNone(no_fp16["variants"][0]["delta_f1_vs_fp16"])
        self.assertEqual(no_fp16["failed_variants"], ["nvfp4"])

        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "training" / "src")
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gw_train.quant_benchmark",
                "--dry-run",
                "--held-out",
                str(HELD_OUT_PATH),
                "--variants",
                "nvfp4",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)

        # 2. NaN / Inf / bool / negative values rejected loudly
        for bad in (float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                evaluate_quantization_gate(
                    variant="nvfp4",
                    quantization="nvfp4",
                    schema_pass_rate=bad,  # type: ignore[arg-type]
                    delta_f1_vs_fp16=0.0,
                )
            with self.assertRaises(ValueError):
                evaluate_quantization_gate(
                    variant="nvfp4",
                    quantization="nvfp4",
                    schema_pass_rate=1.0,
                    delta_f1_vs_fp16=bad,  # type: ignore[arg-type]
                )

        rows = load_jsonl(HELD_OUT_PATH)[:2]
        with self.assertRaises(ValueError):
            eval_variant_predictions([], [])
        with self.assertRaises(ValueError):
            eval_variant_predictions(rows, [_oracle_openai_response(r) for r in rows], latencies_ms=[-1.0, 5.0])
        with self.assertRaises(ValueError):
            eval_variant_predictions(rows, [_oracle_openai_response(r) for r in rows], p95_ttft_ms=-5.0)
        with self.assertRaises(ValueError):
            eval_variant_predictions(rows, [_oracle_openai_response(r) for r in rows], tokens_per_sec=True)  # type: ignore[arg-type]

        valid_sha = "a" * 64
        valid_payload_kwargs = {
            "model_id": "mv-ok-nvfp4",
            "base_model": "Qwen/Qwen3.5-4B",
            "method": "bf16_lora_sft",
            "quantization": "nvfp4",
            "serving_target": "local-llama-server",
            "artifact_uri": "r2://m/a",
            "artifact_sha256": valid_sha,
            "eval_dataset_sha256": valid_sha,
            "schema_pass_rate": 1.0,
            "field_f1": 0.95,
            "abstention_accuracy": 1.0,
            "p95_ttft_ms": 100,
            "teacher_field_f1": 0.9,
        }
        for bad_override in (
            {"model_id": "bad\nid"},
            {"p95_ttft_ms": -10},
            {"artifact_uri": " "},
            {"eval_dataset_sha256": "short"},
            {"schema_pass_rate": 1.5},
        ):
            with self.assertRaises(ValueError):
                build_model_version_payload(**{**valid_payload_kwargs, **bad_override})  # type: ignore[arg-type]

        # 3. HTTP error + invalid predicted_ms + http_errors field surfaced in report
        class _BadHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"not-json")

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _BadHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            err_report = run_quantization_benchmark(
                held_out_path=HELD_OUT_PATH,
                targets=[BenchmarkVariantTarget(variant="nvfp4", endpoint_url=url)],
                fp16_field_f1_override=0.95,
                limit=2,
            )
            self.assertFalse(err_report["gate_passed"])
            self.assertEqual(err_report["variants"][0]["http_errors"], 2)
            with self.assertRaises(ValueError):
                eval_variant_http([], url, model="test")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fp16_gate_bypasses_limit_artifact_path_redirects_and_predicted_ms(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            _resolve_artifact_sha256,
            eval_variant_http,
            evaluate_quantization_gate,
            run_quantization_benchmark,
        )

        # 1. FP16 itself must satisfy schema_pass_rate >= 0.95, errors == 0, http_errors == 0
        ok_fp16, reasons_ok = evaluate_quantization_gate(
            variant="fp16",
            quantization="fp16",
            schema_pass_rate=0.95,
            delta_f1_vs_fp16=None,
        )
        self.assertTrue(ok_fp16, reasons_ok)

        bad_fp16_schema, reasons_schema = evaluate_quantization_gate(
            variant="fp16",
            quantization="fp16",
            schema_pass_rate=0.90,
            delta_f1_vs_fp16=0.0,
        )
        self.assertFalse(bad_fp16_schema)
        self.assertTrue(any("0.95" in r for r in reasons_schema))

        bad_fp16_err, reasons_err = evaluate_quantization_gate(
            variant="fp16",
            quantization="fp16",
            schema_pass_rate=1.0,
            delta_f1_vs_fp16=0.0,
            errors=1,
        )
        self.assertFalse(bad_fp16_err)
        self.assertTrue(any("errors" in r for r in reasons_err))

        bad_fp16_http, reasons_http = evaluate_quantization_gate(
            variant="fp16",
            quantization="fp16",
            schema_pass_rate=1.0,
            delta_f1_vs_fp16=0.0,
            http_errors=1,
        )
        self.assertFalse(bad_fp16_http)
        self.assertTrue(any("http_errors" in r for r in reasons_http))

        # 2. Mismatched variant/quantization ("nvfp4" + "fp16") must NOT bypass delta_f1 check
        bypass_blocked, reasons_bypass = evaluate_quantization_gate(
            variant="nvfp4",
            quantization="fp16",
            schema_pass_rate=1.0,
            delta_f1_vs_fp16=0.05,
        )
        self.assertFalse(bypass_blocked)
        self.assertTrue(any("delta_f1_vs_fp16" in r for r in reasons_bypass))

        # 3. Failing FP16 baseline must fail gate and NOT record fp16_field_f1
        rows = load_jsonl(HELD_OUT_PATH)
        invalid_ids = {"ho-vn-json-01", "ho-vn-json-02", "ho-vn-json-03"}
        srv_bad_fp16, th_bad_fp16, url_bad_fp16 = _start_mock_variant_server(rows, invalid_ids=invalid_ids)
        srv_good_nvfp4, th_good_nvfp4, url_good_nvfp4 = _start_mock_variant_server(rows)
        try:
            bad_fp16_report = run_quantization_benchmark(
                held_out_path=HELD_OUT_PATH,
                targets=[
                    BenchmarkVariantTarget(variant="fp16", endpoint_url=url_bad_fp16),
                    BenchmarkVariantTarget(variant="nvfp4", endpoint_url=url_good_nvfp4),
                ],
                baseline_path=BASELINE_PATH,
            )
            self.assertFalse(bad_fp16_report["gate_passed"])
            self.assertIsNone(bad_fp16_report["fp16_field_f1"])
            self.assertEqual(set(bad_fp16_report["failed_variants"]), {"fp16", "nvfp4"})
        finally:
            srv_bad_fp16.shutdown()
            srv_bad_fp16.server_close()
            th_bad_fp16.join(timeout=2)
            srv_good_nvfp4.shutdown()
            srv_good_nvfp4.server_close()
            th_good_nvfp4.join(timeout=2)

        # 4. limit rejects bool & <= 0; missing explicit artifact_path raises FileNotFoundError/ValueError
        for bad_limit in (True, False, 0, -1):
            with self.assertRaises(ValueError):
                run_quantization_benchmark(
                    held_out_path=HELD_OUT_PATH,
                    limit=bad_limit,  # type: ignore[arg-type]
                    dry_run=True,
                )
        with self.assertRaises(FileNotFoundError):
            _resolve_artifact_sha256("/nonexistent/model.gguf", "r2://models/x", "seed")
        with self.assertRaises(ValueError):
            _resolve_artifact_sha256("   ", "r2://models/x", "seed")

        # 5. eval_variant_http rejects non-loopback http:// and catches redirects without leaking Bearer
        with self.assertRaises(ValueError):
            eval_variant_http(rows[:1], "http://remote.example.com/v1", model="m")

        redirect_seen_auth: list[str | None] = []

        class _RedirectAndTimingsHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path.startswith("/redir"):
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:1/leak")
                    self.end_headers()
                    return
                if self.path.startswith("/target"):
                    redirect_seen_auth.append(self.headers.get("Authorization"))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return

                row0 = rows[0]
                payload = _oracle_openai_response(row0)
                if self.path.startswith("/valid_ms"):
                    payload["usage"]["completion_tokens"] = 50
                    payload["timings"] = {"predicted_ms": 250.0}
                elif self.path.startswith("/invalid_ms"):
                    payload["usage"]["completion_tokens"] = 10
                    payload["timings"] = {"predicted_ms": -5.0}
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectAndTimingsHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            redir_metrics = eval_variant_http(
                rows[:1],
                f"{base}/redir/v1",
                model="test",
                api_key="secret-bearer",
            )
            self.assertEqual(redir_metrics["http_errors"], 1)
            self.assertEqual(redir_metrics["errors"], 1)
            self.assertEqual(redirect_seen_auth, [])

            valid_ms_metrics = eval_variant_http(rows[:1], f"{base}/valid_ms/v1", model="test")
            self.assertEqual(valid_ms_metrics["tokens_per_sec"], 200.0)

            invalid_ms_metrics = eval_variant_http(rows[:1], f"{base}/invalid_ms/v1", model="test")
            self.assertGreater(invalid_ms_metrics["tokens_per_sec"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_extra_body_json_cli_forwards_chat_template_kwargs_and_validates(self) -> None:
        from gw_train.quant_benchmark import main as qb_main

        rows = load_jsonl(HELD_OUT_PATH)[:2]
        seen_bodies: list[dict[str, Any]] = []
        resp_by_prompt = {
            next(m["content"] for m in r["messages"] if m["role"] == "user"): _oracle_openai_response(r)
            for r in rows
        }

        class CaptureHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_bodies.append(req_json)
                user_text = next(
                    (m["content"] for m in req_json.get("messages", []) if m.get("role") == "user"),
                    "",
                )
                payload = resp_by_prompt[user_text]
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/v1"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = qb_main(
                    [
                        "--held-out",
                        str(HELD_OUT_PATH),
                        "--baseline",
                        str(BASELINE_PATH),
                        "--endpoint",
                        url,
                        "--model",
                        "Qwen/Qwen3.5-4B",
                        "--variants",
                        "fp16",
                        "--limit",
                        "2",
                        "--extra-body-json",
                        '{"chat_template_kwargs":{"enable_thinking":false}}',
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_bodies), 2)
            for body in seen_bodies:
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

            # Also merges cleanly with --targets-json
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "targets.json"
                cfg_path.write_text(
                    json.dumps([{"variant": "fp16", "endpoint_url": url, "model": "qwen35-4b"}]),
                    encoding="utf-8",
                )
                seen_bodies.clear()
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = qb_main(
                        [
                            "--held-out",
                            str(HELD_OUT_PATH),
                            "--targets-json",
                            str(cfg_path),
                            "--limit",
                            "1",
                            "--extra-body-json",
                            '{"chat_template_kwargs":{"enable_thinking":false}}',
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                self.assertEqual(seen_bodies[0]["chat_template_kwargs"], {"enable_thinking": False})

            # Rejects malformed, non-object, or protected-key --extra-body-json
            for bad_extra in (
                '["not-an-object"]',
                "{not-json",
                '{"model":"override"}',
                '{"messages":[]}',
                '{"stream":true}',
                '{"response_format":{"type":"text"}}',
                '{"tools":[]}',
            ):
                with self.assertRaises(ValueError):
                    qb_main(["--dry-run", "--held-out", str(HELD_OUT_PATH), "--extra-body-json", bad_extra])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_protected_extra_body_targets_empty_and_unrounded_delta_f1_gate(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            _PROTECTED_EVAL_PAYLOAD_KEYS,
            _build_eval_payload,
            _load_targets_from_json,
            _parse_extra_body_json,
            eval_variant_http,
            run_quantization_benchmark,
        )

        rows = load_jsonl(HELD_OUT_PATH)[:1]
        self.assertEqual(
            _PROTECTED_EVAL_PAYLOAD_KEYS,
            frozenset({"model", "messages", "stream", "response_format", "tools"}),
        )

        for key in sorted(_PROTECTED_EVAL_PAYLOAD_KEYS):
            bad_obj = {key: "hijack"}
            with self.assertRaises(ValueError):
                _parse_extra_body_json(json.dumps(bad_obj))
            with self.assertRaises(ValueError):
                _build_eval_payload(rows[0], "m", extra_body=bad_obj)
            with self.assertRaises(ValueError):
                eval_variant_http(rows, "http://127.0.0.1:1/v1", model="m", extra_body=bad_obj)
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "bad_targets.json"
                cfg_path.write_text(
                    json.dumps([{"variant": "fp16", "extra_body": bad_obj}]),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    _load_targets_from_json(cfg_path)

        with self.assertRaises(ValueError):
            _build_eval_payload(rows[0], "m", extra_body=["not-a-mapping"])  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "bad_type_targets.json"
            cfg_path.write_text(
                json.dumps([{"variant": "fp16", "extra_body": "not-a-mapping"}]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _load_targets_from_json(cfg_path)

        # targets=[] must raise ValueError instead of silently falling back to defaults
        with self.assertRaises(ValueError):
            run_quantization_benchmark(held_out_path=HELD_OUT_PATH, targets=[], dry_run=True)

        # Unrounded delta_f1 > 0.02 (0.02004 rounds to 0.0200) must fail the hard gate
        # On 44 rows with all exact dry-run predictions except 0 perturbations, fp16_field_f1_override=1.02004
        # isn't valid (<=1.0), so perturb 1 row on 5-field ho-vn-json-01? Even simpler:
        # Use limit=5 where 1 perturbed 5-field row yields field_f1 = (4 + 0.8) / 5 = 0.9600,
        # and set fp16_field_f1_override = 0.98004 -> raw delta = 0.02004 (rounds to 0.0200).
        all_rows = load_jsonl(HELD_OUT_PATH)
        srv, th, url = _start_mock_variant_server(all_rows[:5], perturb_ids={"ho-vn-json-01"})
        try:
            gate_report = run_quantization_benchmark(
                held_out_path=HELD_OUT_PATH,
                targets=[BenchmarkVariantTarget(variant="nvfp4", endpoint_url=url, model="nvfp4")],
                fp16_field_f1_override=0.98004,
                limit=5,
            )
            self.assertFalse(gate_report["gate_passed"])
            self.assertEqual(gate_report["failed_variants"], ["nvfp4"])
            self.assertEqual(gate_report["variants"][0]["field_f1"], 0.96)
            self.assertEqual(gate_report["variants"][0]["delta_f1_vs_fp16"], 0.02)
            self.assertTrue(any("delta_f1_vs_fp16" in r for r in gate_report["variants"][0]["gate_reasons"]))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_llama_server_extended_flags_and_nvfp4_sm120_recipe(self) -> None:
        from gw_train.quant_benchmark import (
            BenchmarkVariantTarget,
            _variant_commands,
            build_llama_server_command,
            resolve_variant_spec,
        )

        # Default emits -ctk q8_0 -ctv q8_0
        default_cmd = build_llama_server_command("model.gguf")
        self.assertEqual(default_cmd[default_cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(default_cmd[default_cmd.index("-ctv") + 1], "q8_0")

        # Extended hardware tuning flags
        tuned_cmd = build_llama_server_command(
            "model.gguf",
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            n_cpu_moe=4,
            threads=8,
            batch_size=512,
            ubatch_size=256,
            parallel=2,
            mmap=False,
        )
        self.assertEqual(tuned_cmd[tuned_cmd.index("-ctk") + 1], "q4_0")
        self.assertEqual(tuned_cmd[tuned_cmd.index("-ctv") + 1], "q4_0")
        self.assertEqual(tuned_cmd[tuned_cmd.index("--n-cpu-moe") + 1], "4")
        self.assertEqual(tuned_cmd[tuned_cmd.index("-t") + 1], "8")
        self.assertEqual(tuned_cmd[tuned_cmd.index("-b") + 1], "512")
        self.assertEqual(tuned_cmd[tuned_cmd.index("-ub") + 1], "256")
        self.assertEqual(tuned_cmd[tuned_cmd.index("-np") + 1], "2")
        self.assertIn("--no-mmap", tuned_cmd)

        mmap_cmd = build_llama_server_command("model.gguf", cache_type_k=None, cache_type_v=None, mmap=True)
        self.assertNotIn("-ctk", mmap_cmd)
        self.assertNotIn("-ctv", mmap_cmd)
        self.assertIn("--mmap", mmap_cmd)

        with self.assertRaises(ValueError):
            build_llama_server_command("model.gguf", threads=0)
        with self.assertRaises(ValueError):
            build_llama_server_command("model.gguf", n_cpu_moe=-1)
        with self.assertRaises(ValueError):
            build_llama_server_command("model.gguf", mmap="yes")  # type: ignore[arg-type]

        # NVFP4 sm_120 recipe entry in _variant_commands()
        nvfp4_cmds = _variant_commands(
            resolve_variant_spec("nvfp4"),
            BenchmarkVariantTarget(variant="nvfp4", artifact_path="training/artifacts/qwen35-4b-nvfp4"),
        )
        self.assertIn("nvfp4_quantize", nvfp4_cmds)
        self.assertIn("nvfp4_sm120_serve", nvfp4_cmds)
        serve_cmd = nvfp4_cmds["nvfp4_sm120_serve"]
        self.assertIn("TORCH_CUDA_ARCH_LIST=12.0", serve_cmd)
        self.assertIn("modelopt_fp4", serve_cmd)
        self.assertIn("--language-model-only", serve_cmd)
        self.assertIn("--enable-prefix-caching", serve_cmd)
        self.assertEqual(serve_cmd[serve_cmd.index("--mamba-cache-mode") + 1], "align")
        self.assertEqual(serve_cmd[serve_cmd.index("--block-size") + 1], "32")
        self.assertNotIn("--calculate-kv-scales", serve_cmd)

        # GGUF Dynamic 2.0 uses UD-Q4_K_XL while gguf_q4_k_m keeps Q4_K_M
        dyn_cmds = _variant_commands(
            resolve_variant_spec("gguf_dynamic_2_0"),
            BenchmarkVariantTarget(variant="gguf_dynamic_2_0"),
        )
        self.assertEqual(dyn_cmds["llama_quantize"][-1], "UD-Q4_K_XL")
        q4km_cmds = _variant_commands(
            resolve_variant_spec("gguf_q4_k_m"),
            BenchmarkVariantTarget(variant="gguf_q4_k_m"),
        )
        self.assertEqual(q4km_cmds["llama_quantize"][-1], "Q4_K_M")

    def test_streaming_ttft_tpot_max_tokens_and_concurrency(self) -> None:
        from gw_train.quant_benchmark import eval_variant_http, main as qb_main

        rows = load_jsonl(HELD_OUT_PATH)[:4]
        seen_payloads: list[dict[str, Any]] = []
        seen_lock = threading.Lock()
        client_ports: set[int] = set()

        resp_by_prompt = {
            next(m["content"] for m in r["messages"] if m["role"] == "user"): _oracle_openai_response(r)
            for r in rows
        }

        class StreamingKeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                with seen_lock:
                    seen_payloads.append(req_json)
                    client_ports.add(self.client_address[1])

                user_text = next(
                    (m["content"] for m in req_json.get("messages", []) if m.get("role") == "user"),
                    "",
                )
                oracle = resp_by_prompt[user_text]
                msg = oracle["choices"][0]["message"]

                if not req_json.get("stream"):
                    encoded = json.dumps(oracle, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return

                # Build SSE events: wait 25ms before token 1, then 10ms between chunks
                sse_lines: list[bytes] = []
                if msg.get("tool_calls"):
                    tc = msg["tool_calls"][0]
                    args_str = tc["function"]["arguments"]
                    mid = max(1, len(args_str) // 2)
                    chunks = [
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": args_str[:mid]}}]}}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args_str[mid:]}}]}}]},
                    ]
                else:
                    content = msg["content"]
                    step = max(1, len(content) // 4)
                    parts = [content[i : i + step] for i in range(0, len(content), step)]
                    chunks = [{"choices": [{"index": 0, "delta": {"content": p}}]} for p in parts]

                chunks.append({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": len(chunks)}})
                body_parts: list[bytes] = []
                for c in chunks:
                    body_parts.append(f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode("utf-8"))
                body_parts.append(b"data: [DONE]\n\n")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                time.sleep(0.025)
                for idx_part, part in enumerate(body_parts):
                    self.wfile.write(part)
                    self.wfile.flush()
                    if idx_part < len(chunks) - 1:
                        time.sleep(0.006)
                self.close_connection = True

        srv = ThreadingHTTPServer(("127.0.0.1", 0), StreamingKeepAliveHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/v1"

            # 1. Non-stream with concurrency=1 reuses keep-alive socket and sends default max_tokens=512
            res_seq = eval_variant_http(rows, url, model="qwen35-4b", concurrency=1)
            self.assertEqual(res_seq["schema_pass_rate"], 1.0)
            self.assertEqual(res_seq["field_f1"], 1.0)
            self.assertEqual(len(client_ports), 1)
            self.assertTrue(all(p["max_tokens"] == 512 for p in seen_payloads))

            # 2. Streaming mode via CLI (--stream --max_tokens 256 --concurrency 2)
            seen_payloads.clear()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = qb_main(
                    [
                        "--held-out",
                        str(HELD_OUT_PATH),
                        "--baseline",
                        str(BASELINE_PATH),
                        "--endpoint",
                        url,
                        "--model",
                        "qwen35-4b",
                        "--variants",
                        "fp16",
                        "--limit",
                        "4",
                        "--stream",
                        "--max_tokens",
                        "256",
                        "--concurrency",
                        "2",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(buf.getvalue())
            v0 = report["variants"][0]
            self.assertEqual(v0["schema_pass_rate"], 1.0)
            self.assertEqual(v0["field_f1"], 1.0)
            self.assertGreater(v0["p50_ttft_ms"], 15.0)
            self.assertGreater(v0["p50_tpot_ms"], 0.0)
            self.assertGreater(v0["p95_tpot_ms"], 0.0)
            self.assertGreater(v0["tokens_per_sec"], 0.0)
            self.assertTrue(all(p["stream"] is True and p["max_tokens"] == 256 for p in seen_payloads))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)



if __name__ == "__main__":
    unittest.main()
