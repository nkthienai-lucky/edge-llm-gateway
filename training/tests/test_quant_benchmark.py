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
        with self.assertRaises(ValueError):
            build_model_version_payload(
                model_id="bad\nid",
                base_model="Qwen/Qwen3.5-4B",
                method="bf16_lora_sft",
                quantization="nvfp4",
                serving_target="local-llama-server",
                artifact_uri="r2://m/a",
                artifact_sha256=valid_sha,
                eval_dataset_sha256=valid_sha,
                schema_pass_rate=1.0,
                field_f1=0.95,
                abstention_accuracy=1.0,
                p95_ttft_ms=-10,
                teacher_field_f1=0.9,
            )
        with self.assertRaises(ValueError):
            build_model_version_payload(
                model_id="mv-ok-nvfp4",
                base_model="Qwen/Qwen3.5-4B",
                method="bf16_lora_sft",
                quantization="nvfp4",
                serving_target="local-llama-server",
                artifact_uri=" ",
                artifact_sha256=valid_sha,
                eval_dataset_sha256="short",
                schema_pass_rate=1.5,
                field_f1=0.95,
                abstention_accuracy=1.0,
                p95_ttft_ms=100,
                teacher_field_f1=0.9,
            )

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


if __name__ == "__main__":
    unittest.main()
