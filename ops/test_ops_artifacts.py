"""Stdlib unittest suite validating ops/ observability, k6 load, and runbook/provisioning artifacts."""

from __future__ import annotations

import http.server
import importlib
import importlib.util
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import unicodedata
import unittest
from pathlib import Path

OPS_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPS_DIR.parent
RUNBOOKS_DOC = REPO_ROOT / "docs" / "08-RUNBOOKS-AND-INCIDENTS.md"


def github_heading_anchors(markdown_path: Path) -> set[str]:
    """Compute GitHub-flavored markdown heading anchors from a markdown file."""
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for raw_line in markdown_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", raw_line)
        if not match:
            continue
        heading = match.group(1).replace("`", "").strip().lower()
        chars = [
            ch
            for ch in heading
            if ch in (" ", "-", "_") or unicodedata.category(ch)[0] in ("L", "N")
        ]
        slug = "".join(chars).replace(" ", "-")
        if not slug:
            continue
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


class _Always401Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self._respond_401()

    def do_POST(self) -> None:  # noqa: N802
        self._respond_401()

    def do_PATCH(self) -> None:  # noqa: N802
        self._respond_401()

    def do_DELETE(self) -> None:  # noqa: N802
        self._respond_401()

    def _respond_401(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 0:
            self.rfile.read(length)
        body = b'{"error":"unauthorized"}'
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestGrafanaDashboard(unittest.TestCase):
    def test_dashboard_valid_json_and_15_panels(self) -> None:
        dashboard_path = OPS_DIR / "grafana-dashboard.json"
        self.assertTrue(dashboard_path.is_file(), "ops/grafana-dashboard.json must exist")
        data = json.loads(dashboard_path.read_text(encoding="utf-8"))
        self.assertIn("panels", data)
        self.assertIsInstance(data["panels"], list)
        self.assertEqual(len(data["panels"]), 15, "Expected 15 panels (5 row headers + 10 charts/logs)")

        all_exprs = " ".join(
            target.get("expr", "")
            for panel in data["panels"]
            for target in panel.get("targets", [])
            if isinstance(target, dict)
        )
        for metric in (
            "gw_requests_total",
            "gw_ttft_ms_milliseconds",
            "gw_cache_hits_total",
            "gw_provider_failovers_total",
            "gw_rate_limit_429_total",
            "gw_canary_attempts_total",
        ):
            self.assertIn(metric, all_exprs)

        panels_by_id = {panel.get("id"): panel for panel in data["panels"] if isinstance(panel, dict)}
        self.assertIn(501, panels_by_id)
        panel_501_exprs = " ".join(
            target.get("expr", "")
            for target in panels_by_id[501].get("targets", [])
            if isinstance(target, dict)
        )
        self.assertIn("gw_canary_attempts_total", panel_501_exprs)

        self.assertIn(502, panels_by_id)
        panel_502_exprs = " ".join(
            target.get("expr", "")
            for target in panels_by_id[502].get("targets", [])
            if isinstance(target, dict)
        )
        for loki_field in (
            "route",
            "provider",
            "model",
            "cache_status",
            "status_code",
            "ttft_ms",
            "error_code",
            "failed_providers",
        ):
            self.assertIn(loki_field, panel_502_exprs)


class TestGrafanaAlerts(unittest.TestCase):
    def setUp(self) -> None:
        self.alerts_path = OPS_DIR / "grafana-alerts.yaml"
        self.text = self.alerts_path.read_text(encoding="utf-8")

    def _load_alerts_yaml(self) -> dict:
        require_yaml = os.environ.get("REQUIRE_PYYAML") == "1"
        has_yaml = importlib.util.find_spec("yaml") is not None
        if not require_yaml and not has_yaml:
            self.skipTest("PyYAML not installed and REQUIRE_PYYAML != 1")
        yaml_mod = importlib.import_module("yaml")
        parsed = yaml_mod.safe_load(self.text)
        self.assertIsInstance(parsed, dict)
        return parsed

    def test_parsed_rules_structure_metrics_labels_and_runbooks(self) -> None:
        parsed = self._load_alerts_yaml()
        self.assertEqual(parsed.get("apiVersion"), 1)
        groups = parsed.get("groups")
        self.assertIsInstance(groups, list)
        self.assertGreaterEqual(len(groups), 1)
        rules = groups[0].get("rules")
        self.assertIsInstance(rules, list)
        self.assertEqual(len(rules), 6)

        expected_rules = [
            ("gw-01-availability-5xx", "GW-01 Availability 5xx > 2% (5m)"),
            ("gw-02-upstream-ttft-p95", "GW-02 Upstream TTFT P95 > 2500ms (10m)"),
            ("gw-03-cache-hit-p95", "GW-03 Cache Hit P95 > 200ms (5m)"),
            ("gw-04-canary-availability", "GW-04 Canary Availability < 92% (15m)"),
            ("gw-05-provider-failover-spike", "GW-05 Provider Failover Spike > 30% (5m)"),
            ("gw-06-rate-limit-429-burst", "GW-06 Rate Limit 429 Burst"),
        ]
        self.assertEqual(
            [(r.get("uid"), r.get("title")) for r in rules],
            expected_rules,
        )

        valid_anchors = github_heading_anchors(RUNBOOKS_DOC)
        self.assertTrue(valid_anchors, "Expected runbook headings in docs/08-RUNBOOKS-AND-INCIDENTS.md")

        exprs: list[str] = []
        rules_by_uid: dict[str, dict] = {}
        for rule in rules:
            uid = rule["uid"]
            rules_by_uid[uid] = rule
            self.assertEqual(rule.get("execErrState"), "Error", f"{uid} execErrState must be Error")
            self.assertIn(rule.get("noDataState"), {"OK", "NoData", "Alerting", "KeepLast"})
            for_val = rule.get("for")
            self.assertIsInstance(for_val, str)
            self.assertTrue(for_val.strip(), f"{uid} must have non-empty 'for'")

            data_items = rule.get("data") or []
            self.assertGreaterEqual(len(data_items), 1)
            query_node = data_items[0]
            self.assertEqual(
                query_node.get("datasourceUid"),
                "$__env{GRAFANA_PROMETHEUS_UID}",
                f"{uid} datasourceUid must use $__env{{GRAFANA_PROMETHEUS_UID}}",
            )
            expr = (query_node.get("model") or {}).get("expr", "")
            self.assertIsInstance(expr, str)
            self.assertTrue(expr.strip(), f"{uid} expr must be non-empty")
            exprs.append(expr)

            runbook = (rule.get("annotations") or {}).get("runbook", "")
            self.assertTrue(
                runbook.startswith("docs/08-RUNBOOKS-AND-INCIDENTS.md#"),
                f"{uid} runbook link must reference docs/08-RUNBOOKS-AND-INCIDENTS.md#<anchor>: {runbook!r}",
            )
            anchor = runbook.split("#", 1)[1]
            self.assertIn(
                anchor,
                valid_anchors,
                f"{uid} runbook anchor #{anchor} not found in {RUNBOOKS_DOC.name}",
            )

        all_exprs = "\n".join(exprs)
        for metric in (
            "gw_requests_total",
            "gw_ttft_ms_milliseconds",
            "gw_canary_attempts_total",
            "gw_provider_failovers_total",
            "gw_rate_limit_429_total",
        ):
            self.assertIn(metric, all_exprs)

        for label in (
            "gw_cache_status",
            "gw_route",
            "gw_provider",
            "http_status_code",
            "gw_outcome",
        ):
            self.assertIn(label, all_exprs)

        gw04_expr = rules_by_uid["gw-04-canary-availability"]["data"][0]["model"]["expr"]
        self.assertIn("gw_canary_attempts_total", gw04_expr)
        self.assertIn("gw_outcome", gw04_expr)


class TestK6LoadScript(unittest.TestCase):
    def setUp(self) -> None:
        self.k6_path = OPS_DIR / "k6-load.js"
        self.text = self.k6_path.read_text(encoding="utf-8")

    def test_metrics_thresholds_env_and_modes(self) -> None:
        for required_token in (
            "thresholds",
            "http_req_failed",
            "gw_error_1102_total",
            "gw_cache_hit_ttft_ms",
            "gw_miss_ttft_ms",
            "gw_cache_hits_total",
            "gw_ttft_ms",
            "0.40",
            "0.90",
            "GATEWAY_URL",
            "GATEWAY_API_KEY",
            "VUS",
            "DURATION",
            "ROUTE_MODE",
            "MAX_P95_MS",
            "MIXED_SLEEP_MS",
            "health-models",
            "exceededCpu",
            "json_schema",
        ):
            self.assertIn(required_token, self.text)

        self.assertRegex(self.text, r"(?i)X-GW-Cache-Status")
        self.assertNotIn("/1102|exceededCpu/i", self.text)
        self.assertRegex(self.text, r"(?:\\b1102|1102\\b|error.{0,24}1102|code.{0,24}1102)")

    def test_no_hardcoded_secrets(self) -> None:
        secret_patterns = (
            r"gw_live_[A-Za-z0-9]{12,}",
            r"sk-[A-Za-z0-9]{16,}",
            r"gsk_[A-Za-z0-9]{16,}",
            r"AIza[0-9A-Za-z_-]{20,}",
            r"pk_lf_[A-Za-z0-9_-]{12,}",
            r"sk_lf_[A-Za-z0-9_-]{12,}",
            r"glc_[A-Za-z0-9_=-]{16,}",
            r"nvapi-[A-Za-z0-9_-]{16,}",
            r"Bearer\s+[A-Za-z0-9._-]{16,}",
        )
        for pattern in secret_patterns:
            self.assertNotRegex(self.text, pattern)

    def test_esm_syntax_check_with_node(self) -> None:
        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node binary not available")
        proc = subprocess.run(
            [node_bin, "--input-type=module", "--check"],
            input=self.text,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"node syntax check failed: {proc.stderr}")


class TestShellScripts(unittest.TestCase):
    def test_scripts_executable_and_bash_syntax_valid(self) -> None:
        for script_name in ("runbook-drills.sh", "provision-prod.sh"):
            script_path = OPS_DIR / script_name
            self.assertTrue(script_path.is_file(), f"{script_name} must exist")
            self.assertTrue(os.access(script_path, os.X_OK), f"{script_name} must be executable")
            proc = subprocess.run(
                ["bash", "-n", str(script_path)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n {script_name} failed: {proc.stderr}")

    def test_provision_prod_dry_run(self) -> None:
        script_path = OPS_DIR / "provision-prod.sh"
        proc = subprocess.run(
            ["bash", str(script_path), "--dry-run"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        for expected in (
            "gw-prod-db",
            "env.production.d1_databases[0].database_id",
            "--location=apac --update-config=false",
            "npx --no-install wrangler d1 migrations apply DB --remote --env production --force",
            "gw-semantic-cache",
            "--dimensions=1024 --metric=cosine --update-config=false",
            "--propertyName=tenant_id --type=string",
            "--propertyName=model_group --type=string",
            "--propertyName=prompt_ref --type=string",
            "--propertyName=schema_hash --type=string",
            "--propertyName=experiment_variant --type=string",
            "npx --no-install wrangler secret put ADMIN_TOKEN --env production",
            "npx --no-install wrangler secret put KEY_PEPPER --env production",
            "npx --no-install wrangler secret put PROXYLLM_API_KEY --env production",
            "CUSTOM_OPENAI_BASE_URL",
            "PROXYLLM_BASE_URL",
            "PROXYLLM_MODEL",
            "MODAL_VLLM_BASE_URL",
            "MODAL_VLLM_LORA_NAME",
            "CF_BYO_LORA_ID",
            "MODAL_HEALTH_PREWARM",
            "PROMOTION_MAX_P95_TTFT_MS",
        ):
            self.assertIn(expected, out)
        self.assertNotIn(
            "npx --no-install wrangler secret put CF_BYO_LORA_ID --env production",
            out,
        )
        self.assertNotIn(
            "npx --no-install wrangler secret put MODAL_VLLM_BASE_URL --env production",
            out,
        )

    def test_runbook_drills_dry_run(self) -> None:
        script_path = OPS_DIR / "runbook-drills.sh"
        proc = subprocess.run(
            ["bash", str(script_path), "--dry-run", "--skip-cleanup", "false"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertTrue(summary["dry_run"])
        self.assertFalse(summary["skip_cleanup"])
        self.assertTrue(summary["overall_passed"])
        self.assertEqual(summary["target"], "staging")
        self.assertEqual(
            set(summary["drills"].keys()),
            {"rb01_burst", "rb03_cache_purge", "rb04_rollback", "rb05_key_revocation"},
        )
        self.assertNotIn("gw_live_", proc.stdout + proc.stderr)

    def test_runbook_drills_rejects_non_loopback_for_local_target(self) -> None:
        script_path = OPS_DIR / "runbook-drills.sh"
        proc = subprocess.run(
            [
                "bash",
                str(script_path),
                "--target",
                "local",
                "--url",
                "https://edge-llm-gateway.example.workers.dev",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("loopback", proc.stderr.lower())

    def test_runbook_drills_rejects_production_host_for_staging_target(self) -> None:
        script_path = OPS_DIR / "runbook-drills.sh"
        proc = subprocess.run(
            [
                "bash",
                str(script_path),
                "--target",
                "staging",
                "--url",
                "https://edge-llm-gateway.khackho01125.workers.dev",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("production", proc.stderr.lower())

    def test_runbook_drills_emits_fail_json_summary_on_401_mock_server(self) -> None:
        script_path = OPS_DIR / "runbook-drills.sh"
        server = _ThreadingHTTPServer(("127.0.0.1", 0), _Always401Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_file = Path(tmpdir) / "summary.json"
                env = os.environ.copy()
                has_prebuilt_cli = (
                    (REPO_ROOT / "target" / "release" / "gw-cli").is_file()
                    or (REPO_ROOT / "target" / "debug" / "gw-cli").is_file()
                    or shutil.which("gw-cli") is not None
                )
                if not has_prebuilt_cli:
                    stub = Path(tmpdir) / "gw-cli-stub.sh"
                    stub.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
                    stub.chmod(0o755)
                    env["GW_CLI_BIN"] = str(stub)

                proc = subprocess.run(
                    [
                        "bash",
                        str(script_path),
                        "--target",
                        "local",
                        "--url",
                        f"http://127.0.0.1:{port}",
                        "--admin-token",
                        "test-token",
                        "--out",
                        str(out_file),
                    ],
                    text=True,
                    capture_output=True,
                    env=env,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                stdout_summary = json.loads(proc.stdout)
                self.assertIs(stdout_summary["overall_passed"], False)
                self.assertTrue(out_file.is_file())
                file_summary = json.loads(out_file.read_text(encoding="utf-8"))
                self.assertIs(file_summary["overall_passed"], False)
                self.assertEqual(stdout_summary, file_summary)
                for drill in ("rb01_burst", "rb03_cache_purge", "rb04_rollback", "rb05_key_revocation"):
                    self.assertEqual(stdout_summary["drills"][drill]["status"], "fail")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class TestStressSuite(unittest.TestCase):
    def test_stress_suite_dry_run_and_secret_hygiene(self) -> None:
        stress_path = OPS_DIR / "stress_suite.py"
        self.assertTrue(stress_path.is_file(), "ops/stress_suite.py must exist")
        text = stress_path.read_text(encoding="utf-8")
        for pat in (
            r"gw_live_[A-Za-z0-9]{12,}",
            r"sk-[A-Za-z0-9]{16,}",
            r"gsk_[A-Za-z0-9]{16,}",
            r"AIza[0-9A-Za-z_-]{20,}",
        ):
            self.assertNotRegex(text, pat)

        proc = subprocess.run(
            [sys.executable, str(stress_path), "--dry-run"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stress_suite dry-run failed: {proc.stderr}")
        plan = json.loads(proc.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertIs(plan["include_modal"], False)
        self.assertEqual([s["id"] for s in plan["scenarios"]], ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"])
        self.assertGreaterEqual(plan["total_planned_requests"], 3000)

        proc_modal = subprocess.run(
            [sys.executable, str(stress_path), "--dry-run", "--include-modal"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc_modal.returncode, 0)
        plan_modal = json.loads(proc_modal.stdout)
        self.assertIs(plan_modal["include_modal"], True)


if __name__ == "__main__":
    unittest.main()
