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
        self.assertIn(102, panels_by_id)
        panel_102_targets = panels_by_id[102].get("targets", [])
        self.assertEqual(len(panel_102_targets), 3)
        for target in panel_102_targets:
            self.assertIn("or (0 * sum(rate(gw_requests_total[5m])))", target.get("expr", ""))

        self.assertIn(201, panels_by_id)
        panel_201_exprs = " ".join(
            target.get("expr", "")
            for target in panels_by_id[201].get("targets", [])
            if isinstance(target, dict)
        )
        self.assertIn('gw_cache_status=~"MISS|BYPASS"', panel_201_exprs)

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

        gw02_expr = rules_by_uid["gw-02-upstream-ttft-p95"]["data"][0]["model"]["expr"]
        self.assertIn('gw_cache_status=~"MISS|BYPASS"', gw02_expr)

        expected_runbook_prefixes = {
            "gw-01-availability-5xx": "rb-01-",
            "gw-02-upstream-ttft-p95": "rb-01-",
            "gw-03-cache-hit-p95": "rb-03-",
            "gw-04-canary-availability": "rb-04-",
            "gw-05-provider-failover-spike": "rb-01-",
            "gw-06-rate-limit-429-burst": "rb-01-",
        }
        for uid, prefix in expected_runbook_prefixes.items():
            anchor = rules_by_uid[uid]["annotations"]["runbook"].split("#", 1)[1]
            self.assertTrue(
                anchor.startswith(prefix),
                f"{uid} runbook anchor #{anchor} must start with {prefix}",
            )

        header_rb02 = re.search(
            r"docs/08-RUNBOOKS-AND-INCIDENTS\.md#(rb-02-[^\s]+)",
            self.text,
        )
        self.assertIsNotNone(header_rb02)
        self.assertIn(header_rb02.group(1), valid_anchors)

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
        self.assertEqual([s["id"] for s in plan["scenarios"]], ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"])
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

        proc_strict = subprocess.run(
            [sys.executable, str(stress_path), "--dry-run", "--strict"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc_strict.returncode, 0)
        plan_strict = json.loads(proc_strict.stdout)
        self.assertIs(plan_strict["strict"], True)

    def _import_stress_suite(self):
        if str(OPS_DIR) not in sys.path:
            sys.path.insert(0, str(OPS_DIR))
        return importlib.import_module("stress_suite")

    def test_socket_reuse_4xx_vs_reset_5xx_and_close_and_dns_cache(self) -> None:
        stress = self._import_stress_suite()

        class _TestHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/400":
                    code, body, close = 400, b'{"error":{"code":"bad_request"}}', False
                elif self.path == "/402":
                    code, body, close = 402, b'{"error":{"code":"budget_exceeded"}}', False
                elif self.path == "/429":
                    code, body, close = 429, b'{"error":{"code":"rate_limit_exceeded"}}', False
                elif self.path == "/500":
                    code, body, close = 500, b'{"error":{"code":"internal_error"}}', False
                elif self.path == "/close":
                    code, body, close = 200, b'{"ok":true}', True
                else:
                    code, body, close = 200, b'{"ok":true}', False
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = _ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        connect_calls = 0
        getaddrinfo_calls = 0
        orig_connect = stress._connect_ipv4_socket
        orig_getaddrinfo = stress.socket.getaddrinfo

        def counted_connect(host: str, p: int, timeout: object):
            nonlocal connect_calls
            connect_calls += 1
            return orig_connect(host, p, timeout)

        def counted_getaddrinfo(*args: object, **kwargs: object):
            nonlocal getaddrinfo_calls
            getaddrinfo_calls += 1
            return orig_getaddrinfo(*args, **kwargs)

        client = stress.StressHttpClient(f"http://127.0.0.1:{port}", timeout_sec=5.0)
        stress._ADDR_CACHE.clear()
        stress._connect_ipv4_socket = counted_connect
        stress.socket.getaddrinfo = counted_getaddrinfo
        try:
            for path, expected_status in (
                ("/200", 200),
                ("/400", 400),
                ("/402", 402),
                ("/429", 429),
                ("/200", 200),
            ):
                m, _ = client.request("GET", path, tag="reuse")
                self.assertEqual(m.status, expected_status)
            self.assertEqual(connect_calls, 1, "Clean 4xx responses must reuse pooled keep-alive socket")
            self.assertEqual(getaddrinfo_calls, 1, "IPv4 getaddrinfo must be cached per (host, port)")

            # 500 must reset connection, so next request opens a second connection
            m500, _ = client.request("GET", "/500", tag="reset_500")
            self.assertEqual(m500.status, 500)
            m200, _ = client.request("GET", "/200", tag="after_500")
            self.assertEqual(m200.status, 200)
            self.assertEqual(connect_calls, 2)

            # Connection: close must reset connection, so next request opens a third connection
            mclose, _ = client.request("GET", "/close", tag="close_hdr")
            self.assertEqual(mclose.status, 200)
            m200_2, _ = client.request("GET", "/200", tag="after_close")
            self.assertEqual(m200_2.status, 200)
            self.assertEqual(connect_calls, 3)
            self.assertEqual(getaddrinfo_calls, 1)

            # run_parallel must close worker thread pooled connections cleanly
            par_metrics, _ = stress.run_parallel(
                4,
                list(range(8)),
                lambda idx, _: client.request("GET", "/200", tag=f"par_{idx}")[0],
            )
            self.assertEqual(len(par_metrics), 8)
            self.assertTrue(all(m.status == 200 for m in par_metrics))
            caller_tid = threading.get_ident()
            with stress._POOL_LOCK:
                stray_tids = [tid for tid in stress._POOLED_CONNS if tid != caller_tid]
            self.assertEqual(stray_tids, [])
        finally:
            client.close_all()
            stress._connect_ipv4_socket = orig_connect
            stress.socket.getaddrinfo = orig_getaddrinfo
            stress._ADDR_CACHE.clear()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_connect_phase_transient_retry_and_summary(self) -> None:
        import errno as errno_mod

        stress = self._import_stress_suite()

        class _OkHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = _ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        orig_connect = stress._connect_ipv4_socket
        orig_sleep = stress.time.sleep
        attempts = 0
        sleeps: list[float] = []

        def flaky_connect(host: str, p: int, timeout: object):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError(errno_mod.EHOSTUNREACH, "No route to host")
            return orig_connect(host, p, timeout)

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)

        client = stress.StressHttpClient(f"http://127.0.0.1:{port}", timeout_sec=5.0)
        stress._connect_ipv4_socket = flaky_connect
        stress.time.sleep = fake_sleep
        try:
            metric, _ = client.request("GET", "/health", tag="flaky")
            self.assertEqual(metric.status, 200)
            self.assertEqual(metric.transport_retries, 1)
            self.assertEqual(attempts, 2)
            self.assertEqual(len(sleeps), 1)
            self.assertGreaterEqual(sleeps[0], 0.03)
            self.assertLessEqual(sleeps[0], 0.07)

            summary = stress.summarize_metrics([metric], 0.1)
            self.assertEqual(summary["transport_retries"], 1)

            # Both attempts timing out -> status 0 transport_error with transport_retries=1
            attempts = 0

            def always_timeout(host: str, p: int, timeout: object):
                raise TimeoutError("connect timed out")

            client.close_all()
            stress._connect_ipv4_socket = always_timeout
            fail_m, _ = client.request("GET", "/health", tag="timeout")
            self.assertEqual(fail_m.status, 0)
            self.assertEqual(fail_m.error_code, "transport_error")
            self.assertEqual(fail_m.transport_retries, 1)
        finally:
            client.close_all()
            stress._connect_ipv4_socket = orig_connect
            stress.time.sleep = orig_sleep
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_evaluate_strict_and_budget_diagnostic(self) -> None:
        stress = self._import_stress_suite()

        passing_report = {
            "modal_requests_total": 0,
            "scenarios": {
                "S1": {"error_1102": 0, "statuses": {"200": 10}},
                "S2": {
                    "cold_stampede": {"error_1102": 0, "statuses": {"200": 5}},
                    "cross_tenant_first_pro_cache_status": "MISS",
                },
                "S4": {"error_1102": 0, "statuses": {"200": 5}, "ttl_exceeded_plan_max_count": 0},
                "S5": {
                    "error_1102": 0,
                    "statuses": {"200": 10, "429": 5, "402": 3},
                    "attacker_blocked_429": 5,
                    "budget_402_count": 3,
                },
            },
        }
        self.assertEqual(
            stress.evaluate_strict(passing_report, include_modal=False, budget_requested=True),
            [],
        )

        # Modal disallowed by default
        bad_modal = json.loads(json.dumps(passing_report))
        bad_modal["modal_requests_total"] = 2
        self.assertTrue(stress.evaluate_strict(bad_modal, include_modal=False, budget_requested=True))
        self.assertEqual(stress.evaluate_strict(bad_modal, include_modal=True, budget_requested=True), [])

        # 1102 and Worker 5xx
        bad_1102 = json.loads(json.dumps(passing_report))
        bad_1102["scenarios"]["S2"]["cold_stampede"]["error_1102"] = 1
        bad_1102["scenarios"]["S1"]["statuses"]["502"] = 1
        errs = stress.evaluate_strict(bad_1102, include_modal=False, budget_requested=True)
        self.assertEqual(len(errs), 2)

        # S2 cross-tenant cache leak
        bad_s2 = json.loads(json.dumps(passing_report))
        bad_s2["scenarios"]["S2"]["cross_tenant_first_pro_cache_status"] = "HIT-L1"
        self.assertTrue(stress.evaluate_strict(bad_s2, include_modal=False, budget_requested=True))

        # S4 ttl_sec > plan_max_ttl
        bad_s4 = json.loads(json.dumps(passing_report))
        bad_s4["scenarios"]["S4"]["ttl_exceeded_plan_max_count"] = 1
        self.assertTrue(stress.evaluate_strict(bad_s4, include_modal=False, budget_requested=True))

        # S5 attacker 429 == 0 or requested budget 402 == 0
        bad_s5 = json.loads(json.dumps(passing_report))
        bad_s5["scenarios"]["S5"]["attacker_blocked_429"] = 0
        bad_s5["scenarios"]["S5"]["budget_402_count"] = 0
        errs_s5 = stress.evaluate_strict(bad_s5, include_modal=False, budget_requested=True)
        self.assertEqual(len(errs_s5), 2)
        errs_s5_no_budget = stress.evaluate_strict(bad_s5, include_modal=False, budget_requested=False)
        self.assertEqual(len(errs_s5_no_budget), 1)

        # run_s5 budget_diagnostic when budget_key is requested and server returns 200 instead of 402
        class _BudgetMockHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"data":[]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length > 0:
                    self.rfile.read(length)
                auth = self.headers.get("Authorization", "")
                if "attacker" in auth:
                    code, body = 429, b'{"error":{"code":"rate_limit_exceeded"}}'
                else:
                    code, body = 200, b'{"choices":[{"message":{"content":"ok"}}]}'
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        server = _ThreadingHTTPServer(("127.0.0.1", 0), _BudgetMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = stress.StressHttpClient(f"http://127.0.0.1:{port}", timeout_sec=5.0)
        try:
            s5_summary = stress.run_s5(
                client,
                attacker_key="attacker-k",
                budget_key="budget-k",
                good_key_1="good1-k",
                good_key_2="good2-k",
                scale=0.05,
                secrets=[],
            )
            self.assertTrue(s5_summary["budget_requested"])
            self.assertEqual(s5_summary["budget_402_count"], 0)
            self.assertIn("200", s5_summary["budget_statuses"])
            self.assertIn("budget_diagnostic", s5_summary)
        finally:
            client.close_all()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_m11_stress_scenarios_s10_s11_and_cumulative_alerts(self) -> None:
        stress = self._import_stress_suite()
        self.assertIn("S10", stress.SCENARIO_SPECS)
        self.assertIn("S11", stress.SCENARIO_SPECS)
        self.assertEqual(stress.SCENARIO_SPECS["S11"]["vus"], 200)

        alerts_text = (REPO_ROOT / "ops" / "grafana-alerts.yaml").read_text(encoding="utf-8")
        self.assertIn("aggregationTemporality: 2", alerts_text)

        bad_s10 = {
            "modal_requests_total": 0,
            "scenarios": {
                "S10": {
                    "error_1102": 0,
                    "statuses": {"200": 8},
                    "deep_health_status": 500,
                    "anthropic_ok": 0,
                    "responses_ok": 1,
                }
            },
        }
        errs = stress.evaluate_strict(bad_s10, include_modal=False, budget_requested=False)
        self.assertTrue(any("deep_health_status" in e for e in errs))
        self.assertTrue(any("anthropic_ok" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
