"""Stdlib unittest suite validating ops/ observability, k6 load, and runbook/provisioning artifacts."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

OPS_DIR = Path(__file__).resolve().parent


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
            "gw_ttft_ms",
            "gw_cache_hits_total",
            "gw_provider_failovers_total",
            "gw_rate_limit_429_total",
        ):
            self.assertIn(metric, all_exprs)


class TestGrafanaAlerts(unittest.TestCase):
    def setUp(self) -> None:
        self.alerts_path = OPS_DIR / "grafana-alerts.yaml"
        self.text = self.alerts_path.read_text(encoding="utf-8")

    def test_required_structure_and_optional_yaml_parse(self) -> None:
        self.assertRegex(self.text, r"(?m)^apiVersion:\s*1\s*$")
        self.assertRegex(self.text, r"(?m)^groups:\s*$")
        self.assertRegex(self.text, r"(?m)^\s+rules:\s*$")

        if importlib.util.find_spec("yaml") is not None:
            yaml_mod = importlib.import_module("yaml")
            parsed = yaml_mod.safe_load(self.text)
            self.assertEqual(parsed["apiVersion"], 1)
            self.assertIsInstance(parsed["groups"], list)
            self.assertEqual(len(parsed["groups"][0]["rules"]), 6)

    def test_all_six_alert_rules_and_metrics_present(self) -> None:
        expected_titles = [
            "GW-01 Availability 5xx > 2% (5m)",
            "GW-02 Upstream TTFT P95 > 2500ms (10m)",
            "GW-03 Cache Hit P95 > 200ms (5m)",
            "GW-04 Canary Availability < 92% (15m)",
            "GW-05 Provider Failover Spike > 30% (5m)",
            "GW-06 Rate Limit 429 Burst",
        ]
        for title in expected_titles:
            self.assertIn(title, self.text)

        for metric in (
            "gw_requests_total",
            "gw_ttft_ms",
            "gw_provider_failovers_total",
            "gw_rate_limit_429_total",
        ):
            self.assertIn(metric, self.text)

        for label in ("gw_cache_status", "gw_route", "gw_provider", "http_status_code"):
            self.assertIn(label, self.text)

        gw04_match = re.search(
            r"GW-04 Canary Availability < 92% \(15m\).*?rule_id:\s*GW-04",
            self.text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(gw04_match)
        assert gw04_match is not None
        self.assertIn("or (0 *", gw04_match.group(0))
        self.assertIn("P90 >= 8ms", self.text)
        self.assertIn("Cloudflare Workers Observability", self.text)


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
            "gw_cache_hits_total",
            "gw_ttft_ms",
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

    def test_no_hardcoded_secrets(self) -> None:
        secret_patterns = (
            r"gw_live_[A-Za-z0-9]{12,}",
            r"sk-[A-Za-z0-9]{16,}",
            r"gsk_[A-Za-z0-9]{16,}",
            r"AIza[0-9A-Za-z_-]{20,}",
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
            "production-placeholder-database-id",
            "wrangler d1 migrations apply DB --remote --env production",
            "gw-semantic-cache",
            "--dimensions=1024 --metric=cosine",
            "--propertyName=tenant_id --type=string",
            "--propertyName=model_group --type=string",
            "--propertyName=prompt_ref --type=string",
            "--propertyName=schema_hash --type=string",
            "--propertyName=experiment_variant --type=string",
            "npx wrangler secret put ADMIN_TOKEN --env production",
            "npx wrangler secret put KEY_PEPPER --env production",
        ):
            self.assertIn(expected, out)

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


if __name__ == "__main__":
    unittest.main()
