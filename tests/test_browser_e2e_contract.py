import json
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class BrowserE2EContractTests(unittest.TestCase):
    def test_package_is_private_node18_and_exactly_pins_playwright(self):
        package = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))

        self.assertTrue(package["private"])
        self.assertEqual(package["engines"]["node"], ">=18")
        self.assertEqual(package["devDependencies"]["@playwright/test"], "1.62.1")
        self.assertIn("tests/e2e/preflight.mjs", package["scripts"]["test"])
        self.assertIn("tests/e2e/run-playwright.mjs", package["scripts"]["test"])

    def test_config_runs_both_exact_frontend_projects_serially(self):
        config = (REPO_ROOT / "playwright.config.mjs").read_text(encoding="utf-8")
        profiles = (
            REPO_ROOT / "tests" / "e2e" / "support" / "host-config.mjs"
        ).read_text(encoding="utf-8")

        for expected in (
            "hostProjects.map",
            'baseURL: `http://127.0.0.1:${port}`',
            'globalSetup: "./tests/e2e/global-setup.mjs"',
            "workers: 1",
            'trace: "retain-on-failure"',
        ):
            self.assertIn(expected, config)
        for version, port, restore, mux_slot in (
            ("1.59.10", 8214, "false", 4),
            ("1.61.8", 8216, "true", 16),
        ):
            with self.subTest(version=version):
                self.assertIn(f'name: "frontend-{version}"', profiles)
                self.assertIn(f'frontendVersion: "{version}"', profiles)
                self.assertIn(f"port: {port}", profiles)
                self.assertIn(f"namedValuesRestore: {restore}", profiles)
                self.assertIn(f"nativeMuxTargetSlot: {mux_slot}", profiles)
        self.assertIn('coreVersion = "0.46.0"', profiles)

    def test_host_lifecycle_is_loopback_cpu_offline_and_reference_is_rejected(self):
        host_config = (
            REPO_ROOT / "tests" / "e2e" / "support" / "host-config.mjs"
        ).read_text(encoding="utf-8")
        setup = (REPO_ROOT / "tests" / "e2e" / "global-setup.mjs").read_text(
            encoding="utf-8"
        )
        runner = (REPO_ROOT / "tests" / "e2e" / "run-playwright.mjs").read_text(
            encoding="utf-8"
        )

        self.assertIn('path.join(repoRoot, "reference")', host_config)
        self.assertIn("must not point into the untrusted reference tree", host_config)
        self.assertIn("must remain under this repository's .tmp directory", host_config)
        for expected in (
            '"127.0.0.1"',
            '"--cpu"',
            '"--offline"',
            '"--disable-assets"',
            '"--disable-all-custom-nodes"',
            '"--whitelist-custom-nodes"',
            '"--database-url"',
            '"sqlite:///:memory:"',
            '"--front-end-root"',
            'HF_HUB_OFFLINE: "1"',
            'TRANSFORMERS_OFFLINE: "1"',
            '"AssertListener"',
        ):
            self.assertIn(expected, setup)
        ownership = (
            REPO_ROOT / "tests" / "e2e" / "support" / "host-process.ps1"
        )
        self.assertTrue(ownership.is_file())
        helper = ownership.read_text(encoding="utf-8")
        for expected in ("StartTime", "ToFileTimeUtc", "OwningProcess"):
            self.assertIn(expected, helper)
        self.assertNotIn("taskkill", setup + helper)
        self.assertNotRegex(setup, r"(?m)^\s*(?:TEMP|TMP|TMPDIR):")
        self.assertNotIn("rmSync", setup)
        self.assertNotIn('startsWith("reference/', setup)
        self.assertIn('PLAYWRIGHT_BROWSERS_PATH: browserRoot', runner)
        self.assertIn('path.join(repoRoot, ".tmp", "playwright-browsers")', runner)

    def test_real_browser_spec_covers_the_required_interaction_matrix(self):
        spec = (REPO_ROOT / "tests" / "e2e" / "current-frontend.spec.mjs").read_text(
            encoding="utf-8"
        )

        for expected in (
            "longcat-avatar1.5.json",
            "Comfy.VueNodes.Enabled",
            "Toggle properties panel",
            "partial_execution_targets",
            "LCA_E2E_Intentional_Missing_Node",
            "convertToSubgraph",
            "widget-actions-menu-button",
            'name: "Promote Widget: attention_mode"',
            "Comfy.Workflow.NamedValuesRestore",
            "panel-tab-errors",
            "loadGraphData(serialized",
            "page.screenshot",
            "api.socket = null",
            'socket.close(1000, "Playwright test complete")',
            "future_host_mode",
            "not_a_host_option",
            "widgets_values_named",
            "model-selector-baseline",
            "model-selector-current",
            "model-selector-vue-420px",
        ):
            self.assertIn(expected, spec)


if __name__ == "__main__":
    unittest.main()
