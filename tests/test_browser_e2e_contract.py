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

        for expected in (
            'name: "frontend-1.48.7"',
            'name: "frontend-1.50.3"',
            'baseURL: "http://127.0.0.1:8214"',
            'baseURL: "http://127.0.0.1:8216"',
            'globalSetup: "./tests/e2e/global-setup.mjs"',
            "workers: 1",
            'trace: "retain-on-failure"',
        ):
            self.assertIn(expected, config)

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
            '"--disable-api-nodes"',
            '"--database-url"',
            '"sqlite:///:memory:"',
            '"--front-end-root"',
            'HF_HUB_OFFLINE: "1"',
            'TRANSFORMERS_OFFLINE: "1"',
            "taskkill is restricted to the exact PID",
        ):
            self.assertIn(expected, setup)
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
            'name: "Show input"',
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

    def test_e2e_notice_and_sop_are_present(self):
        notice = (REPO_ROOT / "tests" / "E2E_TESTING_NOTICE.md").read_text(
            encoding="utf-8"
        )
        sop = (REPO_ROOT / "tests" / "E2E_TESTING_SOP.md").read_text(
            encoding="utf-8"
        )

        self.assertIn("real Chromium", notice)
        self.assertIn("Never build, install, import, or execute", notice)
        self.assertIn("Node.js 18 or newer", sop)
        self.assertIn("npm_config_cache", sop)
        self.assertIn("Ports 8214 and 8216", sop)


if __name__ == "__main__":
    unittest.main()
