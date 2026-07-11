import json
import unittest
from pathlib import Path

from scripts import inspect_installation_contract
from tests.test_dependency_contract import requirement_names


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "fixtures" / "desktop_install_baseline.json"


def joined_hex(parts):
    return "".join(parts)


class InstallationContractTests(unittest.TestCase):
    def test_broken_release_is_pinned_without_executing_archive_code(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

        self.assertEqual(baseline["published_archive"]["version"], "0.2.0")
        self.assertEqual(
            joined_hex(baseline["published_archive"]["sha256_parts"]),
            "a3c27f33" + "c7fc7038" + "48dcbd7c" + "d33cddc8" + "a1111567" + "ef5ae4ed" + "2fc46dc1" + "6aab44bd",
        )
        self.assertFalse(baseline["published_archive"]["has_node_list"])
        self.assertIn("loguru", baseline["published_archive"]["undeclared_startup_imports"])

    def test_current_repository_analysis_reaches_real_avatar_pipeline(self):
        analysis = inspect_installation_contract.inspect_repository(ROOT)

        self.assertIn(
            "LongCat_Video/longcat_video/pipeline_longcat_video_avatar.py",
            analysis["startup_sources"],
        )
        self.assertEqual(analysis["undeclared_startup"], ["loguru", "triton", "typing-extensions"])
        self.assertIn("diffusers", analysis["declared_startup"])
        self.assertIn("torch", analysis["host_supplied_startup"])
        self.assertIn("audio-separator", analysis["optional_lazy"])
        self.assertEqual(analysis["declared_python"], ">=3.9")
        self.assertTrue(analysis["python_310_syntax_sources"])
        self.assertTrue(all(not path.startswith("reference/") for path in analysis["startup_sources"]))

    def test_host_matrix_pins_desktop_reporter_and_current_sources(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        matrix = baseline["host_matrix"]

        self.assertEqual(matrix["desktop_0_9_4"]["core"], "0.22.3")
        self.assertEqual(matrix["desktop_0_9_4"]["frontend"], "1.43.18")
        self.assertEqual(matrix["desktop_0_9_4"]["python"], "3.12")
        self.assertEqual(matrix["reporter_core"]["core"], "0.27.1")
        self.assertEqual(matrix["reporter_core"]["frontend"], "1.45.20")
        for key in ("core_head", "frontend_head", "desktop_head", "manager_head"):
            self.assertRegex(joined_hex(matrix[key]["commit_parts"]), r"^[0-9a-f]{40}$")

    def test_host_contract_matrix_keeps_required_apis_visible(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertIn("host_contracts", baseline)
        contracts = baseline["host_contracts"]

        for version in ("0.22.3", "0.27.1", "head"):
            self.assertTrue(contracts["core"][version]["comfy_entrypoint"])
            self.assertTrue(contracts["core"][version]["latest_api"])
        for version in ("1.43.18", "1.45.20", "1.48.2"):
            self.assertEqual(
                contracts["frontend"][version],
                ["registerExtension", "nodeCreated", "loadedGraphNode", "addDOMWidget", "addWidget", "setDirtyCanvas", "apiURL", "queuePrompt"],
            )

    def test_pre_fix_repository_keeps_missing_loguru_visible(self):
        self.assertNotIn("loguru", requirement_names(ROOT / "requirements.txt"))
        analysis = inspect_installation_contract.inspect_repository(ROOT)
        self.assertIn("loguru", analysis["undeclared_startup"])


if __name__ == "__main__":
    unittest.main()
