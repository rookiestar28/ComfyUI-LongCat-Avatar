import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inspect_macos_installation_contract.py"
FIXTURE = ROOT / "tests" / "fixtures" / "macos_install_baseline.json"


def run_inspector(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(ROOT), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def joined_hash(parts: list[str]) -> str:
    return "".join(parts)


class MacosInstallationContractTests(unittest.TestCase):
    def test_source_pinned_broken_baseline_is_retained(self):
        baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
        expected = baseline["expected_broken_contract"]

        self.assertEqual(expected["mandatory_undeclared"], ["loguru", "typing-extensions"])
        self.assertEqual(expected["guarded_optional"], ["triton"])
        self.assertEqual(expected["declared_python"], ">=3.9")
        self.assertFalse(expected["node_list_present"])
        self.assertFalse(expected["workflow_provenance_complete"])
        self.assertFalse(expected["readme_selects_branch"])
        self.assertFalse(expected["publish_ref_guarded"])

    def test_current_startup_contract_is_healthy(self):
        result = run_inspector("--expect", "startup-healthy")

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["startup"]["broken"])
        self.assertEqual(report["startup"]["mandatory_undeclared"], [])
        self.assertEqual(report["startup"]["guarded_optional"], [])
        self.assertFalse(report["python"]["broken"])
        self.assertEqual(report["python"]["declared"], ">=3.10")
        self.assertEqual(report["nodes"]["registered"], json.loads(FIXTURE.read_text(encoding="utf-8"))["registered_node_ids"])

    def test_current_contract_is_fully_healthy_after_distribution_guard(self):
        result = run_inspector("--expect", "healthy")

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["healthy"])
        self.assertFalse(report["startup"]["broken"])
        self.assertFalse(report["package"]["broken"])
        self.assertFalse(report["distribution"]["broken"])
        self.assertTrue(report["distribution"]["publish_ref_guarded"])

    def test_current_package_contract_is_healthy_before_distribution_gate(self):
        result = run_inspector("--expect", "package-healthy")

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["startup"]["broken"])
        self.assertFalse(report["package"]["broken"])
        self.assertFalse(report["distribution"]["broken"])
        self.assertTrue(report["workflow"]["provenance_complete"])
        self.assertEqual(report["nodes"]["registered_only"], [
            "LongCat_Video_SM_AudioWindow",
            "LongCat_Video_SM_MLXGenerate",
        ])

    def test_baseline_fixture_is_public_safe_and_source_pinned(self):
        baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
        text = FIXTURE.read_text(encoding="utf-8")

        self.assertEqual(baseline["schema_version"], 1)
        self.assertEqual(baseline["branch"], "macOS-MLX")
        self.assertRegex(joined_hash(baseline["baseline_commit_parts"]), r"^[0-9a-f]{40}$")
        self.assertRegex(joined_hash(baseline["merge_base_parts"]), r"^[0-9a-f]{40}$")
        for source in baseline["host_matrix"].values():
            self.assertRegex(joined_hash(source["commit_parts"]), r"^[0-9a-f]{40}$")
        for forbidden in (
            ".planning",
            "reference/",
            ".sessions",
            "B:\\",
            "/Users/",
            "/home/",
            "token",
            "cookie",
            "prompt",
            "hostname",
        ):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
