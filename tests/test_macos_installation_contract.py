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
    def test_broken_baseline_matches_content_free_fixture(self):
        result = run_inspector("--expect", "broken")

        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        baseline = json.loads(FIXTURE.read_text(encoding="utf-8"))
        expected = baseline["expected_broken_contract"]

        self.assertEqual(report["startup"]["mandatory_undeclared"], expected["mandatory_undeclared"])
        self.assertEqual(report["startup"]["guarded_optional"], expected["guarded_optional"])
        self.assertEqual(report["python"]["declared"], expected["declared_python"])
        self.assertEqual(report["python"]["required_floor"], expected["required_python_floor"])
        self.assertEqual(report["nodes"]["registered"], baseline["registered_node_ids"])
        self.assertEqual(report["nodes"]["workflow"], baseline["workflow_node_ids"])
        self.assertEqual(report["nodes"]["registered_only"], baseline["registered_only_node_ids"])
        self.assertEqual(report["package"]["node_list_present"], expected["node_list_present"])
        self.assertEqual(
            report["workflow"]["provenance_complete"],
            expected["workflow_provenance_complete"],
        )
        self.assertEqual(report["package"]["dependency_metadata"], expected["dependency_metadata"])
        self.assertEqual(report["package"]["requires_comfyui"], expected["requires_comfyui"])
        self.assertEqual(report["docs"]["readme_selects_branch"], expected["readme_selects_branch"])
        self.assertEqual(report["distribution"]["publish_ref_guarded"], expected["publish_ref_guarded"])

    def test_healthy_expectation_rejects_the_known_broken_baseline(self):
        result = run_inspector("--expect", "healthy")

        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertFalse(report["healthy"])
        self.assertTrue(report["startup"]["broken"])
        self.assertTrue(report["package"]["broken"])
        self.assertTrue(report["distribution"]["broken"])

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
