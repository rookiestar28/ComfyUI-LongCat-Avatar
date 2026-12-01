import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.audit_release_archive import (
    REQUIRED_ARCHIVE_PATHS,
    audit_repository,
    scan_content_privacy,
)


ROOT = Path(__file__).resolve().parents[1]


class ReleaseArchiveTests(unittest.TestCase):
    def test_release_candidate_has_exact_runtime_identity_and_no_dev_surface(self):
        report = audit_repository(ROOT)

        self.assertEqual(report.errors, ())
        self.assertTrue(REQUIRED_ARCHIVE_PATHS.issubset(report.entries))
        self.assertEqual(report.registered_node_count, 9)
        self.assertEqual(report.workflow_longcat_node_count, 8)
        self.assertEqual(report.workflow_version, "1.1.0")
        self.assertRegex(report.content_sha256, r"^[0-9a-f]{64}$")
        for forbidden_prefix in (
            ".github/", ".planning/", ".sessions/", "reference/", "tests/", "scripts/",
            ".venv/", "node_modules/", "dist/", "build/", ".tmp/",
        ):
            self.assertFalse(any(path.startswith(forbidden_prefix) for path in report.entries))
        for forbidden_exact in (
            ".comfyignore", ".gitignore", ".pre-commit-config.yaml", "package.json", "package-lock.json",
            "playwright.config.mjs", "AGENTS.md", "ROADMAP.md",
        ):
            self.assertNotIn(forbidden_exact, report.entries)
        for demo in ("image_to_video", "interactive_video", "long_video", "text_to_video", "video_continuation"):
            self.assertNotIn(f"LongCat_Video/run_demo_{demo}.py", report.entries)

    def test_candidate_zip_is_deterministic_and_matches_audited_entries(self):
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as temp_dir:
            first = Path(temp_dir) / "candidate-one.zip"
            second = Path(temp_dir) / "candidate-two.zip"
            report_one = audit_repository(ROOT, output=first)
            report_two = audit_repository(ROOT, output=second)

            self.assertEqual(report_one.errors, ())
            self.assertEqual(report_two.errors, ())
            self.assertEqual(report_one.entries, report_two.entries)
            self.assertEqual(report_one.content_sha256, report_two.content_sha256)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(tuple(archive.namelist()), report_one.entries)

    def test_privacy_scanner_rejects_internal_paths_secrets_and_model_media(self):
        cases = {
            "notes.txt": b"see .planning/private.md",
            "config.txt": b"api_" + b'key = "synthetic-value"',
            "weights.safetensors": b"synthetic",
            "sample.wav": b"synthetic",
            "private.txt": b"C:\\Users\\Example\\private-file",
        }

        for path, content in cases.items():
            with self.subTest(path=path):
                self.assertTrue(scan_content_privacy(path, content))

        self.assertEqual(scan_content_privacy("README.md", b"public documentation"), ())

    def test_json_report_contains_only_content_free_inventory_fields(self):
        report = audit_repository(ROOT)
        payload = json.loads(report.to_json())

        self.assertEqual(
            set(payload),
            {
                "archive_entry_count",
                "content_sha256",
                "errors",
                "registered_node_count",
                "workflow_longcat_node_count",
                "workflow_version",
            },
        )
        self.assertNotIn("entries", payload)


if __name__ == "__main__":
    unittest.main()
