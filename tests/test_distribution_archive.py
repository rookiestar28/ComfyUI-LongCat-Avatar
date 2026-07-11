import io
import json
import tempfile
import tomllib
import unittest
import warnings
import zipfile
from pathlib import Path

from scripts.audit_macos_distribution_archive import audit_archive


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "1" * 40


class DistributionArchiveTests(unittest.TestCase):
    def build_archive(self, destination: Path, *, extra: dict[str, bytes] | None = None) -> None:
        entries = {
            "README.md": (ROOT / "README.md").read_bytes(),
            "LICENSE": (ROOT / "LICENSE").read_bytes(),
            "__init__.py": (ROOT / "__init__.py").read_bytes(),
            "pyproject.toml": (ROOT / "pyproject.toml").read_bytes(),
            "requirements.txt": (ROOT / "requirements.txt").read_bytes(),
            "node_list.json": (ROOT / "node_list.json").read_bytes(),
        }
        entries.update(extra or {})
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in entries.items():
                archive.writestr(name, content)

    def test_safe_archive_reports_dynamic_identity_and_inventory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "node.zip"
            self.build_archive(archive_path)

            report = audit_archive(archive_path, source_sha=SOURCE_SHA)
            with (ROOT / "pyproject.toml").open("rb") as handle:
                project = tomllib.load(handle)["project"]

            self.assertTrue(report["accepted"])
            self.assertEqual(report["source_sha"], SOURCE_SHA)
            self.assertEqual(report["package_version"], project["version"])
            self.assertEqual(report["dependencies"], sorted(project["dependencies"]))
            self.assertEqual(report["node_ids"], sorted(json.loads((ROOT / "node_list.json").read_text())))
            self.assertRegex(report["archive_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(report["errors"], [])

    def test_archive_rejects_internal_traversal_log_and_user_job_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "unsafe.zip"
            self.build_archive(
                archive_path,
                extra={
                    ".planning/private.md": b"internal",
                    "../escape.py": b"escape",
                    "runner.log": b"log",
                    "output/user-video.mp4": b"media",
                    "moltbot_state/job/request.json": b"job",
                },
            )

            report = audit_archive(archive_path, source_sha=SOURCE_SHA)

            self.assertFalse(report["accepted"])
            self.assertGreaterEqual(len(report["errors"]), 5)

    def test_archive_rejects_invalid_source_sha_and_duplicate_entry(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "duplicate.zip"
            buffer = io.BytesIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(buffer, "w") as archive:
                    archive.writestr("README.md", b"first")
                    archive.writestr("README.md", b"second")
            archive_path.write_bytes(buffer.getvalue())

            report = audit_archive(archive_path, source_sha="macOS-MLX")

            self.assertFalse(report["accepted"])
            self.assertTrue(any("source SHA" in error for error in report["errors"]))
            self.assertTrue(any("duplicate" in error for error in report["errors"]))

    def test_archive_rejects_case_collisions_and_symbolic_links(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "collision.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("README.md", b"first")
                archive.writestr("readme.md", b"second")
                link = zipfile.ZipInfo("linked.py")
                link.create_system = 3
                link.external_attr = 0o120777 << 16
                archive.writestr(link, b"../../outside.py")

            report = audit_archive(archive_path, source_sha=SOURCE_SHA)

            self.assertFalse(report["accepted"])
            self.assertTrue(any("case-insensitive" in error for error in report["errors"]))
            self.assertTrue(any("symbolic link" in error for error in report["errors"]))

    def test_missing_archive_returns_a_rejected_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.zip"

            report = audit_archive(missing, source_sha=SOURCE_SHA)

            self.assertFalse(report["accepted"])
            self.assertEqual(report["archive_sha256"], "")
            self.assertTrue(any("could not be read" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
