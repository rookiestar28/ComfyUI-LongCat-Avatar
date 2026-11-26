import contextlib
import importlib
import io
import json
import re
import unittest
from pathlib import Path
from unittest import mock

from tests.test_dependency_contract import requirement_names


ROOT = Path(__file__).resolve().parents[1]
MATRIX_PATH = ROOT / "tests" / "fixtures" / "current_runtime_support_matrix.json"
EXPECTED_CELLS = {"M1", "M2", "M3", "M4", "M5"}
FINAL_DECISIONS = {
    "SUPPORTED_TESTED",
    "HISTORICAL_SUPPORTED_TESTED",
    "CUDA_STARTUP_PROBE_ONLY",
    "UNSUPPORTED_TESTED",
}
FORBIDDEN_DEFAULT = {
    "torch",
    "torchvision",
    "torchaudio",
    "comfyui",
    "flash-attn",
    "xformers",
    "sageattention",
}


def load_probe(test_case):
    try:
        module = importlib.import_module("scripts.probe_runtime_dependencies")
    except ModuleNotFoundError:
        test_case.fail("scripts.probe_runtime_dependencies must exist")
    for name in ("validate_cell_request", "build_runtime_report", "main"):
        if not hasattr(module, name):
            test_case.fail(f"scripts.probe_runtime_dependencies.{name} must exist")
    return module


def load_matrix(test_case):
    if not MATRIX_PATH.is_file():
        test_case.fail("current_runtime_support_matrix.json must exist")
    return json.loads(MATRIX_PATH.read_text(encoding="utf-8"))


class RuntimeDependencyMatrixTests(unittest.TestCase):
    def test_current_core_source_does_not_declare_torchaudio(self):
        matrix = load_matrix(self)

        self.assertEqual(matrix["python_constraint"], ">=3.10,<3.14")
        self.assertEqual(
            matrix.get("current_core_source"),
            {
                "version": "0.46.0",
                "commit_parts": ["a2103ae6", "9d98d8ef", "94c150f5", "a472b897", "75eed929"],
                "source_file": "requirements.txt",
                "torchaudio_direct_requirement": False,
            },
        )

    def test_matrix_records_only_final_evidence_backed_decisions(self):
        matrix = load_matrix(self)

        self.assertEqual(matrix["schema_version"], 1)
        self.assertEqual(set(matrix["cells"]), EXPECTED_CELLS)
        self.assertEqual(matrix["policies"]["installation"], "binary_wheels_only")
        self.assertEqual(matrix["policies"]["reference_execution"], "forbidden")
        self.assertEqual(matrix["policies"]["public_support_claim"], "forbidden_until_lca_112")
        for cell_id, cell in matrix["cells"].items():
            with self.subTest(cell=cell_id):
                self.assertIn(cell["decision"], FINAL_DECISIONS)
                self.assertRegex(cell["python"], r"^3\.(12|13|14)\.")
                self.assertRegex(cell["torch"], r"^2\.")
                self.assertIn(cell["device"], {"cpu", "cuda"})
                if cell["decision"] == "UNSUPPORTED_TESTED":
                    self.assertFalse(cell["evidence"]["binary_resolution"])
                    self.assertEqual(cell["failed_gate"], "default_dependency_resolution")
                    self.assertEqual(cell["missing_binary_distribution"], "diffq-fixed")
                else:
                    self.assertTrue(cell["evidence"]["binary_resolution"])
                    self.assertTrue(cell["evidence"]["dependency_check"])
                    self.assertTrue(cell["evidence"]["native_probe"])
                    self.assertTrue(cell["evidence"]["registration"])
                    if cell_id != "M5":
                        self.assertTrue(cell["evidence"]["targeted_tests"])

    def test_matrix_contains_no_private_or_runtime_paths(self):
        serialized = json.dumps(load_matrix(self), sort_keys=True)

        self.assertNotRegex(serialized, r"[A-Za-z]:[\\/]")
        self.assertNotIn(".tmp", serialized.lower())
        self.assertNotIn("reference/", serialized.lower())
        self.assertNotIn("reference\\", serialized.lower())
        self.assertNotIn("prompt", serialized.lower())
        self.assertNotIn("media", serialized.lower())

    def test_default_metadata_leaves_host_and_accelerator_stack_unowned(self):
        default = requirement_names(ROOT / "requirements.txt")
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        declared = {
            match.group(1).lower().replace("_", "-")
            for match in re.finditer(r'^\s*"([A-Za-z0-9_.-]+)(?:\[[^]]+\])?[<>=!~]', pyproject, re.MULTILINE)
        }

        self.assertFalse(default & FORBIDDEN_DEFAULT)
        self.assertFalse(declared & FORBIDDEN_DEFAULT)
        self.assertIn("audio-separator", default)
        self.assertIn("onnx", default)
        self.assertIn("onnxruntime", default)

    def test_tested_python_upper_bound_excludes_failed_314_cell(self):
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertIn('requires-python = ">=3.10,<3.14"', pyproject)

    def test_probe_rejects_device_or_cuda_scope_mismatch(self):
        probe = load_probe(self)

        with self.assertRaisesRegex(ValueError, "CUDA probe"):
            probe.validate_cell_request({"device": "cpu"}, cuda_probe=True)
        with self.assertRaisesRegex(ValueError, "requires --cuda-probe"):
            probe.validate_cell_request({"device": "cuda"}, cuda_probe=False)

    def test_probe_builds_content_free_cpu_report_from_injected_modules(self):
        probe = load_probe(self)

        class FakeCuda:
            @staticmethod
            def is_available():
                raise AssertionError("CPU probe must not query CUDA")

        class FakeTorch:
            __version__ = "2.7.1+cpu"
            cuda = FakeCuda()

        report = probe.build_runtime_report(
            {"id": "M1", "device": "cpu"},
            cuda_probe=False,
            modules={
                "torch": FakeTorch(),
                "onnx_version": "1.20.0",
                "onnxruntime_version": "1.22.0",
                "onnx_identity": True,
                "onnx_providers": ["CPUExecutionProvider"],
                "audio_separator_version": "0.40.0",
                "separator_class": True,
            },
            python_version="3.12.10",
        )

        self.assertTrue(report["ok"])
        self.assertEqual(report["cell"], "M1")
        self.assertEqual(report["device"], "cpu")
        self.assertNotIn("path", json.dumps(report).lower())
        self.assertNotIn("cuda_available", report)

    def test_probe_cli_redacts_unexpected_dependency_error_details(self):
        probe = load_probe(self)
        output = io.StringIO()

        with mock.patch.object(
            probe,
            "build_runtime_report",
            side_effect=AttributeError("private-user-path"),
        ):
            with contextlib.redirect_stdout(output):
                exit_code = probe.main(["--cell", "M1", "--device", "cpu"])

        self.assertEqual(exit_code, 2)
        self.assertNotIn("private-user-path", output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["error"], "AttributeError")


if __name__ == "__main__":
    unittest.main()
