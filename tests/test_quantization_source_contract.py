"""Precision-plan quantization label for the INT8 checkpoint sources (Reproduce, Pin, Sweep).

``validate_precision_runtime_request`` reports which quantized checkpoint a request uses. Before this fix it
compared the checkpoint source with the Avatar 1.5 INT8 name only, so the Avatar 1.6 INT8 source was reported
as ``"none"``. The label has no runtime caller today; it is a contract surface that a caller would trust.

* Reproduce: ``QuantizationSourceReproduceTests`` is red on the unmodified source.
* Pin: ``QuantizationSourcePinTests`` describe behavior that holds before and after the fix.
* Sweep: ``OneVersionComparisonSweepTests`` scan the shipped modules for the same blind spot.
"""

import ast
import unittest
from pathlib import Path

from LongCat_Video.checkpoint_contract import SUPPORTED_CHECKPOINT_SOURCES, is_int8_checkpoint_source
from LongCat_Video.performance_contract import PrecisionRuntimePlan, validate_precision_runtime_request


REPO_ROOT = Path(__file__).resolve().parents[1]
PERFORMANCE_CONTRACT = REPO_ROOT / "LongCat_Video" / "performance_contract.py"
V15_INT8 = "official_int8_sharded"
V16_INT8 = "official_v16_int8_sharded"
# Names that tie a comparison with the Avatar 1.5 INT8 source to the Avatar 1.6 sources.
ONE_VERSION_NAMES = frozenset({"OFFICIAL_INT8_SHARDED", "OFFICIAL_INT8_SHARDED_SOURCE"})
VERSION_AWARE_NAMES = frozenset(
    {
        "OFFICIAL_V16_INT8_SHARDED",
        "_V16_CHECKPOINT_SOURCES",
        "is_int8_checkpoint_source",
        "model_type_for_checkpoint_source",
    }
)


def _shipped_modules():
    """The runtime modules this package ships: the root files and the local contract layer.

    The embedded upstream source under ``LongCat_Video/longcat_video`` is excluded: it is mirrored, not ours.
    """
    root_files = sorted(REPO_ROOT.glob("*.py"))
    contract_files = sorted((REPO_ROOT / "LongCat_Video").glob("*.py"))
    return root_files + contract_files


def _mentions(node, names):
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in names:
            return True
        if isinstance(child, ast.Attribute) and child.attr in names:
            return True
    return False


def _compares_with_one_version_name(function):
    for child in ast.walk(function):
        if not isinstance(child, ast.Compare):
            continue
        if _mentions(child, ONE_VERSION_NAMES):
            return True
        for constant in ast.walk(child):
            if isinstance(constant, ast.Constant) and constant.value == V15_INT8:
                return True
    return False


def _one_version_comparisons():
    """Functions that compare a source with the Avatar 1.5 INT8 name and never mention an Avatar 1.6 source."""
    offenders = []
    for path in _shipped_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
            if _compares_with_one_version_name(function) and not _mentions(function, VERSION_AWARE_NAMES):
                offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}::{function.name}")
    return sorted(offenders)


class QuantizationSourceReproduceTests(unittest.TestCase):
    def test_avatar_v16_int8_source_reports_itself(self):
        plan = validate_precision_runtime_request(checkpoint_source=V16_INT8)

        self.assertEqual(plan.checkpoint_source, V16_INT8)
        self.assertEqual(plan.quantization_source, V16_INT8)

    def test_every_supported_source_reports_itself_when_int8_and_none_otherwise(self):
        for source in SUPPORTED_CHECKPOINT_SOURCES:
            with self.subTest(source=source):
                expected = source if is_int8_checkpoint_source(source) else "none"

                self.assertEqual(validate_precision_runtime_request(checkpoint_source=source).quantization_source, expected)

    def test_the_decision_carries_a_guard_comment_that_names_the_failure(self):
        lines = PERFORMANCE_CONTRACT.read_text(encoding="utf-8").splitlines()
        start = next(index for index, line in enumerate(lines) if line.startswith("def validate_precision_runtime_request"))
        end = next((index for index in range(start + 1, len(lines)) if lines[index].startswith("def ")), len(lines))
        body = "\n".join(lines[start:end])

        self.assertIn("CRITICAL", body)
        self.assertIn("is_int8_checkpoint_source", body)
        self.assertIn("official_v16_int8_sharded", body)


class QuantizationSourcePinTests(unittest.TestCase):
    def test_avatar_v15_int8_source_reports_itself(self):
        plan = validate_precision_runtime_request(checkpoint_source=V15_INT8)

        self.assertEqual(plan.quantization_source, V15_INT8)
        self.assertEqual(plan.checkpoint_source, V15_INT8)

    def test_non_int8_sources_report_none(self):
        for source in ("single_file_safetensors", "official_sharded", "official_v16_sharded"):
            with self.subTest(source=source):
                plan = validate_precision_runtime_request(checkpoint_source=source)

                self.assertEqual(plan.quantization_source, "none")
                self.assertEqual(plan.checkpoint_source, source)

    def test_default_request_and_an_unknown_source_report_none(self):
        self.assertEqual(validate_precision_runtime_request().quantization_source, "none")
        self.assertEqual(validate_precision_runtime_request(checkpoint_source="future_source").quantization_source, "none")

    def test_the_rest_of_the_plan_is_unchanged(self):
        plan = validate_precision_runtime_request(checkpoint_source=V16_INT8)

        self.assertIsInstance(plan, PrecisionRuntimePlan)
        self.assertEqual(plan.base_precision, "bf16")
        self.assertEqual(plan.fp8_mode, "disabled")
        self.assertIsNone(plan.gguf_model)

    def test_unsupported_precision_requests_still_fail_the_same_way(self):
        with self.assertRaises(ValueError):
            validate_precision_runtime_request(gguf_model="avatar.gguf", checkpoint_source=V16_INT8)
        with self.assertRaises(NotImplementedError):
            validate_precision_runtime_request(base_precision="fp16", checkpoint_source=V16_INT8)
        with self.assertRaises(NotImplementedError):
            validate_precision_runtime_request(fp8_mode="fp8_e4m3fn", checkpoint_source=V16_INT8)


class OneVersionComparisonSweepTests(unittest.TestCase):
    def test_no_shipped_function_compares_with_the_avatar_v15_int8_name_alone(self):
        # A comparison that names the Avatar 1.5 INT8 source must also handle the Avatar 1.6 sources, in the same
        # function. The sweep that led to this test found one offender; the others sit in if-chains that list
        # every source.
        self.assertEqual(_one_version_comparisons(), [])

    def test_the_sweep_sees_the_known_version_aware_functions(self):
        # Guards the sweep itself: if it stopped finding the legitimate comparisons, an empty offender list would
        # prove nothing.
        found = []
        for path in _shipped_modules():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
                if _compares_with_one_version_name(function):
                    found.append(function.name)

        for expected in ("_layout_for_source", "_provenance_for_source", "official_model_dir_name"):
            self.assertIn(expected, found)


if __name__ == "__main__":
    unittest.main()
