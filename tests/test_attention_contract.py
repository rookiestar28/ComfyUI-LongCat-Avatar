import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import LongCat_Video.attention_contract as attention_contract
from LongCat_Video.attention_contract import (
    ATTENTION_MODE_AUTO,
    ATTENTION_MODE_FLASH_ATTN_2,
    ATTENTION_MODE_FLASH_ATTN_3,
    ATTENTION_MODE_SAGEATTN,
    ATTENTION_MODE_SAGEATTN_3,
    ATTENTION_MODE_SDPA,
    ATTENTION_MODE_XFORMERS,
    ATTENTION_MODES,
    attention_config_fallback_warnings,
    attention_diagnostic_lines,
    apply_attention_mode_to_config,
    attention_mode_config_overrides,
    inspect_attention_backend,
    normalize_attention_mode,
    validate_attention_mode_availability,
)


class AttentionContractTests(unittest.TestCase):
    def test_bsa_triton_implementation_is_lazy_at_module_import(self):
        root = Path(__file__).resolve().parents[1]
        for relative in (
            "LongCat_Video/longcat_video/modules/attention.py",
            "LongCat_Video/longcat_video/modules/avatar/attention.py",
        ):
            source = (root / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            top_level_imports = [
                node.module or ""
                for node in tree.body
                if isinstance(node, ast.ImportFrom)
            ]
            self.assertNotIn("block_sparse_attention.bsa_interface", "\n".join(top_level_imports))
            self.assertIn("def _load_bsa_attention", source)
            self.assertIn("requires a compatible optional Triton installation", source)

    def test_attention_modes_include_optional_accelerators(self):
        self.assertEqual(
            ATTENTION_MODES,
            (
                "auto",
                "sdpa",
                "flash_attn_2",
                "flash_attn_3",
                "xformers",
                "sageattn",
                "sageattn_3",
                "comfy_kitchen_int8",
            ),
        )

    def test_auto_preserves_existing_config(self):
        config = {
            "enable_flashattn2": True,
            "enable_xformers": False,
            "custom": "value",
        }

        self.assertEqual(apply_attention_mode_to_config(config, ATTENTION_MODE_AUTO), config)
        self.assertEqual(attention_mode_config_overrides(ATTENTION_MODE_AUTO), {})

    def test_explicit_modes_rewrite_attention_flags(self):
        cases = {
            ATTENTION_MODE_SDPA: {},
            ATTENTION_MODE_FLASH_ATTN_2: {"enable_flashattn2": True},
            ATTENTION_MODE_FLASH_ATTN_3: {"enable_flashattn3": True},
            ATTENTION_MODE_XFORMERS: {"enable_xformers": True},
            ATTENTION_MODE_SAGEATTN: {"enable_sageattn": True},
            ATTENTION_MODE_SAGEATTN_3: {"enable_sageattn3": True},
        }

        for mode, expected_enabled in cases.items():
            with self.subTest(mode=mode):
                config = apply_attention_mode_to_config(
                    {
                        "enable_flashattn2": True,
                        "enable_flashattn3": True,
                        "enable_xformers": True,
                        "enable_sageattn": True,
                        "enable_sageattn3": True,
                        "enable_bsa": True,
                    },
                    mode,
                )
                expected = {
                    "enable_flashattn2": False,
                    "enable_flashattn3": False,
                    "enable_xformers": False,
                    "enable_sageattn": False,
                    "enable_sageattn3": False,
                    "enable_ck_int8": False,
                    "enable_bsa": True,
                }
                expected.update(expected_enabled)
                self.assertEqual({key: config[key] for key in expected.keys() & config.keys()}, expected)

    def test_ck_replaces_conflicting_checkpoint_attention_flags(self):
        mode = "comfy_kitchen_int8"
        self.assertIn(mode, ATTENTION_MODES)
        checkpoint = {
            "enable_flashattn2": True,
            "enable_flashattn3": True,
            "enable_xformers": True,
            "enable_sageattn": True,
            "enable_sageattn3": True,
            "enable_bsa": True,
        }
        selected = apply_attention_mode_to_config(checkpoint, mode)
        self.assertEqual(selected, dict.fromkeys(checkpoint, False) | {"enable_ck_int8": True})
        self.assertTrue(all(checkpoint.values()))

    def test_auto_cannot_enable_ck_from_checkpoint(self):
        checkpoint = {"enable_ck_int8": True, "enable_bsa": True, "enable_flashattn2": True}
        selected = apply_attention_mode_to_config(checkpoint, ATTENTION_MODE_AUTO)
        self.assertFalse(selected.get("enable_ck_int8", False))
        self.assertTrue(selected["enable_bsa"])
        self.assertTrue(selected["enable_flashattn2"])
        self.assertEqual(attention_mode_config_overrides(ATTENTION_MODE_AUTO), {})

    def test_ck_selection_does_not_import_optional_modules_at_load(self):
        mode = "comfy_kitchen_int8"
        self.assertIn(mode, ATTENTION_MODES)
        with patch.object(attention_contract.importlib, "import_module") as importer:
            self.assertTrue(validate_attention_mode_availability(mode).available)
            diagnostic = "\n".join(
                attention_diagnostic_lines(mode, apply_attention_mode_to_config({}, mode))
            )
        importer.assert_not_called()
        self.assertIn("enable_ck_int8=True", diagnostic)
        self.assertIn("enable_bsa=False", diagnostic)
        self.assertIn("deferred", diagnostic)

    def test_normalize_rejects_unknown_mode(self):
        self.assertEqual(normalize_attention_mode(None), ATTENTION_MODE_AUTO)
        self.assertEqual(normalize_attention_mode(""), ATTENTION_MODE_AUTO)
        with self.assertRaisesRegex(ValueError, "Unsupported attention_mode"):
            normalize_attention_mode("radial_sage_attention")

    def test_explicit_missing_backend_raises_before_runtime_fallback(self):
        original_import_module = attention_contract.importlib.import_module

        def missing_import(module_name):
            raise ModuleNotFoundError(module_name)

        attention_contract.importlib.import_module = missing_import
        try:
            with self.assertRaisesRegex(RuntimeError, "attention_mode 'sageattn'.*requires"):
                validate_attention_mode_availability(ATTENTION_MODE_SAGEATTN)
            with self.assertRaisesRegex(RuntimeError, "attention_mode 'flash_attn_2'.*requires"):
                validate_attention_mode_availability(ATTENTION_MODE_FLASH_ATTN_2)
            self.assertTrue(validate_attention_mode_availability(ATTENTION_MODE_SDPA).available)
            self.assertTrue(validate_attention_mode_availability(ATTENTION_MODE_AUTO).available)
        finally:
            attention_contract.importlib.import_module = original_import_module

    def test_sageattn3_reports_incomplete_longcat_support(self):
        original_import_module = attention_contract.importlib.import_module

        def fake_import(module_name):
            if module_name == "sageattn3":
                return SimpleNamespace(sageattn3_blackwell=lambda *args, **kwargs: None)
            raise ModuleNotFoundError(module_name)

        attention_contract.importlib.import_module = fake_import
        try:
            status = inspect_attention_backend(ATTENTION_MODE_SAGEATTN_3)
            self.assertFalse(status.available)
            self.assertIn("not fully wired", status.reason)
            with self.assertRaisesRegex(RuntimeError, "SageAttention3 is not fully wired"):
                validate_attention_mode_availability(ATTENTION_MODE_SAGEATTN_3)
        finally:
            attention_contract.importlib.import_module = original_import_module

    def test_auto_mode_reports_config_fallback_warnings(self):
        original_import_module = attention_contract.importlib.import_module

        def missing_import(module_name):
            raise ModuleNotFoundError(module_name)

        attention_contract.importlib.import_module = missing_import
        try:
            warnings = attention_config_fallback_warnings(
                ATTENTION_MODE_AUTO,
                {"enable_flashattn2": True, "enable_sageattn": True},
            )
        finally:
            attention_contract.importlib.import_module = original_import_module

        self.assertEqual(len(warnings), 2)
        self.assertIn("flash_attn_2", warnings[0])
        self.assertIn("sageattn", warnings[1])
        self.assertIn("fall back to SDPA", warnings[0])

    def test_attention_diagnostics_report_requested_mode_flags_and_backend(self):
        original_import_module = attention_contract.importlib.import_module

        def fake_import(module_name):
            if module_name == "sageattention":
                return SimpleNamespace(sageattn=lambda *args, **kwargs: None)
            raise ModuleNotFoundError(module_name)

        attention_contract.importlib.import_module = fake_import
        try:
            lines = attention_diagnostic_lines(ATTENTION_MODE_SAGEATTN, {"enable_sageattn": True})
        finally:
            attention_contract.importlib.import_module = original_import_module

        joined = "\n".join(lines)
        self.assertIn("attention_mode requested: sageattn", joined)
        self.assertIn("enable_sageattn=True", joined)
        self.assertIn("available via sageattention.sageattn", joined)


if __name__ == "__main__":
    unittest.main()
