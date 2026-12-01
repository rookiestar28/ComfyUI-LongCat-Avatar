import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from LongCat_Video.checkpoint_contract import COMFYORG_V16_INT8_CONVROT
from LongCat_Video.convrot_assets import CONVROT_DIT, convrot_dit_choices, resolve_convrot_dit
from tests.support.comfy_stubs import loaded_longcat_node_module
from tests.test_comfyorg_companion_contract import CompanionFolderFixture


class ConvRotAssetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folders = CompanionFolderFixture(temporary.name)
        self.root = self.folders.root / "diffusion_models"
        self.folders.roots["diffusion_models"] = [self.root]
        self.basename = Path(CONVROT_DIT.path).name
        self.selected = f"Longcat/{self.basename}"
        self.checkpoint = self.place(self.root, self.selected)

    @staticmethod
    def place(root, selection):
        path = root / selection
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_explicit_and_automatic_nested_selection(self):
        self.assertEqual(convrot_dit_choices(self.folders), ["auto", self.selected])
        # GUARD: the product compares and returns resolved paths, and Windows resolve() expands 8.3 short names
        # (RUNNER~1) that tempfile does not, so the expected values must be resolved too.
        self.assertEqual(resolve_convrot_dit(self.folders, "auto"), str(self.checkpoint.resolve()))
        self.assertEqual(resolve_convrot_dit(self.folders, self.selected), str(self.checkpoint.resolve()))
        clone = self.place(self.root, self.basename)
        with self.assertRaisesRegex(ValueError, "exact relative file"):
            resolve_convrot_dit(self.folders, "auto")
        self.assertEqual(resolve_convrot_dit(self.folders, self.basename), str(clone.resolve()))

    def test_duplicate_relative_path_across_configured_roots(self):
        other_root = self.folders.root / "another"
        self.place(other_root, self.selected)
        self.folders.roots["diffusion_models"].append(other_root)
        with self.assertRaisesRegex(ValueError, "multiple model folders"):
            resolve_convrot_dit(self.folders, self.selected)

    def test_rejects_invalid_selections_and_missing_pinned_basename(self):
        for bad in ("absent.safetensors", str(self.checkpoint), "../file.safetensors", "file.gguf"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "listed relative"):
                resolve_convrot_dit(self.folders, bad)
        self.checkpoint.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "models/diffusion_models"):
            resolve_convrot_dit(self.folders, "auto")

    def test_rejects_a_listed_file_outside_the_root(self):
        outside = self.place(self.folders.root / "outside", self.basename)
        entry = self.place(self.root, "outside.safetensors")
        original_resolve = Path.resolve
        # GUARD: the product resolves its roots first, so it asks resolve() about the resolved form of this entry.
        # Windows resolve() expands 8.3 short names (RUNNER~1) that tempfile does not, so key the patch on the
        # resolved entry, computed before the patch, or the patch never fires and the test checks the wrong error.
        resolved_entry = original_resolve(entry)

        def resolved(path):
            return outside if path == resolved_entry else original_resolve(path)

        with patch.object(type(entry), "resolve", resolved):
            with self.assertRaisesRegex(ValueError, "outside its model folder"):
                resolve_convrot_dit(self.folders, "outside.safetensors")

    def test_node_sends_explicit_local_route_without_official_resolution(self):
        with loaded_longcat_node_module() as node:
            companions = SimpleNamespace(vae="local-vae")
            node.resolve_comfyorg_companions = Mock(return_value=companions)
            node.resolve_convrot_dit = Mock(return_value=str(self.checkpoint))
            node.load_longcat_video_model = Mock(return_value=SimpleNamespace())
            node.attach_self_managed_lifecycle = Mock()
            node._resolve_official_checkpoint_path = Mock(side_effect=AssertionError("official resolver called"))
            with self.assertRaisesRegex(ValueError, "requires the comfyorg"):
                node.LongCat_Video_SM_Model.execute(COMFYORG_V16_INT8_CONVROT, "sdpa", True, "vae", "none")
            node.LongCat_Video_SM_Model.execute(
                COMFYORG_V16_INT8_CONVROT, "sdpa", True, "vae", "unused", "comfyorg", self.selected
            )
            args, kwargs = node.load_longcat_video_model.call_args
            self.assertEqual(args[:3], (str(self.checkpoint), "local-vae", None))
            self.assertEqual(kwargs["checkpoint_source"], COMFYORG_V16_INT8_CONVROT)
            self.assertEqual(kwargs["model_type"], "avatar-v1.6")
            self.assertTrue(kwargs["use_int8"])
            self.assertIs(kwargs["companion_paths"], companions)
            node._resolve_official_checkpoint_path.assert_not_called()
