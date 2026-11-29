import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from LongCat_Video.companion_assets import COMFYORG_ASSETS, COMFYORG_REVISION, resolve_comfyorg_companions
from tests.support.comfy_stubs import loaded_longcat_node_module
from tests.test_sharded_checkpoint_contract import _make_official_checkpoint


class CompanionFolderFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.roots = {asset.folder: [self.root / asset.folder] for asset in COMFYORG_ASSETS}
        for paths in self.roots.values():
            paths[0].mkdir()

    def get_folder_paths(self, folder):
        return [str(root) for root in self.roots[folder]]

    def get_filename_list(self, folder):
        return sorted({
            file.relative_to(root).as_posix()
            for root in self.roots[folder] for file in root.rglob("*.safetensors")
        })

    def get_full_path(self, folder, name):
        return next((str(root / name) for root in self.roots[folder] if (root / name).is_file()), None)

    def place(self, asset, prefix=""):
        file = self.roots[asset.folder][0] / prefix / asset.basename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
        return file


class ComfyOrgCompanionContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folders = CompanionFolderFixture(temporary.name)
        self.dmd, self.opsd, self.vae = COMFYORG_ASSETS[:3]
        self.paths = [self.folders.place(asset, "pinned") for asset in COMFYORG_ASSETS[:3]]
        self.selection = f"pinned/{self.vae.basename}"

    def test_resolves_listed_names_in_subfolders(self):
        paths = resolve_comfyorg_companions(self.folders, self.selection)
        self.assertEqual((paths.dmd, paths.opsd, paths.vae), tuple(map(str, self.paths)))
        # An explicitly selected VAE may disambiguate distinct subfolder entries.
        self.folders.place(self.vae)
        self.assertEqual(resolve_comfyorg_companions(self.folders, self.selection).vae, str(self.paths[2]))

    def test_rejects_unselected_wrong_and_missing_assets(self):
        for selection in (None, "", "none", self.vae.basename, f"../{self.selection}"):
            with self.subTest(selection=selection), self.assertRaisesRegex(
                FileNotFoundError, r"wan_2.1_vae.safetensors in models/vae"
            ):
                resolve_comfyorg_companions(self.folders, selection)
        for role, path in zip((self.opsd, self.dmd), (self.paths[1], self.paths[0])):
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, f"{role.basename} in models/loras"):
                resolve_comfyorg_companions(self.folders, self.selection)

    def test_rejects_duplicates_within_a_root_and_across_roots(self):
        duplicate = self.folders.place(self.dmd)
        with self.assertRaisesRegex(ValueError, "Ambiguous Comfy-Org DMD LoRA"):
            resolve_comfyorg_companions(self.folders, self.selection)
        duplicate.unlink()
        another = self.folders.root / "extra" / "pinned"
        another.mkdir(parents=True)
        (another / self.dmd.basename).touch()
        self.folders.roots["loras"].append(another.parent)
        with self.assertRaisesRegex(ValueError, "Ambiguous Comfy-Org DMD LoRA"):
            resolve_comfyorg_companions(self.folders, self.selection)

    def test_node_uses_selected_companions_and_dit_without_bundled_loras(self):
        with loaded_longcat_node_module() as node:
            for mode, int8 in (("official_v16_sharded", False), ("official_v16_int8_sharded", True)):
                with self.subTest(mode=mode):
                    root = self.folders.root / mode
                    _make_official_checkpoint(root, int8=int8)
                    index = next(root.glob("*/*.index.json"))
                    node.folder_paths = SimpleNamespace(
                        get_filename_list=self.folders.get_filename_list,
                        get_folder_paths=self.folders.get_folder_paths,
                        get_full_path=Mock(side_effect=lambda folder, name: (
                            str(index) if folder == "longcat" else self.folders.get_full_path(folder, name)
                        )),
                    )
                    node._resolve_official_checkpoint_name = Mock(return_value=index.name)
                    node.load_longcat_video_model = Mock(return_value=object())
                    node.download_missing_checkpoint_assets = Mock()
                    node.attach_self_managed_lifecycle = Mock()
                    node.LongCat_Video_SM_Model.execute(mode, "sdpa", True, self.selection, "ignored", "comfyorg")
                    args, kwargs = node.load_longcat_video_model.call_args
                    self.assertEqual(args[:3], (None, str(self.paths[2]), None))
                    self.assertEqual(kwargs["official_checkpoint_path"], str(index))
                    self.assertEqual(kwargs["companion_asset_source"], "comfyorg")
                    self.assertEqual(kwargs["use_int8"], int8)
                    self.assertEqual(kwargs["companion_paths"].dmd, str(self.paths[0]))
                    self.assertEqual(kwargs["companion_paths"].opsd, str(self.paths[1]))
                    node.attach_self_managed_lifecycle.assert_called_once()
                    node.download_missing_checkpoint_assets.assert_not_called()
                    node.folder_paths.get_full_path.assert_any_call("longcat", index.name)

                    (index.parent / "config.json").unlink()
                    node.load_longcat_video_model.reset_mock()
                    node.attach_self_managed_lifecycle.reset_mock()
                    with self.assertRaisesRegex(FileNotFoundError, rf"models/longcat.*{index.parent.name}/config.json"):
                        node.LongCat_Video_SM_Model.execute(mode, "sdpa", True, self.selection, "none", "comfyorg")
                    node.load_longcat_video_model.assert_not_called()
                    node.attach_self_managed_lifecycle.assert_not_called()
                    node.download_missing_checkpoint_assets.assert_not_called()

    def test_node_rejects_unsupported_sources_before_resolution(self):
        with loaded_longcat_node_module() as node:
            node.resolve_comfyorg_companions = Mock()
            node.download_missing_checkpoint_assets = Mock()
            node.attach_self_managed_lifecycle = Mock()
            for mode, source in (("official_sharded", "comfyorg"), ("official_v16_sharded", "invalid")):
                with self.subTest(mode=mode, source=source), self.assertRaises(ValueError):
                    node.LongCat_Video_SM_Model.execute(mode, "sdpa", True, self.selection, "none", source)
            node.resolve_comfyorg_companions.assert_not_called()
            node.download_missing_checkpoint_assets.assert_not_called()
            node.attach_self_managed_lifecycle.assert_not_called()

    def test_pinned_inventory_has_expected_roles_and_sizes(self):
        self.assertEqual(COMFYORG_REVISION[:8], "440839e1")
        self.assertEqual([(asset.folder, asset.content.size) for asset in COMFYORG_ASSETS], [
            ("loras", 1261613464), ("loras", 1261613464), ("vae", 253815318),
            ("text_encoders", 11366399385), ("audio_encoders", 1273994472),
        ])
