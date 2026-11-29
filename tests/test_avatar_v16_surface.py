"""Avatar 1.5 surface characterization and Avatar 1.6 node-mode and model-selector tests.

The ``*Characterization*`` classes pin the Model node and the selector table as they were before Avatar 1.6
was added; they pass on the unmodified base and must stay green unchanged.
"""

import json
import os
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.support.comfy_stubs import loaded_longcat_node_module


REPO_ROOT = Path(__file__).resolve().parents[1]
SELECTOR = REPO_ROOT / "js" / "longcat_model_selector.js"
WORKFLOW = REPO_ROOT / "example_workflows" / "longcat-avatar1.5.json"
V15_MODES = ["single_file_safetensors", "official_sharded", "official_int8_sharded"]
V16_MODES = ["official_v16_sharded", "official_v16_int8_sharded"]
CONVROT_MODE = "comfyorg_v16_int8_convrot_single_file"
V15_INPUTS = ["inference_weight_mode", "attention_mode", "auto_download_missing_weights", "vae", "lora"]
V15_SELECTOR_ENTRIES = {
    "single_file_safetensors": {
        "title": "Single Safetensors",
        "badge": "LOCAL",
        "detail": "Converted DiT file",
        "path": "ComfyUI/models/diffusion_models/LongCat-Video-Avatar-1.5-int8.safetensors",
        "icon": "folder",
    },
    "official_sharded": {
        "title": "Official Sharded",
        "badge": "AUTO",
        "detail": "Avatar 1.5 BF16 sharded DiT",
        "path": "ComfyUI/models/longcat/LongCat-Video-Avatar-1.5/base_model/",
        "icon": "cloud",
    },
    "official_int8_sharded": {
        "title": "Official INT8",
        "badge": "LOW VRAM",
        "detail": "Avatar 1.5 INT8 sharded DiT",
        "path": "ComfyUI/models/longcat/LongCat-Video-Avatar-1.5/base_model_int8/",
        "icon": "chip",
    },
}
V16_SELECTOR_ENTRIES = {
    "official_v16_sharded": {
        "title": "Official 1.6",
        "badge": "AUTO",
        "detail": "Avatar 1.6 BF16 sharded DiT",
        "path": "ComfyUI/models/longcat/LongCat-Video-Avatar-1.6/base_model/",
        "icon": "cloud",
    },
    "official_v16_int8_sharded": {
        "title": "Official 1.6 INT8",
        "badge": "LOW VRAM",
        "detail": "Avatar 1.6 INT8 sharded DiT",
        "path": "ComfyUI/models/longcat/LongCat-Video-Avatar-1.6/base_model_int8/",
        "icon": "chip",
    },
}
INDEX_SHARDS_ITEMS = (
    ("diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model-00001-of-00006.safetensors"),
    ("quantized_model.safetensors.index.json", "quantized_model-00001-of-00004.safetensors"),
)


def _port(schema, name):
    for port in schema.inputs:
        if port.name == name:
            return port
    raise AssertionError(f"Missing input port: {name}")


def _selector_modes():
    source = SELECTOR.read_text(encoding="utf-8")
    block = source.split("const MODES = {", 1)[1].split("\n};", 1)[0]
    modes = {}
    for key, body in re.findall(r"\n  (\w+): \{\n(.*?)\n  \},", block + "\n", flags=re.S):
        modes[key] = dict(re.findall(r'(\w+): "([^"]*)"', body))
    return modes


def _run_execute(node_module, mode, *, lora="longcat-avatar-dmd_lora.safetensors"):
    calls = []

    def fake_loader(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace()

    node_module.load_longcat_video_model = fake_loader
    node_module.attach_self_managed_lifecycle = lambda value: None
    node_module._resolve_official_checkpoint_path = lambda selected, auto, companion_asset_source="official": f"<checkpoint:{selected}:{auto}>"
    node_module.LongCat_Video_SM_Model.execute(mode, "sageattn", True, "LongCat-Video-Avatar-vae.safetensors", lora)
    return calls


def _write_checkpoint(root, subfolder, index_name, shard_name, *, extra=(), skip=()):
    files = {
        f"{subfolder}/config.json": "{}",
        f"{subfolder}/{index_name}": '{"metadata":{"total_size":1},"weight_map":{"layer.weight":"' + shard_name + '"}}',
        f"{subfolder}/{shard_name}": "x",
        **{path: "x" for path in extra},
    }
    for relative, text in files.items():
        if relative in skip:
            continue
        path = Path(root, *relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class Avatar15SurfaceCharacterizationTests(unittest.TestCase):
    def test_model_node_inputs_and_first_three_options_are_unchanged(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Model.define_schema()

            self.assertEqual([port.name for port in schema.inputs], [*V15_INPUTS, "companion_asset_source", "comfyorg_dit_file"])
            self.assertEqual(list(_port(schema, "inference_weight_mode").options)[:3], V15_MODES)
            self.assertEqual(node_module.INFERENCE_WEIGHT_MODES[:3], V15_MODES)

    def test_avatar_v15_default_checkpoint_names_are_unchanged(self):
        with loaded_longcat_node_module() as node_module:
            self.assertEqual(
                node_module._resolve_official_checkpoint_name("official_sharded"),
                "LongCat-Video-Avatar-1.5/base_model/diffusion_pytorch_model.safetensors.index.json",
            )
            self.assertEqual(
                node_module._resolve_official_checkpoint_name("official_int8_sharded"),
                "LongCat-Video-Avatar-1.5/base_model_int8/quantized_model.safetensors.index.json",
            )
            self.assertEqual(node_module._resolve_official_checkpoint_name("single_file_safetensors"), "none")
            self.assertEqual(
                node_module._resolve_single_file_model_name("single_file_safetensors"),
                "LongCat-Video-Avatar-1.5-int8.safetensors",
            )
            self.assertIsNone(node_module._resolve_single_file_model_name("official_int8_sharded"))

    def test_saved_avatar_v15_workflow_mode_is_still_a_valid_option_at_the_same_position(self):
        workflow = json.loads(WORKFLOW.read_text(encoding="utf-8"))
        node = next(item for item in workflow["nodes"] if item["type"] == "LongCat_Video_SM_Model")

        self.assertEqual(len(node["widgets_values"]), len(V15_INPUTS))
        self.assertEqual(node["widgets_values"][0], "official_sharded")
        with loaded_longcat_node_module() as node_module:
            self.assertEqual(node_module.INFERENCE_WEIGHT_MODES.index("official_sharded"), 1)

    def test_avatar_v15_modes_call_the_loader_with_the_same_arguments(self):
        with loaded_longcat_node_module() as node_module:
            single = _run_execute(node_module, "single_file_safetensors")[0]
            sharded = _run_execute(node_module, "official_sharded")[0]
            int8 = _run_execute(node_module, "official_int8_sharded")[0]

            self.assertEqual(len(single[0]), 4)
            self.assertTrue(single[0][0].endswith("LongCat-Video-Avatar-1.5-int8.safetensors"))
            self.assertEqual(
                single[1],
                {"use_int8": True, "checkpoint_source": "single_file_safetensors", "attention_mode": "sageattn"},
            )
            for (args, kwargs), mode, int8_flag in ((sharded, "official_sharded", False), (int8, "official_int8_sharded", True)):
                with self.subTest(mode=mode):
                    self.assertIsNone(args[0])
                    self.assertEqual(len(args), 4)
                    expected = {
                        "use_int8": int8_flag,
                        "checkpoint_source": mode,
                        "official_checkpoint_path": f"<checkpoint:{mode}:True>",
                        "attention_mode": "sageattn",
                    }
                    self.assertEqual({key: kwargs[key] for key in expected}, expected)

    def test_avatar_v15_auto_download_uses_the_avatar_v15_folder(self):
        with loaded_longcat_node_module() as node_module:
            recorded = []

            def fake_download(manifest):
                recorded.append(manifest)
                _write_checkpoint(
                    manifest.local_dir,
                    "base_model",
                    "diffusion_pytorch_model.safetensors.index.json",
                    "diffusion_pytorch_model-00001-of-00006.safetensors",
                )

            node_module.download_missing_checkpoint_assets = fake_download

            result = node_module._resolve_official_checkpoint_path("official_sharded", True)

            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0].model_dir_name, "LongCat-Video-Avatar-1.5")
            self.assertEqual(recorded[0].repo_id, "meituan-longcat/LongCat-Video-Avatar-1.5")
            self.assertEqual(result, recorded[0].local_dir)

    def test_selector_entries_for_avatar_v15_are_unchanged(self):
        modes = _selector_modes()

        for key, expected in V15_SELECTOR_ENTRIES.items():
            with self.subTest(mode=key):
                self.assertEqual(modes[key], expected)


class Avatar16SurfaceTests(unittest.TestCase):
    def test_modes_are_appended_in_order_and_the_inputs_keep_their_order(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Model.define_schema()

            self.assertEqual(list(_port(schema, "inference_weight_mode").options), V15_MODES + V16_MODES + [CONVROT_MODE])
            self.assertEqual(node_module.INFERENCE_WEIGHT_MODES, V15_MODES + V16_MODES + [CONVROT_MODE])
            self.assertEqual([port.name for port in schema.inputs], [*V15_INPUTS, "companion_asset_source", "comfyorg_dit_file"])

    def test_default_checkpoint_names_follow_the_avatar_v16_layout(self):
        with loaded_longcat_node_module() as node_module:
            self.assertEqual(
                node_module._resolve_official_checkpoint_name("official_v16_sharded"),
                "LongCat-Video-Avatar-1.6/base_model/diffusion_pytorch_model.safetensors.index.json",
            )
            self.assertEqual(
                node_module._resolve_official_checkpoint_name("official_v16_int8_sharded"),
                "LongCat-Video-Avatar-1.6/base_model_int8/quantized_model.safetensors.index.json",
            )
            for mode in V16_MODES:
                self.assertIsNone(node_module._resolve_single_file_model_name(mode))
            with self.assertRaisesRegex(ValueError, "Unsupported inference_weight_mode"):
                node_module._resolve_official_checkpoint_name("official_v17_sharded")

    def test_every_mode_selects_its_model_type_and_precision_for_the_loader(self):
        expected = {
            "single_file_safetensors": ("avatar-v1.5", True),
            "official_sharded": ("avatar-v1.5", False),
            "official_int8_sharded": ("avatar-v1.5", True),
            "official_v16_sharded": ("avatar-v1.6", False),
            "official_v16_int8_sharded": ("avatar-v1.6", True),
        }
        with loaded_longcat_node_module() as node_module:
            for mode, (model_type, use_int8) in expected.items():
                with self.subTest(mode=mode):
                    (args, kwargs), = _run_execute(node_module, mode)

                    self.assertEqual(kwargs.get("model_type", "avatar-v1.5"), model_type)
                    self.assertEqual(kwargs["use_int8"], use_int8)
                    self.assertEqual(kwargs["checkpoint_source"], mode)
                    self.assertEqual(kwargs["attention_mode"], "sageattn")
                    if mode != "single_file_safetensors":
                        self.assertIn("model_type", kwargs)
                        self.assertIsNone(args[0])
                        self.assertEqual(kwargs["official_checkpoint_path"], f"<checkpoint:{mode}:True>")

    def test_avatar_v16_modes_pass_the_selected_lora_on_for_the_contract_to_ignore(self):
        with loaded_longcat_node_module() as node_module:
            (args, _kwargs), = _run_execute(node_module, "official_v16_sharded", lora="longcat-avatar-dmd_lora.safetensors")

            self.assertTrue(args[2].endswith("longcat-avatar-dmd_lora.safetensors"))

    def test_complete_avatar_v16_checkpoint_is_selected_without_a_download(self):
        for mode, subfolder, index_name, shard_name in (
            ("official_v16_sharded", "base_model", *INDEX_SHARDS_ITEMS[0]),
            ("official_v16_int8_sharded", "base_model_int8", *INDEX_SHARDS_ITEMS[1]),
        ):
            with self.subTest(mode=mode), loaded_longcat_node_module() as node_module:
                root = Path(node_module.folder_paths.models_dir, "longcat", "LongCat-Video-Avatar-1.6")
                extra = ["loraA/lora.safetensors", "loraB/lora.safetensors"]
                if "int8" in mode:
                    extra.append(f"{subfolder}/quantization_config.json")
                _write_checkpoint(root, subfolder, index_name, shard_name, extra=extra)
                node_module.download_missing_checkpoint_assets = lambda manifest: self.fail("must not download")

                selected = node_module._resolve_official_checkpoint_path(mode, False)

                self.assertEqual(
                    os.path.normcase(selected),
                    os.path.normcase(str(root / subfolder / index_name)),
                )

    def test_an_incomplete_avatar_v16_checkpoint_names_the_missing_lora_and_downloads_into_its_own_folder(self):
        with loaded_longcat_node_module() as node_module:
            root = Path(node_module.folder_paths.models_dir, "longcat", "LongCat-Video-Avatar-1.6")
            index_name, shard_name = INDEX_SHARDS_ITEMS[0]
            _write_checkpoint(root, "base_model", index_name, shard_name, extra=["loraA/lora.safetensors"])

            with self.assertRaisesRegex(FileNotFoundError, "missing: loraB/lora.safetensors"):
                node_module._resolve_official_checkpoint_path("official_v16_sharded", False)

            recorded = []

            def fake_download(manifest):
                recorded.append(manifest)
                _write_checkpoint(
                    manifest.local_dir,
                    "base_model",
                    index_name,
                    shard_name,
                    extra=["loraA/lora.safetensors", "loraB/lora.safetensors"],
                )

            node_module.download_missing_checkpoint_assets = fake_download

            result = node_module._resolve_official_checkpoint_path("official_v16_sharded", True)

            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0].repo_id, "meituan-longcat/LongCat-Video-Avatar-1.6")
            self.assertEqual(recorded[0].revision, "acfc628244201fc53fb6fe8a8903c5bac9bdf68f")  # pragma: allowlist secret
            self.assertEqual(recorded[0].model_dir_name, "LongCat-Video-Avatar-1.6")
            self.assertEqual(result, recorded[0].local_dir)

    def test_selector_shows_the_avatar_v16_cards_after_the_avatar_v15_cards(self):
        modes = _selector_modes()

        self.assertEqual(list(modes), V15_MODES + V16_MODES + [CONVROT_MODE])
        self.assertEqual(modes[CONVROT_MODE]["title"], "Comfy-Org 1.6 ConvRot")
        for key, expected in V16_SELECTOR_ENTRIES.items():
            with self.subTest(mode=key):
                self.assertEqual(modes[key], expected)

    def test_selector_titles_do_not_collide_with_the_avatar_v15_title_regular_expressions(self):
        titles = [entry["title"] for entry in _selector_modes().values()]

        self.assertEqual(len(titles), len(set(titles)))
        # tests/e2e/current-frontend.spec.mjs locates cards with /Official INT8/; it must match one card only.
        self.assertEqual([title for title in titles if re.search(r"Official INT8", title)], ["Official INT8"])


if __name__ == "__main__":
    unittest.main()
