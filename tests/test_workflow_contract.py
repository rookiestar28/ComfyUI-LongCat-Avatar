import json
import unittest
from pathlib import Path


WORKFLOW_PATH = Path("example_workflows/longcat-avatar1.5.json")
NODE_SOURCE_PATH = Path("LongCat_Video_node.py")


def load_workflow():
    return json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))


def nodes_by_type(workflow):
    return {node["type"]: node for node in workflow["nodes"]}


def link_ids(workflow):
    return {link[0] for link in workflow["links"]}


def input_by_name(node, name):
    for input_item in node["inputs"]:
        if input_item["name"] == name:
            return input_item
    raise AssertionError(f"Missing input: {name}")


class WorkflowContractTests(unittest.TestCase):
    def test_longcat_nodes_are_attributed_to_the_release_package(self):
        workflow = load_workflow()
        custom_nodes = [node for node in workflow["nodes"] if node["type"].startswith("LongCat_")]

        self.assertTrue(custom_nodes)
        for node in custom_nodes:
            self.assertIn("cnr_id", node["properties"])
            self.assertIn("ver", node["properties"])
            self.assertEqual(node["properties"]["cnr_id"], "comfyui-longcat-avatar")

        for node in workflow["nodes"]:
            if node["type"].startswith("LongCat_"):
                continue
            if "cnr_id" in node.get("properties", {}):
                self.assertEqual(node["properties"]["cnr_id"], "comfy-core")

    def test_example_workflow_uses_supported_longcat_nodes(self):
        workflow_nodes = nodes_by_type(load_workflow())

        for node_type in (
            "LongCat_Video_SM_Model",
            "LongCat_Video_SM_WhisperModel",
            "LongCat_Video_SM_Encode",
            "LongCat_Video_SM_Audio",
            "LongCat_Video_SM_Sampler",
            "LongCat_Video_SM_VocalModel",
            "LongCat_Video_SM_Vocal",
        ):
            self.assertIn(node_type, workflow_nodes)

        self.assertNotIn("AudioEncoderLoader", workflow_nodes)

    def test_model_workflow_uses_current_official_sharded_schema(self):
        model_node = nodes_by_type(load_workflow())["LongCat_Video_SM_Model"]

        self.assertEqual(model_node["widgets_values"], [
            "official_sharded",
            "sageattn",
            True,
            "LongCat-Video-Avatar-vae.safetensors",
            "longcat-avatar-dmd_lora.safetensors",
        ])

    def test_sampler_workflow_declares_video_defaults(self):
        sampler_node = nodes_by_type(load_workflow())["LongCat_Video_SM_Sampler"]

        self.assertEqual(sampler_node["widgets_values"][0], "ai2v")
        self.assertEqual(sampler_node["widgets_values"][10:], ["", "cuda", False])
        self.assertEqual(sampler_node["outputs"][0]["name"], "image")
        self.assertEqual(sampler_node["outputs"][1]["name"], "video_path")
        self.assertEqual(sampler_node["outputs"][1]["type"], "STRING")

    def test_sampler_uses_audio_crop_native_mux_link(self):
        workflow = load_workflow()
        workflow_nodes = nodes_by_type(workflow)
        sampler = workflow_nodes["LongCat_Video_SM_Sampler"]
        crop = workflow_nodes["LongCat_Video_SM_AudioCrop"]
        mux_input = input_by_name(sampler, "mux_audio")
        matching_links = [
            link
            for link in workflow["links"]
            if link[0] == mux_input["link"]
        ]

        self.assertEqual(len(matching_links), 1)
        self.assertEqual(
            matching_links[0],
            [mux_input["link"], crop["id"], 0, sampler["id"], 4, "AUDIO"],
        )
        self.assertIn(mux_input["link"], crop["outputs"][0]["links"])
        self.assertEqual(workflow["last_link_id"], max(link[0] for link in workflow["links"]))

    def test_current_workflow_identity_and_custom_node_subset_remain_stable(self):
        workflow = load_workflow()

        self.assertEqual(workflow["id"], "24406e80-db5d-4681-95f1-673239e92a0d")
        self.assertEqual(workflow["revision"], 0)
        self.assertEqual(workflow["version"], 0.4)
        self.assertEqual(
            {node["type"] for node in workflow["nodes"] if node["type"].startswith("LongCat_")},
            {
                "LongCat_Video_SM_Audio",
                "LongCat_Video_SM_AudioCrop",
                "LongCat_Video_SM_Encode",
                "LongCat_Video_SM_Model",
                "LongCat_Video_SM_Sampler",
                "LongCat_Video_SM_Vocal",
                "LongCat_Video_SM_VocalModel",
                "LongCat_Video_SM_WhisperModel",
            },
        )

    def test_node_source_marks_gguf_as_unsupported(self):
        source = NODE_SOURCE_PATH.read_text(encoding="utf-8")

        self.assertNotIn("gguf_experimental_unsupported", source)
        self.assertNotIn('io.Combo.Input("gguf",', source)
        self.assertNotIn('add_model_folder_path("gguf"', source)

    def test_unvalidated_gguf_loader_helpers_are_not_present(self):
        utils_source = Path("LongCat_Video/utils.py").read_text(encoding="utf-8")
        node_source = NODE_SOURCE_PATH.read_text(encoding="utf-8")

        for token in (
            "GGUFQuantizationConfig",
            "GGUFQuantizer",
            "GGUFReader",
            "load_gguf_checkpoint",
            "set_gguf2meta_model",
            "apply_loras_gguf",
        ):
            self.assertNotIn(token, utils_source)
            self.assertNotIn(token, node_source)
        self.assertIn("GGUF DiT loading is not supported", utils_source)

    def test_sampler_source_exposes_bounded_distill_values(self):
        source = NODE_SOURCE_PATH.read_text(encoding="utf-8")

        self.assertIn('"steps",', source)
        self.assertIn("default=OFFICIAL_V15_DISTILL_STEPS", source)
        self.assertIn("min=OFFICIAL_V15_DISTILL_STEPS", source)
        self.assertIn("max=OFFICIAL_V15_DISTILL_STEPS", source)
        self.assertIn('"text_guidance_scale",', source)
        self.assertIn("default=OFFICIAL_V15_DISTILL_TEXT_CFG", source)
        self.assertIn('"audio_guidance_scale",', source)
        self.assertIn("default=OFFICIAL_V15_DISTILL_AUDIO_CFG", source)
        self.assertIn("optional=True", source)
        self.assertNotIn('io.Boolean.Input("save_video"', source)
        self.assertNotIn('io.String.Input("video_prefix"', source)

    def test_sampler_frontend_contract_is_recursive_and_version_agnostic(self):
        source = Path("js/longcat_sampler_contract.js").read_text(encoding="utf-8")

        self.assertIn("beforeConfigureGraph", source)
        self.assertIn("definitions?.subgraphs", source)
        self.assertIn("serializeValue", source)
        self.assertIn("image (optional for at2v)", source)
        self.assertIn("image (required for ai2v)", source)
        for forbidden in ("1.48.7", "1.50.3", "0.31.0", "package_version"):
            self.assertNotIn(forbidden, source)

    def test_public_workflow_exists_and_parses(self):
        self.assertTrue(WORKFLOW_PATH.is_file(), WORKFLOW_PATH)
        workflow = load_workflow()
        self.assertIn("nodes", workflow)
        self.assertIn("links", workflow)

    def test_current_ai2v_workflow_contract(self):
        workflow = load_workflow()
        workflow_nodes = nodes_by_type(workflow)
        audio_node = workflow_nodes["LongCat_Video_SM_Audio"]
        whisper_node = workflow_nodes["LongCat_Video_SM_WhisperModel"]
        vocal_model_node = workflow_nodes["LongCat_Video_SM_VocalModel"]
        vocal_node = workflow_nodes["LongCat_Video_SM_Vocal"]

        self.assertIsNone(input_by_name(audio_node, "left_audio")["link"])
        self.assertNotIn("num_segments", [item["name"] for item in audio_node["inputs"]])
        self.assertEqual(audio_node["widgets_values"], [25, "para", ""])
        self.assertEqual(whisper_node["widgets_values"], ["whisper-large-v3.safetensors"])
        self.assertEqual(vocal_model_node["widgets_values"], ["Kim_Vocal_2.onnx"])
        self.assertIn(input_by_name(vocal_node, "audio")["link"], link_ids(workflow))

    def test_public_workflow_does_not_embed_internal_paths(self):
        forbidden = (".planning", "reference/", "/mnt/", "/home/")

        text = WORKFLOW_PATH.read_text(encoding="utf-8")
        for token in forbidden:
            self.assertNotIn(token, text)

    def test_public_workflow_does_not_embed_local_media_filenames(self):
        workflow_nodes = nodes_by_type(load_workflow())

        self.assertEqual(workflow_nodes["LoadImage"]["widgets_values"][0], "")
        self.assertEqual(workflow_nodes["LoadAudio"]["widgets_values"][0], "")

    def test_audio_crop_has_a_dedicated_direct_core_preview_sink(self):
        workflow = load_workflow()
        crop = next(node for node in workflow["nodes"] if node["type"] == "LongCat_Video_SM_AudioCrop")
        previews = [node for node in workflow["nodes"] if node["type"] == "PreviewAudio"]
        preview_ids = {node["id"] for node in previews}
        direct_links = [
            link
            for link in workflow["links"]
            if link[1] == crop["id"] and link[3] in preview_ids
        ]

        self.assertEqual(len(previews), 2)
        self.assertEqual(len(direct_links), 1)
        self.assertIn(direct_links[0][0], crop["outputs"][0]["links"])
        self.assertEqual(previews[0]["properties"]["cnr_id"], "comfy-core")
        self.assertEqual(previews[1]["properties"]["cnr_id"], "comfy-core")


if __name__ == "__main__":
    unittest.main()
