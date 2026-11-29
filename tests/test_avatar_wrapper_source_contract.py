import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py"
MULTI = ROOT / "LongCat_Video" / "run_demo_avatar_multi_audio_to_video.py"


def function_by_name(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def call_keywords(function, attribute):
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attribute:
            return {keyword.arg: keyword.value for keyword in node.keywords}
    raise AssertionError(f"Missing call: {attribute}")


class AvatarWrapperSourceContractTests(unittest.TestCase):
    def test_node_facing_public_signatures_remain_stable(self):
        single_tree = ast.parse(SINGLE.read_text(encoding="utf-8"))
        multi_tree = ast.parse(MULTI.read_text(encoding="utf-8"))
        expected = {
            "load_longcat_video_model": [
                "model_path", "vae_path", "distill_checkpoint_path", "node_longcat_path", "use_int8",
                "model_type", "checkpoint_source", "official_checkpoint_path", "attention_mode",
                "companion_asset_source", "companion_paths",
            ],
            "get_audio_emb": [
                "audio_encoder", "audio", "left_audio", "audio_type", "save_fps", "device", "p_box", "model_type",
            ],
            "load_audio_vocal": ["vocal_separator_path", "audio_output_dir_temp", "checkpoint_dir"],
            "get_audio_vocal": ["vocal_separator", "raw_speech_path", "audio_output_dir_temp"],
            "generate": [
                "pipe", "condition", "te_cond", "device", "seed", "stage_1", "cond_image", "resolution",
                "text_guidance_scale", "audio_guidance_scale", "num_inference_steps", "ref_img_index",
                "mask_frame_range", "use_distill", "model_type", "debug_profile",
            ],
        }
        for name, arguments in expected.items():
            self.assertEqual([arg.arg for arg in function_by_name(single_tree, name).args.args], arguments)
        loader = function_by_name(single_tree, "load_longcat_video_model")
        source_default, paths_default = loader.args.defaults[-2:]
        self.assertIsInstance(source_default, ast.Name)
        self.assertEqual(source_default.id, "OFFICIAL_COMPANION_ASSETS")
        self.assertIsNone(ast.literal_eval(paths_default))
        self.assertEqual(
            [arg.arg for arg in function_by_name(multi_tree, "generate_multi").args.args],
            [
                "pipe", "condition", "te_cond", "device", "seed", "cond_image", "resolution",
                "text_guidance_scale", "audio_guidance_scale", "num_inference_steps", "ref_img_index",
                "mask_frame_range", "use_distill", "debug_profile",
            ],
        )

    def test_wrappers_delegate_common_runtime_boundary_without_hiding_pipeline_differences(self):
        single_source = SINGLE.read_text(encoding="utf-8")
        multi_source = MULTI.read_text(encoding="utf-8")
        for source in (single_source, multi_source):
            self.assertIn("from .avatar_runtime_boundary import (", source)
            self.assertIn("prepare_generation_settings", source)
            self.assertIn("build_audio_center_indices", source)
            self.assertIn("append_continuation_frames", source)
            self.assertIn("validate_final_output_tensor", source)
            self.assertIn("trim_generated_output", source)

        single_tree = ast.parse(single_source)
        multi_tree = ast.parse(multi_source)
        single_generate = function_by_name(single_tree, "generate")
        multi_generate = function_by_name(multi_tree, "generate_multi")
        self.assertIsNotNone(call_keywords(single_generate, "generate_at2v"))
        self.assertNotIn("ref_target_masks", call_keywords(single_generate, "generate_ai2v"))
        self.assertIn("ref_target_masks", call_keywords(multi_generate, "generate_ai2v"))
        self.assertIn("ref_target_masks", call_keywords(multi_generate, "generate_avc"))
        for function in (single_generate, multi_generate):
            avc = call_keywords(function, "generate_avc")
            self.assertIsInstance(avc["offload_kv_cache"], ast.Constant)
            self.assertFalse(avc["offload_kv_cache"].value)
            self.assertIn("ref_latent", avc)
            self.assertIn("ref_img_index", avc)
            self.assertIn("mask_frame_range", avc)

    def test_multi_wrapper_drops_retired_demo_surface_and_comment_only_imports(self):
        source = MULTI.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_roots = {
            alias.name.split(".")[0]
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        imported_names = {
            alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertTrue({"json", "argparse", "datetime"}.isdisjoint(imported_roots))
        self.assertTrue(
            {
                "AutoTokenizer", "UMT5EncoderModel", "FlowMatchEulerDiscreteScheduler",
                "AutoencoderKLWan", "LongCatVideoAvatarTransformer3DModel", "load_quantized_dit",
                "get_audio_encoder", "get_audio_feature_extractor", "save_video_ffmpeg",
            }.isdisjoint(imported_names)
        )
        self.assertNotIn("# def _parse_args", source)
        self.assertNotIn("dist.init_process_group", source)
        self.assertNotIn("merge_speech_path", source)
        comment_lines = sum(1 for line in source.splitlines() if line.lstrip().startswith("#"))
        self.assertLess(comment_lines, 60)
        self.assertLess(len(source.splitlines()), 360)

    def test_shared_boundary_stays_light_and_immutable(self):
        path = ROOT / "LongCat_Video" / "avatar_runtime_boundary.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = {
            alias.name.split(".")[0]
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertTrue({"torch", "numpy", "PIL", "librosa", "soundfile", "diffusers", "transformers"}.isdisjoint(imports))
        settings = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AvatarGenerationSettings")
        decorators = {ast.unparse(decorator) for decorator in settings.decorator_list}
        self.assertIn("dataclass(frozen=True)", decorators)
        assigned_names = {
            target.id
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in ((node.targets if isinstance(node, ast.Assign) else [node.target]))
            if isinstance(target, ast.Name)
        }
        self.assertTrue(assigned_names.issubset({"DEFAULT_AUDIO_CONTEXT_RADIUS"}))


if __name__ == "__main__":
    unittest.main()
