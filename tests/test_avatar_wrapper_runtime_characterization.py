import ast
import types
import unittest
from contextlib import contextmanager
from pathlib import Path

from LongCat_Video.sampler_contract import expected_output_frames


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py"
MULTI = ROOT / "LongCat_Video" / "run_demo_avatar_multi_audio_to_video.py"


class _Settings:
    height = 480
    width = 832
    num_frames = 93
    num_cond_frames = 13
    num_inference_steps = 8
    text_guidance_scale = 1.0
    audio_guidance_scale = 1.0
    ref_img_index = 10
    mask_frame_range = 3
    generator = "seeded-generator"


class _Profiler:
    def __init__(self):
        self.phases = []
        self.children = []

    @contextmanager
    def phase(self, label, **metadata):
        self.phases.append((label, metadata))
        yield

    def child(self, label):
        self.children.append(label)
        return f"profile:{label}"


class _Embedding:
    def __init__(self, label, frames=300):
        self.label = label
        self.shape = (frames, 5, 8)


class _Frame:
    size = (832, 480)


class _Latent:
    def __getitem__(self, key):
        return self

    def clone(self):
        return "ref-latent"


class _Mask:
    def __setitem__(self, key, value):
        pass

    def __iadd__(self, other):
        return self

    def __gt__(self, other):
        return self

    def to(self, device):
        self.device = device
        return self


class _Torch:
    @staticmethod
    def zeros(shape):
        return _Mask()

    @staticmethod
    def tensor(value):
        return value

    @staticmethod
    def where(condition, when_true, when_false):
        return _Mask()

    @staticmethod
    def stack(values, dim=0):
        result = _Mask()
        result.values = tuple(values)
        result.dim = dim
        return result


class _Pipe:
    model_type = "avatar-v1.5"
    # The wrappers read the LoRA-mix state from the DiT to decide the continuation KV-cache policy.
    dit = types.SimpleNamespace(lora_mix_config=None)

    def __init__(self):
        self.calls = []

    def _call(self, route, kwargs):
        self.calls.append((route, kwargs))
        return object(), _Latent()

    def generate_at2v(self, **kwargs):
        return self._call("at2v", kwargs)

    def generate_ai2v(self, **kwargs):
        return self._call("ai2v", kwargs)

    def generate_avc(self, **kwargs):
        return self._call("avc", kwargs)


class _RuntimeHarness:
    def __init__(self):
        self.index_segments = []
        self.single_slices = []
        self.multi_slices = []
        self.validated_segments = []
        self.trim_targets = []
        self.loaded_images = []

    def namespace(self):
        return {
            "AVATAR_V15": "avatar-v1.5",
            "PIL": types.SimpleNamespace(Image=object()),
            "np": object(),
            "torch": _Torch(),
            "ensure_debug_profiler": lambda profiler: profiler or _Profiler(),
            "prepare_generation_settings": lambda **kwargs: _Settings(),
            "build_audio_center_indices": self.build_indices,
            "slice_audio_embedding": self.slice_single,
            "slice_and_concatenate_audio_embeddings": self.slice_multi,
            "pipeline_output_to_frames": lambda output, **kwargs: [_Frame() for _ in range(93)],
            "frames_to_output_tensor": lambda frames, **kwargs: ("tensor", len(frames)),
            "append_continuation_frames": self.append_frames,
            "validate_final_output_tensor": self.validate_final,
            "trim_generated_output": self.trim_output,
            "expected_output_frames": expected_output_frames,
            "load_image": self.load_image,
            "torch_gc": lambda: None,
        }

    def build_indices(self, *, full_audio_frames, segment_idx, audio_stride):
        self.index_segments.append((full_audio_frames, segment_idx, audio_stride))
        return ((segment_idx,),)

    def slice_single(self, embedding, center_indices, **kwargs):
        self.single_slices.append((embedding.label, center_indices, kwargs["device"]))
        return f"single:{embedding.label}:{center_indices[0][0]}"

    def slice_multi(self, embeddings, center_indices, **kwargs):
        labels = tuple(embedding.label for embedding in embeddings)
        self.multi_slices.append((labels, center_indices, kwargs["device"]))
        return f"multi:{','.join(labels)}:{center_indices[0][0]}"

    @staticmethod
    def append_frames(generated_frames, continuation_frames, *, num_cond_frames, expected_frames, **kwargs):
        combined = [*generated_frames, *continuation_frames[num_cond_frames:]]
        if len(combined) != expected_frames:
            raise AssertionError((len(combined), expected_frames))
        return combined, ("tensor", len(combined))

    def validate_final(self, output_tensor, *, num_segments):
        self.validated_segments.append((output_tensor, num_segments))

    def trim_output(self, output_tensor, *, target_output_frames):
        self.trim_targets.append(target_output_frames)
        return ("trimmed", output_tensor, target_output_frames)

    def load_image(self, path):
        self.loaded_images.append(path)
        return types.SimpleNamespace(size=(832, 480))


def _load_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


class AvatarWrapperRuntimeCharacterizationTests(unittest.TestCase):
    def test_single_routes_preserve_initial_differences_and_continuation_contract(self):
        for stage, initial_route in (("at2v", "at2v"), ("ai2v", "ai2v")):
            harness = _RuntimeHarness()
            namespace = harness.namespace()
            generate = _load_function(SINGLE, "generate", namespace)
            pipe = _Pipe()
            profiler = _Profiler()

            result = generate(
                pipe,
                {"audio_stride": 1, "full_audio_emb": _Embedding("right"), "num_segments": 2, "target_output_frames": 150},
                {"prompt_embeds": "positive", "negative_prompt_embeds": "negative", "text": "text"},
                "cuda:0",
                42,
                stage,
                "portrait.png",
                "480p",
                4.0,
                4.0,
                50,
                10,
                3,
                True,
                debug_profile=profiler,
            )

            self.assertEqual([route for route, _ in pipe.calls], [initial_route, "avc"])
            initial = pipe.calls[0][1]
            continuation = pipe.calls[1][1]
            self.assertNotIn("ref_target_masks", initial)
            self.assertEqual(initial["generator"], "seeded-generator")
            self.assertEqual(initial["audio_emb"], "single:right:0")
            self.assertFalse(continuation["offload_kv_cache"])
            self.assertEqual(continuation["ref_latent"], "ref-latent")
            self.assertEqual(continuation["audio_emb"], "single:right:1")
            self.assertEqual(harness.index_segments, [(300, 0, 1), (300, 1, 1)])
            self.assertEqual(harness.validated_segments[-1][1], 2)
            self.assertEqual(harness.trim_targets, [150])
            self.assertEqual(result, ("trimmed", ("tensor", 173), 150))
            self.assertEqual(harness.loaded_images, ["portrait.png"] if stage == "ai2v" else [])

    def test_single_rejects_unknown_initial_route_without_pipeline_dispatch(self):
        harness = _RuntimeHarness()
        generate = _load_function(SINGLE, "generate", harness.namespace())
        pipe = _Pipe()
        with self.assertRaisesRegex(NotImplementedError, "unsupported"):
            generate(
                pipe,
                {"audio_stride": 1, "full_audio_emb": _Embedding("right"), "num_segments": 1},
                {},
                "cpu",
                1,
                "unsupported",
                None,
                "480p",
                1.0,
                1.0,
                8,
                10,
                3,
                False,
            )
        self.assertEqual(pipe.calls, [])

    def test_multi_preserves_audio_mask_order_and_route_specific_keywords(self):
        harness = _RuntimeHarness()
        namespace = harness.namespace()
        _load_function(MULTI, "resolve_person_bbox_coordinates", namespace)
        generate_multi = _load_function(MULTI, "generate_multi", namespace)
        pipe = _Pipe()
        condition = {
            "audio_stride": 1,
            "full_audio_emb": _Embedding("right"),
            "left_full_audio_emb": _Embedding("left"),
            "back_full_audio_emb": _Embedding("background"),
            "num_segments": 2,
            "use_background_silent_audio": True,
            "left_person_bbox": None,
            "right_person_bbox": None,
            "other_person_bbox": [0, 0, 10, 10],
            "target_output_frames": 160,
        }

        result = generate_multi(
            pipe,
            condition,
            {"prompt_embeds": "positive", "negative_prompt_embeds": "negative", "text": "text"},
            "cuda:0",
            42,
            "two-people.png",
            "480p",
            4.0,
            4.0,
            50,
            10,
            3,
            True,
        )

        self.assertEqual([route for route, _ in pipe.calls], ["ai2v", "avc"])
        initial = pipe.calls[0][1]
        continuation = pipe.calls[1][1]
        self.assertEqual(
            [labels for labels, _, _ in harness.multi_slices],
            [("left", "right", "background"), ("left", "right", "background")],
        )
        self.assertEqual(initial["audio_emb"], "multi:left,right,background:0")
        self.assertEqual(continuation["audio_emb"], "multi:left,right,background:1")
        self.assertIs(initial["ref_target_masks"], continuation["ref_target_masks"])
        self.assertEqual(len(initial["ref_target_masks"].values), 4)
        self.assertFalse(continuation["offload_kv_cache"])
        self.assertEqual(continuation["ref_latent"], "ref-latent")
        self.assertEqual(harness.trim_targets, [160])
        self.assertEqual(result, ("trimmed", ("tensor", 173), 160))

    def test_multi_omits_background_audio_and_extra_masks_when_disabled(self):
        harness = _RuntimeHarness()
        namespace = harness.namespace()
        _load_function(MULTI, "resolve_person_bbox_coordinates", namespace)
        generate_multi = _load_function(MULTI, "generate_multi", namespace)
        pipe = _Pipe()

        generate_multi(
            pipe,
            {
                "audio_stride": 1,
                "full_audio_emb": _Embedding("right"),
                "left_full_audio_emb": _Embedding("left"),
                "back_full_audio_emb": None,
                "num_segments": 1,
                "use_background_silent_audio": False,
                "left_person_bbox": [0, 0, 480, 416],
                "right_person_bbox": [0, 416, 480, 832],
                "other_person_bbox": None,
                "target_output_frames": 93,
            },
            {"prompt_embeds": "positive", "negative_prompt_embeds": "negative", "text": "text"},
            "cpu",
            7,
            "two-people.png",
            "480p",
            4.0,
            4.0,
            50,
            10,
            3,
            False,
        )

        initial = pipe.calls[0][1]
        self.assertEqual([route for route, _ in pipe.calls], ["ai2v"])
        self.assertEqual(harness.multi_slices[0][0], ("left", "right"))
        self.assertEqual(len(initial["ref_target_masks"].values), 3)


if __name__ == "__main__":
    unittest.main()
