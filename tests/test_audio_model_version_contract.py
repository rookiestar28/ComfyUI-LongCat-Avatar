"""Contract tests for the model-version-aware Avatar audio conditioning.

Avatar 1.6 prepares its audio differently from Avatar 1.5: upstream skips the loudness normalization before Whisper
and prepares one more second of audio. Nothing may change for Avatar 1.5. These tests pin the Avatar 1.5 behavior
and describe the Avatar 1.6 behavior, and they check that an encoded payload is tied to the model that consumes it.

The embedded runtime imports torch, numpy and other heavy packages, and the required Tier 1 environment has none of
them. The single-audio wrapper is therefore imported under small stand-ins, the same pattern as
``tests/test_multi_avatar_runtime_hygiene.py``, so the real ``get_audio_emb`` source runs against recording fakes.
No test loads a weight or reaches the network.

Two kinds of tests live here:

* ``PinBeforeChangeTests`` and the 1.5 half of ``UpstreamPaddingRuleTests`` use only names that exist before the
  change. They must pass before and after it.
* The other classes describe the new behavior. They drive public entry points that already exist
  (``get_audio_emb``, ``build_sampler_execution_request``, the node schemas) so that each one fails for the expected
  reason before the change, and not only because a name is missing.

Upstream references (LongCat-Video 58eb336), read-only, for the semantics restated below:

* ``run_demo_avatar_single_audio_to_video.py`` ``use_loudness_norm = args.model_type != "avatar-v1.6"`` and
  ``audio_process_duration = generate_duration + 1.0``.
* The padding is ``math.ceil((audio_process_duration - len(audio) / sr) * sr)``; see ``UpstreamPaddingRuleTests``.
"""

from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
import importlib
import inspect
import json
import math
from pathlib import Path
import random
import sys
import types
import unittest

from LongCat_Video import audio_contract, sampler_contract
from tests.support.comfy_stubs import loaded_longcat_node_module
from tests.test_lora_mix_sampling_contract import _model, _run_sampler, _spy_dit

try:  # Tier 2 only: the required Tier 1 environment has no numpy.
    import numpy as _REAL_NUMPY
except ImportError:  # pragma: no cover - exercised in Tier 1
    _REAL_NUMPY = None

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py"
NODE = ROOT / "LongCat_Video_node.py"
EXAMPLE_WORKFLOW = ROOT / "example_workflows" / "longcat-avatar1.5.json"
SINGLE_MODULE = "LongCat_Video.run_demo_avatar_single_audio_to_video"

V15 = "avatar-v1.5"
V16 = "avatar-v1.6"
SAMPLE_RATE = 16000
SAVE_FPS = 25
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "COMBO", "BOOLEAN"}
PERSON_BOXES = [[0, 0, 10, 10], [0, 20, 10, 30], [0, 40, 10, 50]]
FIELDS = ("model_type", "loudness_normalized")


# --------------------------------------------------------------------------------------------
# Fakes and the stand-in loader for the single-audio wrapper
# --------------------------------------------------------------------------------------------


class FakeEmbedding:
    """An embedding that only carries the ``[T, 5, 1280]`` shape the contract validates."""

    def __init__(self, frames: int):
        self.shape = (int(frames), 5, 1280)


class _WhisperEncoder:
    def to(self, *_args):
        return self


def _module(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _list_numpy():
    return _module(
        "numpy",
        float32="float32",
        uint8="uint8",
        array=lambda value, dtype=None: value,
        zeros_like=lambda value: [0.0 for _ in value],
        concatenate=lambda values: [item for value in values for item in value],
        append=lambda value, values: list(value) + list(values),
    )


@contextmanager
def loaded_single_runtime():
    """Import the real single-audio wrapper with stand-ins for the heavy packages."""
    package = "LongCat_Video.longcat_video"
    stand_ins = {
        "PIL": _module("PIL"),
        "PIL.Image": _module("PIL.Image"),
        "numpy": _list_numpy(),
        "torch": _module("torch", cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)),
        "transformers": _module("transformers", AutoTokenizer=object, UMT5EncoderModel=object),
        "diffusers": _module("diffusers"),
        "diffusers.utils": _module("diffusers.utils", load_image=lambda path: None),
        "librosa": _module("librosa", load=lambda *args, **kwargs: ([0.0], SAMPLE_RATE)),
        "safetensors": _module("safetensors"),
        "safetensors.torch": _module("safetensors.torch", load_file=lambda *args, **kwargs: {}),
        f"{package}.pipeline_longcat_video_avatar": _module(
            f"{package}.pipeline_longcat_video_avatar",
            LongCatVideoAvatarPipeline=object,
            get_audio_embedding_whisper=lambda *args, **kwargs: None,
            get_audio_embedding_whisper_=lambda *args, **kwargs: None,
        ),
        f"{package}.modules.scheduling_flow_match_euler_discrete": _module(
            f"{package}.modules.scheduling_flow_match_euler_discrete", FlowMatchEulerDiscreteScheduler=object
        ),
        f"{package}.modules.autoencoder_kl_wan": _module(
            f"{package}.modules.autoencoder_kl_wan", AutoencoderKLWan=object
        ),
        f"{package}.modules.avatar.longcat_video_dit_avatar": _module(
            f"{package}.modules.avatar.longcat_video_dit_avatar", LongCatVideoAvatarTransformer3DModel=object
        ),
        f"{package}.modules.quantization": _module(
            f"{package}.modules.quantization",
            load_quantized_dit=lambda *args, **kwargs: None,
            get_config=lambda *args, **kwargs: None,
        ),
        f"{package}.audio_process": _module(
            f"{package}.audio_process",
            get_audio_encoder=lambda *args, **kwargs: None,
            get_audio_feature_extractor=lambda *args, **kwargs: None,
        ),
    }
    previous = {name: sys.modules.get(name) for name in stand_ins}
    before = set(sys.modules)
    sys.modules.pop(SINGLE_MODULE, None)
    try:
        sys.modules.update(stand_ins)
        yield importlib.import_module(SINGLE_MODULE)
    finally:
        # Modules first imported while the stand-ins were active would keep references to them.
        for name in [name for name in sys.modules if name not in before and name.startswith("LongCat_Video")]:
            sys.modules.pop(name, None)
        sys.modules.pop(SINGLE_MODULE, None)
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _Recorder:
    """Stands in for the two Whisper embedding functions and records what each call received."""

    def __init__(self):
        self.calls: list[types.SimpleNamespace] = []

    def _record(self, kind, speech, fps, sample_rate, kwargs):
        self.calls.append(types.SimpleNamespace(kind=kind, length=len(speech), kwargs=dict(kwargs)))
        return FakeEmbedding(int(len(speech) / sample_rate * fps))

    def dict_encoder(self, encoder, extractor, speech, fps=25, device="cpu", sample_rate=SAMPLE_RATE, **kwargs):
        return self._record("dict", speech, fps, sample_rate, kwargs)

    def plain_encoder(self, encoder, speech, fps=25, device="cpu", sample_rate=SAMPLE_RATE, **kwargs):
        return self._record("plain", speech, fps, sample_rate, kwargs)


def encode(module, *, model_type=None, mode="single", encoder="dict", seconds=5.0, numpy_module=None):
    """Run the wrapper's real ``get_audio_emb``; return ``(payload, recorded Whisper calls)``."""
    recorder = _Recorder()
    module.get_audio_embedding_whisper = recorder.dict_encoder
    module.get_audio_embedding_whisper_ = recorder.plain_encoder
    count = int(seconds * SAMPLE_RATE)
    if numpy_module is None:
        speech, left_speech = [0.01] * count, [0.02] * count
    else:
        module.np = numpy_module
        speech = numpy_module.full(count, 0.01, dtype=numpy_module.float32)
        left_speech = numpy_module.full(count, 0.02, dtype=numpy_module.float32)
    module.prepare_audio = lambda audio, sample_rate=SAMPLE_RATE: (audio, SAMPLE_RATE)
    audio_encoder = {"audio_encoder": _WhisperEncoder(), "audio_feature_extractor": object()} if encoder == "dict" else object()
    arguments = {} if model_type is None else {"model_type": model_type}
    payload = module.get_audio_emb(
        audio_encoder,
        speech,
        None if mode == "single" else left_speech,
        "para",
        SAVE_FPS,
        "cpu",
        PERSON_BOXES if mode == "background" else None,
        **arguments,
    )
    return payload, recorder.calls


MODES = (("single", 1), ("two_speakers", 2), ("background", 3))
ENCODERS = ("dict", "plain")


def effective_flag(call):
    return call.kwargs.get("use_loudness_norm", True)


def expected_length(payload, extra_seconds):
    duration = audio_contract.calculate_generate_duration(SAVE_FPS, payload["num_segments"])
    return audio_contract.target_sample_count(duration + extra_seconds, SAMPLE_RATE)


def port_by_name(schema, name):
    for port in schema.inputs:
        if port.name == name:
            return port
    raise AssertionError(f"Missing input port: {name}")


def widget_order(schema):
    """Widget order the frontend builds: required widgets first, then optional ones."""
    ordered = [port for port in schema.inputs if not port.optional] + [port for port in schema.inputs if port.optional]
    return [port.name for port in ordered if port.port_type in WIDGET_TYPES]


def function_node(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path.name}")


def legacy(payload):
    """The same payload as an encode made before the version fields existed."""
    return {key: value for key, value in payload.items() if key not in FIELDS}


def sampler_request(audio_conditioning, **overrides):
    arguments = dict(
        image=object(), stage_1="ai2v", resolution="480p", seed=1, steps=8, text_guidance_scale=1.0,
        audio_guidance_scale=1.0, ref_img_index=10, mask_frame_range=3, block_num=1, mux_audio_path="",
        offload_device="cpu",
    )
    arguments.update(overrides)
    return sampler_contract.build_sampler_execution_request(audio_conditioning, **arguments)


# --------------------------------------------------------------------------------------------
# Pins that must hold before and after the change
# --------------------------------------------------------------------------------------------


class PinBeforeChangeTests(unittest.TestCase):
    def test_every_whisper_call_keeps_loudness_normalization_for_the_default_version(self):
        with loaded_single_runtime() as module:
            for model_type in (None, V15):
                for mode, calls_expected in MODES:
                    for encoder in ENCODERS:
                        with self.subTest(model_type=model_type, mode=mode, encoder=encoder):
                            _, calls = encode(module, model_type=model_type, mode=mode, encoder=encoder)

                            self.assertEqual(len(calls), calls_expected)
                            self.assertEqual({call.kind for call in calls}, {encoder})
                            self.assertEqual([effective_flag(call) for call in calls], [True] * calls_expected)

    def test_audio_is_prepared_to_the_generate_duration_for_the_default_version(self):
        with loaded_single_runtime() as module:
            for model_type in (None, V15):
                for mode, _ in MODES:
                    with self.subTest(model_type=model_type, mode=mode):
                        payload, calls = encode(module, model_type=model_type, mode=mode)

                        self.assertEqual({call.length for call in calls}, {expected_length(payload, 0.0)})

    def test_mask_frame_range_defaults_are_three_everywhere(self):
        with loaded_longcat_node_module() as node_module:
            sampler_schema = node_module.LongCat_Video_SM_Sampler.define_schema()
            window_schema = node_module.LongCat_Video_SM_AudioWindow.define_schema()
            sampler_signature = inspect.signature(node_module.LongCat_Video_SM_Sampler.execute)

        self.assertEqual(port_by_name(sampler_schema, "mask_frame_range").default, 3)
        self.assertEqual(port_by_name(window_schema, "mask_frame_range").default, 3)
        self.assertEqual(sampler_signature.parameters["mask_frame_range"].default, 3)
        window_signature = inspect.signature(sampler_contract.build_audio_window_payload)
        self.assertEqual(window_signature.parameters["mask_frame_range"].default, 3)

    def test_whisper_loader_node_keeps_loading_under_avatar_v15(self):
        tree = ast.parse(NODE.read_text(encoding="utf-8"))
        loader = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LongCat_Video_SM_WhisperModel"
        )
        calls = [
            node for node in ast.walk(loader)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("get_audio_encoder", "get_audio_feature_extractor")
        ]

        self.assertEqual(sorted(call.func.id for call in calls), ["get_audio_encoder", "get_audio_feature_extractor"])
        for call in calls:
            literals = [arg.value for arg in call.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
            self.assertIn(V15, literals, call.func.id)

    def test_saved_avatar_v15_workflow_widget_values_still_map_to_their_widgets(self):
        workflow = json.loads(EXAMPLE_WORKFLOW.read_text(encoding="utf-8"))
        node = next(item for item in workflow["nodes"] if item["type"] == "LongCat_Video_SM_Audio")
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Audio.define_schema()

        widgets = widget_order(schema)
        self.assertEqual(node["widgets_values"], [25, "para", ""])
        self.assertEqual(widgets[:3], ["save_fps", "audio_type", "p_box"])
        self.assertLessEqual(len(node["widgets_values"]), len(widgets))


# --------------------------------------------------------------------------------------------
# The padding rule against upstream
# --------------------------------------------------------------------------------------------


def _plugin_padded(duration, length):
    added = audio_contract.target_sample_count(duration, SAMPLE_RATE) - length
    return length + added if added > 0 else length


def _upstream_padded(duration, length):
    added = math.ceil((duration - length / SAMPLE_RATE) * SAMPLE_RATE)
    return length + added if added > 0 else length


def signed_padding_differences(extra_seconds, duration_of):
    """Counts of ``plugin - upstream`` padded lengths over a fixed grid (frame rates, segments, lengths)."""
    rng = random.Random(133)
    counts: Counter = Counter()
    for save_fps in (8, 12, 16, 24, 25, 30, 50, 60):
        for segments in range(1, 41):
            duration = duration_of(audio_contract.calculate_generate_duration(save_fps, segments))
            target = math.ceil(duration * SAMPLE_RATE)
            lengths = set(range(max(1, target - 4), target + 5))
            lengths.update(int(duration * SAMPLE_RATE * fraction) for fraction in (0.25, 0.5, 0.75, 0.9, 0.99))
            lengths.update(rng.randint(1, target) for _ in range(8))
            for length in lengths:
                if length >= 1:
                    counts[_plugin_padded(duration, length) - _upstream_padded(duration, length)] += 1
    return counts


class UpstreamPaddingRuleTests(unittest.TestCase):
    """The plugin pads to ``ceil(D * sr)``; upstream pads by ``ceil((D - len / sr) * sr)``.

    In exact arithmetic the two give the same length. With floats they can differ by one trailing zero sample.
    Observed over this grid (8 frame rates, 1 to 40 segments, 22 lengths around each target, 7,040 cases per
    duration) the two are never more than one sample apart. The counts of ``plugin - upstream`` are:
    for the generate duration, 6,156 equal, 872 with the plugin one sample shorter, and 12 with the plugin one
    sample longer; for the generate duration plus one second, 6,173 equal, 853 shorter, and 14 longer.
    One trailing zero sample does not matter: the embedding length is ``int(len / sr * fps)``, and the
    Avatar 1.6 audio keeps ``save_fps`` frames of unused slack. The plugin keeps its own rule, which the
    Avatar 1.5 path already uses.
    """

    def test_default_duration_stays_within_one_sample_of_upstream(self):
        counts = signed_padding_differences(0.0, lambda duration: duration)

        self.assertLessEqual(set(counts), {-1, 0, 1}, dict(counts))
        self.assertGreater(counts[0], 0)

    def test_avatar_v16_duration_stays_within_one_sample_of_upstream(self):
        counts = signed_padding_differences(
            1.0, lambda duration: audio_contract.audio_processing_duration(duration, V16)
        )

        self.assertLessEqual(set(counts), {-1, 0, 1}, dict(counts))
        self.assertGreater(counts[0], 0)


# --------------------------------------------------------------------------------------------
# The contract: helpers, payload fields, window propagation, and the pairing check
# --------------------------------------------------------------------------------------------


def avatar_payload(model_type=None, **overrides):
    arguments = {"full_audio_emb": FakeEmbedding(200), "num_segments": 2}
    if model_type is not None:
        arguments["model_type"] = model_type
    arguments.update(overrides)
    return audio_contract.build_avatar_audio_payload(**arguments)


class ContractTests(unittest.TestCase):
    def test_loudness_normalization_is_skipped_only_for_avatar_v16(self):
        self.assertIs(audio_contract.uses_loudness_normalization(V15), True)
        self.assertIs(audio_contract.uses_loudness_normalization(V16), False)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            audio_contract.uses_loudness_normalization("avatar-v9")

    def test_processing_duration_adds_one_second_only_for_avatar_v16(self):
        for duration in (3.72, 6.92, 12.625):
            with self.subTest(duration=duration):
                self.assertEqual(audio_contract.audio_processing_duration(duration, V15), duration)
                self.assertEqual(audio_contract.audio_processing_duration(duration, V16), duration + 1.0)
        for invalid in (0, -1.0):
            with self.assertRaises(ValueError):
                audio_contract.audio_processing_duration(invalid, V15)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            audio_contract.audio_processing_duration(3.72, "avatar-v9")

    def test_avatar_payload_records_the_model_type_and_the_derived_loudness_flag(self):
        default = avatar_payload()
        explicit_v15 = avatar_payload(V15)
        v16 = avatar_payload(V16)

        self.assertEqual((default["model_type"], default["loudness_normalized"]), (V15, True))
        self.assertEqual((explicit_v15["model_type"], explicit_v15["loudness_normalized"]), (V15, True))
        self.assertEqual((v16["model_type"], v16["loudness_normalized"]), (V16, False))
        for payload in (default, explicit_v15, v16):
            audio_contract.validate_audio_conditioning_payload(payload)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            avatar_payload("avatar-v9")

    def test_multi_speaker_payload_records_the_same_fields(self):
        speakers = {"left": FakeEmbedding(200), "right": FakeEmbedding(200)}
        default = audio_contract.build_multi_speaker_audio_payload(speakers, num_segments=2)
        v16 = audio_contract.build_multi_speaker_audio_payload(speakers, num_segments=2, model_type=V16)

        self.assertEqual((default["model_type"], default["loudness_normalized"]), (V15, True))
        self.assertEqual((v16["model_type"], v16["loudness_normalized"]), (V16, False))
        audio_contract.validate_audio_conditioning_payload(v16)

    def test_payload_validation_checks_the_fields_only_when_present(self):
        payload = avatar_payload(V16)

        audio_contract.validate_audio_conditioning_payload(legacy(payload))
        for value in ("avatar-v9", 7):
            with self.subTest(model_type=value):
                with self.assertRaises(ValueError):
                    audio_contract.validate_audio_conditioning_payload({**payload, "model_type": value})
        with self.assertRaises(TypeError):
            audio_contract.validate_audio_conditioning_payload({**payload, "loudness_normalized": "yes"})

    def test_a_payload_without_the_field_reads_as_avatar_v15(self):
        self.assertEqual(audio_contract.audio_payload_model_type({}), V15)
        self.assertEqual(audio_contract.audio_payload_model_type(legacy(avatar_payload(V16))), V15)
        self.assertEqual(audio_contract.audio_payload_model_type(avatar_payload(V16)), V16)

    def test_audio_window_propagates_both_fields_and_leaves_a_legacy_payload_alone(self):
        for model_type, flag in ((V15, True), (V16, False)):
            with self.subTest(model_type=model_type):
                window = sampler_contract.build_audio_window_payload(avatar_payload(model_type))

                self.assertEqual((window["model_type"], window["loudness_normalized"]), (model_type, flag))
        window = sampler_contract.build_audio_window_payload(legacy(avatar_payload(V15)))
        self.assertFalse(set(FIELDS) & set(window))

    def test_sampler_accepts_a_matching_payload_and_a_legacy_payload_for_avatar_v15(self):
        for payload, model_type in (
            ({"left_full_audio_emb": None, "model_type": V15}, V15),
            ({"left_full_audio_emb": None}, V15),
            ({"left_full_audio_emb": None, "model_type": V16}, V16),
        ):
            with self.subTest(payload=payload, model_type=model_type):
                self.assertEqual(sampler_request(payload, model_type=model_type).mode, "single")

    def test_sampler_rejects_a_payload_encoded_for_the_other_version_in_both_directions(self):
        for encoded_for, model_type in ((V15, V16), (V16, V15)):
            with self.subTest(encoded_for=encoded_for, model_type=model_type):
                with self.assertRaises(ValueError) as caught:
                    sampler_request({"left_full_audio_emb": None, "model_type": encoded_for}, model_type=model_type)

                message = str(caught.exception)
                self.assertIn(encoded_for, message)
                self.assertIn(model_type, message)
                self.assertIn("model_version", message)

    def test_sampler_rejects_a_legacy_payload_for_a_model_of_another_version(self):
        with self.assertRaises(ValueError) as caught:
            sampler_request({"left_full_audio_emb": None}, model_type=V16)

        message = str(caught.exception)
        self.assertIn(V15, message)
        self.assertIn(V16, message)
        self.assertIn("model_version", message)
        self.assertIn("without", message)

    def test_sampler_uses_avatar_v15_when_no_model_type_is_passed(self):
        with self.assertRaisesRegex(ValueError, "model_version"):
            sampler_request({"left_full_audio_emb": None, "model_type": V16})

    def test_sampler_rejects_an_unsupported_payload_value(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            sampler_request({"left_full_audio_emb": None, "model_type": "avatar-v9"}, model_type=V15)

    def test_existing_input_errors_still_come_first(self):
        with self.assertRaises(ValueError) as caught:
            sampler_request({"left_full_audio_emb": None, "model_type": V15}, model_type=V16, stage_1="not-a-stage")

        self.assertNotIn("model_version", str(caught.exception))


# --------------------------------------------------------------------------------------------
# The encode path
# --------------------------------------------------------------------------------------------


class EncodeBehaviorTests(unittest.TestCase):
    def test_avatar_v16_skips_loudness_normalization_on_every_whisper_call(self):
        with loaded_single_runtime() as module:
            for mode, calls_expected in MODES:
                for encoder in ENCODERS:
                    with self.subTest(mode=mode, encoder=encoder):
                        payload, calls = encode(module, model_type=V16, mode=mode, encoder=encoder)

                        self.assertEqual(len(calls), calls_expected)
                        self.assertEqual([call.kwargs.get("use_loudness_norm", "missing") for call in calls], [False] * calls_expected)
                        self.assertEqual((payload["model_type"], payload["loudness_normalized"]), (V16, False))

    def test_avatar_v15_passes_the_flag_explicitly_and_records_the_default_fields(self):
        with loaded_single_runtime() as module:
            for mode, calls_expected in MODES:
                for encoder in ENCODERS:
                    with self.subTest(mode=mode, encoder=encoder):
                        payload, calls = encode(module, model_type=V15, mode=mode, encoder=encoder)

                        self.assertEqual([call.kwargs.get("use_loudness_norm", "missing") for call in calls], [True] * calls_expected)
                        self.assertEqual((payload["model_type"], payload["loudness_normalized"]), (V15, True))

    def test_avatar_v16_prepares_one_more_second_of_audio_in_every_case(self):
        with loaded_single_runtime() as module:
            for mode, _ in MODES:
                for encoder in ENCODERS:
                    with self.subTest(mode=mode, encoder=encoder):
                        payload, calls = encode(module, model_type=V16, mode=mode, encoder=encoder)

                        self.assertEqual({call.length for call in calls}, {expected_length(payload, 1.0)})
                        self.assertGreater(expected_length(payload, 1.0), expected_length(payload, 0.0))

    def test_the_segment_plan_and_trimming_fields_do_not_depend_on_the_version(self):
        with loaded_single_runtime() as module:
            for mode, _ in MODES:
                with self.subTest(mode=mode):
                    v15, _ = encode(module, model_type=V15, mode=mode)
                    v16, _ = encode(module, model_type=V16, mode=mode)

                    for key in ("num_segments", "target_output_frames", "generate_duration", "save_fps", "audio_type"):
                        self.assertEqual(v15[key], v16[key], key)
                    self.assertEqual(
                        v15["generate_duration"],
                        audio_contract.calculate_generate_duration(SAVE_FPS, v15["num_segments"]),
                    )

    def test_an_unsupported_model_type_fails_before_any_audio_work(self):
        with loaded_single_runtime() as module:
            recorder = _Recorder()
            module.get_audio_embedding_whisper = recorder.dict_encoder
            module.prepare_audio = lambda *args, **kwargs: self.fail("audio must not be prepared")

            with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
                module.get_audio_emb(
                    {"audio_encoder": _WhisperEncoder(), "audio_feature_extractor": object()},
                    [0.01] * SAMPLE_RATE, None, "para", SAVE_FPS, "cpu", None, model_type="avatar-v9",
                )

            self.assertEqual(recorder.calls, [])


@unittest.skipIf(_REAL_NUMPY is None, "numpy is installed only in the Tier 2 environment")
class RealNumpyFidelityTests(unittest.TestCase):
    """The padding assertions again with real numpy arrays in place of the list stand-in."""

    def test_padded_lengths_with_real_arrays(self):
        with loaded_single_runtime() as module:
            for model_type, extra in ((V15, 0.0), (V16, 1.0)):
                for mode, _ in MODES:
                    with self.subTest(model_type=model_type, mode=mode):
                        payload, calls = encode(module, model_type=model_type, mode=mode, numpy_module=_REAL_NUMPY)

                        self.assertEqual({call.length for call in calls}, {expected_length(payload, extra)})


# --------------------------------------------------------------------------------------------
# The node surface
# --------------------------------------------------------------------------------------------


class NodeSurfaceTests(unittest.TestCase):
    def test_audio_encode_gets_a_trailing_optional_model_version_combo(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Audio.define_schema()

        names = [port.name for port in schema.inputs]
        port = port_by_name(schema, "model_version")
        self.assertEqual(names[:5], ["audio_encoder", "audio", "save_fps", "audio_type", "p_box"])
        self.assertEqual(names[-1], "model_version")
        self.assertEqual((port.port_type, port.options, port.default, port.optional), ("COMBO", [V15, V16], V15, True))
        self.assertTrue(port_by_name(schema, "left_audio").optional)
        self.assertEqual(widget_order(schema), ["save_fps", "audio_type", "p_box", "model_version"])
        self.assertIn("model", (port.tooltip or "").lower())

    def test_audio_encode_execute_keeps_its_shape_and_forwards_the_version(self):
        with loaded_longcat_node_module() as node_module:
            calls = []
            node_module.clear_comfyui_cache = lambda: None
            node_module.parse_person_boxes = lambda value: "boxes"
            node_module.get_audio_emb = lambda *args, **kwargs: calls.append((args, kwargs)) or {"num_segments": 1}
            signature = inspect.signature(node_module.LongCat_Video_SM_Audio.execute)

            node_module.LongCat_Video_SM_Audio.execute("encoder", "audio", 25, "para", "", left_audio=None)
            node_module.LongCat_Video_SM_Audio.execute(
                "encoder", "audio", 25, "para", "", left_audio=None, model_version=V16
            )

        self.assertEqual(signature.parameters["model_version"].default, V15)
        self.assertEqual(
            list(signature.parameters)[:6], ["audio_encoder", "audio", "save_fps", "audio_type", "p_box", "left_audio"]
        )
        self.assertEqual(calls[0][0], ("encoder", "audio", None, "para", 25, "cuda:0"))
        self.assertEqual(calls[0][1], {"p_box": "boxes", "model_type": V15})
        self.assertEqual(calls[1][1], {"p_box": "boxes", "model_type": V16})

    def test_the_sampler_refuses_a_mismatched_payload_before_any_runtime_work(self):
        with loaded_longcat_node_module() as node_module:
            events = []
            _run_sampler(
                node_module, _model(V16, _spy_dit(events)), events, au_cond={"left_full_audio_emb": None, "model_type": V16}
            )
            self.assertIn("lease_enter", events)  # control: the harness runs an Avatar 1.6 model end to end

            events = []
            with self.assertRaisesRegex(ValueError, "model_version"):
                _run_sampler(node_module, _model(V16, _spy_dit(events)), events, au_cond={"left_full_audio_emb": None})

            self.assertNotIn("runtime_plan", events)
            self.assertNotIn("lease_enter", events)


# --------------------------------------------------------------------------------------------
# Sweep and guards
# --------------------------------------------------------------------------------------------


class GuardAndSweepTests(unittest.TestCase):
    def test_every_whisper_call_in_get_audio_emb_passes_the_one_flag(self):
        function = function_node(SINGLE, "get_audio_emb")
        calls = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("get_audio_embedding_whisper", "get_audio_embedding_whisper_")
        ]

        self.assertEqual(len(calls), 8)
        for call in calls:
            flags = [keyword.value for keyword in call.keywords if keyword.arg == "use_loudness_norm"]
            self.assertEqual(len(flags), 1, ast.dump(call)[:80])
            self.assertIsInstance(flags[0], ast.Name)
            self.assertEqual(flags[0].id, "use_loudness_norm")

    def test_every_length_computation_uses_the_processing_duration(self):
        function = function_node(SINGLE, "get_audio_emb")
        assigned = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "audio_process_duration" for target in node.targets)
        ]
        # One assignment per branch: the two-speaker branch and the single-audio branch.
        self.assertEqual(len(assigned), 2)
        for assignment in assigned:
            self.assertEqual(getattr(assignment.value.func, "id", None), "audio_processing_duration")

        lengths = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("target_sample_count", "audio_prepare_multi")
        ]
        self.assertEqual(sorted(getattr(call.func, "id") for call in lengths), ["audio_prepare_multi", "target_sample_count"])
        for call in lengths:
            duration = call.args[2] if call.func.id == "audio_prepare_multi" else call.args[0]
            self.assertEqual(getattr(duration, "id", None), "audio_process_duration", call.func.id)

    def test_get_audio_emb_records_the_model_type_on_its_payload(self):
        function = function_node(SINGLE, "get_audio_emb")
        builder = next(
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "build_avatar_audio_payload"
        )

        self.assertIn("model_type", [keyword.arg for keyword in builder.keywords])

    def test_the_audio_contract_imports_only_the_standard_library_and_the_model_contract(self):
        tree = ast.parse((ROOT / "LongCat_Video" / "audio_contract.py").read_text(encoding="utf-8"))
        imported = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(("." * node.level) + (node.module or ""))

        self.assertEqual(imported, {"__future__", "collections.abc", "math", "os", "typing", ".model_contract"})

    def test_the_guard_comments_state_their_invariants(self):
        contract_text = (ROOT / "LongCat_Video" / "audio_contract.py").read_text(encoding="utf-8")
        wrapper_text = SINGLE.read_text(encoding="utf-8")

        self.assertIn("silently degrade lip-sync", contract_text)
        self.assertIn("never as a reason to skip the check", contract_text)
        self.assertIn("every Whisper call", wrapper_text)
        self.assertIn("falls back to normalizing", wrapper_text)


if __name__ == "__main__":
    unittest.main()
