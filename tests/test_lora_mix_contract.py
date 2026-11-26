"""Contract tests for the Avatar 1.6 runtime capability port (upstream LongCat-Video 58eb336).

The embedded runtime imports torch, pyloudnorm and other heavy packages, and the repository venv has
none of them. These tests therefore extract the real source of each function with ``ast`` and run it
against small fakes, the same pattern as ``tests/test_avatar_wrapper_runtime_characterization.py``.
They need no torch, no pyloudnorm, no CUDA and no model file, so they run, and do not skip, in the
required environment. A later reference to ``torch`` inside an extracted LoRA-mix method fails the
test by name, because the extraction namespace has no ``torch``.

Two groups of tests live here:

* characterization tests pin behavior that exists before the port and must stay true after it;
* port tests describe the new capability and fail until it is ported.

Upstream references (LongCat-Video 58eb336):

* ``longcat_video/modules/avatar/longcat_video_dit_avatar.py``:
  ``LongCatVideoAvatarTransformer3DModel.enable_lora_mix`` and ``.set_lora_mix_step``.
* ``longcat_video/pipeline_longcat_video_avatar.py``: the per-step hook in the denoising loops, and
  ``LongCatVideoAvatarPipeline.get_audio_embedding`` / ``.get_audio_embedding_whisper`` with
  ``use_loudness_norm``.
"""

from __future__ import annotations

import ast
import copy
import functools
import importlib
import inspect
import re
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "LongCat_Video"
DIT_PATH = RUNTIME_ROOT / "longcat_video" / "modules" / "avatar" / "longcat_video_dit_avatar.py"
PIPELINE_PATH = RUNTIME_ROOT / "longcat_video" / "pipeline_longcat_video_avatar.py"
DIT_CLASS = "LongCatVideoAvatarTransformer3DModel"
PIPELINE_CLASS = "LongCatVideoAvatarPipeline"
LOOP_METHODS = ("generate_at2v", "generate_ai2v", "generate_avc")
FLAG = "use_loudness_norm"


# --------------------------------------------------------------------------------------------
# Source extraction
# --------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_class(path: Path, class_name: str) -> ast.ClassDef:
    for node in _tree(path).body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise AssertionError(f"class {class_name} not found in {path.name}")


def _find_method(path: Path, class_name: str, name: str) -> ast.FunctionDef | None:
    for node in _find_class(path, class_name).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _find_function(path: Path, name: str) -> ast.FunctionDef | None:
    for node in _tree(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _require(node: ast.FunctionDef | None, label: str) -> ast.FunctionDef:
    """Fail by name, not with an import error, when the function is not in the source yet."""
    if node is None:
        raise AssertionError(f"{label}: method not found in the embedded runtime")
    return node


def _compile(node: ast.FunctionDef, namespace: dict, path: Path) -> object:
    """Compile one extracted function into ``namespace``. Decorators are dropped: they need torch."""
    clone = copy.deepcopy(node)
    clone.decorator_list = []
    module = ast.Module(body=[clone], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - extracted repository source
    return namespace[node.name]


def _expr(source: str) -> str:
    return ast.dump(ast.parse(source, mode="eval").body)


def _stmt(source: str) -> str:
    return ast.dump(ast.parse(source).body[0])


def _parameter_names(node: ast.FunctionDef) -> list[str]:
    return [arg.arg for arg in node.args.args]


def _parameter_default(node: ast.FunctionDef, name: str) -> ast.expr | None:
    args = node.args.args
    defaults = [None] * (len(args) - len(node.args.defaults)) + list(node.args.defaults)
    return dict(zip((a.arg for a in args), defaults)).get(name)


# --------------------------------------------------------------------------------------------
# Fakes for the DiT LoRA-mix methods
# --------------------------------------------------------------------------------------------


class _FakeNetwork:
    """Records the two calls a LoRA network receives from ``set_lora_mix_step``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.multiplier = 1.0
        self.use_lora = True

    def set_multiplier(self, multiplier: float) -> None:
        self.calls.append(("set_multiplier", multiplier))
        self.multiplier = multiplier

    def set_use_lora(self, flag: bool) -> None:
        self.calls.append(("set_use_lora", flag))
        self.use_lora = flag

    def state(self) -> tuple[float, bool]:
        return self.multiplier, self.use_lora


class _MixHost:
    """Stands in for the DiT: it holds the state the two methods read and write."""

    def __init__(self) -> None:
        self.lora_dict = {"dmd": _FakeNetwork(), "opsd": _FakeNetwork(), "spare": _FakeNetwork()}
        self.lora_mix_config = None
        self._lora_mix_active = None
        self.enabled_calls: list[list[str]] = []

    def enable_loras(self, lora_key_list=()) -> None:
        self.enabled_calls.append(list(lora_key_list))

    def mix_state(self) -> tuple[float, bool, float, bool]:
        return (*self.lora_dict["dmd"].state(), *self.lora_dict["opsd"].state())


def _make_mix_host() -> _MixHost:
    namespace: dict = {}  # no torch on purpose
    host = _MixHost()
    for name in ("enable_lora_mix", "set_lora_mix_step"):
        function = _compile(_require(_find_method(DIT_PATH, DIT_CLASS, name), f"{DIT_CLASS}.{name}"), namespace, DIT_PATH)
        setattr(host, name, types.MethodType(function, host))
    return host


# Expected (dmd multiplier, dmd use_lora, opsd multiplier, opsd use_lora) per step 0..7. A mixed step
# gives DMD `alpha` and OPSD `1 - alpha`; a later step gives DMD 0 and OPSD 1. The use_lora flag
# follows `multiplier != 0.0`.
_FULL = (1.0, True, 0.0, False)
_HALF = (0.5, True, 0.5, True)
_ZERO_ALPHA = (0.0, False, 1.0, True)
_PLAIN = (0.0, False, 1.0, True)
MIX_TABLES = {
    (4, 1.0): [_FULL] * 4 + [_PLAIN] * 4,
    (3, 0.5): [_HALF] * 3 + [_PLAIN] * 5,
    (8, 1.0): [_FULL] * 8,
    (1, 0.0): [_ZERO_ALPHA] * 1 + [_PLAIN] * 7,
}


# --------------------------------------------------------------------------------------------
# Fakes for the loudness switch
# --------------------------------------------------------------------------------------------

_UNSET = object()
NORMALIZED = -1.0


class _Reached(Exception):
    """Raised by a fake at the first downstream call after the normalization point."""

    def __init__(self, value: list) -> None:
        super().__init__("downstream call reached")
        self.value = value


class _FakePyln:
    """Counts loudness-meter use and replaces every sample with a marker value."""

    def __init__(self) -> None:
        self.meter_calls = 0
        self.normalize_calls = 0
        outer = self

        class Meter:
            def __init__(self, sample_rate) -> None:
                outer.meter_calls += 1

            def integrated_loudness(self, audio) -> float:
                return -30.0

        self.Meter = Meter
        self.normalize = types.SimpleNamespace(loudness=self._normalize)

    def _normalize(self, audio, loudness, lufs):
        self.normalize_calls += 1
        return [NORMALIZED] * len(audio)


class _FakeTorch:
    @staticmethod
    def no_grad():
        return lambda function: function

    @staticmethod
    def from_numpy(array):
        raise _Reached(list(array))


def _extractor(chunk, **_kwargs):
    raise _Reached(list(chunk))


WHISPER_TARGETS = ("module_encoder_path", "module_extractor_path", "pipeline_method")
SPEECH = [0.25] * 64


def _run_whisper(target: str, flag: object) -> tuple[list, _FakePyln]:
    """Run one Whisper function up to the first call after the normalization point."""
    pyln = _FakePyln()
    namespace = {"pyln": pyln, "torch": _FakeTorch(), "F": object()}
    kwargs = {} if flag is _UNSET else {FLAG: flag}

    if target == "module_encoder_path":
        function = _compile(
            _require(_find_function(PIPELINE_PATH, "get_audio_embedding_whisper_"), "get_audio_embedding_whisper_"),
            namespace,
            PIPELINE_PATH,
        )
        # Python looks up `audio_encoder.encode_audio` before it evaluates the arguments, so the fake
        # encoder needs the attribute; the sentinel is raised by `torch.from_numpy` afterwards.
        encoder = types.SimpleNamespace(dtype=None, encode_audio=lambda *_args, **_kwargs: None)
        call = lambda: function(encoder, SPEECH, **kwargs)  # noqa: E731
    elif target == "module_extractor_path":
        function = _compile(
            _require(_find_function(PIPELINE_PATH, "get_audio_embedding_whisper"), "get_audio_embedding_whisper"),
            namespace,
            PIPELINE_PATH,
        )
        call = lambda: function(types.SimpleNamespace(dtype=None), _extractor, SPEECH, **kwargs)  # noqa: E731
    elif target == "pipeline_method":
        method = _compile(
            _require(
                _find_method(PIPELINE_PATH, PIPELINE_CLASS, "get_audio_embedding_whisper"),
                f"{PIPELINE_CLASS}.get_audio_embedding_whisper",
            ),
            namespace,
            PIPELINE_PATH,
        )
        norm = _compile(
            _require(_find_method(PIPELINE_PATH, PIPELINE_CLASS, "_loudness_norm"), f"{PIPELINE_CLASS}._loudness_norm"),
            namespace,
            PIPELINE_PATH,
        )
        host = types.SimpleNamespace(audio_feature_extractor=_extractor, audio_encoder=types.SimpleNamespace(dtype=None))
        host._loudness_norm = types.MethodType(norm, host)
        call = lambda: method(host, SPEECH, **kwargs)  # noqa: E731
    else:  # pragma: no cover - guards the test table itself
        raise AssertionError(target)

    try:
        call()
    except _Reached as reached:
        return reached.value, pyln
    raise AssertionError(f"{target}: the downstream call after the normalization point was never reached")


# --------------------------------------------------------------------------------------------
# Characterization: behavior that exists before the port and must stay true after it
# --------------------------------------------------------------------------------------------


class GetModuleByNameCharacterizationTests(unittest.TestCase):
    """Upstream 58eb336 ``_get_module_by_name`` is identical to the embedded copy; it is not ported."""

    def _function(self):
        node = _require(_find_method(DIT_PATH, DIT_CLASS, "_get_module_by_name"), f"{DIT_CLASS}._get_module_by_name")
        return _compile(node, {}, DIT_PATH)

    def test_resolves_a_dotted_name_through_nested_attributes(self):
        leaf = object()
        root = types.SimpleNamespace(blocks=types.SimpleNamespace(**{"0": types.SimpleNamespace(attn=types.SimpleNamespace(proj=leaf))}))

        self.assertIs(self._function()(root, "blocks.0.attn.proj"), leaf)

    def test_missing_name_raises_value_error_naming_the_module(self):
        root = types.SimpleNamespace(blocks=types.SimpleNamespace())

        with self.assertRaisesRegex(ValueError, r"Cannot find module: blocks\.9\.attn"):
            self._function()(root, "blocks.9.attn")


class LoudnessNormalizationCharacterizationTests(unittest.TestCase):
    """Normalization runs by default in each Whisper function, before and after the port."""

    def test_default_call_normalizes_the_waveform(self):
        for target in WHISPER_TARGETS:
            with self.subTest(target=target):
                received, pyln = _run_whisper(target, _UNSET)

                self.assertEqual(received, [NORMALIZED] * len(SPEECH))
                self.assertEqual((pyln.meter_calls, pyln.normalize_calls), (1, 1))

    def test_wav2vec2_normalization_is_unconditional_and_has_no_flag(self):
        node = _require(
            _find_method(PIPELINE_PATH, PIPELINE_CLASS, "get_audio_embedding_wav2vec2"),
            f"{PIPELINE_CLASS}.get_audio_embedding_wav2vec2",
        )

        self.assertNotIn(FLAG, _parameter_names(node))
        self.assertNotIn(FLAG, ast.dump(node))
        calls = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and ast.dump(n.func) == _expr("self._loudness_norm")
        ]
        self.assertEqual(len(calls), 1)

    def test_existing_parameter_order_is_unchanged_so_keyword_callers_keep_working(self):
        expected = {
            "get_audio_embedding_whisper_": ["audio_encoder", "speech_array", "fps", "device", "sample_rate"],
            "get_audio_embedding_whisper": ["audio_encoder", "audio_feature_extractor", "speech_array", "fps", "device", "sample_rate"],
        }
        for name, names in expected.items():
            with self.subTest(function=name):
                node = _require(_find_function(PIPELINE_PATH, name), name)
                self.assertEqual([n for n in _parameter_names(node) if n != FLAG], names)
        for name, names in {
            "get_audio_embedding": ["self", "speech_array", "fps", "device", "sample_rate", "model_type"],
            "get_audio_embedding_whisper": ["self", "speech_array", "fps", "device", "sample_rate"],
        }.items():
            with self.subTest(method=name):
                node = _require(_find_method(PIPELINE_PATH, PIPELINE_CLASS, name), name)
                self.assertEqual([n for n in _parameter_names(node) if n != FLAG], names)


class _DispatchHost:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def get_audio_embedding_whisper(self, *args, **kwargs):
        self.calls.append(("whisper", args, kwargs))
        return "whisper-result"

    def get_audio_embedding_wav2vec2(self, *args, **kwargs):
        self.calls.append(("wav2vec2", args, kwargs))
        return "wav2vec2-result"


def _dispatch():
    node = _require(_find_method(PIPELINE_PATH, PIPELINE_CLASS, "get_audio_embedding"), f"{PIPELINE_CLASS}.get_audio_embedding")
    return _compile(node, {}, PIPELINE_PATH)


class DispatchCharacterizationTests(unittest.TestCase):
    """The dispatch routing is not changed by this item (see the hand-off for the 1.6 model type)."""

    def test_avatar_v15_routes_to_whisper_with_the_positional_prefix(self):
        host = _DispatchHost()

        result = _dispatch()(host, SPEECH, 25, "cpu", 16000, model_type="avatar-v1.5")

        self.assertEqual(result, "whisper-result")
        (route, args, kwargs), = host.calls
        self.assertEqual((route, args), ("whisper", (SPEECH, 25, "cpu", 16000)))
        self.assertIs(kwargs.get(FLAG, True), True)

    def test_avatar_v10_routes_to_wav2vec2_without_any_flag(self):
        host = _DispatchHost()

        result = _dispatch()(host, SPEECH, 32, "cpu", 16000, model_type="avatar-v1.0")

        self.assertEqual(result, "wav2vec2-result")
        self.assertEqual(host.calls, [("wav2vec2", (SPEECH, 32, "cpu", 16000), {})])

    def test_an_unlisted_model_type_still_returns_none(self):
        host = _DispatchHost()

        self.assertIsNone(_dispatch()(host, SPEECH, 25, "cpu", 16000, model_type="avatar-unlisted"))
        self.assertEqual(host.calls, [])


class DenoisingLoopCharacterizationTests(unittest.TestCase):
    def _loops(self, method_name: str) -> list[ast.For]:
        method = _require(_find_method(PIPELINE_PATH, PIPELINE_CLASS, method_name), f"{PIPELINE_CLASS}.{method_name}")
        return [n for n in ast.walk(method) if isinstance(n, ast.For) and ast.dump(n.iter) == _expr("enumerate(timesteps)")]

    def test_each_generate_method_has_one_step_loop_that_starts_with_the_interrupt_check(self):
        for name in LOOP_METHODS:
            with self.subTest(method=name):
                loops = self._loops(name)

                self.assertEqual(len(loops), 1)
                self.assertEqual(ast.dump(loops[0].target), ast.dump(ast.parse("i, t = 0, 0").body[0].targets[0]))
                self.assertEqual(ast.dump(loops[0].body[0]), _stmt("if self.interrupt:\n    continue"))

    def test_set_lora_mix_step_is_only_ever_called_inside_a_denoising_loop(self):
        inside: set[int] = set()
        for name in LOOP_METHODS:
            for loop in self._loops(name):
                inside.update(id(n) for n in ast.walk(loop))
        calls = [
            n
            for n in ast.walk(_tree(PIPELINE_PATH))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "set_lora_mix_step"
        ]

        self.assertTrue(all(id(call) in inside for call in calls))


class LocalPatchMarkerCharacterizationTests(unittest.TestCase):
    """Markers of local compatibility patches that no other test pins and the port must not disturb."""

    def test_dit_keeps_the_multi_lora_forward_and_device_move_helpers(self):
        for name in ("_create_multi_lora_forward", "_module_needs_move"):
            with self.subTest(method=name):
                self.assertIsNotNone(_find_method(DIT_PATH, DIT_CLASS, name))

    def test_pipeline_keeps_the_debug_profile_and_layer_streaming_hooks(self):
        tree = _tree(PIPELINE_PATH)
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

        for name in ("ensure_debug_profiler", "_streaming_model"):
            with self.subTest(name=name):
                self.assertIn(name, imported)
                self.assertIn(name, used)

    def test_dit_keeps_the_existing_lora_state_fields(self):
        init = _require(_find_method(DIT_PATH, DIT_CLASS, "__init__"), f"{DIT_CLASS}.__init__")
        # Compare source text: an assignment target carries a Store context, a read a Load context.
        assigned = {ast.unparse(t) for node in init.body if isinstance(node, ast.Assign) for t in node.targets}

        for field in ("lora_dict", "active_loras", "lora_runtime_offload"):
            with self.subTest(field=field):
                self.assertIn(f"self.{field}", assigned)


class ExcludedUpstreamCapabilityTests(unittest.TestCase):
    """The static merge, the RoPE/KV reorder and the GPU rotary cache are intentionally not ported."""

    def test_no_excluded_symbol_is_present_in_the_embedded_runtime(self):
        patterns = {name: re.compile(rf"\b{name}\b") for name in ("merge_lora", "_gpu_cos_sin_cache", "token_offset")}
        sources = sorted(RUNTIME_ROOT.rglob("*.py"))

        self.assertTrue(sources, "no embedded runtime source found")
        for path in sources:
            text = path.read_text(encoding="utf-8")
            for name, pattern in patterns.items():
                with self.subTest(file=path.relative_to(REPO_ROOT).as_posix(), symbol=name):
                    self.assertIsNone(pattern.search(text))


# --------------------------------------------------------------------------------------------
# Port: the DiT LoRA-mix capability
# --------------------------------------------------------------------------------------------


class LoraMixStepTests(unittest.TestCase):
    """Upstream 58eb336 ``LongCatVideoAvatarTransformer3DModel.enable_lora_mix`` / ``.set_lora_mix_step``."""

    def test_multiplier_and_use_lora_flag_follow_the_mix_schedule_at_every_step(self):
        for (mix_steps, alpha), table in MIX_TABLES.items():
            with self.subTest(mix_steps=mix_steps, alpha=alpha):
                host = _make_mix_host()
                host.enable_lora_mix("dmd", "opsd", alpha, mix_steps)

                self.assertEqual(host.mix_state(), table[0], "enable_lora_mix applies step 0")
                for step, expected in enumerate(table):
                    host.set_lora_mix_step(step)
                    self.assertEqual(host.mix_state(), expected, f"step {step}")

    def test_unchanged_mixed_state_does_not_touch_the_networks_again(self):
        host = _make_mix_host()
        host.enable_lora_mix("dmd", "opsd", 1.0, 4)
        first = [("set_multiplier", 1.0), ("set_use_lora", True)]
        self.assertEqual(host.lora_dict["dmd"].calls, first)
        self.assertEqual(host.lora_dict["opsd"].calls, [("set_multiplier", 0.0), ("set_use_lora", False)])

        for step in (1, 2, 3):
            host.set_lora_mix_step(step)
        self.assertEqual(len(host.lora_dict["dmd"].calls), 2, "steps 1-3 stay mixed")

        host.set_lora_mix_step(4)
        self.assertEqual(host.lora_dict["dmd"].calls, first + [("set_multiplier", 0.0), ("set_use_lora", False)])
        self.assertEqual(len(host.lora_dict["opsd"].calls), 4)

        for step in (5, 6, 7):
            host.set_lora_mix_step(step)
        self.assertEqual((len(host.lora_dict["dmd"].calls), len(host.lora_dict["opsd"].calls)), (4, 4), "steps 5-7 stay unmixed")

    def test_without_a_config_the_step_call_is_a_no_op(self):
        host = _make_mix_host()
        host.lora_dict = {}

        host.set_lora_mix_step(0)

        self.assertIsNone(host._lora_mix_active)
        self.assertIsNone(host.lora_mix_config)

    def test_enable_enables_exactly_the_two_keys_stores_the_config_and_applies_step_zero(self):
        host = _make_mix_host()

        host.enable_lora_mix("dmd", "opsd", 0.5, 3)

        self.assertEqual(host.enabled_calls, [["dmd", "opsd"]])
        self.assertEqual(host.lora_mix_config, {"dmd_key": "dmd", "opsd_key": "opsd", "mix_alpha": 0.5, "mix_steps": 3})
        self.assertIs(host._lora_mix_active, True)
        self.assertEqual(host.mix_state(), _HALF)
        self.assertEqual(host.lora_dict["spare"].calls, [], "a third loaded LoRA is never touched")

    def test_enable_again_restarts_the_schedule_at_step_zero(self):
        host = _make_mix_host()
        host.enable_lora_mix("dmd", "opsd", 1.0, 4)
        for step in range(8):
            host.set_lora_mix_step(step)
        self.assertEqual(host.mix_state(), _PLAIN)

        host.enable_lora_mix("dmd", "opsd", 1.0, 4)

        self.assertEqual(host.mix_state(), _FULL)
        self.assertEqual(host.enabled_calls, [["dmd", "opsd"]] * 2)

    def test_enable_again_applies_a_new_alpha_even_when_the_mixed_state_did_not_change(self):
        # Without the reset of the active state, step 0 would see "still mixed", return early, and
        # leave the networks at the previous alpha.
        host = _make_mix_host()
        host.enable_lora_mix("dmd", "opsd", 1.0, 8)
        self.assertEqual(host.mix_state(), _FULL)
        self.assertIs(host._lora_mix_active, True)

        host.enable_lora_mix("dmd", "opsd", 0.5, 8)

        self.assertEqual(host.mix_state(), _HALF)
        self.assertEqual(host.lora_mix_config["mix_alpha"], 0.5)

    def test_alpha_outside_zero_to_one_is_rejected_before_anything_is_enabled(self):
        for alpha in (-0.01, 1.01, 2.0):
            with self.subTest(alpha=alpha):
                host = _make_mix_host()

                with self.assertRaises(ValueError):
                    host.enable_lora_mix("dmd", "opsd", alpha, 4)

                self.assertEqual(host.enabled_calls, [])
                self.assertIsNone(host.lora_mix_config)
                self.assertEqual(host.lora_dict["dmd"].calls, [])

    def test_alpha_bounds_zero_and_one_are_accepted(self):
        for alpha in (0.0, 1.0):
            with self.subTest(alpha=alpha):
                host = _make_mix_host()
                host.enable_lora_mix("dmd", "opsd", alpha, 2)
                self.assertEqual(host.lora_mix_config["mix_alpha"], alpha)

    def test_a_key_that_is_not_loaded_raises_key_error_before_anything_is_enabled(self):
        for dmd_key, opsd_key, missing in (("nope", "opsd", "nope"), ("dmd", "gone", "gone"), ("nope", "gone", "nope")):
            with self.subTest(dmd_key=dmd_key, opsd_key=opsd_key):
                host = _make_mix_host()

                with self.assertRaises(KeyError) as raised:
                    host.enable_lora_mix(dmd_key, opsd_key, 0.5, 4)

                self.assertIn(missing, str(raised.exception))
                self.assertEqual(host.enabled_calls, [])
                self.assertIsNone(host.lora_mix_config)

    def test_dit_initializes_both_mix_attributes_to_none(self):
        init = _require(_find_method(DIT_PATH, DIT_CLASS, "__init__"), f"{DIT_CLASS}.__init__")
        top_level = [ast.dump(node) for node in init.body]

        for field in ("lora_mix_config", "_lora_mix_active"):
            with self.subTest(field=field):
                self.assertIn(_stmt(f"self.{field} = None"), top_level)

    def test_dit_defines_exactly_the_two_ported_methods_and_not_the_excluded_merge(self):
        names = [n.name for n in _find_class(DIT_PATH, DIT_CLASS).body if isinstance(n, ast.FunctionDef)]

        self.assertEqual(names.count("enable_lora_mix"), 1)
        self.assertEqual(names.count("set_lora_mix_step"), 1)
        self.assertNotIn("merge_lora", names)


# --------------------------------------------------------------------------------------------
# Port: the per-step hook
# --------------------------------------------------------------------------------------------


class LoraMixHookTests(unittest.TestCase):
    """Upstream 58eb336 pipeline: each denoising loop calls ``set_lora_mix_step(i)`` after the interrupt check."""

    HOOK = _stmt("if self.dit.lora_mix_config is not None:\n    self.dit.set_lora_mix_step(i)")

    def test_each_generate_method_has_exactly_one_guarded_hook_right_after_the_interrupt_check(self):
        for name in LOOP_METHODS:
            with self.subTest(method=name):
                method = _require(_find_method(PIPELINE_PATH, PIPELINE_CLASS, name), f"{PIPELINE_CLASS}.{name}")
                loops = [n for n in ast.walk(method) if isinstance(n, ast.For) and ast.dump(n.iter) == _expr("enumerate(timesteps)")]
                self.assertEqual(len(loops), 1)
                body = loops[0].body

                self.assertEqual(ast.dump(body[0]), _stmt("if self.interrupt:\n    continue"))
                self.assertEqual(ast.dump(body[1]), self.HOOK)
                hook_calls = [
                    n
                    for n in ast.walk(method)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "set_lora_mix_step"
                ]
                self.assertEqual(len(hook_calls), 1)

    def test_the_hook_is_inert_by_default_because_the_guard_reads_a_none_state(self):
        # The default state is None (see LoraMixStepTests), so the guarded call is never made.
        host = _make_mix_host()
        self.assertIsNone(host.lora_mix_config)
        host.set_lora_mix_step(3)
        self.assertEqual(host.lora_dict["dmd"].calls, [])


# --------------------------------------------------------------------------------------------
# Port: the loudness switch
# --------------------------------------------------------------------------------------------


class LoudnessSwitchTests(unittest.TestCase):
    """Upstream 58eb336 ``get_audio_embedding_whisper(..., use_loudness_norm=True)``.

    The two module-level helpers have no upstream counterpart; they follow the guard of the upstream
    method ``get_audio_embedding_whisper``.
    """

    def test_flag_true_normalizes_exactly_like_the_default(self):
        for target in WHISPER_TARGETS:
            with self.subTest(target=target):
                received, pyln = _run_whisper(target, True)

                self.assertEqual(received, [NORMALIZED] * len(SPEECH))
                self.assertEqual((pyln.meter_calls, pyln.normalize_calls), (1, 1))

    def test_flag_false_skips_the_meter_and_passes_the_original_waveform_on(self):
        for target in WHISPER_TARGETS:
            with self.subTest(target=target):
                received, pyln = _run_whisper(target, False)

                self.assertEqual(received, SPEECH)
                self.assertEqual((pyln.meter_calls, pyln.normalize_calls), (0, 0))

    def test_the_flag_is_a_trailing_parameter_that_defaults_to_true_everywhere(self):
        nodes = {
            "get_audio_embedding_whisper_": _find_function(PIPELINE_PATH, "get_audio_embedding_whisper_"),
            "get_audio_embedding_whisper (module)": _find_function(PIPELINE_PATH, "get_audio_embedding_whisper"),
            "get_audio_embedding": _find_method(PIPELINE_PATH, PIPELINE_CLASS, "get_audio_embedding"),
            "get_audio_embedding_whisper (method)": _find_method(PIPELINE_PATH, PIPELINE_CLASS, "get_audio_embedding_whisper"),
        }
        for label, node in nodes.items():
            with self.subTest(function=label):
                node = _require(node, label)
                self.assertEqual(_parameter_names(node)[-1], FLAG)
                default = _parameter_default(node, FLAG)
                self.assertIsInstance(default, ast.Constant)
                self.assertIs(default.value, True)

    def test_dispatch_forwards_the_flag_to_whisper_only(self):
        for flag in (True, False):
            with self.subTest(flag=flag):
                host = _DispatchHost()
                _dispatch()(host, SPEECH, 25, "cpu", 16000, model_type="avatar-v1.5", use_loudness_norm=flag)
                (route, args, kwargs), = host.calls

                self.assertEqual((route, args), ("whisper", (SPEECH, 25, "cpu", 16000)))
                self.assertIs(kwargs[FLAG], flag)

    def test_dispatch_never_hands_the_flag_to_wav2vec2(self):
        host = _DispatchHost()

        _dispatch()(host, SPEECH, 32, "cpu", 16000, model_type="avatar-v1.0", use_loudness_norm=False)

        self.assertEqual(host.calls, [("wav2vec2", (SPEECH, 32, "cpu", 16000), {})])


# --------------------------------------------------------------------------------------------
# Supplementary: the real class, only where torch exists
# --------------------------------------------------------------------------------------------


def _torch_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return getattr(torch, "__version__", None) is not None


@unittest.skipUnless(_torch_available(), "torch is not installed in this interpreter; the AST tests above still run")
class RealDitClassSignatureTests(unittest.TestCase):
    """Second-interpreter check on the real class. It must run, not skip, in the comfyui environment."""

    def test_real_class_exposes_the_two_lora_mix_methods_with_the_upstream_signatures(self):
        module = importlib.import_module("LongCat_Video.longcat_video.modules.avatar.longcat_video_dit_avatar")
        cls = getattr(module, DIT_CLASS)

        self.assertEqual(
            list(inspect.signature(cls.enable_lora_mix).parameters),
            ["self", "dmd_key", "opsd_key", "mix_alpha", "mix_steps"],
        )
        self.assertEqual(list(inspect.signature(cls.set_lora_mix_step).parameters), ["self", "step_index"])
        self.assertFalse(hasattr(cls, "merge_lora"))


if __name__ == "__main__":
    unittest.main()
