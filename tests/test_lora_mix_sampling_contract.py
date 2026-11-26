"""Contract tests for the Avatar 1.6 per-run DMD/OPSD LoRA mix at the Sampler.

The embedded runtime imports torch and other heavy packages, and the repository venv has none of them.
These tests therefore extract the real source of each function with ``ast`` and run it against small fakes,
the same pattern as ``tests/test_lora_mix_contract.py`` and
``tests/test_avatar_wrapper_runtime_characterization.py``. They need no torch, no CUDA and no model file,
so they run, and do not skip, in the required environment.

Two groups of tests live here:

* characterization tests pin behavior that exists before this change and must stay true after it;
* port tests describe the new behavior and fail until it is ported. They reach new names through
  ``_new`` / ``_lora_mix`` so each one fails on its own for the expected reason.

Upstream references (LongCat-Video 58eb336), read-only, for the semantics the oracle below restates:

* ``run_demo_avatar_single_audio_to_video.py`` ``--mix_steps`` / ``--mix_alpha`` and ``use_kv_cache=args.mix_steps == 0``.
* ``longcat_video_dit_avatar.py`` ``set_lora_mix_step``: the first ``mix_steps`` steps use
  ``alpha * DMD + (1 - alpha) * OPSD``, the later steps use OPSD only.

Upstream disagrees with itself about the defaults. The argparse defaults are ``mix_steps=3`` and
``mix_alpha=0.5``; the README documents ``4`` and ``1.0`` (and its prose calls that "disable mixing",
which the code contradicts: with ``mix_steps > 0`` both LoRAs are loaded and ``enable_lora_mix`` runs).
The Sampler follows the documented ``4 / 1.0``; both sets are recorded below as data.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import importlib
import inspect
import io
import json
import types
import unittest
from pathlib import Path

from LongCat_Video import model_contract, sampler_contract
from LongCat_Video.memory_lifecycle import estimate_longcat_memory
from tests.support.comfy_stubs import loaded_longcat_node_module
from tests.test_avatar_v16_contract import _distill_block
from tests.test_avatar_wrapper_runtime_characterization import (
    MULTI,
    SINGLE,
    _Embedding,
    _Pipe,
    _Profiler,
    _RuntimeHarness,
    _load_function,
)
from tests.test_lora_mix_contract import (
    DIT_CLASS,
    DIT_PATH,
    _FakeNetwork,
    _compile,
    _find_method,
    _make_mix_host,
    _require,
)
from tests.test_memory_lifecycle_boundary import FakeModule, FakePipeline, FakeTensor

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_VERSION_PATH = REPO_ROOT / "LongCat_Video" / "UPSTREAM_VERSION.md"
V15 = "avatar-v1.5"
V16 = "avatar-v1.6"

# The Sampler's inputs before this item, in schema order, and the subset that are widgets.
SAMPLER_INPUTS_BEFORE = [
    "model", "te_cond", "au_cond", "image", "stage_1", "resolution", "seed", "steps",
    "text_guidance_scale", "audio_guidance_scale", "ref_img_index", "mask_frame_range", "block_num",
    "mux_audio_path", "offload_device", "debug_mode", "mux_audio",
]
SAMPLER_WIDGETS_BEFORE = [
    "stage_1", "resolution", "seed", "steps", "text_guidance_scale", "audio_guidance_scale",
    "ref_img_index", "mask_frame_range", "block_num", "mux_audio_path", "offload_device", "debug_mode",
]
WIDGET_TYPES = ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN")
EXECUTE_PARAMETERS_BEFORE = [
    "model", "te_cond", "au_cond", "image", "stage_1", "resolution", "seed", "steps", "text_guidance_scale",
    "audio_guidance_scale", "ref_img_index", "mask_frame_range", "block_num", "mux_audio_path", "offload_device",
    "debug_mode", "mux_audio",
]
REQUEST_FIELDS_BEFORE = [
    "mode", "stage_1", "resolution", "seed", "steps", "text_guidance_scale", "audio_guidance_scale",
    "ref_img_index", "mask_frame_range", "block_num", "mux_audio_path", "offload_device",
]
UPSTREAM_DOCUMENTED_DEFAULTS = (4, 1.0)  # README: --mix_steps=4 --mix_alpha=1.0
UPSTREAM_ARGPARSE_DEFAULTS = (3, 0.5)  # the demos' argparse defaults
SUMMARY_V16 = "[INFO] LongCat LoRA mix: model_type=avatar-v1.6, steps={steps}, alpha={alpha}, continuation KV cache off."
SUMMARY_V15 = (
    "[INFO] LongCat LoRA mix: not applicable for avatar-v1.5 "
    "(lora_mix_steps and lora_mix_alpha are ignored); continuation KV cache on."
)
KV_COMMENT_SENTENCES = (
    "official Avatar continuation keeps KV cache on GPU",
    "invalid once set_lora_mix_step switches",
)


def _new(module, name):
    value = getattr(module, name, None)
    if value is None:
        raise AssertionError(f"{module.__name__}.{name} is not defined yet")
    return value


def _lora_mix():
    try:
        return importlib.import_module("LongCat_Video.lora_mix_contract")
    except ModuleNotFoundError as exc:
        raise AssertionError("LongCat_Video.lora_mix_contract is not defined yet") from exc


def upstream_state(step, mix_steps, alpha):
    """(dmd multiplier, dmd use_lora, opsd multiplier, opsd use_lora) at a denoising step, upstream semantics."""
    if step < mix_steps:
        dmd, opsd = alpha, 1.0 - alpha
    else:
        dmd, opsd = 0.0, 1.0
    return dmd, dmd != 0.0, opsd, opsd != 0.0


def widget_value_positions(widget_names):
    """Position of each widget in a saved ``widgets_values`` list.

    The frontend stores the seed widget's ``control_after_generate`` value right after the seed, so every widget
    after the seed sits one position later than its index in the schema.
    """
    positions = {}
    for index, name in enumerate(widget_names):
        positions[name] = index + (1 if index > widget_names.index("seed") else 0)
    return positions


def _port(schema, name):
    return next(port for port in schema.inputs if port.name == name)


def _function(path, name):
    return next(
        node for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _generate_avc_calls(path, function_name):
    function = _function(path, function_name)
    return [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate_avc"
    ]


# --------------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------------


class _PipeWithDit(_Pipe):
    """The characterization pipe plus a DiT, so the wrappers can read the LoRA-mix state they derive the cache from."""

    def __init__(self, dit):
        super().__init__()
        self.dit = dit


def _single_condition():
    return {"audio_stride": 1, "full_audio_emb": _Embedding("right"), "num_segments": 2, "target_output_frames": 150}


def _multi_condition():
    return {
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


_TE_COND = {"prompt_embeds": "positive", "negative_prompt_embeds": "negative", "text": "text"}


def _run_wrapper(which, pipe):
    """Run the real single or multi wrapper against ``pipe``; return the keywords of its continuation call."""
    harness = _RuntimeHarness()
    namespace = harness.namespace()
    if which == "single":
        generate = _load_function(SINGLE, "generate", namespace)
        generate(
            pipe, _single_condition(), _TE_COND, "cuda:0", 42, "ai2v", "portrait.png", "480p",
            4.0, 4.0, 50, 10, 3, True, debug_profile=_Profiler(),
        )
    else:
        _load_function(MULTI, "resolve_person_bbox_coordinates", namespace)
        generate_multi = _load_function(MULTI, "generate_multi", namespace)
        generate_multi(
            pipe, _multi_condition(), _TE_COND, "cuda:0", 42, "two-people.png", "480p",
            4.0, 4.0, 50, 10, 3, True,
        )
    routes = [route for route, _ in pipe.calls]
    assert routes[-1] == "avc", routes
    return pipe.calls[-1][1]


class _Tensor:
    """The few tensor operations ``multi_lora_forward`` uses."""

    dtype = "fake-bf16"
    device = "fake-cuda"

    def __init__(self, value):
        self.value = value

    def to(self, dtype):
        return self

    def __add__(self, other):
        return _Tensor(self.value + (other.value if isinstance(other, _Tensor) else other))

    __radd__ = __add__

    def __mul__(self, factor):
        return _Tensor(self.value * (factor.value if isinstance(factor, _Tensor) else factor))


class _Layer:
    def __init__(self, gain):
        self.gain = gain

    def __call__(self, x):
        return _Tensor(x.value * self.gain)


class _FakeLora:
    def __init__(self, *, use_lora, multiplier=1.0, down=1.0, up=2.0):
        self.use_lora = use_lora
        self.multiplier = multiplier
        self.alpha_scale = 0.5
        self.lora_down = _Layer(down)
        self.lora_up = _Layer(up)


class _FakeModule:
    output = _Tensor(10.0)

    @classmethod
    def org_forward(cls, x, *args, **kwargs):
        return cls.output


def _multi_lora_forward_builder():
    host = types.SimpleNamespace(_module_needs_move=lambda *args: False, lora_runtime_offload=False)
    function = _compile(
        _require(_find_method(DIT_PATH, DIT_CLASS, "_create_multi_lora_forward"), "_create_multi_lora_forward"),
        {},
        DIT_PATH,
    )
    return types.MethodType(function, host)


class _LoaderHost:
    """A DiT stand-in the real loader block runs against, so the post-load state comes from the loader itself."""

    def __init__(self):
        self.lora_dict = {}
        self.active_loras = []
        self.lora_mix_config = None
        self._lora_mix_active = None
        self.enabled_calls = []

    def load_lora(self, path, key, **kwargs):
        self.lora_dict[key] = _FakeNetwork()

    def enable_loras(self, lora_key_list=()):
        self.enabled_calls.append(list(lora_key_list))
        self.active_loras = list(lora_key_list)

    def snapshot(self):
        return (
            tuple(sorted(self.lora_dict)),
            self.lora_dict["dmd"].state(),
            self.lora_dict["opsd"].state(),
            tuple(self.active_loras),
            self.lora_mix_config,
        )


def _loaded_host():
    """Run the real wrapper distill block for an Avatar 1.6 contract and bind the real DiT mix methods."""
    host = _LoaderHost()
    contract = types.SimpleNamespace(distill_checkpoint_path="dmd.safetensors", opsd_checkpoint_path="opsd.safetensors")
    exec(_distill_block(), {"use_distill": True, "contract": contract, "dit": host})
    for name in ("enable_lora_mix", "set_lora_mix_step"):
        function = _compile(_require(_find_method(DIT_PATH, DIT_CLASS, name), f"{DIT_CLASS}.{name}"), {}, DIT_PATH)
        setattr(host, name, types.MethodType(function, host))
    return host


# --------------------------------------------------------------------------------------------
# Sampler flow harness
# --------------------------------------------------------------------------------------------


class _Lease:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        self.events.append("lease_enter")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.events.append("lease_exit")
        return False


def _spy_dit(events, *, without=()):
    """A mix host whose real ``enable_lora_mix`` runs; ``without`` names networks that are really not loaded."""
    host = _make_mix_host()
    for key in without:
        del host.lora_dict[key]
    original_mix = host.enable_lora_mix
    original_enable = host.enable_loras

    def spy_mix(*args):
        events.append(("enable_lora_mix", *args))
        return original_mix(*args)

    def spy_enable(keys=()):
        events.append(("enable_loras", list(keys)))
        return original_enable(keys)

    host.enable_lora_mix = spy_mix
    host.enable_loras = spy_enable
    return host


def _model(model_type, dit, *, ignored_lora_selection=None):
    return types.SimpleNamespace(
        use_distill=True,
        model_contract=types.SimpleNamespace(model_type=model_type, ignored_lora_selection=ignored_lora_selection),
        dit=dit,
    )


class _ModelWithoutDit:
    """A 1.5 model whose DiT must never be read by the Sampler."""

    use_distill = True
    model_contract = types.SimpleNamespace(model_type=V15, ignored_lora_selection=None)

    @property
    def dit(self):
        raise AssertionError("an Avatar 1.5 run must not read model.dit in the Sampler")


def _run_sampler(node_module, model, events, *, generate=None, au_cond=None, **execute_kwargs):
    plan = types.SimpleNamespace(
        block_num=1, streaming_prefetch_count=0, move_dit_to_device=False,
        offload_dit_after_generate=False, vae_offload_device="cpu",
    )

    def default_generate(active_model, *args, **kwargs):
        dit = getattr(active_model, "dit", None) if not isinstance(active_model, _ModelWithoutDit) else None
        config = getattr(dit, "lora_mix_config", None)
        events.append(("generate", dict(config) if config else None))
        return "frames"

    node_module.get_runtime_device = lambda: "cuda:0"
    node_module.validate_text_conditioning_payload = lambda *args, **kwargs: None
    node_module.validate_audio_conditioning_payload = lambda *args, **kwargs: None
    node_module.build_runtime_plan = lambda *args, **kwargs: events.append("runtime_plan") or plan
    node_module.open_runtime_lease = lambda *args, **kwargs: _Lease(events)
    node_module.tensor2image = lambda value: value
    node_module.generate = generate or default_generate
    node_module.save_muxed_video = lambda *args, **kwargs: ""
    output = io.StringIO()
    # The default payload is encoded for the model under test, as the Audio Encode node does through model_version.
    if au_cond is None:
        au_cond = {"left_full_audio_emb": None, "model_type": model_contract.model_type_of(model)}
    with contextlib.redirect_stdout(output):
        try:
            result = node_module.LongCat_Video_SM_Sampler.execute(
                model, "te", au_cond, stage_1="at2v", **execute_kwargs
            )
        except BaseException:
            result = None
            raise
        finally:
            events.append(("stdout", output.getvalue()))
    return result, output.getvalue()


def _info_lines(text):
    return [line for line in text.splitlines() if line.startswith("[INFO]")]


def _flow(events):
    """The ordered runtime events of one Sampler run, without the captured stdout record."""
    return [event for event in events if not (isinstance(event, tuple) and event[0] == "stdout")]


# --------------------------------------------------------------------------------------------
# Characterization: pass on the base, stay green
# --------------------------------------------------------------------------------------------


class BaseBehaviorCharacterizationTests(unittest.TestCase):
    def test_sampler_keeps_its_seventeen_inputs_in_order_with_their_bounds(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Sampler.define_schema()

        self.assertEqual([port.name for port in schema.inputs][: len(SAMPLER_INPUTS_BEFORE)], SAMPLER_INPUTS_BEFORE)
        steps = _port(schema, "steps")
        self.assertEqual((steps.default, steps.min, steps.max), (8, 8, 8))
        self.assertEqual(_port(schema, "block_num").max, 64)
        self.assertEqual(_port(schema, "offload_device").options, ["cpu", "cuda"])
        self.assertTrue(_port(schema, "image").optional)
        self.assertTrue(_port(schema, "mux_audio").optional)

    def test_execute_keeps_its_parameter_prefix_and_defaults(self):
        with loaded_longcat_node_module() as node_module:
            signature = inspect.signature(node_module.LongCat_Video_SM_Sampler.execute)

        names = list(signature.parameters)
        self.assertEqual(names[: len(EXECUTE_PARAMETERS_BEFORE)], EXECUTE_PARAMETERS_BEFORE)
        defaults = {name: parameter.default for name, parameter in signature.parameters.items()}
        self.assertEqual(
            (defaults["stage_1"], defaults["resolution"], defaults["seed"], defaults["block_num"], defaults["mux_audio"]),
            ("ai2v", "480p", 0, 1, None),
        )

    def test_request_keeps_its_twelve_original_fields_and_their_normalization(self):
        fields = [field.name for field in dataclasses.fields(sampler_contract.SamplerExecutionRequest)]
        self.assertEqual(fields[: len(REQUEST_FIELDS_BEFORE)], REQUEST_FIELDS_BEFORE)

        request = sampler_contract.build_sampler_execution_request(
            {"left_full_audio_emb": None}, image=object(), stage_1="ai2v", resolution="480p", seed="42", steps="8",
            text_guidance_scale="1.5", audio_guidance_scale="2.5", ref_img_index="10", mask_frame_range="3",
            block_num="0", mux_audio_path=" 0 ", offload_device="cuda",
        )

        self.assertEqual(
            (request.mode, request.seed, request.steps, request.text_guidance_scale, request.audio_guidance_scale),
            ("single", 42, 8, 1.0, 1.0),
        )
        self.assertEqual((request.block_num, request.mux_audio_path, request.offload_device), (0, "", "cuda"))

    def test_avatar_v15_continuation_keeps_the_cache_on_and_offload_off(self):
        for which in ("single", "multi"):
            with self.subTest(wrapper=which):
                keywords = _run_wrapper(which, _Pipe())

                self.assertIs(keywords["use_kv_cache"], True)
                self.assertIs(keywords["offload_kv_cache"], False)

    def test_example_workflow_saves_thirteen_sampler_values_so_the_new_widgets_start_at_their_defaults(self):
        workflow = json.loads((REPO_ROOT / "example_workflows" / "longcat-avatar1.5.json").read_text(encoding="utf-8"))
        sampler = next(node for node in workflow["nodes"] if node["type"] == "LongCat_Video_SM_Sampler")
        positions = widget_value_positions(SAMPLER_WIDGETS_BEFORE)

        self.assertEqual(len(sampler["widgets_values"]), 13)
        self.assertEqual(positions["debug_mode"], 12)
        self.assertEqual(sampler["widgets_values"][positions["stage_1"]], "ai2v")
        self.assertEqual(sampler["widgets_values"][positions["steps"]], 8)
        self.assertEqual(sampler["widgets_values"][positions["offload_device"]], "cuda")
        self.assertIs(sampler["widgets_values"][positions["debug_mode"]], False)

    def test_loader_still_loads_both_loras_and_enables_only_dmd(self):
        host = _LoaderHost()
        contract = types.SimpleNamespace(distill_checkpoint_path="dmd.safetensors", opsd_checkpoint_path="opsd.safetensors")

        exec(_distill_block(), {"use_distill": True, "contract": contract, "dit": host})

        self.assertEqual(sorted(host.lora_dict), ["dmd", "opsd"])
        self.assertEqual(host.enabled_calls, [["dmd"]])


# --------------------------------------------------------------------------------------------
# Port: bounds, model type, request
# --------------------------------------------------------------------------------------------


class LoraMixValueTests(unittest.TestCase):
    def test_constants_match_the_documented_ranges_and_defaults(self):
        module = _lora_mix()

        self.assertEqual(
            (module.LORA_MIX_MIN_STEPS, module.LORA_MIX_MAX_STEPS, module.LORA_MIX_DEFAULT_STEPS), (1, 8, 4)
        )
        self.assertEqual(
            (module.LORA_MIX_MIN_ALPHA, module.LORA_MIX_MAX_ALPHA, module.LORA_MIX_DEFAULT_ALPHA), (0.0, 1.0, 1.0)
        )
        self.assertEqual((module.DMD_LORA_KEY, module.OPSD_LORA_KEY), ("dmd", "opsd"))
        self.assertEqual(
            (module.LORA_MIX_DEFAULT_STEPS, module.LORA_MIX_DEFAULT_ALPHA), UPSTREAM_DOCUMENTED_DEFAULTS
        )
        self.assertNotEqual(UPSTREAM_DOCUMENTED_DEFAULTS, UPSTREAM_ARGPARSE_DEFAULTS)

    def test_steps_are_validated_for_every_model_type(self):
        resolve = _new(_lora_mix(), "resolve_lora_mix_selection")
        for model_type in (V15, V16):
            for steps in (1, 8, 4, "4", 4.0):
                with self.subTest(model_type=model_type, steps=steps):
                    self.assertEqual(resolve(model_type, steps, 1.0).steps, int(steps))
            for steps in (0, 9, -1, 4.5, float("nan"), float("inf")):
                with self.subTest(model_type=model_type, rejected=steps):
                    with self.assertRaisesRegex(ValueError, "lora_mix_steps"):
                        resolve(model_type, steps, 1.0)
            for steps in (True, False, None, "x", [4]):
                with self.subTest(model_type=model_type, wrong_type=steps):
                    with self.assertRaisesRegex(TypeError, "lora_mix_steps"):
                        resolve(model_type, steps, 1.0)

    def test_alpha_is_validated_for_every_model_type(self):
        resolve = _new(_lora_mix(), "resolve_lora_mix_selection")
        for model_type in (V15, V16):
            for alpha in (0.0, 1.0, 0.5, "0.25", 1):
                with self.subTest(model_type=model_type, alpha=alpha):
                    self.assertEqual(resolve(model_type, 4, alpha).alpha, float(alpha))
            for alpha in (-0.01, 1.01, float("nan"), float("inf"), -1):
                with self.subTest(model_type=model_type, rejected=alpha):
                    with self.assertRaisesRegex(ValueError, "lora_mix_alpha"):
                        resolve(model_type, 4, alpha)
            for alpha in (True, False, None, "x"):
                with self.subTest(model_type=model_type, wrong_type=alpha):
                    with self.assertRaisesRegex(TypeError, "lora_mix_alpha"):
                        resolve(model_type, 4, alpha)

    def test_selection_applies_only_to_avatar_v16(self):
        resolve = _new(_lora_mix(), "resolve_lora_mix_selection")

        v16 = resolve(V16, 3, 0.5)
        v15 = resolve(V15, 3, 0.5)

        self.assertEqual((v16.model_type, v16.applicable, v16.steps, v16.alpha), (V16, True, 3, 0.5))
        self.assertEqual((v15.model_type, v15.applicable, v15.steps, v15.alpha), (V15, False, 3, 0.5))
        with self.assertRaisesRegex(ValueError, "Avatar v1.0 is not supported"):
            resolve("avatar-v1.0", 4, 1.0)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type 'avatar-v9'"):
            resolve("avatar-v9", 4, 1.0)

    def test_model_type_comes_from_the_loaded_contract(self):
        model_type_of = _new(model_contract, "model_type_of")

        self.assertEqual(model_type_of(types.SimpleNamespace(model_contract=types.SimpleNamespace(model_type=V16))), V16)
        self.assertEqual(model_type_of(types.SimpleNamespace(model_contract=types.SimpleNamespace(model_type=V15))), V15)
        self.assertEqual(model_type_of(types.SimpleNamespace(model_type=V16)), V15, "pipe.model_type is the family, never read")
        self.assertEqual(model_type_of(object()), V15)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            model_type_of(types.SimpleNamespace(model_contract=types.SimpleNamespace(model_type="avatar-v9")))


class SamplerRequestTests(unittest.TestCase):
    def _build(self, **overrides):
        arguments = dict(
            image=object(), stage_1="ai2v", resolution="480p", seed=1, steps=8, text_guidance_scale=1.0,
            audio_guidance_scale=1.0, ref_img_index=10, mask_frame_range=3, block_num=1, mux_audio_path="",
            offload_device="cpu",
        )
        arguments.update(overrides)
        # The payload is encoded for the model under test (Avatar 1.5 when none is passed).
        payload = {"left_full_audio_emb": None, "model_type": arguments.get("model_type", V15)}
        return sampler_contract.build_sampler_execution_request(payload, **arguments)

    def test_request_carries_the_resolved_selection_for_both_versions(self):
        self.assertEqual(
            [field.name for field in dataclasses.fields(sampler_contract.SamplerExecutionRequest)][-1], "lora_mix"
        )

        v16 = self._build(model_type=V16, lora_mix_steps=3, lora_mix_alpha=0.5).lora_mix
        v15 = self._build(model_type=V15, lora_mix_steps=3, lora_mix_alpha=0.5).lora_mix
        default = self._build().lora_mix

        self.assertEqual((v16.applicable, v16.steps, v16.alpha), (True, 3, 0.5))
        self.assertEqual((v15.applicable, v15.steps, v15.alpha), (False, 3, 0.5))
        self.assertEqual((default.model_type, default.applicable, default.steps, default.alpha), (V15, False, 4, 1.0))

    def test_request_rejects_invalid_values_before_any_runtime_work(self):
        with self.assertRaisesRegex(ValueError, "lora_mix_steps"):
            self._build(model_type=V16, lora_mix_steps=9)
        with self.assertRaisesRegex(ValueError, "lora_mix_alpha"):
            self._build(model_type=V15, lora_mix_alpha=1.5)

    def test_sampling_parameters_use_the_caller_model_type_not_a_literal(self):
        seen = []
        original = sampler_contract.normalize_sampling_parameters

        def spy(model_type, *args):
            seen.append(model_type)
            return original(model_type, *args)

        sampler_contract.normalize_sampling_parameters = spy
        try:
            request = self._build(model_type=V16)
            self._build(model_type=V15)
        finally:
            sampler_contract.normalize_sampling_parameters = original

        self.assertEqual(seen, [V16, V15])
        self.assertEqual((request.steps, request.text_guidance_scale, request.audio_guidance_scale), (8, 1.0, 1.0))
        body = ast.Module(body=_function(Path(sampler_contract.__file__), "build_sampler_execution_request").body, type_ignores=[])
        self.assertNotIn(
            "AVATAR_V15", {node.id for node in ast.walk(body) if isinstance(node, ast.Name)},
            "the sampling call must use the model type of the loaded contract",
        )


# --------------------------------------------------------------------------------------------
# Port: schema and widget positions
# --------------------------------------------------------------------------------------------


class SamplerSchemaTests(unittest.TestCase):
    def test_two_trailing_optional_inputs_with_the_documented_defaults(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Sampler.define_schema()

        names = [port.name for port in schema.inputs]
        self.assertEqual(names[: len(SAMPLER_INPUTS_BEFORE)], SAMPLER_INPUTS_BEFORE)
        self.assertEqual(names[len(SAMPLER_INPUTS_BEFORE):], ["lora_mix_steps", "lora_mix_alpha"])
        steps, alpha = _port(schema, "lora_mix_steps"), _port(schema, "lora_mix_alpha")
        self.assertEqual((steps.port_type, steps.optional, steps.default, steps.min, steps.max, steps.step), ("INT", True, 4, 1, 8, 1))
        self.assertEqual(
            (alpha.port_type, alpha.optional, alpha.default, alpha.min, alpha.max, alpha.step), ("FLOAT", True, 1.0, 0.0, 1.0, 0.05)
        )
        self.assertEqual((steps.default, alpha.default), UPSTREAM_DOCUMENTED_DEFAULTS)
        for port in (steps, alpha):
            self.assertIn("Avatar 1.6", port.tooltip)
            self.assertIn("ignored for avatar 1.5", port.tooltip.lower())

    def test_widget_positions_before_the_new_inputs_are_unchanged(self):
        with loaded_longcat_node_module() as node_module:
            schema = node_module.LongCat_Video_SM_Sampler.define_schema()

        widgets = [port.name for port in schema.inputs if port.port_type in WIDGET_TYPES]
        self.assertEqual(widgets, SAMPLER_WIDGETS_BEFORE + ["lora_mix_steps", "lora_mix_alpha"])
        self.assertEqual(widget_value_positions(widgets), {**widget_value_positions(SAMPLER_WIDGETS_BEFORE), "lora_mix_steps": 13, "lora_mix_alpha": 14})

    def test_execute_accepts_the_new_values_by_keyword_and_by_position(self):
        with loaded_longcat_node_module() as node_module:
            signature = inspect.signature(node_module.LongCat_Video_SM_Sampler.execute)

        names = list(signature.parameters)
        self.assertEqual(names[len(EXECUTE_PARAMETERS_BEFORE):], ["lora_mix_steps", "lora_mix_alpha"])
        self.assertEqual(signature.parameters["lora_mix_steps"].default, 4)
        self.assertEqual(signature.parameters["lora_mix_alpha"].default, 1.0)
        self.assertEqual(list(signature.parameters)[EXECUTE_PARAMETERS_BEFORE.index("mux_audio")], "mux_audio")


# --------------------------------------------------------------------------------------------
# Port: the Sampler flow
# --------------------------------------------------------------------------------------------


class SamplerFlowTests(unittest.TestCase):
    def test_avatar_v16_run_applies_the_mix_after_the_runtime_plan_and_restores_before_cleanup(self):
        events = []
        host = _spy_dit(events)
        with loaded_longcat_node_module() as node_module:
            _run_sampler(node_module, _model(V16, host), events, lora_mix_steps=3, lora_mix_alpha=0.5)

        self.assertEqual(
            _flow(events),
            [
                "runtime_plan",
                "lease_enter",
                ("enable_lora_mix", "dmd", "opsd", 0.5, 3),
                ("enable_loras", ["dmd", "opsd"]),
                ("generate", {"dmd_key": "dmd", "opsd_key": "opsd", "mix_alpha": 0.5, "mix_steps": 3}),
                ("enable_loras", ["dmd"]),
                "lease_exit",
            ],
        )
        self.assertIsNone(host.lora_mix_config)

    def test_defaults_reach_the_dit_when_an_api_prompt_omits_the_inputs(self):
        events = []
        host = _spy_dit(events)
        with loaded_longcat_node_module() as node_module:
            _run_sampler(node_module, _model(V16, host), events)

        self.assertIn(("enable_lora_mix", "dmd", "opsd", 1.0, 4), events)

    def test_failure_in_generate_still_restores_and_propagates_the_original_error(self):
        events = []
        host = _spy_dit(events)

        def boom(*args, **kwargs):
            raise RuntimeError("generation failed")

        with loaded_longcat_node_module() as node_module:
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                _run_sampler(node_module, _model(V16, host), events, generate=boom, lora_mix_steps=2, lora_mix_alpha=1.0)

        self.assertEqual(_flow(events)[-2:], [("enable_loras", ["dmd"]), "lease_exit"])
        self.assertIsNone(host.lora_mix_config)

    def test_failure_to_apply_still_restores_and_the_lease_cleans_up(self):
        events = []
        host = _spy_dit(events)

        def missing(*args):
            events.append(("enable_lora_mix", *args))
            raise KeyError("LoRA keys not loaded: ['opsd']")

        host.enable_lora_mix = missing
        with loaded_longcat_node_module() as node_module:
            with self.assertRaisesRegex(KeyError, "LoRA keys not loaded"):
                _run_sampler(node_module, _model(V16, host), events)

        flow = _flow(events)
        self.assertEqual(flow[-2:], [("enable_loras", ["dmd"]), "lease_exit"])
        self.assertNotIn("generate", [event[0] for event in flow if isinstance(event, tuple)])

    def test_a_dit_that_really_lacks_opsd_propagates_the_original_error_and_still_restores(self):
        # The real enable_lora_mix key check runs here: it raises before it changes anything, and the restore that
        # follows in the finally block must not raise for the network that is not there.
        events = []
        host = _spy_dit(events, without=("opsd",))

        with loaded_longcat_node_module() as node_module:
            with self.assertRaises(KeyError) as caught:
                _run_sampler(node_module, _model(V16, host), events)

        self.assertEqual(caught.exception.args, ("LoRA keys not loaded: ['opsd']",))
        self.assertIsNone(caught.exception.__context__, "the restore must neither replace nor wrap the original error")
        flow = _flow(events)
        self.assertEqual(flow[-2:], [("enable_loras", ["dmd"]), "lease_exit"])
        self.assertNotIn("generate", [event[0] for event in flow if isinstance(event, tuple)])
        self.assertIsNone(host.lora_mix_config)
        self.assertEqual(host.lora_dict["dmd"].state(), (1.0, True))

    def test_avatar_v15_run_never_reads_the_dit_and_reports_not_applicable(self):
        events = []
        with loaded_longcat_node_module() as node_module:
            _, text = _run_sampler(node_module, _ModelWithoutDit(), events, lora_mix_steps=2, lora_mix_alpha=0.25)

        self.assertIn(SUMMARY_V15, _info_lines(text))
        self.assertEqual(_flow(events), ["runtime_plan", "lease_enter", ("generate", None), "lease_exit"])

    def test_summary_shows_the_effective_values_for_avatar_v16(self):
        events = []
        host = _spy_dit(events)
        with loaded_longcat_node_module() as node_module:
            _, text = _run_sampler(node_module, _model(V16, host), events, lora_mix_steps=6, lora_mix_alpha=0.25)

        self.assertIn(SUMMARY_V16.format(steps=6, alpha=0.25), _info_lines(text))

    def test_ignored_lora_selection_is_shown_on_every_run(self):
        events = []
        host = _spy_dit(events)
        note = model_contract.describe_ignored_lora_selection(
            types.SimpleNamespace(ignored_lora_selection="community-lora.safetensors")
        )
        with loaded_longcat_node_module() as node_module:
            _, first = _run_sampler(node_module, _model(V16, host, ignored_lora_selection="community-lora.safetensors"), events)
            _, second = _run_sampler(node_module, _model(V16, host, ignored_lora_selection="community-lora.safetensors"), [])
            _, none = _run_sampler(node_module, _model(V16, host), [])

        self.assertIn(f"[INFO] {note}", _info_lines(first))
        self.assertIn(f"[INFO] {note}", _info_lines(second))
        self.assertNotIn("ignored", " ".join(_info_lines(none)))

    def test_summary_cache_wording_agrees_with_the_wrapper_for_both_versions(self):
        """The summary reads the request; the wrapper reads the DiT state. They must say the same thing."""

        def wrapped_generate(model, *args, **kwargs):
            pipe = _PipeWithDit(model.dit if not isinstance(model, _ModelWithoutDit) else types.SimpleNamespace(lora_mix_config=None))
            captured.append(_run_wrapper("single", pipe)["use_kv_cache"])
            return "frames"

        for label, model_factory, expected_cache, summary in (
            ("1.6", lambda: _model(V16, _spy_dit([])), False, SUMMARY_V16.format(steps=4, alpha=1.0)),
            ("1.5", lambda: _ModelWithoutDit(), True, SUMMARY_V15),
        ):
            with self.subTest(version=label):
                captured = []
                with loaded_longcat_node_module() as node_module:
                    _, text = _run_sampler(node_module, model_factory(), [], generate=wrapped_generate)

                self.assertEqual(captured, [expected_cache])
                self.assertIn(summary, _info_lines(text))
                self.assertEqual(summary.endswith("KV cache off."), not captured[0])


# --------------------------------------------------------------------------------------------
# Port: apply, restore, and the per-step sequence
# --------------------------------------------------------------------------------------------


class PerStepSequenceTests(unittest.TestCase):
    CASES = ((4, 1.0), (1, 1.0), (8, 1.0), (1, 0.0), (8, 0.0), (4, 0.5), (3, 0.5), (2, 0.25))

    def test_sequence_through_a_fake_dit_matches_upstream_for_the_default_and_the_boundaries(self):
        module = _lora_mix()
        for steps, alpha in self.CASES:
            with self.subTest(steps=steps, alpha=alpha):
                host = _make_mix_host()
                module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, steps, alpha))

                observed = []
                for step in range(8):
                    host.set_lora_mix_step(step)
                    observed.append(host.mix_state())

                self.assertEqual(observed, [upstream_state(step, steps, alpha) for step in range(8)])

    def test_single_lora_extremes_stay_reachable(self):
        module = _lora_mix()
        dmd_only = _make_mix_host()
        module.apply_lora_mix(dmd_only, module.resolve_lora_mix_selection(V16, 8, 1.0))
        opsd_only = _make_mix_host()
        module.apply_lora_mix(opsd_only, module.resolve_lora_mix_selection(V16, 1, 0.0))

        for step in range(8):
            dmd_only.set_lora_mix_step(step)
            opsd_only.set_lora_mix_step(step)
            self.assertEqual(dmd_only.mix_state(), (1.0, True, 0.0, False))
            self.assertEqual(opsd_only.mix_state(), (0.0, False, 1.0, True))

    def test_the_default_mixes_the_first_four_steps_with_dmd_only_then_switches_to_opsd(self):
        module = _lora_mix()
        host = _make_mix_host()
        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, *UPSTREAM_DOCUMENTED_DEFAULTS))

        states = []
        for step in range(8):
            host.set_lora_mix_step(step)
            states.append(host.mix_state())

        self.assertEqual(states[:4], [(1.0, True, 0.0, False)] * 4)
        self.assertEqual(states[4:], [(0.0, False, 1.0, True)] * 4)

    def test_apply_uses_the_documented_dit_call_and_ignores_avatar_v15(self):
        module = _lora_mix()
        host = _make_mix_host()
        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V15, 3, 0.5))

        self.assertEqual(host.enabled_calls, [])
        self.assertIsNone(host.lora_mix_config)

        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, 3, 0.5))

        self.assertEqual(host.enabled_calls, [["dmd", "opsd"]])
        self.assertEqual(host.lora_mix_config, {"dmd_key": "dmd", "opsd_key": "opsd", "mix_alpha": 0.5, "mix_steps": 3})


class BaselineRestoreTests(unittest.TestCase):
    def test_restore_returns_to_the_state_the_loader_leaves(self):
        module = _lora_mix()
        reference = _loaded_host().snapshot()
        for steps, alpha in ((4, 1.0), (3, 0.5), (8, 0.0)):
            with self.subTest(steps=steps, alpha=alpha):
                host = _loaded_host()
                module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, steps, alpha))
                for step in range(8):
                    host.set_lora_mix_step(step)
                self.assertNotEqual(host.snapshot(), reference, "the mix must have changed the state first")

                module.restore_lora_mix_baseline(host)

                self.assertEqual(host.snapshot(), reference)
                self.assertEqual(host.enabled_calls[-1], ["dmd"])

    def test_restore_after_an_interrupted_run_and_a_second_restore_are_safe(self):
        module = _lora_mix()
        reference = _loaded_host().snapshot()
        host = _loaded_host()
        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, 4, 1.0))
        host.set_lora_mix_step(5)

        module.restore_lora_mix_baseline(host)
        module.restore_lora_mix_baseline(host)

        self.assertEqual(host.snapshot(), reference)

    def test_restore_skips_a_network_that_is_not_loaded_and_still_reenables_dmd(self):
        module = _lora_mix()
        for missing, present, expected_enable_calls in (("opsd", "dmd", [["dmd"]]), ("dmd", "opsd", [])):
            with self.subTest(missing=missing):
                host = _loaded_host()
                del host.lora_dict[missing]
                host.lora_mix_config = {"stale": True}
                host.lora_dict[present].set_multiplier(0.25)
                host.lora_dict[present].set_use_lora(False)
                calls_before = len(host.enabled_calls)

                module.restore_lora_mix_baseline(host)

                self.assertIsNone(host.lora_mix_config)
                self.assertEqual(host.lora_dict[present].state(), (1.0, True))
                self.assertEqual(host.enabled_calls[calls_before:], expected_enable_calls)

    def test_restore_with_no_network_loaded_only_clears_the_config(self):
        module = _lora_mix()
        host = _loaded_host()
        host.lora_dict.clear()
        host.lora_mix_config = {"stale": True}
        calls_before = len(host.enabled_calls)

        module.restore_lora_mix_baseline(host)

        self.assertIsNone(host.lora_mix_config)
        self.assertEqual(host.enabled_calls[calls_before:], [])

    def test_a_stale_config_no_longer_drives_later_steps_after_the_restore(self):
        module = _lora_mix()
        host = _loaded_host()
        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, 4, 1.0))
        module.restore_lora_mix_baseline(host)
        before = host.snapshot()

        for step in range(8):
            host.set_lora_mix_step(step)

        self.assertEqual(host.snapshot(), before)

    def test_a_second_mixed_run_starts_from_the_applied_state_after_a_failed_one(self):
        module = _lora_mix()
        host = _loaded_host()
        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, 2, 0.5))
        host.set_lora_mix_step(7)
        module.restore_lora_mix_baseline(host)

        module.apply_lora_mix(host, module.resolve_lora_mix_selection(V16, 4, 1.0))

        states = []
        for step in range(8):
            host.set_lora_mix_step(step)
            states.append((host.lora_dict["dmd"].state(), host.lora_dict["opsd"].state()))
        self.assertEqual(states, [(upstream_state(s, 4, 1.0)[:2], upstream_state(s, 4, 1.0)[2:]) for s in range(8)])


# --------------------------------------------------------------------------------------------
# Port: KV-cache policy in both wrappers
# --------------------------------------------------------------------------------------------


class ContinuationKvCachePolicyTests(unittest.TestCase):
    MIX_CONFIG = {"dmd_key": "dmd", "opsd_key": "opsd", "mix_alpha": 1.0, "mix_steps": 4}

    def test_cache_is_off_when_a_mix_is_configured_and_on_otherwise(self):
        for which in ("single", "multi"):
            with self.subTest(wrapper=which, mixed=False):
                keywords = _run_wrapper(which, _PipeWithDit(types.SimpleNamespace(lora_mix_config=None)))
                self.assertIs(keywords["use_kv_cache"], True)
                self.assertIs(keywords["offload_kv_cache"], False)
            with self.subTest(wrapper=which, mixed=True):
                keywords = _run_wrapper(which, _PipeWithDit(types.SimpleNamespace(lora_mix_config=dict(self.MIX_CONFIG))))
                self.assertIs(keywords["use_kv_cache"], False)
                self.assertIs(keywords["offload_kv_cache"], False)

    def test_the_rule_is_one_derived_name_in_both_wrappers(self):
        expected_assignment = ast.dump(ast.parse("lora_mix_active = pipe.dit.lora_mix_config is not None").body[0])
        for path, name in ((SINGLE, "generate"), (MULTI, "generate_multi")):
            with self.subTest(wrapper=name):
                function = _function(path, name)
                assignments = [ast.dump(node) for node in ast.walk(function) if isinstance(node, ast.Assign)]
                self.assertIn(expected_assignment, assignments)
                for call in _generate_avc_calls(path, name):
                    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                    self.assertEqual(ast.dump(keywords["use_kv_cache"]), ast.dump(ast.parse("not lora_mix_active").body[0].value))
                    self.assertIs(keywords["offload_kv_cache"].value, False)

    def test_the_guard_comment_states_both_invariants_in_both_wrappers(self):
        for path in (SINGLE, MULTI):
            with self.subTest(path=path.name):
                lines = path.read_text(encoding="utf-8").splitlines()
                anchor = next(index for index, line in enumerate(lines) if KV_COMMENT_SENTENCES[0] in line)
                first, last = anchor, anchor
                while lines[first - 1].lstrip().startswith("#"):
                    first -= 1
                while lines[last + 1].lstrip().startswith("#"):
                    last += 1
                block = " ".join(line.strip().lstrip("#").strip() for line in lines[first : last + 1])

                self.assertTrue(block.startswith("CRITICAL:"), block)
                for sentence in KV_COMMENT_SENTENCES:
                    self.assertIn(sentence, block, "both invariants belong to the one CRITICAL comment")


# --------------------------------------------------------------------------------------------
# Port: the guard for a module whose LoRAs are all inactive
# --------------------------------------------------------------------------------------------


class AllInactiveGuardTests(unittest.TestCase):
    def test_a_module_whose_loras_are_all_inactive_returns_the_original_output(self):
        forward = _multi_lora_forward_builder()(_FakeModule, [_FakeLora(use_lora=False), _FakeLora(use_lora=False)])

        self.assertIs(forward(_Tensor(3.0)), _FakeModule.output)

    def test_active_paths_keep_the_base_arithmetic(self):
        build = _multi_lora_forward_builder()
        one = build(_FakeModule, [_FakeLora(use_lora=True), _FakeLora(use_lora=False)])(_Tensor(3.0))
        both = build(_FakeModule, [_FakeLora(use_lora=True), _FakeLora(use_lora=True, multiplier=0.5)])(_Tensor(3.0))
        reordered = build(_FakeModule, [_FakeLora(use_lora=False), _FakeLora(use_lora=True)])(_Tensor(3.0))

        # org 10 + x 3 * down 1 * up 2 * multiplier * alpha_scale 0.5
        self.assertEqual(one.value, 10.0 + 3.0 * 1.0 * 2.0 * 1.0 * 0.5)
        self.assertEqual(both.value, 10.0 + 3.0 * 1.0 * 2.0 * 1.0 * 0.5 + 3.0 * 1.0 * 2.0 * 0.5 * 0.5)
        self.assertEqual(reordered.value, one.value)

    def test_the_guard_sits_between_the_original_output_and_the_lora_loop_with_a_hotspot_comment(self):
        function = _require(_find_method(DIT_PATH, DIT_CLASS, "_create_multi_lora_forward"), "_create_multi_lora_forward")
        inner = next(node for node in function.body if isinstance(node, ast.FunctionDef))
        statements = inner.body

        def position(predicate):
            found = next((index for index, node in enumerate(statements) if predicate(node)), None)
            self.assertIsNotNone(found, "the early return for an all-inactive module is not in the forward yet")
            return found

        original = position(
            lambda node: isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "org_output"
        )
        loop = position(lambda node: isinstance(node, ast.For))
        guard = position(
            lambda node: isinstance(node, ast.If)
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Return)
            and ast.dump(node.body[0].value) == ast.dump(ast.parse("org_output").body[0].value)
        )
        self.assertLess(original, guard)
        self.assertLess(guard, loop)
        source = ast.get_source_segment(DIT_PATH.read_text(encoding="utf-8"), function)
        self.assertIn("every LoRA of this module is inactive", source)
        # The loop and the final arithmetic are the base lines; the guard only adds an early return before them.
        self.assertIn("total_lora_output = 0", source)
        self.assertIn("total_lora_output += lora_output", source)
        self.assertIn("return org_output + total_lora_output", source)


# --------------------------------------------------------------------------------------------
# Port: memory estimate and provenance text
# --------------------------------------------------------------------------------------------


class MemoryEstimateTests(unittest.TestCase):
    def test_estimate_counts_both_lora_networks_once_each(self):
        pipeline = FakePipeline()
        shared = FakeTensor(5)
        pipeline.dit.lora_dict = {
            "dmd": FakeModule(parameters=(FakeTensor(4), shared)),
            "opsd": FakeModule(parameters=(FakeTensor(6), shared)),
        }

        estimate = estimate_longcat_memory(pipeline)

        # element size 2: dmd 4 + shared 5, opsd 6 (the shared tensor is counted once)
        self.assertEqual(estimate.lora_bytes, (4 + 5 + 6) * 2)
        self.assertEqual(estimate.total_owned_bytes, estimate.dit_bytes + estimate.lora_bytes + estimate.vae_bytes)

    def test_a_single_network_estimate_is_unchanged(self):
        estimate = estimate_longcat_memory(FakePipeline())

        self.assertEqual((estimate.dit_bytes, estimate.lora_bytes, estimate.vae_bytes, estimate.total_owned_bytes), (60, 8, 22, 90))


class ProvenanceTextTests(unittest.TestCase):
    def test_upstream_provenance_says_the_sampler_enables_the_mix_and_lists_the_guard(self):
        text = UPSTREAM_VERSION_PATH.read_text(encoding="utf-8")

        self.assertIn("enables the LoRA mix for Avatar 1.6 only", text)
        self.assertIn("when all LoRAs of a module are inactive", text)


if __name__ == "__main__":
    unittest.main()
