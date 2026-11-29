"""Avatar 1.5 characterization and Avatar 1.6 model-contract tests.

The ``Avatar15*Characterization*`` classes pin the Avatar 1.5 behavior as it was before Avatar 1.6 support
was added; they pass on the unmodified base and must stay green unchanged. The Avatar 1.6 classes reach
the names this item adds through ``_new`` so that every test fails on its own, with a clear message,
until the name exists.
"""

import ast
import dataclasses
import json
import os
import re
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from LongCat_Video import checkpoint_contract, model_contract
from LongCat_Video.checkpoint_contract import (
    OFFICIAL_INT8_SHARDED,
    OFFICIAL_SHARDED,
    SINGLE_FILE_SAFETENSORS,
    CheckpointSourceSpec,
    describe_checkpoint_source_role,
    inspect_checkpoint_source,
    validate_checkpoint_source,
)
from LongCat_Video.model_contract import (
    AVATAR_V10,
    AVATAR_V15,
    SUPPORTED_MODEL_TYPES,
    AvatarModelContract,
    normalize_sampling_parameters,
    resolve_avatar_model_contract,
)
from LongCat_Video.model_loading_contract import resolve_dit_load_plan


REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py"
PIPELINE = REPO_ROOT / "LongCat_Video" / "longcat_video" / "pipeline_longcat_video_avatar.py"
AUDIO_PROCESS = REPO_ROOT / "LongCat_Video" / "longcat_video" / "audio_process" / "__init__.py"

V15_CONTRACT_FIELDS = (
    "model_type",
    "model_format",
    "model_path",
    "vae_path",
    "distill_checkpoint_path",
    "metadata_root",
    "tokenizer_subfolder",
    "scheduler_subfolder",
    "scheduler_source",
    "vae_config_path",
    "dit_config_dir",
    "int8_config_dir",
    "use_distill",
    "use_int8",
    "effective_num_inference_steps",
    "effective_text_guidance_scale",
    "effective_audio_guidance_scale",
    "save_fps",
    "audio_stride",
    "source_kind",
    "checkpoint_root",
    "checkpoint_subfolder",
    "checkpoint_index_path",
    "checkpoint_shard_paths",
)
V15_SPEC_FIELDS = (
    "source_kind",
    "checkpoint_root",
    "model_path",
    "subfolder",
    "config_path",
    "quantization_config_path",
    "index_path",
    "index_name",
    "shard_paths",
    "shard_names",
    "required_files",
    "manifest_id",
    "use_int8",
    "total_size",
)
LORA_TENSORS = {
    "blocks.0.attn.qkv.lora_down.weight": ("F32", (2, 3)),
    "blocks.0.attn.qkv.lora_up.weight": ("F32", (3, 2)),
}
LORA_KWARGS = {"multiplier": 1.0, "lora_network_dim": 128, "lora_network_alpha": 64}


def _new(module, name):
    """Return a name this item adds; fail the test with a clear message while it is missing."""
    try:
        return getattr(module, name)
    except AttributeError:
        raise AssertionError(f"{module.__name__}.{name} is not defined yet") from None


def _touch(path, text="{}"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_index(path, shard_name):
    _touch(path, '{"metadata":{"total_size":1},"weight_map":{"layer.weight":"' + shard_name + '"}}')


def _make_node_layout(root):
    metadata = os.path.join(root, "LongCat_Video", "LongCat-Video")
    _touch(os.path.join(metadata, "tokenizer", "tokenizer_config.json"))
    _touch(os.path.join(metadata, "tokenizer", "spiece.model"))
    _touch(os.path.join(metadata, "scheduler", "scheduler_config.json"))
    _touch(os.path.join(metadata, "vae", "config.json"))
    _touch(os.path.join(metadata, "dit", "config.json"))
    _touch(os.path.join(metadata, "base_model_int8", "config.json"))
    _touch(os.path.join(metadata, "base_model_int8", "quantization_config.json"))
    return metadata


def _write_safetensors(path, tensors, *, metadata=None, header_only=False):
    """Write a tiny safetensors file: ``tensors`` maps a name to ``(dtype, shape)``."""
    sizes = {"F32": 4, "BF16": 2, "F16": 2}
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dimension in shape:
            count *= dimension
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + count * sizes[dtype]]}
        offset += count * sizes[dtype]
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        if not header_only:
            handle.write(bytes(offset))


def _write_raw_header(path, header_bytes, *, declared_length=None):
    length = len(header_bytes) if declared_length is None else declared_length
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", length))
        handle.write(header_bytes)


def _make_v15_checkpoint(root, *, int8=False):
    checkpoint = os.path.join(root, "LongCat-Video-Avatar-1.5")
    subfolder = "base_model_int8" if int8 else "base_model"
    index_name = "quantized_model.safetensors.index.json" if int8 else "diffusion_pytorch_model.safetensors.index.json"
    shard_name = "quantized_model-00001-of-00004.safetensors" if int8 else "diffusion_pytorch_model-00001-of-00006.safetensors"
    shard = os.path.join(checkpoint, subfolder, shard_name)
    index = os.path.join(checkpoint, subfolder, index_name)
    _touch(os.path.join(checkpoint, subfolder, "config.json"))
    if int8:
        _touch(os.path.join(checkpoint, subfolder, "quantization_config.json"))
    _touch(shard)
    _write_index(index, shard_name)
    return checkpoint, shard, index


def _make_v16_checkpoint(root, *, int8=False, dmd=True, opsd=True, opsd_tensors=None):
    checkpoint = os.path.join(root, "LongCat-Video-Avatar-1.6")
    subfolder = "base_model_int8" if int8 else "base_model"
    index_name = "quantized_model.safetensors.index.json" if int8 else "diffusion_pytorch_model.safetensors.index.json"
    shard_name = "quantized_model-00001-of-00004.safetensors" if int8 else "diffusion_pytorch_model-00001-of-00006.safetensors"
    shard = os.path.join(checkpoint, subfolder, shard_name)
    index = os.path.join(checkpoint, subfolder, index_name)
    dmd_path = os.path.join(checkpoint, "loraA", "lora.safetensors")
    opsd_path = os.path.join(checkpoint, "loraB", "lora.safetensors")
    _touch(os.path.join(checkpoint, subfolder, "config.json"))
    if int8:
        _touch(os.path.join(checkpoint, subfolder, "quantization_config.json"))
    _touch(shard)
    _write_index(index, shard_name)
    if dmd:
        _write_safetensors(dmd_path, LORA_TENSORS)
    if opsd:
        _write_safetensors(opsd_path, LORA_TENSORS if opsd_tensors is None else opsd_tensors)
    return types.SimpleNamespace(root=checkpoint, shard=shard, index=index, dmd=dmd_path, opsd=opsd_path)


def _inputs(root):
    _make_node_layout(root)
    vae = os.path.join(root, "vae.safetensors")
    lora = os.path.join(root, "dmd_lora.safetensors")
    _touch(vae)
    _touch(lora)
    return vae, lora


def _loader_function():
    tree = ast.parse(WRAPPER.read_text(encoding="utf-8"))
    return next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_longcat_video_model"
    )


def _distill_block():
    function = _loader_function()
    block = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "use_distill"
    )
    module = ast.Module(body=[block], type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, str(WRAPPER), "exec")


class _FakeDit:
    def __init__(self):
        self.calls = []

    def load_lora(self, path, key, **kwargs):
        self.calls.append(("load_lora", path, key, kwargs))

    def enable_loras(self, keys):
        self.calls.append(("enable_loras", list(keys)))


def _run_distill_block(contract, *, use_distill=True):
    dit = _FakeDit()
    exec(_distill_block(), {
        "use_distill": use_distill,
        "use_comfyorg_companions": contract.companion_asset_source == "comfyorg",
        "contract": contract,
        "dit": dit,
    })
    return dit.calls


def _compared_model_type_literals(path):
    """String literals that ``model_type`` (a name or an attribute) is compared against with ``==``."""
    literals = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
            continue
        sides = [node.left, node.comparators[0]]
        named = [
            side
            for side in sides
            if (isinstance(side, ast.Name) and side.id == "model_type")
            or (isinstance(side, ast.Attribute) and side.attr == "model_type")
        ]
        constants = [side for side in sides if isinstance(side, ast.Constant) and isinstance(side.value, str)]
        if named and constants:
            literals.add(constants[0].value)
    return literals


class Avatar15ContractCharacterizationTests(unittest.TestCase):
    def test_contract_and_spec_field_prefixes_are_unchanged(self):
        contract_fields = tuple(field.name for field in dataclasses.fields(AvatarModelContract))
        spec_fields = tuple(field.name for field in dataclasses.fields(CheckpointSourceSpec))

        self.assertEqual(contract_fields[: len(V15_CONTRACT_FIELDS)], V15_CONTRACT_FIELDS)
        self.assertEqual(spec_fields[: len(V15_SPEC_FIELDS)], V15_SPEC_FIELDS)

    def test_official_sharded_contract_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            checkpoint, shard, index = _make_v15_checkpoint(root)

            contract = resolve_avatar_model_contract(
                None, vae, lora, root, checkpoint_source=OFFICIAL_SHARDED, official_checkpoint_path=checkpoint
            )

            metadata = os.path.join(root, "LongCat_Video", "LongCat-Video")
            self.assertEqual(
                {name: getattr(contract, name) for name in V15_CONTRACT_FIELDS},
                {
                    "model_type": "avatar-v1.5",
                    "model_format": "sharded_safetensors",
                    "model_path": None,
                    "vae_path": vae,
                    "distill_checkpoint_path": lora,
                    "metadata_root": metadata,
                    "tokenizer_subfolder": "tokenizer",
                    "scheduler_subfolder": "scheduler",
                    "scheduler_source": "embedded_comfy_avatar_v15_scheduler",
                    "vae_config_path": os.path.join(metadata, "vae", "config.json"),
                    "dit_config_dir": os.path.join(metadata, "dit"),
                    "int8_config_dir": os.path.join(metadata, "base_model_int8"),
                    "use_distill": True,
                    "use_int8": False,
                    "effective_num_inference_steps": 8,
                    "effective_text_guidance_scale": 1.0,
                    "effective_audio_guidance_scale": 1.0,
                    "save_fps": 25,
                    "audio_stride": 1,
                    "source_kind": "official_sharded",
                    "checkpoint_root": checkpoint,
                    "checkpoint_subfolder": "base_model",
                    "checkpoint_index_path": index,
                    "checkpoint_shard_paths": (shard,),
                },
            )

    def test_official_int8_contract_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            checkpoint, shard, index = _make_v15_checkpoint(root, int8=True)

            contract = resolve_avatar_model_contract(
                None, vae, lora, root, checkpoint_source=OFFICIAL_INT8_SHARDED, official_checkpoint_path=checkpoint
            )

            self.assertEqual(contract.model_type, "avatar-v1.5")
            self.assertEqual(contract.model_format, "sharded_safetensors")
            self.assertTrue(contract.use_int8)
            self.assertEqual(contract.source_kind, "official_int8_sharded")
            self.assertEqual(contract.checkpoint_root, checkpoint)
            self.assertEqual(contract.checkpoint_subfolder, "base_model_int8")
            self.assertEqual(contract.checkpoint_index_path, index)
            self.assertEqual(contract.checkpoint_shard_paths, (shard,))
            self.assertEqual(contract.distill_checkpoint_path, lora)
            self.assertEqual(
                (contract.effective_num_inference_steps, contract.effective_text_guidance_scale),
                (8, 1.0),
            )

    def test_single_file_contract_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            model = os.path.join(root, "avatar_int8.safetensors")
            _touch(model)

            contract = resolve_avatar_model_contract(model, vae, lora, root, use_int8=True)

            self.assertEqual(contract.model_type, "avatar-v1.5")
            self.assertEqual(contract.model_format, "safetensors")
            self.assertEqual(contract.model_path, model)
            self.assertTrue(contract.use_int8)
            self.assertEqual(contract.source_kind, SINGLE_FILE_SAFETENSORS)
            self.assertIsNone(contract.checkpoint_root)
            self.assertIsNone(contract.checkpoint_subfolder)
            self.assertIsNone(contract.checkpoint_index_path)
            self.assertEqual(contract.checkpoint_shard_paths, ())
            self.assertEqual(contract.distill_checkpoint_path, lora)

    def test_official_spec_snapshots_and_missing_file_order(self):
        cases = (
            (
                OFFICIAL_SHARDED,
                False,
                (
                    "base_model/config.json",
                    "base_model/diffusion_pytorch_model.safetensors.index.json",
                    "base_model/diffusion_pytorch_model-00001-of-00006.safetensors",
                ),
                ("base_model/config.json", "base_model/diffusion_pytorch_model.safetensors.index.json"),
            ),
            (
                OFFICIAL_INT8_SHARDED,
                True,
                (
                    "base_model_int8/config.json",
                    "base_model_int8/quantization_config.json",
                    "base_model_int8/quantized_model.safetensors.index.json",
                    "base_model_int8/quantized_model-00001-of-00004.safetensors",
                ),
                (
                    "base_model_int8/config.json",
                    "base_model_int8/quantization_config.json",
                    "base_model_int8/quantized_model.safetensors.index.json",
                ),
            ),
        )
        for source, int8, required, missing_when_empty in cases:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as root:
                checkpoint, shard, index = _make_v15_checkpoint(root, int8=int8)

                spec = validate_checkpoint_source(source, index)

                self.assertEqual(spec.checkpoint_root, checkpoint)
                self.assertEqual(spec.required_files, required)
                self.assertEqual(spec.manifest_id, source)
                self.assertEqual(spec.use_int8, int8)
                self.assertEqual(spec.total_size, 1)
                self.assertEqual(spec.shard_paths, (shard,))
                self.assertEqual(spec.index_path, index)

                empty = os.path.join(root, "empty")
                os.makedirs(empty)
                inspection = inspect_checkpoint_source(source, empty)
                self.assertFalse(inspection.is_complete)
                self.assertIsNone(inspection.spec)
                self.assertEqual(inspection.missing_files, missing_when_empty)

    def test_official_sources_reject_other_model_types_with_the_original_message(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint, _shard, _index = _make_v15_checkpoint(root)
            message = re.escape("Official sharded checkpoints are only supported for Avatar v1.5.")

            with self.assertRaisesRegex(ValueError, message):
                validate_checkpoint_source(OFFICIAL_SHARDED, checkpoint, model_type=AVATAR_V10)
            with self.assertRaisesRegex(ValueError, message):
                inspect_checkpoint_source(OFFICIAL_SHARDED, checkpoint, model_type=AVATAR_V10)

    def test_rejections_keep_their_first_sentence(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            model = os.path.join(root, "avatar.safetensors")
            _touch(model)

            with self.assertRaisesRegex(ValueError, "Avatar v1.0 is not supported by this ComfyUI contract yet"):
                resolve_avatar_model_contract(model, vae, lora, root, model_type=AVATAR_V10)
            with self.assertRaisesRegex(ValueError, r"Unsupported model_type 'bogus'\."):
                resolve_avatar_model_contract(model, vae, lora, root, model_type="bogus")
            with self.assertRaisesRegex(ValueError, "INT8 inference is only supported"):
                resolve_avatar_model_contract(model, vae, lora, root, use_int8=True, model_type=AVATAR_V10)
            with self.assertRaisesRegex(ValueError, "Unsupported checkpoint source: bogus_source"):
                resolve_avatar_model_contract(model, vae, lora, root, checkpoint_source="bogus_source")
            with self.assertRaisesRegex(
                ValueError, re.escape("Official non-INT8 sharded mode cannot be combined with use_int8.")
            ):
                resolve_avatar_model_contract(
                    None, vae, lora, root, use_int8=True, checkpoint_source=OFFICIAL_SHARDED
                )
            with self.assertRaisesRegex(FileNotFoundError, "requires a distill LoRA"):
                resolve_avatar_model_contract(model, vae, None, root)

    def test_distill_sampling_is_forced_for_avatar_v15_only_when_distill_is_on(self):
        self.assertEqual(normalize_sampling_parameters(AVATAR_V15, True, 20, 4.0, 4.0), (8, 1.0, 1.0))
        self.assertEqual(normalize_sampling_parameters(AVATAR_V15, False, 20, 4.0, 3.0), (20, 4.0, 3.0))
        with self.assertRaises(ValueError):
            normalize_sampling_parameters(AVATAR_V15, True, 0, 1.0, 1.0)
        with self.assertRaises(TypeError):
            normalize_sampling_parameters(AVATAR_V15, True, "x", 1.0, 1.0)

    def test_dit_load_plans_for_avatar_v15_sources(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            for source, int8, kind, subfolder in (
                (OFFICIAL_SHARDED, False, "official_sharded", "base_model"),
                (OFFICIAL_INT8_SHARDED, True, "official_sharded_int8", "base_model_int8"),
            ):
                with self.subTest(source=source):
                    checkpoint, shard, index = _make_v15_checkpoint(os.path.join(root, source), int8=int8)
                    contract = resolve_avatar_model_contract(
                        None, vae, lora, root, checkpoint_source=source, official_checkpoint_path=checkpoint
                    )

                    plan = resolve_dit_load_plan(contract)

                    self.assertEqual(
                        (plan.loader_kind, plan.subfolder, plan.use_int8, plan.index_path, plan.shard_paths),
                        (kind, subfolder, int8, index, (shard,)),
                    )

        single = types.SimpleNamespace(source_kind=SINGLE_FILE_SAFETENSORS, model_path="m.safetensors", use_int8=False)
        self.assertEqual(resolve_dit_load_plan(single).loader_kind, "single_file_safetensors")
        single.use_int8 = True
        self.assertEqual(resolve_dit_load_plan(single).loader_kind, "single_file_int8")
        with self.assertRaisesRegex(ValueError, "Unsupported DiT load source: bogus"):
            resolve_dit_load_plan(types.SimpleNamespace(source_kind="bogus"))

    def test_checkpoint_source_roles_for_known_sources(self):
        self.assertEqual(describe_checkpoint_source_role(OFFICIAL_SHARDED), "official_sharded")
        self.assertEqual(describe_checkpoint_source_role(OFFICIAL_INT8_SHARDED), "official_sharded")
        self.assertEqual(
            describe_checkpoint_source_role(SINGLE_FILE_SAFETENSORS), "local_or_community_converted_single_file"
        )
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint source: bogus"):
            describe_checkpoint_source_role("bogus")

    def test_wrapper_distill_block_loads_only_the_dmd_lora_for_avatar_v15(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            checkpoint, _shard, _index = _make_v15_checkpoint(root)
            contract = resolve_avatar_model_contract(
                None, vae, lora, root, checkpoint_source=OFFICIAL_SHARDED, official_checkpoint_path=checkpoint
            )

            self.assertEqual(
                _run_distill_block(contract),
                [("load_lora", lora, "dmd", LORA_KWARGS), ("enable_loras", ["dmd"])],
            )
            self.assertEqual(_run_distill_block(contract, use_distill=False), [])


class Avatar16NamingTests(unittest.TestCase):
    def test_model_type_constants_and_supported_set(self):
        self.assertEqual(_new(checkpoint_contract, "AVATAR_V16"), "avatar-v1.6")
        self.assertEqual(_new(model_contract, "AVATAR_V16"), "avatar-v1.6")
        self.assertEqual(
            SUPPORTED_MODEL_TYPES, (AVATAR_V15, _new(model_contract, "AVATAR_V16"))
        )

    def test_checkpoint_source_constants_are_appended(self):
        v16 = _new(checkpoint_contract, "OFFICIAL_V16_SHARDED")
        v16_int8 = _new(checkpoint_contract, "OFFICIAL_V16_INT8_SHARDED")
        convrot = _new(checkpoint_contract, "COMFYORG_V16_INT8_CONVROT")

        self.assertEqual((v16, v16_int8), ("official_v16_sharded", "official_v16_int8_sharded"))
        self.assertEqual(convrot, "comfyorg_v16_int8_convrot_single_file")
        self.assertEqual(
            checkpoint_contract.SUPPORTED_CHECKPOINT_SOURCES,
            (SINGLE_FILE_SAFETENSORS, OFFICIAL_SHARDED, OFFICIAL_INT8_SHARDED, v16, v16_int8, convrot),
        )
        self.assertEqual(
            checkpoint_contract.OFFICIAL_CHECKPOINT_SOURCES,
            (OFFICIAL_SHARDED, OFFICIAL_INT8_SHARDED, v16, v16_int8),
        )

    def test_source_helpers(self):
        model_type_for = _new(checkpoint_contract, "model_type_for_checkpoint_source")
        is_int8 = _new(checkpoint_contract, "is_int8_checkpoint_source")
        dir_name = _new(checkpoint_contract, "official_model_dir_name")
        v16 = checkpoint_contract.OFFICIAL_V16_SHARDED
        v16_int8 = checkpoint_contract.OFFICIAL_V16_INT8_SHARDED

        self.assertEqual(
            [model_type_for(s) for s in (SINGLE_FILE_SAFETENSORS, OFFICIAL_SHARDED, OFFICIAL_INT8_SHARDED, v16, v16_int8)],
            ["avatar-v1.5", "avatar-v1.5", "avatar-v1.5", "avatar-v1.6", "avatar-v1.6"],
        )
        self.assertEqual(
            [is_int8(s) for s in (SINGLE_FILE_SAFETENSORS, OFFICIAL_SHARDED, OFFICIAL_INT8_SHARDED, v16, v16_int8)],
            [False, False, True, False, True],
        )
        self.assertEqual(
            [dir_name(s) for s in (OFFICIAL_SHARDED, OFFICIAL_INT8_SHARDED, v16, v16_int8)],
            ["LongCat-Video-Avatar-1.5", "LongCat-Video-Avatar-1.5", "LongCat-Video-Avatar-1.6", "LongCat-Video-Avatar-1.6"],
        )
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint source: bogus"):
            model_type_for("bogus")
        with self.assertRaises(ValueError):
            dir_name(SINGLE_FILE_SAFETENSORS)

    def test_pipeline_family_maps_both_versions_to_the_avatar_v15_family(self):
        pipeline_model_type = _new(model_contract, "pipeline_model_type")

        self.assertEqual(pipeline_model_type(AVATAR_V15), "avatar-v1.5")
        self.assertEqual(pipeline_model_type("avatar-v1.6"), "avatar-v1.5")
        with self.assertRaisesRegex(ValueError, "Avatar v1.0 is not supported"):
            pipeline_model_type(AVATAR_V10)
        with self.assertRaisesRegex(ValueError, r"Unsupported model_type 'bogus'\."):
            pipeline_model_type("bogus")

    def test_pipeline_family_table_is_read_only_and_covers_every_supported_type(self):
        table = _new(model_contract, "PIPELINE_MODEL_FAMILY")

        self.assertEqual(set(table), set(SUPPORTED_MODEL_TYPES))
        with self.assertRaises(TypeError):
            table["avatar-v1.7"] = "avatar-v1.5"

    def test_pipeline_family_is_a_value_the_embedded_runtime_routes_on(self):
        pipeline_model_type = _new(model_contract, "pipeline_model_type")
        pipeline_routes = _compared_model_type_literals(PIPELINE)
        audio_routes = _compared_model_type_literals(AUDIO_PROCESS)

        self.assertEqual(pipeline_routes, {"avatar-v1.0", "avatar-v1.5"})
        for model_type in SUPPORTED_MODEL_TYPES:
            family = pipeline_model_type(model_type)
            with self.subTest(model_type=model_type, family=family):
                # CRITICAL: a family outside the routed literals, or the v1.0 literal, silently selects v1.0 behavior.
                self.assertNotEqual(family, "avatar-v1.0")
                self.assertIn(family, pipeline_routes)
                self.assertIn(family, audio_routes)

    def test_embedded_runtime_still_has_no_avatar_v16_route(self):
        # If this fails, the embedded runtime gained an Avatar 1.6 route: review pipeline_model_type().
        self.assertNotIn("avatar-v1.6", _compared_model_type_literals(PIPELINE))
        self.assertNotIn("avatar-v1.6", _compared_model_type_literals(AUDIO_PROCESS))

    def test_loader_applies_the_pipeline_family_at_both_sites_and_reports_ignored_lora_once(self):
        function = _loader_function()
        constructor = next(
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "LongCatVideoAvatarPipeline"
        )
        keyword = next(item for item in constructor.keywords if item.arg == "model_type")
        assignments = [
            ast.unparse(node)
            for node in ast.walk(function)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pipe.model_type"
        ]
        notes = [
            ast.unparse(node)
            for node in ast.walk(function)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "describe_ignored_lora_selection"
        ]

        self.assertEqual(ast.unparse(keyword.value), "pipeline_model_type(contract.model_type)")
        self.assertEqual(assignments, ["pipe.model_type = pipeline_model_type(contract.model_type)"])
        self.assertEqual(notes, ["describe_ignored_lora_selection(contract)"])
        self.assertNotIn("model_type=contract.model_type", ast.unparse(function))


class Avatar16CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.v16 = _new(checkpoint_contract, "OFFICIAL_V16_SHARDED")
        self.v16_int8 = _new(checkpoint_contract, "OFFICIAL_V16_INT8_SHARDED")
        self.avatar_v16 = _new(checkpoint_contract, "AVATAR_V16")

    def test_required_files_include_both_loras_in_a_fixed_order(self):
        cases = (
            (
                "v16",
                (
                    "base_model/config.json",
                    "base_model/diffusion_pytorch_model.safetensors.index.json",
                    "loraA/lora.safetensors",
                    "loraB/lora.safetensors",
                ),
            ),
            (
                "v16_int8",
                (
                    "base_model_int8/config.json",
                    "base_model_int8/quantization_config.json",
                    "base_model_int8/quantized_model.safetensors.index.json",
                    "loraA/lora.safetensors",
                    "loraB/lora.safetensors",
                ),
            ),
        )
        for name, expected_missing in cases:
            with self.subTest(source=name), tempfile.TemporaryDirectory() as root:
                source = getattr(self, name)
                empty = os.path.join(root, "empty")
                os.makedirs(empty)

                inspection = inspect_checkpoint_source(source, empty)

                self.assertFalse(inspection.is_complete)
                self.assertEqual(inspection.missing_files, expected_missing)

    def test_complete_checkpoint_spec_carries_the_lora_paths(self):
        for source, int8 in ((self.v16, False), (self.v16_int8, True)):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as root:
                checkpoint = _make_v16_checkpoint(root, int8=int8)

                inspection = inspect_checkpoint_source(source, checkpoint.index)
                spec = validate_checkpoint_source(source, checkpoint.index)

                self.assertTrue(inspection.is_complete)
                self.assertEqual(spec.checkpoint_root, checkpoint.root)
                self.assertEqual(spec.dmd_lora_path, checkpoint.dmd)
                self.assertEqual(spec.opsd_lora_path, checkpoint.opsd)
                self.assertEqual(spec.use_int8, int8)
                self.assertEqual(spec.manifest_id, source)
                self.assertIn("loraA/lora.safetensors", spec.required_files)
                self.assertIn("loraB/lora.safetensors", spec.required_files)
                self.assertEqual(spec.shard_paths, (checkpoint.shard,))

    def test_avatar_v15_specs_have_no_lora_paths(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint, _shard, _index = _make_v15_checkpoint(root)

            spec = validate_checkpoint_source(OFFICIAL_SHARDED, checkpoint)

            self.assertIsNone(_new(spec, "dmd_lora_path"))
            self.assertIsNone(_new(spec, "opsd_lora_path"))

    def test_each_missing_lora_makes_the_checkpoint_incomplete_on_its_own(self):
        for missing, flags in (
            ("loraA/lora.safetensors", {"dmd": False}),
            ("loraB/lora.safetensors", {"opsd": False}),
        ):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as root:
                checkpoint = _make_v16_checkpoint(root, **flags)

                inspection = inspect_checkpoint_source(self.v16, checkpoint.root)

                self.assertFalse(inspection.is_complete)
                self.assertEqual(inspection.missing_files, (missing,))
                with self.assertRaisesRegex(FileNotFoundError, f"Missing checkpoint file: {re.escape(missing)}"):
                    validate_checkpoint_source(self.v16, checkpoint.root)

    def test_lora_path_escaping_the_checkpoint_root_fails_closed(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            checkpoint = _make_v16_checkpoint(root)
            realpath = os.path.realpath
            target = os.path.abspath(checkpoint.dmd)

            def resolve_link(path):
                return os.path.abspath(outside) if os.path.abspath(path) == target else realpath(path)

            with patch("LongCat_Video.checkpoint_contract.os.path.realpath", side_effect=resolve_link):
                with self.assertRaisesRegex(ValueError, "Unsafe checkpoint LoRA"):
                    validate_checkpoint_source(self.v16, checkpoint.root)

    def test_model_type_must_match_the_source(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)
            v15_checkpoint, _shard, _index = _make_v15_checkpoint(root)

            with self.assertRaisesRegex(ValueError, "only supported for Avatar v1.6"):
                validate_checkpoint_source(self.v16, checkpoint.root, model_type=AVATAR_V15)
            with self.assertRaisesRegex(ValueError, "only supported for Avatar v1.6"):
                inspect_checkpoint_source(self.v16, checkpoint.root, model_type=AVATAR_V15)
            with self.assertRaisesRegex(ValueError, "only supported for Avatar v1.6"):
                validate_checkpoint_source(self.v16, checkpoint.root, model_type=AVATAR_V10)
            with self.assertRaisesRegex(
                ValueError, re.escape("Official sharded checkpoints are only supported for Avatar v1.5.")
            ):
                validate_checkpoint_source(OFFICIAL_SHARDED, v15_checkpoint, model_type=self.avatar_v16)
            self.assertEqual(
                validate_checkpoint_source(self.v16, checkpoint.root, model_type=self.avatar_v16).source_kind, self.v16
            )

    def test_single_file_mode_rejects_avatar_v16_with_an_explicit_message(self):
        with tempfile.TemporaryDirectory() as root:
            model = os.path.join(root, "avatar.safetensors")
            _touch(model)
            message = "Single-file mode is only supported for Avatar v1.5"

            with self.assertRaisesRegex(ValueError, message):
                validate_checkpoint_source(SINGLE_FILE_SAFETENSORS, model, model_type=self.avatar_v16)
            with self.assertRaisesRegex(ValueError, message):
                inspect_checkpoint_source(SINGLE_FILE_SAFETENSORS, model, model_type=self.avatar_v16)
            with self.assertRaisesRegex(ValueError, message):
                inspect_checkpoint_source(SINGLE_FILE_SAFETENSORS, os.path.join(root, "missing.safetensors"), model_type=self.avatar_v16)
            self.assertTrue(inspect_checkpoint_source(SINGLE_FILE_SAFETENSORS, model).is_complete)
            self.assertTrue(validate_checkpoint_source(SINGLE_FILE_SAFETENSORS, model, model_type=AVATAR_V10).model_path)


class Avatar16LoraPairTests(unittest.TestCase):
    def setUp(self):
        self.read_header = _new(checkpoint_contract, "read_safetensors_header")
        self.validate_pair = _new(checkpoint_contract, "validate_lora_pair_compatibility")

    def test_header_reader_returns_dtype_and_shape_without_reading_tensor_data(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "lora.safetensors")
            _write_safetensors(path, LORA_TENSORS, metadata={"format": "pt"}, header_only=True)

            self.assertEqual(self.read_header(path), LORA_TENSORS)

    def test_header_reader_rejects_malformed_files_with_the_basename_only(self):
        valid_entry = '{"dtype":"F32","shape":[1],"data_offsets":[0,4]}'
        cases = {
            "truncated": None,
            "declared_longer_than_file": (b'{"a":' + valid_entry.encode() + b"}", 100000),
            "over_the_cap": (b"{}", 16 * 1024 * 1024 + 1),
            "not_json": (b"{not json", None),
            "not_an_object": (b"[]", None),
            "duplicate_key": (f'{{"a":{valid_entry},"a":{valid_entry}}}'.encode(), None),
            "entry_not_an_object": (b'{"a":5}', None),
            "dtype_not_a_string": (b'{"a":{"dtype":1,"shape":[1]}}', None),
            "shape_not_a_list": (b'{"a":{"dtype":"F32","shape":5}}', None),
            "shape_negative": (b'{"a":{"dtype":"F32","shape":[-1]}}', None),
            "shape_boolean": (b'{"a":{"dtype":"F32","shape":[true]}}', None),
            "shape_string": (b'{"a":{"dtype":"F32","shape":["2"]}}', None),
        }
        with tempfile.TemporaryDirectory() as root:
            for name, case in cases.items():
                with self.subTest(case=name):
                    path = os.path.join(root, f"{name}.safetensors")
                    if case is None:
                        with open(path, "wb") as handle:
                            handle.write(b"\x01\x02\x03")
                    else:
                        _write_raw_header(path, case[0], declared_length=case[1])

                    with self.assertRaisesRegex(ValueError, "Malformed safetensors header") as raised:
                        self.read_header(path)

                    self.assertIn(f"{name}.safetensors", str(raised.exception))
                    self.assertNotIn(root, str(raised.exception))

    def test_header_reader_reports_an_unreadable_file_without_the_directory(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Unable to read safetensors header") as raised:
                self.read_header(os.path.join(root, "missing.safetensors"))

            self.assertNotIn(root, str(raised.exception))

    def test_identical_tensor_maps_are_compatible_and_metadata_is_ignored(self):
        with tempfile.TemporaryDirectory() as root:
            dmd = os.path.join(root, "loraA", "lora.safetensors")
            opsd = os.path.join(root, "loraB", "lora.safetensors")
            _write_safetensors(dmd, LORA_TENSORS)
            _write_safetensors(opsd, LORA_TENSORS, metadata={"note": "different metadata"}, header_only=True)

            self.assertIsNone(self.validate_pair(dmd, opsd))

    def test_pair_mismatches_fail_closed_before_any_weight_is_loaded(self):
        extra = dict(LORA_TENSORS)
        extra["blocks.1.attn.proj.lora_down.weight"] = ("F32", (2, 3))
        reshaped = dict(LORA_TENSORS)
        reshaped["blocks.0.attn.qkv.lora_down.weight"] = ("F32", (4, 3))
        retyped = dict(LORA_TENSORS)
        retyped["blocks.0.attn.qkv.lora_down.weight"] = ("BF16", (2, 3))
        renamed = {"blocks.9.other.lora_down.weight": ("F32", (2, 3)), "blocks.9.other.lora_up.weight": ("F32", (3, 2))}
        cases = {
            "extra_in_opsd": (LORA_TENSORS, extra),
            "extra_in_dmd": (extra, LORA_TENSORS),
            "shape_differs": (LORA_TENSORS, reshaped),
            "dtype_differs": (LORA_TENSORS, retyped),
            "disjoint_targets": (LORA_TENSORS, renamed),
        }
        with tempfile.TemporaryDirectory() as root:
            for name, (dmd_tensors, opsd_tensors) in cases.items():
                with self.subTest(case=name):
                    dmd = os.path.join(root, name, "loraA", "lora.safetensors")
                    opsd = os.path.join(root, name, "loraB", "lora.safetensors")
                    _write_safetensors(dmd, dmd_tensors)
                    _write_safetensors(opsd, opsd_tensors)

                    with self.assertRaisesRegex(ValueError, "LoRA pair mismatch") as raised:
                        self.validate_pair(dmd, opsd)

                    self.assertNotIn(root, str(raised.exception))

    def test_a_lora_without_tensors_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            dmd = os.path.join(root, "loraA", "lora.safetensors")
            opsd = os.path.join(root, "loraB", "lora.safetensors")
            _write_safetensors(dmd, {})
            _write_safetensors(opsd, {})

            with self.assertRaisesRegex(ValueError, "contains no tensors"):
                self.validate_pair(dmd, opsd)


class Avatar16ModelContractTests(unittest.TestCase):
    def setUp(self):
        self.v16 = _new(checkpoint_contract, "OFFICIAL_V16_SHARDED")
        self.v16_int8 = _new(checkpoint_contract, "OFFICIAL_V16_INT8_SHARDED")
        self.avatar_v16 = _new(model_contract, "AVATAR_V16")

    def _resolve(self, root, source, checkpoint, *, lora=None, **kwargs):
        vae = os.path.join(root, "vae.safetensors")
        _make_node_layout(root)
        _touch(vae)
        return resolve_avatar_model_contract(
            None,
            vae,
            lora,
            root,
            model_type=kwargs.pop("model_type", self.avatar_v16),
            checkpoint_source=source,
            official_checkpoint_path=checkpoint.root,
            **kwargs,
        )

    def test_resolves_both_avatar_v16_sources_with_the_lora_pair_from_the_checkpoint_root(self):
        for source, int8, subfolder in ((self.v16, False, "base_model"), (self.v16_int8, True, "base_model_int8")):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as root:
                checkpoint = _make_v16_checkpoint(root, int8=int8)

                contract = self._resolve(root, source, checkpoint)

                metadata = os.path.join(root, "LongCat_Video", "LongCat-Video")
                self.assertEqual(
                    {name: getattr(contract, name) for name in V15_CONTRACT_FIELDS if name != "vae_path"},
                    {
                        "model_type": "avatar-v1.6",
                        "model_format": "sharded_safetensors",
                        "model_path": None,
                        "distill_checkpoint_path": checkpoint.dmd,
                        "metadata_root": metadata,
                        "tokenizer_subfolder": "tokenizer",
                        "scheduler_subfolder": "scheduler",
                        "scheduler_source": "embedded_comfy_avatar_v15_scheduler",
                        "vae_config_path": os.path.join(metadata, "vae", "config.json"),
                        "dit_config_dir": os.path.join(metadata, "dit"),
                        "int8_config_dir": os.path.join(metadata, "base_model_int8"),
                        "use_distill": True,
                        "use_int8": int8,
                        "effective_num_inference_steps": 8,
                        "effective_text_guidance_scale": 1.0,
                        "effective_audio_guidance_scale": 1.0,
                        "save_fps": 25,
                        "audio_stride": 1,
                        "source_kind": source,
                        "checkpoint_root": checkpoint.root,
                        "checkpoint_subfolder": subfolder,
                        "checkpoint_index_path": checkpoint.index,
                        "checkpoint_shard_paths": (checkpoint.shard,),
                    },
                )
                self.assertEqual(_new(contract, "opsd_checkpoint_path"), checkpoint.opsd)
                self.assertIsNone(_new(contract, "ignored_lora_selection"))

    def test_avatar_v15_contract_has_no_second_lora_and_no_ignored_selection(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            checkpoint, _shard, _index = _make_v15_checkpoint(root)

            contract = resolve_avatar_model_contract(
                None, vae, lora, root, checkpoint_source=OFFICIAL_SHARDED, official_checkpoint_path=checkpoint
            )

            self.assertIsNone(_new(contract, "opsd_checkpoint_path"))
            self.assertIsNone(_new(contract, "ignored_lora_selection"))

    def test_a_selected_lora_is_ignored_reported_by_name_and_never_used(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)
            selected = os.path.join(root, "community", "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors")
            _touch(selected)

            contract = self._resolve(root, self.v16, checkpoint, lora=selected)

            self.assertEqual(contract.distill_checkpoint_path, checkpoint.dmd)
            self.assertEqual(contract.opsd_checkpoint_path, checkpoint.opsd)
            self.assertEqual(contract.ignored_lora_selection, "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors")
            note = _new(model_contract, "describe_ignored_lora_selection")(contract)
            self.assertIn("longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors", note)
            self.assertIn("ignored", note)
            self.assertIn("loraA", note)
            self.assertNotIn(root, note)

    def test_a_missing_or_placeholder_lora_selection_is_not_an_error_and_not_reported(self):
        describe = _new(model_contract, "describe_ignored_lora_selection")
        for selection in (None, "", "none"):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as root:
                checkpoint = _make_v16_checkpoint(root)

                contract = self._resolve(root, self.v16, checkpoint, lora=selection)

                self.assertIsNone(contract.ignored_lora_selection)
                self.assertIsNone(describe(contract))
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)
            contract = self._resolve(root, self.v16, checkpoint, lora=os.path.join(root, "gone.safetensors"))
            self.assertEqual(contract.ignored_lora_selection, "gone.safetensors")

    def test_describe_ignored_lora_selection_is_none_for_avatar_v15(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            checkpoint, _shard, _index = _make_v15_checkpoint(root)
            contract = resolve_avatar_model_contract(
                None, vae, lora, root, checkpoint_source=OFFICIAL_SHARDED, official_checkpoint_path=checkpoint
            )

            self.assertIsNone(_new(model_contract, "describe_ignored_lora_selection")(contract))

    def test_a_mismatched_lora_pair_fails_the_contract_before_any_load(self):
        different = {"blocks.0.attn.qkv.lora_down.weight": ("F32", (4, 3)), "blocks.0.attn.qkv.lora_up.weight": ("F32", (3, 4))}
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root, opsd_tensors=different)

            with self.assertRaisesRegex(ValueError, "LoRA pair mismatch"):
                self._resolve(root, self.v16, checkpoint)

    def test_source_and_model_type_must_agree_and_single_file_rejects_avatar_v16(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)
            v15_checkpoint, _shard, _index = _make_v15_checkpoint(root)
            vae, lora = _inputs(root)
            model = os.path.join(root, "avatar.safetensors")
            _touch(model)

            with self.assertRaisesRegex(ValueError, "only supported for Avatar v1.6"):
                self._resolve(root, self.v16, checkpoint, model_type=AVATAR_V15)
            with self.assertRaisesRegex(
                ValueError, re.escape("Official sharded checkpoints are only supported for Avatar v1.5.")
            ):
                resolve_avatar_model_contract(
                    None,
                    vae,
                    lora,
                    root,
                    model_type=self.avatar_v16,
                    checkpoint_source=OFFICIAL_SHARDED,
                    official_checkpoint_path=v15_checkpoint,
                )
            with self.assertRaisesRegex(ValueError, "Single-file mode is only supported for Avatar v1.5"):
                resolve_avatar_model_contract(model, vae, lora, root, model_type=self.avatar_v16)
            with self.assertRaisesRegex(ValueError, "Single-file mode is only supported for Avatar v1.5"):
                resolve_avatar_model_contract(model, vae, lora, root, use_int8=True, model_type=self.avatar_v16)

    def test_avatar_v16_sharded_mode_cannot_be_combined_with_use_int8(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)

            with self.assertRaisesRegex(ValueError, "cannot be combined with use_int8"):
                self._resolve(root, self.v16, checkpoint, use_int8=True)

    def test_distill_sampling_is_forced_for_avatar_v16(self):
        self.assertEqual(normalize_sampling_parameters(self.avatar_v16, True, 20, 4.0, 4.0), (8, 1.0, 1.0))
        self.assertEqual(normalize_sampling_parameters(self.avatar_v16, False, 20, 4.0, 3.0), (20, 4.0, 3.0))

    def test_rejections_name_both_supported_versions(self):
        with tempfile.TemporaryDirectory() as root:
            vae, lora = _inputs(root)
            model = os.path.join(root, "avatar.safetensors")
            _touch(model)

            with self.assertRaisesRegex(ValueError, r"Unsupported model_type 'bogus'\. Expected .*avatar-v1\.5.*avatar-v1\.6"):
                resolve_avatar_model_contract(model, vae, lora, root, model_type="bogus")
            with self.assertRaisesRegex(ValueError, "Avatar v1.0 is not supported.*v1.5.*v1.6"):
                resolve_avatar_model_contract(model, vae, lora, root, model_type=AVATAR_V10)
            with self.assertRaisesRegex(ValueError, "INT8 inference is only supported for Avatar v1.5 and v1.6"):
                resolve_avatar_model_contract(model, vae, lora, root, use_int8=True, model_type=AVATAR_V10)

    def test_dit_load_plans_for_avatar_v16_sources_reuse_the_official_loader_kinds(self):
        for source, int8, kind, subfolder in (
            (self.v16, False, "official_sharded", "base_model"),
            (self.v16_int8, True, "official_sharded_int8", "base_model_int8"),
        ):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as root:
                checkpoint = _make_v16_checkpoint(root, int8=int8)
                contract = self._resolve(root, source, checkpoint)

                plan = resolve_dit_load_plan(contract)

                self.assertEqual(
                    (plan.loader_kind, plan.subfolder, plan.use_int8, plan.index_path, plan.shard_paths),
                    (kind, subfolder, int8, checkpoint.index, (checkpoint.shard,)),
                )

    def test_wrapper_distill_block_loads_both_loras_and_enables_only_dmd_until_the_mix_item(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = _make_v16_checkpoint(root)
            contract = self._resolve(root, self.v16, checkpoint)

            self.assertEqual(
                _run_distill_block(contract),
                [
                    ("load_lora", checkpoint.dmd, "dmd", LORA_KWARGS),
                    ("load_lora", checkpoint.opsd, "opsd", LORA_KWARGS),
                    ("enable_loras", ["dmd"]),
                ],
            )
            self.assertEqual(_run_distill_block(contract, use_distill=False), [])


if __name__ == "__main__":
    unittest.main()
