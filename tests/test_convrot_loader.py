import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file
    from torch import nn
except ImportError:
    torch = None


PROJECTIONS = {
    "attn.qkv": ("self_attn.q", "self_attn.k", "self_attn.v"),
    "attn.proj": ("self_attn.o",),
    "cross_attn.q_linear": ("cross_attn.q",),
    "cross_attn.kv_linear": ("cross_attn.k", "cross_attn.v"),
    "cross_attn.proj": ("cross_attn.o",),
    "audio_cross_attn.q_linear": ("audio_cross_attn.q_linear",),
    "audio_cross_attn.kv_linear": ("audio_cross_attn.kv_linear",),
    "audio_cross_attn.proj": ("audio_cross_attn.proj",),
    "ffn.w1": ("ffn.w1",),
    "ffn.w2": ("ffn.w2",),
    "ffn.w3": ("ffn.w3",),
    "adaLN_modulation.1": ("modulation.1",),
    "audio_adaLN_modulation.1": ("audio_modulation.1",),
}


def miniature_model():
    model = nn.Module()
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    for target, sources in PROJECTIONS.items():
        group, field = target.split(".")
        if not hasattr(block, group):
            setattr(block, group, nn.Module())
        setattr(getattr(block, group), field, nn.Linear(256, 2 * len(sources), bias=group != "ffn"))
    block.attn.q_norm = nn.LayerNorm(3, bias=False)
    model.x_embedder = nn.Module()
    model.x_embedder.proj = nn.Conv3d(1, 2, (1, 2, 2))
    return model


def _json_bytes(value):
    return torch.tensor(list(json.dumps(value).encode("utf-8")), dtype=torch.uint8)


def miniature_weights():
    state = {}
    index = 0
    for target, sources in PROJECTIONS.items():
        for source in sources:
            index += 1
            prefix = f"blocks.0.{source}"
            state[f"{prefix}.weight"] = torch.full((2, 256), index, dtype=torch.int8)
            state[f"{prefix}.weight_scale"] = torch.full((2, 1), index / 64, dtype=torch.float32)
            state[f"{prefix}.comfy_quant"] = _json_bytes({
                "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256,
            })
            if not target.startswith("ffn."):
                state[f"{prefix}.bias"] = torch.full((2,), index / 4, dtype=torch.bfloat16)
    state["blocks.0.self_attn.comfy_attention.config"] = _json_bytes({"attention": "comfy_kitchen_int8"})
    state["blocks.0.self_attn.norm_q.weight"] = torch.ones(3, dtype=torch.bfloat16)
    state["patch_embedding.weight"] = torch.ones((2, 1, 1, 2, 2), dtype=torch.bfloat16)
    state["patch_embedding.bias"] = torch.ones(2, dtype=torch.bfloat16)
    return state


@unittest.skipIf(torch is None, "requires PyTorch and safetensors")
class ConvRotLoaderTests(unittest.TestCase):
    def setUp(self):
        from LongCat_Video import convrot_loader

        self.loader = convrot_loader
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.artifact = Path(temporary.name, "fixture.safetensors")
        self.state = miniature_weights()
        self.primary_count = len(miniature_model().state_dict())
        names = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int8: "I8", torch.uint8: "U8"}
        counts = dict(Counter(names[tensor.dtype] for tensor in self.state.values()))
        controls = patch.multiple(self.loader, _BLOCK_COUNT=1, _PRIMARY_KEY_COUNT=self.primary_count,
                                  _DTYPE_COUNTS=counts)
        controls.start()
        self.addCleanup(controls.stop)

    def load(self, build=miniature_model):
        save_file(self.state, self.artifact)
        return self.loader.load_convrot_dit(str(self.artifact), build)

    def test_fusion_and_meta_assign_preserve_every_buffer(self):
        from LongCat_Video.convrot_linear import ConvRotLinear

        model = self.load()
        self.assertEqual(len(model.state_dict()), self.primary_count + len(PROJECTIONS))
        for target, sources in PROJECTIONS.items():
            module = model.get_submodule(f"blocks.0.{target}")
            self.assertIsInstance(module, ConvRotLinear)
            self.assertEqual(tuple(module.parameters()), ())
            for field in ("weight", "weight_scale", "bias"):
                actual = getattr(module, field)
                if field == "bias" and target.startswith("ffn."):
                    self.assertIsNone(actual)
                    continue
                wanted = torch.cat([self.state[f"blocks.0.{source}.{field}"] for source in sources])
                self.assertTrue(torch.equal(actual, wanted), (target, field))
                self.assertEqual(actual.dtype, wanted.dtype)
                self.assertEqual(actual.device.type, "cpu")
        self.assertTrue(torch.equal(model.x_embedder.proj.weight, self.state["patch_embedding.weight"]))

    def test_invalid_metadata_rejected_before_native_model_creation(self):
        key = "blocks.0.self_attn.q.comfy_quant"
        for encoded in (
            _json_bytes({"format": "int8_tensorwise", "convrot": 1, "convrot_groupsize": 256}),
            _json_bytes({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 128}),
            torch.tensor(list(b'{"convrot":true,"convrot":true}'), dtype=torch.uint8),
            torch.tensor([255], dtype=torch.uint8),
        ):
            self.state[key] = encoded
            with self.subTest(encoded=encoded.tolist()), self.assertRaisesRegex(ValueError, "ConvRot.*control"):
                self.load(lambda: self.fail("the native model must not be created"))

    def test_shape_orphan_scale_and_nonfinite_guards(self):
        key = "blocks.0.self_attn.q.weight_scale"
        original = self.state[key]
        self.state[key] = original.reshape(1, 2)
        with self.assertRaisesRegex(ValueError, "incompatible ConvRot tensor"):
            self.load()
        self.state["blocks.0.self_attn.q.orphan"] = self.state.pop(key)
        with self.assertRaisesRegex(ValueError, "incompatible ConvRot tensor"):
            self.load()
        self.state[key] = self.state.pop("blocks.0.self_attn.q.orphan").reshape(2, 1)
        self.state[key].zero_()
        with self.assertRaisesRegex(ValueError, "Nonpositive ConvRot scales"):
            self.load()
        self.state[key].fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "Nonfinite ConvRot tensor"):
            self.load()

    def test_weight_only_transform_and_forward_match_independent_oracle(self):
        from LongCat_Video.convrot_linear import ConvRotLinear, reconstruct_convrot_weight

        basis = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]) / 2
        reference_basis = torch.kron(torch.kron(basis, basis), torch.kron(basis, basis))
        layer = ConvRotLinear(512, 7, bias=True)
        layer.weight.copy_((torch.arange(7 * 512).reshape(7, 512) % 255 - 127).to(torch.int8))
        layer.weight_scale.copy_(torch.arange(1, 8).reshape(7, 1) / 64)
        layer.bias.copy_(torch.arange(7))
        weight = ((layer.weight.float() * layer.weight_scale).reshape(-1, 256) @ reference_basis).reshape(7, 512)
        torch.testing.assert_close(reconstruct_convrot_weight(layer.weight, layer.weight_scale), weight, rtol=0, atol=0)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.arange(512, dtype=dtype).reshape(1, -1) / 512
            with self.subTest(dtype=dtype):
                expected = nn.functional.linear(x, weight.to(dtype), layer.bias.to(dtype))
                self.assertTrue(torch.equal(layer(x), expected))
                self.assertEqual(layer.weight.dtype, torch.int8)

    def test_both_adapters_switch_on_fused_and_simple_packed_targets(self):
        from LongCat_Video.longcat_video.modules.avatar import longcat_video_dit_avatar as avatar

        class AdapterDiT(avatar.LongCatVideoAvatarTransformer3DModel):
            def __init__(self):
                nn.Module.__init__(self)
                native = miniature_model()
                self.blocks = native.blocks
                self.x_embedder = native.x_embedder
                self.lora_dict = {}
                self.active_loras = []
                self.lora_runtime_offload = False

        model = self.load(AdapterDiT)
        dmd, opsd = {}, {}
        for state, value in ((dmd, 0.5), (opsd, 1.0)):
            for name, lanes in (("attn.qkv", 3), ("attn.proj", 1)):
                key = "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___" + name.replace(
                    ".", "___lorahyphen___"
                )
                state[f"{key}.alpha_scale"] = torch.tensor(0.5)
                state[f"{key}.lora_down.weight"] = torch.full((128 * lanes, 256), value, dtype=torch.bfloat16)
                for lane in range(lanes):
                    up = f"lora_up.blocks.{lane}.weight" if lanes > 1 else "lora_up.weight"
                    state[f"{key}.{up}"] = torch.full((2, 128), 1 / 128, dtype=torch.bfloat16)

        with patch.object(avatar, "load_file", side_effect=(dmd, opsd)), patch.object(
            avatar, "convert_comfyorg_lora", side_effect=lambda state: state
        ):
            model.load_comfyorg_lora_pair("fixture-dmd", "fixture-opsd")
        self.assertEqual({key: len(network.loras) for key, network in model.lora_dict.items()}, {"dmd": 2, "opsd": 2})
        x = torch.zeros(1, 256, dtype=torch.bfloat16)
        x[0, 0] = 1
        targets = [model.blocks[0].attn.qkv, model.blocks[0].attn.proj]
        original = [module(x) for module in targets]
        model.enable_lora_mix("dmd", "opsd", 0.5, 1)
        for module, base in zip(targets, original):
            self.assertTrue(torch.equal(module(x), base + 0.375))
        model.set_lora_mix_step(1)
        for module, base in zip(targets, original):
            self.assertTrue(torch.equal(module(x), base + 0.5))
        model.disable_all_loras()
        for module, base in zip(targets, original):
            self.assertTrue(torch.equal(module(x), base))
