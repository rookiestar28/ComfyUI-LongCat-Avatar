import unittest
from unittest.mock import patch

from LongCat_Video.companion_lora import AvatarLoraLayout, convert_comfyorg_lora
from LongCat_Video.companion_vae import _wan21_key_pairs, convert_wan21_vae

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class ComfyOrgCompanionConverterTests(unittest.TestCase):
    layout = AvatarLoraLayout(depth=1, hidden_size=2, ffn_size=3)
    projections = {
        "self_attn.q": (2, 2), "self_attn.k": (2, 2), "self_attn.v": (2, 2), "self_attn.o": (2, 2),
        "cross_attn.q": (2, 2), "cross_attn.k": (2, 2), "cross_attn.v": (2, 2),
        "ffn.w1": (2, 3), "ffn.w2": (3, 2), "ffn.w3": (2, 3),
    }

    def lora_fixture(self):
        state = {}
        for index, (name, (inputs, outputs)) in enumerate(self.projections.items(), start=1):
            prefix = f"diffusion_model.blocks.0.{name}"
            down = torch.zeros((128, inputs), dtype=torch.bfloat16)
            up = torch.zeros((outputs, 128), dtype=torch.bfloat16)
            down[0] = index * torch.arange(1, inputs + 1)
            up[:, 0] = torch.arange(1, outputs + 1)
            state[f"{prefix}.lora_down.weight"] = down
            state[f"{prefix}.lora_up.weight"] = up
            state[f"{prefix}.alpha"] = torch.tensor(64, dtype=torch.bfloat16)
        return state

    def test_split_projection_order_values_scale_and_forward(self):
        from torch import nn

        from LongCat_Video.longcat_video.modules.lora_utils import LoRANetwork

        source = self.lora_fixture()
        actual = convert_comfyorg_lora(source, self.layout)
        targets = {
            "attn.qkv": ("self_attn.q", "self_attn.k", "self_attn.v"),
            "attn.proj": ("self_attn.o",),
            "cross_attn.q_linear": ("cross_attn.q",),
            "cross_attn.kv_linear": ("cross_attn.k", "cross_attn.v"),
            "ffn.w1": ("ffn.w1",), "ffn.w2": ("ffn.w2",), "ffn.w3": ("ffn.w3",),
        }
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Module()])
        block = model.blocks[0]
        block.attn = nn.Module()
        block.cross_attn = nn.Module()
        block.ffn = nn.Module()
        expected_keys = set()
        for target, names in targets.items():
            group, name = target.split(".")
            inputs, outputs = self.projections[names[0]]
            setattr(getattr(block, group), name, nn.Linear(inputs, outputs * len(names), bias=False))
            prefix = "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___" + target.replace(".", "___lorahyphen___")
            expected_keys.update((f"{prefix}.alpha_scale", f"{prefix}.lora_down.weight"))
            self.assertEqual(actual[f"{prefix}.alpha_scale"].item(), 0.5)
            self.assertEqual(actual[f"{prefix}.alpha_scale"].dtype, torch.float32)
            received = actual[f"{prefix}.lora_down.weight"]
            self.assertEqual(received.dtype, torch.bfloat16)
            for index, name in enumerate(names):
                origin = f"diffusion_model.blocks.0.{name}"
                self.assertTrue(torch.equal(received[128 * index:128 * (index + 1)], source[f"{origin}.lora_down.weight"]))
                up = "lora_up" if len(names) == 1 else f"lora_up.blocks.{index}"
                expected_keys.add(f"{prefix}.{up}.weight")
                self.assertIs(actual[f"{prefix}.{up}.weight"], source[f"{origin}.lora_up.weight"])

        self.assertEqual(actual.keys(), expected_keys)
        network = LoRANetwork(model, actual)
        network.load_state_dict(actual, strict=True, assign=True)
        qkv = getattr(network, "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn___lorahyphen___qkv")
        hidden = torch.tensor([[1, 2]], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(qkv.lora_up(qkv.lora_down(hidden)) * qkv.alpha_scale,
                                    torch.tensor([[2.5, 5, 5, 10, 7.5, 15]], dtype=torch.bfloat16)))

    def test_pair_load_publishes_only_after_both_conversions_succeed(self):
        from types import SimpleNamespace

        from LongCat_Video.longcat_video.modules.avatar import longcat_video_dit_avatar as avatar

        dmd = self.lora_fixture()
        opsd = self.lora_fixture()
        build = unittest.mock.Mock(side_effect=("new-dmd", "new-opsd"))
        dit = SimpleNamespace(lora_dict={"dmd": "old-dmd", "opsd": "old-opsd"}, _build_lora_network=build)
        load_pair = avatar.LongCatVideoAvatarTransformer3DModel.load_comfyorg_lora_pair
        for second, expected in (({}, {"dmd": "old-dmd", "opsd": "old-opsd"}),
                                 (opsd, {"dmd": "new-dmd", "opsd": "new-opsd"})):
            build.reset_mock(side_effect=True)
            build.side_effect = ("new-dmd", "new-opsd")
            with patch.object(avatar, "load_file", side_effect=(dmd, second)), patch.object(
                avatar, "convert_comfyorg_lora", side_effect=lambda state: convert_comfyorg_lora(state, self.layout)
            ):
                if second:
                    load_pair(dit, "dmd", "opsd")
                else:
                    with self.assertRaisesRegex(ValueError, "tensor keys"):
                        load_pair(dit, "dmd", "opsd")
            self.assertEqual(dit.lora_dict, expected)

    def test_invalid_lora_inputs_fail(self):
        key = "diffusion_model.blocks.0.self_attn.q."
        invalid = (
            (key + "alpha", None, "tensor keys"),
            ("unexpected", torch.ones(1), "tensor keys"),
            (key + "alpha", torch.tensor(float("nan"), dtype=torch.bfloat16), "alpha"),
            (key + "alpha", torch.tensor(32, dtype=torch.bfloat16), "alpha"),
            (key + "lora_down.weight", torch.zeros(128, 2), "dtype or shape"),
            (key + "lora_up.weight", torch.zeros(2, 127, dtype=torch.bfloat16), "dtype or shape"),
        )
        for name, replacement, error in invalid:
            with self.subTest(name=name, error=error), self.assertRaisesRegex(ValueError, error):
                state = self.lora_fixture()
                if replacement is None:
                    del state[name]
                else:
                    state[name] = replacement
                convert_comfyorg_lora(state, self.layout)

    def test_wan_key_families_are_bijective_and_preserve_tensors(self):
        pairs = _wan21_key_pairs()
        self.assertEqual(len(pairs), 194)
        source = {key: torch.tensor([index], dtype=torch.bfloat16) for index, key in enumerate(pairs)}
        destination = {key: torch.empty(1, device="meta") for key in pairs.values()}
        converted = convert_wan21_vae(source, destination)
        examples = {
            "conv1.weight": "quant_conv.weight",
            "conv2.bias": "post_quant_conv.bias",
            "encoder.conv1.weight": "encoder.conv_in.weight",
            "decoder.head.0.gamma": "decoder.norm_out.gamma",
            "encoder.downsamples.3.shortcut.weight": "encoder.down_blocks.3.conv_shortcut.weight",
            "encoder.downsamples.8.time_conv.bias": "encoder.down_blocks.8.time_conv.bias",
            "decoder.upsamples.13.residual.2.bias": "decoder.up_blocks.3.resnets.1.conv1.bias",
            "decoder.upsamples.7.time_conv.weight": "decoder.up_blocks.1.upsamplers.0.time_conv.weight",
            "encoder.middle.1.to_qkv.weight": "encoder.mid_block.attentions.0.to_qkv.weight",
            "decoder.middle.2.residual.6.weight": "decoder.mid_block.resnets.1.conv2.weight",
        }
        for key, target in examples.items():
            with self.subTest(key=key):
                self.assertIs(converted[target], source[key])
        self.assertEqual(converted.keys(), destination.keys())
        invert = {target: key for key, target in pairs.items()}
        self.assertEqual({invert[key]: id(value) for key, value in converted.items()},
                         {key: id(value) for key, value in source.items()})

        with self.assertRaisesRegex(ValueError, "unexpected"):
            convert_wan21_vae({**source, "unknown": torch.empty(1)}, destination)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            convert_wan21_vae(source, {**destination, "quant_conv.weight": torch.empty(2)})
        with patch("LongCat_Video.companion_vae._wan21_key_pairs", return_value={**pairs, "conv1.weight": "quant_conv.bias"}):
            with self.assertRaisesRegex(ValueError, "colliding destinations"):
                convert_wan21_vae(source, destination)
