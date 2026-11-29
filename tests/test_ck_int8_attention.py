import contextlib
import importlib
import inspect
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


CK_MODE = "comfy_kitchen_int8"


class DeviceTensor:
    """Stand-in for the CUDA storage boundary, with real CPU tensor dtype conversion."""

    def __init__(self, tensor, index=0):
        self.tensor = tensor
        self.device = torch.device("cuda", index)

    def __getattr__(self, name):
        return getattr(self.tensor, name)


@unittest.skipIf(torch is None, "requires the explicit torch contract tier")
class KitchenDispatchTests(unittest.TestCase):
    def setUp(self):
        self.ops = importlib.import_module("LongCat_Video.longcat_video.modules.attention_ops")
        self.assertTrue(hasattr(self.ops, "ck_int8_attention"), "CK dispatch is missing")
        cache = getattr(self.ops, "_resolve_ck_int8", None)
        if cache is not None:
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        self.enterContext(patch.object(self.ops.torch.version, "hip", None))
        self.enterContext(patch.object(self.ops, "_WARNED_FALLBACKS", set()))
        self.receipt = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.native = Mock(return_value=torch.zeros(1, 2, 3, 4))
        self.probe = Mock(return_value=True)
        self.package = SimpleNamespace(int8_attention=self.native, int8_attention_is_available=self.probe)
        self.importer = self.enterContext(patch.object(self.ops.importlib, "import_module", return_value=self.package))
        self.q = DeviceTensor(torch.zeros(1, 3, 2, 4).transpose(1, 2))
        self.k = DeviceTensor(torch.ones(1, 5, 2, 4, dtype=torch.float16).transpose(1, 2))
        self.v = DeviceTensor(torch.full((1, 5, 2, 4), 2.0, dtype=torch.bfloat16).transpose(1, 2))

    def dispatch(self, q=None):
        return self.ops.ck_int8_attention(self.q if q is None else q, self.k, self.v)

    def assert_warned_once(self, reason):
        self.assertEqual(self.receipt.getvalue().count("falling back to SDPA"), 1)
        self.assertIn(reason, self.receipt.getvalue())

    def test_kernel_accepts_rectangular_hnd_with_query_dtype_and_default_scale(self):
        self.assertIs(self.dispatch(), self.native.return_value)
        self.assertIs(self.dispatch(), self.native.return_value)
        self.importer.assert_called_once_with("comfy_kitchen")
        self.probe.assert_called_with(self.q.device)
        args, kwargs = self.native.call_args
        self.assertEqual(kwargs, {})
        q, k, v = args
        self.assertIs(q, self.q)
        self.assertFalse(q.is_contiguous())
        self.assertEqual(k.shape, (1, 2, 5, 4))
        self.assertFalse(k.is_contiguous())
        self.assertEqual(k.dtype, q.dtype)
        self.assertEqual(v.dtype, q.dtype)
        torch.testing.assert_close(k, self.k.tensor.float())
        torch.testing.assert_close(v, self.v.tensor.float())

    def test_missing_package_falls_back_once(self):
        self.importer.side_effect = ModuleNotFoundError("missing", name="comfy_kitchen")
        self.assertIsNone(self.dispatch())
        self.assertIsNone(self.dispatch())
        self.importer.assert_called_once_with("comfy_kitchen")
        self.native.assert_not_called()
        self.assert_warned_once("missing package")

    def test_missing_public_symbol_falls_back(self):
        del self.package.int8_attention_is_available
        self.assertIsNone(self.dispatch())
        self.assertIsNone(self.dispatch())
        self.native.assert_not_called()
        self.assert_warned_once("missing API")

    def test_unsupported_cuda_is_probed_per_device(self):
        device_1_query = DeviceTensor(self.q.tensor, index=1)
        self.probe.side_effect = lambda device: device.index == 1
        self.assertIsNone(self.dispatch())
        self.assertIs(self.dispatch(device_1_query), self.native.return_value)
        self.assertIsNone(self.dispatch())
        self.importer.assert_called_once_with("comfy_kitchen")
        self.native.assert_called_once()
        self.assert_warned_once("unsupported device")

    def test_cpu_and_hip_fall_back_without_import(self):
        self.assertIsNone(self.dispatch(self.q.tensor))
        with patch.object(torch.version, "hip", "test"):
            self.assertIsNone(self.dispatch())
        self.importer.assert_not_called()
        self.probe.assert_not_called()
        self.assert_warned_once("unsupported device")

    def test_explicit_kernel_unavailability_falls_back_without_raw_error(self):
        self.native.side_effect = RuntimeError(
            "INT8 attention requires the comfy-kitchen CUDA extension on SM75 or newer, "
            "or the HIP extension on an AMD device with matrix cores (RDNA3 or newer)"
        )
        self.assertIsNone(self.dispatch())
        self.assertIsNone(self.dispatch())
        self.assert_warned_once("recoverable dispatch error")
        self.assertNotIn("RDNA3", self.receipt.getvalue())

    def test_guard_oom_fatal_and_unknown_errors_propagate(self):
        for error in (
            RuntimeError("LCA134-GUARD: no Triton binary may build in this run"),
            torch.OutOfMemoryError("CUDA out of memory"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("CUDA kernel errors might be asynchronously reported"),
            RuntimeError("unexpected operator failure"),
            TypeError("tensor programming error"),
        ):
            with self.subTest(error=type(error).__name__, message=str(error)):
                self.native.side_effect = error
                with self.assertRaises(type(error)) as received:
                    self.dispatch()
                self.assertIs(received.exception, error)
        self.assertEqual(self.receipt.getvalue(), "")


@unittest.skipIf(torch is None, "requires the explicit torch contract tier")
class KitchenAvatarRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.avatar = importlib.import_module("LongCat_Video.longcat_video.modules.avatar.attention")
        cls.generic = importlib.import_module("LongCat_Video.longcat_video.modules.attention")
        cls.models = importlib.import_module(
            "LongCat_Video.longcat_video.modules.avatar.longcat_video_dit_avatar"
        )

    def setUp(self):
        self.model_type = self.models.LongCatVideoAvatarTransformer3DModel
        self.params = {
            "hidden_size": 128,
            "caption_channels": 128,
            "num_heads": 1,
            "depth": 1,
            "cp_split_hw": [1, 1],
            "mlp_ratio": 1,
            "adaln_tembed_dim": 16,
            "output_dim": 128,
        }

    def make_block(self):
        self.assertIn("enable_ck_int8", inspect.signature(self.model_type.__init__).parameters)
        return self.model_type(**self.params, enable_ck_int8=True).eval().blocks[0]

    def test_avatar_self_and_audio_dispatch_text_stays_on_varlen_sdpa(self):
        block = self.make_block()
        x = torch.ones(1, 6, 128)
        audio = torch.ones(3, 4, 128)
        ref = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
        cache = torch.zeros(1, 1, 2, 128)
        with (
            torch.inference_mode(),
            patch.object(self.avatar, "ck_int8_attention", side_effect=lambda q, k, v: torch.zeros_like(q)) as ck,
            patch.object(self.generic, "_sdpa_varlen_attention", wraps=self.generic._sdpa_varlen_attention) as text_sdpa,
        ):
            self_output, _ = block.attn.forward_with_kv_cache(
                x[:, 2:], shape=(2, 1, 2), num_cond_latents=1, kv_cache=(cache, cache), mask_frame_range=0
            )
            self.assertEqual(self_output.shape, (1, 4, 128))
            self.assertEqual([tensor.shape[-2] for tensor in ck.call_args.args], [4, 6, 6])
            for human_num, ref_map in ((None, None), (2, ref)):
                output_cond, output_noise = block.audio_cross_attn(
                    x, audio, shape=(3, 1, 2), num_cond_latents=1,
                    x_ref_attn_map=ref_map, human_num=human_num,
                )
                self.assertEqual(output_cond.shape, (1, 2, 128))
                self.assertEqual(torch.count_nonzero(output_cond).item(), 0)
                self.assertEqual(output_noise.shape, (1, 4, 128))
                self.assertEqual(output_noise.dtype, x.dtype)
                self.assertEqual([tensor.shape[-2] for tensor in ck.call_args.args], [2, 4, 4])
            self.assertEqual(block.cross_attn._process_cross_attn(x, x[:, :2], [2]).shape, x.shape)
            self.assertEqual(ck.call_count, 3)
            text_sdpa.assert_called_once()
        self.assertAlmostEqual(block.attn.scale, 128 ** -0.5)
        self.assertAlmostEqual(block.audio_cross_attn.scale, 128 ** -0.5)

    def test_recoverable_fallback_receives_original_inputs_and_cpu_sdpa(self):
        block = self.make_block()
        q = torch.ones(1, 1, 2, 128)
        k = torch.ones(1, 1, 3, 128)
        v = torch.full_like(k, 2)
        with (
            patch.object(self.avatar, "ck_int8_attention", return_value=None) as ck,
            patch.object(self.avatar, "_sdpa_attention", wraps=self.avatar._sdpa_attention) as sdpa,
        ):
            result = block.attn._process_attn(q, k, v, (1, 1, 2))
        self.assertEqual(ck.call_count, 1)
        self.assertEqual(sdpa.call_count, 1)
        for actual, original in zip(sdpa.call_args.args, (q, k, v), strict=True):
            self.assertIs(actual, original)
        torch.testing.assert_close(result, torch.full_like(q, 2))

    def test_cpu_selection_warns_once_across_both_avatar_sites_and_keeps_outputs(self):
        ck_block = self.make_block()
        legacy_block = self.model_type(**self.params).eval().blocks[0]
        legacy_block.load_state_dict(ck_block.state_dict())
        q, k, v = (torch.ones(1, 1, length, 128) for length in (2, 3, 3))
        x, cond = torch.ones(1, 2, 128), torch.ones(1, 3, 128)
        ops = importlib.import_module("LongCat_Video.longcat_video.modules.attention_ops")
        with (
            torch.inference_mode(),
            contextlib.redirect_stdout(io.StringIO()) as log,
            patch.object(ops, "_WARNED_FALLBACKS", set()),
        ):
            for _ in range(2):
                torch.testing.assert_close(
                    ck_block.attn._process_attn(q, k, v, (1, 1, 2)),
                    legacy_block.attn._process_attn(q, k, v, (1, 1, 2)),
                )
                torch.testing.assert_close(
                    ck_block.audio_cross_attn(x, cond, shape=(1, 1, 2))[1],
                    legacy_block.audio_cross_attn(x, cond, shape=(1, 1, 2))[1],
                )
        self.assertEqual(log.getvalue().count("falling back to SDPA"), 1)

    def test_loader_routes_override_checkpoint_and_preserve_auto(self):
        wrapper = importlib.import_module("LongCat_Video.run_demo_avatar_single_audio_to_video")
        quant = importlib.import_module("LongCat_Video.longcat_video.modules.quantization")
        mode = importlib.import_module("LongCat_Video.attention_contract")
        self.assertIn(CK_MODE, mode.ATTENTION_MODES)
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            for folder in ("dit", "base_model_int8"):
                target = root / folder
                target.mkdir()
                config = {
                    **self.params, "enable_flashattn2": True, "enable_bsa": True, "enable_ck_int8": True
                }
                (target / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "base_model_int8" / "quantized_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"one": "part.safetensors"}}), encoding="utf-8"
            )
            fake_contract = SimpleNamespace(
                use_distill=False, use_int8=False, model_format="safetensors",
                metadata_root=str(root), model_path=str(root / "one.safetensors"),
                tokenizer_subfolder="tokenizer", vae_config_path="unused", vae_path="unused",
                scheduler_subfolder="scheduler", dit_config_dir=str(root / "dit"),
                model_type=wrapper.AVATAR_V15, effective_num_inference_steps=1,
                effective_text_guidance_scale=1, effective_audio_guidance_scale=1, scheduler_source="fixture",
                companion_asset_source=wrapper.OFFICIAL_COMPANION_ASSETS,
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(wrapper, "resolve_avatar_model_contract", return_value=fake_contract))
            stack.enter_context(patch.object(wrapper, "describe_ignored_lora_selection", return_value=None))
            for role in ("AutoTokenizer", "AutoencoderKLWan", "FlowMatchEulerDiscreteScheduler"):
                stack.enter_context(patch.object(wrapper, role))
            stack.enter_context(patch.object(wrapper, "LongCatVideoAvatarPipeline", side_effect=SimpleNamespace))
            stack.enter_context(patch.object(wrapper, "safe_load", return_value={}))
            stack.enter_context(patch.object(wrapper, "load_indexed_safetensors_state_dict", return_value={}))
            stack.enter_context(patch.object(wrapper, "validate_state_dict_result"))
            stack.enter_context(patch.object(quant, "safe_load_file", return_value={}))
            stack.enter_context(patch.object(self.model_type, "load_state_dict"))
            for route in ("official_sharded", "single_file_safetensors", "official_sharded_int8", "single_file_int8"):
                fake_contract.use_int8 = route.endswith("_int8")
                plan = SimpleNamespace(
                    loader_kind=route, checkpoint_root=str(root),
                    subfolder="base_model_int8" if fake_contract.use_int8 else "dit",
                    index_path="unused", shard_paths=(),
                )
                for chosen in (CK_MODE, "auto"):
                    with self.subTest(route=route, mode=chosen), patch.object(wrapper, "resolve_dit_load_plan", return_value=plan):
                        pipe = wrapper.load_longcat_video_model("unused", "unused", attention_mode=chosen)
                        block = pipe.dit.blocks[0]
                        self.assertIs(block.attn.enable_bsa, chosen == "auto")
                        self.assertIs(block.attn.enable_flashattn2, chosen == "auto")
                        self.assertIs(block.attn.enable_ck_int8, chosen == CK_MODE)
                        self.assertIs(block.audio_cross_attn.enable_ck_int8, chosen == CK_MODE)
                        self.assertFalse(hasattr(block.cross_attn, "enable_ck_int8"))


if __name__ == "__main__":
    unittest.main()
