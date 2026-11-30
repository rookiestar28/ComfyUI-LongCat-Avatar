"""Storage ownership of the Comfy-Org adapter pair and its effect on block streaming.

The block streamer keeps a Windows file mapping only when it is one of the shard mappings registered on the model.
Adapter tensors that keep the mapping of their own adapter file would send every streamed run to the synchronous
placement path. These tests use tiny synthetic adapters and never read a real adapter file.
"""

from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from safetensors.torch import load_file, save_file
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "safetensors"}:
        raise
    raise unittest.SkipTest("adapter storage tests require the PyTorch test tier") from exc

from LongCat_Video.companion_lora import AvatarLoraLayout, convert_comfyorg_lora
from LongCat_Video.layer_streaming import BlockStreamer, _retained_mappings
from LongCat_Video.longcat_video.modules.avatar import longcat_video_dit_avatar as avatar
from LongCat_Video.streaming_host_mappings import describe_shard, windows_host_memory
from tests.test_layer_streaming_prefetch import CpuTransfers

LAYOUT = AvatarLoraLayout(depth=1, hidden_size=2, ffn_size=3)
PROJECTIONS = {
    "self_attn.q": (2, 2), "self_attn.k": (2, 2), "self_attn.v": (2, 2), "self_attn.o": (2, 2),
    "cross_attn.q": (2, 2), "cross_attn.k": (2, 2), "cross_attn.v": (2, 2),
    "ffn.w1": (2, 3), "ffn.w2": (3, 2), "ffn.w3": (2, 3),
}
# Target module, its source projections and the Linear shape the adapter attaches to.
TARGETS = {
    "attn.qkv": ("self_attn.q", "self_attn.k", "self_attn.v"),
    "attn.proj": ("self_attn.o",),
    "cross_attn.q_linear": ("cross_attn.q",),
    "cross_attn.kv_linear": ("cross_attn.k", "cross_attn.v"),
    "ffn.w1": ("ffn.w1",), "ffn.w2": ("ffn.w2",), "ffn.w3": ("ffn.w3",),
}


def adapter_state(seed):
    """One Comfy-Org adapter file's tensors, in the production key structure and BF16."""
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, (inputs, outputs) in PROJECTIONS.items():
        prefix = f"diffusion_model.blocks.0.{name}"
        state[f"{prefix}.lora_down.weight"] = torch.randn((128, inputs), generator=generator).to(torch.bfloat16)
        state[f"{prefix}.lora_up.weight"] = torch.randn((outputs, 128), generator=generator).to(torch.bfloat16)
        state[f"{prefix}.alpha"] = torch.tensor(64, dtype=torch.bfloat16)
    return state


class AdapterHost(nn.Module):
    """A tiny DiT that carries the real adapter methods and the production target names."""

    _build_lora_network = avatar.LongCatVideoAvatarTransformer3DModel._build_lora_network
    load_comfyorg_lora_pair = avatar.LongCatVideoAvatarTransformer3DModel.load_comfyorg_lora_pair

    def __init__(self):
        super().__init__()
        self.lora_dict = {}
        self.blocks = nn.ModuleList(self._block() for _ in range(2))

    @staticmethod
    def _block():
        block = nn.Module()
        block.attn = nn.Module()
        block.cross_attn = nn.Module()
        block.ffn = nn.Module()
        for target, names in TARGETS.items():
            group, name = target.split(".")
            inputs, outputs = PROJECTIONS[names[0]]
            setattr(getattr(block, group), name, nn.Linear(inputs, outputs * len(names), bias=False))
        return block


def load_pair_with_tiny_layout(host, first, second):
    """Call the real pair loader; only the production layout is replaced by the tiny one."""
    with patch.object(
        avatar, "convert_comfyorg_lora", side_effect=lambda state: convert_comfyorg_lora(state, LAYOUT)
    ):
        host.load_comfyorg_lora_pair(str(first), str(second))


class AdapterFiles:
    def __init__(self, case):
        worktree = Path(__file__).resolve().parents[1]
        # Windows keeps a mapped file locked; a failing run must not turn into a cleanup error.
        self.directory = Path(case.enterContext(TemporaryDirectory(dir=worktree, ignore_cleanup_errors=True)))
        self.paths = []
        for seed, name in ((11, "dmd"), (12, "opsd")):
            path = self.directory / f"{name}.safetensors"
            save_file(adapter_state(seed), str(path))
            self.paths.append(path)

    def expected(self):
        """The converted source state of each file, read independently of the loader under test."""
        return [convert_comfyorg_lora(load_file(str(path), device="cpu"), LAYOUT) for path in self.paths]


class PairLoaderStorageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.no_grad())
        self.files = AdapterFiles(self)

    def load(self):
        host = AdapterHost()
        load_pair_with_tiny_layout(host, *self.files.paths)
        return host

    def test_kept_adapter_tensors_equal_the_converted_source_in_every_platform(self):
        host = self.load()
        expected = dict(zip(("dmd", "opsd"), self.files.expected(), strict=True))
        self.assertEqual(set(host.lora_dict), {"dmd", "opsd"})
        for key, network in host.lora_dict.items():
            actual = network.state_dict()
            self.assertEqual(actual.keys(), expected[key].keys())
            for name, tensor in actual.items():
                with self.subTest(adapter=key, tensor=name):
                    source = expected[key][name]
                    self.assertEqual(tensor.dtype, source.dtype)
                    self.assertEqual(tensor.shape, source.shape)
                    self.assertTrue(torch.equal(tensor, source))
                    if name.endswith(".weight"):
                        self.assertEqual(tensor.dtype, torch.bfloat16)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_pair_loader_retains_no_adapter_file_mapping(self):
        memory = windows_host_memory()
        self.assertIsNotNone(memory)
        host = self.load()
        retained = {}
        for key, network in host.lora_dict.items():
            for name, tensor in (*network.named_parameters(), *network.named_buffers()):
                bases = _retained_mappings(tensor, memory)
                if bases:
                    retained[f"{key}.{name}"] = sorted(bases)
        self.assertEqual(retained, {})


class StreamerSchedulingWithAdaptersTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        stack.enter_context(torch.no_grad())
        self.transfers = CpuTransfers(stack)
        self.files = AdapterFiles(self)

    def host_with_registered_weights(self):
        """The main weights are mapped and registered, as the ConvRot loader leaves them."""
        memory = windows_host_memory()
        self.assertIsNotNone(memory)
        host = AdapterHost()
        state = {name: torch.full(tensor.shape, 0.5) for name, tensor in host.state_dict().items()}
        path = self.files.directory / "main.safetensors"
        save_file(state, str(path))
        loaded = load_file(str(path), device="cpu")
        mapping = describe_shard(memory, path, loaded)
        self.assertIsNotNone(mapping)
        host.load_state_dict(loaded, strict=True, assign=True)
        host._longcat_shard_mappings = (mapping,)
        return host, memory

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_adapters_from_the_pair_loader_do_not_send_the_streamer_to_the_fallback(self):
        host, memory = self.host_with_registered_weights()
        load_pair_with_tiny_layout(host, *self.files.paths)
        streamer = BlockStreamer(host, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        streamer.prepare_host_store()
        self.assertNotEqual(streamer.host_conversion.skipped, "fallback_shard_mapping_unknown")
        self.assertIsNone(streamer.host_conversion.skipped)
        self.assertEqual([row.ordinal for row in streamer.host_conversion.shards if row.released], [1])
        streamer.close()
        self.assertEqual(streamer.remaining_shard_mappings(), 0)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_an_unregistered_adapter_mapping_still_sends_the_streamer_to_the_fallback(self):
        # Guard of the streamer rule itself: this case passes with and without the loader fix.
        host, memory = self.host_with_registered_weights()
        load_pair_with_tiny_layout(host, *self.files.paths)
        lora = host.lora_dict["dmd"].loras[0]
        stray = self.files.directory / "stray.safetensors"
        shape, dtype = lora.lora_down.weight.shape, lora.lora_down.weight.dtype
        save_file({"stray": torch.ones(shape, dtype=dtype)}, str(stray))
        mapped = load_file(str(stray), device="cpu")["stray"]
        self.assertIsNotNone(memory.mapped_base(mapped.untyped_storage().data_ptr()))
        lora.lora_down.weight = nn.Parameter(mapped, requires_grad=False)
        streamer = BlockStreamer(host, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        with self.assertLogs("LongCat_Video.layer_streaming", "WARNING") as warnings:
            streamer.prepare_host_store()
        self.assertEqual(streamer.host_conversion.skipped, "fallback_shard_mapping_unknown")
        self.assertEqual(len(warnings.records), 1)


if __name__ == "__main__":
    unittest.main()
