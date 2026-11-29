"""Opt-in bit-identity and allocation stress checks for DiT block streaming."""

from hashlib import sha256
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if os.environ.get("LONGCAT_CUDA_TESTS") != "1":
    raise unittest.SkipTest("set LONGCAT_CUDA_TESTS=1 to run the standalone CUDA checks")

import psutil
import torch

from LongCat_Video.layer_streaming import STREAMING_PINNED_RAM_FRACTION, _streaming_model
from LongCat_Video.longcat_video.modules.quantization import QuantizedLinear
from LongCat_Video.memory_lifecycle import estimate_longcat_memory
from scripts.measure_layer_streaming import build_synthetic_dit
from scripts.streaming_host_evidence import HostEvidence, conversion_readback, streamer_sources
from tests.test_layer_streaming_prefetch import add_switchable_loras


DEPTHS = (1, 2, 4)
FORMATS = ("bf16", "int8")
GROUP_SIZE = 10
VRAM_ALLOWANCE = 64 * 1024**2


def checksum(output):
    return sha256(output.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


class LayerStreamingCudaTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "explicitly enabled CUDA gate requires a CUDA device")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.physical_ram = psutil.virtual_memory().total
        self.enterContext(torch.inference_mode())
        torch.manual_seed(152)

    def fixture(self, weight_format):
        dit = build_synthetic_dit(torch, QuantizedLinear, blocks=8, hidden_size=4096, dtype=weight_format)
        step = add_switchable_loras(
            dit, [(index, "self_out", block.self_out) for index, block in enumerate(dit.blocks)]
        )
        inputs = torch.randn(1, 16, 4096, dtype=torch.bfloat16, device=self.device)
        return dit, step, inputs

    def eager_reference(self, dit, step, inputs):
        lora_state = {
            name: {key: tensor.clone() for key, tensor in network.state_dict().items()}
            for name, network in dit.lora_dict.items()
        }
        dit.lora_runtime_offload = False
        dit.to(self.device)
        for network in dit.lora_dict.values():
            network.to(self.device)
        try:
            # Warm both selections so the matched baseline measures temporary
            # inference allocations once the eager weights are resident.
            step(0)
            dit(inputs)
            step(1)
            dit(inputs)
            torch.cuda.synchronize(self.device)
            placed = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            outputs = []
            for index in range(GROUP_SIZE):
                step(index % 2)
                outputs.append(dit(inputs))
            torch.cuda.synchronize(self.device)
            transient = torch.cuda.max_memory_allocated(self.device) - placed
            expected = tuple(output.cpu() for output in outputs[:2])
            self.assertFalse(torch.equal(*expected), "test fixture must exercise the mix transition")
        finally:
            dit.to("cpu")
            for name, network in dit.lora_dict.items():
                network.to("cpu", dtype=torch.float32)
                network.load_state_dict(lora_state[name])
            dit.lora_runtime_offload = True
        return expected, transient

    def test_bf16_and_int8_match_eager_bit_for_bit_at_each_depth(self):
        for weight_format in FORMATS:
            dit, step, inputs = self.fixture(weight_format)
            expected, _ = self.eager_reference(dit, step, inputs)
            for depth in DEPTHS:
                with self.subTest(weight_format=weight_format, depth=depth):
                    with _streaming_model(dit, "blocks", self.device, depth):
                        for selection in (0, 1, 0, 1):
                            step(selection)
                            self.assertTrue(torch.equal(dit(inputs).cpu(), expected[selection]))
            del dit, step, inputs

    def test_200_forwards_per_format_keep_bit_identity_and_allocator_bound(self):
        for weight_format in FORMATS:
            dit, step, inputs = self.fixture(weight_format)
            expected, eager_transient = self.eager_reference(dit, step, inputs)
            expected_checksums = tuple(map(checksum, expected))
            model = SimpleNamespace(dit=dit)
            baseline_stats = torch.cuda.memory_stats(self.device)
            copy_stream_ids = set()
            reserved_after_close = []
            for group in range(200 // GROUP_SIZE):
                depth = DEPTHS[group % len(DEPTHS)]
                weight_bound = estimate_longcat_memory(model, depth).total_owned_bytes
                with self.subTest(weight_format=weight_format, group=group, depth=depth):
                    idle = torch.cuda.memory_allocated(self.device)
                    torch.cuda.reset_peak_memory_stats(self.device)
                    with _streaming_model(dit, "blocks", self.device, depth):
                        streamer = dit._longcat_block_streamer
                        if weight_format == "bf16":
                            self.assertIsNotNone(streamer.copy_stream)
                            copy_stream_id = streamer.copy_stream.cuda_stream
                        streamer.prepare_host_layout()
                        evidence = HostEvidence(torch, streamer_sources(streamer))
                        evidence.observe("before")
                        original_load = streamer._load
                        live_max = 0

                        def check_load(index, **kwargs):
                            nonlocal live_max
                            live = len(streamer.ready) + len(streamer.pending) + 1
                            live_max = max(live_max, live)
                            self.assertLessEqual(live, 1 + depth)
                            original_load(index, **kwargs)

                        with patch.object(streamer, "_load", side_effect=check_load):
                            outputs = []
                            for index in range(GROUP_SIZE):
                                step(index % 2)
                                outputs.append(dit(inputs))
                            torch.cuda.synchronize(self.device)
                        peak = torch.cuda.max_memory_allocated(self.device) - idle
                        pin_peak = streamer.pinned_bytes
                        evidence.observe("peak", streamer)
                        self.assertEqual(live_max, 1 + depth)
                        self.assertGreater(peak, 0, "CUDA allocator readback did not observe model placement")
                        self.assertLessEqual(peak, weight_bound + eager_transient + VRAM_ALLOWANCE)
                        checksums = tuple(map(checksum, outputs))
                        self.assertEqual(checksums, expected_checksums * (GROUP_SIZE // 2))
                        del outputs
                    evidence.observe("after", streamer)
                    print(
                        f"format={weight_format} depth={depth} group={group} peak_delta_bytes={peak} "
                        f"idle_bytes={idle} weight_bound_bytes={weight_bound} eager_transient_bytes={eager_transient} "
                        f"allowance_bytes={VRAM_ALLOWANCE} max_live_blocks={live_max} pinned_bytes={pin_peak} "
                        f"physical_ram_bytes={self.physical_ram} pin_budget_bytes={streamer.budget} "
                        f"pin_budget_fraction={STREAMING_PINNED_RAM_FRACTION} "
                        f"host_conversion={conversion_readback(streamer)} "
                        f"checksums={expected_checksums} host_memory={evidence.samples}",
                        flush=True,
                    )
                    self.assertTrue(evidence.passes(streamer.budget), evidence.samples)
                    self.assertTrue(streamer.host_conversion.within_bound, conversion_readback(streamer))
                    if weight_format == "bf16":
                        stats = torch.cuda.memory_stats(self.device)
                        reserved = stats["reserved_bytes.all.current"]
                        copy_stream_ids.add(copy_stream_id)
                        reserved_after_close.append(reserved)
                        retries = stats["num_alloc_retries"] - baseline_stats["num_alloc_retries"]
                        ooms = stats["num_ooms"] - baseline_stats["num_ooms"]
                        print(
                            f"bf16_copy_stream group={group} stream_id={copy_stream_id} "
                            f"reserved_after_close={reserved} allocated_after_close={stats['allocated_bytes.all.current']} "
                            f"alloc_retries={retries} ooms={ooms}",
                            flush=True,
                        )
                        self.assertEqual(len(copy_stream_ids), 1)
                        self.assertEqual((retries, ooms), (0, 0))
                        if group >= len(DEPTHS):
                            self.assertEqual(reserved, reserved_after_close[len(DEPTHS) - 1])
            del dit, step, inputs, model
