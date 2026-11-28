"""CPU regression tests for the DiT streaming and generation boundaries."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("DiT streaming tests require the PyTorch test tier") from exc

from LongCat_Video.layer_streaming import BlockStreamer, _streaming_model
from LongCat_Video.lora_mix_contract import restore_lora_mix_baseline
from LongCat_Video.memory_lifecycle import estimate_longcat_memory
from LongCat_Video.longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
from LongCat_Video.longcat_video.modules.lora_utils import LoRAModule, LoRANetwork
from LongCat_Video.longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
from LongCat_Video.performance_contract import apply_runtime_plan, build_runtime_plan, cleanup_runtime_plan


def add_switchable_loras(dit, targets):
    """Attach actual LoRA forwards to synthetic block projections."""
    model_type = LongCatVideoAvatarTransformer3DModel
    dit._module_needs_move = model_type._module_needs_move
    dit.lora_dict = {}
    for key in ("dmd", "opsd"):
        network = LoRANetwork.__new__(LoRANetwork)
        nn.Module.__init__(network)
        network.loras = []
        for index, name, module in targets:
            lora_name = f"lora___lorahyphen___blocks___lorahyphen___{index}___lorahyphen___{name}"
            lora = LoRAModule(lora_name, module, lora_dim=4)
            lora.lora_up.weight.uniform_(-0.03, 0.03)
            network.add_module(lora_name, lora)
            network.loras.append(lora)
        dit.lora_dict[key] = network
    for position, (_, _, module) in enumerate(targets):
        module.org_forward = module.forward
        module.forward = model_type._create_multi_lora_forward(
            dit, module, [network.loras[position] for network in dit.lora_dict.values()]
        )
    dit.lora_mix_config = {"dmd_key": "dmd", "opsd_key": "opsd", "mix_steps": 1, "mix_alpha": 0.5}
    dit._lora_mix_active = None
    return model_type.set_lora_mix_step.__get__(dit)


class ToyDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_scale = nn.Parameter(torch.ones(()))
        self.blocks = nn.ModuleList(nn.Linear(2, 2, bias=False) for _ in range(8))

    def forward(self, hidden_states, **kwargs):
        values = hidden_states.reshape(-1, 2) * self.input_scale
        for block in self.blocks:
            values = block(values)
        if kwargs.get("return_kv"):
            return values, {}
        return values


class ImmediateStream:
    def wait_event(self, event):
        event.synchronize()

    def synchronize(self):
        pass

    def record_event(self, event=None):
        event = event or ImmediateEvent()
        event.record(self)
        return event


class ImmediateEvent:
    def record(self, stream=None):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


class CpuTransfers:
    """Keep tensors on CPU and expose GPU placements via storage addresses."""

    def __init__(self, stack):
        self.device_allocations = set()
        self.pinned_allocations = set()
        self.moves = []
        self.copy_modes = []
        tensor_to = torch.Tensor.to
        stream = ImmediateStream()

        def transfer(tensor, *args, **kwargs):
            device = kwargs.get("device", args[0] if args else None)
            if isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda":
                result = tensor.clone()
                self.moves.append(tensor.numel())
                self.copy_modes.append((kwargs.get("non_blocking", False), tensor.data_ptr() in self.pinned_allocations))
                self.device_allocations.add(result.data_ptr())
                return result
            return tensor_to(tensor, *args, **kwargs)

        def pin(tensor, *args, **kwargs):
            result = tensor.clone()
            self.pinned_allocations.add(result.data_ptr())
            return result

        stack.enter_context(patch.object(torch.Tensor, "to", transfer))
        stack.enter_context(patch.object(torch.Tensor, "pin_memory", pin))
        stack.enter_context(patch.object(torch.Tensor, "is_pinned", lambda tensor: tensor.data_ptr() in self.pinned_allocations))
        stack.enter_context(patch.object(torch.Tensor, "record_stream", lambda tensor, active_stream: None))
        stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=stream))
        stack.enter_context(patch.object(torch.cuda, "Stream", return_value=ImmediateStream()))
        stack.enter_context(patch.object(torch.cuda, "Event", side_effect=lambda *args, **kwargs: ImmediateEvent()))
        stack.enter_context(patch.object(torch.cuda, "stream", side_effect=lambda *args: ExitStack()))
        stack.enter_context(patch.object(torch.cuda, "device", side_effect=lambda *args: ExitStack()))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        stack.enter_context(patch.object(torch.cuda, "synchronize"))
        stack.enter_context(patch.dict("os.environ", {"LONGCAT_STREAMING_ASYNC": "1"}))

    def placed_blocks(self, dit):
        return sum(block.weight.data_ptr() in self.device_allocations for block in dit.blocks)


class LayerStreamingReproductionTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        stack.enter_context(torch.no_grad())
        self.transfers = CpuTransfers(stack)
        self.dit = ToyDiT()

    def pipeline(self):
        pipeline = LongCatVideoAvatarPipeline.__new__(LongCatVideoAvatarPipeline)
        pipeline.dit = self.dit
        pipeline.vae = nn.Identity()
        plan = build_runtime_plan(torch.device("cuda"), 3)
        apply_runtime_plan(pipeline, plan)
        self.addCleanup(cleanup_runtime_plan, pipeline, plan)
        return pipeline

    @staticmethod
    def cache_pass(pipeline):
        pipeline._cache_clean_latents(torch.ones(1, 1, 1, 2), 1, False, "cpu", torch.float32, None, 1, 1, 0)

    def test_prefetch_three_places_four_blocks_during_first_block(self):
        resident = []
        with _streaming_model(self.dit, ["blocks"], torch.device("cuda"), 3) as streamed:
            handle = self.dit.blocks[0].register_forward_pre_hook(
                lambda module, args: resident.append(self.transfers.placed_blocks(self.dit))
            )
            self.addCleanup(handle.remove)
            streamed(torch.ones(1, 2))
        self.assertEqual(resident, [4], "prefetch depth 3 must place the current block and three look-ahead blocks")

    def test_kv_cache_forward_keeps_the_original_dit(self):
        pipeline = self.pipeline()
        self.cache_pass(pipeline)
        self.assertIs(pipeline.dit, self.dit, "cache preparation changed the pipeline's DiT identity")

    def test_two_context_entries_move_non_block_weight_once(self):
        pipeline = self.pipeline()
        self.cache_pass(pipeline)
        self.cache_pass(pipeline)
        self.assertEqual(
            self.transfers.moves.count(1),
            1,
            "non-block weights should stay placed across contexts in the same runtime plan",
        )

    def test_delayed_compute_holds_slots_and_copy_is_waited_before_use(self):
        calls = []
        compute = ImmediateStream()
        copy = ImmediateStream()

        class DelayedEvent(ImmediateEvent):
            stream = None
            complete = False

            def record(self, stream=None):
                self.stream = stream
                calls.append(("record", stream, self))

            def query(self):
                return self.complete

            def synchronize(self):
                calls.append(("synchronize", self.stream, self))
                self.complete = True

        def wait_event(event):
            self.assertIs(event.stream, copy)
            calls.append(("wait", copy, event))

        with (
            patch.object(compute, "wait_event", side_effect=wait_event),
            patch.object(torch.cuda, "current_stream", return_value=compute),
            patch.object(torch.cuda, "Stream", return_value=copy),
            patch.object(torch.cuda, "Event", side_effect=DelayedEvent),
            _streaming_model(self.dit, "blocks", torch.device("cuda"), 1),
        ):
            streamer = self.dit._longcat_block_streamer
            previous_load = streamer._load
            placed = []

            def load(index, **kwargs):
                self.assertLess(len(streamer.ready) + len(streamer.pending), 2)
                placed.append(index)
                return previous_load(index, **kwargs)

            with patch.object(streamer, "_load", side_effect=load):
                x = torch.ones(1, 2)
                self.dit(x)
                self.dit(x)
            self.assertEqual(placed[:17], [*range(8), *range(8), 0])
            self.assertTrue(any(kind == "synchronize" and stream is compute for kind, stream, _ in calls))
            waits = [(i, event) for i, (kind, _, event) in enumerate(calls) if kind == "wait"]
            self.assertTrue(waits)
            for index, event in waits:
                self.assertIn(("record", copy, event), calls[:index])

    def test_miss_discards_stale_lookahead_and_reanchors(self):
        x = torch.ones(1, 2)
        eager_after_miss = self.dit.blocks[6](x)
        with _streaming_model(self.dit, "blocks", torch.device("cuda"), 2):
            streamer = self.dit._longcat_block_streamer
            self.dit.blocks[0](x)
            self.dit.blocks[1](x)
            self.assertEqual(set(streamer.ready), {2, 3})
            stale_copy = streamer.ready[3].copy_done
            self.assertIsNotNone(stale_copy)
            with patch.object(stale_copy, "synchronize", wraps=stale_copy.synchronize) as synchronize:
                self.assertTrue(torch.equal(self.dit.blocks[6](x), eager_after_miss))
                synchronize.assert_called_once_with()
            self.assertEqual(set(streamer.ready), {7, 0})
            self.assertEqual(len(streamer.pending), 1)

    def test_partial_hook_setup_restores_non_block_storage_and_hooks(self):
        original = self.dit.input_scale.data_ptr()
        with patch.object(self.dit.blocks[2], "register_forward_hook", side_effect=RuntimeError("setup failure")):
            with self.assertRaisesRegex(RuntimeError, "setup failure"):
                BlockStreamer(self.dit, "blocks", torch.device("cuda"), 2)
        self.assertEqual(self.dit.input_scale.data_ptr(), original)
        self.assertFalse(hasattr(self.dit, "_longcat_block_streamer"))
        for block in self.dit.blocks:
            self.assertFalse(block._forward_pre_hooks)
            self.assertFalse(block._forward_hooks)

    def test_streaming_generation_cleans_once_even_when_body_raises(self):
        pipeline = self.pipeline()
        self.cache_pass(pipeline)
        streamer = pipeline._dit_streamer
        self.assertIs(self.dit._longcat_block_streamer, streamer)
        self.assertTrue(self.dit.lora_runtime_offload)
        with patch.object(streamer, "close", wraps=streamer.close) as close:
            try:
                with pipeline._model_ctx(3):
                    raise RuntimeError("generation")
            except RuntimeError:
                pipeline.end_dit_streaming()
            pipeline.end_dit_streaming()
            close.assert_called_once_with()
        self.assertIsNone(pipeline._dit_streamer)
        self.assertFalse(hasattr(self.dit, "_longcat_block_streamer"))
        for block in self.dit.blocks:
            self.assertFalse(block._forward_pre_hooks)
            self.assertFalse(block._forward_hooks)

    def test_pin_budget_counts_distinct_owned_storage_and_pageable_copies_are_sync(self):
        tensor_bytes = 4 * self.dit.blocks[0].weight.element_size()
        self.dit.blocks[0].register_buffer("alias", self.dit.blocks[0].weight)
        with (
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=5 * tensor_bytes)),
            _streaming_model(self.dit, "blocks", torch.device("cuda"), 1),
        ):
            streamer = self.dit._longcat_block_streamer
            self.dit(torch.ones(1, 2))
            self.assertEqual(streamer.pinned_bytes, 2 * tensor_bytes)
            self.assertEqual(len(self.transfers.pinned_allocations), 2)
            self.assertIn((True, True), self.transfers.copy_modes)
            self.assertIn((False, False), self.transfers.copy_modes)
            self.assertNotIn((True, False), self.transfers.copy_modes)
        self.assertEqual(streamer.pinned_bytes, 0)

    def test_disabled_async_failed_pin_and_missing_cuda_keep_the_clamped_cap(self):
        fallbacks = (
            patch.dict("os.environ", {"LONGCAT_STREAMING_ASYNC": "0"}),
            patch.object(torch.Tensor, "pin_memory", side_effect=RuntimeError("pin failure")),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=None)),
        )
        for fallback in fallbacks:
            with self.assertLogs("LongCat_Video.layer_streaming", "WARNING") as logs:
                with fallback, _streaming_model(self.dit, "blocks", torch.device("cuda"), 64):
                    streamer = self.dit._longcat_block_streamer
                    self.assertEqual(streamer.depth, 7)
                    self.dit(torch.ones(1, 2))
                    self.assertEqual(streamer.pinned_bytes, 0)
                    self.assertLessEqual(len(streamer.ready) + len(streamer.pending), 8)
            self.assertEqual(len(logs.output), 1)
        self.assertTrue(all(not async_copy for async_copy, _ in self.transfers.copy_modes))

    def test_lora_selection_uses_activation_dtype_and_retains_both_networks(self):
        self.dit.to(dtype=torch.bfloat16)
        step = add_switchable_loras(self.dit, [(0, "projection", self.dit.blocks[0])])
        weight_sizes = self.dit.lora_dict["dmd"].loras[0].lora_down.weight.numel()
        weight_sizes += self.dit.lora_dict["dmd"].loras[0].lora_up.weight.numel()
        x = torch.ones(1, 2, dtype=torch.bfloat16)
        observed = []
        lora_down = self.dit.lora_dict["dmd"].loras[0].lora_down

        def read_weights(module, args):
            streamer = self.dit._longcat_block_streamer
            observed.append((module.weight.dtype, len(streamer.ready[0].tensors)))

        with _streaming_model(self.dit, "blocks", torch.device("cuda"), 1):
            handle = lora_down.register_forward_pre_hook(read_weights)
            try:
                step(0)
                mixed = self.dit(x)
                step(1)
                opsd = self.dit(x)
                streamer = self.dit._longcat_block_streamer
                self.assertEqual(streamer.pinned_bytes, 8 * 8 + 2 * weight_sizes * 4)
            finally:
                handle.remove()
        self.assertEqual(observed, [(torch.bfloat16, 5)])
        self.assertEqual(lora_down.weight.dtype, torch.float32)
        self.dit.lora_runtime_offload = False
        step(0)
        self.assertTrue(torch.equal(mixed, self.dit(x)))
        step(1)
        self.assertTrue(torch.equal(opsd, self.dit(x)))

        wrapper = type("Pipeline", (), {"dit": self.dit, "vae": nn.Linear(2, 2, bias=False)})()
        eager = estimate_longcat_memory(wrapper)
        streaming = estimate_longcat_memory(wrapper, 1)
        self.assertEqual(eager.dit_bytes, 66)
        self.assertEqual(streaming.dit_bytes, 18)
        self.assertEqual(streaming.vae_bytes, 16)
        self.assertEqual(streaming.lora_bytes, 2 * 2 * weight_sizes * 16 + 8)
        self.assertEqual(streaming.total_owned_bytes, streaming.dit_bytes + streaming.lora_bytes + 16)

    def test_sampler_lora_restore_does_not_move_streamer_owned_weights(self):
        projection = self.dit.blocks[0]
        self.dit.blocks[0] = nn.Sequential()
        self.dit.blocks[0].add_module("projection", projection)
        step = add_switchable_loras(self.dit, [(0, "projection", projection)])
        model_type = LongCatVideoAvatarTransformer3DModel
        for name in ("enable_loras", "disable_all_loras", "_get_module_by_name", "_create_multi_lora_forward"):
            setattr(self.dit, name, getattr(model_type, name).__get__(self.dit))
        self.dit.active_loras = list(self.dit.lora_dict)

        with ExitStack() as stack:
            stack.enter_context(_streaming_model(self.dit, "blocks", torch.device("cuda"), 1))
            step(0)
            self.dit(torch.ones(1, 2))
            self.assertIn(0, self.dit._longcat_block_streamer.ready)
            moves = [stack.enter_context(patch.object(network.loras[0], "to")) for network in self.dit.lora_dict.values()]
            restore_lora_mix_baseline(self.dit)
            for move in moves:
                move.assert_not_called()
            self.assertIsNone(self.dit.lora_mix_config)
            self.assertEqual(self.dit.active_loras, ["dmd"])
