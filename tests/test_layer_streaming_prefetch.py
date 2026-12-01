"""CPU regression tests for the DiT streaming and generation boundaries."""

from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("DiT streaming tests require the PyTorch test tier") from exc

from LongCat_Video.layer_streaming import (
    BlockStreamer,
    HostStorePreparationError,
    _HostTensor,
    _streaming_model,
)
from LongCat_Video.lora_mix_contract import restore_lora_mix_baseline
from LongCat_Video.memory_lifecycle import estimate_longcat_memory
from LongCat_Video.longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
from LongCat_Video.longcat_video.modules.lora_utils import LoRAModule, LoRANetwork
from LongCat_Video.longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
from LongCat_Video.performance_contract import apply_runtime_plan, build_runtime_plan, cleanup_runtime_plan
from LongCat_Video.streaming_host_mappings import WindowsHostMemory, describe_shard, windows_host_memory
from scripts.streaming_host_evidence import HostEvidence, block_sources, coverage, streamer_sources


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
        self.pinned_allocations = {}
        self.external_pins = {}
        self.registration_calls = []
        self.unregistration_calls = []
        self.moves = []
        self.copy_modes = []
        tensor_to = torch.Tensor.to
        stream = ImmediateStream()
        if sys.platform != "win32":
            import psutil

            process = psutil.Process()

            def memory_info():
                rss = process.memory_info().rss
                return SimpleNamespace(rss=rss, private=rss)

            memory = SimpleNamespace(mapped_base=lambda pointer: None, available=lambda: (1 << 48, 1 << 48))
            stack.enter_context(patch("LongCat_Video.layer_streaming.windows_host_memory", return_value=memory))
            stack.enter_context(patch("psutil.Process", return_value=SimpleNamespace(memory_info=memory_info)))
        else:
            # GUARD: this fixture must not read the live host's headroom. The conversion floor
            # (_CONVERSION_FREE_FLOOR, 32 GiB) sends a smaller host, such as a hosted runner, to
            # fallback_conversion_headroom before any conversion runs. Real mapped readback stays; only the
            # headroom is fixed. The low-headroom path is pinned separately by
            # test_shard_conversion_requires_both_physical_and_commit_headroom, whose inner patch wins.
            stack.enter_context(
                patch.object(WindowsHostMemory, "available", return_value=(100 * 1024**3, 100 * 1024**3))
            )

        def transfer(tensor, *args, **kwargs):
            device = kwargs.get("device", args[0] if args else None)
            if isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda":
                result = tensor.clone()
                self.moves.append(tensor.numel())
                self.copy_modes.append((kwargs.get("non_blocking", False), self.is_pinned(tensor)))
                self.device_allocations.add(result.data_ptr())
                return result
            return tensor_to(tensor, *args, **kwargs)

        stack.enter_context(patch.object(torch.Tensor, "to", transfer))
        stack.enter_context(patch.object(torch.Tensor, "is_pinned", lambda tensor: self.is_pinned(tensor)))
        stack.enter_context(patch("LongCat_Video.layer_streaming.PAGESIZE", 1))
        stack.enter_context(patch.dict("LongCat_Video.layer_streaming._COPY_STREAMS", clear=True))
        stack.enter_context(patch.object(torch.cuda, "cudart", return_value=self))
        stack.enter_context(patch.object(torch.Tensor, "record_stream", lambda tensor, active_stream: None))
        stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=stream))
        stack.enter_context(patch.object(torch.cuda, "current_device", return_value=0))
        stack.enter_context(patch.object(torch.cuda, "Stream", return_value=ImmediateStream()))
        stack.enter_context(patch.object(torch.cuda, "Event", side_effect=lambda *args, **kwargs: ImmediateEvent()))
        stack.enter_context(patch.object(torch.cuda, "stream", side_effect=lambda *args: ExitStack()))
        stack.enter_context(patch.object(torch.cuda, "device", side_effect=lambda *args: ExitStack()))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        stack.enter_context(patch.object(torch.cuda, "synchronize"))
        stack.enter_context(patch.dict("os.environ", {"LONGCAT_STREAMING_ASYNC": "1"}))

    def is_pinned(self, tensor):
        pointer = tensor.untyped_storage().data_ptr()
        return any(
            start <= pointer < start + size
            for registered in (self.pinned_allocations, self.external_pins)
            for start, size in registered.items()
        )

    def cudaHostRegister(self, pointer, size, flags):
        self.registration_calls.append((pointer, size, flags))
        self.pinned_allocations[pointer] = size
        return 0

    def cudaHostUnregister(self, pointer):
        self.unregistration_calls.append(pointer)
        del self.pinned_allocations[pointer]
        return 0

    def placed_blocks(self, dit):
        return sum(block.weight.data_ptr() in self.device_allocations for block in dit.blocks)


class LayerStreamingReproductionTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        stack.enter_context(torch.no_grad())
        self.transfers = CpuTransfers(stack)
        self.dit = ToyDiT()

    def mapped_fixture(self):
        from safetensors.torch import load_file, save_file

        worktree = Path(__file__).resolve().parents[1]
        temp = Path(self.enterContext(TemporaryDirectory(dir=worktree)))
        model = nn.Module()
        model.blocks = nn.ModuleList(nn.Module() for _ in range(2))
        for owner, key in ((model.blocks[0], "first"), (model.blocks[0], "second"), (model.blocks[1], "weight")):
            owner.register_buffer(key, torch.empty(4096, dtype=torch.uint8, device="meta"))
        model.register_buffer("outer", torch.empty(4096, dtype=torch.uint8, device="meta"))
        model.register_buffer("retained_base", torch.empty(4096, dtype=torch.uint8, device="meta"))
        model.register_parameter("scale", nn.Parameter(torch.empty(4096, device="meta")))
        shards = (
            {"blocks.0.first": torch.full((4096,), 11, dtype=torch.uint8), "outer": torch.ones(4096, dtype=torch.uint8)},
            {
                "blocks.0.second": torch.full((4096,), 22, dtype=torch.uint8),
                "blocks.1.weight": torch.full((4096,), 33, dtype=torch.uint8),
                "retained_base": torch.full((4096,), 44, dtype=torch.uint8),
                "scale": torch.full((4096,), 1.5),
            },
        )
        state = {}
        metadata = []
        memory = windows_host_memory()
        for index, shard in enumerate(shards):
            path = temp / f"shard-{index}.safetensors"
            save_file(shard, path)
            loaded = load_file(path, device="cpu")
            mapping = describe_shard(memory, path, loaded)
            self.assertIsNotNone(mapping)
            metadata.append(mapping)
            state.update(loaded)
        model.load_state_dict(state, strict=True, assign=True)
        model.blocks[0].register_buffer("first_alias", model.blocks[0].first, persistent=False)
        model.scale.data = model.scale.data.to(torch.bfloat16)
        model.retained_base.data = model.retained_base.clone()
        model._longcat_shard_mappings = tuple(metadata)
        return model, memory.mapped_base

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_mapped_shards_release_straddler_and_non_block_owners_before_registration(self):
        model, mapped = self.mapped_fixture()
        original = [shard.base for shard in model._longcat_shard_mappings]
        retained_base_id = id(model.retained_base)
        scale_pointer = model.scale.data_ptr()
        streamer = BlockStreamer(model, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        streamer.prepare_host_store()
        self.assertEqual([mapped(base) for base in original], [None, None])
        self.assertEqual(streamer.host_conversion.straddling_blocks, {0: [1, 2]})
        self.assertEqual([row.ordinal for row in streamer.host_conversion.shards if row.released], [1, 2])
        self.assertTrue(streamer.host_conversion.within_bound)
        self.assertNotEqual(id(model.retained_base), retained_base_id)
        self.assertEqual(model.scale.data_ptr(), scale_pointer)
        self.assertEqual(model.scale.dtype, torch.bfloat16)
        self.assertEqual(coverage(streamer)["registered_by_path"]["arena"]["bytes"], 3 * 4096)
        self.assertEqual(model.outer[0].item(), 1)
        self.assertEqual(model.retained_base[0].item(), 44)
        self.assertEqual(model.blocks[0].first[0].item(), 11)
        self.assertIs(model.blocks[0].first, model.blocks[0].first_alias)
        self.assertNotIn("blocks.0.first_alias", model.state_dict())
        self.assertEqual(model.blocks[0].second[0].item(), 22)
        self.assertEqual(model.blocks[1].weight[0].item(), 33)
        streamer.close()
        self.assertEqual(streamer.remaining_shard_mappings(), 0)
        with _streaming_model(model, "blocks", torch.device("cuda"), 1):
            next_streamer = model._longcat_block_streamer
            next_streamer.prepare_host_store()
            self.assertEqual(next_streamer.host_conversion.arena_count, 0)
            self.assertEqual(coverage(next_streamer)["registered_by_path"]["arena"]["bytes"], 3 * 4096)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_mapped_binding_failure_restores_shared_buffer_bindings(self):
        model, mapped = self.mapped_fixture()
        bases = [shard.base for shard in model._longcat_shard_mappings]
        first_id = id(model.blocks[0].first)
        second_id = id(model.blocks[0].second)
        original_replace = _HostTensor.replace
        changed = []

        def fail_after_first(entry, tensor, source):
            if len(changed) == 1:
                changed.append("failed")
                raise RuntimeError("mapped publication interrupted")
            changed.append("published")
            original_replace(entry, tensor, source)

        with patch.object(_HostTensor, "replace", fail_after_first):
            streamer = BlockStreamer(model, "blocks", torch.device("cuda"), 1)
            self.addCleanup(streamer.close)
            with self.assertRaisesRegex(RuntimeError, "mapped publication interrupted"):
                streamer.prepare_host_store()
        self.assertEqual(changed, ["published", "failed", "published"])
        self.assertEqual(id(model.blocks[0].first), first_id)
        self.assertEqual(id(model.blocks[0].second), second_id)
        self.assertIs(model.blocks[0].first, model.blocks[0].first_alias)
        self.assertEqual([mapped(base) for base in bases], bases)
        self.assertFalse(self.transfers.registration_calls)

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_external_view_holds_shard_and_stops_before_next_arena(self):
        model, mapped = self.mapped_fixture()
        first, second = model._longcat_shard_mappings
        blocked_view = model.blocks[0].first.detach()
        later_pointer = model.blocks[1].weight.data_ptr()
        streamer = BlockStreamer(model, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        with self.assertRaisesRegex(HostStorePreparationError, "shard mapping retained"):
            streamer.prepare_host_store()
        self.assertEqual(model.blocks[1].weight.data_ptr(), later_pointer)
        self.assertEqual(mapped(first.base), first.base)
        self.assertEqual(mapped(second.base), second.base)
        self.assertFalse(self.transfers.registration_calls)
        del blocked_view
        self.assertIsNone(mapped(first.base))

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_shard_conversion_requires_both_physical_and_commit_headroom(self):
        from LongCat_Video.streaming_host_mappings import WindowsHostMemory

        model, mapped = self.mapped_fixture()
        bases = [shard.base for shard in model._longcat_shard_mappings]
        for available in ((32 * 1024**3, 100 * 1024**3), (100 * 1024**3, 32 * 1024**3)):
            streamer = BlockStreamer(model, "blocks", torch.device("cuda"), 1)
            try:
                with patch.object(WindowsHostMemory, "available", return_value=available):
                    with self.assertLogs("LongCat_Video.layer_streaming", "WARNING") as warnings:
                        streamer.prepare_host_store()
                self.assertEqual(len(warnings.records), 1)
                self.assertEqual(streamer.host_conversion.skipped, "fallback_conversion_headroom")
                self.assertEqual([mapped(base) for base in bases], bases)
                self.assertFalse(self.transfers.registration_calls)
            finally:
                streamer.close()

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_mapped_buffers_keep_host_sources_through_placement_and_reopen(self):
        model, _ = self.mapped_fixture()
        for block in model.blocks:
            block.forward = lambda value, block=block: value + next(block.buffers())[0]
        for generation in range(2):
            with self.subTest(generation=generation):
                with _streaming_model(model, "blocks", torch.device("cuda"), 1):
                    streamer = model._longcat_block_streamer
                    entries = [entry for group in (*streamer.host, streamer.non_block) for entry in group]
                    host_pointers = [entry.source.data_ptr() for entry in entries]
                    for entry in entries:
                        self.assertIsNot(entry.tensor, entry.source, "bound tensors must not alias host source objects")
                        self.assertEqual(entry.source.device.type, "cpu")
                    allocations_at_compute = []

                    def observe_first_block(_module, _args):
                        self.assertIn(model.blocks[0].first.data_ptr(), self.transfers.device_allocations)
                        self.assertEqual([entry.source.data_ptr() for entry in entries], host_pointers)
                        allocations_at_compute.append(model.blocks[0].first.data_ptr())

                    with ExitStack() as stack:
                        handle = model.blocks[0].register_forward_pre_hook(observe_first_block)
                        stack.callback(handle.remove)
                        self.assertEqual(model.blocks[0](torch.tensor(0)).item(), 11)
                    self.assertTrue(allocations_at_compute)
                    self.assertEqual(model.blocks[0].first.data_ptr(), streamer.host[0][0].source.data_ptr())
                    self.assertEqual(model.blocks[1](torch.tensor(0)).item(), 33)
                self.assertEqual([entry.tensor.data_ptr() for entry in entries], host_pointers)
                self.assertTrue(all(tensor.device.type == "cpu" for tensor in (*model.parameters(), *model.buffers())))

    @unittest.skipUnless(sys.platform == "win32", "requires Windows file-mapping readback")
    def test_streaming_after_eager_rebind_drops_stale_arenas(self):
        model, _ = self.mapped_fixture()
        pipeline = LongCatVideoAvatarPipeline.__new__(LongCatVideoAvatarPipeline)
        pipeline.dit = model
        with _streaming_model(model, "blocks", torch.device("cuda"), 1):
            keys = set(model._longcat_host_arenas)
            self.assertTrue(keys)
            old_arenas = [weakref.ref(arena) for arena in model._longcat_host_arenas.values()]
        with _streaming_model(model, "blocks", torch.device("cuda"), 1):
            self.assertTrue(keys <= model._longcat_host_arenas.keys())
        pipeline.dit_to("cuda")
        pipeline.dit_to("cpu")
        self.assertFalse(keys.intersection(model._longcat_host_arenas), "eager offload retained orphaned arena views")
        self.assertTrue(all(ref() is None for ref in old_arenas))
        with _streaming_model(model, "blocks", torch.device("cuda"), 1):
            self.assertFalse(keys.intersection(model._longcat_host_arenas), "eager copies orphaned the old arena views")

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

    def test_decode_device_boundary_drains_streamer_and_reuses_registered_host_store(self):
        pipeline = self.pipeline()
        self.cache_pass(pipeline)
        streamer = self.dit._longcat_block_streamer
        registrations = list(self.transfers.registration_calls)
        self.assertTrue(registrations)
        self.assertTrue(streamer.ready)
        self.assertTrue(streamer.pending)
        self.assertIn(self.dit.input_scale.data_ptr(), self.transfers.device_allocations)

        def vae_to(*args, **kwargs):
            self.assertFalse(streamer.ready)
            self.assertFalse(streamer.pending)
            self.assertNotIn(self.dit.input_scale.data_ptr(), self.transfers.device_allocations)
            self.assertEqual(self.transfers.placed_blocks(self.dit), 0)
            self.assertTrue(self.transfers.pinned_allocations)
            return pipeline.vae

        with patch.object(pipeline.vae, "to", side_effect=vae_to) as vae:
            prepare = getattr(pipeline, "_prepare_vae_decode", None)
            self.assertIsNotNone(prepare, "VAE device placement must drain the DiT window first")
            prepare("cuda")
            vae.assert_called_once_with("cuda", non_blocking=True)
        self.cache_pass(pipeline)
        self.assertIs(self.dit._longcat_block_streamer, streamer)
        self.assertEqual(self.transfers.registration_calls, registrations)
        self.assertIn(self.dit.input_scale.data_ptr(), self.transfers.device_allocations)

    def test_copy_stream_is_reused_across_generations_per_device(self):
        streams = []
        with (
            patch.object(torch.cuda, "current_device", return_value=3),
            patch.object(torch.cuda, "Stream", side_effect=lambda *, device: ImmediateStream()) as create_stream,
        ):
            for device in [torch.device("cuda"), torch.device("cuda:3")] * 5 + [torch.device("cuda:4")]:
                with _streaming_model(self.dit, "blocks", device, 2) as streamed:
                    streamer = self.dit._longcat_block_streamer
                    streams.append(streamer.copy_stream)
                    streamed(torch.ones(1, 2))
                self.assertIsNone(streamer.copy_stream)
                self.assertFalse(self.transfers.pinned_allocations)

        self.assertEqual(create_stream.call_count, 2, "only one copy stream may be created per CUDA device")
        self.assertTrue(all(stream is streams[0] for stream in streams[:10]))
        self.assertIsNot(streams[-1], streams[0])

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
            patch.object(self.transfers, "cudaHostRegister", return_value=2),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=None)),
            patch.object(torch.cuda, "cudart", return_value=object()),
            patch("LongCat_Video.layer_streaming.windows_host_memory", return_value=None),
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

    def test_registration_uses_original_storage_and_unregisters_after_barrier(self):
        tensor = self.dit.blocks[0].weight
        self.dit.blocks[0].register_buffer("view", tensor.detach().flatten()[1:])
        pointer = tensor.data_ptr()
        view_pointer = self.dit.blocks[0].view.data_ptr()
        size = tensor.untyped_storage().nbytes()
        self.transfers.external_pins[self.dit.blocks[1].weight.data_ptr()] = size
        self.enterContext(patch.object(torch.cuda.memory, "host_memory_stats", return_value={}))
        evidence = HostEvidence(torch, block_sources(self.dit))
        evidence.observe("before")
        streamer = BlockStreamer(self.dit, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        streamer.prepare_host_store()
        self.assertEqual(self.transfers.registration_calls.count((pointer, size, 0)), 1)
        self.assertNotIn(self.dit.blocks[1].weight.data_ptr(), self.transfers.pinned_allocations)
        self.assertEqual(self.dit.blocks[0].view.data_ptr(), view_pointer)
        self.assertFalse(streamer.started)
        evidence.observe("peak", streamer)
        report = coverage(streamer)
        self.assertEqual(report["total_block_bytes"], 8 * size)
        self.assertEqual(report["by_reason"]["registered"]["bytes"], 7 * size)
        self.assertEqual(report["fallback_bytes"], size)
        unregister = self.transfers.cudaHostUnregister

        def assert_barrier(address):
            torch.cuda.synchronize.assert_called_once_with(torch.device("cuda"))
            return unregister(address)

        with patch.object(self.transfers, "cudaHostUnregister", side_effect=assert_barrier):
            streamer.close()
        self.assertEqual(self.transfers.unregistration_calls.count(pointer), 1)
        self.assertTrue(self.dit.blocks[1].weight.is_pinned())
        self.assertEqual(tensor.data_ptr(), pointer)
        self.assertEqual(self.dit.blocks[0].view.data_ptr(), view_pointer)
        evidence.observe("after", streamer)
        self.assertTrue(evidence.passes(streamer.budget))

    def test_pin_readback_distinguishes_offset_view_and_rebased_storage(self):
        raw = torch.empty(16, dtype=torch.uint8)
        view = raw[4:6]
        backing = raw.untyped_storage()
        rebased = torch.empty(0, dtype=torch.uint8).set_(backing[4:6], 0, (2,), (1,))
        interior = view.data_ptr()
        self.assertEqual(interior, rebased.untyped_storage().data_ptr())
        self.assertNotEqual(view.untyped_storage().data_ptr(), interior)
        self.enterContext(patch.object(torch.cuda.memory, "host_memory_stats", return_value={}))
        evidence = HostEvidence(torch, [rebased])
        evidence.observe("before")
        streamer = BlockStreamer(self.dit, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)

        # An aligned interior is owned by the padded storage but has a distinct CUDA address.
        self.assertEqual(streamer._register(backing, 4, 4, self.transfers, arena=True), "registered")
        self.assertFalse(view.is_pinned())
        self.assertTrue(rebased.is_pinned())
        self.assertEqual(evidence.observe("peak", streamer)["confirmed_owned_bytes"], 4)
        self.assertEqual(evidence.samples["peak"]["cuda_pinned_source_bytes"], 2)
        streamer.close()
        self.assertEqual(self.transfers.unregistration_calls, [interior])
        self.assertFalse(rebased.is_pinned())
        self.transfers.external_pins[interior + 3] = 1
        self.assertFalse(evidence.observe("after", streamer)["restored_source_pin_state"])
        del self.transfers.external_pins[interior + 3]
        self.assertTrue(evidence.observe("after", streamer)["restored_source_pin_state"])

    def test_failed_registration_verification_rolls_back(self):
        with (
            patch.object(torch.Tensor, "is_pinned", return_value=False),
            _streaming_model(self.dit, "blocks", torch.device("cuda"), 1),
        ):
            streamer = self.dit._longcat_block_streamer
            streamer.prepare_host_store()
            self.assertEqual(streamer.pinned_bytes, 0)
            self.assertEqual(len(self.transfers.unregistration_calls), len(self.dit.blocks))
            self.assertEqual(streamer.host[0][0].pin_state, "fallback_pin_verification")

    def test_failed_unregister_preserves_owner_and_charge_for_retry(self):
        streamer = BlockStreamer(self.dit, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        streamer.prepare_host_store()
        original = streamer.pinned_bytes
        with patch.object(self.transfers, "cudaHostUnregister", return_value=2):
            with self.assertRaisesRegex(RuntimeError, "cudaHostUnregister failed"):
                streamer.close()
            self.assertEqual(streamer.pinned_bytes, original)
            self.assertIs(self.dit._longcat_block_streamer, streamer)
        streamer.close()
        self.assertEqual(streamer.pinned_bytes, 0)

    def overlapping_sources(self):
        page = 4096
        self.enterContext(patch("LongCat_Video.layer_streaming.PAGESIZE", page))
        for block in self.dit.blocks:
            backing = torch.empty(3 * page, dtype=torch.uint8).untyped_storage()
            start = page + (-backing.data_ptr()) % page
            weight = torch.empty(0, dtype=torch.float32).set_(backing[start : start + 16], 0, (2, 2), (2, 1))
            block.weight = nn.Parameter(weight.fill_(1))
        raw = torch.arange(5 * page, dtype=torch.int32).to(torch.uint8)
        backing = raw.untyped_storage()
        start = (-backing.data_ptr()) % page
        growing = backing[start : start + page + 16]
        small = backing[start + page + 16 : start + page + 32]
        large = torch.empty(0, dtype=torch.int8).set_(growing, 1, (page // 2,), (2,))
        weight = torch.empty(0, dtype=torch.float32).set_(small, 0, (2, 2), (2, 1))
        self.dit.blocks[0].register_buffer("packed_int8", large)
        self.dit.blocks[1].weight = nn.Parameter(weight)
        self.dit.blocks[3].register_buffer("packed_alias", large[1:5])
        return page, large, self.dit.blocks[1].weight, self.dit.blocks[3].packed_alias

    def test_shared_boundary_pages_use_persistent_disjoint_arenas(self):
        page, *tensors = self.overlapping_sources()
        self.enterContext(patch.object(torch.cuda.memory, "host_memory_stats", return_value={}))
        before = [tensor.clone() for tensor in tensors]
        original = [tensor.data_ptr() for tensor in tensors]
        layout = [(tensor.dtype, tensor.shape, tensor.stride(), tensor.storage_offset()) for tensor in tensors]
        first_pointers = None
        for generation in range(2):
            with _streaming_model(self.dit, "blocks", torch.device("cuda"), 1):
                streamer = self.dit._longcat_block_streamer
                streamer.prepare_host_layout()
                evidence = HostEvidence(torch, streamer_sources(streamer))
                evidence.observe("before")
                streamer.prepare_host_store()
                pointers = [tensor.data_ptr() for tensor in tensors]
                self.assertNotEqual(pointers, original)
                if first_pointers is None:
                    first_pointers = pointers
                self.assertEqual(pointers, first_pointers)
                self.assertEqual(tensors[0].untyped_storage().data_ptr(), tensors[2].untyped_storage().data_ptr())
                self.assertEqual(
                    [(tensor.dtype, tensor.shape, tensor.stride(), tensor.storage_offset()) for tensor in tensors],
                    layout,
                )
                self.assertTrue(all(torch.equal(tensor, old) for tensor, old in zip(tensors, before, strict=True)))
                self.assertTrue(all(tensor.is_pinned() for tensor in tensors))
                self.assertEqual(streamer.host_conversion.largest_arena_bytes, 4 * page if generation == 0 else 0)
                arena_regs = [reg for reg in streamer.registrations.values() if reg.arena]
                self.assertEqual(sorted(reg.size for reg in arena_regs), [page, 2 * page])
                self.assertEqual(coverage(streamer)["registered_by_path"]["arena"], {"bytes": page + 32, "ranges": 2})
                for reg in arena_regs:
                    self.assertEqual(reg.pointer % page, 0)
                    self.assertGreater(reg.pointer, reg.storage.data_ptr())
                    self.assertLess(reg.pointer + reg.size, reg.storage.data_ptr() + reg.storage.nbytes())
                spans = sorted((reg.page_start, reg.page_end) for reg in streamer.registrations.values())
                self.assertTrue(all(end <= start for (_, end), (start, _) in zip(spans, spans[1:], strict=False)))
                evidence.observe("peak", streamer)
            self.assertEqual(streamer.pinned_bytes, 0)
            self.assertFalse(any(tensor.is_pinned() for tensor in tensors))
            self.assertEqual([tensor.data_ptr() for tensor in tensors], first_pointers)
            evidence.observe("after", streamer)
            self.assertTrue(evidence.passes(streamer.budget))
            self.assertTrue(evidence.same_source_ranges(block_sources(self.dit)))

    def test_arena_rebind_failure_restores_entire_block_transaction(self):
        _, large, weight, alias = self.overlapping_sources()
        pointers = [tensor.data_ptr() for tensor in (large, weight, alias)]
        original_rebind = _HostTensor.rebind

        def fail_on_alias(entry, view):
            if entry.tensor is alias:
                self.assertNotEqual(large.data_ptr(), pointers[0], "the first alias was already rebound")
                raise RuntimeError("test rebind failure")
            original_rebind(entry, view)

        streamer = BlockStreamer(self.dit, "blocks", torch.device("cuda"), 1)
        try:
            with patch.object(_HostTensor, "rebind", fail_on_alias):
                with self.assertRaisesRegex(RuntimeError, "test rebind failure"):
                    streamer.prepare_host_store()
            self.assertEqual([tensor.data_ptr() for tensor in (large, weight, alias)], pointers)
        finally:
            streamer.close()
        self.assertFalse(self.transfers.registration_calls)
        self.assertFalse(self.dit._longcat_host_arenas)

    def test_failed_arena_registration_keeps_both_switchable_loras_pageable(self):
        page, large, _, alias = self.overlapping_sources()
        add_switchable_loras(self.dit, [(0, "linear", self.dit.blocks[0])])
        raw = torch.empty(3 * page, dtype=torch.uint8).untyped_storage()
        start = page + (-raw.data_ptr()) % page
        lora_weights = []
        for index, network in enumerate(self.dit.lora_dict.values()):
            lora = network.loras[0]
            isolated = torch.empty(3 * page, dtype=torch.uint8).untyped_storage()
            aligned = page + (-isolated.data_ptr()) % page
            up = torch.empty(0, dtype=torch.float32).set_(isolated[aligned : aligned + 32], 0, (2, 4), (4, 1))
            lora.lora_up.weight = nn.Parameter(up.fill_(1))
            offset = start + 32 * index
            weight = torch.empty(0, dtype=torch.float32).set_(raw[offset : offset + 32], 0, (4, 2), (2, 1))
            parameter = nn.Parameter(weight.fill_(index + 1))
            lora.lora_down.weight = parameter
            lora_weights.append(parameter)
        original_register = self.transfers.cudaHostRegister

        def refuse_block_arena(pointer, size, flags):
            return 2 if size == 4 * page else original_register(pointer, size, flags)

        original_pointers = [weight.data_ptr() for weight in lora_weights]
        with (
            patch.object(self.transfers, "cudaHostRegister", side_effect=refuse_block_arena),
            _streaming_model(self.dit, "blocks", torch.device("cuda"), 1),
        ):
            streamer = self.dit._longcat_block_streamer
            streamer.prepare_host_store()
            lora_pointers = [weight.data_ptr() for weight in lora_weights]
            self.assertNotEqual(lora_pointers, original_pointers)
            self.assertFalse(any(weight.is_pinned() for weight in (*lora_weights, large, alias)))
            self.assertEqual(coverage(streamer)["by_reason"]["fallback_registration_cuda_2"]["bytes"], page + 80)
        self.assertEqual([weight.data_ptr() for weight in lora_weights], lora_pointers)

    def test_retained_backing_stops_before_the_next_arena_allocation(self):
        page, large, weight, _ = self.overlapping_sources()
        old = weakref.ref(large.untyped_storage())
        original_second_pointer = weight.data_ptr()
        before = 128 * 1024 * 1024
        private = before
        original_pack = BlockStreamer._pack_arena

        def retain_first_allocation(streamer, sources, size, sample):
            nonlocal private
            regions = original_pack(streamer, sources, size, sample)
            self.assertIsNone(old(), "committed storage references must be dropped before the next block")
            private = before + 64 * 1024 * 1024 + 2 * page
            return regions

        streamer = BlockStreamer(self.dit, "blocks", torch.device("cuda"), 1)
        self.addCleanup(streamer.close)
        with (
            patch("psutil.Process") as process,
            patch.object(BlockStreamer, "_pack_arena", autospec=True, side_effect=retain_first_allocation) as pack,
        ):
            process.return_value.memory_info.side_effect = lambda: SimpleNamespace(rss=4 * before, private=private)
            with self.assertRaisesRegex(HostStorePreparationError, "insufficient private-commit room"):
                streamer.prepare_host_store()
            metrics = streamer.host_conversion
            self.assertEqual(metrics.private_before_bytes, before)
            self.assertEqual(metrics.private_peak_bytes, private)
            self.assertEqual(metrics.rss_peak_bytes, 4 * before)
            self.assertEqual(metrics.largest_arena_bytes, 4 * page)
            self.assertTrue(metrics.within_bound)
            self.assertEqual(metrics.arena_count, 1)
            pack.assert_called_once()
            self.assertEqual(weight.data_ptr(), original_second_pointer)
        self.assertFalse(self.transfers.registration_calls)

    def test_page_budget_can_refuse_an_otherwise_eligible_range(self):
        with (
            patch("LongCat_Video.layer_streaming.PAGESIZE", 4096),
            patch("LongCat_Video.layer_streaming._pin_budget", return_value=4095),
            _streaming_model(self.dit, "blocks", torch.device("cuda"), 1),
        ):
            streamer = self.dit._longcat_block_streamer
            streamer.prepare_host_store()
            self.assertFalse(self.transfers.registration_calls)
            self.assertEqual(streamer.host[0][0].pin_state, "fallback_budget")

    def test_shared_storage_stays_registered_until_the_final_streamer_closes(self):
        second_model = ToyDiT()
        first = self.dit.blocks[0].weight
        second_model.blocks[0].weight = nn.Parameter(first.detach())
        device = torch.device("cuda")
        pointer, size = first.data_ptr(), first.untyped_storage().nbytes()
        with _streaming_model(second_model, "blocks", device, 1):
            with _streaming_model(self.dit, "blocks", device, 1):
                self.dit._longcat_block_streamer.prepare_host_store()
                second_model._longcat_block_streamer.prepare_host_store()
                self.assertEqual(self.transfers.registration_calls.count((pointer, size, 0)), 1)
            self.assertTrue(first.is_pinned())
            self.assertNotIn(pointer, self.transfers.unregistration_calls)
        self.assertFalse(first.is_pinned())
        self.assertEqual(self.transfers.unregistration_calls.count(pointer), 1)

    def test_repeated_host_preparation_and_close_keep_original_storage(self):
        tensor = self.dit.blocks[0].weight
        pointer, size = tensor.data_ptr(), tensor.untyped_storage().nbytes()
        for _ in range(2):
            with _streaming_model(self.dit, "blocks", torch.device("cuda"), 1):
                streamer = self.dit._longcat_block_streamer
                streamer.prepare_host_store()
                streamer.prepare_host_store()
                self.assertEqual(tensor.data_ptr(), pointer)
            self.assertFalse(tensor.is_pinned())
            self.assertEqual(tensor.data_ptr(), pointer)
        self.assertEqual(self.transfers.registration_calls.count((pointer, size, 0)), 2)
        self.assertEqual(self.transfers.unregistration_calls.count(pointer), 2)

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
