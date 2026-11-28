import ast
import threading
import unittest
from pathlib import Path

from LongCat_Video.memory_lifecycle import (
    ConcurrentSelfManagedRuntimeError,
    HostMemoryBridge,
    HostMemoryCompatibilityError,
    LifecycleState,
    MemoryOwnership,
    attach_self_managed_lifecycle,
    estimate_longcat_memory,
    open_runtime_lease,
)
from LongCat_Video.performance_contract import build_runtime_plan


class FakeTensor:
    def __init__(self, elements, element_size=2):
        self._elements = elements
        self._element_size = element_size

    def numel(self):
        return self._elements

    def element_size(self):
        return self._element_size


class FakeModule:
    def __init__(self, *, parameters=(), buffers=()):
        self._parameters = list(parameters)
        self._buffers = list(buffers)
        self.lora_runtime_offload = "unset"
        self.lora_dict = {}

    def parameters(self, recurse=True):
        return iter(self._parameters)

    def buffers(self, recurse=True):
        return iter(self._buffers)


class FakePipeline:
    def __init__(self, *, fail_dit_to=None, fail_vae_to=None):
        shared = FakeTensor(10)
        self.dit = FakeModule(parameters=(shared, shared, FakeTensor(20)))
        self.dit.lora_dict = {"distill": FakeModule(parameters=(FakeTensor(4),))}
        self.vae = FakeModule(parameters=(FakeTensor(5),), buffers=(FakeTensor(3, 4),))
        self.text_encoder = FakeModule(parameters=(FakeTensor(1000),))
        self.audio_encoder = FakeModule(parameters=(FakeTensor(2000),))
        self.streaming_prefetch_count = None
        self.vae_offload_device = "cpu"
        self.calls = []
        self.fail_dit_to = fail_dit_to
        self.fail_vae_to = fail_vae_to

    def dit_to(self, device):
        self.calls.append(("dit_to", str(device)))
        if str(device) == self.fail_dit_to:
            raise RuntimeError(f"dit {device} failed")

    def vae_to(self, device):
        self.calls.append(("vae_to", str(device)))
        if str(device) == self.fail_vae_to:
            raise RuntimeError(f"vae {device} failed")


class FakeHost:
    def __init__(self, *, reserve=256, fail_free=False):
        self.reserve = reserve
        self.fail_free = fail_free
        self.calls = []
        self.free_bytes = 100

    def get_free_memory(self, device):
        self.calls.append(("get_free_memory", str(device)))
        value = self.free_bytes
        self.free_bytes += 50
        return value

    def minimum_inference_memory(self):
        self.calls.append(("minimum_inference_memory",))
        return self.reserve

    def free_memory(self, required_bytes, device):
        self.calls.append(("free_memory", required_bytes, str(device)))
        if self.fail_free:
            raise RuntimeError("host pressure failed")
        return [object(), object()]

    def soft_empty_cache(self):
        self.calls.append(("soft_empty_cache",))

    def bridge(self):
        return HostMemoryBridge.from_model_management(self)


class MemoryLifecycleBoundaryTests(unittest.TestCase):
    def test_estimate_is_unique_and_excludes_external_text_and_audio(self):
        estimate = estimate_longcat_memory(FakePipeline())

        self.assertEqual(estimate.dit_bytes, 60)
        self.assertEqual(estimate.lora_bytes, 8)
        self.assertEqual(estimate.vae_bytes, 22)
        self.assertEqual(estimate.total_owned_bytes, 90)
        self.assertEqual(estimate.excluded_components, ("audio_encoder", "text_encoder"))

    def test_host_bridge_requires_current_non_private_capabilities(self):
        incomplete = type("IncompleteHost", (), {"free_memory": lambda *_: []})()

        with self.assertRaisesRegex(HostMemoryCompatibilityError, "get_free_memory"):
            HostMemoryBridge.from_model_management(incomplete)

    def test_eager_lease_requests_host_pressure_and_cleans_exactly_once(self):
        model = FakePipeline()
        host = FakeHost()
        plan = build_runtime_plan("cuda:0", 0, "cpu")
        lease = open_runtime_lease(model, plan, bridge=host.bridge())

        with lease as active:
            self.assertIs(active, lease)
            self.assertEqual(active.snapshot.state, LifecycleState.ACTIVE_EAGER)
            self.assertEqual(active.snapshot.ownership, MemoryOwnership.SELF_MANAGED)
            self.assertEqual(active.snapshot.required_bytes, 90 + host.reserve)
            self.assertEqual(active.snapshot.host_models_unloaded, 2)

        self.assertEqual(lease.snapshot.state, LifecycleState.IDLE)
        self.assertEqual(lease.snapshot.cleanup_count, 1)
        self.assertEqual(
            model.calls,
            [("vae_to", "cuda:0"), ("dit_to", "cuda:0"), ("dit_to", "cpu"), ("vae_to", "cpu")],
        )
        self.assertEqual([call[0] for call in host.calls].count("free_memory"), 1)
        self.assertEqual([call[0] for call in host.calls].count("soft_empty_cache"), 1)

        lease.close()
        self.assertEqual(lease.snapshot.cleanup_count, 1)
        self.assertEqual([call[0] for call in host.calls].count("soft_empty_cache"), 1)
        with self.assertRaisesRegex(RuntimeError, "cannot be reused"):
            lease.__enter__()

    def test_streaming_lease_preserves_custom_streaming_ownership(self):
        model = FakePipeline()
        host = FakeHost()
        plan = build_runtime_plan("cuda:0", 3, "cpu")

        with open_runtime_lease(model, plan, bridge=host.bridge()) as lease:
            self.assertEqual(lease.snapshot.state, LifecycleState.ACTIVE_STREAMING)
            self.assertEqual(model.streaming_prefetch_count, 3)
            self.assertTrue(model.dit.lora_runtime_offload)

        self.assertEqual(model.calls, [("vae_to", "cuda:0"), ("vae_to", "cpu")])
        self.assertTrue(model.dit.lora_runtime_offload)
        free_call = next(call for call in host.calls if call[0] == "free_memory")
        self.assertEqual(free_call[1], 90 + host.reserve)

    def test_streaming_lease_passes_bounded_estimate_before_any_placement(self):
        model = FakePipeline()
        non_block = FakeTensor(3)
        block_tensors = [FakeTensor(elements) for elements in (4, 8, 16, 24)]
        model.dit = FakeModule(parameters=(non_block, *block_tensors))
        model.dit.blocks = [FakeModule(parameters=(tensor,)) for tensor in block_tensors]
        host = FakeHost()

        def check_placement(device):
            if device == "cuda:0":
                self.assertIn(("free_memory", 124 + host.reserve, "cuda:0"), host.calls)

        model.vae_to = check_placement
        plan = build_runtime_plan("cuda:0", 1, "cpu")
        self.assertEqual(estimate_longcat_memory(model).total_owned_bytes, 132)
        with open_runtime_lease(model, plan, bridge=host.bridge()) as lease:
            self.assertEqual(lease.snapshot.required_bytes, 124 + host.reserve)

    def test_cuda_vae_residency_policy_survives_eager_cleanup(self):
        model = FakePipeline()
        plan = build_runtime_plan("cuda:2", 0, "cuda")

        with open_runtime_lease(model, plan, bridge=FakeHost().bridge()):
            pass

        self.assertEqual(model.calls[-2:], [("dit_to", "cpu"), ("vae_to", "cuda:2")])

    def test_generation_failure_cleans_and_next_queue_run_recovers(self):
        model = FakePipeline()
        host = FakeHost()
        plan = build_runtime_plan("cuda:0", 0)
        lease = open_runtime_lease(model, plan, bridge=host.bridge())

        with self.assertRaisesRegex(RuntimeError, "generation stopped"):
            with lease:
                raise RuntimeError("generation stopped")

        self.assertEqual(lease.snapshot.state, LifecycleState.FAILED)
        self.assertEqual(lease.snapshot.last_failure_type, "RuntimeError")
        self.assertEqual(lease.snapshot.cleanup_count, 1)

        with open_runtime_lease(model, plan, bridge=host.bridge()) as retry:
            self.assertEqual(retry.snapshot.state, LifecycleState.ACTIVE_EAGER)
        self.assertEqual(retry.snapshot.state, LifecycleState.IDLE)

    def test_partial_placement_failure_still_cleans_and_releases_global_lease(self):
        failed_model = FakePipeline(fail_dit_to="cuda:0")
        second_model = FakePipeline()
        plan = build_runtime_plan("cuda:0", 0)

        with self.assertRaisesRegex(RuntimeError, "dit cuda:0 failed"):
            with open_runtime_lease(failed_model, plan, bridge=FakeHost().bridge()):
                self.fail("placement failure must occur before the body")

        lifecycle = attach_self_managed_lifecycle(failed_model)
        self.assertEqual(lifecycle.snapshot.state, LifecycleState.FAILED)
        self.assertEqual(lifecycle.snapshot.cleanup_count, 1)
        self.assertIn(("vae_to", "cpu"), failed_model.calls)

        with open_runtime_lease(second_model, plan, bridge=FakeHost().bridge()) as lease:
            self.assertEqual(lease.snapshot.state, LifecycleState.ACTIVE_EAGER)

    def test_host_pressure_failure_does_not_move_model_or_strand_lease(self):
        failed_model = FakePipeline()
        second_model = FakePipeline()
        plan = build_runtime_plan("cuda:0", 0)

        with self.assertRaisesRegex(RuntimeError, "host pressure failed"):
            with open_runtime_lease(failed_model, plan, bridge=FakeHost(fail_free=True).bridge()):
                self.fail("host pressure failure must occur before the body")

        self.assertEqual(failed_model.calls, [])
        self.assertEqual(attach_self_managed_lifecycle(failed_model).snapshot.state, LifecycleState.FAILED)
        with open_runtime_lease(second_model, plan, bridge=FakeHost().bridge()):
            pass

    def test_interruption_is_recorded_and_cleanup_runs(self):
        model = FakePipeline()
        plan = build_runtime_plan("cuda:0", 1)
        lease = open_runtime_lease(model, plan, bridge=FakeHost().bridge())

        with self.assertRaises(KeyboardInterrupt):
            with lease:
                raise KeyboardInterrupt()

        self.assertEqual(lease.snapshot.state, LifecycleState.FAILED)
        self.assertEqual(lease.snapshot.last_failure_type, "KeyboardInterrupt")
        self.assertEqual(lease.snapshot.cleanup_count, 1)

    def test_cleanup_failure_does_not_mask_primary_failure_and_releases_lease(self):
        model = FakePipeline(fail_vae_to="cpu")
        second = FakePipeline()
        plan = build_runtime_plan("cuda:0", 1)
        lease = open_runtime_lease(model, plan, bridge=FakeHost().bridge())

        with self.assertRaisesRegex(ValueError, "primary failure"):
            with lease:
                raise ValueError("primary failure")

        self.assertEqual(lease.snapshot.state, LifecycleState.FAILED)
        self.assertEqual(lease.snapshot.last_failure_type, "ValueError")
        self.assertEqual(lease.snapshot.cleanup_failure_type, "RuntimeError")
        with open_runtime_lease(second, plan, bridge=FakeHost().bridge()):
            pass

    def test_cleanup_failure_without_primary_is_raised(self):
        model = FakePipeline(fail_vae_to="cpu")
        plan = build_runtime_plan("cuda:0", 1)
        lease = open_runtime_lease(model, plan, bridge=FakeHost().bridge())

        with self.assertRaisesRegex(RuntimeError, "vae cpu failed"):
            with lease:
                pass

        self.assertEqual(lease.snapshot.state, LifecycleState.FAILED)
        self.assertEqual(lease.snapshot.cleanup_count, 1)

    def test_second_model_and_reentrant_use_fail_before_callbacks_or_moves(self):
        first = FakePipeline()
        second = FakePipeline()
        first_host = FakeHost()
        second_host = FakeHost()
        plan = build_runtime_plan("cuda:0", 1)
        first_lease = open_runtime_lease(first, plan, bridge=first_host.bridge())
        second_lease = open_runtime_lease(second, plan, bridge=second_host.bridge())

        first_lease.__enter__()
        try:
            with self.assertRaisesRegex(ConcurrentSelfManagedRuntimeError, "already active"):
                second_lease.__enter__()
            self.assertEqual(second.calls, [])
            self.assertEqual(second_host.calls, [])

            with self.assertRaisesRegex(ConcurrentSelfManagedRuntimeError, "already active"):
                open_runtime_lease(first, plan, bridge=FakeHost().bridge()).__enter__()
        finally:
            first_lease.close()

        with second_lease:
            pass

    def test_cross_thread_second_model_pressure_is_rejected_before_placement(self):
        active = threading.Event()
        release = threading.Event()
        errors = []
        plan = build_runtime_plan("cuda:0", 1)

        def hold_first_lease():
            try:
                with open_runtime_lease(FakePipeline(), plan, bridge=FakeHost().bridge()):
                    active.set()
                    if not release.wait(timeout=5):
                        raise TimeoutError("test release signal timed out")
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=hold_first_lease, daemon=True)
        worker.start()
        self.assertTrue(active.wait(timeout=5))
        second = FakePipeline()
        second_host = FakeHost()
        try:
            with self.assertRaisesRegex(ConcurrentSelfManagedRuntimeError, "already active"):
                open_runtime_lease(second, plan, bridge=second_host.bridge()).__enter__()
            self.assertEqual(second.calls, [])
            self.assertEqual(second_host.calls, [])
        finally:
            release.set()
            worker.join(timeout=5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])

    def test_attach_is_idempotent_and_does_not_publish_host_ownership(self):
        model = FakePipeline()
        first = attach_self_managed_lifecycle(model)
        second = attach_self_managed_lifecycle(model)

        self.assertIs(first, second)
        self.assertEqual(first.snapshot.ownership, MemoryOwnership.SELF_MANAGED)
        self.assertFalse(hasattr(model, "model_patcher"))
        self.assertFalse(hasattr(model, "dynamic_pins"))

    def test_source_contract_removes_false_host_ownership_and_private_api(self):
        node_utils = Path("node_utils.py").read_text(encoding="utf-8")
        streaming = Path("LongCat_Video/layer_streaming.py").read_text(encoding="utf-8")
        node = Path("LongCat_Video_node.py").read_text(encoding="utf-8")
        lifecycle = Path("LongCat_Video/memory_lifecycle.py").read_text(encoding="utf-8")

        self.assertNotIn("torch._C", streaming)
        self.assertNotIn("unpatch_model", node_utils)
        self.assertNotIn("current_loaded_models", lifecycle)
        self.assertNotIn("ModelPatcher", lifecycle)
        self.assertIn("attach_self_managed_lifecycle(model)", node)
        self.assertIn("runtime_lease = open_runtime_lease(", node)

    def test_aggregate_pipeline_is_not_a_module_adapter_candidate(self):
        pipeline_source = Path("LongCat_Video/longcat_video/pipeline_longcat_video_avatar.py").read_text(
            encoding="utf-8"
        )
        pipeline_tree = ast.parse(pipeline_source)
        pipeline_class = next(
            node
            for node in pipeline_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "LongCatVideoAvatarPipeline"
        )

        self.assertEqual(pipeline_class.bases, [])
        self.assertNotIn("def modules(", pipeline_source)
        self.assertNotIn("def state_dict(", pipeline_source)
        self.assertIn("def dit_to(", pipeline_source)
        self.assertIn("def vae_to(", pipeline_source)


if __name__ == "__main__":
    unittest.main()
