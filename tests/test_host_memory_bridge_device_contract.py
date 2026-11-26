"""Contract tests for the device argument that the host memory bridge hands to ComfyUI Core.

ComfyUI Core's ``free_memory`` selects the resident models to unload with ``shift_model.device == device``, and
``shift_model.device`` is a ``torch.device``. A ``str`` such as ``"cuda:0"`` compares unequal to a ``torch.device``,
so passing the runtime plan's string made the bridge unload nothing while ``get_free_memory(str)`` kept working and
the pressure snapshot looked valid. The older fakes accept any device value, which is why nothing caught it.

These tests use a strict stand-in for ``torch.device`` and a strict Core fake that selects models the way Core does,
so they need no torch, no CUDA and no ComfyUI. A torch-guarded group checks, in an interpreter that has torch, that
the stand-in agrees with real ``torch.device`` and that the fix works with real device equality.
"""

from __future__ import annotations

import ast
import contextlib
import sys
import types
import unittest
from pathlib import Path

from LongCat_Video import memory_lifecycle
from LongCat_Video.memory_lifecycle import HostMemoryBridge, LifecycleState, open_runtime_lease
from LongCat_Video.performance_contract import build_runtime_plan, normalize_device_name
from tests.test_memory_lifecycle_boundary import FakePipeline

try:
    import torch
except ImportError:  # the repository venv has no torch; the comfyui environment does
    torch = None

# Resolved from the imported package, so the paths do not depend on where this file lives.
ROOT = Path(memory_lifecycle.__file__).resolve().parents[1]

OWNED_BYTES = 300
RESERVE_BYTES = 64


class StrictDevice:
    """A stand-in for ``torch.device``: equal only to another device with the same type and index, never to a str."""

    def __init__(self, spec, index=None):
        if index is None and ":" in str(spec):
            spec, _, raw_index = str(spec).partition(":")
            index = int(raw_index)
        self.type = str(spec)
        self.index = index

    def __eq__(self, other):
        return isinstance(other, StrictDevice) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self):
        return hash((self.type, self.index))

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"

    __repr__ = __str__


class ResidentModel:
    def __init__(self, device, size):
        self.device = device
        self.size = size
        self.unloaded = False


class StrictCoreModelManagement:
    """The part of Core ``model_management`` the bridge uses, with Core's selection rule for ``free_memory``."""

    def __init__(self, resident, *, total=1000, reserve=RESERVE_BYTES):
        self.current_loaded_models = list(resident)
        self.total = total
        self.reserve = reserve
        self.calls = []

    def _free(self):
        return self.total - sum(model.size for model in self.current_loaded_models)

    def minimum_inference_memory(self):
        self.calls.append(("minimum_inference_memory", None))
        return self.reserve

    def get_free_memory(self, device=None):
        self.calls.append(("get_free_memory", device))
        return self._free()

    def free_memory(self, memory_required, device, keep_loaded=()):
        self.calls.append(("free_memory", device))
        unloaded = []
        for model in reversed(list(self.current_loaded_models)):
            # Core's rule: `device is None or shift_model.device == device`.
            if (device is None or model.device == device) and model not in keep_loaded:
                if memory_required - self._free() > 0:
                    self.current_loaded_models.remove(model)
                    model.unloaded = True
                    unloaded.append(model)
        return unloaded

    def soft_empty_cache(self):
        self.calls.append(("soft_empty_cache", None))

    def devices_seen(self, name):
        return [device for call_name, device in self.calls if call_name == name]


@contextlib.contextmanager
def injected_host(core, *, device_type=StrictDevice):
    """Make ``import comfy.model_management`` and ``import torch`` resolve to fakes, as in a ComfyUI process."""
    comfy = types.ModuleType("comfy")
    comfy.model_management = core
    modules = {"comfy": comfy, "comfy.model_management": core}
    if device_type is not None:
        fake_torch = types.ModuleType("torch")
        fake_torch.device = device_type
        modules["torch"] = fake_torch
    # Restore only the injected names. ``mock.patch.dict(sys.modules, ...)`` would clear and refill the whole table,
    # dropping every module imported inside the block and leaving duplicate module objects for later tests.
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _core_with_one_resident_model(device=None, *, size=800):
    resident = ResidentModel(device or StrictDevice("cuda", 0), size)
    return StrictCoreModelManagement([resident]), resident


class DefectReproductionTests(unittest.TestCase):
    def test_strict_core_selects_nothing_for_a_str_device(self):
        # Control: the fake behaves like Core, which compares devices and not strings.
        core, resident = _core_with_one_resident_model()

        unloaded = core.free_memory(OWNED_BYTES + RESERVE_BYTES, "cuda:0")

        self.assertEqual(unloaded, [])
        self.assertFalse(resident.unloaded)
        self.assertEqual(core.free_memory(OWNED_BYTES + RESERVE_BYTES, StrictDevice("cuda:0")), [resident])

    def test_the_current_host_path_unloads_the_resident_model(self):
        # Reproduce on the base: the bridge handed the plan's str to Core, so this saw 0 unloaded models.
        core, resident = _core_with_one_resident_model()

        with injected_host(core):
            snapshot = HostMemoryBridge.from_current_host().prepare(OWNED_BYTES, "cuda:0")

        self.assertEqual(snapshot.host_models_unloaded, 1)
        self.assertTrue(resident.unloaded)
        self.assertEqual((snapshot.free_bytes_before, snapshot.free_bytes_after), (200, 1000))


class FixPinTests(unittest.TestCase):
    def _prepare(self, core, device="cuda:0", owned=OWNED_BYTES):
        with injected_host(core):
            return HostMemoryBridge.from_current_host().prepare(owned, device)

    def test_every_core_call_receives_the_same_strict_device_built_once(self):
        core, _ = _core_with_one_resident_model()

        self._prepare(core)

        devices = core.devices_seen("get_free_memory") + core.devices_seen("free_memory")
        self.assertEqual(len(core.devices_seen("get_free_memory")), 2)
        self.assertEqual(len(core.devices_seen("free_memory")), 1)
        self.assertTrue(all(isinstance(device, StrictDevice) for device in devices))
        self.assertEqual(len({id(device) for device in devices}), 1, "the device must be built once, not per call")
        self.assertEqual(devices[0], StrictDevice("cuda", 0))

    def test_required_bytes_stay_owned_plus_reserve(self):
        core, _ = _core_with_one_resident_model()

        snapshot = self._prepare(core)

        self.assertEqual(snapshot.required_bytes, OWNED_BYTES + RESERVE_BYTES)

    def test_a_model_on_another_device_is_left_loaded(self):
        other = ResidentModel(StrictDevice("cuda", 1), 50)
        target = ResidentModel(StrictDevice("cuda", 0), 800)
        core = StrictCoreModelManagement([other, target])

        snapshot = self._prepare(core)

        self.assertEqual(snapshot.host_models_unloaded, 1)
        self.assertTrue(target.unloaded)
        self.assertFalse(other.unloaded)

    def test_a_device_object_and_none_pass_through_unchanged(self):
        core, _ = _core_with_one_resident_model()
        already_a_device = StrictDevice("cuda", 0)
        bridge = HostMemoryBridge.from_model_management(core, device_factory=_fail_if_called)

        bridge.prepare(OWNED_BYTES, already_a_device)
        bridge.prepare(OWNED_BYTES, None)

        seen = core.devices_seen("free_memory")
        self.assertIs(seen[0], already_a_device)
        self.assertIsNone(seen[1])

    def test_a_str_that_the_factory_rejects_fails_before_any_core_call(self):
        core, _ = _core_with_one_resident_model()

        def reject(spec):
            raise RuntimeError(f"bad device {spec}")

        bridge = HostMemoryBridge.from_model_management(core, device_factory=reject)

        with self.assertRaisesRegex(RuntimeError, "bad device"):
            bridge.prepare(OWNED_BYTES, "cuda:0")
        self.assertEqual(core.calls, [])

    def test_the_default_bridge_from_a_module_keeps_passing_the_plan_string(self):
        # Compatibility pin: the pass-through default is what keeps the older fakes and tests valid.
        core, _ = _core_with_one_resident_model()

        HostMemoryBridge.from_model_management(core).prepare(OWNED_BYTES, "cuda:0")

        self.assertEqual(core.devices_seen("free_memory"), ["cuda:0"])

    def test_plan_string_round_trip_equals_the_device_core_holds(self):
        for held in (StrictDevice("cuda", 0), StrictDevice("cuda", 1), StrictDevice("cuda")):
            with self.subTest(device=str(held)):
                plan_string = normalize_device_name(held)

                self.assertIsInstance(plan_string, str)
                self.assertEqual(StrictDevice(plan_string), held)


def _fail_if_called(spec):
    raise AssertionError("a device object must not be rebuilt by the factory")


class LeaseIntegrationTests(unittest.TestCase):
    def _lease_run(self, bridge_factory):
        core, resident = _core_with_one_resident_model(size=900)
        model = FakePipeline()
        plan = build_runtime_plan("cuda:0", 0, "cpu")
        self.assertIsInstance(plan.device, str)
        with injected_host(core):
            lease = open_runtime_lease(model, plan, bridge=bridge_factory(core))
            with lease as active:
                during = active.snapshot
        return core, resident, plan, lease, during

    def test_lease_unloads_the_resident_model_and_the_plan_device_stays_a_str(self):
        core, resident, plan, lease, during = self._lease_run(
            lambda core: HostMemoryBridge.from_model_management(core, device_factory=StrictDevice)
        )

        self.assertEqual(during.state, LifecycleState.ACTIVE_EAGER)
        self.assertEqual(during.host_models_unloaded, 1)
        self.assertEqual(during.required_bytes, 90 + RESERVE_BYTES)
        self.assertTrue(resident.unloaded)
        self.assertIsInstance(plan.device, str)
        self.assertEqual((lease.snapshot.state, lease.snapshot.cleanup_count), (LifecycleState.IDLE, 1))

    def test_lease_opened_without_a_bridge_uses_the_current_host_conversion(self):
        core, resident, plan, lease, during = self._lease_run(lambda core: None)

        self.assertEqual(during.host_models_unloaded, 1)
        self.assertTrue(resident.unloaded)
        self.assertEqual(lease.snapshot.state, LifecycleState.IDLE)


class GuardAndSweepTests(unittest.TestCase):
    def _function(self, tree, name):
        return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)

    def test_from_current_host_passes_torch_device_as_the_factory(self):
        tree = ast.parse((ROOT / "LongCat_Video" / "memory_lifecycle.py").read_text(encoding="utf-8"))
        function = self._function(tree, "from_current_host")

        factories = [
            keyword.value
            for call in ast.walk(function)
            if isinstance(call, ast.Call)
            for keyword in call.keywords
            if keyword.arg == "device_factory"
        ]

        self.assertEqual(len(factories), 1)
        self.assertEqual(ast.unparse(factories[0]), "torch.device")

    def test_the_conversion_carries_the_guard_comment(self):
        lines = (ROOT / "LongCat_Video" / "memory_lifecycle.py").read_text(encoding="utf-8").splitlines()
        site = next((index for index, line in enumerate(lines) if "isinstance(device, str)" in line), None)
        self.assertIsNotNone(site, "prepare must convert a str device before it calls Core")
        block = []
        index = site - 1
        while index >= 0 and lines[index].lstrip().startswith("#"):
            block.insert(0, lines[index].lstrip("# ").rstrip())
            index -= 1
        comment = " ".join(block)

        self.assertIn("CRITICAL", comment)
        self.assertIn("torch.device", comment)
        self.assertIn("silently", comment)
        self.assertIn("RuntimePlan.device", comment)
        # R4: the comment must name the tempting wrong changes, so a maintainer sees what not to do.
        self.assertIn("per call", comment)
        self.assertIn("inside RuntimePlan", comment)

    def test_only_two_product_modules_import_core_model_management(self):
        # The same scope as the recorded sweep: every tracked module except the tests and the vendored upstream tree.
        product = sorted(
            [*ROOT.glob("*.py"), *(ROOT / "LongCat_Video").glob("*.py"), *(ROOT / "scripts").glob("*.py")],
            key=lambda path: path.as_posix(),
        )
        importers = {}
        for path in product:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [f"{node.module or ''}.{alias.name}" for alias in node.names]
                if any("model_management" in name for name in names):
                    importers[path.name] = tree

        self.assertEqual(sorted(importers), ["memory_lifecycle.py", "node_utils.py"])
        used = {
            node.attr
            for node in ast.walk(importers["node_utils.py"])
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "mm"
        }
        # None of these takes a device argument. A new Core call that does must be added deliberately.
        self.assertEqual(used, {"get_torch_device", "unload_all_models", "soft_empty_cache"})


@unittest.skipIf(torch is None, "torch is not installed in this interpreter; the stand-in is checked in the comfyui env")
class RealTorchFidelityTests(unittest.TestCase):
    def test_the_stand_in_equality_matches_real_torch_devices(self):
        for left, right in (("cuda:0", "cuda:0"), ("cuda:0", "cuda:1"), ("cuda", "cuda:0"), ("cuda", "cuda")):
            with self.subTest(left=left, right=right):
                self.assertEqual(StrictDevice(left) == StrictDevice(right), torch.device(left) == torch.device(right))
        self.assertIs(torch.device("cuda:0") == "cuda:0", False)
        self.assertIs(StrictDevice("cuda:0") == "cuda:0", False)

    def test_the_plan_string_rebuilds_the_device_core_holds(self):
        for held in (torch.device("cuda", 0), torch.device("cuda", 1), torch.device("cuda")):
            with self.subTest(device=str(held)):
                self.assertEqual(torch.device(normalize_device_name(held)), held)

    def test_the_fix_unloads_with_real_torch_device_equality(self):
        resident = ResidentModel(torch.device("cuda", 0), 800)
        core = StrictCoreModelManagement([resident])

        with injected_host(core, device_type=None):  # keep the real torch module
            snapshot = HostMemoryBridge.from_current_host().prepare(OWNED_BYTES, "cuda:0")

        self.assertEqual(snapshot.host_models_unloaded, 1)
        self.assertTrue(resident.unloaded)


if __name__ == "__main__":
    unittest.main()
