import json
import os
import tempfile
import unittest
from pathlib import Path

from LongCat_Video.model_loading_contract import (
    load_indexed_safetensors_state_dict,
)


RUNTIME_LOADER = Path("LongCat_Video/run_demo_avatar_single_audio_to_video.py")
MEMORY_VERIFIER = Path("scripts/verify_sharded_loader_memory.py")


class _FakeTensor:
    def __init__(self, value, *, dtype="torch.bfloat16", shape=(2,), nbytes=4):
        self.value = value
        self.dtype = dtype
        self.shape = shape
        self.nbytes = nbytes


def _write_index(path, weight_map, *, total_size):
    Path(path).write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def _touch(path):
    Path(path).touch()


class IndexedSafetensorsLoaderTests(unittest.TestCase):
    def _valid_fixture(self, root):
        shard_a = os.path.join(root, "model-00001-of-00002.safetensors")
        shard_b = os.path.join(root, "model-00002-of-00002.safetensors")
        index = os.path.join(root, "model.safetensors.index.json")
        _touch(shard_a)
        _touch(shard_b)
        _write_index(
            index,
            {"block.a": os.path.basename(shard_a), "block.b": os.path.basename(shard_b)},
            total_size=8,
        )
        tensors = {
            os.path.realpath(shard_a): {"block.a": _FakeTensor("a")},
            os.path.realpath(shard_b): {"block.b": _FakeTensor("b")},
        }
        calls = []

        def load_file(path, *, device):
            calls.append((os.path.realpath(path), device))
            return tensors[os.path.realpath(path)]

        return index, (shard_a, shard_b), tensors, calls, load_file

    def test_valid_indexed_shards_return_identical_tensor_objects(self):
        with tempfile.TemporaryDirectory() as root:
            index, shards, tensors, calls, load_file = self._valid_fixture(root)

            state = load_indexed_safetensors_state_dict(
                index,
                shards,
                allowed_dtypes=("torch.bfloat16",),
                load_file=load_file,
            )

            self.assertEqual(tuple(state), ("block.a", "block.b"))
            self.assertIs(state["block.a"], tensors[os.path.realpath(shards[0])]["block.a"])
            self.assertIs(state["block.b"], tensors[os.path.realpath(shards[1])]["block.b"])
            self.assertEqual(calls, [(os.path.realpath(path), "cpu") for path in shards])

    def test_duplicate_json_tensor_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            shard = os.path.join(root, "model.safetensors")
            index = os.path.join(root, "model.safetensors.index.json")
            _touch(shard)
            Path(index).write_text(
                '{"metadata":{"total_size":4},"weight_map":'
                '{"block.a":"model.safetensors","block.a":"model.safetensors"}}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_indexed_safetensors_state_dict(
                    index,
                    (shard,),
                    allowed_dtypes=("torch.bfloat16",),
                    load_file=lambda *_args, **_kwargs: {},
                )

    def test_wrong_extension_unsafe_reference_and_shard_set_drift_are_rejected(self):
        cases = (
            ("weights.bin", "Unsupported checkpoint shard"),
            ("../escape.safetensors", "Unsafe checkpoint shard"),
        )
        for shard_reference, message in cases:
            with self.subTest(shard_reference=shard_reference):
                with tempfile.TemporaryDirectory() as root:
                    index = os.path.join(root, "model.safetensors.index.json")
                    provided = os.path.join(root, "provided.safetensors")
                    _touch(provided)
                    _write_index(index, {"block.a": shard_reference}, total_size=4)
                    with self.assertRaisesRegex(ValueError, message):
                        load_indexed_safetensors_state_dict(
                            index,
                            (provided,),
                            allowed_dtypes=("torch.bfloat16",),
                            load_file=lambda *_args, **_kwargs: {},
                        )

        with tempfile.TemporaryDirectory() as root:
            index, shards, _tensors, _calls, load_file = self._valid_fixture(root)
            with self.assertRaisesRegex(ValueError, "shard set mismatch"):
                load_indexed_safetensors_state_dict(
                    index,
                    shards[:1],
                    allowed_dtypes=("torch.bfloat16",),
                    load_file=load_file,
                )

    def test_untrusted_shard_name_cannot_inject_control_characters_into_errors(self):
        with tempfile.TemporaryDirectory() as root:
            index = os.path.join(root, "model.safetensors.index.json")
            provided = os.path.join(root, "provided.safetensors")
            _touch(provided)
            _write_index(index, {"block.a": "bad\nname.bin"}, total_size=4)

            with self.assertRaises(ValueError) as caught:
                load_indexed_safetensors_state_dict(
                    index,
                    (provided,),
                    allowed_dtypes=("torch.bfloat16",),
                    load_file=lambda *_args, **_kwargs: {},
                )

            self.assertNotIn("\n", str(caught.exception))
            self.assertIn("<invalid checkpoint name>", str(caught.exception))

    def test_actual_missing_unmapped_and_duplicate_shard_keys_are_rejected(self):
        cases = (
            ({"block.extra": _FakeTensor("x")}, "missing keys: block.a.*unexpected keys: block.extra"),
            ({"block.a": _FakeTensor("a"), "block.b": _FakeTensor("b")}, "unexpected keys: block.b"),
        )
        for first_shard, message in cases:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as root:
                    index, shards, tensors, _calls, _load_file = self._valid_fixture(root)
                    tensors[os.path.realpath(shards[0])] = first_shard

                    with self.assertRaisesRegex(ValueError, message):
                        load_indexed_safetensors_state_dict(
                            index,
                            shards,
                            allowed_dtypes=("torch.bfloat16",),
                            load_file=lambda path, *, device: tensors[os.path.realpath(path)],
                        )

    def test_wrong_dtype_invalid_metadata_and_byte_total_are_rejected(self):
        cases = (
            (_FakeTensor("a", dtype="torch.float32"), "unsupported dtype"),
            (_FakeTensor("a", shape=None), "invalid tensor metadata"),
            (_FakeTensor("a", nbytes=8), "tensor byte total mismatch"),
        )
        for tensor, message in cases:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as root:
                    index, shards, tensors, _calls, _load_file = self._valid_fixture(root)
                    tensors[os.path.realpath(shards[0])] = {"block.a": tensor}

                    with self.assertRaisesRegex(ValueError, message):
                        load_indexed_safetensors_state_dict(
                            index,
                            shards,
                            allowed_dtypes=("torch.bfloat16",),
                            load_file=lambda path, *, device: tensors[os.path.realpath(path)],
                        )

    def test_model_key_and_shape_drift_are_rejected_before_state_is_returned(self):
        with tempfile.TemporaryDirectory() as root:
            index, shards, _tensors, _calls, load_file = self._valid_fixture(root)
            with self.assertRaisesRegex(ValueError, "state dict mismatch.*missing keys: block.c"):
                load_indexed_safetensors_state_dict(
                    index,
                    shards,
                    allowed_dtypes=("torch.bfloat16",),
                    expected_state={
                        "block.a": _FakeTensor("a"),
                        "block.b": _FakeTensor("b"),
                        "block.c": _FakeTensor("c"),
                    },
                    load_file=load_file,
                )

        with tempfile.TemporaryDirectory() as root:
            index, shards, _tensors, _calls, load_file = self._valid_fixture(root)
            with self.assertRaisesRegex(ValueError, "block.a has incompatible shape"):
                load_indexed_safetensors_state_dict(
                    index,
                    shards,
                    allowed_dtypes=("torch.bfloat16",),
                    expected_state={
                        "block.a": _FakeTensor("a", shape=(3,)),
                        "block.b": _FakeTensor("b"),
                    },
                    load_file=load_file,
                )

    def test_corrupt_or_interrupted_later_shard_returns_no_partial_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            index, shards, tensors, calls, _load_file = self._valid_fixture(root)

            def interrupted(path, *, device):
                calls.append((os.path.realpath(path), device))
                if os.path.realpath(path) == os.path.realpath(shards[1]):
                    raise OSError("private path detail must not escape")
                return tensors[os.path.realpath(path)]

            with self.assertRaisesRegex(ValueError, "Failed to load checkpoint shard model-00002") as caught:
                load_indexed_safetensors_state_dict(
                    index,
                    shards,
                    allowed_dtypes=("torch.bfloat16",),
                    load_file=interrupted,
                )

            self.assertNotIn(root, str(caught.exception))
            self.assertIsNone(caught.exception.__cause__)
            self.assertEqual(len(calls), 2)

    def test_runtime_preserves_one_atomic_assignment_for_official_normal_shards(self):
        source = RUNTIME_LOADER.read_text(encoding="utf-8")

        self.assertIn("load_indexed_safetensors_state_dict", source)
        self.assertIn("load_plan.index_path", source)
        self.assertNotIn("_load_sharded_state_dict", source)
        self.assertIn('allowed_dtypes=("torch.bfloat16",)', source)
        self.assertIn("expected_state=dit.state_dict()", source)

    def test_memory_verifier_pins_real_six_shard_no_regression_gate(self):
        source = MEMORY_VERIFIER.read_text(encoding="utf-8")

        self.assertIn('range(6)', source)
        self.assertIn('allowed_increase = max(old_peak * 0.05, 32 * 1024 * 1024)', source)
        self.assertIn('if result.missing_keys or result.unexpected_keys', source)
        self.assertIn('allowed_dtypes=("torch.bfloat16",)', source)
        self.assertNotIn("reference/", source)


if __name__ == "__main__":
    unittest.main()
