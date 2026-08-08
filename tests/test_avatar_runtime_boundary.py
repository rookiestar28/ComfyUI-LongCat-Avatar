import tempfile
import unittest
from pathlib import Path

from LongCat_Video.avatar_runtime_boundary import (
    append_continuation_frames,
    build_audio_center_indices,
    finalize_output_tensor,
    frames_to_output_tensor,
    generate_legacy_uid,
    move_separator_output,
    pipeline_output_to_frames,
    prepare_generation_settings,
    release_cuda_cache,
    slice_and_concatenate_audio_embeddings,
    slice_audio_embedding,
)


class _FakeGenerator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class _FakeTorch:
    def __init__(self):
        self.cuda_calls = []
        self.cuda = type(
            "Cuda",
            (),
            {
                "empty_cache": lambda inner: self.cuda_calls.append("empty_cache"),
                "ipc_collect": lambda inner: self.cuda_calls.append("ipc_collect"),
            },
        )()
        self.cat_calls = []
        self.from_numpy_calls = []

    Generator = _FakeGenerator

    @staticmethod
    def tensor(values):
        return tuple(tuple(row) for row in values)

    def cat(self, values):
        self.cat_calls.append(list(values))
        return ("concatenated", tuple(values))

    def from_numpy(self, value):
        self.from_numpy_calls.append(value)
        return _FakeOutputTensor(value)


class _FakeIndexedEmbedding:
    def __init__(self, label, indices):
        self.label = label
        self.indices = indices
        self.device = None

    def __getitem__(self, item):
        if item != (None, Ellipsis):
            raise AssertionError(f"unexpected batch index: {item!r}")
        return self

    def to(self, device):
        self.device = device
        return self

    def __repr__(self):
        return f"indexed:{self.label}"


class _FakeEmbedding:
    def __init__(self, label, frames=6):
        self.label = label
        self.shape = (frames, 5, 8)
        self.indices = None

    def __getitem__(self, indices):
        self.indices = indices
        return _FakeIndexedEmbedding(self.label, indices)


class _FakeFrame:
    def __init__(self, value):
        self.value = value
        self.dtype = None

    def __mul__(self, factor):
        if factor != 255:
            raise AssertionError(f"unexpected scale: {factor}")
        return self

    def astype(self, dtype):
        self.dtype = dtype
        return ("array", self.value, dtype)


class _FakeBatch:
    def __init__(self, values):
        self.values = [_FakeFrame(value) for value in values]
        self.shape = (len(values), 1, 1, 3)

    def __getitem__(self, index):
        return self.values[index]


class _FakeNumpyArray:
    def __init__(self, values):
        self.values = tuple(values)
        self.divisor = None

    def __truediv__(self, divisor):
        self.divisor = divisor
        return self


class _FakeNumpy:
    uint8 = "uint8"

    @staticmethod
    def array(values):
        return _FakeNumpyArray(values)


class _FakeImageModule:
    @staticmethod
    def fromarray(value):
        return ("image", value)


class _FakeOutputTensor:
    def __init__(self, source):
        self.source = source
        self.floated = False
        self.divisor = None

    def float(self):
        self.floated = True
        return self

    def __truediv__(self, divisor):
        self.divisor = divisor
        return self


class AvatarRuntimeBoundaryTests(unittest.TestCase):
    def test_generation_settings_normalize_once_and_seed_injected_generator(self):
        torch_module = _FakeTorch()
        pipe = type("Pipe", (), {"model_type": "avatar-v1.5"})()

        settings = prepare_generation_settings(
            pipe=pipe,
            device="cuda:1",
            seed=42,
            resolution="480p",
            num_inference_steps=27,
            text_guidance_scale=6.0,
            audio_guidance_scale=5.0,
            ref_img_index=10,
            mask_frame_range=3,
            use_distill=True,
            fallback_model_type="avatar-v1.5",
            torch_module=torch_module,
        )

        self.assertEqual((settings.height, settings.width), (480, 832))
        self.assertEqual(settings.seed, 42)
        self.assertEqual(settings.num_inference_steps, 8)
        self.assertEqual(settings.text_guidance_scale, 1.0)
        self.assertEqual(settings.audio_guidance_scale, 1.0)
        self.assertEqual((settings.num_frames, settings.num_cond_frames), (93, 13))
        self.assertEqual((settings.ref_img_index, settings.mask_frame_range), (10, 3))
        self.assertEqual(settings.generator.device, "cuda:1")
        self.assertEqual(settings.generator.seed, 42)

    def test_audio_center_indices_preserve_context_clamp_and_segment_start(self):
        first = build_audio_center_indices(full_audio_frames=6, segment_idx=0, audio_stride=1)
        second = build_audio_center_indices(full_audio_frames=200, segment_idx=1, audio_stride=1)

        self.assertEqual(first[0], (0, 0, 0, 1, 2))
        self.assertEqual(first[5], (3, 4, 5, 5, 5))
        self.assertEqual(first[-1], (5, 5, 5, 5, 5))
        self.assertEqual(second[0], (78, 79, 80, 81, 82))
        self.assertEqual(len(second), 93)

        with self.assertRaisesRegex(ValueError, "full_audio_frames"):
            build_audio_center_indices(full_audio_frames=0, segment_idx=0, audio_stride=1)

    def test_single_and_multi_audio_slicing_preserve_shape_device_and_order(self):
        torch_module = _FakeTorch()
        indices = ((0, 0, 0, 1, 2),)
        right = _FakeEmbedding("right")
        left = _FakeEmbedding("left")
        background = _FakeEmbedding("background")

        single = slice_audio_embedding(right, indices, device="cuda", torch_module=torch_module)
        multi = slice_and_concatenate_audio_embeddings(
            (left, right, background),
            indices,
            device="cuda",
            torch_module=torch_module,
        )

        self.assertEqual(single.label, "right")
        self.assertEqual(single.device, "cuda")
        self.assertEqual(right.indices, indices)
        self.assertEqual(multi[0], "concatenated")
        self.assertEqual([value.label for value in torch_module.cat_calls[0]], ["left", "right", "background"])
        self.assertTrue(all(value.device == "cuda" for value in torch_module.cat_calls[0]))

        with self.assertRaisesRegex(ValueError, "at least one"):
            slice_and_concatenate_audio_embeddings((), indices, device="cpu", torch_module=torch_module)

    def test_frame_conversion_append_and_finalization_preserve_values_and_counts(self):
        numpy_module = _FakeNumpy()
        torch_module = _FakeTorch()
        frames = pipeline_output_to_frames(
            [_FakeBatch((1, 2, 3))],
            numpy_module=numpy_module,
            image_module=_FakeImageModule,
        )
        validations = []
        tensor = frames_to_output_tensor(
            frames,
            numpy_module=numpy_module,
            torch_module=torch_module,
            expected_frames=3,
            validator=lambda value, expected_frames=None: validations.append((value, expected_frames)),
        )
        all_frames, appended = append_continuation_frames(
            frames,
            [("image", index) for index in range(15)],
            num_cond_frames=13,
            numpy_module=numpy_module,
            torch_module=torch_module,
            expected_frames=5,
            validator=lambda value, expected_frames=None: validations.append((value, expected_frames)),
        )
        trims = []
        final = finalize_output_tensor(
            appended,
            num_segments=2,
            target_output_frames=4,
            validator=lambda value, expected_frames=None: validations.append((value, expected_frames)),
            trimmer=lambda value, target: trims.append((value, target)) or "trimmed",
        )

        self.assertEqual([frame[1][1] for frame in frames], [1, 2, 3])
        self.assertTrue(tensor.floated)
        self.assertEqual(tensor.divisor, 255.0)
        self.assertEqual(appended.source.divisor, 255.0)
        self.assertEqual(len(all_frames), 5)
        self.assertEqual(all_frames[-2:], [("image", 13), ("image", 14)])
        self.assertEqual([expected for _, expected in validations], [3, 5, 173])
        self.assertEqual(trims, [(appended, 4)])
        self.assertEqual(final, "trimmed")

    def test_utility_adapters_preserve_cache_uid_and_structured_move(self):
        torch_module = _FakeTorch()
        release_cuda_cache(torch_module)
        self.assertEqual(torch_module.cuda_calls, ["empty_cache", "ipc_collect"])
        self.assertEqual(
            generate_legacy_uid(time_fn=lambda: 1_234_567_890, randint_fn=lambda low, high: 654321),
            "567890654321",
        )

        with tempfile.TemporaryDirectory() as root:
            vocal_root = Path(root)
            source = vocal_root / "vocals" / "speech_(Vocals).wav"
            target = vocal_root / "speech_vocal.wav"
            source.parent.mkdir()
            source.write_bytes(b"synthetic")
            result = move_separator_output(
                [source.name],
                target,
                vocal_root,
            )
            self.assertEqual(Path(result), target)
            self.assertTrue(target.is_file())
            self.assertFalse(source.exists())

        self.assertIsNone(move_separator_output([], "unused.wav", "unused"))


if __name__ == "__main__":
    unittest.main()
