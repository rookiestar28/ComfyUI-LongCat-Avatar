import tempfile
import unittest
from pathlib import Path

from LongCat_Video.mux_audio_contract import (
    materialized_mux_audio,
    select_mux_audio_source,
    validate_native_audio_payload,
)


class _FiniteResult:
    def __init__(self, value):
        self.value = value

    def all(self):
        return self

    def item(self):
        return self.value


class _FakeWaveform:
    def __init__(self, shape=(1, 1, 16), *, finite=True):
        self.shape = shape
        self.finite = finite
        self.operations = []

    def isfinite(self):
        return _FiniteResult(self.finite)

    def detach(self):
        self.operations.append("detach")
        return self

    def cpu(self):
        self.operations.append("cpu")
        return self

    def float(self):
        self.operations.append("float")
        return self

    def squeeze(self, dim):
        self.operations.append(("squeeze", dim))
        return self

    def transpose(self, first, second):
        self.operations.append(("transpose", first, second))
        return self

    def numpy(self):
        self.operations.append("numpy")
        return "synthetic-samples"


def _audio(*, shape=(1, 1, 16), sample_rate=16000, finite=True):
    return {
        "waveform": _FakeWaveform(shape, finite=finite),
        "sample_rate": sample_rate,
    }


class NativeAudioMuxContractTests(unittest.TestCase):
    def test_source_selection_preserves_disabled_legacy_sentinels(self):
        for value in (None, "", " ", "0", "none", "NULL"):
            with self.subTest(value=value):
                source = select_mux_audio_source(None, value, allowed_roots=[])
                self.assertEqual(source.kind, "disabled")
                self.assertFalse(source.enabled)

    def test_source_selection_accepts_native_or_bounded_legacy_but_not_both(self):
        native = _audio()
        native_source = select_mux_audio_source(native, "", allowed_roots=[])
        self.assertEqual(native_source.kind, "native")
        self.assertIs(native_source.native_audio, native)
        self.assertEqual(native_source.legacy_path, "")

        with tempfile.TemporaryDirectory() as host_root:
            legacy = Path(host_root) / "speech.wav"
            legacy.write_bytes(b"synthetic")
            legacy_source = select_mux_audio_source(None, legacy, allowed_roots=[host_root])
            self.assertEqual(legacy_source.kind, "legacy")
            self.assertEqual(Path(legacy_source.legacy_path), legacy.resolve())

            with self.assertRaisesRegex(ValueError, "either native mux_audio or legacy mux_audio_path"):
                select_mux_audio_source(native, legacy, allowed_roots=[host_root])

    def test_native_payload_validation_fails_closed(self):
        invalid_cases = (
            (None, "mapping"),
            ({}, "waveform"),
            ({"waveform": _FakeWaveform()}, "sample_rate"),
            ({"waveform": "not-a-tensor", "sample_rate": 16000}, "tensor"),
            (_audio(shape=(1, 16)), "batch, channels, samples"),
            (_audio(shape=(2, 1, 16)), "batch"),
            (_audio(shape=(1, 3, 16)), "one or two channels"),
            (_audio(shape=(1, 1, 0)), "samples"),
            (_audio(sample_rate=True), "sample_rate"),
            (_audio(sample_rate=0), "sample_rate"),
            (_audio(sample_rate=384001), "sample_rate"),
            (_audio(finite=False), "finite"),
        )
        for payload, message in invalid_cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    validate_native_audio_payload(payload)

    def test_native_payload_validation_returns_normalized_shape_and_rate(self):
        payload = _audio(shape=(1, 2, 32), sample_rate=48000)
        validated = validate_native_audio_payload(payload)
        self.assertEqual(validated.shape, (1, 2, 32))
        self.assertEqual(validated.sample_rate, 48000)
        self.assertIs(validated.waveform, payload["waveform"])

    def test_native_materialization_is_scoped_below_temp_and_removed_after_success(self):
        writes = []

        def writer(path, samples, sample_rate, **kwargs):
            writes.append((Path(path), samples, sample_rate, kwargs))
            Path(path).write_bytes(b"synthetic-wave")

        with tempfile.TemporaryDirectory() as temp_root:
            source = select_mux_audio_source(_audio(), "", allowed_roots=[])
            with materialized_mux_audio(source, temp_dir=temp_root, writer=writer) as audio_path:
                materialized = Path(audio_path)
                self.assertTrue(materialized.is_file())
                self.assertEqual(materialized.suffix, ".wav")
                materialized.resolve().relative_to(Path(temp_root).resolve())

            self.assertFalse(materialized.exists())
            self.assertEqual(writes[0][1], "synthetic-samples")
            self.assertEqual(writes[0][2], 16000)
            self.assertEqual(writes[0][3], {"format": "WAV", "subtype": "FLOAT"})

    def test_native_materialization_cleans_up_writer_and_consumer_failures(self):
        def failing_writer(path, *args, **kwargs):
            Path(path).write_bytes(b"partial")
            raise OSError("synthetic writer failure")

        with tempfile.TemporaryDirectory() as temp_root:
            source = select_mux_audio_source(_audio(), "", allowed_roots=[])
            with self.assertRaisesRegex(RuntimeError, "materialization failed") as writer_error:
                with materialized_mux_audio(source, temp_dir=temp_root, writer=failing_writer):
                    self.fail("writer failure must prevent yielding")
            self.assertNotIn(str(Path(temp_root)), str(writer_error.exception))
            self.assertEqual(list(Path(temp_root).rglob("*.wav")), [])

            def writer(path, *args, **kwargs):
                Path(path).write_bytes(b"synthetic-wave")

            with self.assertRaisesRegex(RuntimeError, "synthetic mux failure"):
                with materialized_mux_audio(source, temp_dir=temp_root, writer=writer):
                    raise RuntimeError("synthetic mux failure")
            self.assertEqual(list(Path(temp_root).rglob("*.wav")), [])

            with self.assertRaises(KeyboardInterrupt):
                with materialized_mux_audio(source, temp_dir=temp_root, writer=writer):
                    raise KeyboardInterrupt
            self.assertEqual(list(Path(temp_root).rglob("*.wav")), [])

    def test_legacy_materialization_yields_existing_file_without_ownership(self):
        with tempfile.TemporaryDirectory() as host_root, tempfile.TemporaryDirectory() as temp_root:
            legacy = Path(host_root) / "speech.flac"
            legacy.write_bytes(b"synthetic")
            source = select_mux_audio_source(None, legacy, allowed_roots=[host_root])
            with materialized_mux_audio(source, temp_dir=temp_root) as audio_path:
                self.assertEqual(Path(audio_path), legacy.resolve())
            self.assertTrue(legacy.exists())

    def test_legacy_selection_rejects_unc_and_locked_files_without_path_disclosure(self):
        with self.assertRaisesRegex(ValueError, "UNC") as unc_error:
            select_mux_audio_source(None, r"\\server\share\speech.wav", allowed_roots=[])
        self.assertNotIn("server", str(unc_error.exception))

        with tempfile.TemporaryDirectory() as host_root:
            legacy = Path(host_root) / "speech.wav"
            legacy.write_bytes(b"synthetic")

            def locked(*args, **kwargs):
                raise PermissionError("synthetic lock")

            with self.assertRaisesRegex(PermissionError, "not readable") as locked_error:
                select_mux_audio_source(None, legacy, allowed_roots=[host_root], opener=locked)
            self.assertNotIn("speech.wav", str(locked_error.exception))


if __name__ == "__main__":
    unittest.main()
