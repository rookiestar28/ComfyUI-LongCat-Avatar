import os
import tempfile
import unittest
from pathlib import Path

from LongCat_Video.video_output import (
    DEFAULT_VIDEO_FPS,
    DEFAULT_VIDEO_QUALITY,
    build_video_output_plan,
    normalize_mux_audio_path,
    sanitize_video_prefix,
    save_muxed_video,
    validate_mux_audio_path,
    validate_output_directory,
)


class VideoOutputTests(unittest.TestCase):
    def test_disabled_output_returns_empty_plan_without_audio(self):
        plan = build_video_output_plan(
            enabled=False,
            output_dir="/does/not/matter",
            audio_path=None,
        )

        self.assertFalse(plan.enabled)
        self.assertEqual(plan.final_path, "")

    def test_sanitizes_prefix(self):
        self.assertEqual(sanitize_video_prefix("Long Cat Avatar!"), "Long_Cat_Avatar")
        self.assertEqual(sanitize_video_prefix("..."), "longcat_avatar")

    def test_normalizes_disabled_mux_audio_sentinels(self):
        for value in (None, "", "   ", "0", " none ", "NULL"):
            with self.subTest(value=value):
                self.assertEqual(normalize_mux_audio_path(value), "")

    def test_enabled_output_requires_audio_file(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaisesRegex(FileNotFoundError, "mux_audio_path"):
                build_video_output_plan(
                    enabled=True,
                    output_dir=output_dir,
                    audio_path=os.path.join(output_dir, "missing.wav"),
                )

    def test_legacy_audio_must_resolve_inside_an_allowed_host_root(self):
        with tempfile.TemporaryDirectory() as host_root, tempfile.TemporaryDirectory() as outside_root:
            outside_audio = Path(outside_root) / "speech.wav"
            outside_audio.write_bytes(b"synthetic")

            with self.assertRaisesRegex(ValueError, "host input, output, or temp"):
                validate_mux_audio_path(outside_audio, allowed_roots=[host_root])

    def test_legacy_audio_rejects_unsupported_media_extension(self):
        with tempfile.TemporaryDirectory() as host_root:
            unsupported = Path(host_root) / "speech.txt"
            unsupported.write_bytes(b"synthetic")

            with self.assertRaisesRegex(ValueError, "supported audio"):
                validate_mux_audio_path(unsupported, allowed_roots=[host_root])

    def test_legacy_audio_rejects_directory_and_embedded_nul(self):
        with tempfile.TemporaryDirectory() as host_root:
            with self.assertRaisesRegex(FileNotFoundError, "local audio file"):
                validate_mux_audio_path(host_root, allowed_roots=[host_root])
            with self.assertRaisesRegex(FileNotFoundError, "local audio file"):
                validate_mux_audio_path("invalid\0speech.wav", allowed_roots=[host_root])

    def test_legacy_audio_rejects_symlink_escape_when_supported(self):
        with tempfile.TemporaryDirectory() as host_root, tempfile.TemporaryDirectory() as outside_root:
            outside_audio = Path(outside_root) / "speech.wav"
            outside_audio.write_bytes(b"synthetic")
            linked_audio = Path(host_root) / "linked.wav"
            try:
                linked_audio.symlink_to(outside_audio)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlink unavailable: {exc}")

            with self.assertRaisesRegex(ValueError, "host input, output, or temp"):
                validate_mux_audio_path(linked_audio, allowed_roots=[host_root])

    def test_rejects_reference_output_directory(self):
        with tempfile.TemporaryDirectory() as root:
            reference_dir = Path(root) / "reference" / "out"
            reference_dir.mkdir(parents=True)

            with self.assertRaisesRegex(ValueError, "reference"):
                validate_output_directory(reference_dir)

    def test_enabled_plan_stays_under_output_directory(self):
        with tempfile.TemporaryDirectory() as output_dir:
            audio_path = os.path.join(output_dir, "speech.wav")
            Path(audio_path).write_bytes(b"fake")

            plan = build_video_output_plan(
                enabled=True,
                output_dir=output_dir,
                audio_path=audio_path,
                prefix="../bad prefix",
                mode="single",
                token="fixed",
            )

            self.assertTrue(plan.enabled)
            self.assertTrue(plan.final_path.startswith(str(Path(output_dir).resolve())))
            self.assertTrue(plan.final_path.endswith(".mp4"))
            self.assertIn("bad_prefix_single_fixed", plan.final_path)

    def test_disabled_save_does_not_call_saver(self):
        calls = []

        result = save_muxed_video(
            frames=object(),
            enabled=False,
            output_dir="/does/not/matter",
            audio_path=None,
            prefix="demo",
            mode="single",
            saver=lambda *args, **kwargs: calls.append((args, kwargs)),
        )

        self.assertEqual(result, "")
        self.assertEqual(calls, [])

    def test_enabled_save_invokes_saver_with_official_defaults(self):
        calls = []

        def fake_saver(*args, **kwargs):
            calls.append((args, kwargs))

        with tempfile.TemporaryDirectory() as output_dir:
            audio_path = os.path.join(output_dir, "speech.wav")
            Path(audio_path).write_bytes(b"fake")

            result = save_muxed_video(
                frames="frames",
                enabled=True,
                output_dir=output_dir,
                audio_path=audio_path,
                prefix="demo",
                mode="multi",
                saver=fake_saver,
            )

        self.assertTrue(result.endswith(".mp4"))
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args[0], "frames")
        self.assertEqual(args[2], audio_path)
        self.assertEqual(kwargs["fps"], DEFAULT_VIDEO_FPS)
        self.assertEqual(kwargs["quality"], DEFAULT_VIDEO_QUALITY)

    def test_embedded_mux_keeps_frame_duration_crop_and_shortest_contract(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "LongCat_Video"
            / "longcat_video"
            / "audio_process"
            / "torch_utils.py"
        ).read_text(encoding="utf-8")

        self.assertIn("duration = T / fps", source)
        self.assertIn("crop_audio_duration = get_audio_duration(save_path_crop_audio)", source)
        self.assertGreaterEqual(source.count('"-shortest"'), 2)


if __name__ == "__main__":
    unittest.main()
