from pathlib import Path
import ast
import unittest


ROOT = Path(__file__).resolve().parents[1]


def requirement_names(path: Path) -> set[str]:
    names: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "http:", "https:", "git+")):
            continue
        for marker in ("==", ">=", "<=", "~=", "!=", ">", "<", "["):
            if marker in line:
                line = line.split(marker, 1)[0]
                break
        names.add(line.strip().lower().replace("_", "-"))
    return names


class DependencyContractTests(unittest.TestCase):
    def test_vocal_decoder_is_declared_without_capping_librosa(self):
        default_requirements = set()
        for name in ("requirements.txt", "requirements-vocal.txt"):
            requirements = {
                line.split("#", 1)[0].strip()
                for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
            }
            with self.subTest(manifest=name):
                self.assertIn("audioread>=2.1.9", requirements)
            if name == "requirements.txt":
                default_requirements = requirements

        self.assertEqual(
            {line for line in default_requirements if line.lower().startswith("librosa")},
            {"librosa>=0.10.0"},
        )

    def test_default_requirements_do_not_override_comfyui_cuda_stack(self):
        forbidden = {
            "torch",
            "torchvision",
            "torchaudio",
            "flash-attn",
            "streamlit",
            "openai",
            "pyarrow",
            "tritonserverclient",
        }

        self.assertFalse(requirement_names(ROOT / "requirements.txt") & forbidden)

    def test_optional_dependency_files_document_vocal_and_attention_paths(self):
        default = requirement_names(ROOT / "requirements.txt")
        vocal = requirement_names(ROOT / "requirements-vocal.txt")
        self.assertIn("audio-separator", vocal)
        self.assertIn("onnxruntime", vocal)
        self.assertLessEqual(vocal, default)

        acceleration_text = (ROOT / "requirements-acceleration.txt").read_text(encoding="utf-8")
        self.assertIn("flash-attn", acceleration_text)
        self.assertIn("xformers", acceleration_text)
        self.assertIn("SageAttention", acceleration_text)

    def test_audio_separator_is_not_imported_at_module_import_time(self):
        for path in (
            ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py",
            ROOT / "LongCat_Video" / "run_demo_avatar_multi_audio_to_video.py",
        ):
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "audio_separator.separator")
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.startswith("audio_separator") for alias in node.names))

        single_source = (ROOT / "LongCat_Video" / "run_demo_avatar_single_audio_to_video.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("Reinstall this custom node's default dependencies", single_source)
        self.assertNotIn("requirements-vocal.txt", single_source)

    def test_pipeline_logging_uses_the_standard_library(self):
        for path in (
            ROOT / "LongCat_Video" / "longcat_video" / "pipeline_longcat_video.py",
            ROOT / "LongCat_Video" / "longcat_video" / "pipeline_longcat_video_avatar.py",
        ):
            source = path.read_text(encoding="utf-8")
            self.assertIn("import logging", source)
            self.assertNotIn("import loguru", source)
            self.assertNotIn("loguru.logger", source)

        self.assertNotIn("loguru", requirement_names(ROOT / "LongCat_Video" / "requirements.txt"))

    def test_package_entry_does_not_require_typing_extensions(self):
        source = (ROOT / "__init__.py").read_text(encoding="utf-8")

        self.assertNotIn("typing_extensions", source)


if __name__ == "__main__":
    unittest.main()
