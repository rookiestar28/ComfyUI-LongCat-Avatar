import json
import re
import tomllib
import unittest
import tempfile
from pathlib import Path

from scripts.validate_comfy_registry_metadata import (
    EXPECTED_PACKAGE_NAME,
    EXPECTED_PUBLISHER_ID,
    EXPECTED_REPOSITORY,
    PINNED_PUBLISH_ACTION_RE,
    parse_simple_toml,
    toml_string,
    validate_repository,
    validate_publish_workflow,
)


ROOT = Path(__file__).resolve().parents[1]


class RegistryMetadataTests(unittest.TestCase):
    def test_pyproject_uses_finalized_comfy_registry_identity(self):
        pyproject = parse_simple_toml(ROOT / "pyproject.toml")
        with (ROOT / "pyproject.toml").open("rb") as handle:
            metadata = tomllib.load(handle)
        project = metadata["project"]
        comfy = metadata["tool"]["comfy"]

        self.assertEqual(toml_string(pyproject["project"]["name"]), EXPECTED_PACKAGE_NAME)
        self.assertEqual(toml_string(pyproject["project.urls"]["Repository"]), EXPECTED_REPOSITORY)
        self.assertEqual(toml_string(pyproject["tool.comfy"]["PublisherId"]), EXPECTED_PUBLISHER_ID)
        self.assertEqual(toml_string(pyproject["tool.comfy"]["DisplayName"]), "ComfyUI LongCat Avatar")
        self.assertNotIn("dynamic", project)
        self.assertNotIn("setuptools", metadata["tool"])
        self.assertTrue(project["dependencies"])
        self.assertEqual(comfy["requires-comfyui"], ">=0.22.3")
        self.assertEqual(
            set(project["classifiers"]),
            {"Operating System :: MacOS", "Environment :: GPU :: Apple Metal"},
        )

    def test_explicit_dependencies_match_root_requirements_and_exclude_host_stacks(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            project_dependencies = tomllib.load(handle)["project"]["dependencies"]
        dependency_names = {
            re.match(r"[A-Za-z0-9_.-]+", item).group(0).lower().replace("_", "-")
            for item in project_dependencies
        }
        root_names = {
            re.match(r"[A-Za-z0-9_.-]+", line).group(0).lower().replace("_", "-")
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertEqual(dependency_names, root_names)
        self.assertFalse(
            dependency_names
            & {"torch", "torchvision", "torchaudio", "triton", "flash-attn", "xformers", "sageattention", "mlx"}
        )
        self.assertFalse(any("@" in item or "://" in item for item in project_dependencies))

    def test_node_list_exactly_matches_ten_registered_v3_ids(self):
        baseline = json.loads((ROOT / "tests" / "fixtures" / "macos_install_baseline.json").read_text(encoding="utf-8"))
        node_list = json.loads((ROOT / "node_list.json").read_text(encoding="utf-8"))

        self.assertEqual(sorted(node_list), baseline["registered_node_ids"])
        self.assertEqual(len(node_list), 10)
        self.assertTrue(all(isinstance(value, str) and value.strip() for value in node_list.values()))
        serialized = json.dumps(node_list)
        for forbidden in (".planning", "reference/", ".sessions", "/home/", "/Users/", "B:\\"):
            self.assertNotIn(forbidden, serialized)

    def test_readme_selects_branch_and_pins_external_runner(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")

        self.assertRegex(readme, r"git clone .*--branch macOS-MLX .*--single-branch")
        self.assertIn("@8bba8bb", readme)
        self.assertIn("Registry package installs the CUDA/main release", readme)

    def test_pyproject_does_not_keep_upstream_publication_identity(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertNotIn("smthemex/ComfyUI_LongCat_Avatar", text)
        self.assertNotIn('PublisherId = "smthemex"', text)

    def test_registry_validator_accepts_current_repository(self):
        self.assertEqual(validate_repository(ROOT, require_finalized=True), [])

    def test_comfyignore_excludes_development_only_paths(self):
        text = (ROOT / ".comfyignore").read_text(encoding="utf-8")

        for required in (
            ".github/",
            ".planning/",
            ".sessions/",
            "reference/",
            "tests/",
            ".venv-wsl/",
            "AGENTS.md",
            "ROADMAP.md",
        ):
            self.assertIn(required, text)

    def test_publish_workflow_is_owner_gated_and_uses_registry_secret(self):
        workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")

        self.assertIn("REGISTRY_ACCESS_TOKEN", workflow)
        self.assertIn("github.repository_owner == 'rookiestar28'", workflow)
        self.assertIn("--require-finalized", workflow)
        self.assertRegex(workflow, PINNED_PUBLISH_ACTION_RE)
        self.assertNotIn("Comfy-Org/publish-node-action@main", workflow)
        self.assertIn("github.ref == 'refs/heads/main'", workflow)
        self.assertIn("github.ref == 'refs/heads/master'", workflow)
        self.assertNotIn("github.ref != 'refs/heads/macOS-MLX'", workflow)

    def test_publish_validator_rejects_comment_only_ref_allowlist(self):
        workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
        unsafe = workflow.replace(
            "if: ${{ github.repository_owner == 'rookiestar28' && (github.ref == 'refs/heads/main' || github.ref == 'refs/heads/master') }}",
            "if: ${{ github.repository_owner == 'rookiestar28' }}\n"
            "    # github.ref == 'refs/heads/main'; github.ref == 'refs/heads/master'",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "publish.yml"
            path.write_text(unsafe, encoding="utf-8")

            errors = validate_publish_workflow(path)

        self.assertTrue(any("main/master refs" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
