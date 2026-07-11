import json
import re
import tempfile
import unittest
from pathlib import Path

from tests.test_dependency_contract import requirement_names

from scripts.validate_comfy_registry_metadata import (
    EXPECTED_PACKAGE_NAME,
    EXPECTED_PUBLISHER_ID,
    EXPECTED_REPOSITORY,
    PINNED_PUBLISH_ACTION_RE,
    normalize_requirement,
    parse_simple_toml,
    toml_array,
    toml_string,
    validate_repository,
)


ROOT = Path(__file__).resolve().parents[1]


class RegistryMetadataTests(unittest.TestCase):
    def test_simple_toml_parser_degrades_safely_on_unterminated_array(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pyproject.toml"
            path.write_text('[project]\ndependencies = [\n  "numpy>=1.26.0"\n', encoding="utf-8")
            try:
                parsed = parse_simple_toml(path)
            except StopIteration as exc:
                self.fail(f"parser must return invalid metadata instead of raising: {exc}")

        self.assertEqual(toml_array(parsed["project"]["dependencies"]), [])

    def test_pyproject_uses_finalized_comfy_registry_identity(self):
        pyproject = parse_simple_toml(ROOT / "pyproject.toml")
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

        self.assertEqual(toml_string(pyproject["project"]["name"]), EXPECTED_PACKAGE_NAME)
        self.assertEqual(toml_string(pyproject["project"]["version"]), "0.2.1")
        self.assertEqual(toml_string(pyproject["project.urls"]["Repository"]), EXPECTED_REPOSITORY)
        self.assertEqual(toml_string(pyproject["tool.comfy"]["PublisherId"]), EXPECTED_PUBLISHER_ID)
        self.assertEqual(toml_string(pyproject["tool.comfy"]["DisplayName"]), "ComfyUI LongCat Avatar")
        self.assertIn("dependencies = [", text)
        self.assertNotIn('dynamic = ["dependencies"]', text)
        self.assertNotIn("[tool.setuptools.dynamic]", text)
        self.assertEqual(toml_string(pyproject["tool.comfy"]["requires-comfyui"]), ">=0.22.3")

    def test_node_list_exactly_matches_registered_v3_ids(self):
        path = ROOT / "node_list.json"
        self.assertTrue(path.is_file())
        node_list = json.loads(path.read_text(encoding="utf-8"))
        source = (ROOT / "LongCat_Video_node.py").read_text(encoding="utf-8")
        registered = set(re.findall(r'node_id="(LongCat_[^"]+)"', source))

        self.assertEqual(set(node_list), registered)
        self.assertEqual(len(node_list), 9)
        self.assertTrue(all(value is None or isinstance(value, str) for value in node_list.values()))

    def test_explicit_project_dependencies_match_root_requirements(self):
        pyproject = parse_simple_toml(ROOT / "pyproject.toml")
        project_dependencies = {
            normalize_requirement(item)
            for item in toml_array(pyproject["project"]["dependencies"])
        }
        root_names = requirement_names(ROOT / "requirements.txt")

        self.assertEqual(
            {re.match(r"[a-z0-9-]+", item).group(0) for item in project_dependencies},
            root_names,
        )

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
        self.assertIn("actions/checkout@9c091bb21b7c1c1d1991bb908d89e4e9dddfe3e0", workflow)
        self.assertIn("actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1", workflow)
        self.assertRegex(workflow, PINNED_PUBLISH_ACTION_RE)
        self.assertNotIn("Comfy-Org/publish-node-action@main", workflow)


if __name__ == "__main__":
    unittest.main()
