import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseCloseoutContractTests(unittest.TestCase):
    def test_readme_preserves_historical_and_bounds_current_host_claims(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn("Core 0.22.3 / Frontend 1.43.18", text)
        self.assertIn("Core 0.27.1 / Frontend 1.45.20", text)
        self.assertIn("Core 0.31.0", text)
        self.assertIn("Frontend 1.48.7", text)
        self.assertIn("Frontend 1.50.3", text)
        self.assertIn("startup, node-schema, workflow, and browser", text)
        self.assertIn("not a model-generation or performance claim", text)

    def test_readme_states_tested_python_boundary_and_current_sampler_behavior(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn("Python >=3.10,<3.14", text)
        self.assertIn("Python 3.12.13", text)
        self.assertIn("Python 3.13.9", text)
        self.assertIn("Python 3.14", text)
        self.assertIn("without an image connection", text)
        self.assertIn("native ComfyUI `AUDIO`", text)

    def test_readme_documents_registry_directory_distribution_and_no_wheel_claim(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn("Registry or Git custom-node directory", text)
        self.assertIn("`pip install .`", text)
        self.assertIn("wheel installation is not supported", text)
        self.assertIn("`pip install -r requirements.txt`", text)

    def test_public_documentation_does_not_expose_internal_program_markers(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")

        for forbidden in ("LCA-", ".planning/", "reference/docs/", "B:\\", "/mnt/", "/home/"):
            self.assertNotIn(forbidden, text)

    def test_comfyignore_excludes_closeout_development_harness(self):
        patterns = {
            line.strip()
            for line in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertTrue(
            {
                "scripts/",
                ".gitignore",
                ".pre-commit-config.yaml",
                "package.json",
                "package-lock.json",
                "playwright.config.mjs",
            }.issubset(patterns)
        )


if __name__ == "__main__":
    unittest.main()
