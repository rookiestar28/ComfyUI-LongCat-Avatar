import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseCloseoutContractTests(unittest.TestCase):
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
