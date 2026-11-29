"""Static contract for the Avatar 1.6 browser spec.

The spec itself runs in real Chromium (``npm test``). These tests pin what it must keep covering, the same way
``test_browser_e2e_contract`` does for the first spec. They read code only, never a document.
"""

import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
E2E = REPO_ROOT / "tests" / "e2e"
SPEC = E2E / "avatar-v16.spec.mjs"
HELPER = E2E / "support" / "workflow-page.mjs"
OLD_SPEC = E2E / "current-frontend.spec.mjs"

REQUIRED_TITLES = (
    "loads the 1.6 workflow with its values and prompt payload",
    "offers all model cards and writes their modes to the workflow and the prompt",
    "exposes the two LoRA mix widgets with their schema bounds and sends edits to the prompt",
    "round-trips the 1.6 workflow through serialize and load",
    "reads the saved 1.5 workflow on the new schema without shifting any value",
    "selects and round-trips comfy-kitchen INT8 attention",
    "selects and round-trips the Avatar 1.6 companion asset source",
    "selects and round-trips a nested ConvRot DiT file",
    "Crop Preview on the 1.6 workflow submits only its Core preview sink",
)
REQUIRED_SPEC_STRINGS = (
    "longcat-avatar1.6.json",
    "longcat-avatar1.5.json",
    "official_v16_sharded",
    "official_v16_int8_sharded",
    "Official 1.6 INT8",
    "model_version",
    "avatar-v1.5",
    "avatar-v1.6",
    "lora_mix_steps",
    "lora_mix_alpha",
    "mask_frame_range",
    "comfy_kitchen_int8",
    "companion_asset_source",
    "comfyorg_dit_file",
    "comfyorg_v16_int8_convrot_single_file",
    "graphToPrompt",
    "loadGraphData",
    "partial_execution_targets",
    "page.screenshot",
    'from "./support/workflow-page.mjs"',
)
REQUIRED_HELPER_EXPORTS = (
    "export function readWorkflow",
    "export function longCatTypes",
    "export async function loadWorkflowPage",
    "export async function closeSocket",
    "Comfy.VueNodes.Enabled",
    "skipAssetScans",
    # The socket cleanup lives in the helper, where both specs can share it.
    "api.socket = null",
    'socket.close(1000, "Playwright test complete")',
)


def read(path):
    if not path.is_file():
        raise AssertionError(f"missing: {path.relative_to(REPO_ROOT).as_posix()}")
    return path.read_text(encoding="utf-8")


class Avatar16BrowserSpecContractTests(unittest.TestCase):
    def test_the_spec_and_its_helper_exist_next_to_the_first_spec(self):
        self.assertTrue(SPEC.is_file())
        self.assertTrue(HELPER.is_file())
        self.assertTrue(OLD_SPEC.is_file())

    def test_the_spec_has_exactly_the_required_tests(self):
        spec = read(SPEC)

        self.assertEqual(len(re.findall(r"^  test\(", spec, flags=re.MULTILINE)), len(REQUIRED_TITLES))
        for title in REQUIRED_TITLES:
            self.assertIn(f'"{title}"', spec)

    def test_the_spec_names_the_values_the_plan_requires(self):
        spec = read(SPEC)

        for expected in REQUIRED_SPEC_STRINGS:
            self.assertIn(expected, spec)

    def test_the_helper_exports_the_page_load_steps_and_the_socket_cleanup(self):
        helper = read(HELPER)

        for expected in REQUIRED_HELPER_EXPORTS:
            self.assertIn(expected, helper)

    def test_the_spec_stays_inside_the_repository_and_never_reaches_the_reference_tree(self):
        for path in (SPEC, HELPER):
            text = read(path)

            self.assertNotIn("reference/", text)
            self.assertNotIn('"reference"', text)
            self.assertNotIn("http://", text.replace("http://127.0.0.1", ""))

    def test_the_playwright_config_discovers_every_spec_and_the_first_spec_is_untouched_in_name(self):
        config = read(REPO_ROOT / "playwright.config.mjs")

        self.assertIn('testMatch: "**/*.spec.mjs"', config)
        self.assertIn("longcat-avatar1.5.json", read(OLD_SPEC))


if __name__ == "__main__":
    unittest.main()
