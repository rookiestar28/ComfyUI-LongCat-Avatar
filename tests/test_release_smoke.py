import copy
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from scripts import verify_comfy_object_info


ROOT = Path(__file__).resolve().parents[1]
CURRENT_CONTRACT = ROOT / "tests" / "fixtures" / "current_core_object_info_contract.json"
NODE_LIST = ROOT / "node_list.json"


def load_current_contract():
    return json.loads(CURRENT_CONTRACT.read_text(encoding="utf-8"))


def exact_object_info(contract):
    python_module = contract["package"]["python_module"]
    object_info = {}
    for node_id, expected in contract["nodes"].items():
        actual = {
            key: copy.deepcopy(value)
            for key, value in expected.items()
            if key != "input_type"
        }
        actual["python_module"] = python_module
        actual["input"] = {
            group: {
                name: [[] if input_kind == "COMBO" else input_kind, {}]
                for name, input_kind in zip(names, expected["input_type"][group], strict=True)
            }
            for group, names in expected["input_order"].items()
        }
        object_info[node_id] = actual
    return object_info


class ReleaseSmokeTests(unittest.TestCase):
    def test_current_core_contract_matches_public_node_inventory(self):
        contract = load_current_contract()
        node_list = json.loads(NODE_LIST.read_text(encoding="utf-8"))

        self.assertEqual(contract["schema_version"], 1)
        self.assertEqual(contract["core"]["version"], "0.31.0")
        self.assertEqual(set(contract["nodes"]), set(node_list))
        self.assertEqual(len(contract["nodes"]), 9)
        self.assertTrue(verify_comfy_object_info._valid_contract(contract, node_list))

    def test_loopback_reader_rejects_oversized_response(self):
        class OversizedResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def read(self, limit):
                return b"x" * limit

        with mock.patch.object(verify_comfy_object_info.urllib.request, "urlopen", return_value=OversizedResponse()):
            with self.assertRaisesRegex(ValueError, "too large"):
                verify_comfy_object_info._read_loopback_json(8188, "object_info", 1)

    def test_current_core_contract_accepts_exact_schema_identity_and_extensions(self):
        contract = load_current_contract()
        result = verify_comfy_object_info.evaluate_release(
            exact_object_info(contract),
            {node_id: None for node_id in contract["nodes"]},
            {"nodes": []},
            contract=contract,
            extensions=contract["package"]["extensions"],
            system_stats={"system": {"comfyui_version": contract["core"]["version"]}},
        )

        self.assertTrue(result["ok"])
        self.assertTrue(result["core_version_match"])
        self.assertEqual(result["unexpected_registered_nodes"], [])
        self.assertEqual(result["schema_mismatches"], [])
        self.assertEqual(result["invalid_python_module_nodes"], [])
        self.assertEqual(result["missing_extensions"], [])
        self.assertEqual(result["unexpected_extensions"], [])

    def test_current_core_contract_reports_schema_identity_extension_and_version_drift(self):
        contract = load_current_contract()
        object_info = exact_object_info(contract)
        object_info["LongCat_Video_SM_Model"]["input_order"]["required"].reverse()
        object_info["LongCat_Video_SM_Model"]["input"]["required"]["auto_download_missing_weights"][0] = "STRING"
        object_info["LongCat_Video_SM_Audio"]["python_module"] = "custom_nodes.wrong-package"
        object_info["LongCat_Unexpected"] = {}
        result = verify_comfy_object_info.evaluate_release(
            object_info,
            {node_id: None for node_id in contract["nodes"]},
            {"nodes": []},
            contract=contract,
            extensions=[],
            system_stats={"system": {"comfyui_version": "0.0.0"}},
        )

        self.assertFalse(result["ok"])
        self.assertFalse(result["core_version_match"])
        self.assertEqual(result["unexpected_registered_nodes"], ["LongCat_Unexpected"])
        self.assertEqual(
            result["schema_mismatches"],
            ["LongCat_Video_SM_Model:input_order", "LongCat_Video_SM_Model:input_type"],
        )
        self.assertEqual(result["invalid_python_module_nodes"], ["LongCat_Video_SM_Audio"])
        self.assertEqual(result["missing_extensions"], contract["package"]["extensions"])

    def test_current_core_contract_rejects_unexpected_package_extension(self):
        contract = load_current_contract()
        extensions = contract["package"]["extensions"] + [
            "/extensions/ComfyUI-LongCat-Avatar/unexpected.js"
        ]

        result = verify_comfy_object_info.evaluate_release(
            exact_object_info(contract),
            {node_id: None for node_id in contract["nodes"]},
            {"nodes": []},
            contract=contract,
            extensions=extensions,
            system_stats={"system": {"comfyui_version": contract["core"]["version"]}},
        )

        self.assertFalse(result["ok"])
        self.assertEqual(
            result["unexpected_extensions"],
            ["/extensions/ComfyUI-LongCat-Avatar/unexpected.js"],
        )

    def test_current_core_cli_rejects_non_string_extension_payload(self):
        contract = load_current_contract()
        local_payloads = [
            {node_id: None for node_id in contract["nodes"]},
            {"nodes": []},
            contract,
        ]
        host_payloads = [
            exact_object_info(contract),
            [{"invalid": "extension"}],
            {"system": {"comfyui_version": contract["core"]["version"]}},
        ]

        with mock.patch.object(verify_comfy_object_info, "_read_local_json", side_effect=local_payloads):
            with mock.patch.object(verify_comfy_object_info, "_read_loopback_json", side_effect=host_payloads):
                with contextlib.redirect_stderr(io.StringIO()):
                    exit_code = verify_comfy_object_info.main(["--contract", str(CURRENT_CONTRACT)])

        self.assertEqual(exit_code, 2)

    def test_current_core_cli_rejects_malformed_longcat_workflow_node(self):
        contract = load_current_contract()
        local_payloads = [
            {node_id: None for node_id in contract["nodes"]},
            {"nodes": [{"type": "LongCat_Video_SM_Model", "properties": None}]},
            contract,
        ]
        host_payloads = [
            exact_object_info(contract),
            contract["package"]["extensions"],
            {"system": {"comfyui_version": contract["core"]["version"]}},
        ]

        with mock.patch.object(verify_comfy_object_info, "_read_local_json", side_effect=local_payloads):
            with mock.patch.object(verify_comfy_object_info, "_read_loopback_json", side_effect=host_payloads):
                with contextlib.redirect_stderr(io.StringIO()):
                    exit_code = verify_comfy_object_info.main(["--contract", str(CURRENT_CONTRACT)])

        self.assertEqual(exit_code, 2)

    def test_release_evaluation_requires_all_registered_and_workflow_nodes(self):
        node_list = {"LongCat_A": None, "LongCat_B": "description"}
        workflow = {
            "nodes": [
                {"type": "LongCat_A", "properties": {"cnr_id": "comfyui-longcat-avatar", "ver": "1.2.3"}},
                {"type": "LongCat_B", "properties": {"cnr_id": "comfyui-longcat-avatar", "ver": "1.2.3"}},
                {"type": "LoadImage", "properties": {"cnr_id": "comfy-core"}},
            ]
        }

        result = verify_comfy_object_info.evaluate_release(
            {"LongCat_A": {}, "LongCat_B": {}, "LoadImage": {}},
            node_list,
            workflow,
        )

        self.assertIn("ok", result)
        self.assertTrue(result["ok"])
        self.assertEqual(result["missing_registered_nodes"], [])
        self.assertEqual(result["missing_workflow_nodes"], [])
        self.assertEqual(result["invalid_workflow_attribution"], [])

    def test_release_evaluation_reports_missing_node_and_bad_attribution(self):
        result = verify_comfy_object_info.evaluate_release(
            {"LongCat_A": {}},
            {"LongCat_A": None, "LongCat_B": None},
            {
                "nodes": [
                    {"type": "LongCat_B", "properties": {"cnr_id": "unknown", "ver": "0.2.0"}},
                ]
            },
        )

        self.assertFalse(result["ok"])
        self.assertEqual(result["missing_registered_nodes"], ["LongCat_B"])
        self.assertEqual(result["missing_workflow_nodes"], ["LongCat_B"])
        self.assertEqual(result["invalid_workflow_attribution"], ["LongCat_B"])


if __name__ == "__main__":
    unittest.main()
