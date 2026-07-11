import unittest

from scripts import verify_comfy_object_info


class ReleaseSmokeTests(unittest.TestCase):
    def test_release_evaluation_requires_all_registered_and_workflow_nodes(self):
        node_list = {"LongCat_A": None, "LongCat_B": "description"}
        workflow = {
            "nodes": [
                {"type": "LongCat_A", "properties": {"cnr_id": "comfyui-longcat-avatar", "ver": "0.2.1"}},
                {"type": "LongCat_B", "properties": {"cnr_id": "comfyui-longcat-avatar", "ver": "0.2.1"}},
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
