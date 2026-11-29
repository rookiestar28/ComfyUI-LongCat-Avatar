"""Avatar 1.6 example workflow contract.

The 1.6 example is derived from the 1.5 example, so the two files differ only where the 1.6 model needs different
values; the accepted frontend's own widget readings were the oracle for those values when the file was made.
These tests pin that table exactly, the pairing between the model mode and
the audio model version, the public-safety rules for a shipped workflow, and the release audit and Registry
validator coverage of every shipped workflow (with seeded defects).
"""

import json
import re
import shutil
import tempfile
import tomllib
import unittest
import uuid
from pathlib import Path

from LongCat_Video.checkpoint_contract import model_type_for_checkpoint_source
from scripts.audit_release_archive import (
    EXPECTED_WORKFLOW_NODE_IDS,
    REQUIRED_ARCHIVE_PATHS,
    _validate_identity,
    audit_repository,
)
from scripts.validate_comfy_registry_metadata import validate_example_workflow, validate_repository
from tests.support.comfy_stubs import loaded_longcat_node_module


REPO_ROOT = Path(__file__).resolve().parents[1]
V15_NAME = "example_workflows/longcat-avatar1.5.json"
V16_NAME = "example_workflows/longcat-avatar1.6.json"
V15_PATH = REPO_ROOT / V15_NAME
V16_PATH = REPO_ROOT / V16_NAME
WIDGET_TYPES = ("COMBO", "INT", "FLOAT", "STRING", "BOOLEAN")
PACKAGE_NAME = "comfyui-longcat-avatar"
MODEL, SAMPLER, AUDIO = "LongCat_Video_SM_Model", "LongCat_Video_SM_Sampler", "LongCat_Video_SM_Audio"
# The only places where the 1.6 file differs from the 1.5 file (export metadata under ``extra`` is compared
# separately). Node ids: 1 is the Model node, 2 the Sampler, 22 the Audio Encode node.
DECLARED_DIFFERENCES = frozenset(
    {
        "id",
        "nodes.1.widgets_values.0",   # inference_weight_mode
        "nodes.1.widgets_values.4",   # lora
        "nodes.22.widgets_values.3",  # model_version (a new trailing widget)
        "nodes.2.widgets_values.8",   # mask_frame_range
        "nodes.2.widgets_values.13",  # lora_mix_steps (a new trailing widget)
        "nodes.2.widgets_values.14",  # lora_mix_alpha (a new trailing widget)
    }
)
_MISSING = object()


def read_text(path):
    return path.read_text(encoding="utf-8")


def load_workflow(path):
    if not path.is_file():
        raise AssertionError(f"the example workflow does not exist: {path.relative_to(REPO_ROOT).as_posix()}")
    return json.loads(read_text(path))


def node_of(workflow, node_type):
    return next(node for node in workflow["nodes"] if node["type"] == node_type)


def saved_value_positions(schema):
    """Position of each widget in a saved ``widgets_values`` list.

    Widgets are the schema inputs that draw a control. The frontend stores the seed widget's
    ``control_after_generate`` value right after the seed, so every later widget sits one position further.
    """
    positions, position = {}, 0
    for port in schema.inputs:
        if port.port_type not in WIDGET_TYPES:
            continue
        positions[port.name] = position
        position += 1
        if port.name == "seed":
            positions["control_after_generate"] = position
            position += 1
    return positions


def values_by_name(node, positions):
    return {name: node["widgets_values"][index] for name, index in positions.items() if index < len(node["widgets_values"])}


def differences(left, right, path=""):
    """Yield the paths where two JSON documents differ. Nodes are matched by id, not by position."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            yield from differences(left.get(key, _MISSING), right.get(key, _MISSING), f"{path}.{key}" if path else key)
    elif isinstance(left, list) and isinstance(right, list):
        for index in range(max(len(left), len(right))):
            yield from differences(
                left[index] if index < len(left) else _MISSING,
                right[index] if index < len(right) else _MISSING,
                f"{path}.{index}" if path else str(index),
            )
    elif left is _MISSING or right is _MISSING or left != right:
        yield path


def comparable(workflow):
    document = {key: value for key, value in workflow.items() if key != "extra"}
    document["nodes"] = {str(node["id"]): node for node in workflow["nodes"]}
    return document


def package_version():
    return tomllib.loads(read_text(REPO_ROOT / "pyproject.toml"))["project"]["version"]


class WorkflowFileTests(unittest.TestCase):
    def test_the_1_6_example_exists_and_is_written_in_the_1_5_file_format(self):
        for path in (V15_PATH, V16_PATH):
            with self.subTest(path=path.name):
                text = read_text(path) if path.is_file() else self.fail(f"missing: {path.name}")

                self.assertNotIn("\r", text)
                self.assertEqual(json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n", text)

    def test_the_two_examples_are_different_workflows_with_valid_ids(self):
        v15, v16 = load_workflow(V15_PATH), load_workflow(V16_PATH)

        self.assertNotEqual(v15["id"], v16["id"])
        self.assertEqual(str(uuid.UUID(v16["id"])), v16["id"])

    def test_the_1_6_example_keeps_the_1_5_graph_and_names_the_export_host(self):
        v15, v16 = load_workflow(V15_PATH), load_workflow(V16_PATH)

        self.assertEqual([node["id"] for node in v16["nodes"]], [node["id"] for node in v15["nodes"]])
        self.assertEqual(len(v16["nodes"]), 17)
        self.assertEqual(len(v16["links"]), 15)
        self.assertEqual(len(v16["groups"]), 5)
        self.assertEqual(v16["extra"]["frontendVersion"], "1.50.3")
        self.assertEqual(v16["extra"]["frontendVersion"], v15["extra"]["frontendVersion"])

    def test_the_1_5_example_still_has_its_1_5_values(self):
        v15 = load_workflow(V15_PATH)

        self.assertEqual(node_of(v15, MODEL)["widgets_values"][0], "official_sharded")
        self.assertEqual(node_of(v15, AUDIO)["widgets_values"], [25, "para", ""])
        self.assertEqual(len(node_of(v15, SAMPLER)["widgets_values"]), 13)
        self.assertEqual(node_of(v15, SAMPLER)["widgets_values"][8], 5)

    def test_public_workflow_files_carry_no_internal_markers_or_local_media(self):
        forbidden = (".planning", "reference/", ".sessions", "/mnt/", "/home/", "LCA-", "C:\\\\", "B:\\\\")
        for path in (V15_PATH, V16_PATH):
            with self.subTest(path=path.name):
                text = read_text(path) if path.is_file() else self.fail(f"missing: {path.name}")
                workflow = json.loads(text)

                for token in forbidden:
                    self.assertNotIn(token, text)
                self.assertIsNone(re.search(r"[A-Za-z]:\\\\", text))
                self.assertEqual(node_of(workflow, "LoadImage")["widgets_values"][0], "")
                self.assertEqual(node_of(workflow, "LoadAudio")["widgets_values"][0], "")

    def test_every_longcat_node_carries_the_package_identity_and_version(self):
        for path in (V15_PATH, V16_PATH):
            with self.subTest(path=path.name):
                workflow = load_workflow(path)
                longcat = [node for node in workflow["nodes"] if node["type"].startswith("LongCat_")]

                self.assertEqual({node["type"] for node in longcat}, EXPECTED_WORKFLOW_NODE_IDS)
                for node in longcat:
                    self.assertEqual(node["properties"]["cnr_id"], PACKAGE_NAME)
                    self.assertEqual(node["properties"]["ver"], package_version())


class DeclaredDifferenceTests(unittest.TestCase):
    def test_the_1_6_example_differs_from_the_1_5_example_only_where_declared(self):
        found = set(differences(comparable(load_workflow(V15_PATH)), comparable(load_workflow(V16_PATH))))

        self.assertEqual(found, set(DECLARED_DIFFERENCES))

    def test_the_difference_finder_sees_a_changed_value_a_new_value_and_a_removed_node(self):
        # Guards the finder itself: an empty result must mean "no difference", not "blind".
        base = load_workflow(V15_PATH)
        changed = json.loads(json.dumps(base))
        node_of(changed, SAMPLER)["widgets_values"][5] = 2
        node_of(changed, SAMPLER)["widgets_values"].append(0.5)
        changed["nodes"] = [node for node in changed["nodes"] if node["id"] != 43]

        self.assertEqual(
            set(differences(comparable(base), comparable(changed))),
            {"nodes.2.widgets_values.5", "nodes.2.widgets_values.13", "nodes.43"},
        )


class NodeValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with loaded_longcat_node_module() as node_module:
            cls.modes = list(node_module.INFERENCE_WEIGHT_MODES)
            cls.model_positions = saved_value_positions(node_module.LongCat_Video_SM_Model.define_schema())
            cls.audio_schema = node_module.LongCat_Video_SM_Audio.define_schema()
            cls.audio_positions = saved_value_positions(cls.audio_schema)
            cls.sampler_schema = node_module.LongCat_Video_SM_Sampler.define_schema()
            cls.sampler_positions = saved_value_positions(cls.sampler_schema)

    def test_the_saved_positions_come_from_the_schema_and_are_the_documented_ones(self):
        self.assertEqual(
            self.model_positions,
            {"inference_weight_mode": 0, "attention_mode": 1, "auto_download_missing_weights": 2, "vae": 3, "lora": 4, "companion_asset_source": 5, "comfyorg_dit_file": 6},
        )
        self.assertEqual(self.audio_positions, {"save_fps": 0, "audio_type": 1, "p_box": 2, "model_version": 3})
        self.assertEqual(self.sampler_positions["mask_frame_range"], 8)
        self.assertEqual((self.sampler_positions["lora_mix_steps"], self.sampler_positions["lora_mix_alpha"]), (13, 14))

    def test_the_model_node_uses_the_official_1_6_int8_mode_and_the_official_lora_pair(self):
        v15_values = values_by_name(node_of(load_workflow(V15_PATH), MODEL), self.model_positions)
        values = values_by_name(node_of(load_workflow(V16_PATH), MODEL), self.model_positions)

        self.assertEqual(values["inference_weight_mode"], "official_v16_int8_sharded")
        self.assertIn(values["inference_weight_mode"], self.modes)
        # A 1.6 mode takes its LoRA pair from the checkpoint, so the example selects none.
        self.assertEqual(values["lora"], "none")
        for name in ("attention_mode", "auto_download_missing_weights", "vae"):
            self.assertEqual(values[name], v15_values[name])

    def test_the_audio_node_prepares_audio_for_avatar_1_6(self):
        values = values_by_name(node_of(load_workflow(V16_PATH), AUDIO), self.audio_positions)
        version_port = next(port for port in self.audio_schema.inputs if port.name == "model_version")

        self.assertEqual(values, {"save_fps": 25, "audio_type": "para", "p_box": "", "model_version": "avatar-v1.6"})
        self.assertIn(values["model_version"], list(version_port.options))

    def test_the_sampler_has_the_1_6_values_and_the_schema_default_mix(self):
        values = values_by_name(node_of(load_workflow(V16_PATH), SAMPLER), self.sampler_positions)
        steps = next(port for port in self.sampler_schema.inputs if port.name == "lora_mix_steps")
        alpha = next(port for port in self.sampler_schema.inputs if port.name == "lora_mix_alpha")

        self.assertEqual(len(node_of(load_workflow(V16_PATH), SAMPLER)["widgets_values"]), 15)
        self.assertEqual(
            {name: values[name] for name in values if name not in ("seed",)},
            {
                "stage_1": "ai2v", "resolution": "480p", "control_after_generate": "randomize", "steps": 8,
                "text_guidance_scale": 1, "audio_guidance_scale": 1, "ref_img_index": 12, "mask_frame_range": 0,
                "block_num": 0, "mux_audio_path": "", "offload_device": "cuda", "debug_mode": False,
                "lora_mix_steps": 4, "lora_mix_alpha": 1,
            },
        )
        self.assertIsInstance(values["seed"], int)
        self.assertEqual((values["lora_mix_steps"], values["lora_mix_alpha"]), (steps.default, alpha.default))

    def test_the_model_mode_and_the_audio_model_version_name_the_same_avatar_version_in_both_examples(self):
        version_port = next(port for port in self.audio_schema.inputs if port.name == "model_version")
        for path in (V15_PATH, V16_PATH):
            with self.subTest(path=path.name):
                workflow = load_workflow(path)
                mode = values_by_name(node_of(workflow, MODEL), self.model_positions)["inference_weight_mode"]
                audio = values_by_name(node_of(workflow, AUDIO), self.audio_positions)
                # A saved 3-value Audio node has no ``model_version`` and reads the schema default.
                version = audio.get("model_version", version_port.default)

                self.assertEqual(model_type_for_checkpoint_source(mode), version)

    def test_the_pairing_rule_would_flag_a_1_6_model_fed_by_a_default_audio_encode(self):
        version_port = next(port for port in self.audio_schema.inputs if port.name == "model_version")

        self.assertNotEqual(model_type_for_checkpoint_source("official_v16_int8_sharded"), version_port.default)
        self.assertEqual(model_type_for_checkpoint_source("official_int8_sharded"), version_port.default)


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _seed_workflow(mutate):
    """The 1.5 example, changed by ``mutate``, as text. It stands in for a 1.6 file so the seeded cases do not
    depend on whether the real 1.6 file exists yet."""
    workflow = json.loads(read_text(V15_PATH))
    mutate(workflow)
    return json.dumps(workflow, indent=2, ensure_ascii=False) + "\n"


def _drop_audio_node(workflow):
    workflow["nodes"] = [node for node in workflow["nodes"] if node["type"] != AUDIO]


def _mix_the_version(workflow):
    node_of(workflow, SAMPLER)["properties"]["ver"] = "9.9.9"


def _drop_attribution(workflow):
    del node_of(workflow, MODEL)["properties"]["cnr_id"]


def _add_internal_path(workflow):
    node_of(workflow, "Note")["widgets_values"][0] = "see .planning/private.md"


def _other_version_everywhere(workflow):
    for node in workflow["nodes"]:
        if node["type"].startswith("LongCat_"):
            node["properties"]["ver"] = "9.9.9"


# (label, change, the checkers that must reject it). The audit owns the node subset and the version identity
# across every shipped workflow; the validator owns the package attribution, the version and the path markers.
SEEDED_DEFECTS = (
    ("a missing LongCat node type", _drop_audio_node, ("audit",)),
    ("a mixed node version", _mix_the_version, ("audit", "validator")),
    ("a different version in every node", _other_version_everywhere, ("audit", "validator")),
    ("a missing package attribution", _drop_attribution, ("validator",)),
    ("an internal path marker", _add_internal_path, ("validator",)),
)


class AuditAndValidatorCoverageTests(unittest.TestCase):
    def _identity_root(self, directory, v16_text):
        root = Path(directory)
        _copy(REPO_ROOT / "node_list.json", root / "node_list.json")
        _copy(V15_PATH, root / V15_NAME)
        (root / V16_NAME).parent.mkdir(parents=True, exist_ok=True)
        (root / V16_NAME).write_text(v16_text, encoding="utf-8", newline="\n")
        return root

    def _registry_root(self, directory, v16_text):
        root = self._identity_root(directory, v16_text)
        # Every file the validator reads: the project metadata, the dependency list it must match, the license
        # file and icon the metadata points to, the ignore list, and the publish workflow.
        for name in (
            "pyproject.toml", "requirements.txt", "LICENSE", "LongCat_Video/assets/longcat-video_logo.svg",
            ".comfyignore", "node_list.json", ".github/workflows/publish.yml",
        ):
            _copy(REPO_ROOT / name, root / name)
        return root

    def test_the_release_audit_requires_both_example_workflows(self):
        self.assertIn(V15_NAME, REQUIRED_ARCHIVE_PATHS)
        self.assertIn(V16_NAME, REQUIRED_ARCHIVE_PATHS)

    def test_the_audit_names_a_missing_1_6_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._identity_root(directory, _seed_workflow(lambda workflow: None))
            _, _, _, errors = _validate_identity(root, REQUIRED_ARCHIVE_PATHS - {V16_NAME})

        self.assertTrue(any("missing required archive paths" in error and "1.6" in error for error in errors), errors)

    def test_the_audit_accepts_an_intact_pair_and_rejects_each_seeded_defect_in_the_1_6_file(self):
        entries = REQUIRED_ARCHIVE_PATHS | {V16_NAME}
        with tempfile.TemporaryDirectory() as directory:
            root = self._identity_root(directory, _seed_workflow(lambda workflow: None))
            nodes, workflow_nodes, version, errors = _validate_identity(root, entries)

        self.assertEqual((errors, nodes, workflow_nodes, version), ([], 9, 8, package_version()))
        for label, mutate, checkers in SEEDED_DEFECTS:
            if "audit" not in checkers:
                continue
            with self.subTest(defect=label), tempfile.TemporaryDirectory() as directory:
                root = self._identity_root(directory, _seed_workflow(mutate))
                _, _, _, errors = _validate_identity(root, entries)

                self.assertTrue(errors, f"the audit accepted {label} in the 1.6 file")

    def test_the_audit_keeps_the_counts_and_version_for_the_real_repository(self):
        report = audit_repository(REPO_ROOT)

        self.assertEqual(report.errors, ())
        self.assertIn(V15_NAME, report.entries)
        self.assertIn(V16_NAME, report.entries)
        self.assertEqual(report.registered_node_count, 9)
        self.assertEqual(report.workflow_longcat_node_count, 8)
        self.assertEqual(report.workflow_version, package_version())

    def test_the_registry_validator_accepts_an_intact_pair_and_rejects_each_seeded_defect_in_the_1_6_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._registry_root(directory, _seed_workflow(lambda workflow: None))

            self.assertEqual(validate_repository(root, require_finalized=True), [])
        for label, mutate, checkers in SEEDED_DEFECTS:
            if "validator" not in checkers:
                continue
            with self.subTest(defect=label), tempfile.TemporaryDirectory() as directory:
                root = self._registry_root(directory, _seed_workflow(mutate))
                errors = validate_repository(root, require_finalized=True)

                self.assertTrue(errors, f"the validator accepted {label} in the 1.6 file")

    def test_the_audit_checks_an_extra_example_workflow_that_the_candidate_lists(self):
        extra = "example_workflows/longcat-avatar9.9.json"
        entries = REQUIRED_ARCHIVE_PATHS | {extra}
        with tempfile.TemporaryDirectory() as directory:
            root = self._identity_root(directory, _seed_workflow(lambda workflow: None))
            (root / extra).write_text(_seed_workflow(lambda workflow: None), encoding="utf-8", newline="\n")
            _, _, _, errors = _validate_identity(root, entries)

            self.assertEqual(errors, [])
            (root / extra).write_text(_seed_workflow(_drop_audio_node), encoding="utf-8", newline="\n")
            _, _, _, errors = _validate_identity(root, entries)

        self.assertTrue(any(error.startswith(f"{extra}: ") for error in errors), errors)

    def test_each_audit_error_names_the_example_file_that_has_the_defect(self):
        for label, mutate in (("a missing LongCat node type", _drop_audio_node), ("a mixed node version", _mix_the_version)):
            with self.subTest(defect=label), tempfile.TemporaryDirectory() as directory:
                root = self._identity_root(directory, _seed_workflow(mutate))
                _, _, _, errors = _validate_identity(root, REQUIRED_ARCHIVE_PATHS)

                self.assertTrue(any(error.startswith(f"{V16_NAME}: ") for error in errors), errors)

    def test_the_registry_validator_reports_a_missing_1_6_workflow_by_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._registry_root(directory, _seed_workflow(lambda workflow: None))
            (root / V16_NAME).unlink()
            errors = validate_repository(root, require_finalized=True)

        self.assertIn(f"{V16_PATH.name}: The public LongCat workflow is required.", errors)

    def test_the_registry_validator_checks_an_extra_example_workflow_and_names_the_file(self):
        extra = "longcat-avatar9.9.json"
        with tempfile.TemporaryDirectory() as directory:
            root = self._registry_root(directory, _seed_workflow(lambda workflow: None))
            (root / "example_workflows" / extra).write_text(_seed_workflow(lambda workflow: None), encoding="utf-8", newline="\n")

            self.assertEqual(validate_repository(root, require_finalized=True), [])
            (root / "example_workflows" / extra).write_text(_seed_workflow(_drop_attribution), encoding="utf-8", newline="\n")
            errors = validate_repository(root, require_finalized=True)

        self.assertTrue(errors and all(error.startswith(f"{extra}: ") for error in errors), errors)

    def test_the_registry_validator_still_reports_the_1_5_file_by_itself(self):
        # Pin: the single-file check the validator already had keeps working on its own.
        with tempfile.TemporaryDirectory() as directory:
            root = self._registry_root(directory, _seed_workflow(lambda workflow: None))
            broken = json.loads(read_text(V15_PATH))
            _drop_attribution(broken)
            (root / V15_NAME).write_text(json.dumps(broken, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

            self.assertTrue(validate_repository(root, require_finalized=True))
        self.assertEqual(validate_example_workflow(V15_PATH, expected_version=package_version()), [])


if __name__ == "__main__":
    unittest.main()
