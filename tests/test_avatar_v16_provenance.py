"""Avatar 1.5 provenance characterization and Avatar 1.6 provenance, manifest, download and verifier tests.

The ``*Characterization*`` classes pin the recorded Avatar 1.5 and text-encoder provenance as it was before
Avatar 1.6 was added; they pass on the unmodified base and must stay green unchanged. The expected Avatar 1.6
values come from the read-only live API readback taken at the pinned revision, not from the code under test.
"""

import contextlib
import fnmatch
import hashlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from LongCat_Video import checkpoint_contract
from LongCat_Video.checkpoint_contract import (
    OFFICIAL_INT8_SHARDED,
    OFFICIAL_SHARDED,
    build_download_manifest,
    build_text_encoder_download_manifest,
    download_missing_checkpoint_assets,
    inspect_checkpoint_source,
)
from LongCat_Video.official_asset_provenance import OFFICIAL_ASSET_PROVENANCE
from scripts import verify_official_asset_provenance as verifier


OLD_ROLES = ("official_sharded", "official_int8_sharded", "official_longcat_text_encoder")
NEW_ROLES = ("official_v16_sharded", "official_v16_int8_sharded")
OLD_PROVENANCE_SHA256 = "cc35e05fc5045832ac5a53d2f7ad3942bf506b6414e84734665d09f35de4d4ee"  # pragma: allowlist secret
OLD_RECORDED_REPORT_SHA256 = "ffa6c8ebb2ceeade26302ee36f67287c00ab419a4c30116556790ba2bd357ea1"  # pragma: allowlist secret
V16_PROVENANCE_SHA256 = "129aaa51db0c0b8b60f98fe61ac3c2921c38f1459b8d972e7e20b7706cba3cba"  # pragma: allowlist secret
V16_REPO_ID = "meituan-longcat/LongCat-Video-Avatar-1.6"
V16_REVISION = "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"  # pragma: allowlist secret
V16_SHARDED_PATTERNS = (
    "base_model/config.json",
    "base_model/diffusion_pytorch_model.safetensors.index.json",
    "base_model/diffusion_pytorch_model-*.safetensors",
    "scheduler/*",
    "loraA/lora.safetensors",
    "loraB/lora.safetensors",
)
V16_INT8_PATTERNS = (
    "base_model_int8/config.json",
    "base_model_int8/quantization_config.json",
    "base_model_int8/quantized_model.safetensors.index.json",
    "base_model_int8/quantized_model-*.safetensors",
    "scheduler/*",
    "loraA/lora.safetensors",
    "loraB/lora.safetensors",
)
REAL_GETSIZE = os.path.getsize
INDEX_SHARDS = {
    "base_model/diffusion_pytorch_model.safetensors.index.json": "diffusion_pytorch_model-00001-of-00006.safetensors",
    "base_model_int8/quantized_model.safetensors.index.json": "quantized_model-00001-of-00004.safetensors",
    "text_encoder/model.safetensors.index.json": "model-00001-of-00005.safetensors",
}


def _new(module, name):
    try:
        return getattr(module, name)
    except AttributeError:
        raise AssertionError(f"{module.__name__}.{name} is not defined yet") from None


def _canonical_provenance_sha256(roles):
    payload = []
    for role in sorted(roles):
        provenance = OFFICIAL_ASSET_PROVENANCE[role]
        payload.append(
            {
                "asset_role": provenance.asset_role,
                "repo_id": provenance.repo_id,
                "revision": provenance.revision,
                "allow_patterns": list(provenance.allow_patterns),
                "content": [[e.path, e.size, e.git_oid, e.lfs_sha256] for e in provenance.content],
            }
        )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _canonical_report_sha256(report, roles):
    subset = sorted(
        (asset for asset in report["assets"] if asset["asset_role"] in roles),
        key=lambda asset: asset["asset_role"],
    )
    return hashlib.sha256(json.dumps(subset, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _write_fake_snapshot(manifest, *, skip=()):
    for entry in manifest.provenance.content:
        if entry.path in skip:
            continue
        path = Path(manifest.local_dir, entry.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shard = INDEX_SHARDS.get(entry.path)
        path.write_text('{"weight_map":{"layer.weight":"' + shard + '"}}' if shard else "test", encoding="utf-8")


def _recorded_size(path, manifest, *, overrides=None):
    normalized = os.path.normcase(os.path.realpath(path))
    for entry in manifest.provenance.content:
        expected = os.path.normcase(os.path.realpath(os.path.join(manifest.local_dir, entry.path)))
        if normalized == expected:
            return (overrides or {}).get(entry.path, entry.size)
    return REAL_GETSIZE(path)


def _remote_tree_for_repo(repo_id):
    entries = {}
    for provenance in OFFICIAL_ASSET_PROVENANCE.values():
        if provenance.repo_id != repo_id:
            continue
        for entry in provenance.content:
            entries[entry.path] = {
                "type": "file",
                "path": entry.path,
                "size": entry.size,
                "oid": entry.git_oid,
                **({"lfs": {"oid": entry.lfs_sha256}} if entry.lfs_sha256 else {}),
            }
    return list(entries.values())


def _fake_fetch(*, heads=None, edit_tree=None, calls=None):
    revisions_by_repo = {p.repo_id: p.revision for p in OFFICIAL_ASSET_PROVENANCE.values()}

    def fetch(url, timeout):
        if calls is not None:
            calls.append((url, timeout))
        if not url.startswith("https://huggingface.co/"):
            raise AssertionError(f"unapproved origin: {url}")
        for repo_id, revision in revisions_by_repo.items():
            head = (heads or {}).get(repo_id, revision)
            if f"/api/models/{repo_id}/revision/main" in url:
                return {"sha": head}
            if f"/api/models/{repo_id}/tree/{head}" in url:
                tree = _remote_tree_for_repo(repo_id)
                return edit_tree(repo_id, tree) if edit_tree else tree
        for index_path, shard in INDEX_SHARDS.items():
            if f"/{index_path}?download=false" in url:
                return {"weight_map": {"layer.weight": shard}}
        raise AssertionError(f"unexpected verifier URL shape: {url}")

    return fetch


class Avatar15ProvenanceCharacterizationTests(unittest.TestCase):
    def test_recorded_avatar_v15_and_text_encoder_provenance_is_unchanged(self):
        self.assertEqual(_canonical_provenance_sha256(OLD_ROLES), OLD_PROVENANCE_SHA256)

    def test_avatar_v15_manifests_keep_repository_revision_patterns_and_folder(self):
        expected = {
            OFFICIAL_SHARDED: (
                "base_model/config.json",
                "base_model/diffusion_pytorch_model.safetensors.index.json",
                "base_model/diffusion_pytorch_model-*.safetensors",
                "scheduler/*",
                "lora/dmd_lora.safetensors",
            ),
            OFFICIAL_INT8_SHARDED: (
                "base_model_int8/config.json",
                "base_model_int8/quantization_config.json",
                "base_model_int8/quantized_model.safetensors.index.json",
                "base_model_int8/quantized_model-*.safetensors",
                "scheduler/*",
                "lora/dmd_lora.safetensors",
            ),
        }
        with tempfile.TemporaryDirectory() as models_dir:
            for source, patterns in expected.items():
                with self.subTest(source=source):
                    manifest = build_download_manifest(source, models_dir)

                    self.assertEqual(manifest.repo_id, "meituan-longcat/LongCat-Video-Avatar-1.5")
                    self.assertEqual(manifest.revision, "92016c71d5d318d0f5d84e4db30015a571484ab6")  # pragma: allowlist secret
                    self.assertEqual(manifest.model_dir_name, "LongCat-Video-Avatar-1.5")
                    self.assertEqual(manifest.allow_patterns, patterns)
                    self.assertEqual(manifest.local_dir, os.path.abspath(os.path.join(models_dir, "LongCat-Video-Avatar-1.5")))
                    self.assertIs(manifest.provenance, OFFICIAL_ASSET_PROVENANCE[source])
            text = build_text_encoder_download_manifest(models_dir)
            self.assertEqual(text.model_dir_name, "LongCat-Video")
            self.assertEqual(text.allow_patterns, ("tokenizer/*", "text_encoder/*"))

    def test_offline_verifier_report_for_the_recorded_roles_is_unchanged(self):
        report = verifier.build_recorded_report()

        self.assertTrue(report["ok"])
        self.assertFalse(report["network_used"])
        self.assertEqual(_canonical_report_sha256(report, OLD_ROLES), OLD_RECORDED_REPORT_SHA256)

    def test_verifier_tables_for_the_recorded_roles_are_unchanged(self):
        self.assertEqual(
            verifier._semantic_required_paths("official_sharded"),
            (
                "base_model/config.json",
                "base_model/diffusion_pytorch_model.safetensors.index.json",
                "scheduler/scheduler_config.json",
                "lora/dmd_lora.safetensors",
            ),
        )
        self.assertEqual(
            verifier._semantic_required_paths("official_int8_sharded"),
            (
                "base_model_int8/config.json",
                "base_model_int8/quantization_config.json",
                "base_model_int8/quantized_model.safetensors.index.json",
                "scheduler/scheduler_config.json",
                "lora/dmd_lora.safetensors",
            ),
        )
        self.assertEqual(
            verifier._index_path("official_sharded"), "base_model/diffusion_pytorch_model.safetensors.index.json"
        )
        self.assertEqual(
            verifier._index_path("official_int8_sharded"), "base_model_int8/quantized_model.safetensors.index.json"
        )
        with self.assertRaisesRegex(ValueError, "unknown official asset role"):
            verifier._semantic_required_paths("bogus")


class Avatar16ProvenanceTests(unittest.TestCase):
    def test_roles_are_registered_next_to_the_recorded_ones_in_a_read_only_mapping(self):
        self.assertEqual(set(OFFICIAL_ASSET_PROVENANCE), set(OLD_ROLES) | set(NEW_ROLES))
        with self.assertRaises(TypeError):
            OFFICIAL_ASSET_PROVENANCE["other"] = OFFICIAL_ASSET_PROVENANCE["official_v16_sharded"]

    def test_pins_patterns_and_entry_counts(self):
        sharded = OFFICIAL_ASSET_PROVENANCE["official_v16_sharded"]
        int8 = OFFICIAL_ASSET_PROVENANCE["official_v16_int8_sharded"]

        for provenance in (sharded, int8):
            self.assertEqual(provenance.repo_id, V16_REPO_ID)
            self.assertEqual(provenance.revision, V16_REVISION)
            self.assertRegex(provenance.revision, r"^[0-9a-f]{40}$")
        self.assertEqual(sharded.allow_patterns, V16_SHARDED_PATTERNS)
        self.assertEqual(int8.allow_patterns, V16_INT8_PATTERNS)
        self.assertEqual((len(sharded.content), len(int8.content)), (11, 10))
        self.assertEqual(_new(checkpoint_contract, "OFFICIAL_AVATAR_V16_REPO_ID"), V16_REPO_ID)
        self.assertEqual(_new(checkpoint_contract, "OFFICIAL_AVATAR_V16_REVISION"), V16_REVISION)

    def test_content_equals_the_live_readback_at_the_pinned_revision(self):
        self.assertEqual(_canonical_provenance_sha256(NEW_ROLES), V16_PROVENANCE_SHA256)

    def test_content_and_patterns_are_consistent_and_do_not_cross_the_bf16_and_int8_folders(self):
        for role, forbidden_prefix in (("official_v16_sharded", "base_model_int8/"), ("official_v16_int8_sharded", "base_model/")):
            with self.subTest(role=role):
                provenance = OFFICIAL_ASSET_PROVENANCE[role]
                paths = [entry.path for entry in provenance.content]

                self.assertEqual(len(paths), len(set(paths)))
                for path in paths:
                    self.assertTrue(any(fnmatch.fnmatchcase(path, pattern) for pattern in provenance.allow_patterns), path)
                    self.assertFalse(path.startswith(forbidden_prefix), path)
                for pattern in provenance.allow_patterns:
                    self.assertTrue(any(fnmatch.fnmatchcase(path, pattern) for path in paths), pattern)
                self.assertIn("loraA/lora.safetensors", paths)
                self.assertIn("loraB/lora.safetensors", paths)
                self.assertIn("scheduler/scheduler_config.json", paths)

    def test_lora_and_scheduler_entries(self):
        for role in NEW_ROLES:
            with self.subTest(role=role):
                by_path = {entry.path: entry for entry in OFFICIAL_ASSET_PROVENANCE[role].content}

                for lora in ("loraA/lora.safetensors", "loraB/lora.safetensors"):
                    self.assertEqual(by_path[lora].size, 2523077984)
                    self.assertRegex(by_path[lora].lfs_sha256, r"^[0-9a-f]{64}$")
                self.assertNotEqual(by_path["loraA/lora.safetensors"].lfs_sha256, by_path["loraB/lora.safetensors"].lfs_sha256)
                scheduler = by_path["scheduler/scheduler_config.json"]
                self.assertEqual(scheduler.size, 213)
                self.assertEqual(scheduler.git_oid, "a11b9a003af3c9e300f1857df3acc660dafeec0f")  # pragma: allowlist secret
                self.assertIsNone(scheduler.lfs_sha256)

    def test_recorded_entries_are_immutable_and_public_safe(self):
        for role in NEW_ROLES:
            provenance = OFFICIAL_ASSET_PROVENANCE[role]
            with self.assertRaises(FrozenInstanceError):
                provenance.revision = "main"
            for entry in provenance.content:
                self.assertFalse(os.path.isabs(entry.path))
                self.assertNotIn("..", Path(entry.path).parts)
                self.assertGreater(entry.size, 0)
                self.assertRegex(entry.git_oid, r"^[0-9a-f]{40}$")

    def test_manifests_follow_the_mode_to_the_avatar_v16_folder(self):
        with tempfile.TemporaryDirectory() as models_dir:
            for source, role, patterns in (
                (_new(checkpoint_contract, "OFFICIAL_V16_SHARDED"), "official_v16_sharded", V16_SHARDED_PATTERNS),
                (_new(checkpoint_contract, "OFFICIAL_V16_INT8_SHARDED"), "official_v16_int8_sharded", V16_INT8_PATTERNS),
            ):
                with self.subTest(source=source):
                    manifest = build_download_manifest(source, models_dir)

                    self.assertEqual(manifest.repo_id, V16_REPO_ID)
                    self.assertEqual(manifest.revision, V16_REVISION)
                    self.assertEqual(manifest.model_dir_name, "LongCat-Video-Avatar-1.6")
                    self.assertEqual(manifest.allow_patterns, patterns)
                    self.assertEqual(manifest.local_dir, os.path.abspath(os.path.join(models_dir, "LongCat-Video-Avatar-1.6")))
                    self.assertIs(manifest.provenance, OFFICIAL_ASSET_PROVENANCE[role])
                    self.assertTrue(all(pattern != "*" for pattern in manifest.allow_patterns))

    def test_manifest_builder_still_exposes_no_repository_revision_or_pattern_override(self):
        import inspect

        parameters = inspect.signature(build_download_manifest).parameters

        self.assertEqual(set(parameters), {"source_kind", "models_dir", "model_dir_name"})
        self.assertIsNone(parameters["model_dir_name"].default)

    def test_manifest_rejects_a_target_outside_the_model_root(self):
        with tempfile.TemporaryDirectory() as models_dir:
            with self.assertRaisesRegex(ValueError, "download target"):
                build_download_manifest(
                    _new(checkpoint_contract, "OFFICIAL_V16_SHARDED"), models_dir, model_dir_name="../escape"
                )
            with self.assertRaisesRegex(ValueError, "empty model directory name"):
                build_download_manifest(
                    _new(checkpoint_contract, "OFFICIAL_V16_SHARDED"), models_dir, model_dir_name=""
                )


class Avatar16DownloadTests(unittest.TestCase):
    def setUp(self):
        self.sources = (
            _new(checkpoint_contract, "OFFICIAL_V16_SHARDED"),
            _new(checkpoint_contract, "OFFICIAL_V16_INT8_SHARDED"),
        )

    def test_a_complete_download_passes_and_calls_the_downloader_with_the_pinned_arguments(self):
        for source in self.sources:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as models_dir:
                calls = []
                manifest = build_download_manifest(source, models_dir)

                def fake_snapshot_download(**kwargs):
                    calls.append(kwargs)
                    _write_fake_snapshot(manifest)
                    return kwargs["local_dir"]

                with patch(
                    "LongCat_Video.checkpoint_contract.os.path.getsize",
                    side_effect=lambda path: _recorded_size(path, manifest),
                ):
                    result = download_missing_checkpoint_assets(manifest, snapshot_download=fake_snapshot_download)

                self.assertEqual(result.local_dir, manifest.local_dir)
                self.assertEqual(
                    calls,
                    [
                        {
                            "repo_id": V16_REPO_ID,
                            "revision": V16_REVISION,
                            "allow_patterns": manifest.allow_patterns,
                            "local_dir": manifest.local_dir,
                            "local_files_only": False,
                        }
                    ],
                )
                self.assertTrue(inspect_checkpoint_source(source, manifest.local_dir).is_complete)

    def test_a_download_without_either_lora_is_not_reported_as_success(self):
        for source in self.sources:
            for lora in ("loraA/lora.safetensors", "loraB/lora.safetensors"):
                with self.subTest(source=source, missing=lora), tempfile.TemporaryDirectory() as models_dir:
                    manifest = build_download_manifest(source, models_dir)

                    def fake_snapshot_download(**kwargs):
                        _write_fake_snapshot(manifest, skip=(lora,))
                        return kwargs["local_dir"]

                    with patch(
                        "LongCat_Video.checkpoint_contract.os.path.getsize",
                        side_effect=lambda path: _recorded_size(path, manifest),
                    ):
                        with self.assertRaisesRegex(FileNotFoundError, lora):
                            download_missing_checkpoint_assets(manifest, snapshot_download=fake_snapshot_download)

    def test_a_truncated_lora_is_rejected_by_its_recorded_size(self):
        for source in self.sources:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as models_dir:
                manifest = build_download_manifest(source, models_dir)

                def fake_snapshot_download(**kwargs):
                    _write_fake_snapshot(manifest)
                    return kwargs["local_dir"]

                with patch(
                    "LongCat_Video.checkpoint_contract.os.path.getsize",
                    side_effect=lambda path: _recorded_size(
                        path, manifest, overrides={"loraB/lora.safetensors": 3}
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "invalid size: loraB/lora.safetensors"):
                        download_missing_checkpoint_assets(manifest, snapshot_download=fake_snapshot_download)

    def test_a_directory_outside_the_approved_target_is_rejected(self):
        for source in self.sources:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as models_dir, tempfile.TemporaryDirectory() as outside:
                manifest = build_download_manifest(source, models_dir)

                with self.assertRaisesRegex(ValueError, "download result"):
                    download_missing_checkpoint_assets(manifest, snapshot_download=lambda **_kwargs: outside)

    def test_tampered_manifests_are_rejected_before_the_downloader_runs(self):
        for source in self.sources:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as models_dir:
                calls = []
                manifest = build_download_manifest(source, models_dir)
                tampered = {
                    "repo": replace(manifest, repo_id="attacker/arbitrary-model"),
                    "revision": replace(manifest, revision="main"),
                    "patterns": replace(manifest, allow_patterns=("*",)),
                    "older_provenance": replace(
                        manifest, provenance=OFFICIAL_ASSET_PROVENANCE["official_sharded"]
                    ),
                    "source_kind": replace(manifest, source_kind="official_sharded"),
                }
                for name, candidate in tampered.items():
                    with self.subTest(tampered=name):
                        with self.assertRaisesRegex(ValueError, "Unapproved official asset"):
                            download_missing_checkpoint_assets(
                                candidate, snapshot_download=lambda **kwargs: calls.append(kwargs)
                            )
                with self.assertRaisesRegex(ValueError, "download target"):
                    download_missing_checkpoint_assets(
                        replace(manifest, model_dir_name="LongCat-Video-Avatar-1.5"),
                        snapshot_download=lambda **kwargs: calls.append(kwargs),
                    )

                self.assertEqual(calls, [])

    def test_a_symlink_swapped_target_is_rejected_before_the_downloader_runs(self):
        for source in self.sources:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as models_dir, tempfile.TemporaryDirectory() as outside:
                calls = []
                manifest = build_download_manifest(source, models_dir)
                realpath = os.path.realpath

                def resolve_swapped_target(path):
                    if os.path.abspath(path) == os.path.abspath(manifest.local_dir):
                        return os.path.abspath(outside)
                    return realpath(path)

                with patch(
                    "LongCat_Video.checkpoint_contract.os.path.realpath", side_effect=resolve_swapped_target
                ):
                    with self.assertRaisesRegex(ValueError, "download target"):
                        download_missing_checkpoint_assets(
                            manifest, snapshot_download=lambda **kwargs: calls.append(kwargs)
                        )

                self.assertEqual(calls, [])


class Avatar16VerifierTests(unittest.TestCase):
    def test_offline_report_lists_all_five_roles_and_stays_offline(self):
        output = io.StringIO()
        with patch.object(verifier.urllib.request, "urlopen") as urlopen:
            with contextlib.redirect_stdout(output):
                exit_code = verifier.main([])

        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 0)
        urlopen.assert_not_called()
        self.assertFalse(report["network_used"])
        self.assertEqual({asset["asset_role"] for asset in report["assets"]}, set(OLD_ROLES) | set(NEW_ROLES))
        self.assertEqual(_canonical_report_sha256(report, OLD_ROLES), OLD_RECORDED_REPORT_SHA256)

    def test_semantic_tables_require_both_loras_and_name_the_index(self):
        self.assertEqual(
            verifier._semantic_required_paths("official_v16_sharded"),
            (
                "base_model/config.json",
                "base_model/diffusion_pytorch_model.safetensors.index.json",
                "scheduler/scheduler_config.json",
                "loraA/lora.safetensors",
                "loraB/lora.safetensors",
            ),
        )
        self.assertEqual(
            verifier._semantic_required_paths("official_v16_int8_sharded"),
            (
                "base_model_int8/config.json",
                "base_model_int8/quantization_config.json",
                "base_model_int8/quantized_model.safetensors.index.json",
                "scheduler/scheduler_config.json",
                "loraA/lora.safetensors",
                "loraB/lora.safetensors",
            ),
        )
        self.assertEqual(
            verifier._index_path("official_v16_sharded"), "base_model/diffusion_pytorch_model.safetensors.index.json"
        )
        self.assertEqual(
            verifier._index_path("official_v16_int8_sharded"), "base_model_int8/quantized_model.safetensors.index.json"
        )

    def test_live_report_validates_all_five_roles_against_fixed_official_endpoints(self):
        calls = []

        report = verifier.build_live_report(fetch_json=_fake_fetch(calls=calls))

        self.assertTrue(report["ok"])
        self.assertTrue(report["network_used"])
        self.assertEqual(len(report["assets"]), 5)
        self.assertTrue(all(asset["valid_structure"] and asset["content_matches"] for asset in report["assets"]))
        self.assertTrue(all(asset["revision_matches"] for asset in report["assets"]))
        self.assertTrue(all(timeout == 15.0 for _url, timeout in calls))
        self.assertTrue(any(f"/api/models/{V16_REPO_ID}/revision/main" in url for url, _t in calls))
        self.assertTrue(any(f"/api/models/{V16_REPO_ID}/tree/{V16_REVISION}" in url for url, _t in calls))

    def test_a_missing_lora_in_the_remote_tree_fails_both_avatar_v16_roles_only(self):
        def drop_lora_b(repo_id, tree):
            if repo_id != V16_REPO_ID:
                return tree
            return [node for node in tree if node["path"] != "loraB/lora.safetensors"]

        report = verifier.build_live_report(fetch_json=_fake_fetch(edit_tree=drop_lora_b))

        by_role = {asset["asset_role"]: asset for asset in report["assets"]}
        self.assertFalse(report["ok"])
        for role in NEW_ROLES:
            self.assertFalse(by_role[role]["valid_structure"])
            self.assertEqual(by_role[role]["missing_paths"], ["loraB/lora.safetensors"])
            self.assertFalse(by_role[role]["content_matches"])
        for role in OLD_ROLES:
            self.assertTrue(by_role[role]["valid_structure"] and by_role[role]["content_matches"])

    def test_content_drift_of_one_shard_is_reported(self):
        def grow_first_shard(repo_id, tree):
            if repo_id != V16_REPO_ID:
                return tree
            edited = []
            for node in tree:
                if node["path"] == "base_model/diffusion_pytorch_model-00001-of-00006.safetensors":
                    node = {**node, "size": node["size"] + 1}
                edited.append(node)
            return edited

        report = verifier.build_live_report(fetch_json=_fake_fetch(edit_tree=grow_first_shard))

        by_role = {asset["asset_role"]: asset for asset in report["assets"]}
        self.assertFalse(report["ok"])
        self.assertFalse(by_role["official_v16_sharded"]["content_matches"])
        self.assertTrue(by_role["official_v16_int8_sharded"]["content_matches"])

    def test_revision_drift_is_reported_without_adopting_it(self):
        drift = "f" * 40

        report = verifier.build_live_report(fetch_json=_fake_fetch(heads={V16_REPO_ID: drift}))

        by_role = {asset["asset_role"]: asset for asset in report["assets"]}
        self.assertFalse(report["ok"])
        for role in NEW_ROLES:
            self.assertFalse(by_role[role]["revision_matches"])
            self.assertEqual(by_role[role]["head_revision"], drift)
            self.assertEqual(by_role[role]["recorded_revision"], V16_REVISION)
        for role in OLD_ROLES:
            self.assertTrue(by_role[role]["revision_matches"])
        self.assertEqual(OFFICIAL_ASSET_PROVENANCE["official_v16_sharded"].revision, V16_REVISION)


if __name__ == "__main__":
    unittest.main()
