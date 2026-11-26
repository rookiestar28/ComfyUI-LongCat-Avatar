import contextlib
import io
import inspect
import json
import os
import re
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from LongCat_Video.checkpoint_contract import (
    OFFICIAL_INT8_SHARDED,
    OFFICIAL_SHARDED,
    OFFICIAL_AVATAR_REVISION,
    OFFICIAL_BASE_REVISION,
    build_download_manifest,
    build_text_encoder_download_manifest,
    download_missing_checkpoint_assets,
)
from LongCat_Video.official_asset_provenance import OFFICIAL_ASSET_PROVENANCE
from scripts import verify_official_asset_provenance


REAL_GETSIZE = os.path.getsize


def _write_complete_fake_snapshot(manifest):
    shard_by_index = {
        "base_model/diffusion_pytorch_model.safetensors.index.json": (
            "diffusion_pytorch_model-00001-of-00006.safetensors"
        ),
        "base_model_int8/quantized_model.safetensors.index.json": (
            "quantized_model-00001-of-00004.safetensors"
        ),
        "text_encoder/model.safetensors.index.json": "model-00001-of-00005.safetensors",
    }
    for entry in manifest.provenance.content:
        path = Path(manifest.local_dir, entry.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shard = shard_by_index.get(entry.path)
        content = '{"weight_map":{"layer.weight":"' + shard + '"}}' if shard else "test"
        path.write_text(content, encoding="utf-8")


def _recorded_size(path, manifest):
    normalized = os.path.normcase(os.path.realpath(path))
    for entry in manifest.provenance.content:
        expected = os.path.normcase(os.path.realpath(os.path.join(manifest.local_dir, entry.path)))
        if normalized == expected:
            return entry.size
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


class ModelDownloadContractTests(unittest.TestCase):
    def test_floating_revision_can_change_without_plugin_version_change(self):
        resolved_heads = iter(("a" * 40, "b" * 40))

        def resolve(revision):
            return next(resolved_heads) if revision == "main" else revision

        plugin_version = "0.2.5"
        first = (plugin_version, resolve(OFFICIAL_AVATAR_REVISION))
        second = (plugin_version, resolve(OFFICIAL_AVATAR_REVISION))

        self.assertEqual(first[0], second[0])
        self.assertEqual(
            first[1],
            second[1],
            "floating main selected different asset commits while the plugin version stayed fixed",
        )

    def test_default_revisions_are_reviewed_immutable_commits(self):
        commit_pattern = re.compile(r"^[0-9a-f]{40}$")

        self.assertRegex(OFFICIAL_AVATAR_REVISION, commit_pattern)
        self.assertRegex(OFFICIAL_BASE_REVISION, commit_pattern)
        self.assertEqual(
            OFFICIAL_AVATAR_REVISION,
            "92016c71d5d318d0f5d84e4db30015a571484ab6",  # pragma: allowlist secret
        )
        self.assertEqual(
            OFFICIAL_BASE_REVISION,
            "03b55529b1d1d4045f5fbe14d65c8c6e8116b278",  # pragma: allowlist secret
        )

    def test_recorded_provenance_is_immutable_and_public_safe(self):
        self.assertEqual(set(OFFICIAL_ASSET_PROVENANCE), {
            "official_sharded",
            "official_int8_sharded",
            "official_longcat_text_encoder",
            "official_v16_sharded",
            "official_v16_int8_sharded",
        })
        for provenance in OFFICIAL_ASSET_PROVENANCE.values():
            self.assertRegex(provenance.revision, r"^[0-9a-f]{40}$")
            self.assertNotIn("main", provenance.revision)
            self.assertTrue(provenance.allow_patterns)
            self.assertTrue(provenance.content)
            for entry in provenance.content:
                self.assertFalse(os.path.isabs(entry.path))
                self.assertNotIn("..", Path(entry.path).parts)
                self.assertGreater(entry.size, 0)
                self.assertRegex(entry.git_oid, r"^[0-9a-f]{40}$")
                if entry.lfs_sha256 is not None:
                    self.assertRegex(entry.lfs_sha256, r"^[0-9a-f]{64}$")

        with self.assertRaises(TypeError):
            OFFICIAL_ASSET_PROVENANCE["other"] = next(iter(OFFICIAL_ASSET_PROVENANCE.values()))
        with self.assertRaises(FrozenInstanceError):
            next(iter(OFFICIAL_ASSET_PROVENANCE.values())).revision = "main"

    def test_manifest_is_fixed_to_official_avatar_repo(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            self.assertEqual(manifest.repo_id, "meituan-longcat/LongCat-Video-Avatar-1.5")
            self.assertIn("base_model/diffusion_pytorch_model-*.safetensors", manifest.allow_patterns)
            self.assertTrue(manifest.local_dir.startswith(os.path.abspath(models_dir)))
            self.assertNotIn("http", " ".join(manifest.allow_patterns))

    def test_int8_manifest_includes_quantization_assets(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_INT8_SHARDED, models_dir)

            self.assertIn("base_model_int8/quantization_config.json", manifest.allow_patterns)
            self.assertIn("base_model_int8/quantized_model-*.safetensors", manifest.allow_patterns)

    def test_downloader_uses_snapshot_download_with_allow_patterns(self):
        calls = []

        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            def fake_snapshot_download(**kwargs):
                calls.append(kwargs)
                _write_complete_fake_snapshot(manifest)
                return kwargs["local_dir"]

            with patch(
                "LongCat_Video.checkpoint_contract.os.path.getsize",
                side_effect=lambda path: _recorded_size(path, manifest),
            ):
                result = download_missing_checkpoint_assets(
                    manifest,
                    snapshot_download=fake_snapshot_download,
                )

        self.assertEqual(result.local_dir, manifest.local_dir)
        self.assertEqual(calls[0]["repo_id"], manifest.repo_id)
        self.assertEqual(calls[0]["allow_patterns"], manifest.allow_patterns)
        self.assertEqual(calls[0]["local_dir"], manifest.local_dir)
        self.assertFalse(calls[0]["local_files_only"])
        self.assertEqual(
            set(calls[0]),
            {"repo_id", "revision", "allow_patterns", "local_dir", "local_files_only"},
        )

    def test_downloader_preserves_local_files_only(self):
        calls = []
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_INT8_SHARDED, models_dir)

            def fake_snapshot_download(**kwargs):
                calls.append(kwargs)
                _write_complete_fake_snapshot(manifest)
                return kwargs["local_dir"]

            with patch(
                "LongCat_Video.checkpoint_contract.os.path.getsize",
                side_effect=lambda path: _recorded_size(path, manifest),
            ):
                download_missing_checkpoint_assets(
                    manifest,
                    snapshot_download=fake_snapshot_download,
                    local_files_only=True,
                )

        self.assertTrue(calls[0]["local_files_only"])

    def test_downloader_rejects_target_outside_model_root(self):
        with tempfile.TemporaryDirectory() as models_dir:
            with self.assertRaisesRegex(ValueError, "download target"):
                build_download_manifest(OFFICIAL_SHARDED, models_dir, model_dir_name="../escape")

    def test_downloader_rejects_returned_directory_outside_approved_target(self):
        with tempfile.TemporaryDirectory() as models_dir, tempfile.TemporaryDirectory() as outside:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            with self.assertRaisesRegex(ValueError, "download result"):
                download_missing_checkpoint_assets(
                    manifest,
                    snapshot_download=lambda **_kwargs: outside,
                )

    def test_partial_download_is_not_reported_as_success(self):
        def fake_partial_download(**kwargs):
            target = Path(kwargs["local_dir"])
            model_dir = target / "base_model"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
                '{"weight_map":{"layer.weight":"missing.safetensors"}}',
                encoding="utf-8",
            )
            return kwargs["local_dir"]

        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            with self.assertRaises((FileNotFoundError, ValueError)):
                download_missing_checkpoint_assets(
                    manifest,
                    snapshot_download=fake_partial_download,
                )

    def test_missing_distillation_lora_is_rejected(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            def fake_snapshot_download(**kwargs):
                _write_complete_fake_snapshot(manifest)
                Path(manifest.local_dir, "lora", "dmd_lora.safetensors").unlink()
                return kwargs["local_dir"]

            with patch(
                "LongCat_Video.checkpoint_contract.os.path.getsize",
                side_effect=lambda path: _recorded_size(path, manifest),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "lora/dmd_lora.safetensors"):
                    download_missing_checkpoint_assets(
                        manifest,
                        snapshot_download=fake_snapshot_download,
                    )

    def test_truncated_downloaded_file_is_rejected_by_recorded_size(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)

            def fake_snapshot_download(**kwargs):
                _write_complete_fake_snapshot(manifest)
                Path(manifest.local_dir, "base_model", "config.json").write_text("{}", encoding="utf-8")
                return kwargs["local_dir"]

            with self.assertRaisesRegex(ValueError, "invalid size: base_model/config.json"):
                download_missing_checkpoint_assets(
                    manifest,
                    snapshot_download=fake_snapshot_download,
                )

    def test_existing_symlink_download_target_fails_closed(self):
        with tempfile.TemporaryDirectory() as models_dir, tempfile.TemporaryDirectory() as outside:
            link = os.path.abspath(os.path.join(models_dir, "linked-model"))
            realpath = os.path.realpath

            def resolve_link(path):
                return os.path.abspath(outside) if os.path.abspath(path) == link else realpath(path)

            with patch("LongCat_Video.checkpoint_contract.os.path.realpath", side_effect=resolve_link):
                with self.assertRaisesRegex(ValueError, "download target"):
                    build_download_manifest(OFFICIAL_SHARDED, models_dir, model_dir_name="linked-model")

    def test_target_symlink_swap_is_rejected_before_downloader_invocation(self):
        calls = []
        with tempfile.TemporaryDirectory() as models_dir, tempfile.TemporaryDirectory() as outside:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)
            realpath = os.path.realpath

            def resolve_swapped_target(path):
                if os.path.abspath(path) == os.path.abspath(manifest.local_dir):
                    return os.path.abspath(outside)
                return realpath(path)

            with patch(
                "LongCat_Video.checkpoint_contract.os.path.realpath",
                side_effect=resolve_swapped_target,
            ):
                with self.assertRaisesRegex(ValueError, "download target"):
                    download_missing_checkpoint_assets(
                        manifest,
                        snapshot_download=lambda **kwargs: calls.append(kwargs),
                    )

        self.assertEqual(calls, [])

    def test_unknown_source_kind_has_no_manifest(self):
        with tempfile.TemporaryDirectory() as models_dir:
            with self.assertRaisesRegex(ValueError, "No download manifest"):
                build_download_manifest("single_file_safetensors", models_dir)

    def test_text_encoder_manifest_is_fixed_to_official_base_repo(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_text_encoder_download_manifest(models_dir)

            self.assertEqual(manifest.repo_id, "meituan-longcat/LongCat-Video")
            self.assertEqual(manifest.revision, OFFICIAL_BASE_REVISION)
            self.assertEqual(manifest.model_dir_name, "LongCat-Video")
            self.assertIn("tokenizer/*", manifest.allow_patterns)
            self.assertIn("text_encoder/*", manifest.allow_patterns)
            self.assertTrue(manifest.local_dir.startswith(os.path.abspath(models_dir)))

    def test_manifest_builders_expose_no_revision_or_repository_override(self):
        avatar_parameters = inspect.signature(build_download_manifest).parameters
        text_parameters = inspect.signature(build_text_encoder_download_manifest).parameters

        self.assertNotIn("revision", avatar_parameters)
        self.assertNotIn("repo_id", avatar_parameters)
        self.assertNotIn("allow_patterns", avatar_parameters)
        self.assertNotIn("revision", text_parameters)
        self.assertNotIn("repo_id", text_parameters)
        self.assertNotIn("allow_patterns", text_parameters)
        self.assertTrue(
            all(pattern != "*" for provenance in OFFICIAL_ASSET_PROVENANCE.values() for pattern in provenance.allow_patterns)
        )

    def test_tampered_manifest_is_rejected_before_downloader_invocation(self):
        calls = []
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_download_manifest(OFFICIAL_SHARDED, models_dir)
            tampered = replace(manifest, repo_id="attacker/arbitrary-model")

            with self.assertRaisesRegex(ValueError, "Unapproved official asset"):
                download_missing_checkpoint_assets(
                    tampered,
                    snapshot_download=lambda **kwargs: calls.append(kwargs),
                )

        self.assertEqual(calls, [])

    def test_text_encoder_partial_download_is_rejected(self):
        with tempfile.TemporaryDirectory() as models_dir:
            manifest = build_text_encoder_download_manifest(models_dir)

            def fake_snapshot_download(**kwargs):
                _write_complete_fake_snapshot(manifest)
                Path(manifest.local_dir, "tokenizer", "tokenizer_config.json").unlink()
                return kwargs["local_dir"]

            with patch(
                "LongCat_Video.checkpoint_contract.os.path.getsize",
                side_effect=lambda path: _recorded_size(path, manifest),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "tokenizer/tokenizer_config.json"):
                    download_missing_checkpoint_assets(
                        manifest,
                        snapshot_download=fake_snapshot_download,
                    )

    def test_maintainer_verifier_is_offline_by_default(self):
        output = io.StringIO()
        with patch.object(verify_official_asset_provenance.urllib.request, "urlopen") as urlopen:
            with contextlib.redirect_stdout(output):
                exit_code = verify_official_asset_provenance.main([])

        self.assertEqual(exit_code, 0)
        urlopen.assert_not_called()
        report = json.loads(output.getvalue())
        self.assertFalse(report["network_used"])
        self.assertEqual(len(report["assets"]), 5)

    def test_live_maintainer_verifier_uses_fixed_official_endpoints(self):
        calls = []
        revisions_by_repo = {
            provenance.repo_id: provenance.revision
            for provenance in OFFICIAL_ASSET_PROVENANCE.values()
        }
        index_shards = {
            "base_model/diffusion_pytorch_model.safetensors.index.json": (
                "diffusion_pytorch_model-00001-of-00006.safetensors"
            ),
            "base_model_int8/quantized_model.safetensors.index.json": (
                "quantized_model-00001-of-00004.safetensors"
            ),
            "text_encoder/model.safetensors.index.json": "model-00001-of-00005.safetensors",
        }

        def fake_fetch(url, timeout):
            calls.append((url, timeout))
            self.assertTrue(url.startswith("https://huggingface.co/"))
            for repo_id, revision in revisions_by_repo.items():
                if f"/api/models/{repo_id}/revision/main" in url:
                    return {"sha": revision}
                if f"/api/models/{repo_id}/tree/{revision}" in url:
                    return _remote_tree_for_repo(repo_id)
            for index_path, shard in index_shards.items():
                if f"/{index_path}?download=false" in url:
                    return {"weight_map": {"layer.weight": shard}}
            self.fail(f"unexpected verifier URL shape: {url}")

        report = verify_official_asset_provenance.build_live_report(fetch_json=fake_fetch)

        self.assertTrue(report["ok"])
        self.assertTrue(report["network_used"])
        self.assertEqual(len(report["assets"]), 5)
        self.assertTrue(all(asset["valid_structure"] for asset in report["assets"]))
        self.assertTrue(all(timeout == 15.0 for _url, timeout in calls))

    def test_live_maintainer_verifier_reports_revision_drift_without_adopting_it(self):
        drift_revision = "f" * 40
        avatar_repo = "meituan-longcat/LongCat-Video-Avatar-1.5"
        base_repo = "meituan-longcat/LongCat-Video"
        index_shards = {
            "base_model/diffusion_pytorch_model.safetensors.index.json": (
                "diffusion_pytorch_model-00001-of-00006.safetensors"
            ),
            "base_model_int8/quantized_model.safetensors.index.json": (
                "quantized_model-00001-of-00004.safetensors"
            ),
            "text_encoder/model.safetensors.index.json": "model-00001-of-00005.safetensors",
        }

        def fake_fetch(url, _timeout):
            if "/revision/main" in url:
                return {"sha": drift_revision}
            if f"/tree/{drift_revision}" in url:
                return _remote_tree_for_repo(avatar_repo if avatar_repo in url else base_repo)
            for index_path, shard in index_shards.items():
                if f"/{index_path}?download=false" in url:
                    return {"weight_map": {"layer.weight": shard}}
            self.fail(f"unexpected verifier URL shape: {url}")

        report = verify_official_asset_provenance.build_live_report(fetch_json=fake_fetch)

        self.assertFalse(report["ok"])
        self.assertTrue(all(not asset["revision_matches"] for asset in report["assets"]))
        self.assertEqual(
            OFFICIAL_AVATAR_REVISION,
            "92016c71d5d318d0f5d84e4db30015a571484ab6",  # pragma: allowlist secret
        )
        self.assertEqual(
            OFFICIAL_BASE_REVISION,
            "03b55529b1d1d4045f5fbe14d65c8c6e8116b278",  # pragma: allowlist secret
        )

    def test_maintainer_verifier_errors_do_not_echo_sensitive_details(self):
        output = io.StringIO()
        with patch.object(
            verify_official_asset_provenance,
            "build_live_report",
            side_effect=RuntimeError("token=SECRET local-cache-detail"),
        ):
            with contextlib.redirect_stdout(output):
                exit_code = verify_official_asset_provenance.main(["--check-live"])

        self.assertEqual(exit_code, 2)
        self.assertNotIn("SECRET", output.getvalue())
        self.assertNotIn("private", output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["error"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()
