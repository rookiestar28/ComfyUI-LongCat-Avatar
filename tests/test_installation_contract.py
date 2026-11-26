import contextlib
import copy
import importlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import inspect_installation_contract
from tests.test_dependency_contract import requirement_names


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "fixtures" / "desktop_install_baseline.json"


def joined_hex(parts):
    return "".join(parts)


def split_hex(value):
    return [value[index : index + 8] for index in range(0, len(value), 8)]


def load_source_verifier(test_case):
    try:
        module = importlib.import_module("scripts.verify_current_host_sources")
    except ModuleNotFoundError:
        test_case.fail("scripts.verify_current_host_sources must exist")
    for name in ("verify_inventory", "main"):
        if not hasattr(module, name):
            test_case.fail(f"scripts.verify_current_host_sources.{name} must exist")
    return module


def run_git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()


def initialize_source_repo(root, role):
    directory_names = {
        "core": "ComfyUI",
        "frontend": "ComfyUI_frontend",
        "desktop": "desktop",
        "manager": "ComfyUI-Manager",
    }
    repo = root / directory_names[role]
    repo.mkdir(parents=True)
    run_git(repo, "init", "--quiet")
    run_git(repo, "config", "user.email", "tests@example.invalid")
    run_git(repo, "config", "user.name", "Contract Tests")
    if role == "core":
        (repo / "pyproject.toml").write_text('[project]\nversion = "0.31.0"\n', encoding="utf-8")
        (repo / "requirements.txt").write_text("comfyui-frontend-package==1.48.7\n", encoding="utf-8")
    elif role == "frontend":
        (repo / "package.json").write_text('{"version": "1.50.3"}\n', encoding="utf-8")
    elif role == "desktop":
        (repo / "package.json").write_text('{"version": "0.9.4"}\n', encoding="utf-8")
    else:
        (repo / "README.md").write_text("manager source fixture\n", encoding="utf-8")
    run_git(repo, "add", ".")
    run_git(repo, "commit", "--quiet", "-m", "test source")
    return repo, run_git(repo, "rev-parse", "HEAD")


def temporary_inventory(commits):
    return {
        "schema_version": 1,
        "policies": {
            "tracked_changes": "warn",
            "untracked_entries": "exclude_and_count",
            "reference_execution": "forbidden",
            "network": "forbidden",
        },
        "repositories": {
            "core": {
                "directory": "ComfyUI",
                "commit_parts": split_hex(commits["core"]),
                "version": "0.31.0",
                "bundled_frontend": "1.48.7",
            },
            "frontend": {
                "directory": "ComfyUI_frontend",
                "commit_parts": split_hex(commits["frontend"]),
                "version": "1.50.3",
            },
            "desktop": {
                "directory": "desktop",
                "commit_parts": split_hex(commits["desktop"]),
                "version": "0.9.4",
            },
            "manager": {
                "directory": "ComfyUI-Manager",
                "commit_parts": split_hex(commits["manager"]),
            },
        },
    }


class TemporaryHostSources:
    def __enter__(self):
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)
        self.repositories = {}
        self.commits = {}
        for role in ("core", "frontend", "desktop", "manager"):
            repository, commit = initialize_source_repo(self.root, role)
            self.repositories[role] = repository
            self.commits[role] = commit
        self.inventory = temporary_inventory(self.commits)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._temporary_directory.cleanup()


class InstallationContractTests(unittest.TestCase):
    def test_inspector_flags_eager_torchaudio_as_undeclared(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "__init__.py").write_text("import torchaudio\n", encoding="utf-8")
            (root / "requirements.txt").write_text("", encoding="utf-8")
            (root / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.10,<3.14"\n', encoding="utf-8")

            analysis = inspect_installation_contract.inspect_repository(root)

        self.assertEqual(analysis["undeclared_startup"], ["torchaudio"])
        self.assertNotIn("torchaudio", analysis["host_supplied_startup"])

    def test_broken_release_is_pinned_without_executing_archive_code(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

        self.assertEqual(baseline["published_archive"]["version"], "0.2.0")
        self.assertEqual(
            joined_hex(baseline["published_archive"]["sha256_parts"]),
            "a3c27f33" + "c7fc7038" + "48dcbd7c" + "d33cddc8" + "a1111567" + "ef5ae4ed" + "2fc46dc1" + "6aab44bd",
        )
        self.assertFalse(baseline["published_archive"]["has_node_list"])
        self.assertIn("loguru", baseline["published_archive"]["undeclared_startup_imports"])

    def test_current_repository_has_a_healthy_startup_contract(self):
        analysis = inspect_installation_contract.inspect_repository(ROOT)

        self.assertIn(
            "LongCat_Video/longcat_video/pipeline_longcat_video_avatar.py",
            analysis["startup_sources"],
        )
        self.assertEqual(analysis["undeclared_startup"], [])
        self.assertIn("diffusers", analysis["declared_startup"])
        self.assertIn("torch", analysis["host_supplied_startup"])
        self.assertIn("audio-separator", analysis["optional_lazy"])
        self.assertEqual(analysis["declared_python"], ">=3.10,<3.14")
        self.assertTrue(analysis["python_310_syntax_sources"])
        self.assertTrue(all(not path.startswith("reference/") for path in analysis["startup_sources"]))

    def test_host_matrix_pins_desktop_reporter_and_current_sources(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        matrix = baseline["host_matrix"]

        self.assertEqual(matrix["desktop_0_9_4"]["core"], "0.22.3")
        self.assertEqual(matrix["desktop_0_9_4"]["frontend"], "1.43.18")
        self.assertEqual(matrix["desktop_0_9_4"]["python"], "3.12")
        self.assertEqual(matrix["reporter_core"]["core"], "0.27.1")
        self.assertEqual(matrix["reporter_core"]["frontend"], "1.45.20")
        for key in ("core_head", "frontend_head", "desktop_head", "manager_head"):
            self.assertRegex(joined_hex(matrix[key]["commit_parts"]), r"^[0-9a-f]{40}$")

    def test_current_source_inventory_records_exact_audited_baseline_and_policy(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

        self.assertEqual(baseline["schema_version"], 2)
        inventory = baseline["current_source_inventory"]
        self.assertEqual(inventory["schema_version"], 1)
        self.assertEqual(
            inventory["policies"],
            {
                "tracked_changes": "warn",
                "untracked_entries": "exclude_and_count",
                "reference_execution": "forbidden",
                "network": "forbidden",
            },
        )
        repositories = inventory["repositories"]
        self.assertEqual(
            joined_hex(repositories["core"]["commit_parts"]),
            "a2103ae6" + "9d98d8ef" + "94c150f5" + "a472b897" + "75eed929",
        )
        self.assertEqual(repositories["core"]["version"], "0.46.0")
        self.assertEqual(repositories["core"]["bundled_frontend"], "1.59.10")
        self.assertEqual(
            joined_hex(repositories["frontend"]["commit_parts"]),
            "388973ac" + "b56af768" + "df63749b" + "90627ac7" + "67c31be0",
        )
        self.assertEqual(repositories["frontend"]["version"], "1.61.8")
        self.assertEqual(repositories["frontend"]["source_ref"], "refs/tags/v1.61.8")
        self.assertEqual(
            joined_hex(repositories["desktop"]["commit_parts"]),
            "e2d964b7" + "456cea84" + "23c7b9d3" + "371c6123" + "13c06baa",
        )
        self.assertEqual(repositories["desktop"]["version"], "0.9.4")
        self.assertEqual(
            joined_hex(repositories["manager"]["commit_parts"]),
            "194bcedc" + "fc4a72e7" + "679d6e70" + "fdb0d4fc" + "3b301d9d",
        )
        self.assertNotIn("reference/", json.dumps(inventory).lower())
        self.assertNotIn("reference\\", json.dumps(inventory).lower())
        self.assertNotRegex(json.dumps(inventory), r"[A-Za-z]:[\\/]")

    def test_source_verifier_accepts_exact_temporary_git_sources(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            result = verifier.verify_inventory(sources.inventory, sources.root)

        self.assertTrue(result["ok"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(set(result["repositories"]), {"core", "frontend", "desktop", "manager"})
        self.assertTrue(all(item["matched"] for item in result["repositories"].values()))
        self.assertIsNone(result["repositories"]["manager"]["version_match"])
        self.assertNotIn("bundled_frontend_match", result["repositories"]["manager"])
        self.assertNotIn("bundled_frontend_match", result["repositories"]["frontend"])

    def test_source_verifier_reports_stale_commit_and_version(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            stale = copy.deepcopy(sources.inventory)
            stale["repositories"]["core"]["commit_parts"] = ["0" * 8] * 5
            stale["repositories"]["frontend"]["version"] = "0.0.0"
            result = verifier.verify_inventory(stale, sources.root)

        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("commit_mismatch", result["repositories"]["core"]["issues"])
        self.assertIn("version_mismatch", result["repositories"]["frontend"]["issues"])

    def test_source_verifier_warns_on_exact_tracked_paths_without_exposing_contents(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            private_content = "private-user-change"
            manager = sources.repositories["manager"]
            tracked = manager / "README.md"
            tracked.write_text(private_content, encoding="utf-8")
            added = manager / "nested" / "added.txt"
            added.parent.mkdir()
            added.write_text(private_content, encoding="utf-8")
            run_git(manager, "add", "nested/added.txt")
            result = verifier.verify_inventory(sources.inventory, sources.root)

        serialized = json.dumps(result, sort_keys=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["exit_code"], 0)
        manager_result = result["repositories"]["manager"]
        self.assertTrue(manager_result["tracked_dirty"])
        self.assertEqual(manager_result["tracked_paths"], ["README.md", "nested/added.txt"])
        self.assertEqual(manager_result["warnings"], ["tracked_dirty"])
        self.assertEqual(manager_result["issues"], [])
        self.assertNotIn(private_content, serialized)
        self.assertNotIn(str(sources.root), serialized)

    def test_source_verifier_uses_the_pinned_core_tree_for_version_and_frontend_pin(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            core = sources.repositories["core"]
            (core / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n', encoding="utf-8")
            (core / "requirements.txt").write_text("comfyui-frontend-package==8.8.8\n", encoding="utf-8")
            result = verifier.verify_inventory(sources.inventory, sources.root)
            stale = copy.deepcopy(sources.inventory)
            stale["repositories"]["core"].update(version="9.9.9", bundled_frontend="8.8.8")
            stale_result = verifier.verify_inventory(stale, sources.root)

        self.assertTrue(result["ok"])
        core_result = result["repositories"]["core"]
        self.assertTrue(core_result["version_match"])
        self.assertTrue(core_result["bundled_frontend_match"])
        self.assertEqual(core_result["tracked_paths"], ["pyproject.toml", "requirements.txt"])
        self.assertEqual(stale_result["exit_code"], 1)
        stale_core = stale_result["repositories"]["core"]
        self.assertEqual(stale_core["issues"], ["version_mismatch", "bundled_frontend_mismatch"])
        self.assertEqual(stale_core["warnings"], ["tracked_dirty"])

    def test_source_verifier_checks_the_frontend_release_ref_independently_of_checkout(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            frontend = sources.repositories["frontend"]
            tag = "v1.50.3"
            expected = sources.commits["frontend"]
            sources.inventory["repositories"]["frontend"]["source_ref"] = f"refs/tags/{tag}"
            run_git(frontend, "tag", tag)
            metadata = frontend / "package.json"
            metadata.write_text('{"version": "2.0.0"}\n', encoding="utf-8")
            run_git(frontend, "add", "package.json")
            run_git(frontend, "commit", "--quiet", "-m", "work beyond the release")
            checkout_head = run_git(frontend, "rev-parse", "HEAD")
            metadata.unlink()
            result = verifier.verify_inventory(sources.inventory, sources.root)
            run_git(frontend, "tag", "-f", tag, checkout_head)
            moved_result = verifier.verify_inventory(sources.inventory, sources.root)

        item = result["repositories"]["frontend"]
        self.assertTrue(result["ok"])
        self.assertTrue(item["commit_match"])
        self.assertTrue(item["version_match"])
        self.assertEqual(item["checkout_head"], checkout_head)
        self.assertEqual(item["resolved_commit"], expected)
        self.assertEqual(item["tracked_paths"], ["package.json"])
        self.assertEqual(item["warnings"], ["tracked_dirty"])
        self.assertEqual(moved_result["exit_code"], 1)
        self.assertEqual(moved_result["repositories"]["frontend"]["issues"], ["commit_mismatch"])

    def test_source_verifier_rejects_missing_unsafe_and_version_mismatched_frontend_refs(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            frontend = sources.inventory["repositories"]["frontend"]
            frontend["source_ref"] = "refs/tags/v1.50.3"
            missing = verifier.verify_inventory(sources.inventory, sources.root)
            self.assertEqual(missing["exit_code"], 2)
            self.assertEqual(missing["repositories"]["frontend"]["issues"], ["git_unavailable"])
            for invalid_ref in ("--help", "refs/tags/v1.50.4", "refs/tags/v1.50.3^{commit}"):
                with self.subTest(invalid_ref=invalid_ref):
                    frontend["source_ref"] = invalid_ref
                    invalid = verifier.verify_inventory(sources.inventory, sources.root)
                    self.assertEqual(invalid["exit_code"], 2)
                    self.assertEqual(invalid["issues"], ["invalid_inventory"])

    def test_source_verifier_excludes_untracked_names_and_reports_only_count(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            private_name = "private-user-untracked.txt"
            (sources.repositories["frontend"] / private_name).write_text("private", encoding="utf-8")
            result = verifier.verify_inventory(sources.inventory, sources.root)

        serialized = json.dumps(result, sort_keys=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["repositories"]["frontend"]["untracked_count"], 1)
        self.assertNotIn(private_name, serialized)
        self.assertNotIn(str(sources.root), serialized)

    def test_source_verifier_reports_missing_role_as_configuration_error(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            missing = sources.repositories["manager"]
            missing.rename(sources.root / "manager-missing")
            result = verifier.verify_inventory(sources.inventory, sources.root)

        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["repositories"]["manager"]["issues"], ["repository_unavailable"])
        self.assertNotIn(str(sources.root), json.dumps(result))

    def test_source_verifier_rejects_invalid_inventory_and_directory_escape(self):
        verifier = load_source_verifier(self)
        with tempfile.TemporaryDirectory() as temporary_directory:
            invalid = temporary_inventory({role: "0" * 40 for role in ("core", "frontend", "desktop", "manager")})
            invalid["repositories"]["core"]["directory"] = "../escape"
            result = verifier.verify_inventory(invalid, Path(temporary_directory))

        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["issues"], ["invalid_inventory"])

    def test_source_verifier_handles_git_timeout_as_bounded_error(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            with mock.patch.object(
                verifier.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["git"], timeout=1),
            ):
                result = verifier.verify_inventory(sources.inventory, sources.root)

        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 2)
        self.assertIn("git_unavailable", result["repositories"]["core"]["issues"])
        self.assertLess(len(json.dumps(result)), 4096)

    def test_source_verifier_disables_optional_git_writes_and_fsmonitor_hooks(self):
        verifier = load_source_verifier(self)
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=b"", stderr=b"")

        with mock.patch.object(verifier.subprocess, "run", return_value=completed) as run:
            verifier._run_git(Path("source"), "rev-parse", "HEAD")

        command = run.call_args.args[0]
        self.assertEqual(
            command[:5],
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C"],
        )

    def test_source_verifier_distinguishes_missing_committed_metadata_from_git_failure(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            frontend = sources.repositories["frontend"]
            run_git(frontend, "rm", "package.json")
            run_git(frontend, "commit", "--quiet", "-m", "remove version metadata")
            sources.inventory["repositories"]["frontend"]["commit_parts"] = split_hex(
                run_git(frontend, "rev-parse", "HEAD"),
            )
            result = verifier.verify_inventory(sources.inventory, sources.root)

        self.assertFalse(result["ok"])
        self.assertEqual(result["exit_code"], 2)
        self.assertEqual(result["repositories"]["frontend"]["issues"], ["source_metadata_unavailable"])

    def test_source_verifier_cli_uses_explicit_paths_and_returns_drift_code(self):
        verifier = load_source_verifier(self)
        with TemporaryHostSources() as sources:
            inventory_path = sources.root / "inventory.json"
            inventory_path.write_text(json.dumps(sources.inventory), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exact_exit = verifier.main(["--inventory", str(inventory_path), "--source-root", str(sources.root)])
            stale = copy.deepcopy(sources.inventory)
            stale["repositories"]["core"]["commit_parts"] = ["f" * 8] * 5
            inventory_path.write_text(json.dumps(stale), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                stale_exit = verifier.main(["--inventory", str(inventory_path), "--source-root", str(sources.root)])

        result = json.loads(output.getvalue())
        self.assertEqual(exact_exit, 0)
        self.assertTrue(result["ok"])
        self.assertEqual(stale_exit, 1)

    def test_source_verifier_cli_requires_opt_in_source_root(self):
        verifier = load_source_verifier(self)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                verifier.main(["--inventory", str(BASELINE)])

        self.assertEqual(error.exception.code, 2)

    def test_host_contract_matrix_keeps_required_apis_visible(self):
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertIn("host_contracts", baseline)
        contracts = baseline["host_contracts"]

        for version in ("0.22.3", "0.27.1", "head"):
            self.assertTrue(contracts["core"][version]["comfy_entrypoint"])
            self.assertTrue(contracts["core"][version]["latest_api"])
        for version in ("1.43.18", "1.45.20", "1.48.2", "1.48.7", "1.50.3"):
            self.assertEqual(
                contracts["frontend"][version],
                ["registerExtension", "nodeCreated", "loadedGraphNode", "addDOMWidget", "addWidget", "setDirtyCanvas", "apiURL", "queuePrompt"],
            )

    def test_fixed_repository_does_not_require_loguru(self):
        self.assertNotIn("loguru", requirement_names(ROOT / "requirements.txt"))
        analysis = inspect_installation_contract.inspect_repository(ROOT)
        self.assertNotIn("loguru", analysis["undeclared_startup"])


if __name__ == "__main__":
    unittest.main()
