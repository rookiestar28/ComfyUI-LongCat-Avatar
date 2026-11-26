"""Verify an explicit current-host source inventory without executing host code."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any


REPOSITORY_DIRECTORIES = {
    "core": "ComfyUI",
    "frontend": "ComfyUI_frontend",
    "desktop": "desktop",
    "manager": "ComfyUI-Manager",
}
EXPECTED_POLICIES = {
    "tracked_changes": "warn",
    "untracked_entries": "exclude_and_count",
    "reference_execution": "forbidden",
    "network": "forbidden",
}
HEX_PART_RE = re.compile(r"^[0-9a-f]{8}$")
FRONTEND_TAG_RE = re.compile(r"refs/tags/v[0-9]+\.[0-9]+\.[0-9]+")
MAX_GIT_OUTPUT_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 1024 * 1024
GIT_TIMEOUT_SECONDS = 10


class InventoryError(ValueError):
    """Raised when the caller-provided inventory is not safe to evaluate."""


class SourceReadError(RuntimeError):
    """Raised when bounded read-only source inspection cannot complete."""


def _select_inventory(document: Any) -> dict[str, Any]:
    if not isinstance(document, dict):
        raise InventoryError("inventory must be an object")
    selected = document.get("current_source_inventory", document)
    if not isinstance(selected, dict):
        raise InventoryError("current source inventory must be an object")
    return selected


def _validate_inventory(document: Any) -> dict[str, Any]:
    inventory = _select_inventory(document)
    if inventory.get("schema_version") != 1:
        raise InventoryError("unsupported inventory schema")
    if inventory.get("policies") != EXPECTED_POLICIES:
        raise InventoryError("unsafe inventory policies")
    repositories = inventory.get("repositories")
    if not isinstance(repositories, dict) or set(repositories) != set(REPOSITORY_DIRECTORIES):
        raise InventoryError("repository roles do not match the required inventory")

    for role, expected_directory in REPOSITORY_DIRECTORIES.items():
        repository = repositories.get(role)
        if not isinstance(repository, dict) or repository.get("directory") != expected_directory:
            raise InventoryError("repository directory is invalid")
        parts = repository.get("commit_parts")
        if not isinstance(parts, list) or len(parts) != 5 or not all(
            isinstance(part, str) and HEX_PART_RE.fullmatch(part) for part in parts
        ):
            raise InventoryError("repository commit is invalid")
        if role in {"core", "frontend", "desktop"}:
            version = repository.get("version")
            if not isinstance(version, str) or not version or len(version) > 64:
                raise InventoryError("repository version is invalid")
        if "source_ref" in repository:
            source_ref = repository["source_ref"]
            if (
                role != "frontend"
                or not isinstance(source_ref, str)
                or source_ref != f"refs/tags/v{repository['version']}"
                or not FRONTEND_TAG_RE.fullmatch(source_ref)
            ):
                raise InventoryError("repository source ref is invalid")
        if role == "core":
            bundled_frontend = repository.get("bundled_frontend")
            if not isinstance(bundled_frontend, str) or not bundled_frontend or len(bundled_frontend) > 64:
                raise InventoryError("bundled frontend version is invalid")
    return inventory


def _resolve_repository(source_root: Path, directory: str) -> Path:
    root = source_root.resolve(strict=False)
    repository = (root / directory).resolve(strict=False)
    try:
        common = os.path.commonpath((str(root), str(repository)))
    except ValueError as exc:
        raise InventoryError("repository path is invalid") from exc
    if common != str(root):
        raise InventoryError("repository path escapes the source root")
    return repository


def _run_git(repository: Path, *arguments: str) -> bytes:
    # SECURITY: disable optional writes, fsmonitor and object replacement for read-only source identity checks.
    try:
        completed = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(repository),
                "--no-replace-objects",
                *arguments,
            ],
            check=False,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SourceReadError("git unavailable") from exc
    if completed.returncode != 0:
        raise SourceReadError("git unavailable")
    if len(completed.stdout) > MAX_GIT_OUTPUT_BYTES:
        raise SourceReadError("git output too large")
    return completed.stdout


def _read_source_text(repository: Path, commit: str, relative_path: str) -> str:
    object_spec = f"{commit}:{relative_path}"
    try:
        size = int(_run_git(repository, "cat-file", "-s", object_spec))
        if not 0 <= size <= MAX_SOURCE_BYTES:
            raise SourceReadError("source file too large")
        return _run_git(repository, "cat-file", "blob", object_spec).decode("utf-8")
    except ValueError as exc:
        raise SourceReadError("source file unavailable") from exc


def _read_json_version(repository: Path, commit: str) -> str:
    try:
        payload = json.loads(_read_source_text(repository, commit, "package.json"))
    except (json.JSONDecodeError, TypeError) as exc:
        raise SourceReadError("version metadata invalid") from exc
    version = payload.get("version") if isinstance(payload, dict) else None
    if not isinstance(version, str) or not version or len(version) > 64:
        raise SourceReadError("version metadata invalid")
    return version


def _read_core_versions(repository: Path, commit: str) -> tuple[str, str]:
    pyproject = _read_source_text(repository, commit, "pyproject.toml")
    version_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    requirements = _read_source_text(repository, commit, "requirements.txt")
    frontend_match = re.search(
        r"^comfyui-frontend-package==([^\s;]+)",
        requirements,
        re.MULTILINE,
    )
    if not version_match or not frontend_match:
        raise SourceReadError("version metadata unavailable")
    return version_match.group(1), frontend_match.group(1)


def _checkout_changes(repository: Path) -> tuple[list[str], int]:
    output = _run_git(repository, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames")
    tracked_paths: set[str] = set()
    untracked_count = 0
    for entry in output.split(b"\0"):
        if not entry:
            continue
        status = entry[:2]
        if status == b"??":
            untracked_count += 1
        else:
            tracked_paths.add(entry[3:].decode("utf-8", "surrogateescape"))
    return sorted(tracked_paths), untracked_count


def _unavailable_repository_result(role: str, issue: str) -> dict[str, Any]:
    result = {
        "matched": False,
        "commit_match": False,
        "version_match": False if role != "manager" else None,
        "checkout_head": None,
        "resolved_commit": None,
        "tracked_dirty": False,
        "tracked_paths": [],
        "untracked_count": 0,
        "warnings": [],
        "issues": [issue],
    }
    if role == "core":
        result["bundled_frontend_match"] = False
    return result


def _verify_repository(role: str, expected: dict[str, Any], repository: Path) -> dict[str, Any]:
    if not repository.is_dir():
        return _unavailable_repository_result(role, "repository_unavailable")
    try:
        checkout_head = _run_git(repository, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
        selected_ref = expected.get("source_ref")
        commit = checkout_head
        if selected_ref is not None:
            commit = _run_git(repository, "rev-parse", "--verify", f"{selected_ref}^{{commit}}").decode("ascii").strip()
        tracked_paths, untracked_count = _checkout_changes(repository)
    except (SourceReadError, UnicodeError):
        return _unavailable_repository_result(role, "git_unavailable")

    version_match = None
    bundled_frontend_match = None
    commit_match = commit == "".join(expected["commit_parts"])
    issues = []
    try:
        if not commit_match:
            issues.append("commit_mismatch")
        elif role == "core":
            version, bundled_frontend = _read_core_versions(repository, commit)
            version_match = version == expected["version"]
            bundled_frontend_match = bundled_frontend == expected["bundled_frontend"]
        elif role in {"frontend", "desktop"}:
            version_match = _read_json_version(repository, commit) == expected["version"]
    except SourceReadError:
        issues.append("source_metadata_unavailable")

    if version_match is False:
        issues.append("version_mismatch")
    if bundled_frontend_match is False:
        issues.append("bundled_frontend_mismatch")
    result = {
        "matched": not issues,
        "commit_match": commit_match,
        "version_match": version_match,
        "checkout_head": checkout_head,
        "resolved_commit": commit,
        "tracked_dirty": bool(tracked_paths),
        "tracked_paths": tracked_paths,
        "untracked_count": untracked_count,
        "warnings": ["tracked_dirty"] if tracked_paths else [],
        "issues": issues,
    }
    if role == "core":
        result["bundled_frontend_match"] = bundled_frontend_match
    return result


def verify_inventory(document: Any, source_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Return a content-free comparison of explicit host sources and inventory."""

    try:
        inventory = _validate_inventory(document)
        root = Path(source_root)
        repositories = {
            role: _verify_repository(
                role,
                expected,
                _resolve_repository(root, expected["directory"]),
            )
            for role, expected in inventory["repositories"].items()
        }
    except (InventoryError, TypeError, ValueError):
        return {"ok": False, "exit_code": 2, "issues": ["invalid_inventory"], "repositories": {}}

    operational_issues = {"repository_unavailable", "git_unavailable", "source_metadata_unavailable"}
    operational_error = any(operational_issues.intersection(item["issues"]) for item in repositories.values())
    matched = all(item["matched"] for item in repositories.values())
    exit_code = 2 if operational_error else 0 if matched else 1
    return {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "issues": [],
        "repositories": repositories,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.inventory.stat().st_size > MAX_SOURCE_BYTES:
            raise SourceReadError("inventory too large")
        document = json.loads(args.inventory.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, SourceReadError):
        result = {"ok": False, "exit_code": 2, "issues": ["invalid_inventory"], "repositories": {}}
    else:
        result = verify_inventory(document, args.source_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
