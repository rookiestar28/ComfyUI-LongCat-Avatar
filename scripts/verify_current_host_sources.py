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
    "tracked_changes": "fail",
    "untracked_entries": "exclude_and_count",
    "reference_execution": "forbidden",
    "network": "forbidden",
}
HEX_PART_RE = re.compile(r"^[0-9a-f]{8}$")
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
    # SECURITY: fixed args, no optional writes, and no fsmonitor hooks keep untrusted sources read-only.
    try:
        completed = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "-C",
                str(repository),
                *arguments,
            ],
            check=False,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SourceReadError("git unavailable") from exc
    if completed.returncode != 0:
        raise SourceReadError("git unavailable")
    if len(completed.stdout) > MAX_GIT_OUTPUT_BYTES:
        raise SourceReadError("git output too large")
    return completed.stdout


def _read_source_text(repository: Path, relative_path: str) -> str:
    path = (repository / relative_path).resolve(strict=False)
    try:
        common = os.path.commonpath((str(repository), str(path)))
    except ValueError as exc:
        raise SourceReadError("source path invalid") from exc
    if common != str(repository):
        raise SourceReadError("source path invalid")
    try:
        if path.stat().st_size > MAX_SOURCE_BYTES:
            raise SourceReadError("source file too large")
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SourceReadError("source file unavailable") from exc


def _read_json_version(repository: Path) -> str:
    try:
        payload = json.loads(_read_source_text(repository, "package.json"))
    except (json.JSONDecodeError, TypeError) as exc:
        raise SourceReadError("version metadata invalid") from exc
    version = payload.get("version") if isinstance(payload, dict) else None
    if not isinstance(version, str) or not version or len(version) > 64:
        raise SourceReadError("version metadata invalid")
    return version


def _read_core_versions(repository: Path) -> tuple[str, str]:
    pyproject = _read_source_text(repository, "pyproject.toml")
    version_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    requirements = _read_source_text(repository, "requirements.txt")
    frontend_match = re.search(
        r"^comfyui-frontend-package==([^\s;]+)",
        requirements,
        re.MULTILINE,
    )
    if not version_match or not frontend_match:
        raise SourceReadError("version metadata unavailable")
    return version_match.group(1), frontend_match.group(1)


def _status_counts(repository: Path) -> tuple[bool, int]:
    output = _run_git(repository, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    tracked_dirty = False
    untracked_count = 0
    for entry in output.split(b"\0"):
        if not entry:
            continue
        status = entry[:2]
        if status == b"??":
            untracked_count += 1
        elif len(status) == 2:
            tracked_dirty = True
    return tracked_dirty, untracked_count


def _unavailable_repository_result(role: str, issue: str) -> dict[str, Any]:
    result = {
        "matched": False,
        "commit_match": False,
        "version_match": False if role != "manager" else None,
        "tracked_dirty": False,
        "untracked_count": 0,
        "issues": [issue],
    }
    if role == "core":
        result["bundled_frontend_match"] = False
    return result


def _verify_repository(role: str, expected: dict[str, Any], repository: Path) -> dict[str, Any]:
    if not repository.is_dir():
        return _unavailable_repository_result(role, "repository_unavailable")
    try:
        commit = _run_git(repository, "rev-parse", "HEAD").decode("ascii").strip()
        tracked_dirty, untracked_count = _status_counts(repository)
    except (SourceReadError, UnicodeError):
        return _unavailable_repository_result(role, "git_unavailable")

    version_match = None
    bundled_frontend_match = None
    try:
        if role == "core":
            version, bundled_frontend = _read_core_versions(repository)
            version_match = version == expected["version"]
            bundled_frontend_match = bundled_frontend == expected["bundled_frontend"]
        elif role in {"frontend", "desktop"}:
            version_match = _read_json_version(repository) == expected["version"]
    except SourceReadError:
        return _unavailable_repository_result(role, "source_metadata_unavailable")

    commit_match = commit == "".join(expected["commit_parts"])
    issues = []
    if not commit_match:
        issues.append("commit_mismatch")
    if version_match is False:
        issues.append("version_mismatch")
    if bundled_frontend_match is False:
        issues.append("bundled_frontend_mismatch")
    if tracked_dirty:
        issues.append("tracked_dirty")
    result = {
        "matched": not issues,
        "commit_match": commit_match,
        "version_match": version_match,
        "tracked_dirty": tracked_dirty,
        "untracked_count": untracked_count,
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
