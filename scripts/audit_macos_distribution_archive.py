#!/usr/bin/env python3
"""Audit a macOS branch package archive without extracting or publishing it."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

if __package__:
    from scripts.validate_comfy_registry_metadata import EXPECTED_NODE_IDS, normalize_requirement
else:
    from validate_comfy_registry_metadata import EXPECTED_NODE_IDS, normalize_requirement


REQUIRED_ENTRIES = {"README.md", "LICENSE", "__init__.py", "pyproject.toml", "requirements.txt", "node_list.json"}
FORBIDDEN_COMPONENTS = {".git", ".github", ".planning", ".sessions", "reference", "tests", "venv", "env"}
FORBIDDEN_ROOTS = {"input", "output", "temp", "tmp", "jobs", "moltbot_state"}
FORBIDDEN_JOB_NAMES = {"request.json", "response.json", "runner.log"}
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 10_000


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_field(text: str, field: str) -> str:
    section = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", text)
    if not section:
        return ""
    match = re.search(rf"(?m)^{re.escape(field)}\s*=\s*(.+)$", section.group(1))
    if not match:
        return ""
    try:
        value = ast.literal_eval(match.group(1).strip())
    except (SyntaxError, ValueError):
        return ""
    return value if isinstance(value, str) else ""


def _project_dependencies(text: str) -> list[str]:
    section = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", text)
    if not section:
        return []
    match = re.search(r"(?ms)^dependencies\s*=\s*(\[.*?^\])", section.group(1))
    if not match:
        return []
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return []
    return sorted(value) if isinstance(value, list) and all(isinstance(item, str) for item in value) else []


def _unsafe_entry_reason(name: str) -> str | None:
    if "\\" in name or name.startswith("/"):
        return "must use a relative POSIX path"
    path = PurePosixPath(name)
    lowered_parts = [part.lower() for part in path.parts]
    if not lowered_parts or any(part in {"", ".", ".."} for part in lowered_parts):
        return "contains an empty, current, or parent path component"
    if lowered_parts[0] in FORBIDDEN_ROOTS:
        return "contains user, job, or temporary output"
    if any(
        part in FORBIDDEN_COMPONENTS or part.startswith(".venv") or part.startswith("venv-")
        for part in lowered_parts
    ):
        return "contains an internal, test, reference, or environment path"
    if path.name.lower() in FORBIDDEN_JOB_NAMES or path.suffix.lower() == ".log":
        return "contains a log or job payload"
    return None


def audit_archive(path: Path, *, source_sha: str) -> dict[str, object]:
    errors: list[str] = []
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        errors.append("The source SHA must be a full lowercase 40-character Git commit hash.")
    archive_hash = ""
    package_version = ""
    dependencies: list[str] = []
    node_ids: list[str] = []
    entry_count = 0

    try:
        archive_hash = _sha256_file(path)
    except OSError as exc:
        errors.append(f"Archive could not be read: {type(exc).__name__}: {exc}")
        return {
            "accepted": False,
            "archive_sha256": archive_hash,
            "source_sha": source_sha,
            "package_version": package_version,
            "entry_count": entry_count,
            "node_ids": node_ids,
            "dependencies": dependencies,
            "errors": errors,
        }

    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            entry_count = len(entries)
            if entry_count > MAX_ARCHIVE_ENTRIES:
                errors.append(f"Archive contains more than {MAX_ARCHIVE_ENTRIES} entries.")
            names = [entry.filename for entry in entries if not entry.is_dir()]
            duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
            if duplicates:
                errors.append(f"Archive contains duplicate entries: {duplicates}.")
            casefold_groups: dict[str, list[str]] = {}
            for name in names:
                casefold_groups.setdefault(name.casefold(), []).append(name)
            collisions = [sorted(set(group)) for group in casefold_groups.values() if len(set(group)) > 1]
            if collisions:
                errors.append(f"Archive contains case-insensitive path collisions: {collisions}.")
            for entry in entries:
                unix_mode = entry.external_attr >> 16
                if entry.create_system == 3 and stat.S_ISLNK(unix_mode):
                    errors.append(f"Archive entry {entry.filename!r} must not be a symbolic link.")
            for name in names:
                if reason := _unsafe_entry_reason(name):
                    errors.append(f"Unsafe archive entry {name!r}: {reason}.")
            missing = sorted(REQUIRED_ENTRIES - set(names))
            if missing:
                errors.append(f"Archive is missing required entries: {missing}.")

            if "pyproject.toml" in names:
                if archive.getinfo("pyproject.toml").file_size > MAX_METADATA_BYTES:
                    raise ValueError("pyproject.toml exceeds the metadata size limit")
                pyproject_text = archive.read("pyproject.toml").decode("utf-8")
                package_version = _project_field(pyproject_text, "version")
                dependencies = _project_dependencies(pyproject_text)
                if not re.fullmatch(r"\d+\.\d+\.\d+", package_version):
                    errors.append("Archive package version must use X.Y.Z semantic versioning.")
                if not dependencies:
                    errors.append("Archive must contain explicit project dependencies.")
            if "requirements.txt" in names and dependencies:
                if archive.getinfo("requirements.txt").file_size > MAX_METADATA_BYTES:
                    raise ValueError("requirements.txt exceeds the metadata size limit")
                requirements = [
                    normalize_requirement(line)
                    for line in archive.read("requirements.txt").decode("utf-8").splitlines()
                    if normalize_requirement(line)
                ]
                if sorted(normalize_requirement(item) for item in dependencies) != sorted(requirements):
                    errors.append("Archive project dependencies do not match requirements.txt.")
            if "node_list.json" in names:
                if archive.getinfo("node_list.json").file_size > MAX_METADATA_BYTES:
                    raise ValueError("node_list.json exceeds the metadata size limit")
                node_data = json.loads(archive.read("node_list.json").decode("utf-8"))
                node_ids = sorted(node_data) if isinstance(node_data, dict) else []
                if set(node_ids) != EXPECTED_NODE_IDS:
                    errors.append("Archive node inventory does not match the ten macOS branch node IDs.")
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        errors.append(f"Archive could not be safely inspected: {type(exc).__name__}: {exc}")

    return {
        "accepted": not errors,
        "archive_sha256": archive_hash,
        "source_sha": source_sha,
        "package_version": package_version,
        "entry_count": entry_count,
        "node_ids": node_ids,
        "dependencies": dependencies,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args(argv)
    report = audit_archive(args.archive.resolve(), source_sha=args.source_sha)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
