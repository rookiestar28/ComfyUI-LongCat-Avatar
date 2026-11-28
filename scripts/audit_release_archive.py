#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


EXPECTED_NODE_IDS = frozenset(
    {
        "LongCat_Video_SM_Audio",
        "LongCat_Video_SM_AudioCrop",
        "LongCat_Video_SM_AudioWindow",
        "LongCat_Video_SM_Encode",
        "LongCat_Video_SM_Model",
        "LongCat_Video_SM_Sampler",
        "LongCat_Video_SM_Vocal",
        "LongCat_Video_SM_VocalModel",
        "LongCat_Video_SM_WhisperModel",
    }
)
EXPECTED_WORKFLOW_NODE_IDS = EXPECTED_NODE_IDS - {"LongCat_Video_SM_AudioWindow"}
REQUIRED_ARCHIVE_PATHS = frozenset(
    {
        "LICENSE",
        "README.md",
        "__init__.py",
        "LongCat_Video_node.py",
        "node_utils.py",
        "node_list.json",
        "pyproject.toml",
        "requirements.txt",
        "example_workflows/example.png",
        "example_workflows/longcat-avatar1.5.json",
        "example_workflows/longcat-avatar1.6.json",
        "js/longcat_audio_crop_preview.js",
        "js/longcat_model_selector.js",
        "js/longcat_sampler_contract.js",
        "LongCat_Video/avatar_runtime_boundary.py",
        "LongCat_Video/run_demo_avatar_single_audio_to_video.py",
        "LongCat_Video/run_demo_avatar_multi_audio_to_video.py",
        "LongCat_Video/LongCat-Video/scheduler/scheduler_config.json",
        "LongCat_Video/whisper-large-v3/config.json",
    }
)
FORBIDDEN_PREFIXES = (
    ".github/",
    ".planning/",
    ".sessions/",
    "reference/",
    "REFERENCE/",
    "tests/",
    "scripts/",
    ".venv/",
    ".venv-",
    "venv/",
    "ENV/",
    "node_modules/",
    "dist/",
    "build/",
    ".cache/",
    ".tmp/",
    "tmp/",
    "temp/",
)
FORBIDDEN_EXACT_PATHS = frozenset(
    {
        ".comfyignore",
        ".gitignore",
        ".pre-commit-config.yaml",
        "AGENTS.md",
        "ROADMAP.md",
        "package.json",
        "package-lock.json",
        "playwright.config.mjs",
        "LongCat_Video/run_demo_image_to_video.py",
        "LongCat_Video/run_demo_interactive_video.py",
        "LongCat_Video/run_demo_long_video.py",
        "LongCat_Video/run_demo_text_to_video.py",
        "LongCat_Video/run_demo_video_continuation.py",
    }
)
FORBIDDEN_ARTIFACT_SUFFIXES = (
    ".ckpt",
    ".log",
    ".mov",
    ".mp3",
    ".mp4",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".wav",
)
INTERNAL_CONTENT_MARKERS = (
    b".planning/",
    b".sessions/",
    b"reference/docs/",
    b"/home/",
    b"/mnt/",
)
PRIVATE_WINDOWS_PATH_RE = re.compile(rb"(?i)[A-Z]:\\Users\\[^\\\r\n]+")
SECRET_ASSIGNMENT_RE = re.compile(
    rb"(?i)(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*['\"][^'\"\r\n]+['\"]"
)
TEXT_SUFFIXES = frozenset(
    {
        "",
        ".css",
        ".gitignore",
        ".html",
        ".ini",
        ".js",
        ".json",
        ".md",
        ".mjs",
        ".py",
        ".svg",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class ArchiveAuditReport:
    entries: tuple[str, ...]
    content_sha256: str
    registered_node_count: int
    workflow_longcat_node_count: int
    workflow_version: str
    errors: tuple[str, ...]

    def to_json(self) -> str:
        payload = asdict(self)
        payload.pop("entries")
        payload["archive_entry_count"] = len(self.entries)
        return json.dumps(payload, sort_keys=True)


def _normalize_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or normalized.startswith("/") or ".." in normalized.split("/"):
        raise ValueError("Archive paths must be relative, normalized repository paths.")
    return normalized


def _load_comfyignore(root: Path) -> tuple[str, ...]:
    return tuple(
        line.strip().replace("\\", "/")
        for line in (root / ".comfyignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def _matches_ignore(path: str, patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/") and path.startswith(pattern):
            return True
        if fnmatch.fnmatchcase(path, pattern) or fnmatch.fnmatchcase(Path(path).name, pattern):
            return True
    return False


def _git_index_paths(root: Path) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return tuple(
        sorted(
            _normalize_path(item.decode("utf-8"))
            for item in result.stdout.split(b"\0")
            if item
        )
    )


def collect_candidate_paths(root: Path) -> tuple[str, ...]:
    patterns = _load_comfyignore(root)
    return tuple(path for path in _git_index_paths(root) if not _matches_ignore(path, patterns))


def scan_content_privacy(path: str, content: bytes) -> tuple[str, ...]:
    normalized = _normalize_path(path)
    errors: list[str] = []
    lower_path = normalized.lower()
    if normalized in FORBIDDEN_EXACT_PATHS or normalized.startswith(FORBIDDEN_PREFIXES):
        errors.append(f"forbidden archive path: {normalized}")
    if lower_path.endswith(FORBIDDEN_ARTIFACT_SUFFIXES):
        errors.append(f"forbidden model/media artifact: {normalized}")
    if Path(normalized).suffix.lower() not in TEXT_SUFFIXES:
        return tuple(errors)
    for marker in INTERNAL_CONTENT_MARKERS:
        if marker in content:
            errors.append(f"internal content marker in: {normalized}")
            break
    if PRIVATE_WINDOWS_PATH_RE.search(content):
        errors.append(f"private absolute path marker in: {normalized}")
    private_key_marker = b"-----BEGIN " + b"PRIVATE KEY-----"
    if SECRET_ASSIGNMENT_RE.search(content) or private_key_marker in content:
        errors.append(f"secret-like content marker in: {normalized}")
    return tuple(errors)


def _content_hash(root: Path, entries: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for path in entries:
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update((root / path).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_identity(root: Path, entries: frozenset[str]) -> tuple[int, int, str, list[str]]:
    errors: list[str] = []
    missing = sorted(REQUIRED_ARCHIVE_PATHS - entries)
    if missing:
        errors.append(f"missing required archive paths: {missing}")

    node_list = json.loads((root / "node_list.json").read_text(encoding="utf-8"))
    node_ids = frozenset(node_list)
    if node_ids != EXPECTED_NODE_IDS:
        errors.append("node_list.json must contain exactly the nine registered node IDs.")

    # CRITICAL: check every shipped example workflow, not one named file. A release can carry several examples (one
    # per supported model version); an example that is not listed here would ship with no check on its node subset
    # or its node versions, and nothing else in the archive audit would notice.
    workflow_ids: set[str] = set()
    versions: set = set()
    for relative in _example_workflow_paths(entries):
        workflow_path = root / relative
        if not workflow_path.is_file():
            continue  # A required path that is absent is already reported above.
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        custom_nodes = [node for node in workflow.get("nodes", []) if str(node.get("type", "")).startswith("LongCat_")]
        file_ids = frozenset(node.get("type") for node in custom_nodes)
        if file_ids != EXPECTED_WORKFLOW_NODE_IDS:
            errors.append(f"{relative}: public workflow LongCat node subset does not match the accepted eight-node example.")
        file_versions = {node.get("properties", {}).get("ver") for node in custom_nodes}
        if len(file_versions) != 1:
            errors.append(f"{relative}: public workflow LongCat node versions must be identical.")
        workflow_ids |= file_ids
        versions |= file_versions
    if len(versions) > 1:
        errors.append("public workflow LongCat node versions must be identical across every example workflow.")
    workflow_version = next(iter(versions), "")
    return len(node_ids), len(workflow_ids), str(workflow_version), errors


def _example_workflow_paths(entries: frozenset[str]) -> list[str]:
    """The example workflows the archive must carry plus any other JSON example the candidate lists."""
    return sorted(
        path
        for path in entries | REQUIRED_ARCHIVE_PATHS
        if path.startswith("example_workflows/") and path.endswith(".json")
    )


def _validate_output_path(root: Path, output: Path) -> Path:
    root = root.resolve()
    target = output.resolve()
    allowed_roots = ((root / ".tmp").resolve(), (root / "dist").resolve(), (root / "build").resolve())
    if not any(target.is_relative_to(allowed) for allowed in allowed_roots):
        raise ValueError("Archive output must stay under the repository's ignored .tmp, dist, or build directory.")
    if target.suffix.lower() != ".zip":
        raise ValueError("Archive output must use a .zip suffix.")
    return target


def _write_zip(root: Path, entries: Sequence[str], output: Path) -> None:
    output = _validate_output_path(root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in entries:
            info = zipfile.ZipInfo(path, ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (root / path).read_bytes())
    with zipfile.ZipFile(output) as archive:
        if tuple(archive.namelist()) != tuple(entries):
            raise ValueError("Archive readback entries do not match the audited candidate inventory.")


def audit_repository(root: Path, *, output: Path | None = None) -> ArchiveAuditReport:
    root = root.resolve()
    entries = collect_candidate_paths(root)
    entry_set = frozenset(entries)
    errors: list[str] = []
    for path in entries:
        candidate = root / path
        if not candidate.is_file():
            errors.append(f"candidate path is not a regular file: {path}")
            continue
        errors.extend(scan_content_privacy(path, candidate.read_bytes()))
    registered_count, workflow_count, workflow_version, identity_errors = _validate_identity(root, entry_set)
    errors.extend(identity_errors)
    digest = _content_hash(root, entries)
    report = ArchiveAuditReport(
        entries=entries,
        content_sha256=digest,
        registered_node_count=registered_count,
        workflow_longcat_node_count=workflow_count,
        workflow_version=workflow_version,
        errors=tuple(sorted(set(errors))),
    )
    if output is not None and not report.errors:
        _write_zip(root, entries, output)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a deterministic Comfy custom-node release candidate archive.")
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument("--output", help="Optional ZIP path under repo-local .tmp, dist, or build.")
    parser.add_argument("--json", action="store_true", help="Emit a content-free JSON result.")
    args = parser.parse_args(argv)

    try:
        report = audit_repository(
            Path(args.root),
            output=Path(args.output) if args.output else None,
        )
    except (OSError, ValueError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"Release archive audit failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    if args.json:
        print(report.to_json())
    elif report.errors:
        for error in report.errors:
            print(f"ERROR: {error}", file=sys.stderr)
    else:
        print(
            "Release archive audit passed: "
            f"entries={len(report.entries)}, sha256={report.content_sha256}, "
            f"nodes={report.registered_node_count}, workflow_nodes={report.workflow_longcat_node_count}."
        )
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
