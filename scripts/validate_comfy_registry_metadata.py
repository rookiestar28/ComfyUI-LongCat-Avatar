#!/usr/bin/env python3
"""Validate package metadata without publishing the independent macOS branch."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path


EXPECTED_PACKAGE_NAME = "comfyui-longcat-avatar"
EXPECTED_PUBLISHER_ID = "rookiestar"
EXPECTED_REPOSITORY = "https://github.com/rookiestar28/ComfyUI-LongCat-Avatar"
EXPECTED_OWNER = "rookiestar28"
EXPECTED_REQUIRES_COMFYUI = ">=0.22.3"
EXPECTED_AUX_ID = "rookiestar28/ComfyUI-LongCat-Avatar"
EXPECTED_CLASSIFIERS = {
    "Operating System :: MacOS",
    "Environment :: GPU :: Apple Metal",
}
EXPECTED_NODE_IDS = {
    "LongCat_Video_SM_Audio",
    "LongCat_Video_SM_AudioCrop",
    "LongCat_Video_SM_AudioWindow",
    "LongCat_Video_SM_Encode",
    "LongCat_Video_SM_MLXGenerate",
    "LongCat_Video_SM_Model",
    "LongCat_Video_SM_Sampler",
    "LongCat_Video_SM_Vocal",
    "LongCat_Video_SM_VocalModel",
    "LongCat_Video_SM_WhisperModel",
}
EXPECTED_WORKFLOW_NODE_IDS = EXPECTED_NODE_IDS - {
    "LongCat_Video_SM_AudioWindow",
    "LongCat_Video_SM_MLXGenerate",
}
FORBIDDEN_DEFAULT_DEPENDENCIES = {
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "flash-attn",
    "xformers",
    "sageattention",
    "mlx",
}
PINNED_PUBLISH_ACTION_RE = re.compile(r"Comfy-Org/publish-node-action@[0-9a-f]{40}")
PUBLISH_JOB_GUARD_RE = re.compile(
    r"(?m)^\s*if:\s*\$\{\{\s*github\.repository_owner == 'rookiestar28'\s*&&\s*"
    r"\(github\.ref == 'refs/heads/main'\s*\|\|\s*github\.ref == 'refs/heads/master'\)\s*}}\s*$"
)


def _strip_inline_comment(line: str) -> str:
    in_quote = False
    quote = ""
    escaped = False
    result = []
    for char in line:
        if escaped:
            result.append(char)
            escaped = False
            continue
        if char == "\\" and in_quote:
            result.append(char)
            escaped = True
            continue
        if char in ("'", '"'):
            if in_quote and char == quote:
                in_quote = False
                quote = ""
            elif not in_quote:
                in_quote = True
                quote = char
        if char == "#" and not in_quote:
            break
        result.append(char)
    return "".join(result).strip()


def parse_simple_toml(path: Path) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {"": {}}
    current = ""
    lines = iter(path.read_text(encoding="utf-8").splitlines())
    for raw_line in lines:
        line = _strip_inline_comment(raw_line)
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line.strip("[]")
            sections.setdefault(current, {})
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip().startswith("["):
            depth = value.count("[") - value.count("]")
            while depth > 0:
                try:
                    continuation = _strip_inline_comment(next(lines))
                except StopIteration:
                    break
                value += "\n" + continuation
                depth += continuation.count("[") - continuation.count("]")
        sections[current][key.strip()] = value.strip()
    return sections


def toml_string(raw: str | None) -> str:
    if raw is None:
        return ""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    return raw


def toml_file_reference(raw: str | None) -> str:
    if raw is None:
        return ""
    match = re.search(r'file\s*=\s*"([^"]+)"', raw)
    return match.group(1) if match else ""


def toml_array(raw: str | None) -> list[str]:
    if raw is None:
        return []
    try:
        value = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return []
    return value


def normalize_requirement(raw: str) -> str:
    value = raw.split("#", 1)[0].strip()
    match = re.fullmatch(r"([A-Za-z0-9_.-]+)(.*)", value)
    if not match:
        return ""
    name = match.group(1).lower().replace("_", "-").replace(".", "-")
    suffix = re.sub(r"\s+", "", match.group(2))
    return name + suffix


def requirements_from_file(path: Path) -> list[str]:
    return [
        normalized
        for line in path.read_text(encoding="utf-8").splitlines()
        if (normalized := normalize_requirement(line))
    ]


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[a-z0-9-]+", normalize_requirement(requirement))
    return match.group(0) if match else ""


def validate_pyproject(path: Path, *, require_finalized: bool) -> list[str]:
    errors = []
    text = path.read_text(encoding="utf-8")
    data = parse_simple_toml(path)
    project = data.get("project", {})
    urls = data.get("project.urls", {})
    comfy = data.get("tool.comfy", {})
    name = toml_string(project.get("name"))
    version = toml_string(project.get("version"))
    dependencies = toml_array(project.get("dependencies"))
    classifiers = set(toml_array(project.get("classifiers")))

    if name != EXPECTED_PACKAGE_NAME:
        errors.append(f"[project].name must be {EXPECTED_PACKAGE_NAME!r}.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]{0,98}", name) or re.search(r"[._-]{2,}", name):
        errors.append("[project].name must be a valid Comfy Registry node id.")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append("[project].version must use X.Y.Z semantic versioning.")
    if toml_string(project.get("requires-python")) != ">=3.10":
        errors.append("[project].requires-python must match the verified >=3.10 floor.")
    license_file = toml_file_reference(project.get("license"))
    if not license_file or not (path.parent / license_file).is_file():
        errors.append("[project].license must point to the existing LICENSE file.")
    if not dependencies:
        errors.append("[project].dependencies must be an explicit non-empty array.")
    if "dependencies" in toml_array(project.get("dynamic")) or "[tool.setuptools.dynamic]" in text:
        errors.append("Package dependencies must not use setuptools dynamic metadata.")
    if sorted(normalize_requirement(item) for item in dependencies) != sorted(
        requirements_from_file(path.parent / "requirements.txt")
    ):
        errors.append("[project].dependencies must exactly match root requirements.txt.")
    dependency_names = {_requirement_name(item) for item in dependencies}
    if dependency_names & FORBIDDEN_DEFAULT_DEPENDENCIES:
        errors.append("Default dependencies must not replace host accelerator stacks or install MLX.")
    if any("@" in item or "://" in item or "--index" in item for item in dependencies):
        errors.append("[project].dependencies must not contain VCS, URL, or alternate-index requirements.")
    if classifiers != EXPECTED_CLASSIFIERS:
        errors.append("[project].classifiers must describe only macOS and Apple Metal on this branch.")
    if toml_string(comfy.get("PublisherId")) != EXPECTED_PUBLISHER_ID:
        errors.append(f"[tool.comfy].PublisherId must be {EXPECTED_PUBLISHER_ID!r}.")
    if not toml_string(comfy.get("DisplayName")):
        errors.append("[tool.comfy].DisplayName must be set.")
    if toml_string(comfy.get("requires-comfyui")) != EXPECTED_REQUIRES_COMFYUI:
        errors.append(f"[tool.comfy].requires-comfyui must be {EXPECTED_REQUIRES_COMFYUI!r}.")
    if toml_string(urls.get("Repository")) != EXPECTED_REPOSITORY:
        errors.append(f"[project.urls].Repository must be {EXPECTED_REPOSITORY!r}.")
    icon = toml_string(comfy.get("Icon"))
    if icon and not re.match(r"https?://", icon) and not (path.parent / icon).is_file():
        errors.append("[tool.comfy].Icon must be a URL or existing repository path.")
    if require_finalized and "TODO" in text:
        errors.append("Finalized metadata must not contain TODO placeholders.")
    return errors


def validate_comfyignore(path: Path) -> list[str]:
    required_patterns = {
        ".github/",
        ".planning/",
        ".sessions/",
        "reference/",
        "tests/",
        ".venv-wsl/",
        "AGENTS.md",
        "ROADMAP.md",
    }
    if not path.is_file():
        return [".comfyignore is required for package archives."]
    patterns = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    return [f".comfyignore is missing required pattern: {item}" for item in sorted(required_patterns - patterns)]


def validate_publish_workflow(path: Path) -> list[str]:
    if not path.is_file():
        return [".github/workflows/publish.yml is required."]
    text = path.read_text(encoding="utf-8")
    errors = []
    if "REGISTRY_ACCESS_TOKEN" not in text:
        errors.append("Publish workflow must use the REGISTRY_ACCESS_TOKEN secret.")
    if f"github.repository_owner == '{EXPECTED_OWNER}'" not in text:
        errors.append("Publish workflow must gate execution to the expected repository owner.")
    if not PUBLISH_JOB_GUARD_RE.search(text):
        errors.append("Publish workflow must allow only explicit main/master refs, including manual dispatch.")
    if "github.ref != 'refs/heads/macOS-MLX'" in text:
        errors.append("Publish workflow must use an allowlist rather than a macOS branch denylist.")
    if "--require-finalized" not in text:
        errors.append("Publish workflow must run finalized metadata validation.")
    if not PINNED_PUBLISH_ACTION_RE.search(text):
        errors.append("Publish workflow must pin the publish action to a commit SHA.")
    if "Comfy-Org/publish-node-action@main" in text:
        errors.append("Publish workflow must not use a floating publish action ref.")
    return errors


def validate_node_list(path: Path) -> list[str]:
    if not path.is_file():
        return ["node_list.json is required for V3 node discovery."]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"node_list.json must be valid UTF-8 JSON: {exc}"]
    if not isinstance(data, dict):
        return ["node_list.json must be an object keyed by node id."]
    errors = []
    if set(data) != EXPECTED_NODE_IDS:
        errors.append(
            "node_list.json ids must exactly match the ten macOS V3 nodes; "
            f"missing={sorted(EXPECTED_NODE_IDS - set(data))}, extra={sorted(set(data) - EXPECTED_NODE_IDS)}."
        )
    if any(not isinstance(value, str) or not value.strip() for value in data.values()):
        errors.append("node_list.json descriptions must be non-empty strings.")
    serialized = path.read_text(encoding="utf-8")
    for forbidden in (".planning", "reference/", ".sessions", "/home/", "/Users/", "B:\\"):
        if forbidden in serialized:
            errors.append(f"node_list.json contains forbidden internal marker: {forbidden}")
    return errors


def validate_example_workflow(path: Path, *, expected_version: str) -> list[str]:
    if not path.is_file():
        return ["The public LongCat workflow is required."]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"The public workflow must be valid UTF-8 JSON: {exc}"]
    custom_nodes = [node for node in data.get("nodes", []) if str(node.get("type", "")).startswith("LongCat_")]
    errors = []
    custom_types = {node.get("type") for node in custom_nodes}
    if custom_types != EXPECTED_WORKFLOW_NODE_IDS:
        errors.append("The public workflow must contain the intentional eight-node LongCat subset.")
    for node in custom_nodes:
        properties = node.get("properties", {})
        if properties.get("aux_id") != EXPECTED_AUX_ID:
            errors.append(f"Workflow node {node.get('type')} must use aux_id {EXPECTED_AUX_ID!r}.")
        if "cnr_id" in properties:
            errors.append(f"Workflow node {node.get('type')} must not claim the main Registry package.")
        if properties.get("ver") != expected_version:
            errors.append(f"Workflow node {node.get('type')} must match package version {expected_version!r}.")
    text = path.read_text(encoding="utf-8")
    for forbidden in (".planning/", "reference/", ".sessions/", "/home/", "/mnt/", "B:\\"):
        if forbidden in text:
            errors.append(f"Public workflow contains forbidden path marker: {forbidden}")
    return errors


def validate_readme(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    errors = []
    if not re.search(r"git clone[^\n]*--branch\s+macOS-MLX[^\n]*--single-branch", text):
        errors.append("README must explicitly clone the macOS-MLX branch.")
    if "Registry package installs the CUDA/main release" not in text:
        errors.append("README must distinguish the Registry main package from this branch.")
    if not re.search(r"longcat-avatar-mlx@8bba8bb\b", text):
        errors.append("README must pin the audited external MLX runner revision.")
    return errors


def validate_repository(root: Path, *, require_finalized: bool) -> list[str]:
    pyproject_path = root / "pyproject.toml"
    pyproject = parse_simple_toml(pyproject_path)
    package_version = toml_string(pyproject.get("project", {}).get("version"))
    errors = []
    errors.extend(validate_pyproject(pyproject_path, require_finalized=require_finalized))
    errors.extend(validate_comfyignore(root / ".comfyignore"))
    errors.extend(validate_publish_workflow(root / ".github" / "workflows" / "publish.yml"))
    errors.extend(validate_node_list(root / "node_list.json"))
    errors.extend(
        validate_example_workflow(
            root / "example_workflows" / "longcat-avatar1.5.json",
            expected_version=package_version,
        )
    )
    errors.extend(validate_readme(root / "README.md"))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Repository root to validate.")
    parser.add_argument("--require-finalized", action="store_true")
    args = parser.parse_args(argv)
    errors = validate_repository(Path(args.root).resolve(), require_finalized=args.require_finalized)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("macOS package metadata validation passed; no publication was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
