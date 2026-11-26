#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path


EXPECTED_PACKAGE_NAME = "comfyui-longcat-avatar"
REQUIRED_EXAMPLE_WORKFLOWS = ("longcat-avatar1.5.json", "longcat-avatar1.6.json")
EXPECTED_PUBLISHER_ID = "rookiestar"
EXPECTED_REPOSITORY = "https://github.com/rookiestar28/ComfyUI-LongCat-Avatar"
EXPECTED_OWNER = "rookiestar28"
EXPECTED_REQUIRES_COMFYUI = ">=0.22.3"
EXPECTED_NODE_IDS = {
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
PINNED_PUBLISH_ACTION_RE = re.compile(r"Comfy-Org/publish-node-action@[0-9a-f]{40}")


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


def validate_pyproject(path: Path, *, require_finalized: bool) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    data = parse_simple_toml(path)
    project = data.get("project", {})
    urls = data.get("project.urls", {})
    comfy = data.get("tool.comfy", {})

    name = toml_string(project.get("name"))
    version = toml_string(project.get("version"))
    repository = toml_string(urls.get("Repository"))
    publisher_id = toml_string(comfy.get("PublisherId"))
    display_name = toml_string(comfy.get("DisplayName"))
    icon = toml_string(comfy.get("Icon"))
    requires_comfyui = toml_string(comfy.get("requires-comfyui"))
    license_file = toml_file_reference(project.get("license"))
    dependencies = toml_array(project.get("dependencies"))

    if name != EXPECTED_PACKAGE_NAME:
        errors.append(f"[project].name must be {EXPECTED_PACKAGE_NAME!r}.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]{0,98}", name):
        errors.append("[project].name must be a valid Comfy Registry node id.")
    if re.search(r"[._-]{2,}", name):
        errors.append("[project].name must not contain consecutive special characters.")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append("[project].version must use X.Y.Z semantic versioning.")
    if "readme" not in project:
        errors.append("[project].readme is required for registry metadata.")
    if "requires-python" not in project:
        errors.append("[project].requires-python is required for registry metadata.")
    if not license_file or not (path.parent / license_file).is_file():
        errors.append("[project].license must point to an existing LICENSE file.")
    if not dependencies:
        errors.append("[project].dependencies must be an explicit non-empty array.")
    if "dependencies" in toml_array(project.get("dynamic")) or "[tool.setuptools.dynamic]" in text:
        errors.append("Registry dependencies must not use setuptools dynamic metadata.")
    normalized_project = [normalize_requirement(item) for item in dependencies]
    normalized_requirements = requirements_from_file(path.parent / "requirements.txt")
    if sorted(normalized_project) != sorted(normalized_requirements):
        errors.append("[project].dependencies must exactly match root requirements.txt.")
    if any("@" in item or "://" in item for item in dependencies):
        errors.append("[project].dependencies must not contain direct URL or VCS requirements.")
    if publisher_id != EXPECTED_PUBLISHER_ID:
        errors.append(f"[tool.comfy].PublisherId must be {EXPECTED_PUBLISHER_ID!r}.")
    if not display_name:
        errors.append("[tool.comfy].DisplayName must be set.")
    if requires_comfyui != EXPECTED_REQUIRES_COMFYUI:
        errors.append(f"[tool.comfy].requires-comfyui must be {EXPECTED_REQUIRES_COMFYUI!r}.")
    if repository != EXPECTED_REPOSITORY:
        errors.append(f"[project.urls].Repository must be {EXPECTED_REPOSITORY!r}.")
    if icon and not re.match(r"https?://", icon) and not (path.parent / icon).is_file():
        errors.append("[tool.comfy].Icon must be a URL or an existing repository path.")
    if "smthemex/ComfyUI_LongCat_Avatar" in text or 'PublisherId = "smthemex"' in text:
        errors.append("Registry metadata must not retain stale upstream publication identity.")
    if require_finalized and "TODO" in text:
        errors.append("Finalized registry metadata must not contain TODO placeholders.")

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
        return [".comfyignore is required for registry packaging."]
    patterns = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    missing = sorted(required_patterns - patterns)
    return [f".comfyignore is missing required pattern: {pattern}" for pattern in missing]


def validate_workflow(path: Path) -> list[str]:
    if not path.is_file():
        return [".github/workflows/publish.yml is required."]
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    if "REGISTRY_ACCESS_TOKEN" not in text:
        errors.append("Publish workflow must use the REGISTRY_ACCESS_TOKEN secret.")
    if f"github.repository_owner == '{EXPECTED_OWNER}'" not in text:
        errors.append("Publish workflow must gate execution to the expected repository owner.")
    if "--require-finalized" not in text:
        errors.append("Publish workflow must run finalized registry metadata validation.")
    if not PINNED_PUBLISH_ACTION_RE.search(text):
        errors.append("Publish workflow must pin Comfy-Org/publish-node-action to a commit SHA.")
    if "Comfy-Org/publish-node-action@main" in text:
        errors.append("Publish workflow must not use a floating publish action ref.")
    return errors


def validate_node_list(path: Path) -> list[str]:
    if not path.is_file():
        return ["node_list.json is required for V3 Registry node discovery."]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"node_list.json must be valid UTF-8 JSON: {exc}"]
    if not isinstance(data, dict):
        return ["node_list.json must be a JSON object keyed by node id."]
    errors = []
    actual = set(data)
    if actual != EXPECTED_NODE_IDS:
        errors.append(
            "node_list.json ids must exactly match the nine V3 nodes; "
            f"missing={sorted(EXPECTED_NODE_IDS - actual)}, extra={sorted(actual - EXPECTED_NODE_IDS)}."
        )
    if any(value is not None and not isinstance(value, str) for value in data.values()):
        errors.append("node_list.json descriptions must be strings or null.")
    return errors


def validate_example_workflow(path: Path, *, expected_version: str) -> list[str]:
    if not path.is_file():
        return ["The public LongCat workflow is required."]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"The public LongCat workflow must be valid UTF-8 JSON: {exc}"]
    errors = []
    custom_nodes = [node for node in data.get("nodes", []) if str(node.get("type", "")).startswith("LongCat_")]
    if not custom_nodes:
        errors.append("The public workflow must contain LongCat nodes.")
    for node in custom_nodes:
        properties = node.get("properties", {})
        if properties.get("cnr_id") != EXPECTED_PACKAGE_NAME:
            errors.append(f"Workflow node {node.get('type')} must use cnr_id {EXPECTED_PACKAGE_NAME!r}.")
        if properties.get("ver") != expected_version:
            errors.append(f"Workflow node {node.get('type')} must match package version {expected_version!r}.")
    text = path.read_text(encoding="utf-8")
    for forbidden in (".planning/", "reference/", ".sessions/", "/home/", "/mnt/"):
        if forbidden in text:
            errors.append(f"Public workflow contains forbidden internal path marker: {forbidden}")
    return errors


def validate_repository(root: Path, *, require_finalized: bool) -> list[str]:
    errors: list[str] = []
    pyproject_path = root / "pyproject.toml"
    pyproject = parse_simple_toml(pyproject_path)
    package_version = toml_string(pyproject.get("project", {}).get("version"))
    errors.extend(validate_pyproject(pyproject_path, require_finalized=require_finalized))
    errors.extend(validate_comfyignore(root / ".comfyignore"))
    errors.extend(validate_workflow(root / ".github" / "workflows" / "publish.yml"))
    errors.extend(validate_node_list(root / "node_list.json"))
    # CRITICAL: validate every public example workflow, not one named file. Each model version ships its own
    # example, and an example that is not covered here would reach the Registry with no check on its package
    # attribution, its node version, or its path markers.
    for workflow_path in example_workflow_paths(root):
        errors.extend(
            f"{workflow_path.name}: {error}"
            for error in validate_example_workflow(workflow_path, expected_version=package_version)
        )
    return errors


def example_workflow_paths(root: Path) -> list[Path]:
    """The example workflows the repository must carry, plus any other `longcat-avatar*.json` present."""
    folder = root / "example_workflows"
    names = set(REQUIRED_EXAMPLE_WORKFLOWS) | {path.name for path in folder.glob("longcat-avatar*.json")}
    return [folder / name for name in sorted(names)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Comfy Registry publishing metadata.")
    parser.add_argument("--root", default=".", help="Repository root to validate.")
    parser.add_argument(
        "--require-finalized",
        action="store_true",
        help="Fail if registry metadata still contains placeholders.",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    errors = validate_repository(root, require_finalized=args.require_finalized)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Comfy Registry metadata validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
