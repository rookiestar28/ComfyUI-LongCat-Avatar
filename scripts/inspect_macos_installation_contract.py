"""Static, network-free checks for the independent macOS-MLX install contract."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path


ENTRY_MODULE = ""
HOST_SUPPLIED_IMPORTS = {
    "aiohttp",
    "av",
    "comfy",
    "comfy_api",
    "cv2",
    "folder_paths",
    "nodes",
    "psutil",
    "server",
    "torch",
    "torchaudio",
    "torchvision",
    "yaml",
}
IMPORT_TO_DISTRIBUTION = {
    "PIL": "pillow",
    "audio_separator": "audio-separator",
    "cv2": "opencv-python",
    "huggingface_hub": "huggingface-hub",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "typing_extensions": "typing-extensions",
    "yaml": "pyyaml",
}
IGNORED_SOURCE_PARTS = {".git", ".planning", ".sessions", ".tmp", ".venv", "reference", "tests"}
PYTHON_310_UNION_RE = re.compile(
    r"\b(?:bool|bytes|dict|float|int|list|set|str|tuple|Path)\s*\|\s*"
    r"(?:None|bool|bytes|dict|float|int|list|set|str|tuple|Path)\b"
)
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
GIT_HASH_RE = re.compile(r"^[0-9a-f]{4,40}$", re.IGNORECASE)


def _requirement_names(path: Path) -> set[str]:
    names = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "http:", "https:", "git+")):
            continue
        match = re.match(r"[A-Za-z0-9_.-]+", line)
        if match:
            names.add(match.group(0).lower().replace("_", "-"))
    return names


def _runtime_sources(root: Path) -> list[Path]:
    sources = []
    for current_root, directories, filenames in os.walk(root):
        relative_root = Path(current_root).relative_to(root)
        directories[:] = [
            name
            for name in directories
            if name not in IGNORED_SOURCE_PARTS and not name.startswith(".venv")
        ]
        if relative_root.parts and relative_root.parts[0] == "scripts":
            directories.clear()
            continue
        sources.extend(Path(current_root) / name for name in filenames if name.endswith(".py"))
    return sorted(sources)


def _module_name(root: Path, path: Path) -> str:
    relative = path.relative_to(root)
    if relative.name == "__init__.py":
        return ".".join(relative.parts[:-1])
    return ".".join(relative.with_suffix("").parts)


def _module_index(root: Path, sources: list[Path]) -> tuple[dict[str, Path], set[str]]:
    modules = {_module_name(root, path): path for path in sources}
    packages = {module for module, path in modules.items() if path.name == "__init__.py"}
    return modules, packages


def _walk_module_level(statements: list[ast.stmt]):
    for statement in statements:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            yield statement
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        else:
            for child in ast.iter_child_nodes(statement):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if hasattr(child, "body") and isinstance(child.body, list):
                    yield from _walk_module_level(child.body)
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    yield child


def _import_roots(node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.module:
        return [node.module]
    return [alias.name for alias in node.names]


def _relative_target(current_module: str, imported_module: str, level: int, packages: set[str]) -> str:
    current_parts = [part for part in current_module.split(".") if part]
    package_parts = current_parts if current_module in packages else current_parts[:-1]
    trim = max(level - 1, 0)
    if trim:
        package_parts = package_parts[:-trim]
    suffix = imported_module.split(".") if imported_module else []
    return ".".join(package_parts + suffix)


def _local_targets(
    node: ast.Import | ast.ImportFrom,
    current_module: str,
    modules: dict[str, Path],
    packages: set[str],
) -> set[str]:
    if isinstance(node, ast.Import):
        candidates = [alias.name for alias in node.names]
    elif node.level:
        base = _relative_target(current_module, node.module or "", node.level, packages)
        candidates = [base]
        candidates.extend(".".join(part for part in (base, alias.name) if part) for alias in node.names)
    else:
        candidates = [node.module or ""]
        candidates.extend(".".join(part for part in (node.module or "", alias.name) if part) for alias in node.names)
    return {candidate for candidate in candidates if candidate in modules}


def _distribution(import_name: str) -> str:
    root_name = import_name.split(".", 1)[0]
    return IMPORT_TO_DISTRIBUTION.get(root_name, root_name.replace("_", "-").lower())


def _startup_import_inventory(root: Path, sources: list[Path]) -> tuple[list[str], set[str]]:
    modules, packages = _module_index(root, sources)
    pending = [ENTRY_MODULE]
    visited = set()
    external = set()
    while pending:
        module = pending.pop()
        if module in visited or module not in modules:
            continue
        visited.add(module)
        tree = ast.parse(modules[module].read_text(encoding="utf-8"), filename=str(modules[module]))
        for node in _walk_module_level(tree.body):
            local = _local_targets(node, module, modules, packages)
            pending.extend(local - visited)
            if not local:
                external.update(_import_roots(node))
    startup_sources = sorted(modules[module].relative_to(root).as_posix() for module in visited)
    return startup_sources, external


def _declared_python(pyproject_text: str) -> str:
    match = re.search(r'^requires-python\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    return match.group(1) if match else ""


def _requires_comfyui(pyproject_text: str) -> str:
    match = re.search(r'^requires-comfyui\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    return match.group(1) if match else ""


def _classifiers(pyproject_text: str) -> list[str]:
    match = re.search(r"(?ms)^classifiers\s*=\s*\[(.*?)^\]", pyproject_text)
    return re.findall(r'"([^"]+)"', match.group(1)) if match else []


def _dependency_metadata(pyproject_text: str) -> str:
    project_match = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", pyproject_text)
    project = project_match.group(1) if project_match else ""
    if re.search(r"(?m)^dependencies\s*=\s*\[", project):
        return "explicit"
    if re.search(r'(?m)^dynamic\s*=.*"dependencies"', project) and "[tool.setuptools.dynamic]" in pyproject_text:
        return "dynamic"
    return "missing"


def _registered_node_ids(extension_source: str, node_source: str) -> tuple[list[str], list[str]]:
    class_to_id = {}
    for node in ast.parse(node_source).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.keyword) or child.arg != "node_id":
                continue
            if isinstance(child.value, ast.Constant) and isinstance(child.value.value, str):
                class_to_id[node.name] = child.value.value

    registered_classes = set()
    for node in ast.walk(ast.parse(extension_source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != "get_node_list":
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Return) and isinstance(child.value, ast.List):
                registered_classes.update(
                    item.id for item in child.value.elts if isinstance(item, ast.Name)
                )

    registered = sorted(class_to_id[name] for name in registered_classes if name in class_to_id)
    schema_only = sorted(set(class_to_id.values()) - set(registered))
    return registered, schema_only


def _workflow_report(path: Path) -> tuple[list[str], bool]:
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = [node for node in workflow.get("nodes", []) if str(node.get("type", "")).startswith("LongCat_")]
    node_ids = sorted({node["type"] for node in nodes})
    provenance_complete = bool(nodes) and all(
        isinstance(node.get("properties"), dict)
        and bool(node["properties"].get("cnr_id") or node["properties"].get("aux_id"))
        and _valid_version(node["properties"].get("ver"))
        for node in nodes
    )
    return node_ids, provenance_complete


def _valid_version(value) -> bool:
    return isinstance(value, str) and (value == "unknown" or bool(SEMVER_RE.fullmatch(value)) or bool(GIT_HASH_RE.fullmatch(value)))


def _triton_guarded(root: Path) -> bool:
    path = root / "LongCat_Video" / "longcat_video" / "block_sparse_attention" / "bsa_interface.py"
    text = path.read_text(encoding="utf-8")
    return "try:" in text and "import triton" in text and "_TRITON_IMPORT_ERROR" in text


def inspect_repository(root: Path) -> dict:
    root = root.resolve()
    sources = _runtime_sources(root)
    startup_sources, startup_imports = _startup_import_inventory(root, sources)
    requirements = _requirement_names(root / "requirements.txt")
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    undeclared = set()
    declared = set()
    host_supplied = set()
    for import_name in startup_imports:
        import_root = import_name.split(".", 1)[0]
        if import_root in stdlib or import_root == "__future__":
            continue
        if import_root in HOST_SUPPLIED_IMPORTS:
            host_supplied.add(import_root)
            continue
        distribution = _distribution(import_root)
        if distribution in requirements:
            declared.add(distribution)
        else:
            undeclared.add(distribution)

    guarded_optional = []
    if "triton" in undeclared and _triton_guarded(root):
        undeclared.remove("triton")
        guarded_optional.append("triton")

    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    python_310_sources = sorted(
        path.relative_to(root).as_posix()
        for path in sources
        if PYTHON_310_UNION_RE.search(path.read_text(encoding="utf-8"))
    )
    declared_python = _declared_python(pyproject_text)
    required_floor = "3.10" if python_310_sources else "3.9"
    registered, schema_only = _registered_node_ids(
        (root / "__init__.py").read_text(encoding="utf-8"),
        (root / "LongCat_Video_node.py").read_text(encoding="utf-8"),
    )
    workflow_nodes, provenance_complete = _workflow_report(root / "example_workflows" / "longcat-avatar1.5.json")
    node_list_path = root / "node_list.json"
    node_list_ids = sorted(json.loads(node_list_path.read_text(encoding="utf-8"))) if node_list_path.is_file() else []
    classifiers = _classifiers(pyproject_text)
    dependency_metadata = _dependency_metadata(pyproject_text)
    requires_comfyui = _requires_comfyui(pyproject_text)
    readme = (root / "README.md").read_text(encoding="utf-8")
    publish_workflow = (root / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    readme_selects_branch = bool(
        re.search(r"git clone[^\n]*(?:--branch|-b)\s+macOS-MLX(?:\s|$)", readme)
    )
    publish_ref_guarded = bool(
        re.search(
            r"(?m)^\s*if:\s*\$\{\{\s*github\.repository_owner == 'rookiestar28'\s*&&\s*"
            r"\(github\.ref == 'refs/heads/main'\s*\|\|\s*github\.ref == 'refs/heads/master'\)\s*}}\s*$",
            publish_workflow,
        )
    )

    python_broken = declared_python == ">=3.9" and required_floor == "3.10"
    startup_broken = bool(undeclared or python_broken)
    expected_classifiers = {"Operating System :: MacOS", "Environment :: GPU :: Apple Metal"}
    package_broken = bool(
        not node_list_path.is_file()
        or node_list_ids != registered
        or not provenance_complete
        or dependency_metadata != "explicit"
        or not requires_comfyui
        or set(classifiers) != expected_classifiers
        or not readme_selects_branch
    )
    distribution_broken = not publish_ref_guarded
    healthy = not (startup_broken or package_broken or distribution_broken)

    return {
        "healthy": healthy,
        "startup": {
            "broken": startup_broken,
            "mandatory_undeclared": sorted(undeclared),
            "guarded_optional": sorted(guarded_optional),
            "declared": sorted(declared),
            "host_supplied": sorted(host_supplied),
            "sources": startup_sources,
        },
        "python": {
            "broken": python_broken,
            "declared": declared_python,
            "required_floor": required_floor,
            "floor_sources": python_310_sources,
        },
        "nodes": {
            "registered": registered,
            "schema_only": schema_only,
            "workflow": workflow_nodes,
            "registered_only": sorted(set(registered) - set(workflow_nodes)),
        },
        "workflow": {"provenance_complete": provenance_complete},
        "package": {
            "broken": package_broken,
            "node_list_present": node_list_path.is_file(),
            "node_list_ids": node_list_ids,
            "dependency_metadata": dependency_metadata,
            "requires_comfyui": requires_comfyui,
            "classifiers": classifiers,
        },
        "docs": {"readme_selects_branch": readme_selects_branch},
        "distribution": {
            "broken": distribution_broken,
            "publish_ref_guarded": publish_ref_guarded,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--expect", choices=("any", "broken", "startup-healthy", "package-healthy", "healthy"), default="any")
    args = parser.parse_args(argv)
    report = inspect_repository(args.root)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.expect == "broken":
        return 0 if not report["healthy"] else 1
    if args.expect == "startup-healthy":
        return 0 if not report["startup"]["broken"] else 1
    if args.expect == "package-healthy":
        return 0 if not report["startup"]["broken"] and not report["package"]["broken"] else 1
    if args.expect == "healthy":
        return 0 if report["healthy"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
