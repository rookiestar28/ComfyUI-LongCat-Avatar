"""Static, network-free checks for the ComfyUI package installation contract."""

import argparse
import ast
import json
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
OPTIONAL_LAZY_IMPORTS = {"audio_separator"}
IMPORT_TO_DISTRIBUTION = {
    "PIL": "pillow",
    "audio_separator": "audio-separator",
    "cv2": "opencv-python",
    "huggingface_hub": "huggingface-hub",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}
IGNORED_SOURCE_PARTS = {".git", ".planning", ".sessions", ".tmp", ".venv", "reference", "tests"}
PYTHON_310_UNION_RE = re.compile(
    r"\b(?:bool|bytes|dict|float|int|list|set|str|tuple|Path)\s*\|\s*(?:None|bool|bytes|dict|float|int|list|set|str|tuple|Path)\b"
)


def _requirement_names(path):
    names = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "http:", "https:", "git+")):
            continue
        match = re.match(r"[A-Za-z0-9_.-]+", line)
        if match:
            names.add(match.group(0).lower().replace("_", "-"))
    return names


def _runtime_sources(root):
    sources = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if any(part in IGNORED_SOURCE_PARTS or part.startswith(".venv") for part in relative.parts):
            continue
        if relative.parts[0] == "scripts":
            continue
        sources.append(path)
    return sorted(sources)


def _module_name(root, path):
    relative = path.relative_to(root)
    if relative.name == "__init__.py":
        return ".".join(relative.parts[:-1])
    return ".".join(relative.with_suffix("").parts)


def _module_index(root, sources):
    modules = {_module_name(root, path): path for path in sources}
    packages = {module for module, path in modules.items() if path.name == "__init__.py"}
    return modules, packages


def _walk_module_level(statements):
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


def _walk_deferred_imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    yield child


def _import_roots(node):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.module:
        return [node.module]
    return [alias.name for alias in node.names]


def _relative_target(current_module, imported_module, level, packages):
    current_parts = [part for part in current_module.split(".") if part]
    package_parts = current_parts if current_module in packages else current_parts[:-1]
    trim = max(level - 1, 0)
    if trim:
        package_parts = package_parts[:-trim]
    suffix = imported_module.split(".") if imported_module else []
    return ".".join(package_parts + suffix)


def _local_targets(node, current_module, modules, packages):
    targets = set()
    if isinstance(node, ast.Import):
        candidates = [alias.name for alias in node.names]
    elif node.level:
        base = _relative_target(current_module, node.module or "", node.level, packages)
        candidates = [base]
        candidates.extend(".".join(part for part in (base, alias.name) if part) for alias in node.names)
    else:
        candidates = [node.module or ""]
        candidates.extend(
            ".".join(part for part in (node.module or "", alias.name) if part) for alias in node.names
        )
    for candidate in candidates:
        if candidate in modules:
            targets.add(candidate)
    return targets


def _distribution(import_name):
    root_name = import_name.split(".", 1)[0]
    return IMPORT_TO_DISTRIBUTION.get(root_name, root_name.replace("_", "-").lower())


def _startup_import_inventory(root, sources):
    modules, packages = _module_index(root, sources)
    pending = [ENTRY_MODULE]
    visited = set()
    external = set()
    deferred = set()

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
        for node in _walk_deferred_imports(tree):
            if not _local_targets(node, module, modules, packages):
                deferred.update(_import_roots(node))

    startup_sources = sorted(modules[module].relative_to(root).as_posix() for module in visited)
    return startup_sources, external, deferred


def _declared_python(root):
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1) if match else None


def inspect_repository(root):
    root = Path(root).resolve()
    sources = _runtime_sources(root)
    startup_sources, startup_imports, deferred_imports = _startup_import_inventory(root, sources)
    requirements = _requirement_names(root / "requirements.txt")
    stdlib = set(getattr(sys, "stdlib_module_names", ()))

    host_supplied = set()
    declared = set()
    undeclared = set()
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

    optional_lazy = {
        _distribution(name)
        for name in deferred_imports
        if name.split(".", 1)[0] in OPTIONAL_LAZY_IMPORTS
    }
    python_310_sources = [
        path.relative_to(root).as_posix()
        for path in sources
        if PYTHON_310_UNION_RE.search(path.read_text(encoding="utf-8"))
    ]
    return {
        "declared_python": _declared_python(root),
        "startup_sources": startup_sources,
        "declared_startup": sorted(declared),
        "host_supplied_startup": sorted(host_supplied),
        "optional_lazy": sorted(optional_lazy),
        "undeclared_startup": sorted(undeclared),
        "python_310_syntax_sources": sorted(python_310_sources),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--expect", choices=("any", "broken", "healthy"), default="any")
    args = parser.parse_args(argv)
    result = inspect_repository(args.root)
    print(json.dumps(result, indent=2, sort_keys=True))
    broken = bool(result["undeclared_startup"] or result["python_310_syntax_sources"] and result["declared_python"] == ">=3.9")
    if args.expect == "broken" and not broken:
        return 1
    if args.expect == "healthy" and broken:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
