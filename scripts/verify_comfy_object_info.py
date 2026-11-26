"""Read-only ComfyUI object-info verification for a packaged LongCat release."""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


EXPECTED_PACKAGE = "comfyui-longcat-avatar"
LONGCAT_PREFIX = "LongCat_"
MAX_LOCAL_JSON_BYTES = 1024 * 1024
MAX_HTTP_JSON_BYTES = 16 * 1024 * 1024
SCHEMA_FIELDS = (
    "display_name",
    "category",
    "input_order",
    "output",
    "output_name",
    "output_node",
    "has_intermediate_output",
)
OPTIONAL_SCHEMA_FIELDS = ("search_aliases", "essentials_category", "price_badge")


def _serialized_input_types(actual_schema, expected_order):
    actual_inputs = actual_schema.get("input")
    if not isinstance(actual_inputs, dict):
        return None
    normalized = {}
    for group, names in expected_order.items():
        group_inputs = actual_inputs.get(group)
        if not isinstance(group_inputs, dict):
            return None
        kinds = []
        for name in names:
            specification = group_inputs.get(name)
            if not isinstance(specification, (list, tuple)) or not specification:
                return None
            value = specification[0]
            kinds.append("COMBO" if isinstance(value, list) else value)
        normalized[group] = kinds
    return normalized


def evaluate_release(object_info, node_list, workflow, *, contract=None, extensions=None, system_stats=None):
    registered = set(object_info)
    expected = set(node_list)
    raw_workflow_nodes = workflow.get("nodes", [])
    if not isinstance(raw_workflow_nodes, list):
        raw_workflow_nodes = []
    workflow_nodes = [
        node
        for node in raw_workflow_nodes
        if isinstance(node, dict) and str(node.get("type", "")).startswith(LONGCAT_PREFIX)
    ]
    workflow_types = {node["type"] for node in workflow_nodes}
    missing_registered = sorted(expected - registered)
    unexpected_registered = sorted(
        node_id for node_id in registered - expected if isinstance(node_id, str) and node_id.startswith(LONGCAT_PREFIX)
    )
    missing_workflow = sorted(workflow_types - registered)
    invalid_attribution = sorted(
        {
            node["type"]
            for node in workflow_nodes
            if not isinstance(node.get("properties"), dict)
            or node["properties"].get("cnr_id") != EXPECTED_PACKAGE
            or not re.fullmatch(r"\d+\.\d+\.\d+", str(node["properties"].get("ver", "")))
        }
    )
    schema_mismatches = []
    invalid_python_module_nodes = []
    missing_extensions = []
    unexpected_extensions = []
    core_version_match = None
    if contract is not None:
        expected_module = contract["package"]["python_module"]
        for node_id, expected_schema in contract["nodes"].items():
            actual_schema = object_info.get(node_id)
            if not isinstance(actual_schema, dict):
                continue
            for field in SCHEMA_FIELDS:
                if actual_schema.get(field) != expected_schema.get(field):
                    schema_mismatches.append(f"{node_id}:{field}")
            for field in OPTIONAL_SCHEMA_FIELDS:
                if field in expected_schema and (
                    field not in actual_schema
                    or type(actual_schema[field]) is not type(expected_schema[field])
                    or actual_schema[field] != expected_schema[field]
                ):
                    schema_mismatches.append(f"{node_id}:{field}")
            if _serialized_input_types(actual_schema, expected_schema["input_order"]) != expected_schema["input_type"]:
                schema_mismatches.append(f"{node_id}:input_type")
            if actual_schema.get("python_module") != expected_module:
                invalid_python_module_nodes.append(node_id)
        extension_set = set(extensions or [])
        expected_extensions = set(contract["package"]["extensions"])
        missing_extensions = sorted(expected_extensions - extension_set)
        package_name = expected_module.rsplit(".", 1)[-1]
        extension_prefix = f"/extensions/{package_name}/"
        unexpected_extensions = sorted(
            path for path in extension_set - expected_extensions if path.startswith(extension_prefix)
        )
        actual_core_version = (system_stats or {}).get("system", {}).get("comfyui_version")
        core_version_match = actual_core_version == contract["core"]["version"]

    compatibility_issues = (
        missing_registered
        or unexpected_registered
        or missing_workflow
        or invalid_attribution
        or schema_mismatches
        or invalid_python_module_nodes
        or missing_extensions
        or unexpected_extensions
        or core_version_match is False
    )
    return {
        "ok": not compatibility_issues,
        "registered_node_count": len(expected & registered),
        "expected_node_count": len(expected),
        "workflow_node_count": len(workflow_types),
        "missing_registered_nodes": missing_registered,
        "unexpected_registered_nodes": unexpected_registered,
        "missing_workflow_nodes": missing_workflow,
        "invalid_workflow_attribution": invalid_attribution,
        "schema_mismatches": sorted(schema_mismatches),
        "invalid_python_module_nodes": sorted(invalid_python_module_nodes),
        "missing_extensions": missing_extensions,
        "unexpected_extensions": unexpected_extensions,
        "core_version_match": core_version_match,
    }


def _read_local_json(path):
    if path.stat().st_size > MAX_LOCAL_JSON_BYTES:
        raise ValueError("local JSON is too large")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_loopback_json(port, endpoint, timeout):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/{endpoint}", timeout=timeout) as response:
        payload = response.read(MAX_HTTP_JSON_BYTES + 1)
    if len(payload) > MAX_HTTP_JSON_BYTES:
        raise ValueError("host response is too large")
    return json.loads(payload)


def _valid_contract(contract, node_list):
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        return False
    core = contract.get("core")
    package = contract.get("package")
    nodes = contract.get("nodes")
    if not isinstance(core, dict) or not isinstance(core.get("version"), str):
        return False
    commit_parts = core.get("commit_parts")
    if not isinstance(commit_parts, list) or len(commit_parts) != 5 or any(
        not isinstance(part, str) or not re.fullmatch(r"[0-9a-f]{8}", part) for part in commit_parts
    ):
        return False
    if not isinstance(package, dict) or not isinstance(package.get("python_module"), str):
        return False
    if not isinstance(package.get("extensions"), list) or any(
        not isinstance(path, str) or not path.startswith("/extensions/") for path in package["extensions"]
    ):
        return False
    if not isinstance(nodes, dict) or set(nodes) != set(node_list):
        return False
    return all(
        isinstance(schema, dict)
        and all(field in schema for field in SCHEMA_FIELDS)
        and isinstance(schema.get("input_order"), dict)
        and isinstance(schema.get("input_type"), dict)
        and set(schema["input_type"]) == set(schema["input_order"])
        and all(
            isinstance(names, list)
            and all(isinstance(name, str) and name for name in names)
            and isinstance(schema["input_type"][group], list)
            and len(schema["input_type"][group]) == len(names)
            and all(isinstance(kind, str) and kind for kind in schema["input_type"][group])
            for group, names in schema["input_order"].items()
        )
        for schema in nodes.values()
    )


def _valid_workflow(workflow):
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        return False
    for node in workflow["nodes"]:
        if not isinstance(node, dict):
            return False
        if str(node.get("type", "")).startswith(LONGCAT_PREFIX) and not isinstance(node.get("properties"), dict):
            return False
    return True


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8188, help="Loopback ComfyUI port.")
    parser.add_argument("--node-list", type=Path, default=root / "node_list.json")
    parser.add_argument("--workflow", type=Path, default=root / "example_workflows" / "longcat-avatar1.5.json")
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 0 < args.timeout <= 120:
        parser.error("--timeout must be greater than 0 and at most 120 seconds")

    try:
        node_list = _read_local_json(args.node_list)
        workflow = _read_local_json(args.workflow)
        object_info = _read_loopback_json(args.port, "object_info", args.timeout)
        contract = _read_local_json(args.contract) if args.contract is not None else None
        extensions = _read_loopback_json(args.port, "extensions", args.timeout) if contract is not None else None
        system_stats = _read_loopback_json(args.port, "system_stats", args.timeout) if contract is not None else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, urllib.error.URLError, ValueError):
        print("ERROR: release smoke could not read required JSON.", file=sys.stderr)
        return 2
    if not isinstance(node_list, dict) or not _valid_workflow(workflow) or not isinstance(object_info, dict):
        print("ERROR: node list, workflow, and object_info must be JSON objects.", file=sys.stderr)
        return 2
    if contract is not None and (
        not _valid_contract(contract, node_list)
        or not isinstance(extensions, list)
        or any(not isinstance(path, str) for path in extensions)
        or not isinstance(system_stats, dict)
        or not isinstance(system_stats.get("system"), dict)
        or not isinstance(system_stats["system"].get("comfyui_version"), str)
    ):
        print("ERROR: current-host contract or endpoint payload is invalid.", file=sys.stderr)
        return 2

    result = evaluate_release(
        object_info,
        node_list,
        workflow,
        contract=contract,
        extensions=extensions,
        system_stats=system_stats,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
