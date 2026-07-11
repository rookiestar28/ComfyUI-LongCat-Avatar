"""Read-only ComfyUI object-info verification for a packaged LongCat release."""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


EXPECTED_PACKAGE = "comfyui-longcat-avatar"


def evaluate_release(object_info, node_list, workflow):
    registered = set(object_info)
    expected = set(node_list)
    workflow_nodes = [
        node
        for node in workflow.get("nodes", [])
        if str(node.get("type", "")).startswith("LongCat_")
    ]
    workflow_types = {node["type"] for node in workflow_nodes}
    missing_registered = sorted(expected - registered)
    missing_workflow = sorted(workflow_types - registered)
    invalid_attribution = sorted(
        {
            node["type"]
            for node in workflow_nodes
            if node.get("properties", {}).get("cnr_id") != EXPECTED_PACKAGE
            or not re.fullmatch(r"\d+\.\d+\.\d+", str(node.get("properties", {}).get("ver", "")))
        }
    )
    return {
        "ok": not (missing_registered or missing_workflow or invalid_attribution),
        "registered_node_count": len(expected & registered),
        "expected_node_count": len(expected),
        "workflow_node_count": len(workflow_types),
        "missing_registered_nodes": missing_registered,
        "missing_workflow_nodes": missing_workflow,
        "invalid_workflow_attribution": invalid_attribution,
    }


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8188, help="Loopback ComfyUI port.")
    parser.add_argument("--node-list", type=Path, default=root / "node_list.json")
    parser.add_argument("--workflow", type=Path, default=root / "example_workflows" / "longcat-avatar1.5.json")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 0 < args.timeout <= 120:
        parser.error("--timeout must be greater than 0 and at most 120 seconds")

    try:
        node_list = json.loads(args.node_list.read_text(encoding="utf-8"))
        workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
        with urllib.request.urlopen(
            f"http://127.0.0.1:{args.port}/object_info",
            timeout=args.timeout,
        ) as response:
            object_info = json.load(response)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, urllib.error.URLError) as exc:
        print(f"ERROR: release smoke could not read required JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(node_list, dict) or not isinstance(workflow, dict) or not isinstance(object_info, dict):
        print("ERROR: node list, workflow, and object_info must be JSON objects.", file=sys.stderr)
        return 2

    result = evaluate_release(object_info, node_list, workflow)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
