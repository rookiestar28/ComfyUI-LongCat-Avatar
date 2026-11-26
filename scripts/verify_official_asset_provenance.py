from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LongCat_Video.official_asset_provenance import (  # noqa: E402
    OFFICIAL_ASSET_PROVENANCE,
    OfficialAssetProvenance,
)


HF_ORIGIN = "https://huggingface.co"
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_TIMEOUT_SECONDS = 60.0
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
OID_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

JsonFetcher = Callable[[str, float], Any]


def _safe_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("invalid remote path")
    if "\\" in value:
        raise ValueError("invalid remote path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError("invalid remote path")
    return value


def _fetch_json(url: str, timeout: float) -> Any:
    if not url.startswith(HF_ORIGIN + "/"):
        raise ValueError("unapproved provenance endpoint")
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "comfyui-longcat-provenance-verifier/1"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(MAX_JSON_BYTES + 1)
    if len(payload) > MAX_JSON_BYTES:
        raise ValueError("provenance response exceeds size limit")
    document = json.loads(payload.decode("utf-8"))
    return document


def _model_url(repo_id: str) -> str:
    return f"{HF_ORIGIN}/api/models/{urllib.parse.quote(repo_id, safe='/')}/revision/main"


def _tree_url(repo_id: str, revision: str) -> str:
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    return f"{HF_ORIGIN}/api/models/{encoded_repo}/tree/{revision}?recursive=true&expand=true"


def _resolve_url(repo_id: str, revision: str, path: str) -> str:
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    encoded_path = urllib.parse.quote(_safe_relative_path(path), safe="/")
    return f"{HF_ORIGIN}/{encoded_repo}/resolve/{revision}/{encoded_path}?download=false"


def _recorded_content(provenance: OfficialAssetProvenance) -> list[dict[str, object]]:
    return [
        {
            "path": entry.path,
            "size": entry.size,
            "git_oid": entry.git_oid,
            "lfs_sha256": entry.lfs_sha256,
        }
        for entry in provenance.content
    ]


def build_recorded_report() -> dict[str, object]:
    assets = []
    for role, provenance in OFFICIAL_ASSET_PROVENANCE.items():
        assets.append(
            {
                "asset_role": role,
                "repo_id": provenance.repo_id,
                "revision": provenance.revision,
                "allow_patterns": list(provenance.allow_patterns),
                "content": _recorded_content(provenance),
            }
        )
    return {"schema_version": 1, "ok": True, "network_used": False, "assets": assets}


def _selected_tree_entries(
    provenance: OfficialAssetProvenance,
    tree: object,
) -> list[dict[str, object]]:
    if not isinstance(tree, list):
        raise ValueError("invalid tree response")
    selected: list[dict[str, object]] = []
    for raw_entry in tree:
        if not isinstance(raw_entry, Mapping) or raw_entry.get("type") != "file":
            continue
        path = _safe_relative_path(raw_entry.get("path"))
        if not any(fnmatch.fnmatchcase(path, pattern) for pattern in provenance.allow_patterns):
            continue
        size = raw_entry.get("size")
        git_oid = raw_entry.get("oid")
        lfs = raw_entry.get("lfs")
        lfs_sha256 = lfs.get("oid") if isinstance(lfs, Mapping) else None
        if not isinstance(size, int) or size <= 0:
            raise ValueError("invalid tree content size")
        if not isinstance(git_oid, str) or OID_PATTERN.fullmatch(git_oid) is None:
            raise ValueError("invalid tree Git object ID")
        if lfs_sha256 is not None and (
            not isinstance(lfs_sha256, str) or SHA256_PATTERN.fullmatch(lfs_sha256) is None
        ):
            raise ValueError("invalid tree LFS object ID")
        selected.append(
            {
                "path": path,
                "size": size,
                "git_oid": git_oid,
                "lfs_sha256": lfs_sha256,
            }
        )
    return sorted(selected, key=lambda entry: str(entry["path"]))


def _semantic_required_paths(asset_role: str) -> tuple[str, ...]:
    if asset_role == "official_sharded":
        return (
            "base_model/config.json",
            "base_model/diffusion_pytorch_model.safetensors.index.json",
            "scheduler/scheduler_config.json",
            "lora/dmd_lora.safetensors",
        )
    if asset_role == "official_int8_sharded":
        return (
            "base_model_int8/config.json",
            "base_model_int8/quantization_config.json",
            "base_model_int8/quantized_model.safetensors.index.json",
            "scheduler/scheduler_config.json",
            "lora/dmd_lora.safetensors",
        )
    if asset_role == "official_longcat_text_encoder":
        return (
            "text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/spiece.model",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        )
    if asset_role == "official_v16_sharded":
        return (
            "base_model/config.json",
            "base_model/diffusion_pytorch_model.safetensors.index.json",
            "scheduler/scheduler_config.json",
            "loraA/lora.safetensors",
            "loraB/lora.safetensors",
        )
    if asset_role == "official_v16_int8_sharded":
        return (
            "base_model_int8/config.json",
            "base_model_int8/quantization_config.json",
            "base_model_int8/quantized_model.safetensors.index.json",
            "scheduler/scheduler_config.json",
            "loraA/lora.safetensors",
            "loraB/lora.safetensors",
        )
    raise ValueError("unknown official asset role")


def _index_path(asset_role: str) -> str:
    if asset_role in ("official_sharded", "official_v16_sharded"):
        return "base_model/diffusion_pytorch_model.safetensors.index.json"
    if asset_role in ("official_int8_sharded", "official_v16_int8_sharded"):
        return "base_model_int8/quantized_model.safetensors.index.json"
    if asset_role == "official_longcat_text_encoder":
        return "text_encoder/model.safetensors.index.json"
    raise ValueError("unknown official asset role")


def _validate_remote_structure(
    provenance: OfficialAssetProvenance,
    revision: str,
    selected: Sequence[Mapping[str, object]],
    fetch_json: JsonFetcher,
    timeout: float,
) -> tuple[list[str], list[str]]:
    selected_paths = {str(entry["path"]) for entry in selected}
    missing = [path for path in _semantic_required_paths(provenance.asset_role) if path not in selected_paths]
    unsafe_references: list[str] = []

    index_path = _index_path(provenance.asset_role)
    if index_path in selected_paths:
        index = fetch_json(_resolve_url(provenance.repo_id, revision, index_path), timeout)
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            unsafe_references.append("invalid index weight_map")
        else:
            index_parent = PurePosixPath(index_path).parent
            for raw_shard in weight_map.values():
                try:
                    shard = _safe_relative_path(raw_shard)
                except ValueError:
                    unsafe_references.append("unsafe shard reference")
                    continue
                if PurePosixPath(shard).name != shard or not shard.endswith(".safetensors"):
                    unsafe_references.append("unsafe shard reference")
                    continue
                resolved = str(index_parent / shard)
                if resolved not in selected_paths:
                    missing.append(resolved)
    return sorted(set(missing)), sorted(set(unsafe_references))


def build_live_report(
    *,
    fetch_json: JsonFetcher = _fetch_json,
    timeout: float = 15.0,
) -> dict[str, object]:
    if not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise ValueError("timeout must be between 0 and 60 seconds")

    assets: list[dict[str, object]] = []
    overall_ok = True
    for role, provenance in OFFICIAL_ASSET_PROVENANCE.items():
        model = fetch_json(_model_url(provenance.repo_id), timeout)
        head_revision = model.get("sha") if isinstance(model, Mapping) else None
        if not isinstance(head_revision, str) or COMMIT_PATTERN.fullmatch(head_revision) is None:
            raise ValueError("invalid official repository HEAD")
        selected = _selected_tree_entries(
            provenance,
            fetch_json(_tree_url(provenance.repo_id, head_revision), timeout),
        )
        missing, unsafe_references = _validate_remote_structure(
            provenance,
            head_revision,
            selected,
            fetch_json,
            timeout,
        )
        recorded = _recorded_content(provenance)
        revision_matches = head_revision == provenance.revision
        content_matches = selected == sorted(recorded, key=lambda entry: str(entry["path"]))
        valid_structure = not missing and not unsafe_references
        asset_ok = revision_matches and content_matches and valid_structure
        overall_ok = overall_ok and asset_ok
        assets.append(
            {
                "asset_role": role,
                "repo_id": provenance.repo_id,
                "recorded_revision": provenance.revision,
                "head_revision": head_revision,
                "revision_matches": revision_matches,
                "content_matches": content_matches,
                "valid_structure": valid_structure,
                "missing_paths": missing,
                "unsafe_references": unsafe_references,
                "allow_patterns": list(provenance.allow_patterns),
                "candidate_content": selected,
            }
        )
    return {"schema_version": 1, "ok": overall_ok, "network_used": True, "assets": assets}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate immutable official LongCat asset provenance. Default mode is offline. "
            "Maintainer update procedure: run --check-live, review any fixed-repository HEAD/content drift, "
            "then deliberately update the typed provenance and regression expectations in one reviewed change."
        )
    )
    parser.add_argument(
        "--check-live",
        action="store_true",
        help="Opt in to read-only checks of the two fixed public Hugging Face repositories.",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout, maximum 60 seconds.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = build_live_report(timeout=args.timeout) if args.check_live else build_recorded_report()
    except Exception as exc:
        # SECURITY: never echo request, environment, credential, cache-path, or remote response details.
        print(json.dumps({"schema_version": 1, "ok": False, "error": type(exc).__name__}, sort_keys=True))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
