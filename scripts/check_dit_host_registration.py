"""Check official Avatar 1.6 INT8 host registration without a DiT forward."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from measure_layer_streaming import validate_checkout
from streaming_host_evidence import HostEvidence, block_sources, conversion_readback, coverage, streamer_sources


def run(args):
    root = Path(__file__).resolve().parents[1]
    validate_checkout(root, args.commit)
    sys.path.insert(0, str(root))
    import psutil
    import torch

    from LongCat_Video.checkpoint_contract import (
        AVATAR_V16,
        OFFICIAL_AVATAR_V16_REVISION,
        OFFICIAL_V16_INT8_SHARDED,
        validate_checkpoint_source,
    )
    from LongCat_Video.layer_streaming import STREAMING_PINNED_RAM_FRACTION, BlockStreamer, HostStorePreparationError
    from LongCat_Video.longcat_video.modules.quantization import load_quantized_dit
    from LongCat_Video.model_loading_contract import resolve_dit_load_plan

    spec = validate_checkpoint_source(OFFICIAL_V16_INT8_SHARDED, os.fspath(args.checkpoint_root), model_type=AVATAR_V16)
    plan = resolve_dit_load_plan(
        SimpleNamespace(
            source_kind=OFFICIAL_V16_INT8_SHARDED,
            use_int8=True,
            checkpoint_root=spec.checkpoint_root,
            checkpoint_subfolder=spec.subfolder,
            checkpoint_index_path=spec.index_path,
            checkpoint_shard_paths=spec.shard_paths,
        )
    )
    if plan.loader_kind != "official_sharded_int8":
        raise RuntimeError("expected the official sharded INT8 loader")
    device = torch.device("cuda", torch.cuda.current_device())
    started = time.perf_counter()
    with torch.device("cpu"), torch.inference_mode():
        dit = load_quantized_dit(
            plan.checkpoint_root, subfolder=plan.subfolder, single_file=None, attention_mode="sdpa", cp_split_hw=[1, 1]
        )
    load_seconds = time.perf_counter() - started
    sources = block_sources(dit)
    if not sources or any(source.device.type != "cpu" for source in sources):
        raise RuntimeError("the loaded DiT must have CPU-backed block tensors")
    del sources
    errors = []
    with torch.inference_mode():
        streamer = BlockStreamer(dit, "blocks", device, 1)
        try:
            try:
                streamer.prepare_host_layout()
            except (RuntimeError, OSError) as exc:
                error = {"phase": "conversion", "error_type": type(exc).__name__}
                if isinstance(exc, HostStorePreparationError):
                    error["reason"] = str(exc)
                errors.append(error)
            evidence = HostEvidence(torch, streamer_sources(streamer))
            evidence.observe("before")
            started = time.perf_counter()
            if not errors:
                try:
                    streamer.prepare_host_store()
                except (RuntimeError, OSError) as exc:
                    errors.append({"phase": "registration", "error_type": type(exc).__name__})
            registration_seconds = time.perf_counter() - started
            evidence.observe("peak", streamer)
            report = coverage(streamer)
        finally:
            started = time.perf_counter()
            try:
                streamer.close()
            except (RuntimeError, OSError) as exc:
                errors.append({"phase": "unregistration", "error_type": type(exc).__name__})
            unregistration_seconds = time.perf_counter() - started
    evidence.observe("after", streamer)
    registered = report["by_reason"].get("registered", {}).get("bytes", 0)
    retained_source_ranges = evidence.same_source_ranges(block_sources(dit))
    try:
        mappings_after_close = streamer.remaining_shard_mappings()
    except OSError:
        mappings_after_close = None
        errors.append({"phase": "post_close_mapping_readback", "error_type": "OSError"})
    releases = streamer.host_conversion.shards
    expected_ordinals = list(range(1, len(streamer.shard_mappings) + 1))
    released_in_order = bool(expected_ordinals) and [row.ordinal for row in releases if row.released] == expected_ordinals
    report.update(
        status="PASS" if (
            not errors
            and 0 < registered == report["total_block_bytes"] == evidence.samples["peak"]["cuda_pinned_source_bytes"]
            and set(report["by_reason"]) == {"registered"}
            and streamer.host_conversion.within_bound
            and released_in_order
            and mappings_after_close == 0
            and retained_source_ranges
            and evidence.passes(streamer.budget)
        ) else "QUESTION",
        commit=args.commit,
        artifact_revision=OFFICIAL_AVATAR_V16_REVISION,
        artifact_receipt=args.artifact_receipt,
        depth=streamer.depth,
        forwards=0,
        physical_ram_bytes=int(psutil.virtual_memory().total),
        pin_budget_bytes=streamer.budget,
        pin_budget_fraction=STREAMING_PINNED_RAM_FRACTION,
        registered_block_bytes=registered,
        load_seconds=load_seconds,
        registration_seconds=registration_seconds,
        unregistration_seconds=unregistration_seconds,
        host_conversion=conversion_readback(streamer),
        host_memory=evidence.samples,
        shard_mappings_released_in_order=released_in_order,
        original_mappings_after_close=mappings_after_close,
        retained_source_ranges_after_close=retained_source_ranges,
        errors=errors,
    )
    print("registration=" + json.dumps(report, sort_keys=True), flush=True)
    return int(report["status"] != "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--artifact-receipt", required=True, help="Public-safe ID of the existing provenance receipt")
    args = parser.parse_args()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", args.artifact_receipt) is None:
        parser.error("artifact receipt must be a content-free identifier")
    if os.environ.get("LONGCAT_CUDA_TESTS") != "1":
        parser.error("set LONGCAT_CUDA_TESTS=1 for the standalone CUDA artifact check")
    if os.environ.get("LONGCAT_STREAMING_ASYNC") == "0":
        parser.error("the artifact check requires streaming async mode")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
