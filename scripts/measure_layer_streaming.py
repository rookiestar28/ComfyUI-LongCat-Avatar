"""Measure synthetic DiT streaming in fresh processes on exact Git subjects."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


RESULT_PREFIX = "measurement="


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def validate_checkout(checkout: Path, sha: str) -> Path:
    checkout = checkout.resolve(strict=True)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != checkout:
        raise ValueError("checkout must be the root of its Git worktree")
    if git("rev-parse", "HEAD") != sha:
        raise ValueError("checkout HEAD does not match the requested full commit SHA")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("checkout must have a clean working tree")
    return checkout


def build_synthetic_dit(torch, quantized_linear, *, blocks: int, hidden_size: int, dtype: str):
    """Use LongCat-sized projection groups and sequential blocks with synthetic inputs."""
    nn = torch.nn
    height = hidden_size
    modulation = max(1, height // 8)
    audio_channels = max(1, height * 3 // 16)
    ffn_width = 256 * ((8 * height // 3 + 255) // 256)

    def projection(inputs: int, outputs: int, bias: bool = True):
        if dtype == "int8":
            with torch.device("meta"):
                layer = quantized_linear(inputs, outputs, bias=bias)
            layer.to_empty(device="cpu")
            layer.weight_int8.random_(-8, 9)
            layer.weight_scale.fill_(0.004)
            if bias:
                layer.bias.zero_()
            return layer
        return nn.Linear(inputs, outputs, bias=bias, dtype=torch.bfloat16)

    class SyntheticBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_modulation = projection(modulation, 6 * height)
            self.audio_modulation = projection(modulation, 3 * height)
            self.self_qkv = projection(height, 3 * height)
            self.self_out = projection(height, height)
            self.text_q = projection(height, height)
            self.text_kv = projection(height, 2 * height)
            self.text_out = projection(height, height)
            self.audio_q = projection(height, height)
            self.audio_kv = projection(audio_channels, 2 * height)
            self.audio_out = projection(height, height)
            self.ffn_gate = projection(height, ffn_width, False)
            self.ffn_up = projection(height, ffn_width, False)
            self.ffn_down = projection(ffn_width, height, False)

        def forward(self, x):
            time_input = x[:, :1, :modulation]
            time_gate = sum(self.time_modulation(time_input).chunk(6, dim=-1)) / 6
            audio_gate = sum(self.audio_modulation(time_input).chunk(3, dim=-1)) / 3
            attention = self.self_out(sum(self.self_qkv(x).chunk(3, dim=-1)))
            text = self.text_out(self.text_q(x) + sum(self.text_kv(x).chunk(2, dim=-1)))
            audio = self.audio_out(
                self.audio_q(x) + sum(self.audio_kv(x[..., :audio_channels]).chunk(2, dim=-1))
            )
            x = x + (attention + text + audio + time_gate + audio_gate) / 8
            return x + self.ffn_down(torch.nn.functional.silu(self.ffn_gate(x)) * self.ffn_up(x)) / 8

    class SyntheticDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_scale = nn.Parameter(torch.ones((), dtype=torch.bfloat16))
            self.blocks = nn.ModuleList(SyntheticBlock() for _ in range(blocks))

        def forward(self, x):
            x = x * self.input_scale
            for block in self.blocks:
                x = block(x)
            return x

    return SyntheticDiT()


def run_worker(args):
    checkout = validate_checkout(args.checkout, args.commit)
    sys.path.insert(0, str(checkout))
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    import psutil
    import torch

    from LongCat_Video.longcat_video.modules.quantization import QuantizedLinear
    import streaming_host_evidence as host_evidence

    streaming = importlib.import_module("LongCat_Video.layer_streaming")
    module_path = Path(streaming.__file__).resolve()
    expected = checkout / "LongCat_Video" / "layer_streaming.py"
    if module_path != expected:
        raise RuntimeError("streaming module did not resolve inside the selected worktree")
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed)
    threads = min(4, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    physical_ram = int(psutil.virtual_memory().total)
    fraction = getattr(streaming, "STREAMING_PINNED_RAM_FRACTION", None)
    with torch.inference_mode():
        model = build_synthetic_dit(
            torch, QuantizedLinear, blocks=args.blocks, hidden_size=args.hidden_size, dtype=args.dtype
        )
        block_bytes = sum(t.numel() * t.element_size() for t in model.blocks[0].state_dict().values())
        sample = torch.randn(args.batch_size, args.tokens, args.hidden_size, dtype=torch.bfloat16).to(device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        registration_ms = 0.0
        evidence = None
        if not hasattr(streaming, "BlockStreamer"):
            evidence = host_evidence.HostEvidence(torch, host_evidence.block_sources(model))
            evidence.observe("before")
        start = time.perf_counter()
        with streaming._streaming_model(model, ["blocks"], device, args.depth) as streamed:
            torch.cuda.synchronize(device)
            setup_ms = (time.perf_counter() - start) * 1000
            streamer = getattr(model, "_longcat_block_streamer", None)
            if streamer is not None:
                streamer.prepare_host_layout()
                evidence = host_evidence.HostEvidence(torch, host_evidence.streamer_sources(streamer))
                evidence.observe("before")
                start = time.perf_counter()
                streamer.prepare_host_store()
                registration_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            for _ in range(args.warmup):
                output = streamed(sample)
                del output
            torch.cuda.synchronize(device)
            warmup_ms = (time.perf_counter() - start) * 1000
            evidence.observe("peak", streamer)
            samples = []
            for _ in range(args.passes):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                output = streamed(sample)
                torch.cuda.synchronize(device)
                samples.append((time.perf_counter() - start) * 1000)
                del output
        torch.cuda.synchronize(device)
        evidence.observe("after", streamer)
        pin_budget = int(physical_ram * fraction) if fraction is not None else None
        result = {
            "commit": args.commit,
            "streaming_module_sha256": sha256(module_path),
            "harness_sha256": sha256(Path(__file__)),
            "host_evidence_sha256": sha256(Path(host_evidence.__file__)),
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "dynamic_vram": "not_applicable_standalone",
            "allocator": torch.cuda.get_allocator_backend(),
            "block_bytes": block_bytes,
            "depth": args.depth,
            "cpu_threads": threads,
            "setup_ms": setup_ms,
            "registration_ms": registration_ms,
            "warmup_ms": warmup_ms,
            "pass_ms": samples,
            "median_ms": statistics.median(samples),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device),
            "peak_plugin_registered_bytes": evidence.samples["peak"]["confirmed_owned_bytes"],
            "host_conversion": host_evidence.conversion_readback(streamer),
            "host_memory": evidence.samples,
            "registration_pass": pin_budget is not None
            and evidence.passes(pin_budget)
            and streamer.host_conversion.within_bound,
            "physical_ram_source": "psutil.virtual_memory().total",
            "physical_ram_bytes": physical_ram,
            "pin_budget_fraction": fraction,
            "pin_budget_bytes": pin_budget,
        }
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)


def run_case(args, label, checkout, commit, depth, repetition):
    harness = Path(__file__).resolve(strict=True)
    command = [
        sys.executable, "-I", "-B", str(harness), "--worker",
        "--checkout", str(checkout), "--commit", commit, "--depth", str(depth),
    ]
    for name in ("blocks", "dtype", "batch_size", "tokens", "hidden_size", "seed", "warmup", "passes"):
        command.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    env = dict(os.environ, LONGCAT_STREAMING_ASYNC="1")
    completed = subprocess.run(command, cwd=checkout, env=env, text=True, stdout=subprocess.PIPE, check=False)
    for line in completed.stdout.splitlines():
        if not line.startswith(RESULT_PREFIX):
            print(line, flush=True)
    completed.check_returncode()
    results = [line.removeprefix(RESULT_PREFIX) for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)]
    if len(results) != 1:
        raise RuntimeError("worker did not emit exactly one measurement")
    result = json.loads(results[0])
    if result["harness_sha256"] != args.harness_sha or result["host_evidence_sha256"] != args.host_evidence_sha:
        raise RuntimeError("harness changed during the benchmark")
    result.update(subject=label, repetition=repetition)
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return result


def run_driver(args, parser):
    if args.phase is None or args.base_checkout is None or args.base_sha is None:
        parser.error("phase, base checkout and full base SHA are required")
    base = validate_checkout(args.base_checkout, args.base_sha)
    subjects = [("base", base, args.base_sha)]
    repetitions = 1
    if args.phase == "paired":
        if args.candidate_checkout is None or args.candidate_sha is None:
            parser.error("paired measurement requires the candidate checkout and full SHA")
        candidate = validate_checkout(args.candidate_checkout, args.candidate_sha)
        if candidate == base or args.candidate_sha == args.base_sha:
            parser.error("paired measurement requires distinct baseline and candidate subjects")
        subjects.append(("candidate", candidate, args.candidate_sha))
        repetitions = args.paired_repetitions

    args.harness_sha = sha256(Path(__file__))
    args.host_evidence_sha = sha256(Path(__file__).with_name("streaming_host_evidence.py"))
    print(f"harness_sha256={args.harness_sha}", flush=True)
    print(f"host_evidence_sha256={args.host_evidence_sha}", flush=True)
    failed = False
    for depth in args.prefetch:
        rows = {label: [] for label, _, _ in subjects}
        for repetition in range(1, repetitions + 1):
            order = subjects if repetition % 2 else reversed(subjects)
            for label, checkout, commit in order:
                rows[label].append(run_case(args, label, checkout, commit, depth, repetition))
        summary = {
            label: {
                "median_ms": statistics.median(row["median_ms"] for row in cases),
                "peak_vram_bytes": max(row["peak_vram_bytes"] for row in cases),
                "peak_plugin_registered_bytes": max(row["peak_plugin_registered_bytes"] for row in cases),
            }
            for label, cases in rows.items()
        }
        if args.phase == "paired":
            candidate_rows = rows["candidate"]
            budgets_ok = all(
                row["pin_budget_fraction"] == 0.40
                and row["registration_pass"]
                for row in candidate_rows
            )
            deltas = {name: summary["candidate"][name] - summary["base"][name] for name in summary["base"]}
            summary["delta"] = deltas
            summary["candidate_base_median_ratio"] = summary["candidate"]["median_ms"] / summary["base"]["median_ms"]
            summary["pin_budget_pass"] = budgets_ok
            failed |= not budgets_ok or (depth == 1 and summary["candidate_base_median_ratio"] > 1.05)
        print("summary=" + json.dumps({"depth": depth, **summary}, sort_keys=True), flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("baseline", "paired"))
    parser.add_argument("--base-checkout", type=Path)
    parser.add_argument("--base-sha")
    parser.add_argument("--candidate-checkout", type=Path)
    parser.add_argument("--candidate-sha")
    parser.add_argument("--blocks", default=10, type=positive_int)
    parser.add_argument("--dtype", default="int8", choices=("int8", "bf16"))
    parser.add_argument("--batch-size", default=1, type=positive_int)
    parser.add_argument("--tokens", default=256, type=positive_int)
    parser.add_argument("--hidden-size", default=4096, type=positive_int)
    parser.add_argument("--seed", default=152, type=int)
    parser.add_argument("--prefetch", nargs="+", default=(1, 2, 4), type=positive_int)
    parser.add_argument("--warmup", default=5, type=positive_int)
    parser.add_argument("--passes", default=20, type=positive_int)
    parser.add_argument("--paired-repetitions", default=3, type=positive_int)
    parser.add_argument("--pair-order", default="alternating", choices=("alternating",))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--checkout", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--commit", help=argparse.SUPPRESS)
    parser.add_argument("--depth", type=positive_int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args)
        return 0
    return run_driver(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
