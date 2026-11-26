"""Opt-in Avatar CK/SDPA measurements for a prepared, guarded ComfyUI fixture."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from hashlib import sha256
import importlib
import json
from math import sqrt
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


SAMPLE_BLOCKS = (0, 24, 47)
ATTENTION_LIMIT = 0.03
LATENT_LIMIT = 0.05
CONDITIONING_FRAMES = 1


def error_metrics(torch, result, reference):
    if result.shape != reference.shape or result.dtype != reference.dtype:
        raise RuntimeError("CK and SDPA output shape or dtype differs")
    # Tile reductions to keep the measurement's temporary tensors out of the live comparison.
    totals = torch.zeros(3, device=result.device, dtype=torch.float32)
    for observed, expected in zip(result.split(2048, dim=-2), reference.split(2048, dim=-2), strict=True):
        observed, expected = observed.float(), expected.float()
        delta = observed - expected
        totals += torch.stack((delta.square().sum(), expected.square().sum(), (~delta.isfinite()).sum()))
    error, baseline, invalid = totals.tolist()
    if invalid or not all(float("-inf") < value < float("inf") for value in (error, baseline)):
        raise RuntimeError("CK or SDPA output contains nonfinite values")
    absolute = sqrt(error / result.numel())
    reference_rms = sqrt(baseline / result.numel())
    return {
        "absolute_rms": absolute,
        "reference_rms": reference_rms,
        "nrmse": absolute / reference_rms if reference_rms > 1e-12 else None,
    }


def scheduler_state(scheduler):
    return {name: value for name, value in vars(scheduler).items() if name != "step"}


def rng_state(torch, device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def state_digest(torch, value):
    def describe(item):
        if isinstance(item, torch.Tensor):
            digest = sha256()
            data = item.detach().contiguous().reshape(-1).view(torch.uint8)
            for part in data.split(1024 * 1024):
                digest.update(part.cpu().numpy().tobytes())
            return {"device": str(item.device), "dtype": str(item.dtype), "shape": list(item.shape),
                    "sha256": digest.hexdigest()}
        if isinstance(item, dict):
            return {str(key): describe(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [describe(child) for child in item]
        if isinstance(item, torch.dtype):
            return str(item)
        return item

    return sha256(json.dumps(describe(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def model_pair_state(torch, model, pipeline, device):
    return {
        "rope": [block.attn.rope_3d.freqs_dict.copy() for block in model.blocks],
        "has_kv": hasattr(pipeline, "kv_cache_dict"),
        "kv": deepcopy(getattr(pipeline, "kv_cache_dict", None)),
        "scheduler": deepcopy(scheduler_state(pipeline.scheduler)),
        "rng": rng_state(torch, device),
    }


def restore_model_pair_state(torch, model, pipeline, device, state):
    for block, saved in zip(model.blocks, state["rope"], strict=True):
        # RoPE adds dictionary entries without mutating existing frequency tensors.
        current = block.attn.rope_3d.freqs_dict
        current.clear()
        current.update(saved)
    if state["has_kv"]:
        pipeline.kv_cache_dict = state["kv"]
    elif hasattr(pipeline, "kv_cache_dict"):
        del pipeline.kv_cache_dict
    current_scheduler = vars(pipeline.scheduler)
    for key in scheduler_state(pipeline.scheduler):
        current_scheduler.pop(key)
    current_scheduler.update(state["scheduler"])
    cpu, cuda = state["rng"]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda, device)


class Measurements:
    def __init__(self, output, numerical):
        self.output = output
        self.numerical = numerical
        self.phase = None
        self.pipeline = None
        self.block = None
        self.site = None
        self.cached = False
        self.study_sample = False
        self.reference_arm = False
        self.first_forward = False
        self.reference_prediction = None
        self.phases = {}
        self.rows = []
        self.latent = None
        self.pair_digests = {}

    def write(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        data = {"phases": self.phases, "samples": self.rows, "post_scheduler": self.latent,
                "paired_state_digests": self.pair_digests}
        pending = self.output.with_suffix(".pending")
        pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(self.output)

    @contextmanager
    def scoped(self, name, value):
        previous = getattr(self, name)
        setattr(self, name, value)
        try:
            yield
        finally:
            setattr(self, name, previous)

    def count(self, verdict):
        phase = self.phases.setdefault(self.phase, Counter())
        phase[f"{self.site}.{verdict}"] += 1

    def observe(self, torch, dispatch, sdpa):
        @wraps(dispatch)
        def wrapped(q, k, v):
            if self.reference_arm:
                return None
            result = dispatch(q, k, v)
            if self.phase is None:
                raise RuntimeError("CK dispatch is outside an identified Avatar phase")
            if result is None:
                self.count("fallback")
                self.write()
                raise RuntimeError("Positive CK fixture fell back to SDPA")
            self.count("ck")
            if self.cached and self.site == "self" and q.shape[-2] != k.shape[-2]:
                self.count("cached_rectangular")
            if self.study_sample and self.block in SAMPLE_BLOCKS:
                reference = sdpa(q, k, v)
                row = error_metrics(torch, result, reference)
                row.update(phase=self.phase, site=self.site, block=self.block, cached=self.cached,
                           q_tokens=q.shape[-2], kv_tokens=k.shape[-2], shape=list(result.shape), dtype=str(result.dtype))
                self.rows.append(row)
                self.write()
                self.check_limit(row, ATTENTION_LIMIT)
            return result

        return wrapped

    @staticmethod
    def check_limit(row, limit):
        if row["nrmse"] is None or row["nrmse"] > limit:
            raise RuntimeError(f"Numeric threshold missed ({limit}): {row}")

    def check_pair_state(self, site, before, restored):
        self.pair_digests[site] = {"sdpa_start": before, "ck_start": restored}
        self.write()
        if before != restored:
            raise RuntimeError(f"Paired state differs at {site}")

    def install(self, module_prefix):
        import torch

        prefix = module_prefix + ".LongCat_Video.longcat_video"
        avatar_attention = importlib.import_module(prefix + ".modules.avatar.attention")
        attention = importlib.import_module(prefix + ".modules.attention")
        dit = importlib.import_module(prefix + ".modules.avatar.longcat_video_dit_avatar")
        pipeline = importlib.import_module(prefix + ".pipeline_longcat_video_avatar")
        avatar_attention.ck_int8_attention = self.observe(
            torch, avatar_attention.ck_int8_attention, avatar_attention._sdpa_attention,
        )

        def site_wrapper(original, site):
            @wraps(original)
            def wrapped(*args, **kwargs):
                with self.scoped("site", site):
                    if site == "text" and self.phase is not None and not self.reference_arm:
                        self.count("sdpa")
                    return original(*args, **kwargs)

            return wrapped

        avatar_attention.Attention._process_attn = site_wrapper(avatar_attention.Attention._process_attn, "self")
        avatar_attention.SingleStreamAttention._process_cross_attn = site_wrapper(
            avatar_attention.SingleStreamAttention._process_cross_attn, "audio",
        )
        attention._sdpa_varlen_attention = site_wrapper(attention._sdpa_varlen_attention, "text")

        original_block = dit.LongCatAvatarSingleStreamBlock.forward

        @wraps(original_block)
        def block_forward(block, *args, **kwargs):
            with self.scoped("block", block.ck_comparison_index):
                return original_block(block, *args, **kwargs)

        dit.LongCatAvatarSingleStreamBlock.forward = block_forward
        original_forward = dit.LongCatVideoAvatarTransformer3DModel.forward

        @wraps(original_forward)
        def model_forward(model, *args, **kwargs):
            for index, block in enumerate(model.blocks):
                block.ck_comparison_index = index
            if kwargs.get("return_kv", False):
                with self.scoped("phase", "preparation"):
                    return original_forward(model, *args, **kwargs)
            is_cached = bool(kwargs.get("kv_cache_dict"))
            compare = self.numerical and self.first_forward
            self.first_forward = False
            if compare and self.phase == "first":
                if (kwargs.get("num_cond_latents") != CONDITIONING_FRAMES or is_cached
                        or kwargs["hidden_states"].shape[0] != 1):
                    raise RuntimeError("Paired first step requires the single-sample uncached fixture")
                device = kwargs["hidden_states"].device
                state = model_pair_state(torch, model, self.pipeline, device)
                before = state_digest(torch, state)
                try:
                    with self.scoped("reference_arm", True):
                        self.reference_prediction = original_forward(model, *args, **kwargs)
                finally:
                    restore_model_pair_state(torch, model, self.pipeline, device, state)
                restored = state_digest(torch, model_pair_state(torch, model, self.pipeline, device))
                self.check_pair_state("model", before, restored)
            with self.scoped("study_sample", compare), self.scoped("cached", is_cached):
                return original_forward(model, *args, **kwargs)

        dit.LongCatVideoAvatarTransformer3DModel.forward = model_forward

        def phase_wrapper(original, phase):
            @wraps(original)
            def wrapped(instance, *args, **kwargs):
                self.first_forward = True
                try:
                    with self.scoped("phase", phase), self.scoped("pipeline", instance):
                        if self.numerical and phase == "first":
                            with patch.object(instance.scheduler, "step", scheduler_step(instance.scheduler)):
                                return original(instance, *args, **kwargs)
                        return original(instance, *args, **kwargs)
                finally:
                    self.write()

            return wrapped

        def scheduler_step(scheduler):
            original_step = scheduler.step

            @wraps(original_step)
            def step(noise, timestep, latent, *args, **kwargs):
                if self.reference_prediction is None:
                    return original_step(noise, timestep, latent, *args, **kwargs)
                prediction, self.reference_prediction = self.reference_prediction, None
                ref_noise = -prediction[:, :, CONDITIONING_FRAMES:]
                if ref_noise.shape != noise.shape:
                    raise RuntimeError("Paired scheduler input shapes differ")
                # Copy the scheduler with its original method and pre-step state.
                with patch.object(scheduler, "step", original_step):
                    reference_scheduler = deepcopy(scheduler)
                with torch.random.fork_rng(devices=[latent.device]):
                    before = state_digest(torch, (scheduler_state(reference_scheduler), rng_state(torch, latent.device)))
                    reference = reference_scheduler.step(ref_noise, timestep, latent.clone(), *args, **kwargs)[0]
                restored = state_digest(torch, (scheduler_state(scheduler), rng_state(torch, latent.device)))
                self.check_pair_state("scheduler", before, restored)
                observed = original_step(noise, timestep, latent, *args, **kwargs)
                self.latent = error_metrics(torch, observed[0], reference)
                self.latent.update(timestep=timestep.item(), shape=list(reference.shape), dtype=str(reference.dtype))
                self.write()
                self.check_limit(self.latent, LATENT_LIMIT)
                return observed

            return step

        pipeline.LongCatVideoAvatarPipeline.generate_ai2v = phase_wrapper(
            pipeline.LongCatVideoAvatarPipeline.generate_ai2v, "first",
        )
        pipeline.LongCatVideoAvatarPipeline.generate_avc = phase_wrapper(
            pipeline.LongCatVideoAvatarPipeline.generate_avc, "continuation",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path, help="prepared isolated-server JSON fixture")
    parser.add_argument("--output", required=True, type=Path, help="aggregate output JSON path")
    arguments = parser.parse_args()
    fixture = json.loads(arguments.fixtures.read_text(encoding="utf-8"))
    measurements = Measurements(arguments.output, fixture["numerical"])

    # The launcher installs the Triton guard before this process imports Core or torch.
    core_main = Path(fixture["core_main"]).resolve(strict=True)
    sys.path.insert(0, str(core_main.parent))
    sys.argv = [str(core_main), *fixture["core_args"]]
    import comfy.options

    comfy.options.enable_args_parsing()
    # Core takes allocator/device settings before importing nodes. Installing after the
    # custom-node import keeps those choices intact and instruments that exact installation.
    from importlib.abc import MetaPathFinder
    from importlib.machinery import PathFinder

    class NodesHook(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "nodes":
                return None
            spec = PathFinder.find_spec(fullname, path)
            execute = spec.loader.exec_module

            def install(module):
                execute(module)
                load_custom_node = module.load_custom_node

                @wraps(load_custom_node)
                async def load(path, *args, **kwargs):
                    success = await load_custom_node(path, *args, **kwargs)
                    if success and Path(path).resolve() == Path(fixture["plugin"]).resolve():
                        measurements.install(str(path).replace(".", "_x_"))
                    return success

                module.load_custom_node = load

            spec.loader.exec_module = install
            return spec

    sys.meta_path.insert(0, NodesHook())
    runpy.run_path(str(core_main), run_name="__main__")


if __name__ == "__main__":
    main()
