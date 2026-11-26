# LongCat-Video Upstream Provenance

This directory contains a ComfyUI integration of selected LongCat-Video Avatar 1.5 and Avatar 1.6 runtime code.

## Upstream Source

- Upstream repository: <https://github.com/meituan-longcat/LongCat-Video>
- Reference commit: `6b3f4b8582a8bc3f20f795735f5383716c4ba794`
- Upstream project page: <https://meigen-ai.github.io/LongCat-Video-Avatar-1.5-Page/>
- License source: `LongCat_Video/LICENSE`

## Partial Sync From Upstream 58eb336

Upstream commit `58eb336edc5c8c63389838727e40b8c18434e54e` is synced only in part. The reference commit above stays the base of the embedded source. The ported pieces do nothing unless a caller enables them; the Sampler node enables the LoRA mix for Avatar 1.6 only (`LongCat_Video/lora_mix_contract.py`), and every other caller leaves it off:

- `LongCatVideoAvatarTransformer3DModel.enable_lora_mix` and `set_lora_mix_step` (per-step mixing of two LoRA networks), with their two state attributes.
- The per-step `set_lora_mix_step` hook in the three denoising loops of `LongCatVideoAvatarPipeline` (`generate_at2v`, `generate_ai2v`, `generate_avc`). It does nothing unless a mix was enabled.
- The `use_loudness_norm` switch, on by default, on the Whisper audio-embedding helpers and on the `get_audio_embedding` dispatch. The Wav2Vec2 path is unchanged.

Intentionally not synced: the static `merge_lora` weight merge, the rotary and key/value reorder changes, the GPU rotary cache, and the FP8, compile, FlashAttention-3, context-parallel and prompt-cache paths.

Local bug fix in the embedded DiT: `LongCatVideoAvatarTransformer3DModel._create_multi_lora_forward` returns the original module output when all LoRAs of a module are inactive. Upstream builds the LoRA sum from the Python integer `0` and calls `.to(...)` on it, which raises when a mix step leaves a module without an active LoRA.

Local addition in the embedded attention modules: the optional `comfy_kitchen_int8` dispatch has no upstream counterpart. It lives in `longcat_video/modules/attention_ops.py` and in the Avatar self-attention and audio cross-attention of `longcat_video/modules/avatar/attention.py`, with its flag passed through `longcat_video/modules/avatar/longcat_video_dit_avatar.py`. It stays off unless the Model node selects that mode, and text cross-attention keeps the upstream SDPA path.

Local continuation rule in the two demo wrappers: continuation segments use the KV cache only when no LoRA mix is configured on the DiT (`use_kv_cache = mix_steps == 0` upstream).

## Embedded Source Boundary

The following paths are treated as upstream-mirrored LongCat-Video runtime source with local compatibility patches:

- `LongCat_Video/longcat_video/`
- `LongCat_Video/run_demo_avatar_single_audio_to_video.py`
- `LongCat_Video/run_demo_avatar_multi_audio_to_video.py`
- `LongCat_Video/requirements.txt`
- `LongCat_Video/requirements_avatar.txt`

The following paths are local ComfyUI integration and contract layers:

- `LongCat_Video/audio_contract.py`
- `LongCat_Video/audio_crop.py`
- `LongCat_Video/attention_contract.py`
- `LongCat_Video/avatar_runtime_boundary.py`
- `LongCat_Video/bbox_contract.py`
- `LongCat_Video/checkpoint_contract.py`
- `LongCat_Video/debug_profile.py`
- `LongCat_Video/layer_streaming.py`
- `LongCat_Video/lora_mix_contract.py`
- `LongCat_Video/memory_lifecycle.py`
- `LongCat_Video/model_contract.py`
- `LongCat_Video/model_loading_contract.py`
- `LongCat_Video/mux_audio_contract.py`
- `LongCat_Video/official_asset_provenance.py`
- `LongCat_Video/performance_contract.py`
- `LongCat_Video/sampler_contract.py`
- `LongCat_Video/scheduler_contract.py`
- `LongCat_Video/text_conditioning.py`
- `LongCat_Video/utils.py`
- `LongCat_Video/video_output.py`

## Local Patch Categories

Local patches are allowed only when they serve the ComfyUI integration contract:

- ComfyUI node input/output adaptation.
- Avatar 1.5 and Avatar 1.6 checkpoint and sharded-weight loading.
- Official text/audio conditioning parity.
- CUDA runtime, attention backend, host-memory coexistence, and memory/offload controls.
- Native ComfyUI audio muxing with a bounded legacy media-path compatibility boundary.
- Immutable official asset provenance and atomic sharded-checkpoint integrity validation.
- CPU-runnable contract tests and validation guards.
- Public documentation and workflow compatibility.

## Legacy Cleanup Policy

The first ComfyUI wrapper seed left compatibility shortcuts, stale comments, permissive fallbacks, and helper code that are not part of the supported Avatar 1.5 and Avatar 1.6 contract.

When touching a module in this directory, remove stale debris if it is not required by a supported workflow or covered compatibility contract. If legacy behavior must remain, document why in the implementation record and add a focused test for the retained behavior.

## Update Procedure

1. Compare upstream changes against the reference commit above.
2. Classify each change as upstream parity, ComfyUI adaptation, local bug fix, or unsupported/demo-only behavior.
3. Keep upstream-mirrored files and local contract files separate.
4. Update this file when the upstream reference commit changes.
5. Run the repository test gate before accepting the sync.

Do not copy generated caches, downloaded weights, private logs, local workflow exports, or reference-only artifacts into tracked source.
