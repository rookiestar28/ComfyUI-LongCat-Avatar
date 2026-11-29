from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Protocol

from .official_asset_provenance import OfficialAssetContent


COMFYORG_REPO_ID = "Comfy-Org/LongCat-Video-Avatar"
COMFYORG_REVISION = "440839e15db90ec3ccd2dab1a5ac5e5252adec6e"  # pragma: allowlist secret


@dataclass(frozen=True)
class CompanionAsset:
    role: str
    folder: str
    content: OfficialAssetContent

    @property
    def basename(self) -> str:
        return self.content.path.rsplit("/", 1)[-1]


COMFYORG_DMD = CompanionAsset(
    "DMD LoRA", "loras",
    OfficialAssetContent(
        "loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors",
        1261613464,
        "648a4917e3c3eca295aeb13b4828fc772baebe3a",  # pragma: allowlist secret
        "6a9467a5502f30e942f13243825c387df1b1349f1821f1df52edf529fcbf1b47",  # pragma: allowlist secret
    ),
)
COMFYORG_OPSD = CompanionAsset(
    "OPSD LoRA", "loras",
    OfficialAssetContent(
        "loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors",
        1261613464,
        "a65348badc13bae7e6a7d26f5f5d190a75e42cca",  # pragma: allowlist secret
        "ed69ba27cbe93d76075f0d730d4fc3a6c84577a05e4520cddbcde3301a66cc85",  # pragma: allowlist secret
    ),
)
COMFYORG_VAE = CompanionAsset(
    "Wan VAE", "vae",
    OfficialAssetContent(
        "vae/wan_2.1_vae.safetensors",
        253815318,
        "5ff32b52dac309662138ca42604696d34eaad7b8",  # pragma: allowlist secret
        "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",  # pragma: allowlist secret
    ),
)
COMFYORG_UMT5 = CompanionAsset(
    "UMT5", "text_encoders",
    OfficialAssetContent(
        "text_encoders/umt5_xxl_fp16.safetensors",
        11366399385,
        "9aa640a3a4ba42fcb2baa7c929a0e0ec9cdc9968",  # pragma: allowlist secret
        "7b8850f1961e1cf8a77cca4c964a358d303f490833c6c087d0cff4b2f99db2af",  # pragma: allowlist secret
    ),
)
COMFYORG_WHISPER = CompanionAsset(
    "Whisper", "audio_encoders",
    OfficialAssetContent(
        "audio_encoders/whisper_large_v3_encoder_fp16.safetensors",
        1273994472,
        "41adb426515a7c0a38db3552d5486666afc4855c",  # pragma: allowlist secret
        "819f90cbc19308e228adacd22ef4911814c22b7858c2b6c72b7150cfda26fbdd",  # pragma: allowlist secret
    ),
)
COMFYORG_ASSETS = (COMFYORG_DMD, COMFYORG_OPSD, COMFYORG_VAE, COMFYORG_UMT5, COMFYORG_WHISPER)


@dataclass(frozen=True)
class CompanionPaths:
    dmd: str
    opsd: str
    vae: str


class ModelFolders(Protocol):
    def get_filename_list(self, folder_name: str) -> list[str]: ...
    def get_folder_paths(self, folder_name: str) -> list[str]: ...
    def get_full_path(self, folder_name: str, filename: str) -> str | None: ...


def _is_relative_model_name(name: str) -> bool:
    path = PureWindowsPath(name)
    return not path.anchor and ".." not in path.parts and "\0" not in name


def _resolve_asset(folders: ModelFolders, asset: CompanionAsset, selection: str | None = None) -> str:
    placement = f"{asset.basename} in models/{asset.folder}"
    matches = sorted({
        entry for entry in folders.get_filename_list(asset.folder)
        if PureWindowsPath(entry).name == asset.basename
        and _is_relative_model_name(entry)
        and (selection is None or entry == selection)
    })
    if len(matches) > 1:
        raise ValueError(f"Ambiguous Comfy-Org {asset.role}; keep one copy of {placement}.")
    if not matches:
        raise FileNotFoundError(f"Comfy-Org {asset.role} is required; place and select {placement}.")

    entry = matches[0]
    # Core's combined listing deduplicates identical relative names, and its resolver returns the
    # first match. Check that listed name in the configured roots before accepting the result.
    candidates = {path.resolve() for root in folders.get_folder_paths(asset.folder)
                  if (path := Path(root, entry)).is_file()}
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous Comfy-Org {asset.role}; keep one copy of {placement}.")
    resolved = folders.get_full_path(asset.folder, entry)
    if resolved is None or Path(resolved).resolve() not in candidates:
        raise FileNotFoundError(f"Comfy-Org {asset.role} is required; place and select {placement}.")
    return resolved


def resolve_comfyorg_companions(folders: ModelFolders, vae_selection: str) -> CompanionPaths:
    if not isinstance(vae_selection, str) or not vae_selection:
        raise FileNotFoundError(
            f"Comfy-Org {COMFYORG_VAE.role} is required; place and select "
            f"{COMFYORG_VAE.basename} in models/{COMFYORG_VAE.folder}."
        )
    return CompanionPaths(
        dmd=_resolve_asset(folders, COMFYORG_DMD),
        opsd=_resolve_asset(folders, COMFYORG_OPSD),
        vae=_resolve_asset(folders, COMFYORG_VAE, vae_selection),
    )
