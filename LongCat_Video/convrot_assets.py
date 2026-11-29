from __future__ import annotations

from pathlib import Path, PureWindowsPath

from .companion_assets import ModelFolders
from .official_asset_provenance import OfficialAssetContent

CONVROT_FILE_AUTO = "auto"
_FOLDER = "diffusion_models"
CONVROT_DIT = OfficialAssetContent(
    "diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors",
    15973977752,
    "a328ee7f25d98f7aa7ad99a05b93385bb9122016",  # pragma: allowlist secret
    "86cad096a9cac61959ffdd08050cb6d32d27baab36d2f778bbd85c9729172ca6",  # pragma: allowlist secret
)
_STANDARD_BASENAME = PureWindowsPath(CONVROT_DIT.path).name


def _relative_model(name: str) -> PureWindowsPath | None:
    if not isinstance(name, str) or not name.isprintable():
        return None
    path = PureWindowsPath(name)
    if path.anchor or ".." in path.parts or ":" in name or path.suffix.lower() != ".safetensors":
        return None
    return path


def convrot_dit_choices(folders: ModelFolders) -> list[str]:
    return [CONVROT_FILE_AUTO, *(
        name for name in folders.get_filename_list(_FOLDER) if _relative_model(name) is not None
    )]


def resolve_convrot_dit(folders: ModelFolders, selection: str) -> str:
    placement = f"{_STANDARD_BASENAME} in models/{_FOLDER}"
    choices = convrot_dit_choices(folders)[1:]
    if selection == CONVROT_FILE_AUTO:
        matches = {name for name in choices if PureWindowsPath(name).name == _STANDARD_BASENAME}
        if len(matches) > 1:
            raise ValueError("Several Comfy-Org DiT files match. Select the exact relative file.")
        if not matches:
            raise FileNotFoundError(f"Comfy-Org ConvRot DiT is required. Place {placement}.")
        selection = matches.pop()
    relative = _relative_model(selection)
    if relative is None or selection not in choices:
        raise ValueError("Select a listed relative safetensors file from models/diffusion_models.")

    # Core's listing deduplicates relative names across roots and get_full_path returns the first match.
    roots = {Path(root).resolve() for root in folders.get_folder_paths(_FOLDER)}
    candidates = []
    for root in roots:
        candidate = root.joinpath(*relative.parts).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("The selected Comfy-Org DiT is outside its model folder.")
        if candidate.is_file():
            candidates.append(candidate)
    if len(candidates) > 1:
        raise ValueError("The selected Comfy-Org DiT exists in multiple model folders. Keep one copy.")
    resolved = folders.get_full_path(_FOLDER, selection)
    if not candidates or resolved is None or Path(resolved).resolve() != candidates[0]:
        raise FileNotFoundError(f"Comfy-Org ConvRot DiT is required. Place and select {placement}.")
    return str(candidates[0])
