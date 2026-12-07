"""The HAT-L classical super-resolution weights (stdlib only).

Source: the official Google Drive folder linked from the XPixelGroup/HAT README.
The authors publish no checksums; the SHA256 below are those of the Hugging Face
mirror `jaideepsingh/upscale_models`, and scripts/download_hat_weights.py only
accepts the official files when they match. The `.pth` files are pickles: they are
checked against these and loaded with `weights_only=True`.

Deliberately not the Real_HAT_GAN variants: GAN training invents detail.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple


class Weights(NamedTuple):
    filename: str
    drive_id: str
    sha256: str


WEIGHTS = {
    2: Weights("HAT-L_SRx2_ImageNet-pretrain.pth", "16xtMezHvckdWEuSiOxcO-dgOlsI0rEUg",
               "2818c7ca8d72ec4cc5f31c93203d55252a662dd35cda34ce1a69661f97dcd38f"),
    4: Weights("HAT-L_SRx4_ImageNet-pretrain.pth", "1uefIctjoNE3Tg6GTzelesTTshVogQdUf",
               "5992bd38522f2b8faf11ea4bd8ee08de92465bb66892166576999afc36d60043"),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def verified_path(directory: Path, scale: int) -> Path:
    """The weights file for `scale`, only if it is the expected one."""
    weights = WEIGHTS[scale]
    path = directory / weights.filename
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run scripts/download_hat_weights.py")
    if sha256_of(path) != weights.sha256:
        raise ValueError(f"{path} does not have the expected SHA256; not loading it")
    return path
