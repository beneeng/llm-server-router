"""Decode an image for upscaling and write the result back without losing anything silently.

The upscalers only see 8-bit RGB. Everything else is carried around them:
  - EXIF orientation is applied, the other EXIF data and the DPI are kept.
  - The ICC profile (and PNG's gAMA/cHRM/sRGB/cICP) is attached again unchanged.
    The pixel values are never converted, so a wide gamut stays a wide gamut.
  - Grayscale stays grayscale.
  - Alpha is resampled with Lanczos, never by a model.
What cannot be carried is listed in `SourceImage.notes`; inputs that would lose
precision (16 bit, CMYK, animation) are refused.

Runs in the isolated backend envs: PIL and numpy only.
"""
from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

MIN_SIDE = 16
MAX_FACTOR = 8.0
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# PNG chunks that describe how the pixel values are to be read: copied verbatim.
_COLOUR_CHUNKS = (b"cICP", b"gAMA", b"cHRM", b"sRGB")
# Chunks that need no note: image data, and what PIL reads and we write again.
_HANDLED_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"iCCP", b"eXIf", b"pHYs", *_COLOUR_CHUNKS}
# Pixels of colour spread into fully transparent areas; further away the mean colour is used.
_BLEED_STEPS = 32


class InputError(ValueError):
    """The request or its image cannot be used (a 400)."""


@dataclass
class SourceImage:
    rgb: np.ndarray                  # H x W x 3, uint8, upright
    alpha: np.ndarray | None         # H x W, uint8
    gray: bool
    icc: bytes | None
    exif: Image.Exif
    dpi: tuple[float, float] | None
    colour_chunks: list[tuple[bytes, bytes]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def width(self) -> int:
        return self.rgb.shape[1]

    @property
    def height(self) -> int:
        return self.rgb.shape[0]


def target_size(width: int, height: int, scale: float | None = None,
                short_edge: int | None = None) -> tuple[int, int]:
    """Output (width, height) for exactly one of `scale` / `short_edge`, keeping the aspect ratio."""
    if (scale is None) == (short_edge is None):
        raise InputError("give exactly one of scale or short_edge")
    factor = scale if scale is not None else short_edge / min(width, height)
    if not 1.0 <= factor <= MAX_FACTOR:
        raise InputError(f"the scale must be between 1 and {MAX_FACTOR:g}, got {factor:.3g}")
    size = [int(width * factor + 0.5), int(height * factor + 0.5)]
    if short_edge is not None:
        size[0 if width <= height else 1] = short_edge
    return size[0], size[1]


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    chunks, pos = [], len(_PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunks.append((kind, data[pos + 8:pos + 8 + length]))
        pos += 12 + length
    return chunks


def _bleed(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Fill fully transparent pixels from their visible neighbours.

    Their colour is invisible but a model reads it, and would pull it (often
    black) into the visible edge. Pixels with any opacity are left untouched.
    """
    known = alpha > 0
    if known.all() or not known.any():
        return rgb
    out = rgb.astype(np.float32)
    out[~known] = 0
    for _ in range(_BLEED_STEPS):
        total = np.zeros_like(out)
        count = np.zeros(known.shape, np.float32)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            src = [slice(None), slice(None)]
            dst = [slice(None), slice(None)]
            src[axis] = slice(None, -1) if step == 1 else slice(1, None)
            dst[axis] = slice(1, None) if step == 1 else slice(None, -1)
            src, dst = tuple(src), tuple(dst)
            total[dst] += out[src] * known[src][..., None]
            count[dst] += known[src]
        new = ~known & (count > 0)
        if not new.any():
            break
        out[new] = total[new] / count[new][..., None]
        known = known | new
    if not known.all():
        out[~known] = rgb[alpha > 0].mean(axis=0)
    return (out + 0.5).astype(np.uint8)


def read_image(data: bytes) -> SourceImage:
    try:
        im = Image.open(io.BytesIO(data))
        fmt = im.format
        if fmt not in ("PNG", "JPEG", "MPO", "WEBP"):
            raise InputError(f"input must be PNG, JPEG or WebP, got {fmt}")
        frames = getattr(im, "n_frames", 1)
        if frames > 1 and fmt != "MPO":
            raise InputError("animated images are not supported")
        chunks = _png_chunks(data) if fmt == "PNG" else []
        # PIL silently reduces 16-bit RGB to 8 bit, so look at the header itself.
        if (chunks and chunks[0][1][8] == 16) or im.mode.startswith(("I", "F")):
            raise InputError("16-bit and floating point images are not supported (they would lose precision)")
        if im.mode == "CMYK":
            raise InputError("CMYK images are not supported")
        im.load()
        info = dict(im.info)
        upright = ImageOps.exif_transpose(im)
        exif = upright.getexif()
    except InputError:
        raise
    except Exception as e:  # truncated files, decompression bombs, unknown formats
        raise InputError(f"not a readable image: {e}") from e

    if min(upright.size) < MIN_SIDE:
        raise InputError(f"the image must be at least {MIN_SIDE} px on each side")

    notes: list[str] = []
    mode = upright.mode
    has_alpha = mode in ("RGBA", "LA", "PA") or "transparency" in info
    icc = info.get("icc_profile")
    space = icc[16:20] if icc else None
    gray = mode in ("L", "LA", "1") and space in (None, b"GRAY")
    if icc and space != (b"GRAY" if gray else b"RGB "):
        notes.append(f"ICC profile ({space.decode(errors='replace').strip()}) does not match the image and was dropped")
        icc = None
    if mode in ("P", "PA", "1"):
        notes.append(f"{'palette' if mode != '1' else '1-bit'} image written as 8-bit")

    alpha = None
    if has_alpha:
        rgba = np.asarray(upright.convert("RGBA"))
        alpha = rgba[..., 3].copy()
        rgb = _bleed(rgba[..., :3].copy(), alpha)
        notes.append("alpha channel resampled with Lanczos (not by the model)")
        if (alpha == 0).any():
            notes.append("colours under fully transparent pixels were replaced by neighbouring colours")
    else:
        rgb = np.array(upright.convert("RGB"))

    if fmt == "MPO":
        notes.append("only the main picture is upscaled; further MPO pictures (e.g. an HDR gain map) are dropped")
    if info.get("xmp") or info.get("XML:com.adobe.xmp"):
        notes.append("XMP metadata is not carried over")
    if fmt != "PNG" and (info.get("comment") or info.get("photoshop")):
        notes.append("comment / IPTC metadata is not carried over")
    dropped = sorted({k.decode(errors="replace") for k, _ in chunks if k not in _HANDLED_CHUNKS})
    if dropped:
        notes.append(f"PNG chunks not carried over: {', '.join(dropped)}")

    return SourceImage(
        rgb=rgb, alpha=alpha, gray=gray, icc=icc, exif=exif, dpi=info.get("dpi"),
        colour_chunks=[(k, v) for k, v in chunks if k in _COLOUR_CHUNKS], notes=notes,
    )


def write_png(source: SourceImage, rgb: np.ndarray) -> bytes:
    """PNG of the upscaled `rgb` with the source's alpha, colour space and metadata."""
    height, width = rgb.shape[:2]
    img = Image.fromarray(rgb)
    if source.gray:
        img = img.convert("L")
    if source.alpha is not None:
        img.putalpha(Image.fromarray(source.alpha).resize((width, height), Image.Resampling.LANCZOS))

    options: dict = {"format": "PNG"}
    if source.icc:
        options["icc_profile"] = source.icc
    if source.dpi:
        options["dpi"] = source.dpi
    if len(source.exif):
        exif_ifd = source.exif.get_ifd(0x8769)
        for tag, value in ((0xA002, width), (0xA003, height)):  # PixelXDimension / PixelYDimension
            if tag in exif_ifd:
                exif_ifd[tag] = value
        options["exif"] = source.exif.tobytes()
    buf = io.BytesIO()
    img.save(buf, **options)
    png = buf.getvalue()

    if not source.colour_chunks:
        return png
    extra = b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in source.colour_chunks)
    ihdr_end = len(_PNG_SIGNATURE) + 12 + 13
    return png[:ihdr_end] + extra + png[ihdr_end:]
