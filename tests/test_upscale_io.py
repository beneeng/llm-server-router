"""Image handling of the upscalers: nothing about the source is changed or dropped silently.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_upscale_io.py -v
"""
from __future__ import annotations

import io
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _upscale_io as uio  # noqa: E402


def encode(img: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def nearest(rgb: np.ndarray, factor: int = 2) -> np.ndarray:
    return rgb.repeat(factor, axis=0).repeat(factor, axis=1)


def roundtrip(data: bytes, factor: int = 2) -> tuple[uio.SourceImage, Image.Image]:
    src = uio.read_image(data)
    return src, Image.open(io.BytesIO(uio.write_png(src, nearest(src.rgb, factor))))


def gradient(w: int, h: int) -> Image.Image:
    a = np.zeros((h, w, 3), np.uint8)
    a[..., 0] = np.arange(w)[None, :] % 256
    a[..., 1] = np.arange(h)[:, None] % 256
    return Image.fromarray(a)


# ── target size ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("args, expected", [
    (dict(scale=2), (1002, 666)),
    (dict(scale=1.5), (752, 500)),       # 501*1.5 = 751.5, 333*1.5 = 499.5
    (dict(short_edge=1000), (1505, 1000)),
])
def test_target_size(args, expected):
    assert uio.target_size(501, 333, **args) == expected


def test_target_size_short_edge_is_exact_for_portrait():
    assert uio.target_size(333, 501, short_edge=1000) == (1000, 1505)


@pytest.mark.parametrize("args", [
    {}, dict(scale=2, short_edge=900), dict(scale=0.5), dict(scale=9), dict(short_edge=100),
])
def test_target_size_rejects(args):
    with pytest.raises(uio.InputError):
        uio.target_size(501, 333, **args)


# ── decoding ─────────────────────────────────────────────────────────────────

def test_pixels_arrive_unchanged():
    img = gradient(40, 30)
    src = uio.read_image(encode(img))
    assert np.array_equal(src.rgb, np.asarray(img))
    assert src.alpha is None and (src.width, src.height) == (40, 30)


def test_exif_orientation_is_applied_and_removed_other_exif_stays():
    exif = Image.Exif()
    exif[0x0112] = 6            # rotate 90 degrees clockwise on display
    exif[0x010F] = "CameraCo"
    src, out = roundtrip(encode(gradient(40, 30), "JPEG", exif=exif.tobytes()))
    assert (src.width, src.height) == (30, 40)
    assert out.size == (60, 80)
    assert out.getexif().get(0x0112, 1) == 1
    assert out.getexif()[0x010F] == "CameraCo"


def test_exif_pixel_dimensions_follow_the_new_size():
    exif = Image.Exif()
    exif.get_ifd(0x8769).update({0xA002: 40, 0xA003: 30})
    _, out = roundtrip(encode(gradient(40, 30), "JPEG", exif=exif.tobytes()))
    ifd = out.getexif().get_ifd(0x8769)
    assert (ifd[0xA002], ifd[0xA003]) == (80, 60)


def test_icc_profile_is_kept_and_pixels_are_not_converted():
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img = gradient(40, 30)
    src, out = roundtrip(encode(img, icc_profile=icc))
    assert np.array_equal(src.rgb, np.asarray(img))
    assert out.info["icc_profile"] == icc


def test_dpi_is_kept():
    _, out = roundtrip(encode(gradient(40, 30), dpi=(300, 300)))
    assert out.info["dpi"] == pytest.approx((300, 300), abs=0.1)


def test_png_colour_chunks_are_copied():
    info = PngImagePlugin.PngInfo()
    info.add(b"gAMA", struct.pack(">I", 45455))
    _, out = roundtrip(encode(gradient(40, 30), pnginfo=info))
    out.load()
    assert out.info["gamma"] == pytest.approx(0.45455)


def test_output_png_has_valid_checksums():
    info = PngImagePlugin.PngInfo()
    info.add(b"gAMA", struct.pack(">I", 45455))
    src = uio.read_image(encode(gradient(40, 30), pnginfo=info))
    data = uio.write_png(src, nearest(src.rgb))
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        body = data[pos + 4:pos + 8 + length]
        assert struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0] == zlib.crc32(body)
        pos += 12 + length


def test_dropped_metadata_is_reported():
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a prompt")
    src = uio.read_image(encode(gradient(40, 30), pnginfo=info))
    assert any("tEXt" in n for n in src.notes)


def test_grayscale_stays_grayscale():
    src, out = roundtrip(encode(gradient(40, 30).convert("L")))
    assert src.rgb.shape == (30, 40, 3)
    assert out.mode == "L" and out.size == (80, 60)


def test_alpha_is_resampled_and_kept():
    img = gradient(40, 30).convert("RGBA")
    a = np.full((30, 40), 255, np.uint8)
    a[:, :20] = 0
    img.putalpha(Image.fromarray(a))
    src, out = roundtrip(encode(img))
    assert out.mode == "RGBA" and out.size == (80, 60)
    alpha = np.asarray(out.getchannel("A"))
    assert alpha[:, :30].max() == 0 and alpha[:, 50:].min() == 255
    assert any("alpha" in n for n in src.notes)


def test_transparent_pixels_take_the_neighbouring_colour():
    """Whatever RGB hides under alpha 0 must not bleed into the visible edge."""
    a = np.zeros((20, 20, 4), np.uint8)
    a[:, 10:] = (200, 100, 50, 255)      # left half: transparent black
    src = uio.read_image(encode(Image.fromarray(a, "RGBA")))
    assert np.array_equal(src.rgb, np.broadcast_to((200, 100, 50), (20, 20, 3)))


def test_visible_pixels_are_never_touched_by_the_fill():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (40, 40, 4), np.uint8)
    a[..., 3] = np.where(a[..., 3] < 128, 0, a[..., 3])
    src = uio.read_image(encode(Image.fromarray(a, "RGBA")))
    visible = a[..., 3] > 0
    assert np.array_equal(src.rgb[visible], a[..., :3][visible])


def test_palette_with_transparency_becomes_rgba():
    img = gradient(40, 30).convert("P")
    _, out = roundtrip(encode(img, transparency=0))
    assert out.mode == "RGBA"


# ── rejected instead of silently degraded ────────────────────────────────────

def png_16bit_rgb() -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    raw = b"".join(b"\x00" + b"\x12\x34" * 3 * 20 for _ in range(20))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 20, 20, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("data, match", [
    (png_16bit_rgb(), "16"),
    (encode(Image.new("I;16", (20, 20))), "16"),
    (encode(Image.new("CMYK", (20, 20)), "JPEG"), "CMYK"),
    (encode(gradient(20, 20), "GIF"), "PNG, JPEG or WebP"),
    (encode(gradient(20, 20), save_all=True, append_images=[Image.new("RGB", (20, 20))]), "animat"),
    (encode(gradient(15, 40)), "at least"),
    (b"not an image", "readable"),
])
def test_rejected(data, match):
    with pytest.raises(uio.InputError, match=match):
        uio.read_image(data)
