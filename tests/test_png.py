"""ittyon.write_png: the stdlib RGBA encoder, checked by parsing the file
back apart (signature, IHDR fields, decompressed scanlines) -- no image
library in the test dependencies."""

import struct
import zlib

import numpy as np
import pytest

import ittyon


def parse_png(data):
    """{tag: bytes} of every chunk, verifying lengths and CRCs."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, off = {}, 8
    while off < len(data):
        n = struct.unpack(">I", data[off : off + 4])[0]
        tag, body = data[off + 4 : off + 8], data[off + 8 : off + 8 + n]
        assert struct.unpack(">I", data[off + 8 + n : off + 12 + n])[0] == (
            zlib.crc32(tag + body) & 0xFFFFFFFF
        )
        chunks[tag] = chunks.get(tag, b"") + body
        off += 12 + n
    return chunks


def decode_rgba(data):
    """(H, W, 4) uint8 from a written PNG (filter 0, 8-bit RGBA)."""
    chunks = parse_png(data)
    w, h, depth, color, comp, filt, _ = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (depth, color, comp, filt) == (8, 6, 0, 0)
    rows = zlib.decompress(chunks[b"IDAT"])
    assert len(rows) == h * (1 + 4 * w)
    return (
        np.frombuffer(rows, np.uint8)
        .reshape(h, 1 + 4 * w)[:, 1:]
        .reshape(h, w, 4)
    )


def test_write_png_roundtrips_exact_bytes(tmp_path):
    rng = np.random.default_rng(3)
    for img in (
        rng.integers(0, 256, (1, 1, 4), np.uint8),  # 1x1
        rng.integers(0, 256, (5, 7, 4), np.uint8),
        rng.integers(0, 256, (64, 48, 4), np.uint8),
        rng.integers(0, 256, (6, 8, 4), np.uint8)[:, ::2],  # non-contiguous view
    ):
        path = ittyon.write_png(tmp_path / "t.png", img)
        assert (decode_rgba(path.read_bytes()) == np.ascontiguousarray(img)).all()
    img = np.array([[[0, 0, 0, 0], [255, 255, 255, 255]]], np.uint8)
    ittyon.write_png(tmp_path / "edge.png", img)
    assert (decode_rgba((tmp_path / "edge.png").read_bytes()) == img).all()


def test_write_png_takes_str_and_makes_parents(tmp_path):
    img = np.zeros((2, 3, 4), np.uint8)
    out = ittyon.write_png(str(tmp_path / "a" / "b" / "t.png"), img)
    assert out.exists() and out.parent == tmp_path / "a" / "b"
    assert (decode_rgba(out.read_bytes()) == img).all()  # str paths too


BAD = [
    np.zeros((3, 3, 3), np.uint8),
    np.zeros((3, 3, 4), np.float32),
    np.zeros(12),
]


@pytest.mark.parametrize("bad", BAD)
def test_write_png_validates_the_array(tmp_path, bad):
    with pytest.raises(ValueError, match=r"\(H, W, 4\) uint8"):
        ittyon.write_png(tmp_path / "bad.png", bad)
    assert not (tmp_path / "bad.png").exists()
