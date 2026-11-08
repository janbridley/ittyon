"""PNG output: the one image format the renderer writes, stdlib only.

ittyon's images are (H, W, 4) uint8 arrays with STRAIGHT alpha, and PNG
carries exactly that: 8-bit RGBA, no gamma chunk, one zlib IDAT.  Filter 0
(None) per scanline keeps the encoder auditable and the bytes predictable
-- the same encoder docs/examples used inline before it moved here.
"""

import struct
import zlib
from pathlib import Path

from numpy.typing import ArrayLike

_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path, img: ArrayLike) -> Path:
    """Write `img` -- (H, W, 4) uint8, straight alpha -- to `path` as a PNG
    and return the path written.  Creates parent directories as needed;
    `path` may be str or Path."""
    import numpy as np

    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 4 or img.dtype != np.uint8:
        raise ValueError(
            f"write_png needs an (H, W, 4) uint8 image, got shape {img.shape} "
            f"dtype {img.dtype}"
        )
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        _SIG
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )
    return path
