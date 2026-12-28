"""A minimal OpenEXR writer: one RGB half-float scanline image, ZIP compressed.

Enough for the sky's dome texture without an imaging library (the package runs in plain
Python, hython and Isaac's Python alike). The same pixels always give the same bytes.

Format (OpenEXR "Technical Introduction" and "OpenEXR File Layout"): magic and version,
a header of attributes ended by a null byte, a table of chunk offsets, then the chunks.
ZIP compression packs 16 scanlines a chunk; inside a chunk each line holds its channels in
alphabetical order (B, G, R), each channel's pixels in a row. Before zlib, the bytes are
split into even and odd halves and delta-coded (ImfZip.cpp). A chunk that doesn't shrink
is stored raw: a reader takes a chunk whose size equals the raw size as uncompressed.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = 20000630
VERSION = 2                      # single-part scanline file
HALF = 1                         # pixel type
ZIP_COMPRESSION = 3              # 16 scanlines per chunk
ZIP_LINES = 16
CHANNELS = "BGR"                 # alphabetical, as the format requires


def _attr(name: str, kind: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data


def _header(width: int, height: int) -> bytes:
    chlist = b"".join(c.encode() + b"\0" + struct.pack("<iB3xii", HALF, 0, 1, 1) for c in CHANNELS) + b"\0"
    window = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    return (struct.pack("<ii", MAGIC, VERSION)
            + _attr("channels", "chlist", chlist)
            + _attr("compression", "compression", struct.pack("<B", ZIP_COMPRESSION))
            + _attr("dataWindow", "box2i", window)
            + _attr("displayWindow", "box2i", window)
            + _attr("lineOrder", "lineOrder", struct.pack("<B", 0))           # increasing y
            + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
            + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
            + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
            + b"\0")


def _zip(raw: bytes) -> bytes:
    """OpenEXR's ZIP: interleave split (even bytes, then odd), delta predictor, zlib."""
    b = np.frombuffer(raw, dtype=np.uint8)
    t = np.concatenate([b[0::2], b[1::2]]).astype(np.int16)
    t[1:] = (np.diff(t) + 128) & 0xFF
    return zlib.compress(t.astype(np.uint8).tobytes(), 6)


def encode_rgb(rgb: np.ndarray) -> bytes:
    """The file's bytes for an (height, width, 3) linear RGB image. Values are stored as
    half floats: they must be finite and within ±65504."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (height, width, 3), got {rgb.shape}")
    if not np.all(np.isfinite(rgb)) or np.abs(rgb).max(initial=0.0) > float(np.finfo(np.float16).max):
        raise ValueError("pixel values must be finite and fit a half float")
    height, width, _ = rgb.shape
    planes = rgb[:, :, ::-1].astype("<f2")              # B, G, R
    header = _header(width, height)
    chunks = []
    for y0 in range(0, height, ZIP_LINES):
        block = planes[y0:y0 + ZIP_LINES]               # lines × width × channel
        raw = np.ascontiguousarray(block.transpose(0, 2, 1)).tobytes()   # per line: B row, G row, R row
        packed = _zip(raw)
        data = packed if len(packed) < len(raw) else raw
        chunks.append(struct.pack("<ii", y0, len(data)) + data)
    offset = len(header) + 8 * len(chunks)
    table = []
    for c in chunks:
        table.append(struct.pack("<Q", offset))
        offset += len(c)
    return header + b"".join(table) + b"".join(chunks)


def read_rgb(path: Path) -> np.ndarray:
    """Read back a file from encode_rgb (this writer's layout only): for tests and
    checks, not a general EXR reader."""
    data = Path(path).read_bytes()
    if struct.unpack_from("<i", data, 0)[0] != MAGIC:
        raise ValueError(f"{path}: not an OpenEXR file")
    pos, attrs = 8, {}
    while data[pos] != 0:
        end = data.index(b"\0", pos)
        name = data[pos:end].decode()
        tend = data.index(b"\0", end + 1)
        size = struct.unpack_from("<i", data, tend + 1)[0]
        attrs[name] = data[tend + 5:tend + 5 + size]
        pos = tend + 5 + size
    pos += 1
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"])
    width, height = x1 - x0 + 1, y1 - y0 + 1
    if attrs["compression"] != struct.pack("<B", ZIP_COMPRESSION):
        raise ValueError(f"{path}: only this module's ZIP layout is supported")
    count = -(-height // ZIP_LINES)
    offsets = struct.unpack_from(f"<{count}Q", data, pos)
    out = np.empty((height, width, 3), dtype=np.float32)
    for off in offsets:
        y, size = struct.unpack_from("<ii", data, off)
        lines = min(ZIP_LINES, height - y)
        raw_size = lines * width * 3 * 2
        body = data[off + 8:off + 8 + size]
        if size < raw_size:
            t = np.frombuffer(zlib.decompress(body), dtype=np.uint8).astype(np.int64)
            t = (np.cumsum(np.concatenate([t[:1], t[1:] - 128])) & 0xFF).astype(np.uint8)
            half = (len(t) + 1) // 2
            raw = np.empty_like(t)
            raw[0::2], raw[1::2] = t[:half], t[half:]
            body = raw.tobytes()
        block = np.frombuffer(body, dtype="<f2").reshape(lines, 3, width).transpose(0, 2, 1)
        out[y:y + lines] = block[:, :, ::-1]
    return out
