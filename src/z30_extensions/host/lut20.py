# SPDX-License-Identifier: LicenseRef-Wonder-Lantern-Community
# Copyright (c) 2026 Wonder Lantern Z30 contributors
"""Experimental 20 MiB YF4 v2. The header and directory are included in the file budget."""
from pathlib import Path
import hashlib
import struct
from . import photo_lut as hl

FILE_BYTES = 20 << 20
PAYLOAD_BYTES = FILE_BYTES - hl.YF4_HEADER_BYTES
KEYS = 65536
PITCH = 257
ROWS = 20143       # 4096 quadtree roots + 3 * 5349 splits
MAGIC = int.from_bytes(b'NU20', 'little')
VERSION = 2
META = 80
assert (KEYS + ROWS * PITCH) * 4 <= PAYLOAD_BYTES


def partition():
    """Return row numbers in Cr-major order. Depends only on YUV geometry."""
    import numpy as np
    cr, cb = np.indices((256, 256), dtype=np.int32) - 128
    # Changing Y translates R,G,B equally. No Y can bring a triplet with
    # channel spread >255 into the RGB cube. Allow a margin for quantization.
    d = np.stack((91881 * cr, -22554 * cb - 46802 * cr, 116130 * cb))
    span = np.ptp(d, axis=0)
    valid = (span <= 258 * 65536).reshape(64, 4, 64, 4).any(axis=(1, 3))
    split4 = valid.repeat(2, axis=0).repeat(2, axis=1)
    # Refine the innermost 2x2 cells first with deterministic raster tiebreaks.
    budget = (ROWS - 4096) // 3 - int(valid.sum())
    radius = ((2 * cb + 1)**2 + (2 * cr + 1)**2).reshape(128, 2, 128, 2).sum(axis=(1, 3))
    fine = np.zeros_like(split4)
    candidates = np.flatnonzero(split4)
    assert 0 < budget < len(candidates)
    fine.flat[candidates[np.argsort(radius.ravel()[candidates], kind='stable')[:budget]]] = True
    mask = np.where(fine, 0xffff, np.where(split4, 0xfefe, 0xfcfc))
    key = np.arange(KEYS).reshape(256, 256) & mask.repeat(2, axis=0).repeat(2, axis=1)
    centers, inv = np.unique(key.ravel(), return_inverse=True)
    assert len(centers) == ROWS
    return inv.astype(np.int32)


def _pack(planes):
    """Four Cr values cover the tallest cell. Discard each 1 MiB slab after reduction."""
    import numpy as np
    ids = partition()
    result = np.zeros(PAYLOAD_BYTES // 4, dtype='<u4')
    result[:KEYS] = KEYS + ids * PITCH
    out = result[KEYS:KEYS + ROWS * PITCH].reshape(ROWS, PITCH)[:, :256]
    slab = np.empty((4, 256, 256), dtype='<u4')
    stream = iter(planes)
    for start in range(0, KEYS, 1024):
        for plane in slab:
            plane[:] = next(stream)
        local = ids[start:start + 1024]
        rows, counts = np.unique(local, return_counts=True)
        block = slab.reshape(1024, 256)[np.argsort(local, kind='stable')]
        first = counts.cumsum() - counts
        packed = np.zeros((len(rows), 256), dtype='<u4')
        for shift in (0, 8, 16):
            total = np.add.reduceat((block >> shift) & 255, first, axis=0, dtype=np.uint16)
            # At most 16 samples. All means are binary fractions, exact in float32.
            value = np.rint(total / counts[:, None].astype(np.float32)).astype('<u4')
            packed |= value << shift
            if shift == 16:
                packed |= value << 24  # Y, Cb, Cr, Cr for UXTAB16 ROR 8
        out[rows] = packed
    return result.tobytes()


def compact(full):
    """Convert an existing full payload, primarily for cross-checking."""
    import numpy as np
    return _pack(np.frombuffer(full, dtype='<u4').reshape(256, 256, 256))


def generate(grid):
    return _pack(hl._yf4_planes(grid))


def checksum(payload):
    """Two cumulative uint32 sums. Used to detect read errors on camera."""
    import numpy as np
    sums = np.cumsum(np.frombuffer(payload, dtype='<u4'), dtype=np.uint32)
    return int(sums[-1]), int(sums.sum(dtype=np.uint32))


def validate(data):
    import numpy as np
    if len(data) != FILE_BYTES or struct.unpack_from('<4I', data) != (hl.YF4_MAGIC, VERSION, 512, PAYLOAD_BYTES):
        raise ValueError('NU20 size or header')
    if struct.unpack_from('<4I', data, META) != (MAGIC, ROWS, PITCH, KEYS):
        raise ValueError('NU20 metadata')
    magic, flags = struct.unpack_from('<2I', data, hl.MIPU_BLOCK_OFFSET)
    if magic != hl.MIPU_MAGIC or not flags & hl.MIPU_FLAG_VALID or flags & (hl.MIPU_FLAG_DIRECT_ISP | hl.MIPU_FLAG_RGB65):
        raise ValueError('NU20 needs classic MP01')
    hs, flags = struct.unpack_from('<2I', data, hl.HSL_BLOCK_OFFSET)
    if (hs, flags) != (0, 0) and hs != hl.HSL_MAGIC:
        raise ValueError('NU20 HS01 header')
    payload = memoryview(data)[512:]
    if hashlib.sha256(payload).digest() != data[16:48] or checksum(payload) != struct.unpack_from('<2I', data, 504):
        raise ValueError('NU20 checksum')
    if not np.array_equal(np.frombuffer(payload, '<u4', KEYS), KEYS + PITCH * partition()):
        raise ValueError('NU20 directory')


def build(text, path, title=None, source='<cube>'):
    size, samples = hl.parse_cube_text(text)
    grid = hl.resample_to_65_u16(size, samples)
    payload = generate(grid)
    mp, hs = hl.compile_grid65_to_preview(grid)
    header = bytearray(512)
    struct.pack_into('<4I', header, 0, hl.YF4_MAGIC, VERSION, 512, PAYLOAD_BYTES)
    header[16:48] = hashlib.sha256(payload).digest()
    header[48:80] = (title or Path(source).stem).encode('ascii', 'replace')[:32].ljust(32, b'\0')
    struct.pack_into('<4I', header, META, MAGIC, ROWS, PITCH, KEYS)
    header[96:504] = hl.pack_mipu_block(mp) + hl.pack_hs01_block(hs)
    struct.pack_into('<2I', header, 504, *checksum(payload))
    data = bytes(header) + payload
    validate(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return dict(source=source, output=str(target), source_size=size, bytes=len(data),
                layout='NU20', payload_sha256=header[16:48].hex())
