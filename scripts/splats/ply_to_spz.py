"""
Converts a gaussian splat PLY (3DGS layout, as Spirula writes it) to Niantic's compressed .spz format, about 9x
smaller (e.g. 700 MB -> 80 MB). Pure numpy + gzip, nothing to install:

    python ply_to_spz.py <splat.ply> [more.ply ...]     each written next to its PLY, same name with .spz
    e.g. python ply_to_spz.py /asap3/.../processed/*/segmentation/splat/*.ply   (splats without an .spz yet)

Format: SPZ version 3 (gzip, read by all SPZ loaders; version 4 uses zstd and is too new for some viewers), packed
exactly like Niantic's reference (github.com/nianticlabs/spz, src/cc/load-spz.cc, packGaussians): positions 24-bit
fixed point (12 fractional bits), opacity sigmoid -> 8 bit, colour DC * 0.15 + 0.5 -> 8 bit, log scales
(s + 10) * 16 -> 8 bit, rotations as the smallest three quaternion components (10 bits each + 2 bit index), SH
degree 1 to 5 bits and higher to 4 bits. Coordinates are stored as they are (no RDF -> RUB flip like Niantic's PLY
example): our splats live in the Blender world of the renders, and the website's viewer (Spark) reads PLY and SPZ
the same raw way, so the SPZ shows exactly like the PLY.
"""

from pathlib import Path

import sys
import gzip
import struct

import numpy as np

# ============================================================
# CONFIG
# ============================================================

SPZ_VERSION = 3
SPZ_MAGIC = 0x5053474E           # "NGSP"
FRACTIONAL_BITS = 12
COLOR_SCALE = 0.15
SH1_BITS = 5
SH_REST_BITS = 4

# SH coefficients per colour channel -> degree
SH_DEGREES = {0: 0, 3: 1, 8: 2, 15: 3}

# ============================================================
# READING
# ============================================================

PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
             "int": "<i4", "int32": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def read_splat_ply(path):
    """Vertex table of a binary little-endian splat PLY as a numpy structured array."""

    with open(path, "rb") as fh:

        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")

        fields, count, in_vertex = [], None, False

        while True:
            line = fh.readline().decode("ascii").strip()
            if line == "end_header":
                break
            parts = line.split()
            if parts[0] == "format" and parts[1] != "binary_little_endian":
                raise ValueError(f"{path}: only binary little-endian PLYs ({parts[1]})")
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                fields.append((parts[2], PLY_TYPES[parts[1]]))

        return np.fromfile(fh, dtype=np.dtype(fields), count=count)

# ============================================================
# PACKING (as Niantic's packGaussians)
# ============================================================

def round_away(x):
    """Rounding like C++ std::round (halves away from zero; numpy rounds them to even)."""

    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def to_uint8(x):

    return np.clip(round_away(x), 0, 255).astype(np.uint8)


def quantize_sh(x, bits):
    """8-bit SH value rounded to the centre of buckets of 2^(8 - bits)."""

    bucket = 1 << (8 - bits)
    q = round_away(x * np.float32(128.0)).astype(np.int64) + 128
    q = (q + bucket // 2) // bucket * bucket

    return np.clip(q, 0, 255).astype(np.uint8)


def pack_rotations(q):
    """Quaternions (x, y, z, w) -> 4 bytes each: index of the largest component (2 bits), the other three with
    sign + 9 bits, scaled by 1/sqrt(1/2)."""

    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    n = len(q)
    largest = np.argmax(np.abs(q), axis=1)
    negate = q[np.arange(n), largest] < 0

    comp = largest.astype(np.uint32)

    for i in range(4):
        keep = largest != i
        neg = ((q[:, i] < 0) ^ negate).astype(np.uint32)
        mag = (np.float32(511.0) * (np.abs(q[:, i]) / np.float32(np.sqrt(0.5))) + np.float32(0.5)).astype(np.uint32)
        comp = np.where(keep, (comp << 10) | (neg << 9) | mag, comp)

    return comp.astype("<u4").view(np.uint8).reshape(n, 4)


def pack(v):
    """Uncompressed SPZ payload (header + attribute streams) of a splat vertex table."""

    names = v.dtype.names
    n = len(v)
    rest = sorted((f for f in names if f.startswith("f_rest_")), key=lambda f: int(f[7:]))
    dim = len(rest) // 3

    if dim not in SH_DEGREES:
        raise ValueError(f"unexpected number of SH coefficients: {len(rest)}")

    degree = SH_DEGREES[dim]

    f32 = lambda *keys: np.stack([v[k].astype(np.float32) for k in keys], axis=1)

    # 24-bit fixed point, little endian, x y z per point
    fixed = round_away(f32("x", "y", "z") * np.float32(1 << FRACTIONAL_BITS)).astype(np.int64)
    positions = np.stack([(fixed >> s) & 0xFF for s in (0, 8, 16)], axis=-1).astype(np.uint8).reshape(n, 9)

    alphas = to_uint8(255.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32))))
    colors = to_uint8(f32("f_dc_0", "f_dc_1", "f_dc_2") * np.float32(COLOR_SCALE * 255.0) + np.float32(0.5 * 255.0))
    scales = to_uint8((f32("scale_0", "scale_1", "scale_2") + np.float32(10.0)) * np.float32(16.0))
    # PLY rot_0 is w
    rotations = pack_rotations(f32("rot_1", "rot_2", "rot_3", "rot_0"))

    streams = [positions, alphas, colors, scales, rotations]

    if degree:
        # PLY: all red coefficients, then green, then blue -> SPZ: per coefficient r, g, b
        sh = f32(*rest).reshape(n, 3, dim).transpose(0, 2, 1)
        packed = np.empty((n, dim, 3), np.uint8)
        packed[:, :3] = quantize_sh(sh[:, :3], SH1_BITS)
        packed[:, 3:] = quantize_sh(sh[:, 3:], SH_REST_BITS)
        streams.append(packed)

    header = struct.pack("<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, n, degree, FRACTIONAL_BITS, 0, 0)

    return header + b"".join(np.ascontiguousarray(s).tobytes() for s in streams), n, degree


def convert(ply_path, spz_path=None):
    """Writes the .spz next to the PLY (or to spz_path); returns (path, points, PLY bytes, SPZ bytes)."""

    ply_path = Path(ply_path)
    spz_path = Path(spz_path) if spz_path else ply_path.with_suffix(".spz")

    payload, n, degree = pack(read_splat_ply(ply_path))

    tmp = spz_path.with_suffix(".spz.part")
    tmp.write_bytes(gzip.compress(payload, compresslevel=6))
    tmp.replace(spz_path)

    return spz_path, n, ply_path.stat().st_size, spz_path.stat().st_size

# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) < 2 or not all(a.endswith(".ply") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(1)

    for ply in sys.argv[1:]:
        path, n, before, after = convert(ply)
        print(f"[SPZ] {path.name}: {n:,} splats, {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB "
              f"({before / max(after, 1):.1f}x smaller)", flush=True)


if __name__ == "__main__":
    main()
