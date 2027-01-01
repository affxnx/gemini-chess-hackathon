#!/usr/bin/env python3
"""Validate exported Bullet NNUE weights (raw or 64B-padded) against crates/engine/src/nnue.rs.

Supported formats:
  - FastNet (Pairwise1L 128x1):   198,928 B raw /    198,976 B padded
  - BigPairwise1L (1024x10hm): 15,747,088 B raw / 15,747,136 B padded
  - Deep4L BigNet (1024x10hm): 15,880,736 B raw / 15,880,768 B padded
"""
import math
import struct
import sys
from pathlib import Path

QA = 255
QB = 64
EVAL_SCALE = 400
OB = 8
DEEP_L2 = 16
DEEP_L3 = 32
L1_DEQUANT = 512.0 / (255.0 * 255.0 * 64.0)

BIG_LAYOUT = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
]
MIRROR = [0, 1, 2, 3, 3, 2, 1, 0]
EXPANDED_BIG = [BIG_LAYOUT[(sq // 8) * 4 + MIRROR[sq % 8]] for sq in range(64)]


def compute_startpos_accs(l0w, l0b, hl: int, ib: int):
    pieces = []
    back = [3, 1, 2, 4, 5, 2, 1, 3]
    for f in range(8):
        pieces.append((0, back[f], f))
        pieces.append((0, 0, 8 + f))
        pieces.append((1, 0, 48 + f))
        pieces.append((1, back[f], 56 + f))

    accs = []
    for persp in (0, 1):
        ksq_rel = 4 if persp == 0 else (60 ^ 56)
        flip = 7 if (ib > 1 and (ksq_rel & 7) > 3) else 0
        bkt = EXPANDED_BIG[ksq_rel] if ib == 10 else 0
        acc = list(l0b)
        for c, pt, sq in pieces:
            cp = 0 if c == persp else 384
            sq_rel = sq if persp == 0 else (sq ^ 56)
            feat = bkt * 768 + cp + pt * 64 + (sq_rel ^ flip)
            base = feat * hl
            for i in range(hl):
                acc[i] += l0w[base + i]
        accs.append(acc)
    return accs


def check_pairwise(path: Path, hl: int, ib: int) -> None:
    data = path.read_bytes()
    l0w_n = ib * 768 * hl
    l0b_n = hl
    l1w_n = OB * hl
    l1b_n = OB
    raw_bytes = (l0w_n + l0b_n + l1w_n + l1b_n) * 2
    pad_bytes = (raw_bytes + 63) & ~63
    assert len(data) in (raw_bytes, pad_bytes), (
        f"{path}: got {len(data)} B, expected {raw_bytes} or {pad_bytes} B"
    )

    vals = struct.unpack(f"<{raw_bytes // 2}h", data[:raw_bytes])
    l0w = vals[:l0w_n]
    l0b = vals[l0w_n : l0w_n + l0b_n]
    l1w = vals[l0w_n + l0b_n : l0w_n + l0b_n + l1w_n]
    l1b = vals[l0w_n + l0b_n + l1w_n :]

    max_l1w = max(abs(x) for x in l1w)
    nonzero_l0 = sum(1 for x in l0w if x != 0)
    assert nonzero_l0 > l0w_n // 10, f"{path}: l0w collapsed (nonzero={nonzero_l0}/{l0w_n})"
    assert max_l1w <= 127, f"{path}: OVERFLOW RISK! max |l1w| = {max_l1w} > 127"

    accs = compute_startpos_accs(l0w, l0b, hl, ib)
    out_b = (32 - 2) // 4
    half = hl // 2
    w_base = out_b * hl
    s = 0
    for side_idx, acc in enumerate(accs):
        off = 0 if side_idx == 0 else half
        for i in range(half):
            a = max(0, min(QA, acc[i]))
            b = max(0, min(QA, acc[i + half]))
            s += (a * l1w[w_base + off + i]) * b
    sp_cp = int(((s // QA) + l1b[out_b]) * EVAL_SCALE // (QA * QB))
    print(
        f"OK Pairwise1L {path.name}: bytes={len(data)} nonzero_l0={nonzero_l0}/{l0w_n} "
        f"max_|l1w|={max_l1w} (<=127) l1b={list(l1b)} startpos_cp={sp_cp}"
    )


def check_deep4l(path: Path) -> None:
    hl = 1024
    ib = 10
    data = path.read_bytes()
    l0w_n = ib * 768 * hl
    l0b_n = hl
    l1w_bytes = OB * DEEP_L2 * hl
    l1b_bytes = OB * DEEP_L2 * 4
    l2w_bytes = OB * DEEP_L3 * DEEP_L2 * 4
    l2b_bytes = OB * DEEP_L3 * 4
    l3w_bytes = OB * DEEP_L3 * 4
    l3b_bytes = OB * 4
    raw_bytes = (l0w_n + l0b_n) * 2 + l1w_bytes + l1b_bytes + l2w_bytes + l2b_bytes + l3w_bytes + l3b_bytes
    pad_bytes = (raw_bytes + 63) & ~63
    assert len(data) in (raw_bytes, pad_bytes), (
        f"{path}: got {len(data)} B, expected {raw_bytes} or {pad_bytes} B"
    )

    off = 0
    l0w = struct.unpack_from(f"<{l0w_n}h", data, off)
    off += l0w_n * 2
    l0b = struct.unpack_from(f"<{l0b_n}h", data, off)
    off += l0b_n * 2
    l1w = struct.unpack_from(f"<{l1w_bytes}b", data, off)
    off += l1w_bytes
    l1b = struct.unpack_from(f"<{OB * DEEP_L2}f", data, off)
    off += l1b_bytes
    l2w = struct.unpack_from(f"<{OB * DEEP_L3 * DEEP_L2}f", data, off)
    off += l2w_bytes
    l2b = struct.unpack_from(f"<{OB * DEEP_L3}f", data, off)
    off += l2b_bytes
    l3w = struct.unpack_from(f"<{OB * DEEP_L3}f", data, off)
    off += l3w_bytes
    l3b = struct.unpack_from(f"<{OB}f", data, off)

    nonzero_l0 = sum(1 for x in l0w if x != 0)
    assert nonzero_l0 > l0w_n // 10, f"{path}: l0w collapsed (nonzero={nonzero_l0}/{l0w_n})"
    max_l1w = max(abs(x) for x in l1w)
    assert max_l1w <= 127, f"{path}: OVERFLOW RISK! max |l1w_i8| = {max_l1w} > 127"

    for name, arr in (("l1b", l1b), ("l2w", l2w), ("l2b", l2b), ("l3w", l3w), ("l3b", l3b)):
        assert all(math.isfinite(x) for x in arr), f"{path}: non-finite value in {name}"

    accs = compute_startpos_accs(l0w, l0b, hl, ib)
    p = [0] * 1024
    for side_idx, acc in enumerate(accs):
        base = 0 if side_idx == 0 else 512
        for i in range(512):
            a = max(0, min(QA, acc[i]))
            b = max(0, min(QA, acc[i + 512]))
            p[base + i] = (a * b) >> 9

    ob = (32 - 2) // 4
    hl2 = [0.0] * DEEP_L2
    for j in range(DEEP_L2):
        w_base = (ob * DEEP_L2 + j) * 1024
        s = sum(p[i] * l1w[w_base + i] for i in range(1024))
        x = max(0.0, min(1.0, s * L1_DEQUANT + l1b[ob * DEEP_L2 + j]))
        hl2[j] = x * x

    hl3 = [0.0] * DEEP_L3
    for k in range(DEEP_L3):
        w_base = (ob * DEEP_L3 + k) * DEEP_L2
        s = sum(hl2[j] * l2w[w_base + j] for j in range(DEEP_L2)) + l2b[ob * DEEP_L3 + k]
        x = max(0.0, min(1.0, s))
        hl3[k] = x * x

    out = sum(hl3[k] * l3w[ob * DEEP_L3 + k] for k in range(DEEP_L3)) + l3b[ob]
    sp_cp = int(round(out * EVAL_SCALE))
    print(
        f"OK Deep4L {path.name}: bytes={len(data)} nonzero_l0={nonzero_l0}/{l0w_n} "
        f"max_|l1w_i8|={max_l1w} (<=127) l3b={[round(v, 3) for v in l3b]} startpos_cp={sp_cp}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: verify_weights.py <nnue_fast.bin|nnue_big.bin|nnue_big_deep.bin> [...]")
        sys.exit(1)
    for arg in sys.argv[1:]:
        p = Path(arg)
        sz = p.stat().st_size
        if sz in (198_928, 198_976):
            check_pairwise(p, 128, 1)
        elif sz in (15_747_088, 15_747_136):
            check_pairwise(p, 1024, 10)
        elif sz in (15_880_736, 15_880_768):
            check_deep4l(p)
        else:
            raise AssertionError(f"Unknown net byte size for {p}: {sz}")
