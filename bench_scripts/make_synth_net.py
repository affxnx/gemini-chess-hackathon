#!/usr/bin/env python3
"""Generate deterministic synthetic NNUE weight files (exact engine sizes).

Used to measure the *inference cost* (NPS) of each topology before real
trained weights exist. Writes raw (unpadded) Bullet-format files.

  synth_fast.bin      198,928 B   PairwiseNet<128,1>
  synth_big.bin    15,747,088 B   PairwiseNet<1024,10>
  synth_deep.bin   15,880,736 B   DeepNet<1024,10>
"""
from __future__ import annotations

import struct
import sys

import numpy as np


def pairwise(hl: int, ib: int, out: str, seed: int = 1):
    rng = np.random.default_rng(seed)
    l0w = rng.integers(-40, 41, size=ib * 768 * hl, dtype=np.int16)
    l0b = rng.integers(-200, 201, size=hl, dtype=np.int16)
    l1w = rng.integers(-40, 41, size=8 * hl, dtype=np.int16)
    l1b = rng.integers(-1000, 1001, size=8, dtype=np.int16)
    with open(out, "wb") as f:
        f.write(l0w.tobytes())
        f.write(l0b.tobytes())
        f.write(l1w.tobytes())
        f.write(l1b.tobytes())
    print(out, ib * 768 * hl * 2 + hl * 2 + 8 * hl * 2 + 16, "bytes")


def deep4l(out: str, seed: int = 2, hl: int = 1024, ib: int = 10):
    rng = np.random.default_rng(seed)
    l0w = rng.integers(-40, 41, size=ib * 768 * hl, dtype=np.int16)
    l0b = rng.integers(-200, 201, size=hl, dtype=np.int16)
    l1w = rng.integers(-40, 41, size=8 * 16 * hl, dtype=np.int8)
    l1b = (rng.standard_normal(8 * 16) * 0.05).astype(np.float32)
    l2w = (rng.standard_normal(8 * 32 * 16) * 0.05).astype(np.float32)
    l2b = (rng.standard_normal(8 * 32) * 0.02).astype(np.float32)
    l3w = (rng.standard_normal(8 * 32) * 0.05).astype(np.float32)
    l3b = (rng.standard_normal(8) * 0.01).astype(np.float32)
    with open(out, "wb") as f:
        for a in (l0w, l0b, l1w, l1b, l2w, l2b, l3w, l3b):
            f.write(a.tobytes())
    import os
    print(out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    pairwise(128, 1, f"{d}/synth_fast.bin")
    pairwise(1024, 10, f"{d}/synth_big.bin")
    deep4l(f"{d}/synth_deep.bin")
