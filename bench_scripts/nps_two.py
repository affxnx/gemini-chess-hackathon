"""Interleaved fixed-movetime NPS comparison of two engine binaries."""
from __future__ import annotations

import argparse
import re
import statistics
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from nps_probe import run  # noqa: E402

FENS = [
    ("startpos", "startpos"),
    ("mid8", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("kipiwete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
]


def nps_of(exe, fen, ms, threads, hash_mb, repeats):
    out = []
    for _ in range(repeats):
        last, bm, wall = run(exe, 0, threads, hash_mb, fen, "", "", "", [], go_cmd=f"go movetime {ms}")
        m = re.search(r" nps (\d+)", last or "")
        d = re.search(r" depth (\d+)", last or "")
        out.append((int(m.group(1)) if m else 0, int(d.group(1)) if d else 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--ms", type=int, default=700)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    args = ap.parse_args()

    totals = {"a": [], "b": []}
    for name, fen in FENS:
        row = f"{name:9s}"
        for tag, exe in (("a", args.a), ("b", args.b)):
            vals = nps_of(exe, fen, args.ms, args.threads, args.hash, args.reps)
            med_nps = statistics.median([v[0] for v in vals])
            med_d = statistics.median([v[1] for v in vals])
            totals[tag].append(med_nps)
            row += f" | {tag}: nps={int(med_nps):>9,d} d={med_d:>2.0f}"
        print(row)
    a = statistics.mean(totals["a"])
    b = statistics.mean(totals["b"])
    print(f"mean nps: a={int(a):,d}  b={int(b):,d}  b/a={b/a:.4f}")


if __name__ == "__main__":
    main()
