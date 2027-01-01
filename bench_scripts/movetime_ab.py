#!/usr/bin/env python3
"""Fixed-movetime A/B on real game positions: depth/nodes/NPS/eval side by side."""
from __future__ import annotations

import argparse
import re
import statistics
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from nps_probe import run  # noqa: E402

FENS = [
    ("startpos", "startpos"),
    ("kipiwete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("middlegame", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("endgame", "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"),
    ("tactical", "fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8"),
]


def parse(last):
    g = lambda pat: (re.search(pat, last or "").group(1) if re.search(pat, last or "") else "0")
    return int(g(r" depth (\d+)")), int(g(r" nodes (\d+)")), int(g(r" nps (\d+)")), g(r" score (cp -?\d+|mate -?\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--movetime", type=int, default=400)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    args = ap.parse_args()

    go = f"go movetime {args.movetime}"
    for name, fen in FENS:
        rows = {"a": [], "b": []}
        for _ in range(args.reps):
            for tag, exe in (("a", args.a), ("b", args.b)):
                last, bm, wall = run(exe, 0, args.threads, args.hash, fen, "", "", "", [], go_cmd=go)
                rows[tag].append(parse(last))
        line = f"{name:11s} mv={args.movetime} "
        for tag in ("a", "b"):
            d = statistics.median([r[0] for r in rows[tag]])
            n = statistics.median([r[1] for r in rows[tag]])
            nps = statistics.median([r[2] for r in rows[tag]])
            line += f"| {tag}: d={d:2.0f} nodes={n:8.0f} nps={nps:8.0f} "
        print(line)


if __name__ == "__main__":
    main()
