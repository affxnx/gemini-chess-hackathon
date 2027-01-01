#!/usr/bin/env python3
"""Deterministic fixed-depth node-count comparison between engines.

Node counts are deterministic for single-threaded searches with a fresh table,
so this is a cheap, noise-free probe of search efficiency (and explosions).
"""
from __future__ import annotations

import argparse
import re
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from nps_probe import run  # noqa: E402

POSITIONS = [
    ("startpos", "startpos"),
    ("kipiwete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mid8", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("mid_caro", "fen rnbqkb1r/pp1pppp1/2p2n1p/8/8/1QP2N2/PP1PPPPP/RNB1KB1R w KQkq - 0 4"),
    ("tactical", "fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8"),
    ("endgame", "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    args = ap.parse_args()

    print(f"depth={args.depth} threads={args.threads} hash={args.hash}")
    print(f"{'pos':10s} {'A nodes':>11s} {'A ms':>7s} {'B nodes':>11s} {'B ms':>7s} {'A/B':>7s} "
          f"{'A score':>10s} {'B score':>10s}")
    tot = [0, 0]
    for name, fen in POSITIONS:
        rows = {}
        for tag, exe in (("A", args.a), ("B", args.b)):
            last, bm, wall = run(exe, args.depth, args.threads, args.hash, fen, "", "", "", [])
            nodes = int(re.search(r" nodes (\d+)", last).group(1)) if last and " nodes " in last else 0
            ms = int(re.search(r" time (\d+)", last).group(1)) if last and " time " in last else 0
            sc = re.search(r" score (cp -?\d+|mate -?\d+)", last)
            rows[tag] = (nodes, ms, sc.group(1) if sc else "?")
        nA, tA, sA = rows["A"]
        nB, tB, sB = rows["B"]
        tot[0] += nA
        tot[1] += nB
        ratio = (nA / nB) if nB else 0
        print(f"{name:10s} {nA:11d} {tA:7d} {nB:11d} {tB:7d} {ratio:7.2f} {sA:>10s} {sB:>10s}")
    print(f"{'TOTAL':10s} {tot[0]:11d} {'':7s} {tot[1]:11d} {'':7s} "
          f"{(tot[0]/tot[1] if tot[1] else 0):7.2f}")


if __name__ == "__main__":
    main()
