#!/usr/bin/env python3
"""Fixed-depth node comparison with a WARM transposition table.

`node_compare.py` measures cold-TT node counts. Real games search with a
populated TT, so this variant warms the table (depth 15 same position) and then
measures the nodes needed for depth 17.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

POSITIONS = [
    ("startpos", "startpos"),
    ("kipiwete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mid8", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("endgame", "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"),
]


def run_warm(exe, fen, warm_depth, target_depth, threads, hash_mb):
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="ascii",
                         errors="replace", bufsize=1)
    w = lambda c: (p.stdin.write(c + "\n"), p.stdin.flush())
    w("uci")
    while p.stdout.readline().strip() != "uciok":
        pass
    w(f"setoption name Hash value {hash_mb}")
    w(f"setoption name Threads value {threads}")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    w("ucinewgame")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass

    def search(depth):
        w(f"position {fen}")
        w(f"go depth {depth}")
        last = ""
        while True:
            line = p.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("info depth"):
                last = line
            if line.startswith("bestmove"):
                break
        return last

    search(warm_depth)
    last = search(target_depth)
    w("quit")
    try:
        p.wait(timeout=3)
    except Exception:
        p.kill()
    nodes = int(re.search(r" nodes (\d+)", last).group(1)) if " nodes " in last else 0
    tm = int(re.search(r" time (\d+)", last).group(1)) if " time " in last else 0
    sc = re.search(r" score (cp -?\d+|mate -?\d+)", last)
    return nodes, tm, sc.group(1) if sc else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--warm", type=int, default=15)
    ap.add_argument("--depth", type=int, default=17)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    args = ap.parse_args()
    print(f"warm depth={args.warm} target depth={args.depth}")
    ta = tb = 0
    for name, fen in POSITIONS:
        na, ma, sa = run_warm(args.a, fen, args.warm, args.depth, args.threads, args.hash)
        nb, mb, sb = run_warm(args.b, fen, args.warm, args.depth, args.threads, args.hash)
        ta += na
        tb += nb
        print(f"{name:9s} A={na:9d} ({ma:5d}ms) {sa:>8s} | B={nb:9d} ({mb:5d}ms) {sb:>8s} | A/B={na/max(1,nb):.2f}")
    print(f"TOTAL     A={ta:9d} B={tb:9d} A/B={ta/max(1,tb):.2f}")


if __name__ == "__main__":
    main()
