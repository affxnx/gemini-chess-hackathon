#!/usr/bin/env python3
"""Single-position UCI probe: fixed-depth NPS + info-line capture.

Usage: python nps_probe.py --exe <path> [--depth 19] [--threads 1] [--hash 64]
                           [--fen "startpos" | "fen <FEN>"] [--eval <path>]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import time


def run(exe, depth, threads, hash_mb, pos_cmd, eval_file, eval_fast, syzygy, extra_opts, go_cmd=None):
    p = subprocess.Popen(
        [exe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="ascii",
        errors="replace",
        bufsize=1,
    )

    def send(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    send("uci")
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.strip() == "uciok":
            break
    for k, v in extra_opts:
        send(f"setoption name {k} value {v}")
    send(f"setoption name Hash value {hash_mb}")
    send(f"setoption name Threads value {threads}")
    if eval_file:
        send(f"setoption name EvalFile value {eval_file}")
    if eval_fast:
        send(f"setoption name FastEvalFile value {eval_fast}")
    if syzygy:
        send(f"setoption name SyzygyPath value {syzygy}")
    send("isready")
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.strip() == "readyok":
            break
    send("ucinewgame")
    send("isready")
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.strip() == "readyok":
            break
    send(f"position {pos_cmd}")
    t0 = time.perf_counter()
    send(go_cmd if go_cmd else f"go depth {depth}")
    last = None
    bm = None
    while True:
        line = p.stdout.readline()
        if not line:
            break
        line = line.strip()
        if line.startswith("info depth"):
            last = line
        if line.startswith("bestmove"):
            bm = line
            break
    dt = time.perf_counter() - t0
    send("quit")
    try:
        p.wait(timeout=3)
    except Exception:
        p.kill()
    return last, bm, dt


def num(field, line, pat):
    m = re.search(pat, line)
    return m.group(1) if m else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--depth", type=int, default=19)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--fen", default="startpos")
    ap.add_argument("--eval", default="")
    ap.add_argument("--fast-eval", default="")
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--opt", action="append", default=[])
    args = ap.parse_args()
    pos = args.fen if args.fen.startswith("startpos") or args.fen.startswith("fen") else f"fen {args.fen}"
    extra = [tuple(o.split("=", 1)) for o in args.opt]
    last, bm, dt = run(
        args.exe, args.depth, args.threads, args.hash, pos,
        args.eval, args.fast_eval, args.syzygy, extra,
    )
    nps = num("nps", last or "", r" nps (\d+)")
    nodes = num("nodes", last or "", r" nodes (\d+)")
    t = num("time", last or "", r" time (\d+)")
    print(f"exe={os.path.basename(args.exe)} depth={args.depth} threads={args.threads} "
          f"wall={dt:.3f}s time={t}ms nodes={nodes} nps={nps}")
    print(f"  {last}")
    print(f"  {bm}")


if __name__ == "__main__":
    main()
