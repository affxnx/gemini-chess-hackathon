#!/usr/bin/env python3
"""Head-to-head `go infinite` depth comparison (time-based, e.g. 120 s).

Runs each engine on the same positions for a fixed wall time, stops it, and
reports the deepest completed depth, seldepth, total nodes and average NPS.
This is the metric that matters for "infinite mode" analysis.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time

POSITIONS = [
    ("startpos", "startpos"),
    ("kipiwete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mid8", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("endgame", "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"),
]


def run_infinite(exe, secs, threads, hash_mb, pos, eval_file="", fast_file="", syzygy="", extra=()):
    p = subprocess.Popen(
        [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="ascii", errors="replace", bufsize=1,
    )
    w = lambda c: (p.stdin.write(c + "\n"), p.stdin.flush())
    w("uci")
    while p.stdout.readline().strip() != "uciok":
        pass
    for k, v in extra:
        w(f"setoption name {k} value {v}")
    w(f"setoption name Hash value {hash_mb}")
    w(f"setoption name Threads value {threads}")
    if eval_file:
        w(f"setoption name EvalFile value {eval_file}")
    if fast_file:
        w(f"setoption name FastEvalFile value {fast_file}")
    if syzygy:
        w(f"setoption name SyzygyPath value {syzygy}")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    w("ucinewgame")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    w(f"position {pos}")
    w("go infinite")
    deadline = time.time() + secs
    last_info = ""
    t0 = time.time()
    while time.time() < deadline:
        # non-blocking read is messy; instead we stop at deadline and drain
        time.sleep(0.05)
        break
    # simple blocking loop that reads until deadline via a reader thread
    return p, last_info


def run_infinite_bg(exe, secs, threads, hash_mb, pos, eval_file="", fast_file="", syzygy="", extra=()):
    import threading

    p = subprocess.Popen(
        [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="ascii", errors="replace", bufsize=1,
    )
    w = lambda c: (p.stdin.write(c + "\n"), p.stdin.flush())
    w("uci")
    while p.stdout.readline().strip() != "uciok":
        pass
    for k, v in extra:
        w(f"setoption name {k} value {v}")
    w(f"setoption name Hash value {hash_mb}")
    w(f"setoption name Threads value {threads}")
    if eval_file:
        w(f"setoption name EvalFile value {eval_file}")
    if fast_file:
        w(f"setoption name FastEvalFile value {fast_file}")
    if syzygy:
        w(f"setoption name SyzygyPath value {syzygy}")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    w("ucinewgame")
    w("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    w(f"position {pos}")

    lines = []
    stop_reading = threading.Event()

    def reader():
        while not stop_reading.is_set():
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line.strip())

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    time.sleep(0.2)
    w("go infinite")
    time.sleep(secs)
    w("stop")
    time.sleep(1.5)
    stop_reading.set()
    w("quit")
    try:
        p.wait(timeout=3)
    except Exception:
        p.kill()
    infos = [l for l in lines if l.startswith("info depth")]
    last = infos[-1] if infos else ""
    bm = next((l for l in lines if l.startswith("bestmove")), "")
    return last, bm


def parse(line):
    g = lambda pat: (re.search(pat, line or "").group(1) if re.search(pat, line or "") else "0")
    return {
        "depth": int(g(r" depth (\d+)")),
        "seldepth": int(g(r" seldepth (\d+)")),
        "nodes": int(g(r" nodes (\d+)")),
        "nps": int(g(r" nps (\d+)")),
        "time": int(g(r" time (\d+)")),
        "score": g(r" score (cp -?\d+|mate -?\d+)"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default="")
    ap.add_argument("--secs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--eval-a", default="")
    ap.add_argument("--fast-a", default="")
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--only", default="", help="comma-separated position names")
    ap.add_argument("--opt-a", action="append", default=[])
    args = ap.parse_args()

    extra = [tuple(o.split("=", 1)) for o in args.opt_a]
    wanted = set(x for x in args.only.split(",") if x)
    print(f"infinite {args.secs}s threads={args.threads} hash={args.hash}MB")
    for name, fen in POSITIONS:
        if wanted and name not in wanted:
            continue
        for tag, exe in (("A", args.a), ("B", args.b)):
            if not exe:
                continue
            last, bm = run_infinite_bg(
                exe, args.secs, args.threads, args.hash, fen,
                args.eval_a if tag == "A" else "", args.fast_a if tag == "A" else "",
                args.syzygy, extra if tag == "A" else (),
            )
            d = parse(last)
            print(f"{name:9s} {tag} d{d['depth']:<3d} sd{d['seldepth']:<4d} "
                  f"nodes={d['nodes']:>12,d} nps={d['nps']:>10,d} t={d['time']/1000:6.1f}s "
                  f"{d['score']:>8s} {bm.split()[1] if bm else '-'}")


if __name__ == "__main__":
    main()
