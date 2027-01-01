"""Run `go depth N` with the engine's BenchStats counters on and print the report line.

Usage: python bench_scripts/bench_stats.py --exe bench_logs\\uci_v03k.exe --eval weights\\nnue_big_deep.bin --depth 18 [--pos mid8]
"""
import argparse
import subprocess
import sys

POSITIONS = [
    ("startpos", "startpos"),
    ("kiwipete", "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mid8", "fen r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8"),
    ("mid_caro", "fen rnbqkb1r/pp1pppp1/2p2n1p/8/8/1QP2N2/PP1PPPPP/RNB1KB1R w KQkq - 0 4"),
    ("tactical", "fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8"),
    ("endgame", "fen 8/2p2pk1/1p2p1p1/3pP2p/3P3P/2P2KP1/8/8 w - - 0 40"),
]


def run(exe, eval_file, pos_cmd, depth, bench, opts, threads=1, hash_mb=64, extra_go=""):
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="ascii",
                         errors="replace", bufsize=1)
    w = lambda c: (p.stdin.write(c + "\n"), p.stdin.flush())
    w("uci")
    while True:
        l = p.stdout.readline()
        if not l or l.strip() == "uciok":
            break
    if eval_file:
        w("setoption name EvalFile value " + eval_file)
    for o in ["Threads=%d" % threads, "Hash=%d" % hash_mb] + opts:
        w("setoption name " + o.replace("=", " value ", 1))
    w("setoption name BenchStats value " + ("true" if bench else "false"))
    w("isready")
    while True:
        l = p.stdout.readline()
        if not l or l.strip() == "readyok":
            break
    w("ucinewgame")
    w("position " + pos_cmd)
    w(("go depth %d %s" % (depth, extra_go)).strip())
    bench_line = None
    while True:
        l = p.stdout.readline()
        if not l:
            break
        if l.startswith("info string depth="):
            bench_line = l.strip()[len("info string "):]
        if l.startswith("bestmove"):
            break
    w("quit")
    try:
        p.wait(timeout=5)
    except Exception:
        p.kill()
    return bench_line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--eval", default="")
    ap.add_argument("--depth", type=int, default=18)
    ap.add_argument("--pos", default="mid8")
    ap.add_argument("--opt", action="append", default=[], help="extra setoption e.g. TuneAsp=8")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    sel = [p for p in POSITIONS if p[0] == a.pos or a.pos == "all"]
    for name, pos in sel:
        line = run(a.exe, a.eval, pos, a.depth, not a.no_bench, a.opt, a.threads, a.hash)
        print("== %s d%d" % (name, a.depth))
        print("  " + (line if line else "(no bench line)"))


if __name__ == "__main__":
    main()
