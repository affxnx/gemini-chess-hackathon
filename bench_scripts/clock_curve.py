#!/usr/bin/env python3
"""Clock-pacing forensics: per-move time percentiles + simulated clock curve.

Replays each game with the PGN's TimeControl to show how much clock each engine
had left at each fullmove, so starvation windows are visible.

Usage: python clock_curve.py <pgn>

PARSING (fixed 2027-01-01, see docs/research/bench-infra-audit.md)
-----------------------------------------------------------------
This script used to carry its own copy of the broken move counter: it counted
whitespace tokens between `{comments}` (so each earlier comment added two
phantom plies), ignored `[FEN]`/`[SetUp "1"]` (every game of the Stockfish
match starts at fullmove 4, white to move) and used `(ply + 1) // 2 + 1` as the
fullmove number, which is off by one for a game starting at move 1 and by three
for a game starting at move 4.  Consequences in the old output: `n` was the
number of comments rather than a move count, `late_depth` was computed from a
bogus "fullmove >= 30" test, and the clock table had no samples at all for
fullmove 10 and 40 (the phantom plies jumped the boundary).

It now uses the shared parser in analyze_pgn.py (python-chess when installed,
correct built-in scanner otherwise).  The clock model itself is unchanged:
base + increment per move, elapsed time = the `...s` field of the move comment,
clamped at zero.  A game whose clock is clamped to 0 is a time forfeit; those
moves are still counted and the clamp is reported by `zero_clock_moves`.
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_pgn import BACKEND, iter_games, moves_from_body, parse_comment  # noqa: E402

FULLMOVES = (10, 20, 30, 40, 50, 60)


def parse_tc(tc):
    m = re.match(r"(\d+)\+([\d.]+)", tc.strip())
    if not m:
        return None
    return int(m.group(1)) * 1000, float(m.group(2)) * 1000


def moves(body, start_side="w", start_fullmove=1):
    """Back-compat shim: [(ply, seconds, depth)] for a movetext body.

    Same return shape as the old function, but the counts are now real move
    tokens (pass start_side/start_fullmove from the game's [FEN]/[SetUp]).
    Prefer analyze_pgn.iter_games(), which does that for you.
    """
    out = []
    for mv in moves_from_body(body, start_side, start_fullmove):
        depth, t = parse_comment(mv.comment)
        if t is None:
            continue
        out.append((mv.ply, t, depth))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("--backend", choices=("auto", "builtin"), default="auto",
                    help="force the built-in scanner instead of python-chess (self-check)")
    args = ap.parse_args()

    if args.backend == "builtin":
        import analyze_pgn as _a

        if _a.HAVE_PYTHON_CHESS:
            _a.HAVE_PYTHON_CHESS = False
        backend = "built-in scanner (forced with --backend builtin)"
    else:
        backend = BACKEND

    times = defaultdict(list)
    depth_late = defaultdict(list)
    clocks = defaultdict(lambda: defaultdict(list))  # engine -> fullmove -> clock ms
    games = 0
    skipped_no_tc = 0
    zero_clock_moves = 0
    forfeit_games = 0

    for h, mvs in iter_games(args.pgn):
        games += 1
        tc = parse_tc(h.get("TimeControl", ""))
        if not tc:
            skipped_no_tc += 1
            continue
        base, inc = tc
        white, black = h.get("White", "W"), h.get("Black", "B")
        clock = {"w": float(base), "b": float(base)}
        hit_zero = False
        for mv in mvs:
            depth, t = parse_comment(mv.comment)
            if t is None:
                continue
            side = mv.side
            eng = white if side == "w" else black
            ms = t * 1000
            clock[side] = clock[side] - ms + inc
            if clock[side] <= 0.0:
                clock[side] = 0.0
                zero_clock_moves += 1
                hit_zero = True
            times[eng].append(ms)
            if mv.fullmove >= 30 and depth is not None:
                depth_late[eng].append(depth)
            if mv.fullmove in FULLMOVES:
                clocks[eng][mv.fullmove].append(clock[side] / 1000.0)
        if hit_zero:
            forfeit_games += 1

    print(f"=== {args.pgn} ===")
    print(f"parser: {backend}; games={games} replayed={games - skipped_no_tc} "
          f"skipped_no_timecontrol={skipped_no_tc} zero_clock_moves={zero_clock_moves} "
          f"games_hitting_zero={forfeit_games}")
    for eng in sorted(times):
        ts = sorted(times[eng])
        n = len(ts)
        p = lambda q: ts[min(n - 1, int(q * n))]
        print(f"{eng:22s} n={n} mean={statistics.mean(ts):6.0f}ms "
              f"p50={p(0.5):5.0f} p90={p(0.9):5.0f} p99={p(0.99):5.0f} max={ts[-1]:5.0f} "
              f"late_depth={statistics.mean(depth_late[eng]) if depth_late[eng] else 0:.2f}")
    print()
    print("median clock (s) left at fullmove ->")
    header = "  " + f"{'engine':22s}" + "".join(f"{fm:>8d}" for fm in FULLMOVES)
    print(header)
    for eng in sorted(clocks):
        row = "  " + f"{eng:22s}"
        for fm in FULLMOVES:
            vals = clocks[eng][fm]
            row += f"{statistics.median(vals):8.2f}" if vals else f"{'-':>8s}"
        print(row)


if __name__ == "__main__":
    main()
