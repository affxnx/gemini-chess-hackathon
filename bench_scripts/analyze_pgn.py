#!/usr/bin/env python3
"""PGN forensic analyzer for fastchess output.

Parses `{+0.20/17 0.351s}` style eval/depth/time comments and reports per-engine
averages, plus a split at a chosen fullmove boundary to catch clock starvation.

Usage: python analyze_pgn.py <pgn> [--split 30] [--by-engine]
"""
from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict

MOVE_RE = re.compile(r"\{([^}]*)\}")
COMMENT_RE = re.compile(
    r"^\s*(?P<score>[+-]?(?:M\d+|\d+\.\d+|-?\d+))?/?(?P<depth>\d+)?\s*(?P<time>\d+(?:\.\d+)?)s\s*$"
)


def parse_games(path: str):
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    blocks = re.split(r"\n\s*\n(?=\[Event )", text)
    for block in blocks:
        if "[Event" not in block:
            continue
        headers = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.M))
        body = block.split("\n\n", 1)[1] if "\n\n" in block else ""
        yield headers, body


def parse_moves(body: str):
    """Yield (ply_index_1based, side, comment) for each move comment."""
    # Collapse newlines; walk move tokens and attach the following brace comment.
    text = body.replace("\n", " ")
    ply = 0
    out = []
    for m in re.finditer(r"\{([^}]*)\}", text):
        segment = text[: m.start()]
        # Count completed move tokens before this comment.
        tokens = [
            t for t in segment.split()
            if not t.endswith(".") and t not in ("1-0", "0-1", "1/2-1/2", "*")
        ]
        ply = len(tokens)
        out.append((ply, "w" if ply % 2 == 1 else "b", m.group(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("--split", type=int, default=30, help="fullmove boundary for early/late split")
    args = ap.parse_args()

    stats = defaultdict(lambda: defaultdict(list))
    results = defaultdict(lambda: [0, 0, 0])  # W L D per engine

    for headers, body in parse_games(args.pgn):
        white = headers.get("White", "W")
        black = headers.get("Black", "B")
        res = headers.get("Result", "*")
        if res == "1-0":
            results[white][0] += 1
            results[black][1] += 1
        elif res == "0-1":
            results[black][0] += 1
            results[white][1] += 1
        elif res == "1/2-1/2":
            results[white][2] += 1
            results[black][2] += 1

        for ply, side, comment in parse_moves(body):
            engine = white if side == "w" else black
            c = comment.strip()
            # format: "-0.03/19 0.670s" or "0.00/18 0.480s"
            parts = c.split()
            if len(parts) != 2:
                continue
            sd, tm = parts
            try:
                t = float(tm.rstrip("s"))
            except ValueError:
                continue
            depth = None
            if "/" in sd:
                ds = sd.split("/", 1)[1]
                try:
                    depth = int(ds)
                except ValueError:
                    depth = None
            if depth is None:
                continue
            fullmove = (ply + 1) // 2 + 1
            stats[engine]["t"].append(t)
            stats[engine]["d"].append(depth)
            if fullmove >= args.split:
                stats[engine]["t_late"].append(t)
                stats[engine]["d_late"].append(depth)
            else:
                stats[engine]["t_early"].append(t)
                stats[engine]["d_early"].append(depth)
            if ply <= 2 * args.split:
                pass

    print(f"=== {args.pgn} ===")
    for eng in sorted(results):
        w, l, d = results[eng]
        print(f"  {eng:24s} +{w} -{l} ={d}   ({w + l + d} games)")
    print()
    print(f"{'engine':24s} {'n':>6s} {'avg_t':>8s} {'max_t':>8s} {'avg_d':>7s} "
          f"| {'early_d':>7s} {'late_d':>7s} {'late_t':>8s}")
    for eng in sorted(stats):
        s = stats[eng]
        if not s["t"]:
            continue
        print(
            f"{eng:24s} {len(s['t']):6d} {statistics.mean(s['t']):8.3f} {max(s['t']):8.2f} "
            f"{statistics.mean(s['d']):7.2f} | "
            f"{statistics.mean(s['d_early']) if s['d_early'] else 0:7.2f} "
            f"{statistics.mean(s['d_late']) if s['d_late'] else 0:7.2f} "
            f"{statistics.mean(s['t_late']) if s['t_late'] else 0:8.3f}"
        )


if __name__ == "__main__":
    main()
