#!/usr/bin/env python3
"""Clock-pacing forensics: per-move time percentiles + simulated clock curve.

Replays each game with the PGN's TimeControl to show how much clock each engine
had left at each fullmove, so starvation windows are visible.
"""
from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict

COMMENT = re.compile(r"\{([^}]*)\}")


def games(path):
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    for block in re.split(r"\n\s*\n(?=\[Event )", text):
        if "[Event" not in block:
            continue
        headers = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.M))
        body = block.split("\n\n", 1)[1] if "\n\n" in block else ""
        yield headers, body


def moves(body):
    text = body.replace("\n", " ")
    out = []
    for m in COMMENT.finditer(text):
        seg = text[: m.start()]
        toks = [t for t in seg.split() if not t.endswith(".") and t not in ("1-0", "0-1", "1/2-1/2", "*")]
        ply = len(toks)
        parts = m.group(1).split()
        if len(parts) != 2:
            continue
        try:
            t = float(parts[1].rstrip("s"))
        except ValueError:
            continue
        d = None
        if "/" in parts[0]:
            try:
                d = int(parts[0].split("/")[1])
            except ValueError:
                d = None
        out.append((ply, t, d))
    return out


def parse_tc(tc):
    m = re.match(r"(\d+)\+([\d.]+)", tc.strip())
    if not m:
        return None
    return int(m.group(1)) * 1000, float(m.group(2)) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    args = ap.parse_args()

    times = defaultdict(list)
    depth_late = defaultdict(list)
    clocks = defaultdict(lambda: defaultdict(list))  # engine -> fullmove -> clock ms
    for h, body in games(args.pgn):
        tc = parse_tc(h.get("TimeControl", ""))
        if not tc:
            continue
        base, inc = tc
        white, black = h.get("White", "W"), h.get("Black", "B")
        clock = {"w": base, "b": base}
        for ply, t, d in moves(body):
            side = "w" if ply % 2 == 1 else "b"
            eng = white if side == "w" else black
            ms = t * 1000
            clock[side] = max(0.0, clock[side] - ms + inc)
            times[eng].append(ms)
            fm = (ply + 1) // 2 + 1
            if fm >= 30 and d is not None:
                depth_late[eng].append(d)
            if fm in (10, 20, 30, 40, 50, 60):
                clocks[eng][fm].append(clock[side] / 1000.0)

    for eng in sorted(times):
        ts = sorted(times[eng])
        n = len(ts)
        p = lambda q: ts[min(n - 1, int(q * n))]
        print(f"{eng:22s} n={n} mean={statistics.mean(ts):6.0f}ms "
              f"p50={p(0.5):5.0f} p90={p(0.9):5.0f} p99={p(0.99):5.0f} max={ts[-1]:5.0f} "
              f"late_depth={statistics.mean(depth_late[eng]) if depth_late[eng] else 0:.2f}")
    print()
    print("median clock (s) left at fullmove ->")
    header = "  " + f"{'engine':22s}" + "".join(f"{fm:>8d}" for fm in (10, 20, 30, 40, 50, 60))
    print(header)
    for eng in sorted(clocks):
        row = "  " + f"{eng:22s}"
        for fm in (10, 20, 30, 40, 50, 60):
            vals = clocks[eng][fm]
            row += f"{statistics.median(vals):8.2f}" if vals else f"{'-':>8s}"
        print(row)


if __name__ == "__main__":
    main()
