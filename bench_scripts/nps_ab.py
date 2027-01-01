#!/usr/bin/env python3
"""Interleaved A/B NPS probe: alternates engines to cancel background load drift."""
from __future__ import annotations

import argparse
import statistics
import sys

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from nps_probe import run  # noqa: E402


def probe(exe, go_cmd, threads, hash_mb, pos):
    last, bm, dt = run(exe, 0, threads, hash_mb, pos, "", "", "", [], go_cmd=go_cmd)
    import re
    m = re.search(r" nodes (\d+)", last or "")
    nodes = int(m.group(1)) if m else 0
    m = re.search(r" time (\d+)", last or "")
    time_ms = int(m.group(1)) if m else 0
    m = re.search(r" nps (\d+)", last or "")
    nps = int(m.group(1)) if m else 0
    return nodes, time_ms, nps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--depth", type=int, default=0, help="depth to search to (0 = use --nodes)")
    ap.add_argument("--nodes", type=int, default=0, help="fixed node budget (better NPS test)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--fen", default="startpos")
    args = ap.parse_args()
    pos = args.fen if args.fen.startswith("startpos") or args.fen.startswith("fen") else f"fen {args.fen}"

    rows = {"a": [], "b": []}
    go_cmd = f"go nodes {args.nodes}" if args.nodes > 0 else f"go depth {args.depth}"
    print(f"A={args.a}\nB={args.b}\ngo='{go_cmd}' threads={args.threads} hash={args.hash} fen='{pos}'")
    for r in range(args.reps):
        for tag, exe in (("a", args.a), ("b", args.b)):
            nodes, t, nps = probe(exe, go_cmd, args.threads, args.hash, pos)
            rows[tag].append((nodes, t, nps))
            print(f"  rep{r} {tag} {exe.rsplit(chr(92),1)[-1]:24s} nodes={nodes:9d} time={t:6d}ms nps={nps:9d}")

    print()
    for tag in ("a", "b"):
        ts = [x[1] for x in rows[tag]]
        ns = [x[2] for x in rows[tag]]
        nd = [x[0] for x in rows[tag]]
        print(f"{tag}: median_time={statistics.median(ts):.0f}ms min_time={min(ts)}ms "
              f"median_nps={statistics.median(ns):.0f} nodes={statistics.median(nd):.0f}")


if __name__ == "__main__":
    main()
