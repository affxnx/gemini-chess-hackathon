#!/usr/bin/env python3
"""SPSA tuner driving fastchess matches between a tuned and a baseline build.

Both engines are the same binary; the tuned side gets `option.<name>=<value>`
for every parameter, the baseline keeps the compiled defaults. Each iteration
plays `--games` games (paired openings, colors swapped), converts the score to
a normalised objective, and applies the Spall SPSA update.

Usage:
  python spsa_tune.py --engine bench_logs/uci_v03d.exe --games 20 --iters 40 \
      --tc 5+0.05 --out bench_logs/spsa_v03d

Every iteration is appended to <out>.csv so the run is auditable/resumable.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import subprocess
import sys

FASTCHESS = r"C:\Users\Affan\Documents\Chess-And-System\ChessBench\fastchess.exe"
OPENINGS = r"C:\Users\Affan\Documents\Chess-And-System\ChessBench\openings.epd"
BENCH = r"C:\Users\Affan\Documents\Hackathon\bench_logs"

# name -> (init, min, max, step_scale)
# The scale is relative to the SPSA perturbation c_k (30 at k=1): a param with
# scale 1.0 is perturbed by +-30 on the first iteration.
PARAMS = {
    "TuneLmrQuiet": (0, -160, 256, 1.0),
    "TuneLmrNoisy": (0, -160, 256, 1.0),
    "TuneRfp": (75, 25, 160, 0.5),
    "TuneNmp": (3, 1, 6, 0.033),
    "TuneFut": (110, 30, 400, 1.0),
    "TuneFutDepth": (95, 20, 300, 0.7),
    "TuneSeeQuiet": (60, 20, 140, 0.5),
    "TuneAsp": (16, 8, 96, 0.5),
}


def readme_params() -> dict:
    return {k: v[0] for k, v in PARAMS.items()}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def run_match(engine: str, a_opts: dict, games: int, tc: str, threads: int, hash_mb: int,
              out_pgn: str, concurrency: int, base_opts: list[str] | None = None) -> float:
    """Returns the score of engine A (tuned) in points (win=1, draw=0.5)."""
    rounds = max(1, games // 2)
    ea = ["-engine", f"cmd={engine}", "name=tuned", f"option.Threads={threads}", f"option.Hash={hash_mb}"]
    for kv in (base_opts or []):
        ea += [f"option.{kv}"]
    for k, v in a_opts.items():
        ea += [f"option.{k}={int(round(v))}"]
    eb = ["-engine", f"cmd={engine}", "name=base", f"option.Threads={threads}", f"option.Hash={hash_mb}"]
    for kv in (base_opts or []):
        eb += [f"option.{kv}"]
    args = ea + eb + [
        "-each", f"tc={tc}",
        "-openings", f"file={OPENINGS}", "format=epd", "order=random",
        "-rounds", str(rounds), "-repeat", "-concurrency", str(concurrency),
        "-pgnout", f"file={out_pgn}", "-recover",
    ]
    r = subprocess.run([FASTCHESS] + args, capture_output=True, text=True, cwd=BENCH)
    txt = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"Results of tuned vs base.*?\n.*?Elo:\s*([-\d.]+)", txt, re.S)
    gm = re.search(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", txt)
    if not gm:
        print(txt[-2000:])
        raise RuntimeError("could not parse fastchess output")
    g, w, l, d = (int(x) for x in gm.groups())
    score = (w + 0.5 * d) / max(1, g)
    elo = m.group(1) if m else "?"
    print(f"    games={g} W={w} L={l} D={d} score={score:.3f} elo~{elo}", flush=True)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(BENCH, "spsa_run"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--base-opt", action="append", default=[],
                    help="extra option applied to BOTH engines, e.g. EvalFile=weights/nnue_big_deep.bin")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    theta = readme_params()
    best = dict(theta)

    names = list(PARAMS)
    A = 10.0
    a = 260.0
    c = 30.0
    alpha = 0.602
    gamma = 0.101

    out_csv = args.out + ".csv"
    new_file = not os.path.exists(out_csv)
    f = open(out_csv, "a", newline="")
    wcsv = csv.writer(f)
    if new_file:
        wcsv.writerow(["iter"] + names + ["score"])

    for k in range(1, args.iters + 1):
        ak = a / ((k + A) ** alpha)
        ck = c / (k ** gamma)
        delta = {n: rng.choice((-1, 1)) for n in names}

        # plus / minus perturbed points
        scores = []
        for sign in (1, -1):
            trial = {}
            for n in names:
                init, lo, hi, sc = PARAMS[n]
                trial[n] = clamp(theta[n] + sign * ck * sc * delta[n], lo, hi)
            pgn = f"{args.out}_iter{k}_{'p' if sign > 0 else 'm'}.pgn"
            print(f"  iter {k} {'+' if sign > 0 else '-'} {trial}", flush=True)
            s = run_match(args.engine, trial, args.games, args.tc, args.threads, args.hash, pgn,
                          args.concurrency, args.base_opt)
            scores.append(s)
            try:
                os.remove(pgn)
            except OSError:
                pass

        g = (scores[0] - scores[1])  # d(score)/d(theta) direction
        for n in names:
            init, lo, hi, sc = PARAMS[n]
            theta[n] = clamp(theta[n] + ak * sc * delta[n] * g, lo, hi)
        wcsv.writerow([k] + [round(theta[n], 2) for n in names] + [round(scores[0], 3), round(scores[1], 3)])
        f.flush()
        print(f"  iter {k} done -> theta {theta}", flush=True)

    print("FINAL", theta)
    with open(args.out + "_final.txt", "w") as fh:
        fh.write(repr(theta) + "\n")


if __name__ == "__main__":
    main()
