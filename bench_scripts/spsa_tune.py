#!/usr/bin/env python3
"""SPSA tuner driving fastchess matches between a tuned and a baseline build.

Both engines are the same binary; the tuned side gets `option.<name>=<value>`
for every parameter, the baseline keeps the compiled defaults. Each iteration
plays `--games` games (paired openings, colors swapped), converts the score to
a normalised objective, and applies the Spall SPSA update.

Usage:
  python spsa_tune.py --engine bench_logs/uci_v03d.exe --games 20 --iters 40 \
      --tc 5+0.05 --out bench_logs/spsa_v03d

Every iteration is appended to <out>.csv so the run is auditable.

AUDIT 2027-01-01 (docs/research/bench-infra-audit.md)
====================================================
D1 - the score came from the WRONG summary line.  fastchess prints a rating
     block every 20 games and again at the end of the match;
     bench_logs/scale250_margins.log has three:
       20 games  2W/ 6L/12D  Elo -70.44
       40 games  4W/11L/25D  Elo -61.43
       60 games  9W/14L/37D  Elo -29.02 +/- 51.71   <- the match
     The old code did `re.search()` for the Elo line and `re.search()` for
     `Games: N, ...`, both of which match the FIRST block.  Every "20-game"
     SPSA evaluation was really a 20-game partial of a 40-game match, and no
     check compared the reported game count with the requested one, so a run
     killed at game 25 returned a confident score for 20 games.
     Fix: summary_blocks() walks EVERY `Results of X vs Y` block, takes the
     LAST one, and validate_match_output() rejects the run unless
       - the fastchess exit code is 0,
       - "Finished match" and "Total Time:" are in the output,
       - the final block's Games == the requested count (rounds * 2),
       - Wins + Losses + Draws == Games,
       - no player report shows Crashed > 0,
       - the PGN on disk holds exactly that many games.
     There is no partial-number path left: run_match raises instead.

D2 - the +delta and -delta points did not see the same openings.
     `-openings order=random` is seeded from the clock unless `-srand SEED` is
     passed, so the two evaluations of an iteration used two different opening
     sets with different colour schedules.  The measured score difference was
     therefore opening variance plus noise, with the (tiny) perturbation buried
     inside it.  Fix: iteration k runs both signs with `-srand (seed + k)` and
     `-repeat`, i.e. identical openings, colours swapped within each opening;
     a fresh seed per iteration keeps the estimate from being tied to one
     opening set.  `-pgnout ... append=false` is passed as well: fastchess
     APPENDS to -pgnout by default, and bench_logs/spsa_v2_iter4_p.pgn is
     evidence (13 games, only 7 distinct openings, 13 different start times:
     two runs accumulated in one file), which also broke any PGN game count.

D3 - the gain `a` was a fudge for a missing normalisation.  The update was
     theta += a_k * sc * delta * (s_plus - s_minus): the SPSA gradient was
     never divided by 2*c_k.  That missing factor (2*30 = 60) is why `a` had to
     be raised to 260 for anything to move - the parameter was being driven by
     something that was not a gradient.  Fix: g = (s_plus - s_minus) / (2*c_k)
     (Spall's directional derivative along delta), A_GAIN below is stated from
     a design target, and each per-iteration step is capped at
     MAX_STEP_FRAC * c_k * sc so one noisy evaluation cannot fling a search
     margin across its range.
     What the shipped runs actually did (bench_logs/spsa_v1.csv, spsa_v2.csv):
     iter 1 moved TuneLmrQuiet to -0.71 and, in v2, to +4.6 then back to +0.23
     on iter 2 - steps of ~1-5 units taken from a 20-game score difference
     whose 1-sigma noise is sqrt(2*0.25/20) = 0.158.  No gain schedule can fix
     that: with 20 games the difference is ~90% noise, so the loop is a random
     walk around the starting point.  The script now warns when --games < 100.
     Real tune: --games >= 200 per evaluation (or --concurrency with a quiet
     machine) and fewer iterations.

D4 - integer rounding could collapse the probe.  Engine options are integers
     (run_match sends `int(round(v))`), so a small perturbation could round the
     +delta and -delta points onto the SAME integer - two identical matches
     whose score difference says nothing about the parameter.  integer_trials()
     now rounds both points and, when they collide, pushes them one unit apart
     (inside [lo, hi]); if a parameter's probe is clipped by its bounds the
     effective perturbation is printed, because that makes the estimate
     asymmetric.

D5 - the loop trusted a failed match.  subprocess.run's returncode was
     ignored, the fastchess output was thrown away, and a crashed or
     truncated match silently contributed whatever games had finished.  The
     output is now saved next to the PGN (`<out>_iterN_p.log`), a non-zero
     exit code raises, and the summary block is checked against the requested
     game count and the PGN as described in D1.

D6 - an out-of-range option is dropped SILENTLY by fastchess.  Evidence:
     bench_logs/scale250_margin4.log has `Warning; Invalid value for option
     TuneRfp; 19` and keeps playing game 21 of 60 - the engine declares
     TuneRfp min 20 (crates/uci/src/main.rs:550), so the "tuned" side was the
     compiled default and the match measured engine-vs-engine.  That log also
     stops at game 23 of 60 with only one 20-game block (the validator now
     rejects it).  Fix: validate_match_output() rejects any fastchess output
     containing `Invalid value for option`, and check_engine_limits() fails at
     startup if a PARAMS box leaves the range the engine declares.
     Also verified: PARAMS' init values equal TuneParams::default()
     (crates/engine/src/search.rs:67-81: lmr 0/0, rfp 75, nmp 3, fut 110,
     fut_depth 95, see_quiet 60, asp 16), so the theta=init point is the
     baseline's own settings and the +delta/-delta pair is centred on it.

Known, not fixed here: `--out` appending to an existing CSV restarts at k=1
with theta reset to the initial values (the docstring's "resumable" is not
implemented - duplicate `iter` rows are appended).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import subprocess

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

ENGINE_A = "tuned"
ENGINE_B = "base"

# Ranges the engine DECLARES in `uci` (crates/uci/src/main.rs:548-557).  A value
# outside one of these is warned about by fastchess ("Invalid value for option
# X; V") and NOT applied, so the tuned side silently becomes the baseline.
ENGINE_LIMITS = {
    "TuneLmrQuiet": (-1024, 1024),
    "TuneLmrNoisy": (-1024, 1024),
    "TuneRfp": (20, 200),
    "TuneNmp": (0, 8),
    "TuneFut": (0, 400),
    "TuneFutDepth": (0, 300),
    "TuneSeeQuiet": (0, 200),
    "TuneSeeNoisy": (0, 80),
    "TuneLmrScale": (512, 1536),
    "TuneAsp": (4, 200),
}

# --- SPSA constants -------------------------------------------------------
C_PERTURB = 30.0  # perturbation radius c at k=1, in parameter units for scale 1.0
ALPHA = 0.602
GAMMA = 0.101
A_DAMP = 10.0  # the "A" of a_k = a / (k + A)^alpha
# A_GAIN is the "a" of a_k = a / (k + A)^alpha, in theta-units per unit of the
# NORMALISED directional derivative g = (s_plus - s_minus) / (2*c_k).
# Derivation (measured, see docs/research/bench-infra-audit.md):
#   a_1 = A_GAIN / (1 + A_DAMP)^0.602 = 6000 / 4.236 = 1416.6, c_1 = 30.
#   A +10 Elo effect at 200 games is a score difference of ~0.05
#   -> g = 0.05/60 = 8.3e-4 -> step(sc=1) = 1416.6 * 8.3e-4 = 1.18 units.
#   The noise-typical difference at 20 games is 0.13 (1 sigma 0.158)
#   -> step(sc=1) = 3.07 units, i.e. noise, which is why --games < 100 warns.
#   Decay: k=10 -> 1.04 / 2.70 units, k=40 -> 0.69 / 1.79 units.
#   (Old unnormalised code at a=260: a_k(1)=61.4 and step = a_k*ds = 3.07 at
#   ds=0.05 and 7.98 at ds=0.13 - the same physical update needed a=15600 once
#   the 1/(2 c_k) is put back.  That 60x factor is the whole story of "a=260".)
A_GAIN = 6000.0
# A single iteration may not move a parameter further than this fraction of
# its own perturbation radius: |d_theta| <= MAX_STEP_FRAC * c_k * sc.
MAX_STEP_FRAC = 0.5

FINISHED_RE = re.compile(r"^Finished match\s*$", re.M)
TOTAL_TIME_RE = re.compile(r"^Total Time:", re.M)
SUMMARY_HEADER_RE = re.compile(
    r"^Results of (?P<a>.+?) vs (?P<b>.+?) \((?P<rest>[^)]*)\):\s*$", re.M
)
GAMES_RE = re.compile(
    r"^Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+), Points: ([\d.]+) \(([\d.]+) %\)",
    re.M,
)
ELO_RE = re.compile(r"^Elo: ([-+]?\d+(?:\.\d+)?) \+/- ([\d.]+)", re.M)
CRASHED_RE = re.compile(r"^\s+Crashed: (\d+)\s*$", re.M)
INVALID_OPTION_RE = re.compile(r"Invalid value for option (\S+?); (\S+)")


def readme_params() -> dict:
    return {k: v[0] for k, v in PARAMS.items()}


def check_engine_limits() -> None:
    """Fail if any PARAMS box leaves the range the engine declares in `uci`.

    Out-of-range values are not an error to fastchess: it prints
    `Warning; Invalid value for option X; V` and plays on with the default,
    which turns the probe into engine-vs-engine.  Byte-for-byte a defect, so
    it is checked before the first game instead of after the fact.
    """
    bad = []
    for name, (init, lo, hi, sc) in PARAMS.items():
        if name not in ENGINE_LIMITS:
            bad.append(f"{name}: no such UCI option declared by the engine")
            continue
        elo, ehi = ENGINE_LIMITS[name]
        if lo < elo or hi > ehi:
            bad.append(f"{name}: tuner box [{lo}, {hi}] exceeds engine range [{elo}, {ehi}]")
    if bad:
        raise SystemExit("PARAMS out of the engine's declared ranges:\n  " + "\n  ".join(bad))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# --- fastchess output parsing / validation --------------------------------

def summary_blocks(text: str) -> list:
    """Every `Results of A vs B (...)` rating block, in the order printed.

    fastchess reprints the rating block at every rating interval
    (-ratinginterval default 10 rounds = 20 games here) and once more when the
    match ends, so the match result is the LAST block.  A block runs from its
    `Results of` header to the closing `---------` ruler.
    """
    blocks = []
    for m in SUMMARY_HEADER_RE.finditer(text):
        lines = []
        rest = text[m.end():].splitlines()[1:]  # line 0 is the tail of the header line
        for line in rest:
            if line.startswith("---"):
                break
            if not line.strip():
                if lines:
                    break
                continue
            lines.append(line)
        body = "\n".join(lines)
        gm = GAMES_RE.search(body)
        if not gm:
            continue
        em = ELO_RE.search(body)
        blocks.append(
            {
                "a": m.group("a"),
                "b": m.group("b"),
                "games": int(gm.group(1)),
                "wins": int(gm.group(2)),  # wins of `a`
                "losses": int(gm.group(3)),  # losses of `a`
                "draws": int(gm.group(4)),
                "points": float(gm.group(5)),
                "points_pct": float(gm.group(6)),
                "elo": float(em.group(1)) if em else None,
                "elo_err": float(em.group(2)) if em else None,
            }
        )
    return blocks


def parse_fastchess_output(text: str) -> dict:
    """The FINAL rating block of a fastchess run (never an intermediate one)."""
    blocks = summary_blocks(text)
    if not blocks:
        raise ValueError(
            "no fastchess summary block ('Results of X vs Y (...)') in the output - "
            "wrong -output format, or fastchess never finished a game"
        )
    return blocks[-1]


def score_for_engine(summary: dict, engine: str, opponent: str) -> float:
    """Score of `engine` in points per game from a final summary block."""
    if summary["games"] <= 0:
        raise ValueError("summary block reports zero games")
    if summary["a"] == engine and summary["b"] == opponent:
        wins, losses = summary["wins"], summary["losses"]
    elif summary["a"] == opponent and summary["b"] == engine:
        wins, losses = summary["losses"], summary["wins"]
    else:
        raise ValueError(
            f"summary block is for {summary['a']!r} vs {summary['b']!r}, "
            f"expected {engine!r} vs {opponent!r}"
        )
    return (wins + 0.5 * summary["draws"]) / summary["games"]


def validate_match_output(text: str, expected_games: int, engine: str, opponent: str,
                          returncode: int | None = None) -> dict:
    """Raise unless the run finished cleanly and reports exactly `expected_games`.

    Returns the final summary block.  Every failure mode that used to yield a
    plausible-looking partial score raises here instead.
    """
    if returncode is not None and returncode != 0:
        raise RuntimeError(f"fastchess exited with code {returncode}")
    if not FINISHED_RE.search(text):
        raise RuntimeError("fastchess output has no 'Finished match' line - match did not complete")
    if not TOTAL_TIME_RE.search(text):
        raise RuntimeError("fastchess output has no 'Total Time:' line - match did not complete")
    s = parse_fastchess_output(text)
    if s["games"] != expected_games:
        raise RuntimeError(
            f"final summary reports {s['games']} games, expected {expected_games} "
            f"(intermediate summary? truncated run? stale log?)"
        )
    if s["wins"] + s["losses"] + s["draws"] != s["games"]:
        raise RuntimeError(
            f"summary is self-inconsistent: W+L+D = "
            f"{s['wins'] + s['losses'] + s['draws']} but Games = {s['games']}"
        )
    crashed = sum(int(x) for x in CRASHED_RE.findall(text))
    if crashed:
        raise RuntimeError(f"fastchess reports {crashed} crashed engine(s) - the match is not a valid probe")
    dropped = INVALID_OPTION_RE.findall(text)
    if dropped:
        pairs = ", ".join(f"{k}={v}" for k, v in sorted(set(dropped)))
        raise RuntimeError(
            f"fastchess refused option value(s) [{pairs}] as out of the engine's declared "
            f"range and played on with the default - the probe was not applied"
        )
    # raises if the block names a different pairing
    score_for_engine(s, engine, opponent)
    if not 0.0 <= score_for_engine(s, engine, opponent) <= 1.0:
        raise RuntimeError("computed score is outside [0, 1]")
    return s


def count_pgn_games(path: str):
    """Number of games in a PGN file (counts `[Event ...]` headers), None if absent."""
    if not os.path.isfile(path):
        return None
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("[Event "):
                n += 1
    return n


# --- SPSA probe / update --------------------------------------------------

def integer_trials(theta: dict, delta: dict, ck: float) -> tuple:
    """Integer +delta and -delta probe points, guaranteed to differ per parameter.

    Engine options are integers, so both points are rounded before they are
    sent.  If a parameter's two points would round to the same integer the
    "pair" is two identical matches, so the minus point is pushed one unit away
    (inside [lo, hi]).  Parameters whose probe was clipped by a bound are
    printed, because the pair is then asymmetric.
    """
    plus, minus = {}, {}
    for n, (init, lo, hi, sc) in PARAMS.items():
        p = clamp(theta[n] + ck * sc * delta[n], lo, hi)
        m = clamp(theta[n] - ck * sc * delta[n], lo, hi)
        pi, mi = int(round(p)), int(round(m))
        if pi == mi:
            pi, mi = int(round(p + 0.5 * delta[n])), int(round(m - 0.5 * delta[n]))
        if pi == mi:
            if pi + 1 <= hi:
                pi += 1
            elif mi - 1 >= lo:
                mi -= 1
        if pi == mi:
            raise RuntimeError(f"cannot build a nonzero integer probe for {n} at theta={theta[n]}")
        intended = ck * sc
        if abs(pi - theta[n]) < intended - 1.0 or abs(mi - theta[n]) < intended - 1.0:
            print(
                f"    note: {n} probe clipped by bounds [{lo}, {hi}]: "
                f"+{pi - theta[n]:+.1f} / {mi - theta[n]:+.1f} (intended +/-{intended:.1f})",
                flush=True,
            )
        plus[n] = pi
        minus[n] = mi
    return plus, minus


def run_match(engine: str, a_opts: dict, games: int, tc: str, threads: int, hash_mb: int,
              out_pgn: str, concurrency: int, base_opts: list[str] | None = None,
              srand: int | None = None) -> float:
    """Score of the tuned engine A in points per game (win=1, draw=0.5).

    Raises on any incomplete or inconsistent match; never returns a partial
    score.  `srand` seeds the opening draw (`-srand`), so two runs given the
    same value see the same openings.
    """
    if games <= 0 or games % 2 != 0:
        raise ValueError(f"games must be a positive even number (fastchess plays pairs, -repeat), got {games}")
    rounds = games // 2
    ea = ["-engine", f"cmd={engine}", f"name={ENGINE_A}", f"option.Threads={threads}", f"option.Hash={hash_mb}"]
    for kv in (base_opts or []):
        ea += [f"option.{kv}"]
    for k, v in a_opts.items():
        ea += [f"option.{k}={int(v)}"]  # integer_trials already rounded
    eb = ["-engine", f"cmd={engine}", f"name={ENGINE_B}", f"option.Threads={threads}", f"option.Hash={hash_mb}"]
    for kv in (base_opts or []):
        eb += [f"option.{kv}"]
    args = ea + eb + [
        "-each", f"tc={tc}",
        "-openings", f"file={OPENINGS}", "format=epd", "order=random",
        "-rounds", str(rounds), "-repeat", "-concurrency", str(concurrency),
        "-pgnout", f"file={out_pgn}", "append=false", "-recover",
    ]
    if srand is not None:
        args += ["-srand", str(srand)]

    # A stale PGN must not be mistaken for this run's output.
    try:
        os.remove(out_pgn)
    except OSError:
        pass

    proc = subprocess.run([FASTCHESS] + args, capture_output=True, cwd=BENCH)
    txt = (proc.stdout or b"").decode("utf-8", errors="replace") + \
          (proc.stderr or b"").decode("utf-8", errors="replace")
    log_path = os.path.splitext(out_pgn)[0] + ".log"
    try:
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(txt)
    except OSError:
        pass

    try:
        s = validate_match_output(txt, games, ENGINE_A, ENGINE_B, returncode=proc.returncode)
    except Exception as exc:
        raise RuntimeError(
            f"fastchess match failed validation ({exc}); raw output tail:\n{txt[-2000:]}\n"
            f"(full output: {log_path})"
        ) from exc

    n_pgn = count_pgn_games(out_pgn)
    if n_pgn is None:
        raise RuntimeError(f"fastchess wrote no PGN at {out_pgn} (output: {log_path})")
    if n_pgn != games:
        raise RuntimeError(
            f"PGN {out_pgn} holds {n_pgn} games but the match reported {games} "
            f"(output: {log_path})"
        )

    score = score_for_engine(s, ENGINE_A, ENGINE_B)
    elo = f"{s['elo']:+.2f} +/- {s['elo_err']:.2f}" if s["elo"] is not None else "n/a"
    print(
        f"    games={s['games']} W={s['wins']} L={s['losses']} D={s['draws']} "
        f"score={score:.3f} elo={elo} "
        f"(blocks={len(summary_blocks(txt))})",
        flush=True,
    )
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--games", type=int, default=20, help="games per evaluation (even; 2 x openings)")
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

    if args.games % 2 != 0 or args.games <= 0:
        raise SystemExit(f"--games must be a positive even number, got {args.games}")
    check_engine_limits()
    if args.games < 100:
        print(
            f"WARNING: {args.games} games per evaluation. The score difference has 1-sigma noise "
            f"{math.sqrt(2 * 0.25 / args.games):.3f} (assuming p=0.5), so the SPSA direction is "
            "dominated by noise and the parameters will random-walk. Use --games >= 200.",
            flush=True,
        )

    rng = random.Random(args.seed)
    theta = readme_params()

    names = list(PARAMS)
    out_csv = args.out + ".csv"
    new_file = not os.path.exists(out_csv)
    f = open(out_csv, "a", newline="")
    wcsv = csv.writer(f)
    if new_file:
        wcsv.writerow(["iter"] + names + ["score"])

    for k in range(1, args.iters + 1):
        ak = A_GAIN / ((k + A_DAMP) ** ALPHA)
        ck = C_PERTURB / (k ** GAMMA)
        delta = {n: rng.choice((-1, 1)) for n in names}
        plus_pt, minus_pt = integer_trials(theta, delta, ck)

        # plus / minus perturbed points, same openings (same -srand) and colours
        scores = []
        for sign, trial in ((1, plus_pt), (-1, minus_pt)):
            pgn = f"{args.out}_iter{k}_{'p' if sign > 0 else 'm'}.pgn"
            print(f"  iter {k} {'+' if sign > 0 else '-'} {trial}", flush=True)
            s = run_match(args.engine, trial, args.games, args.tc, args.threads, args.hash, pgn,
                          args.concurrency, args.base_opt, srand=args.seed + k)
            scores.append(s)
            try:
                os.remove(pgn)
            except OSError:
                pass

        g = (scores[0] - scores[1]) / (2.0 * ck)  # normalised directional derivative
        for n in names:
            init, lo, hi, sc = PARAMS[n]
            step = ak * sc * delta[n] * g
            lim = MAX_STEP_FRAC * ck * sc
            step = clamp(step, -lim, lim)
            theta[n] = clamp(theta[n] + step, lo, hi)
        wcsv.writerow([k] + [round(theta[n], 2) for n in names] + [round(scores[0], 3), round(scores[1], 3)])
        f.flush()
        print(f"  iter {k} done -> a_k={ak:.1f} c_k={ck:.1f} g={g:+.5f} theta {theta}", flush=True)

    print("FINAL", theta)
    with open(args.out + "_final.txt", "w") as fh:
        fh.write(repr(theta) + "\n")


if __name__ == "__main__":
    main()
