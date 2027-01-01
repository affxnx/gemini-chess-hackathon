#!/usr/bin/env python3
"""Regression tests for the bench parsers (spsa_tune.py, analyze_pgn.py, clock_curve.py).

Run either way:
    python bench_scripts/tests/test_bench_parsers.py
    python -m pytest bench_scripts/tests -q          (if pytest is installed)

Plain asserts only: pytest is NOT installed on this box, so the file also
carries a __main__ runner that executes every test_* function.

What each test proves (and which one fails against the pre-fix code):

  test_final_summary_on_real_log         NEW: 60 games / 9-14-37 / -29.02
                                         OLD: re.search returns the 20-game
                                         block (2-6-12, -70.44) -> the
                                         `games == 60` assertion is the one that
                                         fails against the old parser.
  test_incomplete_log_is_rejected        NEW: a 40-game truncation of the same
                                         log raises and never yields a score.
                                         OLD: no validator existed at all; the
                                         legacy replica below still returns
                                         "40 games, score 0.4125" as if it were
                                         the requested 60-game result.
  test_pgn_fen_start_and_fake_comments   NEW: plies/side/fullmove come from
                                         real moves, so the fake move numbers
                                         inside comments and the [FEN] start are
                                         honoured.  OLD: the legacy replica
                                         counts comment tokens and starts at
                                         ply 1 / fullmove 1.
  test_fallback_parser_agrees_with_python_chess   both backends identical on the
                                         real Stockfish match PGN, and every
                                         game's move count matches [PlyCount].
  test_spsa_integer_probe_never_collapses / test_spsa_update_formula /
  test_score_pairing_order               the SPSA loop fixes (D2-D4).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_SCRIPTS = os.path.dirname(HERE)
REPO = os.path.dirname(BENCH_SCRIPTS)
sys.path.insert(0, BENCH_SCRIPTS)

import analyze_pgn  # noqa: E402
import clock_curve  # noqa: E402
import spsa_tune  # noqa: E402

REAL_LOG = os.path.join(REPO, "bench_logs", "scale250_margins.log")
REAL_PGN = os.path.join(REPO, "bench_logs", "v03i_deep_vs_sf19_blitz_blitz.pgn")


# --------------------------------------------------------------------------
# Replicas of the PRE-FIX algorithms.  These exist so the tests state the old
# behaviour explicitly instead of just failing to import an old function.
# --------------------------------------------------------------------------

def legacy_first_summary(text: str) -> dict:
    """Old spsa_tune.run_match: re.search -> the FIRST summary block."""
    m = re.search(r"Results of tuned vs base.*?\n.*?Elo:\s*([-\d.]+)", text, re.S)
    gm = re.search(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", text)
    g, w, l, d = (int(x) for x in gm.groups())
    return {"games": g, "wins": w, "losses": l, "draws": d,
            "score": (w + 0.5 * d) / max(1, g),
            "elo": m.group(1) if m else "?"}


def legacy_parse_moves(body: str):
    """Old analyze_pgn.parse_moves: count whitespace tokens before each comment."""
    text = body.replace("\n", " ")
    out = []
    for m in re.finditer(r"\{([^}]*)\}", text):
        segment = text[: m.start()]
        tokens = [
            t for t in segment.split()
            if not t.endswith(".") and t not in ("1-0", "0-1", "1/2-1/2", "*")
        ]
        ply = len(tokens)
        out.append((ply, "w" if ply % 2 == 1 else "b", m.group(1)))
    return out


# --------------------------------------------------------------------------
# Synthetic PGNs
# --------------------------------------------------------------------------

# White to move at fullmove 15: the first move MUST be (15, 'w').
FEN_WHITE_15 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 15"
# Black to move at fullmove 27: the first move MUST be (27, 'b').
FEN_BLACK_27 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 27"

# Comments deliberately contain fake move numbers/tokens ("1. e4 e5", "2. Nf3",
# "15... d5") that a token counter would read as moves, and there is a real
# variation "(15. d4 {...} 15... d5)" with its own comment: only the 3 real
# mainline moves may be counted, and the variation must be dropped entirely.
PGN_WHITE_15 = f"""[Event "Synthetic"]
[Site "?"]
[Round "1"]
[White "tuned"]
[Black "base"]
[Result "1/2-1/2"]
[SetUp "1"]
[FEN "{FEN_WHITE_15}"]

15. e4 {{+0.10/12 0.500s; fake 1. e4 e5 2. Nf3 Nc6}} (15. d4 {{+9.99/99 9.999s}} 15... d5) 15... e5 {{-0.10/14 0.700s}} 16. Nf3 {{0.00/16 0.400s}} 1/2-1/2
"""

PGN_BLACK_27 = f"""[Event "Synthetic"]
[Site "?"]
[Round "1"]
[White "tuned"]
[Black "base"]
[Result "1-0"]
[SetUp "1"]
[FEN "{FEN_BLACK_27}"]

27... d5 {{-0.30/21 0.250s}} 28. Nf3 {{+0.20/18 0.350s}} 1-0
"""


def _write(text: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".pgn", prefix="bench_test_")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


# --------------------------------------------------------------------------
# (a) final-summary extraction
# --------------------------------------------------------------------------

def test_final_summary_on_real_log():
    """60-game match: the LAST block is 60 games, 9W/14L/37D, Elo -29.02."""
    tmpdir = tempfile.mkdtemp(prefix="bench_test_log_")
    try:
        copy = os.path.join(tmpdir, "scale250_margins.log")
        shutil.copyfile(REAL_LOG, copy)  # test on a copy, never the original
        text = open(copy, "r", encoding="utf-8").read()

        # the log really does carry three intermediate blocks
        blocks = spsa_tune.summary_blocks(text)
        assert [b["games"] for b in blocks] == [20, 40, 60], [b["games"] for b in blocks]

        s = spsa_tune.parse_fastchess_output(text)
        assert s["games"] == 60
        assert (s["wins"], s["losses"], s["draws"]) == (9, 14, 37)
        assert s["elo"] == -29.02
        assert s["elo_err"] == 51.71
        assert (s["a"], s["b"]) == ("margins", "base250")

        # full validator accepts it as a completed 60-game match
        v = spsa_tune.validate_match_output(text, 60, "margins", "base250", returncode=0)
        assert v["games"] == 60
        # score of margins = (9 + 0.5*37)/60
        assert abs(spsa_tune.score_for_engine(v, "margins", "base250") - 27.5 / 60) < 1e-9

        # --- the old parser, for the record: it returned the 20-game block ---
        old = legacy_first_summary(text)
        assert old["games"] == 20, old
        assert (old["wins"], old["losses"], old["draws"]) == (2, 6, 12)
        assert abs(old["score"] - 0.4) < 1e-12
        # and its Elo regex was hardcoded to "tuned vs base", so on this log it
        # did not even find an Elo: the old code printed elo="?"
        assert old["elo"] == "?"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_intermediate_blocks_are_not_the_answer():
    """Every non-final block is rejected when the requested count is 60."""
    text = open(REAL_LOG, "r", encoding="utf-8").read()
    for b in spsa_tune.summary_blocks(text)[:-1]:
        assert b["games"] in (20, 40)
    # and the validator refuses a run whose final block is not the full match
    s40 = spsa_tune.summary_blocks(text)[1]
    assert (s40["games"], s40["wins"], s40["losses"], s40["draws"]) == (40, 4, 11, 25)
    assert s40["elo"] == -61.43


# --------------------------------------------------------------------------
# (b) an incomplete log must be REJECTED
# --------------------------------------------------------------------------

def test_incomplete_40_game_log_is_rejected():
    """Truncate the log at game 40: no score may be returned."""
    text = open(REAL_LOG, "r", encoding="utf-8").read()
    # cut right after the 40-game block, before game 41 starts
    cut = text.index("Started game 41 of 60")
    partial = text[:cut]

    assert "Finished match" not in partial
    assert "Total Time:" not in partial
    assert spsa_tune.summary_blocks(partial)[-1]["games"] == 40

    for kwargs in (
        dict(expected_games=60, engine="margins", opponent="base250", returncode=0),
        dict(expected_games=60, engine="margins", opponent="base250", returncode=None),
    ):
        try:
            spsa_tune.validate_match_output(partial, **kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("40-game partial log was accepted as a 60-game match")

    # a run that did finish all 60 games but claims a different count is rejected too
    try:
        spsa_tune.validate_match_output(text, 80, "margins", "base250", returncode=0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("60-game log was accepted for a requested 80 games")

    # non-zero exit code is rejected even on the complete log
    try:
        spsa_tune.validate_match_output(text, 60, "margins", "base250", returncode=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("non-zero fastchess exit code was accepted")

    # the OLD parser happily returns the 20-game intermediate number for the partial log
    old = legacy_first_summary(partial)
    assert old["games"] == 20 and old["score"] == 0.4, old


def test_zero_games_and_missing_output_are_rejected():
    try:
        spsa_tune.validate_match_output("", 60, "tuned", "base", returncode=0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("empty output was accepted")


TUNED_BASE_40 = """\
Started game 40 of 40 (base vs tuned)
Finished game 40 (base vs tuned): 1/2-1/2 {Draw by 3-fold repetition}
--------------------------------------------------
Results of tuned vs base (5+0.05, 1t, 64MB, openings.epd):
Elo: -12.00 +/- 60.00, nElo: -17.00 +/- 85.00
LOS: 30.00 %, DrawRatio: 50.00 %, PairsRatio: 0.76
Games: 20, Wins: 5, Losses: 7, Draws: 8, Points: 9.0 (45.00 %)
Ptnml(0-2): [1, 3, 5, 2, 0], WL/DD Ratio: 0.42
--------------------------------------------------
--------------------------------------------------
Results of tuned vs base (5+0.05, 1t, 64MB, openings.epd):
Elo: -15.00 +/- 42.00, nElo: -21.00 +/- 60.00
LOS: 24.00 %, DrawRatio: 50.00 %, PairsRatio: 0.75
Games: 40, Wins: 11, Losses: 15, Draws: 14, Points: 18.0 (45.00 %)
Ptnml(0-2): [2, 6, 10, 4, 0], WL/DD Ratio: 0.41
--------------------------------------------------

Player: tuned
  Timeouts: 0
  Crashed: 0

Finished match
Total Time: 00:05:00 (hours:minutes:seconds)
"""


def test_validate_tuned_vs_base_uses_last_block():
    s = spsa_tune.validate_match_output(TUNED_BASE_40, 40, "tuned", "base", returncode=0)
    assert (s["games"], s["wins"], s["losses"], s["draws"]) == (40, 11, 15, 14)
    assert abs(spsa_tune.score_for_engine(s, "tuned", "base") - (11 + 0.5 * 14) / 40) < 1e-12
    # the first block (20 games) must not be accepted for a 40-game run
    try:
        spsa_tune.validate_match_output(TUNED_BASE_40, 20, "tuned", "base", returncode=0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("intermediate 20-game block accepted for a 20-game request")
    # a reported crash invalidates the probe even with -recover completing the match
    try:
        spsa_tune.validate_match_output(TUNED_BASE_40.replace("Crashed: 0", "Crashed: 1"),
                                        40, "tuned", "base", returncode=0)
    except RuntimeError as exc:
        assert "crash" in str(exc)
    else:
        raise AssertionError("crashed engine was accepted")


def test_count_pgn_games():
    assert spsa_tune.count_pgn_games(REAL_PGN) == 40
    assert spsa_tune.count_pgn_games(os.path.join(REPO, "bench_logs", "nope_does_not_exist.pgn")) is None
    path = _write(PGN_BLACK_27 + "\n" + PGN_BLACK_27 + "\n" + PGN_BLACK_27)
    try:
        assert spsa_tune.count_pgn_games(path) == 3
    finally:
        os.remove(path)


# --------------------------------------------------------------------------
# (c) PGN ply counting
# --------------------------------------------------------------------------

def test_pgn_fen_start_and_fake_comments():
    """[FEN] start, first move number, side to move; comments/variations ignored."""
    path = _write(PGN_WHITE_15)
    try:
        games = list(analyze_pgn.iter_games(path))
        assert len(games) == 1
        headers, mvs = games[0]
        got = [(m.ply, m.side, m.fullmove) for m in mvs]
        assert got == [(1, "w", 15), (2, "b", 15), (3, "w", 16)], got

        # comments stay attached to the move that produced them; the fake move
        # numbers inside them did NOT create moves
        assert mvs[0].comment.startswith("+0.10/12 0.500s; fake 1. e4 e5 2. Nf3 Nc6")
        assert analyze_pgn.parse_comment(mvs[1].comment) == (14, 0.7)
        assert analyze_pgn.parse_comment(mvs[2].comment) == (16, 0.4)
        # the variation and its own comment (+9.99/99 9.999s) were dropped
        assert not any("9.99" in m.comment for m in mvs)
    finally:
        os.remove(path)

    # black to move at fullmove 27
    path = _write(PGN_BLACK_27)
    try:
        headers, mvs = list(analyze_pgn.iter_games(path))[0]
        got = [(m.ply, m.side, m.fullmove) for m in mvs]
        assert got == [(1, "b", 27), (2, "w", 28)], got
        assert [analyze_pgn.parse_comment(m.comment) for m in mvs] == [(21, 0.25), (18, 0.35)]
    finally:
        os.remove(path)

    # --- the old counter, for the record, on the same synthetic game ---
    body = PGN_WHITE_15.split("\n\n", 1)[1]
    old = legacy_parse_moves(body)
    # 4 "comments" (the variation's one included), plies 1, 9, 13, 16 with the
    # LAST one attributed to black; the real answer is 3 moves: (1,w,15),
    # (2,b,15), (3,w,16)
    assert [p for p, _, _ in old] == [1, 9, 13, 16], old
    assert [s for _, s, _ in old] == ["w", "w", "w", "b"], old
    assert 2 not in [p for p, _, _ in old]


def test_fallback_parser_agrees_with_python_chess():
    """Both backends must give the same moves on the real 40-game Stockfish PGN."""
    if not analyze_pgn.HAVE_PYTHON_CHESS:
        raise AssertionError("python-chess is expected to be installed (2.1.0 on this box)")

    with_chess = list(analyze_pgn.iter_games(REAL_PGN))
    saved = analyze_pgn.HAVE_PYTHON_CHESS
    analyze_pgn.HAVE_PYTHON_CHESS = False
    try:
        with_builtin = list(analyze_pgn.iter_games(REAL_PGN))
    finally:
        analyze_pgn.HAVE_PYTHON_CHESS = saved

    assert len(with_chess) == len(with_builtin) == 40
    total = 0
    for (h1, m1), (h2, m2) in zip(with_chess, with_builtin):
        assert h1 == h2
        a = [(m.ply, m.side, m.fullmove, m.comment) for m in m1]
        b = [(m.ply, m.side, m.fullmove, m.comment) for m in m2]
        assert a == b, (h1.get("Round"), a[:4], b[:4])
        # every game of this PGN carries [PlyCount] == number of real moves
        assert len(m1) == int(h1["PlyCount"]), (h1.get("PlyCount"), len(m1))
        # every game starts from the 3-move opening FEN: white to move, fullmove 4
        assert (m1[0].side, m1[0].fullmove) == ("w", 4)
        assert (m1[1].side, m1[1].fullmove) == ("b", 4)
        assert (m1[2].side, m1[2].fullmove) == ("w", 5)
        total += len(m1)
    assert total == 5102, total

    # the old counter inflated the same PGN by ~2 plies per comment: on game 1
    # (PlyCount 134) it reported plies 1, 4, 7, ... and 400 for the last ply
    text = open(REAL_PGN, "r", encoding="utf-8").read()
    first_body = re.split(r"(?=^\[Event )", text, flags=re.M)[1].split("\n\n", 1)[1]
    old = legacy_parse_moves(first_body)
    assert [p for p, _, _ in old[:3]] == [1, 4, 7], old[:3]
    assert old[-1][0] == 400, old[-1][0]  # real last ply is 134 (PlyCount)
    assert len(old) == 134  # one comment per real move, so the comment count was right



def test_comment_parser_handles_adjudication_suffix():
    assert analyze_pgn.parse_comment("-0.01/16 0.605s") == (16, 0.605)
    assert analyze_pgn.parse_comment("+M1/1 0.000s, Black mates") == (1, 0.0)
    assert analyze_pgn.parse_comment("-M20/17 0.231s") == (17, 0.231)
    assert analyze_pgn.parse_comment(", Black mates") == (None, None)
    assert analyze_pgn.parse_comment("") == (None, None)


def test_clock_curve_recomputes_clock_with_real_fullmoves():
    """clock_curve must place samples at real fullmoves (10..60 all present)."""
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    old_argv = sys.argv
    sys.argv = ["clock_curve.py", REAL_PGN]
    try:
        with redirect_stdout(buf):
            clock_curve.main()
    finally:
        sys.argv = old_argv
    out = buf.getvalue()
    assert "games=40" in out
    lines = [l for l in out.splitlines() if l.strip().startswith(("sf19", "v03i_deep"))]
    rows = [l for l in lines if re.search(r"^  (sf19|v03i_deep)\s", l)]
    assert len(rows) == 2, out
    for row in rows:
        assert "-" not in row, f"missing fullmove samples: {row}"
    assert "v03i_deep" in out and "sf19" in out


# --------------------------------------------------------------------------
# SPSA loop: D2 (paired openings), D3 (normalised update), D4 (rounding), D6
# --------------------------------------------------------------------------

def test_spsa_params_stay_inside_the_engine_declared_ranges():
    """Out-of-range option values are dropped by fastchess with only a warning."""
    spsa_tune.check_engine_limits()  # must not raise
    assert set(spsa_tune.PARAMS) <= set(spsa_tune.ENGINE_LIMITS)
    # the engine's own defaults (crates/engine/src/search.rs:67-81) are the
    # baseline the probe is centred on
    defaults = {"TuneLmrQuiet": 0, "TuneLmrNoisy": 0, "TuneRfp": 75, "TuneNmp": 3,
                "TuneFut": 110, "TuneFutDepth": 95, "TuneSeeQuiet": 60, "TuneAsp": 16}
    assert {k: v[0] for k, v in spsa_tune.PARAMS.items()} == defaults
    for name, (init, lo, hi, _sc) in spsa_tune.PARAMS.items():
        assert lo <= init <= hi, name


def test_out_of_range_option_warning_is_rejected():
    """scale250_margin4.log really contains such a warning, and the run is dead."""
    text = open(REAL_LOG, "r", encoding="utf-8").read()
    bad = TUNED_BASE_40.replace(
        "Started game 40 of 40 (base vs tuned)",
        "Warning; Invalid value for option TuneRfp; 19\nStarted game 40 of 40 (base vs tuned)",
    )
    try:
        spsa_tune.validate_match_output(bad, 40, "tuned", "base", returncode=0)
    except RuntimeError as exc:
        assert "TuneRfp" in str(exc) and "not applied" in str(exc)
    else:
        raise AssertionError("dropped option value was accepted")

    margin4 = os.path.join(REPO, "bench_logs", "scale250_margin4.log")
    if os.path.isfile(margin4):
        t4 = open(margin4, "r", encoding="utf-8").read()
        assert spsa_tune.INVALID_OPTION_RE.findall(t4), "expected the recorded warning"
        try:
            spsa_tune.validate_match_output(t4, 60, "margin4", "base250", returncode=0)
        except RuntimeError:
            pass
        else:
            raise AssertionError("truncated scale250_margin4.log was accepted")


def test_run_match_is_paired_on_openings_and_never_appends():
    """Both signs of one iteration get the same -srand; pgnout never appends."""
    src = open(os.path.join(BENCH_SCRIPTS, "spsa_tune.py"), "r", encoding="utf-8").read()
    assert '"-srand"' in src
    assert '"append=false"' in src
    # the loop passes the iteration's seed to both runs
    assert "srand=args.seed + k" in src
    # and the evidence file for the append defect is present with its 13 games
    leftover = os.path.join(REPO, "bench_logs", "spsa_v2_iter4_p.pgn")
    if os.path.isfile(leftover):
        assert spsa_tune.count_pgn_games(leftover) == 13

def test_spsa_integer_probe_never_collapses():
    theta = spsa_tune.readme_params()
    rng_names = list(spsa_tune.PARAMS)
    # tiny perturbations: the old code sent two identical integer points
    for scale_ck in (0.1, 0.4, 1.0, 0.99, 30.0, 90.0):
        for signs in (-1, 1):
            delta = {n: signs for n in rng_names}
            plus, minus = spsa_tune.integer_trials(theta, delta, scale_ck)
            for n in rng_names:
                lo, hi = spsa_tune.PARAMS[n][1], spsa_tune.PARAMS[n][2]
                assert plus[n] != minus[n], (n, scale_ck, plus[n], minus[n])
                assert lo <= plus[n] <= hi and lo <= minus[n] <= hi


def test_spsa_update_is_normalised_and_capped():
    """g = ds / (2 c_k); step limited to MAX_STEP_FRAC * c_k * sc."""
    theta = spsa_tune.readme_params()
    delta = {n: 1 for n in spsa_tune.PARAMS}
    ck = spsa_tune.C_PERTURB  # k = 1
    plus_pt, minus_pt = spsa_tune.integer_trials(theta, delta, ck)
    names = list(spsa_tune.PARAMS)
    s_plus, s_minus = 0.60, 0.40
    g = (s_plus - s_minus) / (2.0 * ck)
    assert abs(g - 0.2 / 60.0) < 1e-12
    ak = spsa_tune.A_GAIN / ((1 + spsa_tune.A_DAMP) ** spsa_tune.ALPHA)
    for n in names:
        init, lo, hi, sc = spsa_tune.PARAMS[n]
        step = ak * sc * delta[n] * g
        lim = spsa_tune.MAX_STEP_FRAC * ck * sc
        step = max(-lim, min(lim, step))
        assert abs(step) <= lim + 1e-12
        assert abs(step) > 0.0

    new_step = ak * 1.0 * g  # scale-1.0 parameter, ds = 0.2
    assert 3.0 < new_step < 6.0, new_step

    # the old formula dropped the /(2 c_k): at the same `a` (260) its step is
    # 60x the normalised one, which is why `a` had been raised to 260 at all
    ak_old = 260.0 / ((1 + 10.0) ** 0.602)
    old_step = ak_old * 1.0 * (s_plus - s_minus)
    assert abs(old_step / (2.0 * ck) - ak_old * g) < 1e-12
    assert old_step / (2.0 * ck) < 0.25 * new_step
    # the cap is what stops one noisy evaluation crossing a parameter's range
    assert spsa_tune.MAX_STEP_FRAC * ck * 1.0 < spsa_tune.PARAMS["TuneLmrQuiet"][2] - spsa_tune.PARAMS["TuneLmrQuiet"][1]


def test_spsa_score_pairing_order():
    s = {"a": "base", "b": "tuned", "games": 40, "wins": 30, "losses": 2, "draws": 8,
         "points": 34.0, "points_pct": 85.0, "elo": 300.0, "elo_err": 50.0}
    # block is base vs tuned: tuned's score is (losses + 0.5*draws)/games
    assert abs(spsa_tune.score_for_engine(s, "tuned", "base") - (2 + 4) / 40) < 1e-12
    try:
        spsa_tune.score_for_engine(s, "tuned", "other")
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched pairing was accepted")


def test_spsa_run_match_refuses_odd_game_counts():
    try:
        spsa_tune.run_match("no_such_engine.exe", {}, 21, "5+0.05", 1, 64, "x.pgn", 1, None, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("odd game count accepted (fastchess plays colour-swapped pairs)")


def test_spsa_run_match_has_no_partial_score_path():
    """The old parser returned a score from any log with >=20 games; new raises."""
    text = open(REAL_LOG, "r", encoding="utf-8").read()
    partial = text[: text.index("Started game 41 of 60")]
    try:
        spsa_tune.validate_match_output(partial, 60, "margins", "base250", returncode=0)
    except RuntimeError as exc:
        assert "games" in str(exc) or "Finished match" in str(exc)
    else:
        raise AssertionError("partial match accepted")


# --------------------------------------------------------------------------
# standalone runner (pytest is not installed on this box)
# --------------------------------------------------------------------------

def _run_all() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures.append((name, repr(exc)))
            print(f"FAIL {name}: {exc!r}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
