# Bench infrastructure audit - SPSA tuner, PGN analyzers, harness scripts

Date: 2027-01-01
Scope: `bench_scripts/spsa_tune.py`, `bench_scripts/analyze_pgn.py`,
`bench_scripts/clock_curve.py`, a new test suite, and a read-only audit of the
other `bench_scripts/*.ps1` / `*.py` files and the saved logs/PGNs in
`bench_logs/`.
No fastchess match and no engine search was run (CPU kept quiet); everything
below was measured by reading the existing logs/PGNs and by running the
parsers and tests.

Environment: Windows, Python 3.13.2, `python-chess 2.1.0` already installed
(`python -c "import chess; print(chess.__version__)"` -> `2.1.0`), **pytest is
not installed** (`python -m pytest --version` -> `No module named pytest`), so
the tests run through their own `__main__` runner and stay pytest-compatible.
fastchess: help text captured with `fastchess.exe --help` (exit 0) - the option
facts in this report (`-srand`, `-pgnout ... append=(true|false)`,
`-openings order=random`, `-rounds N` = same opening per round, `-repeat` =
`-games 2`, `-ratinginterval`) come from that output.

---

## 1. Defects fixed

| # | File | Defect | Effect before | Fix |
|---|------|--------|---------------|-----|
| D1 | `spsa_tune.py` | `re.search` picked the **first** rating block, and `Games:` was searched independently; no game-count, exit-code, completion or PGN cross-check | 60-game match measured as 20 games (2-6-12, Elo -70.44); truncated runs returned a confident score | `summary_blocks()` enumerates every block, `parse_fastchess_output()` takes the **last**; `validate_match_output()` requires exit 0, `Finished match`, `Total Time:`, `Games == rounds*2`, `W+L+D == Games`, no crashes, no dropped option values; `run_match()` cross-checks the PGN game count and raises instead of returning a partial number |
| D2 | `spsa_tune.py` | `-openings order=random` without `-srand`; `-pgnout` left at its default `append=true` | the `+delta` and `-delta` evaluations of one iteration played **different openings**; re-running an iteration appended games into a leftover PGN | both signs of iteration `k` get the same `-srand (seed + k)` with `-repeat` (identical openings, colours swapped per opening) and `-pgnout ... append=false`; a stale PGN is deleted before the run |
| D3 | `spsa_tune.py` | gain `a=260` on an **unnormalised** gradient (`g = s+ - s-`, no `/2 c_k`) | the missing `2*c_k = 60` factor is why `a` had to be "raised to 260"; a single iteration could move a margin 0.7-5 units on a 0.158-sigma noise difference | `g = (s+ - s-)/(2 c_k)`, `A_GAIN = 6000` stated from a design target (~1.18 units/iter at ds=0.05, ~3.07 at the 20-game noise level), per-iteration step capped at `0.5 * c_k * sc`, warning when `--games < 100` |
| D4 | `spsa_tune.py` | `int(round(v))` could round the two probe points onto the same integer | a "pair" that is two identical matches -> gradient 0, residual delta is pure noise | `integer_trials()` builds both rounded points, pushes them one unit apart when they collide (inside `[lo, hi]`), prints any probe clipped by a bound |
| D5 | `spsa_tune.py` | `subprocess.run` return code ignored, fastchess output discarded | crashed/truncated matches silently contributed finished games | output saved to `<out>_iterN_p.log`, non-zero exit raises, validator runs on the text, PGN game count must match |
| D6 | `spsa_tune.py` | out-of-range option values are warned about by fastchess and **not applied** | the "tuned" engine is the default engine; the match measures engine-vs-engine | `validate_match_output()` rejects any output containing `Invalid value for option`; `check_engine_limits()` fails at startup if a `PARAMS` box leaves the range the engine declares (`crates/uci/src/main.rs:548-557`) |
| D7 | `analyze_pgn.py` | ply numbers counted as whitespace tokens before each comment; `[FEN]`/`[SetUp]` ignored; `fullmove = (ply+1)//2 + 1` off by one | every earlier `{comment}` added 2 phantom plies; last ply of a 134-ply game reported as **400**; side to move, engine attribution and the `--split` boundary all wrong | real move tokens: python-chess (`chess.pgn`, primary) or a scanner that skips `{...}` comments, `(...)` variations (nested) and `;` comments, and takes side-to-move + starting fullmove from `[FEN]` |
| D8 | `clock_curve.py` | same broken counter, duplicated in its own `moves()` | clock table had **no samples at fullmove 10 or 40**; clocks keyed on phantom fullmoves | uses the shared parser; clock model unchanged, clamping reported |

### Evidence for D1 (the log really has three blocks)

`bench_logs/scale250_margins.log`:

```
line 42-48   Results of margins vs base250 ... Elo: -70.44 +/- 106.39   Games: 20, Wins: 2, Losses: 6, Draws: 12
line 89-95   Results of margins vs base250 ... Elo: -61.43 +/- 62.96    Games: 40, Wins: 4, Losses: 11, Draws: 25
line 136-142 Results of margins vs base250 ... Elo: -29.02 +/- 51.71    Games: 60, Wins: 9, Losses: 14, Draws: 37
line 148-149 Finished match / Total Time: 00:15:50 (hours:minutes:seconds)
```

The old parser returned the 20-game block (2-6-12, score = (2+6)/20 = 0.40).
The new one returns 60 games / 9-14-37 / Elo -29.02 +/- 51.71, score 27.5/60
= 0.4583.

### Evidence for D2 (opening sets were not paired; PGN append is real)

* `fastchess.exe --help`: `-openings ... [order=(sequential|random)]` and
  `-srand SEED  Specify the seed for opening book randomization.` No `-srand`
  was passed anywhere in the tuner, so the draw came from a time-seeded RNG.
* `bench_logs/spsa_v2_iter4_p.pgn`: **13** `[Event]` headers, only **7**
  distinct `[FEN]` openings, 13 different `[GameStartTime]` values
  (12:27:37 .. 12:30:43). A single 20-game run writes one PGN per iteration and
  the loop deletes it; this leftover file is two runs accumulated because the
  PGN name is reused and `-pgnout` appends by default. Any PGN game count taken
  from such a file disagrees with the match (a check the fix now performs).
* `-pgnout` help text: `append - Append to file. Default is true.`

### Evidence for D3 (what the shipped runs actually did)

`bench_logs/spsa_v1.csv`:

```
iter,TuneLmrQuiet,...
1,-0.71,0.71,75.35,3.02,110.71,95.5,60.35,15.65,0.525,0.6
2,-1.38,0.04,75.02,3.0,111.38,95.97,60.69,15.31,0.55,0.475
3,-0.31,1.1,75.55,3.04,110.31,96.71,61.22,14.78,0.45,0.575
```

`bench_logs/spsa_v2.csv`:

```
1,4.6,-4.6,72.7,2.85,105.4,91.78,57.7,18.3,0.475,0.4
2,0.23,-8.97,70.51,2.7,109.77,94.84,59.88,16.12,0.475,0.4
3,0.23,-8.97,70.51,2.7,109.77,94.84,59.88,16.12,0.45,0.45
```

Iteration 3 of v2 is byte-identical to iteration 2 in every parameter, and
iter 1 moved `TuneLmrQuiet` to +4.6 then back to +0.23. Numbers measured for the
new schedule (script output in §3):

```
k= 1: a_k=  1416.6 c_k= 30.0  step(sc=1) at ds=0.05:   1.18  at ds=0.13:   3.07  cap= 15.0
k=10: a_k=   988.4 c_k= 23.8  step(sc=1) at ds=0.05:   1.04  at ds=0.13:   2.70  cap= 11.9
k=40: a_k=   569.3 c_k= 20.7  step(sc=1) at ds=0.05:   0.69  at ds=0.13:   1.79  cap= 10.3
old: a=260 unnormalised -> a_k(1)=61.4, step(sc=1) = a_k*ds: ds=0.05 -> 3.07, ds=0.13 -> 7.98, ds=0.40 -> 24.55
score-difference 1-sigma noise at n= 20 games (p=0.5): 0.158
score-difference 1-sigma noise at n= 40 games (p=0.5): 0.112
score-difference 1-sigma noise at n=200 games (p=0.5): 0.050
score-difference 1-sigma noise at n=400 games (p=0.5): 0.035
```

So the honest statement is: **no gain schedule fixes a 20-game evaluation**. The
old update was 3-8 units per iteration on a difference whose 1-sigma noise is
0.158; the parameter movement in the CSVs is a random walk. The 60x missing
normalisation is why `a=260` existed, and the step cap is what stops a single
noisy evaluation throwing a margin across its box. For a real tune: `--games
>= 200` per evaluation, and expect ~1 unit/iteration for a genuine +10 Elo
effect.

### Evidence for D4 (probe collapse)

`integer_trials()` with `c_k` small (e.g. `TuneNmp` scale 0.033: `c_k*sc` =
0.99 at k=1, 0.3 by k=10) rounds `theta +/- p` to the same integer; the old
code sent both engines identical option strings and treated the two matches as
a `+/-` pair. The new function separates them by one unit and prints:

```
note: TuneAsp probe clipped by bounds [8, 96]: ++15.0 / -8.0 (intended +/-15.0)
```

(`TuneAsp` starts at 16 with a lower bound of 8, so the first `-delta` probe is
already clipped by 7 units - asymmetry that was invisible before.)

### Evidence for D6 (option values silently dropped)

`bench_logs/scale250_margin4.log`, games 21+:

```
Warning; Invalid value for option TuneRfp; 19
Finished game 21 (margin4 vs base250): 1/2-1/2 {Draw by insufficient mating material}
```

The engine declares `TuneRfp ... min 20 max 200` (`crates/uci/src/main.rs:550`)
and clamps to `20..200` on `setoption` (`main.rs:675-678`). fastchess warned and
played on, so the "tweaked" side was the default engine. The same log also
stops after game 23 of 60 with a single 20-game block and no `Finished match`
line - the validator rejects it twice over.

Baseline sanity check (the `-delta` point must be centred on the default):
`PARAMS` init values == `engine::TuneParams::default()`
(`crates/engine/src/search.rs:67-81`): `lmr_quiet 0, lmr_noisy 0, rfp 75,
nmp 3, fut 110, fut_depth 95, see_quiet 60, asp 16`. `TuneSeeNoisy` and
`TuneLmrScale` are declared by the engine but not tuned. The tuner's boxes are a
subset of the engine's declared ranges (asserted by
`test_spsa_params_stay_inside_the_engine_declared_ranges`).

---

## 2. Files changed

| File | What changed |
|------|--------------|
| `bench_scripts/spsa_tune.py` | final-summary parser + `validate_match_output()` + `count_pgn_games()` + `run_match()` validation/PGN reconciliation/`-srand`/`append=false`; `integer_trials()`; normalised update with `A_GAIN`, `MAX_STEP_FRAC`; `check_engine_limits()`; audit header (D1-D6). CLI flags unchanged (`--engine --games --iters --tc --threads --hash --concurrency --out --seed --base-opt`), CSV columns unchanged (`iter, <params>, score_plus, score_minus`) |
| `bench_scripts/analyze_pgn.py` | new parsing core (`iter_games`, `Move`, `moves_from_body`, `parse_comment`), python-chess primary + correct built-in fallback, `--backend auto|builtin` self-check flag added; same columns and `--split` |
| `bench_scripts/clock_curve.py` | uses the shared parser; `--backend auto|builtin`; reports the backend, games replayed, and zero-clock counts; `moves()` kept as a shim with the old `(ply, seconds, depth)` shape |
| `bench_scripts/tests/test_bench_parsers.py` | new: 18 tests, standalone runner + pytest-compatible |
| `docs/research/bench-infra-audit.md` | this report |

No other file was touched. Old helper names kept: `analyze_pgn.parse_games`,
`clock_curve.moves`, `spsa_tune.readme_params` (nothing in the repo imported
them - checked by grep: the only references are `HANDOFF.md:87-88,146-147,169`
and `EXPERIMENT_LOG.md:12`, all CLI usage).

---

## 3. Verification - exact commands and real output

### 3.1 Tests (18/18)

```
> cd C:\Users\Affan\Documents\Hackathon
> python bench_scripts\tests\test_bench_parsers.py
ok   test_clock_curve_recomputes_clock_with_real_fullmoves
ok   test_comment_parser_handles_adjudication_suffix
ok   test_count_pgn_games
ok   test_fallback_parser_agrees_with_python_chess
ok   test_final_summary_on_real_log
ok   test_incomplete_40_game_log_is_rejected
ok   test_intermediate_blocks_are_not_the_answer
ok   test_out_of_range_option_warning_is_rejected
ok   test_pgn_fen_start_and_fake_comments
ok   test_run_match_is_paired_on_openings_and_never_appends
    note: TuneAsp probe clipped by bounds [8, 96]: ++15.0 / -8.0 (intended +/-15.0)
ok   test_spsa_integer_probe_never_collapses
ok   test_spsa_params_stay_inside_the_engine_declared_ranges
ok   test_spsa_run_match_has_no_partial_score_path
ok   test_spsa_run_match_refuses_odd_game_counts
ok   test_spsa_score_pairing_order
ok   test_spsa_update_is_normalised_and_capped
ok   test_validate_tuned_vs_base_uses_last_block
ok   test_zero_games_and_missing_output_are_rejected

18/18 passed
```

`python -m pytest bench_scripts/tests -q` is not runnable on this box: pytest
is not installed and installing it was not part of the brief. The test file is
pytest-shaped (module-level `test_*` functions, plain `assert`) so it will run
unchanged once pytest exists.

Tests that a `[FEN]` start and fake move numbers are handled
(`test_pgn_fen_start_and_fake_comments`) use a synthetic game with
`[SetUp "1"] [FEN "... w KQkq - 0 15"]`, comments containing
`fake 1. e4 e5 2. Nf3 Nc6`, and a real legal variation `(15. d4 {+9.99/99 9.999s}
15... d5)`; a second game is black to move at fullmove 27. Expected moves:
`(1,'w',15) (2,'b',15) (3,'w',16)` and `(1,'b',27) (2,'w',28)`. Both backends
produce exactly that; the variation and its comment are absent.

### 3.2 Tests FAIL on the pre-fix algorithms

The old code is no longer on disk (it was overwritten), so the test file carries
verbatim `legacy_first_summary()` and `legacy_parse_moves()` replicas of the old
algorithms and asserts what they return. Running the **new** assertions against
those replicas:

```
A) final-summary assertion (from test_final_summary_on_real_log)
   FAIL: legacy parser reports games=20 (expected 60), W/L/D=2/6/12, score=0.4
   FAIL: legacy W/L/D 2/6/12 != 9/14/37
B) incomplete-log rejection (from test_incomplete_40_game_log_is_rejected)
   FAIL: old spsa_tune has no validate_match_output at all
   legacy parser on the 40-game truncation: games=20 score=0.4 (a confident number for a run that died at game 40)
C) PGN counter (from test_pgn_fen_start_and_fake_comments)
   FAIL: legacy plies/sides [(1, 'w'), (9, 'w'), (13, 'w'), (16, 'b')] (expected [(1,'w'),(2,'b'),(3,'w')])
   FAIL: legacy game-1 last ply 400 (real 134, PlyCount header)
```

The exact failing assertions against the old code:

* `test_final_summary_on_real_log`: `assert s["games"] == 60` and
  `assert (s["wins"], s["losses"], s["draws"]) == (9, 14, 37)` - the old parser
  yielded 20 / (2, 6, 12) and Elo `?` (its Elo regex was hardcoded to
  `Results of tuned vs base`, so on this log it found no Elo at all).
* `test_incomplete_40_game_log_is_rejected`: `validate_match_output` did not
  exist; the old parser returned `games=20, score=0.4` for the truncated log.
* `test_pgn_fen_start_and_fake_comments`: `assert got == [(1,"w",15),
  (2,"b",15), (3,"w",16)]` - legacy gave plies `[1, 9, 13, 16]` with sides
  `['w','w','w','b']`.
* `test_fallback_parser_agrees_with_python_chess`: `assert old[-1][0] == 400`
  (old) vs the real last ply 134 = `[PlyCount]` of game 1.

### 3.3 The validator against every saved log

```
blitz_crashhunt.log          requested=40 blocks=[20, 40] finished=True -> ACCEPT
crashhunt.log                requested=100 blocks=[20, 40, 60, 80, 100] finished=True -> ACCEPT
deep_vs_fast_5.log           requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
dual_vs_deep_5.log           requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
evalscale190_5.log           requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
evalscale250_5.log           requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
evalscale333_5.log           requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
evalscale500_eq50k.log       requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
scale250_margin4.log         requested=60 blocks=[20] finished=False -> REJECT: fastchess output has no 'Finished match' line - match did not complete
scale250_margins.log         requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
tune_asp48.log               requested=40 blocks=[20, 40] finished=True -> ACCEPT
v03b_tmfix_clean.log         requested=40 blocks=[] finished=False -> - (no summary block at all; log stops at game 8 of 40)
v03c_blitz_15.log            requested=40 blocks=[20, 40] finished=True -> REJECT: fastchess reports 2 crashed engine(s) - the match is not a valid probe
v03c_eq50k.log               requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
v03d_blitz_clean.log         requested=40 blocks=[20, 40] finished=True -> ACCEPT
v03f_blitz_vs_v02e.log       requested=40 blocks=[20, 40] finished=True -> ACCEPT
v03f_eq100k.log              requested=60 blocks=[20, 40, 60] finished=True -> ACCEPT
```

(`v03c_blitz_15.log` ended with `Player: v03c / Timeouts: 1 / Crashed: 2`;
`v03b_tmfix_clean.log` is an 802-byte log that stops right after
`Started game 8 of 40`, with no summary block at all; `scale250_margin4.log`
stops at game 23 of 60. Three of the sixteen saved logs are not valid results -
the validator rejects all three; the old parser would have reported a number
for `scale250_margin4.log` (20 games, 2-8-10, score 0.35).)

---

## 4. Recomputed Stockfish-match statistics

PGN: `bench_logs/v03i_deep_vs_sf19_blitz_blitz.pgn`
40 games (20 openings x 2 colours), all with `[SetUp "1"]` and a 3-move opening
FEN (white to move, **fullmove 4**), `[TimeControl "15+0.15"]`,
`Results: 0-1 x18, 1-0 x14, 1/2-1/2 x8`, `Termination: normal x38, time forfeit x2`,
total `PlyCount` = **5102** plies.

### 4.1 `analyze_pgn.py` (command: `python bench_scripts\analyze_pgn.py bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn --split 30`)

BEFORE (old parser):

```
=== bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn ===
  sf19                     +30 -2 =8   (40 games)
  v03i_deep                +2 -30 =8   (40 games)

engine                        n    avg_t    max_t   avg_d | early_d  late_d   late_t
sf19                       2524    0.362     3.86   21.66 |   18.63   22.19    0.330
v03i_deep                  2538    0.347     1.80   13.89 |   16.32   13.46    0.300
```

AFTER (python-chess 2.1.0; `--backend builtin` gives byte-identical numbers):

```
=== bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn ===
parser: python-chess 2.1.0; games=40 plies=5102 unfinished=0; split at fullmove 30
  sf19                     +30 -2 =8   (40 games)
  v03i_deep                +2 -30 =8   (40 games)

engine                        n    avg_t    max_t   avg_d | early_d  late_d   late_t
sf19                       2558    0.358     3.86   21.46 |   17.84   23.85    0.247
v03i_deep                  2544    0.348     2.32   13.89 |   15.53   12.80    0.240
```

What moved and why:

* `n` is now exactly 5102 = the sum of `[PlyCount]` (2558 + 2544), i.e. one
  sample per real move. The old 2524 + 2538 = 5062 was the sample count of moves
  whose comment had no `, ...` suffix: **40 adjudication comments were dropped**
  (`+M/N Ns, Black mates` x16, `+M/N Ns, White mates` x14,
  `N/N Ns, Draw by 3-fold repetition` x7,
  `N/N Ns, White loses on time (Nms overrun)` x2,
  `N/N Ns, Draw by insufficient mating material` x1). The new `parse_comment()`
  splits on the comma, so those moves are counted.
* `max_t` for v03i_deep went 1.80 -> 2.32 s because one of the recovered
  adjudication comments is a 2.318 s move (the old parser threw that sample
  away).
* `avg_d` sf19 21.66 -> 21.46 (the recovered mate-score moves are shallow);
  v03i_deep 13.89 -> 13.89 (unchanged at 2 dp).
* `early_d` / `late_d` / `late_t` are now split on the **real** fullmove: before,
  the split came from the phantom ply counter and `(ply+1)//2+1`, so the
  boundary sat at the wrong move in every game and the sides were misassigned
  on half the samples. sf19 early 17.84 / late 23.85, v03i_deep early 15.53 /
  late 12.80.
* W/L/D per engine is unchanged (it comes from the PGN headers, which the old
  code read correctly): sf19 30 wins, v03i_deep 2 wins, 8 draws.

### 4.2 `clock_curve.py` (command: `python bench_scripts\clock_curve.py bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn`)

BEFORE (old parser):

```
sf19                   n=2524 mean=   362ms p50=  241 p90=  768 p99= 2293 max= 3862 late_depth=22.19
v03i_deep              n=2538 mean=   347ms p50=  316 p90=  605 p99=  990 max= 1802 late_depth=13.46

median clock (s) left at fullmove ->
  engine                      10      20      30      40      50      60
  sf19                         -   12.62   10.77       -    9.82    7.56
  v03i_deep                    -   11.63   10.45       -    7.95    7.37
```

AFTER (python-chess 2.1.0; `--backend builtin` identical):

```
=== bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn ===
parser: python-chess 2.1.0; games=40 replayed=40 skipped_no_timecontrol=0 zero_clock_moves=0 games_hitting_zero=0
sf19                   n=2558 mean=   358ms p50=  238 p90=  763 p99= 2293 max= 3862 late_depth=23.85
v03i_deep              n=2544 mean=   348ms p50=  315 p90=  605 p99=  998 max= 2318 late_depth=12.80

median clock (s) left at fullmove ->
  engine                      10      20      30      40      50      60
  sf19                     12.22    8.99    5.07    1.96    0.77    0.46
  v03i_deep                11.59    8.00    5.46    3.81    2.70    1.95
```

The old "-" cells at fullmove 10 and 40 were the phantom fullmoves jumping over
those keys, and the old clock values (12.62 vs the recalculated 8.99 at
fullmove 20) were computed with wrongly attributed plies, so half the deductions
came off the wrong engine's clock. With the fix the 15+0.15 budget makes sense:
base 15 s + 0.15 s/move, medians 12.2 s at move 10 down to 0.5 s (sf19) /
2.0 s (v03i_deep) at move 60.

Reading of the corrected numbers (worth carrying into the phase notes):
sf19's time controls its depth tail - per-move p90 763 ms, p99 2.293 s, max
3.862 s, median **0.46 s** left on the clock at fullmove 60, late depth 23.85.
v03i_deep's per-move p90 is 605 ms, p99 998 ms, max 2.318 s, median **1.95 s**
left at fullmove 60, late depth 12.80 - it still has ~2 s in hand at move 60,
i.e. it leaves budget unused rather than starving.

Consequence of the recovered adjudication comments (this is the part that
matters for the phase record): the two `Termination "time forfeit"` games are
**sf19 (White) flagging** in rounds 16 and 17 -

```
Round 16 White sf19 Black v03i_deep Result 0-1 PlyCount 96   last: 51 b '-5.97/9 0.267s, White loses on time (110ms overrun)'
Round 17 White sf19 Black v03i_deep Result 0-1 PlyCount 66   last: 36 b '-2.68/11 2.318s, White loses on time (111ms overrun)'
```

so **both** of v03i_deep's 2 wins in this match are opponent clock forfeits
(110 ms and 111 ms overruns at 15+0.15), not board wins. Score from the PGN
headers: v03i_deep 2W-30L-8D = 6/40 = 0.150, sf19 30W-2L-8D = 34/40 = 0.850
(sum 1.000). The old parser dropped exactly these two comments, so the "both
wins came on time" fact was invisible in the previous statistics.

Clock-model limitation (documented in the file header, not a parsing bug): the
`...s` field is the engine's own reported time, so the two `time forfeit` games
show as `White loses on time (Nms overrun)` with `zero_clock_moves=0` - the
overrun is not in the comment's number and the simulated clock never reaches 0.

---

## 5. Other harness defects found (NOT modified - read-only audit)

### `bench_scripts/run_match.ps1`

* **:17** `$rounds = [Math]::Max(1, [int]($Games / 2))` - an odd `-Games`
  silently loses a game (41 -> 40); nothing checks the realised game count.
* **:24** `-openings ... order=random` with no `-srand` - the match is not
  reproducible and cannot be paired with another run.
* **:26** `-pgnout file=$pgnOut` without `append=false` - re-running the same
  `-Tag` appends games to the existing PGN while the `.log` is overwritten
  (`Out-File` at :30), so PGN and log disagree (see the 13-game
  `spsa_v2_iter4_p.pgn` evidence).
* **:30-31** `& $FastChess @args ... | Out-File ...; "FASTCHESS_EXIT=$LASTEXITCODE"`
  prints the exit code, checks nothing, and `$ErrorActionPreference="Stop"`
  does not apply to native exit codes. `eval_suite.ps1:180-181` is the only
  script in the folder that does check it (`if ($LASTEXITCODE -ne 0) { throw }`).

### `bench_scripts/run_eqnodes.ps1`

* **:17** odd-game truncation; **:24** no `-srand`; **:26** no `append=false`;
  **:30-31** exit code only printed.

### `bench_scripts/run_net_duel.ps1`

* **:14** `$ErrorActionPreference = "Continue"` - errors never stop the script.
* **:18** odd-game truncation; **:28** no `-srand`; **:30** no `append=false`;
  **:34-35** exit code only printed.

### `bench_scripts/run_stress.ps1`

* **:17** odd-game truncation; **:25** no `-srand`; **:27** no `append=false`;
  **:33-34** exit code only printed.

### `bench_scripts/eval_suite.ps1`

* **:155** odd-game truncation; **:156** `$pgnName` ignores `$Tag` in the log
  name (`Tag_${Mode}.pgn` vs `NameA_vs_NameB_${Mode}.pgn`); **:171** no
  `-srand`; **:173** no `append=false`.
* **:180-181** correctly throws on a non-zero exit code - the one place that
  does.

### `bench_scripts/nps_probe.py`

* **:33-38, 50-55, 58-63, 69-78** every read loop breaks on EOF
  (`if not line: break`) and returns as if the handshake had succeeded; a
  crashed engine returns `last=None` and the callers turn that into
  `nodes=0 nps=0`.
* No timeout on any `readline()` - a hung engine blocks the probe forever.
* **:23** `encoding="ascii", errors="replace"` - any non-ASCII byte in an
  `info string` is silently replaced (cosmetic, but it corrupts saved output).

### `bench_scripts/nps_ab.py`

* **:16-22** a missing `nodes`/`nps` field becomes `0` and is printed as a
  measured zero (`statistics.median(...)` of zeros).
* **:41-45** always probes A then B inside each rep - a fixed order that
  cannot cancel cache/thermal drift, despite the docstring claiming it does.
* The `--depth` default is 0, so with no `--nodes` it sends `go depth 0`.

### `bench_scripts/nps_two.py`

* **:42-47** A always measured before B; **:51** `b/a` raises `ZeroDivisionError`
  when A reports no NPS (the `0` default from the line above).

### `bench_scripts/movetime_ab.py`

* **:23** missing `depth`/`nps` -> `0` reported as a measurement; **:41-43** A
  always before B; **:24** the parsed score is never printed (dead).

### `bench_scripts/deep_compare.py`

* **:23-59** `run_infinite()` is dead code that starts an engine, issues
  `go infinite` and **returns the `Popen` without ever stopping it** (lines
  54-57: a sleep loop with an unconditional `break`), leaking a process if it
  is ever called. `main()` uses `run_infinite_bg()`.
* **:117** `bm = next((l for l in lines if l.startswith("bestmove")), "")` takes
  the FIRST `bestmove` in the buffer instead of the last.
* **:164** `bm.split()[1]` raises `IndexError` when a `bestmove` line carries no
  move (engine crash) - the guard `if bm else '-'` does not cover that.
* **:121-130** `parse()` defaults every missing field to `0`, so a truncated
  search reports depth 0 / nodes 0 as data.

### `bench_scripts/pgo_build.ps1`

* **:14 + :77 + :84** sets `$env:RUSTFLAGS` for the whole session and only
  clears it at the end; with **:5** `$ErrorActionPreference="Continue"` an
  aborted run leaves `-C profile-use=...` set in the parent shell, silently
  poisoning the next `cargo build`.
* **:41-53** starts the engine with `RedirectStandardOutput = $true` and never
  reads stdout during the `go infinite` workload (only `stop`/`quit` are
  written). Once the pipe buffer fills the engine blocks on `println!`, so the
  "profile workload" can stall before the requested 2.5 s of search elapse.
  The depth run at **:63-70** does read, so only the four workload runs are
  affected.
* **:16, :74, :79** build / merge / build results are not checked; with
  `Continue` a failed `cargo build` still falls through to
  `Copy-Item ... uci.exe -> ${Tag}.exe` (**:18, :81**), which would ship a
  stale binary under a new tag.

### `bench_scripts/after_training.ps1`

* **:5** `Continue`; **:24** `python verify_weights.py` exit code unchecked.
* **:20** `-or` means a run with only one weight file verifies only that file
  and reports success.

### Reviewed at a glance, no defect asserted

`colab_probe*.py` (4 bsk/Colab DOM probes), `hf_shard_ratio.py`,
`make_synth_net.py` - read only at the level of their headers/first screens;
nothing in the brief depends on them and nothing was changed.

---

## 6. What was NOT verified here

* `run_match()`'s fastchess invocation was never executed (no fastchess match
  was allowed, CPU stayed quiet). The `-srand SEED` and
  `-pgnout file=NAME append=false` spellings come from `fastchess.exe --help`
  (lines "Specify the seed for opening book randomization." and
  "append - Append to file. Default is true."); the parse/validate logic is
  tested against the real captured logs and a synthetic `tuned vs base` output.
  Before a long tuning run, smoke-test with `--games 2 --iters 1` and check that
  `<out>_iter1_p.log` contains `Results of tuned vs base ...` and the PGN holds
  2 games.
* The `-srand (seed + k)` pairing claim rests on fastchess's documented
  behaviour that `-srand` seeds the opening shuffle; it has not been observed
  live (it would need two matches to compare opening FENs).
* pytest was not run (not installed) - only the standalone runner.

## 7. Residual issues in the files I own (not changed)

* `spsa_tune.py` still appends to an existing `<out>.csv` and restarts at
  `iter 1` with `theta` reset to `PARAMS` init: the header's "resumable" is not
  implemented and re-running the same `--out` produces duplicate `iter` rows.
  The CSV column layout is unchanged so existing `spsa_v1.csv`/`spsa_v2.csv`
  remain readable.
* The tuner does not read the `Timeouts:` count (only `Crashed:`); a timed-out
  move at 5+0.05 is a real match result, so it is tolerated and not printed.
* `analyze_pgn.py` attributes a move's comment to the side that made the move
  (correct for fastchess, which writes the comment after the move); a PGN that
  put the thinking time on the *opponent's* line would be misread - fastchess
  does not, and `len(moves) == [PlyCount]` cross-checks the count, not the
  attribution.
* pytest is not installed; `python -m pytest bench_scripts/tests -q` will work
  as-is once `pip install pytest` is allowed.
