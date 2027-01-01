# Stockfish 19 loss forensics — where v03i + Deep4L (`EvalScale=250`) goes wrong

Date: 2027-01-01. Scope: `bench_logs\v03i_deep_vs_sf19_blitz_blitz.pgn` (40 games, `15+0.15`, 1 thread,
64 MB hash, Syzygy345 off in the probes). 2W/30L/8D; both wins were SF19 time forfeits.
This is a read-only forensic pass: no file under `crates/`, `bench_scripts/`, `trainer/` was touched.

Engine under test: `bench_logs\uci_v03i.exe`, `EvalFile=weights\nnue_big_deep.bin`, `EvalScale=250`,
`Threads=1`, `Hash=64`, `SyzygyPath=<empty>`, `ucinewgame` + fresh TT before **every** search below.
Reference: Stockfish 19 turbo, 1 thread, 64 MB, no Syzygy, depth 16–22.

---

## 0. Findings in one screen

1. **The scored root search is unsound: its score for a move contradicts its own sub-tree search by up to
   259 cp, and the size of the error depends on the search window rather than the position.**
   `root_score(P,d)` vs `-root_score(P+bestmove, d-1)` mismatches: G25 crit (before 25.c5) **+259 cp**
   (root says c5 = **+78** White; the same position searched as a child, depth 15 = **−181** White),
   K6 after 38…e5 **+224 cp** (root **0**, child **−224**). It is deterministic (identical node counts) and
   not a TT-capacity effect (Hash 8/64/256 identical). It disappears when the window is widened
   (`TuneAsp=200` → 25.c5 = −135 and best move flips to Qxe5, which is SF's move) or when pruning is reduced
   (RFP off −189, `TuneNmp=0` −189, `TuneLmrScale=512` −150; K6 with LMR half = −254, NMP base 0 = −277).
   In normal quiet middlegames it is small (1/18 positions > 60 cp, mean |Δ| 18 cp) — it expresses itself
   only in exactly the sharp positions where moves are decided.
2. **Game 25 (25.c5??) is that defect, not a static-eval problem.** At the position before 25.c5 the raw
   scaled static eval is **−52** cp White (auditor anchor reproduced) and Stockfish says **−328**.
   Our fresh root at d12/d14/d16 says **+35 / +52 / +78** — a 200–260 cp inflation of the very move it then
   plays; the child search of 25.c5 (Black to move, d15) says **−181**. With a wider aspiration window at d16
   the engine's best move becomes **Qxe5 (d4e5)** — the move Stockfish picks.
3. **Game 13 (35.Qb7?? then 36.Qg2??) is a quiet-manoeuvre horizon/selectivity miss plus net blindness,
   not a single pruning knob.** At the flagged position SF19 sees the refutation at **depth 12** (−393); we
   score it **−1** at d16 and **−14** even with all pruning knobs at their lenient extreme. One move later
   (K5 after 38.h4) the default engine needs **depth 20** (11.1 s, 7.08 M nodes) to find `…e5` and then only
   scores −219, reaching −244 at d22 (truth ≈ −450). The motif is `38…e5! 39.fxe5 f5! 40.exf6 Qe6!` followed
   by `Rxg2/fxg2` — a pawn-clearance + double-attack line of three consecutive quiet moves. The blitz game
   called the line at depth 13 (0.204 s). The net's static eval reads −118 at K6 (after 38…e5) where the
   truth is ≈ −350…−450.
4. **Game 30 (19…Rac8?) is over-pruning (LMR) plus depth, with a separate net-blindness problem in the
   resulting position.** At d16 `TuneLmrScale=512` (and `all_lenient`) switches the best move from
   …Rac8 (+75 Black) to **…Rfd8 at −68 Black**, matching SF19 (…Rfd8, White +72). In-game the engine was at
   depth 14 and believed …Rac8 = +79 Black. Two positions later (after 19…Rac8 20.h4 Bf6) static says
   **−60 White** while SF19 says **+278**; no knob or depth repairs that — pure eval blindness.
   **Single-PV and MultiPV=3 disagree about the same move by 227 cp** (a8c8: −75 vs +152 at d16).
5. **The in-game evals in the PGN show the same failure live**: 35.Qb7 `−0.14/13`, 36.Qg2 `−0.07/14`,
   37.Qa8+ `−0.11/15` (SF19 simultaneously `+4.14…+4.42`); 25.c5 `+1.39/13` (SF19 `+3.64`); 19…Rac8 `+0.79/14`,
   20…Bf6 `+1.07/12` before snapping to `−1.47/15` after 21…Bxb2. These are not depth-only errors; the score
   itself is wrong by 2–4 pawns on the PV the engine chose.

Classification, one line each:
**G13 = (b) horizon/selectivity on a quiet 8-ply tactic + (a) static-eval blindness + (e) depth/time.**
**G25 = (c) over-pruning/unsound windowed score propagation (root/child mismatch) + (b) depth.**
**G30 = (c) LMR over-pruning for the move choice + (a) static-eval blindness in the resulting position + (e) depth.**

---

## 1. Method and validation

* **PGN replay.** `bench_logs/forensics/build_positions.py` parses the PGN with `python-chess` 2.1.0 and
  locates the auditor's three FENs by replay (game 13: ply 62, exact match; game 25: ply 40, exact match;
  game 30: ply 31, exact match). Sub-positions are built with `chess.Board(fen).push()` and searched with
  `position fen <FEN>` (provenance: full UCI move list per game in `bench_logs/forensics/positions.json`).
  Note: game 13's actual 34… move was `34…Qe2` (`d2e2`) after `34…Rd3` (`d8d3`) — the auditor's shorthand
  "34…Rd3?" refers to the pair; the FEN is exact.
* **Exact static eval.** `bench_logs/forensics/static_eval.py` re-implements the engine's Deep4L forward pass
  and the full chain `raw (EVAL_SCALE=400) → scale_nnue_eval(material-complexity × 50-move) → × EvalScale/1000`
  straight from `crates/engine/src/nnue.rs` (feature index, king-bucket/flip, output bucket `(pcs-2)/4`,
  piecewise clamp, Rust truncating division, half-away-from-zero rounding).
  Validated two ways: startpos raw = **41** == `trainer/verify_weights.py` `startpos_cp=41`; and the two
  independent auditor anchors reproduce **exactly**: G13 crit scaled **−115** (auditor −1.15) and
  G25 crit scaled **−52** (auditor −0.52). "Static" below is White POV after all scaling, EvalScale=250.
* **Search probes.** `bench_logs/forensics/main_probe.py <stage>` with `uci_harness.py` (one process at a time,
  `Threads=1`, `Hash=64`): stages `curve` (d1,2,4,6,8,10,12,14,16,18), `multipv` (d10/12/16, MultiPV 3),
  `ablate` (11 knob configurations × d12/d16), `sf` (SF19 d1/12/16/18/20/22). Every search is preceded by
  `ucinewgame` → clean TT and zeroed history. Raw JSON in `bench_logs/forensics/results_*.json`.
* **Ablation knob semantics** (read from `crates/engine/src/search.rs`): `TuneRfp` prune if
  `eval − rfp·depth ≥ beta` → **200 = off**; `TuneFut`/`TuneFutDepth` prune if `eval + fut + futd·depth ≤ alpha`
  → **400/300 = off**; `TuneSeeQuiet` prune quiet if `SEE < −see_quiet·depth` → **200 = off** (0 is *stricter*,
  not off); `TuneSeeNoisy` prune noisy if `SEE < −noisy·depth²` → **80 = off**; `TuneLmrQuiet/Noisy` additive
  1024ths of a ply → **−1024 = 1 ply less**; `TuneLmrScale` multiplies the LMR table (512 = half);
  `TuneNmp` base null-move reduction (**0 = gentlest**); `TuneAsp` aspiration half-width at root (16 default,
  200 = wide). `all_lenient` = all of the above at the lenient extreme simultaneously.
* **Limits.** Depth ≤ 22, one engine at a time, total engine wall time ≈ 7–8 min. No source changes.
  SF19 eval lines are reference only; SF itself is depth-sensitive on these positions (e.g. G25 crit:
  SF d16 +66, d18 +79, d20 −328 — SF19 also needs 20 plies to see it).

---

## 2. Static eval table (White POV, cp)

`raw` = post-`scale_nnue_eval` × 1000/1000; `scaled` = after `scale_nnue_eval`; `final` = × `EvalScale 250 / 1000`.

| position | stm | raw | scaled | final (EvalScale 250) |
|---|---|---|---|---|
| G13:P (before 35.Qb7) | w | −206 | −184 | **−46** |
| G13:after_our (after 35.Qb7) | b | −184 | −163 | **−40** |
| G13:crit (after 35…Rd2, before 36.Qg2) | w | −521 | −461 | **−115** |
| G13:after_Qxe3 (after 36…Qxe3) | w | −294 | −268 | **−67** |
| G25:P (before 24.Ne1) | w | +170 | +170 | **+42** |
| G25:after_our (after 24.Ne1) | b | −280 | −280 | **−70** |
| G25:crit (after 24…Bb6, before 25.c5) | w | −213 | −211 | **−52** |
| G25:after_c5 (after 25.c5) | b | +264 | +270 | **+67** |
| G30:P (before 19…Rac8) | b | −269 | −273 | **−68** |
| G30:after_our (after 19…Rac8) | w | −270 | −273 | **−68** |
| G30:after_h4 (after 20.h4) | b | +67 | +68 | **+17** |
| G30:crit (after 20…Bf6, before 21.Rxd5) | w | −240 | −243 | **−60** |
| G30:after_bxb2 (after 21…Bxb2) | w | +256 | +256 | **+64** |

Truth (SF19, White POV): G13:P −66; G13:after_our −361…−412; G13:crit −389…−485; G13:after_Qxe3 −434;
G25:P −77; G25:after_our −366; G25:crit −328; G25:after_c5 −393; G30:P +72; G30:after_our +321;
G30:crit +303; G30:after_bxb2 +337.

Where the net is badly wrong on the static eval: **G30:after_our (−68 vs +222/+321)** and
**G30:crit (−60 vs +278)**, and **G13:after_Qxe3 (−67 vs −434)**. Elsewhere the static eval points the right
way and is only compressed toward 0 (the EvalScale 250 compression seen before).

---

## 3. GAME 13 (round 7) — Sf19 wins after 35.Qb7? 36.Qg2?

FEN at crit: `6k1/1Q3pp1/4p3/7p/P1P2P2/4P1P1/3rq3/6RK w - - 6 36`
(game move 35.Qb7 Rd2, 36.Qg2 Qxe3, 37.Qa8+ Kh7; PGN annotations: our −0.14/13, −0.07/14, −0.11/15;
SF19 +1.14/17 (after 34…Qe2), +4.14/15 (after 35…Rd2), +4.49/17 (after 36…Qxe3), +4.42/16 (37…Kh7)).

### 3.1 Depth curve (fresh TT, White POV cp)

| pos | d1 | d4 | d8 | d12 | d14 | d16 | d18 | best@18 | SF19 d12 | SF19 d16 | SF19 d22 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G13:P | −43 | −24 | −78 | −48 | −15 | −26 | −21 | **b6b7** | −81 | −78 | −66 (b6b8) |
| G13:after_our | −115 | −47 | −51 | −19 | −17 | −23 | −18 | d3e3 | −52 | −18 | −361 |
| G13:crit | −53 | −35 | −132 | −25 | −11 | **−1** | −27 | b7g2 | **−393** | −389 | −454 |
| G13:after_Qxe3 | −112 | −95 | −85 | +1 | −13 | −10 | −31 | g2a8 | −370 | −439 | −434 |

At the exact flagged position (G13:crit, "before 36.Qg2") the engine's completed search is **−1 cp at
d16** vs the auditor's static reconstruction **−115** and SF19 **−389**: the search *improves on its own
static eval by +114 cp* on a line that is lost by force.

### 3.2 MultiPV d16 (White POV; fresh TT)

| pos | mp1 | mp2 | mp3 |
|---|---|---|---|
| G13:P | **−7 b6b7** | −18 b6c6 | −51 b6b8 |
| G13:crit | −30 b7g2 | −559 b7a8 | mate-in-9 for Black g1g2 (Rg2) |

Two facts: (i) at G13:P the engine ranks the losing 35.Qb7 first (−7) and SF's 35.Qb8 third (−51) while
SF19 scores Qb8 −66 and Qb7 −361 — so the move choice follows from a 340 cp mis-scoring of the Qb7 line;
(ii) none of the three candidate moves at G13:crit is scored anywhere near the truth (−30 vs −389 for the
best one; note MultiPV's mp1 here is −30 where single-PV d16 says −1 — a further 29 cp of window sensitivity).

### 3.3 Ablations at G13:crit (d12 / d16, White POV)

| knob | d12 | d16 |
|---|---|---|
| default | −25 (Qg2) | −1 (Qg2) |
| no_rfp | −17 | −27 |
| no_fut | −37 | −1 |
| no_see | −50 | −18 |
| see_tight | −33 | −13 |
| less_lmr | −7 | −1 |
| lmr_half | −17 | −5 |
| lmr_more | −18 | −12 |
| nmp0 | −16 | −5 |
| wide_asp | −23 | −6 |
| all_lenient | −1 | −14 (2.70 M nodes, 5.9 s) |

**No knob rescues G13:crit.** The failure is beyond the horizon of the selective tree and the net does
not flag the resulting structure. (Same at G13:P: every ablation stays between −1 and −69.)

### 3.4 Where the line breaks: walking SF19's refutation ply by ply

SF19 PV at G13:crit: `Qg2 Qxe3 Qa8+ Kh7 h4 e5 fxe5 f5 exf6 Qe6 Qg2 Rxg2 Kxg2 Qe2 Kh1 Qf3 Rg2 Qf6`.
For each prefix k: Python static (White POV) and our fresh search at d12/d16.

| k | last move | static | our d12 | our d16 | comment |
|---|---|---|---|---|---|
| 0 | — | −115 | −25 | −1 | root (truth −389) |
| 1 | Qg2 | −43 | −47 | −19 | |
| 2 | Qxe3 | −67 | +1 | −10 | White now a pawn down w/ exposed K |
| 3 | Qa8+ | −107 | −16 | −4 | |
| 4 | Kh7 | −112 | −23 | −2 | |
| 5 | h4 | −188 | −33 (Rc2) | −16 (Rc2) | **SF: 38…e5!; engine plays …Rc2** |
| 6 | **e5!** | −118 | 0 (fxe5) | 0 (fxe5) | engine sees nothing |
| 7 | fxe5 | −122 | −240 (f5) | −257 (f5) | **it sees …f5 the moment it is on the board** |
| 8 | f5 | −58 | −229 (exf6) | −280 (exf6) | |
| 9 | exf6 | −24 | −217 (Qe6) | −284 (Qe6) | |
| 10 | Qe6 | +29 | −209 (Qg2) | −263 (Qg2) | static is +29 — net blind to …Qe2/Qf3 |
| 11 | Qg2 | +41 | −217 (Rxg2) | −225 (Rxg2) | |
| 12 | Rxg2 | −467 | −242 (Kxg2) | −238 | |
| 14 | Qe2 | −238 | −267 | −440 | |
| 18 | Qf6 | −256 | −244 | −368 | |

The engine fully understands the position once `…e5` and `…f5` are on the board (k=7: −240/−257 at d12/d16
vs −118 static). The whole miss is the two quiet pawn moves `…e5!, …f5!` and the queen lift `…Qe6`
(3 consecutive quiet moves). Dedicated probes:

* **K5** (after 38.h4, Black to move) `Q7/5ppk/4p3/7p/P1P2P1P/4q1P1/3r4/6RK b - - 0 38`:
  default d12/d14/d16/d18 = −33 (Rc2) / −34 (Rd4) / **−16 (Rc2)** / −19 (Qd3); `…e5` first appears at
  **d20 = −219** (7.08 M nodes, 11.1 s), d22 = −244. `all_lenient` at d16 finds `e6e5` (−212, PV
  `e5 fxe5 f5 exf6 Qe6 Qg2 Rxg2 Kxg2 Qf6 …`). No single knob does: lmr_half −20 (Qb3), less_lmr −9 (Qb3),
  nmp0 −7 (Ra2), no_rfp −1 (Rc2), wide_asp −27 (Rd4), MultiPV3 −12/−1/−1 (Rc2/Ra2/Rd4).
  **SF19 at K5: d12 −197 (…e5), d16 −461, d20 −476.**
* **K6** (after 38…e5, White to move) `Q7/5ppk/8/4p2p/P1P2P1P/4q1P1/3r4/6RK w - - 0 39`:
  default d12/d14/d16/d18 = **0 / −1 / 0 / +1** with PV
  `fxe5 Rd4 Qg2 Rc4 Rf1 Rxg4 Qc2 Kh6 Qc6 Rg6 Qf3 Rg3 Qf4+ Kh7 Qxe3 Rxg3` — a hallucinated line in which
  Black shuffles the rook (Rd4, Rc4, Rxg4, Rg6, Rg3) and allows the queen trade. Truth: SF19 K6 d12 = −358
  (PV `fxe5 f5 exf6 Qe6 Qg2 Rxg2 Kxg2 Qf6 …`), d16 = −443. Our **MultiPV=3 d16 gives −292 with the correct
  PV**; forced child `K6 + fxe5` d15 = **−224**; `TuneLmrScale=512` d16 = **−254** (correct PV);
  `TuneNmp=0` d16 = **−277** (correct PV). Root says 0, child says −224 → **+224 cp inconsistency**.

So the primary search defect here is that `…e5`/`…f5` are under-searched (quiet moves, heavily reduced; LMR
and NMP both implicated), and on top of that the root's score for the PV path is not even consistent with
its own child. The net contributes a second layer: at k=10 (after `…Qe6`) static reads **+29** where the
truth is about −350; the net does not know that a queen on e6 with Rd2 against Qa8/Rg1/Kh1 is winning.

### 3.5 Classification — G13

* **(b) horizon / tactical miss, quiet-move selectivity**: SF19 depth 12, us depth 20 (and then only −219 vs
  −461). The motif is 3 consecutive quiet moves; the engine's reductions push it ~8 plies deeper.
* **(c) over-pruning is a contributing cause** (all_lenient at d16 finds `…e5`; lmr_half/NMP0 fix the K6
  root score), but no single knob suffices at K5.
* **(a) static-eval blindness** in the resulting position: −118 static at K6, −67 at after_Qxe3, +29 at k=10
  against −350…−450 true. Fixing search alone would still leave the line under-scored by ~2 pawns.
* **(e) depth/time**: our blitz depth is 13–15 (0.2–0.4 s/move) against SF19's 17–23; the default engine
  only solves K5 at depth 20 (11 s).

---

## 4. GAME 25 (round 13) — 24.Ne1? and the 25.c5?? blunder

FEN before 24.Ne1 (G25:P): `3qr1k1/2b2ppp/p6r/3pn3/P1PQb3/4PNP1/1B2BP1P/R4RK1 w - - 3 24`
FEN before 25.c5 (G25:crit): `3qr1k1/5ppp/pb5r/3pn3/P1PQb3/4P1P1/1B2BP1P/R3NRK1 w - - 5 25`
PGN annotations: 24.Ne1 `+0.14/14`; 24…Bb6 (SF19) `+3.32/18`; 25.c5 `+1.39/13`; 25…Bxc5 (SF19) `+3.64/16`;
26.Qxe5 `−1.87/16`; 26…Rxe5 (SF19) `+3.59/17`.

### 4.1 Depth curve (White POV cp)

| pos | d1 | d4 | d8 | d12 | d14 | d16 | d18 | best@18 | SF19 d12 | SF19 d16 | SF19 d20 | SF19 d22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G25:P | +33 | +162 | −71 | −1 | **+58** | −14 | −36 | d4d1 | −75 | −95 | −88 | −77 (Qd1) |
| G25:after_our | −52 | −178 | +1 | −1 | +7 | +10 | +22 | d8h4 | −50 | −134 | −341 | −366 (…Bb6) |
| G25:crit | +67 | +74 | −103 | **+35** | **+52** | **+78** | −174 | c4c5 | −14 | +66 | **−328** | −352 (Qxe5) |
| G25:after_c5 | +36 | +165 | −131 | −181 | −180 | −194 | −198 | b6c5 | −27 | +101 | −420 | −393 (…Bxc5) |

Notes:
* G25:P best moves: d8 −71 f3d2, d10 −36 f3d2, **d12 −1 f3e1, d14 +58 f3e1**, d16 −14 d4d1, d18 −36 d4d1.
  The game move 24.Ne1 was chosen at depth 14 (+58 fresh / +14 in-game). At depth 16 the engine already
  switches to Qd1 — SF19's move. So 24.Ne1 is a depth-14 artefact; 24.Ne1 still has to be scored ≤ 0 at d14.
* G25:crit is the flagged position: static **−52**, root search d12/d14/d16 = **+35/+52/+78** — every
  iteration claims White is better and picks `c5`; SF19 needs until d20 to say −328, but *our child search
  of c5 already says −181 at d12* (see the consistency table). At d18 the root finally flips to −174 with a
  correct PV (`c5 Bxc5 Qxe5 Rxe5 Bxe5 Qc8 …`) — 7–8 plies too late for `15+0.15`.
* After 25.c5 the engine *does* see Bxc5 when searched from that position (−181 … −198), so there is no
  blindness about the bishop capture; it is the root's evaluation of the `c5` branch that is inflated.

### 4.2 MultiPV d16 and ablations at G25:crit (White POV)

MultiPV d16: mp1 **+117 c4c5**, mp2 −167 d4e5 (**SF's move, −328**), mp3 −386 d4c3. The engine prefers the
losing c5 over Qxe5 by 284 cp on its own numbers.

| knob | d12 (White) | d16 (White) | d16 best | nodes d16 | t d16 |
|---|---|---|---|---|---|
| default | +35 | **+78** | c4c5 | 339 k | 1.05 s |
| no_rfp | +18 | **−189** | c4c5 | 1.15 M | 1.48 s |
| no_fut | +18 | +122 | c4c5 | 349 k | 0.48 s |
| no_see (200/80) | +21 | +116 | c4c5 | 427 k | 0.55 s |
| see_tight | +95 | +85 | c4c5 | 443 k | 1.56 s |
| less_lmr (−1024) | −8 | **−197** | c4c5 | 1.61 M | 2.76 s |
| lmr_half (512) | −2 | **−150** | c4c5 | 1.46 M | 2.28 s |
| lmr_more (1536) | +10 | +107 | c4c5 | 232 k | 0.24 s |
| nmp0 | +17 | **−189** | c4c5 | 2.04 M | 2.98 s |
| wide_asp (200) | +82 | **−135** | **d4e5** | 2.35 M | 3.34 s |
| all_lenient | **−161** | **−193** | (d4e5 @d12) c4c5 | 3.55 M | 5.37 s |

Reading: the +78 is produced by the combination of RFP + LMR + NMP + the narrow root window. Each of
RFP-off, LMR-half, NMP-base-0 and — notably — **widening the aspiration window alone** pulls the score down
by 190–260 cp; `TuneAsp=200` also changes the selected move to Qxe5, matching SF19. That is the signature of
a score-propagation defect (window-dependent), not of a missing evaluation feature.

### 4.3 Root-vs-child consistency (White POV cp; fresh TT each search)

`mismatch = root_score(P,d) − root_score(P+bestmove, d−1)`; sound alpha-beta should be ≈ 0.

| position | d | root | best | child (d−1) | mismatch |
|---|---|---|---|---|---|
| G25:crit | 12 | +35 | c4c5 | −184 | **+219** |
| G25:crit | 14 | +52 | c4c5 | −160 | **+212** |
| G25:crit | 16 | +78 | c4c5 | −181 | **+259** |
| G25:after_c5 | 12 | −181 | b6c5 | −180 | −1 |
| G25:after_c5 | 16 | −194 | b6c5 | −180 | −14 |
| G25:P | 14 | +58 | f3e1 | +4 | +54 |
| K6 (G13) | 14 | −1 | f4e5 | −217 | **+216** |
| K6 (G13) | 16 | 0 | f4e5 | −224 | **+224** |
| G13:crit | 16 | −1 | b7g2 | −17 | +16 |
| G13:after_our | 12 | −19 | d3d2 | −96 | +77 |
| G30:P | 14 | −53 | a8c8 | −104 | +51 |
| G30:P | 16 | −75 | a8c8 | −43 | −32 |
| G30:after_our | 12 | −58 | f3g3 | −116 | +58 |
| G30:after_our | 16 | −31 | h2h4 | −90 | +59 |
| G30:crit | 16 | +162 | d1d5 | +152 | +10 |

Sample of 18 arbitrary middlegame positions from the same match (ply 40, d12, same harness,
`sample_consistency.py`): only 1/18 exceeded 60 cp (mean |Δ| 18, max 67). **The inconsistency is not
global noise; it concentrates in the sharp positions that decide games.**

### 4.4 Single-PV vs MultiPV=3 (same position, depth 16, same Hash)

| position | single-PV best (White POV) | MultiPV=3 entries (White POV) |
|---|---|---|
| G25:crit | c4c5 **+78** | c4c5 **+117**, d4e5 −167, d4c3 −386 |
| G30:P | a8c8 **−75** | f8c8 +30, a8c8 **+152**, Qd6 +172 |
| G13:crit | b7g2 −1 | b7g2 −30, b7a8 −559, Rg2 −9 |
| G30:crit | d1d5 +162 | d1d5 +141, Qh5 −46, Qg2 −110 |
| G25:P | d4d1 −14 | d4d1 −14, Ne5 −155, Ne1 −165 |
| G13:P | b6b7 −7 | b6b7 −7, Qc6 −18, Qb8 −51 |

Same move, same depth, same TT size, scores differ by up to **227 cp** (G30:P a8c8: −75 vs +152).

### 4.5 Classification — G25

* **(c) over-pruning + unsound windowed score propagation.** The move the game punished (25.c5) is scored
  +78 at the root and −181 by the root's own child search; root-child mismatch 212–259 cp at d12–d16.
  RFP-off, LMR-half, NMP-0 and wide-aspiration each move the score by 2 pawns, and the wide window changes
  the best move to SF's Qxe5.
* **(b) depth**: even a sound search needs ≈ d18–20 for the true magnitude (−328 SF19); blitz delivered
  d13–14. The chain 25.c5 Bxc5 26.Qxe5 Rxe5 27.Bxe5 requires seeing that the "won" knight on e5 is defended
  by the Re8 and that Bxc5 uncovers an attack on d4.
* **(a) not the main cause**: static eval at G25:crit is −52, directionally right; the error is all in search.
* **(d) not a qsearch/SEE defect**: from `after_c5` the engine sees `…Bxc5` correctly at d12 (−181).
* **(e) minor**: 24.Ne1 was played at d14 while d16 prefers Qd1.

---

## 5. GAME 30 (round 15) — 19…Rac8? (engine Black)

FEN at P: `r4rk1/2qn1pp1/p3p2p/3n2b1/Np2B3/1P3Q2/PBP2P1P/1K1R2R1 b - - 1 19`
PGN annotations: 19…Rac8 `+0.79/14`; 20.h4 (SF19) `+2.51/18`; 20…Bf6 `+1.07/12`; 21.Rxd5 (SF19) `+2.91/17`;
21…Bxb2 `−1.47/15`; 22.Rxd7 (SF19) `+2.81/16`.

### 5.1 Depth curve (White POV cp)

| pos | d1 | d4 | d8 | d12 | d14 | d16 | d18 | best@18 | SF19 d12 | SF19 d16 | SF19 d22 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G30:P | −99 | +10 | −106 | −55 | −53 | **−75** | **+58** | **f8c8** | +71 | +81 | +83 (f8c8) |
| G30:after_our | +17 | −41 | +9 | −58 | −48 | −31 | −29 | h2h4 | +220 | +222 | +321 (h4) |
| G30:crit | −104 | −121 | −75 | +150 | +159 | +162 | +158 | d1d5 | +276 | +278 | +303 (Rxd5) |
| G30:after_bxb2 | +176 | +156 | +154 | +169 | +163 | +164 | +182 | d5d7 | +264 | +268 | +337 |

Reading:
* G30:P: static −68 White (SF +72: net error ≈ 1.4 pawns). Search direction only flips at **d18** (+58,
  best …Rfd8). In-game depth 14 gave …Rac8 at +79 Black (fresh d14 −53 White — same move, both "black
  better" in the engine's own terms, but the sign of the truth is the opposite).
* G30:after_our: static −68 White vs SF +222 — **net blind by ~3 pawns** on White's attack; search repairs
  only to −31.
* G30:crit (after 19…Rac8 20.h4 Bf6): static **−60** vs SF **+278**; our search +150…+162; every ablation
  stays inside +124…+186 (`lmr_more` best at +186). That is pure **(a) static-eval blindness** — no pruning
  knob and no depth moves it toward SF. After 21…Bxb2 old material is settled and both see +1.6/+2.6.

### 5.2 MultiPV d16 and ablations at G30:P (Black to move; converted to White POV)

MultiPV d16: **f8c8 +30**, a8c8 **+152**, d6(Q) +172 (White POV). Single-PV d16: a8c8 **−75**, best a8c8.
The correct move is in the MultiPV list, scored sanely; the single-PV root scores the same move 227 cp apart
and prefers it.

| knob | d12 (White POV) | d16 (White POV) | d16 best | nodes d16 | t d16 |
|---|---|---|---|---|---|
| default | −55 | **−75** | a8c8 | 833 k | 2.09 s |
| no_rfp | −82 | −77 | a8c8 | 1.95 M | 3.14 s |
| no_fut | −36 | +1 | d7f6 | 741 k | 1.47 s |
| no_see (200/80) | −12 | **+33** | **f8c8** | 1.38 M | 2.28 s |
| see_tight | −75 | −44 | a8c8 | 1.24 M | 2.13 s |
| less_lmr (−1024) | −16 | **+53** | **f8c8** | 1.67 M | 2.30 s |
| lmr_half (512) | −67 | **+68** | **f8c8** | 3.14 M | 4.63 s |
| lmr_more (1536) | −49 | −46 | a8c8 | 457 k | 0.51 s |
| nmp0 | −25 | −57 | a8c8 | 1.50 M | 2.23 s |
| wide_asp (200) | −74 | −3 | a8c8 | 1.04 M | 1.35 s |
| all_lenient | **+68** | **+68** | **f8c8** | 3.45 M | 4.17 s |

**LMR (reduction scale) is the knob that repairs G30:P**: halving the LMR table gives the right move and a
score of **+68 White** vs SF19 +72. `no_see` (lenient SEE) and `all_lenient` also produce …Rfd8.
`lmr_more` (more LMR) makes it worse. Node cost of `lmr_half` here is ~3.8× (3.14 M vs 0.83 M) — so the fix
must be targeted (e.g. LMR table shape, reduction cap, which quiet moves are exempt) rather than wholesale.

### 5.3 Classification — G30

* **(c) over-pruning (LMR)**: default d16 picks …Rac8; LMR half → …Rfd8 correct move + correct sign.
* **(a) static-eval blindness** in the resulting positions: −68 static where SF says +222, −60 where SF says
  +278. No knob fixes that; it is a net/feature problem (attack, king safety, the e4/d5 bind).
* **(b) depth**: the engine only flips to …Rfd8 at d18 fresh; game reached d14.
* **(e) minor**: 19…Rac8 chosen at d14 (0.391 s); 20…Bf6 at d12 (0.245 s).

---

## 6. Root cause summary (classified)

| # | Class | Where proven | Magnitude | Knob that repairs it |
|---|---|---|---|---|
| 1 | **(c) search soundness: window-dependent score / PVS–aspiration–LMR re-search inconsistency** | G25:crit (root +78 vs child −181, mismatch +259); K6 (0 vs −224, +224); single-PV vs MultiPV 227 cp at G30:P | 220–260 cp mis-scoring in the positions that decided G25 and G13 | `TuneAsp=200` (+move change), `TuneLmrScale=512`, `TuneRfp=200`, `TuneNmp=0` each partially; not one knob universally |
| 2 | **(c) LMR over-reduction of quiet improving moves** | G30:P (…Rac8→…Rfd8 at +68 with LMR scale 512); K6 (LMR half → −254, correct PV); G25:crit (LMR half → −150) | the whole move choice at G30 and the score at G25/K6 | `TuneLmrScale=512`; cost 1.5–3.8× nodes |
| 3 | **(a) static-eval blindness (Deep4L v1 net)** | G30:after_our −68 vs +222; G30:crit −60 vs +278; G13:after_Qxe3 −67 vs −434; G13 k=10 +29 vs −350 | 2–3.5 pawns in attacker/king-exposed structures | none (weights); v2 net in training |
| 4 | **(b) quiet-move horizon: 3-move pawn/queen manoeuvres need 16–20 plies** | G13:crit/K5/K6: SF d12 vs us d20 for `…e5! f5! Qe6!`; G25:crit: SF d20 for the Bxc5/Qxe5 refutation | ~8 plies at equal depth in that structure | all_lenient at d16 (cost 2.7 M nodes) |
| 5 | **(e) depth/time budget at 15+0.15** | depth 13–17 per move; G13 35.Qb7 at d13/0.204 s, G25 25.c5 at d13/0.644 s, G30 19…Rac8 at d14/0.391 s | 1–2 plies per extra ~0.3 s; K5 needs d20 = 11 s | net speed (Pairwise1L) / move-time allocation |
| 6 | **(d) qsearch/SEE** | not a cause in these games: after_c5 handled correctly at d12 (−181); SEE-off changes little | — | — |

Also worth noting: the engine's `correct_eval` (4-table CorrHist, each entry capped at ±64 cp, summed over
pawn/non-pawn×2/continuation) can move the searched static eval by up to ±256 cp relative to the raw net
value; it is history/TT-dependent and is applied *before* the pruning comparisons, so it is a plausible
source of window-dependent pruning decisions and of in-game vs fresh-search differences (e.g. 25.c5 +139
in-game vs +78 fresh). Not separable with the current UCI knobs; flagged for the lead as a suspect.

---

## 7. Testable hypotheses, ranked by expected Elo gain

| rank | hypothesis | predicted effect | test |
|---|---|---|---|
| H1 | **Fix the unsound score propagation** (root aspiration loop / PVS re-search after LMR / TT-refined `eval` used as pruning baseline). Add an invariant test: `|root_score(P,d) − (−root_score(P+m, d−1))| ≤ 60 cp`, and `|single-PV − MultiPV| ≤ 50 cp` for the same move. | removes 220–260 cp mis-scorings; directly changes 25.c5 (G25) and the K6/K5 evaluation of the G13 line. Highest: no node cost, pure defect. | regression cases `g25_crit_root_child_consistency`, `g13_k6_after_e5_score`, `g30_p_singlevs_multipv_consistency`; sweep 30–50 sharp PGN positions with the consistency scanner. |
| H2 | **LMR re-tune (shape/cap/exemptions) at EvalScale=250**: the reduction is over-aggressive for quiet pawn/queen moves; halving the table makes G30:P choose SF's move (+68 White, SF +72) and moves K6 (−254) and G25:crit (−150) strongly toward the truth. Look at the table values, the `cut_node` / `not improving` penalties (+1 ply each), the `depth ≤ 8` no-prune cases, and whether PV nodes should get −1 ply at all. | G30-class move choices fixed; G25/G13 scores −150…−250. Cost: 1.5–3.8× nodes if done globally, so target it. | `g30_p_bestmove_rfd8`, `g13_k6_after_e5_score`, `g13_k5_find_e5`; then 60-game `5+0.05` / equal-node duels (v03i base). |
| H3 | **Re-align the cp-calibrated pruning margins with the 250 scale, one knob at a time** (RFP first: `TuneRfp=200` flips G25:crit from +78 to −189; note the earlier *joint* `TuneRfp=20;Fut=28;FutDepth=24` experiment was −29 Elo, so do single-knob 60-game duels, not a bundle). | removes the systematic "optimistic in bad positions" bias created by a 4×-compressed eval against unscaled margins. | regression `g25_crit_c5_root_score`; duel each of `TuneRfp`, `TuneFut`, `TuneSeeQuiet/Noisy`, `TuneNmp`, `TuneAsp`. |
| H4 | **Static-eval blindness in attack/king-exposure structures** (G30 after Rac8 `−68` vs `+222`; G13 after Qxe3 `−67` vs `−434`). The v2 net (800 SB, WDL 0.75) is the intended fix; until then check whether the training data covers these sharp king-safety positions. The material-complexity factor is not the cause (G30:P npm=56 → ×1.023; G13:crit npm=28 → ×0.914, i.e. the wrong direction if anything). | closes a 2–3 pawn static error that no search knob repairs; also improves move ordering and pruning base everywhere. | regression `g30_crit_score_white`, `g30_after_rac8_white_winning`; evaluate v2 vs v1 on the static eval of the 13 positions in §2. |
| H5 | **Depth/speed**: 539 ns/eval is spent on a 15 MiB net; Pairwise1L-1024 (~269 ns) doubles depth at fixed time; also stop moving at depth 12–13 with 2–3 s of the nominal budget unspent on critical positions (35.Qb7 at 0.204 s). | +1–2 plies; K5 needs d20 (currently 11 s), but G30/G25 only need +2–4 plies. | NPS probe, then `15+0.15` re-run. |
| H6 | **Move-time allocation** on positions with big score swings between iterations (`grid` instability): when depth d's score jumps > 150 cp from d−1, extend. | avoids the G25 25.c5-style "committed at d13 while d18 says −174" case. | replay the 3 positions with a time-management mock. |

Why this order: H1 is a defect with zero node cost and explains the two worst blunders; H2 is the single
knob that fixes the G30 move choice and the K6/G25:crit scores; H3/H4 address the remaining bias; H5/H6
buy depth, but depth without H1/H2 just gets the wrong score faster (K5 at d18 = −19 still misses `…e5`).

---

## 8. Regression cases

Written to `docs/research/forensics-cases.json` (12 cases; fields `name, fen, moves_before, our_move,
expected_sign, expected_depth, note` plus machine-readable `check`, `observed_2027-01-01`, `truth_sf`, `game`).

| # | name | assertion (White POV) | observed now | truth |
|---|---|---|---|---|
| 1 | `g25_crit_c5_root_score` | root d16 ≤ −100 | +78 (c4c5) | −328 (SF d20) |
| 2 | `g25_crit_root_child_consistency` | mismatch ≤ 60 cp at d12–16 | +219/+212/+259 | 0 |
| 3 | `g25_p_no_ne1_at_depth14` | d14 best ≠ f3e1 and score ≤ 0 | +58 f3e1 | −77, best d4d1 |
| 4 | `g13_forced_qb7_lethal` | forced `b6b7` at d18 ≤ −150 | −18 | −361…−412 |
| 5 | `g13_crit_score_white` | root d16 ≤ −200 | −1 | −389 |
| 6 | `g13_after_qxe3_score_white` | root d16 ≤ −250 | −10 | −439 |
| 7 | `g13_k5_find_e5` | d16 best = e6e5 and ≤ −150 | −16, d2c2 | −461, …e5 |
| 8 | `g13_k6_after_e5_score` | d16 ≤ −150 and mismatch ≤ 60 | 0, mismatch +224 | −443 |
| 9 | `g30_p_bestmove_rfd8` | d16 best ≠ a8c8 and white ≥ 0 | −75, a8c8 | +81, f8c8 |
| 10 | `g30_p_singlevs_multipv_consistency` | \|single − MP3\| on a8c8 ≤ 50 | 227 | 0 |
| 11 | `g30_after_rac8_white_winning` | root d16 ≥ +120 | −31 | +222 |
| 12 | `g30_crit_score_white` | root d16 ≥ +200 | +162 | +278 |

Each case also documents the knobs that pass it today (all_lenient, lmr_half, nmp0, wide_asp, no_rfp) so the
lead can check a fixed build against the same table. A minimal harness: parse JSON, for each case spawn the
engine once (`ucinewgame`, `setoption` from `meta.engine`), run `go depth expected_depth`, convert `score cp`
to White POV, apply `check` (root_score / root_bestmove / forced_move_score / root_child_consistency /
singlevs_multipv_consistency). All 12 currently fail.

---

## 9. Reproduction

```powershell
cd C:\Users\Affan\Documents\Hackathon
python bench_logs\forensics\build_positions.py        # PGN replay -> positions.json (FENs + move history)
python bench_logs\forensics\static_positions.py       # exact static evals -> results_static.json
python trainer\verify_weights.py weights\nnue_big_deep.bin   # startpos_cp = 41 (validation anchor)
python bench_logs\forensics\main_probe.py curve       # d1..d18 curves -> results_curve.json   (~60 s)
python bench_logs\forensics\main_probe.py multipv     # MultiPV 3 at d10/12/16                 (~40 s)
python bench_logs\forensics\main_probe.py ablate      # 11 knob configs x d12/d16            (~90 s)
python bench_logs\forensics\main_probe.py sf          # Stockfish19 reference curves          (~90 s)
python bench_logs\forensics\line_probe.py G13_SF_PV 12,16     # ply-by-ply static vs search
python bench_logs\forensics\k6_probe.py               # K6 root vs child vs MultiPV vs knobs
python bench_logs\forensics\k5_probe.py               # K5 knobs; all_lenient finds ...e5
python bench_logs\forensics\k5_deep.py                # K5/K6 at d20/d22
python bench_logs\forensics\consistency.py            # root-vs-child mismatch table
python bench_logs\forensics\sample_consistency.py     # 18-position quiet-middlegame control sample
python bench_logs\forensics\sf_k56.py                 # SF19 on K5/K6
python bench_logs\forensics\hash_probe.py             # Hash 1/8/64/256 sensitivity
python bench_logs\forensics\tables.py                 # all White-POV tables -> tables.txt
```

Helper files created under `bench_logs\forensics\` (gitignored dir): `uci_harness.py`, `static_eval.py`,
`extract_games.py`, `dump_games.py`, `games_detail.py`, `games.json`, `games_dump.txt`, `build_positions.py`,
`positions.json`, `static_positions.py`, `main_probe.py`, `show_curves.py`, `tables.py`, `tables.txt`,
`curves.txt`, `sf.txt`, `ablate.txt`, `line_probe.py`, `line_G13_SF_PV.json`, `k6_probe.py`, `k5_probe.py`,
`k5_deep.py`, `consistency.py`, `sample_consistency.py`, `sf_k56.py`, `hash_probe.py`, `gen_cases.py`,
`results_*.json`, `test_harness.py`.

## 10. Caveats

* Depth-limited analysis (≤ 22) on a noisy 4-core box; node counts/time are indicative, scores are exact
  (deterministic across repeats — identical node counts on repeated searches).
* SF19's own eval is depth-unstable here (G25:crit d18 +79 → d20 −328), so "truth" is the d20–d22 value.
* The auditor's "35.Qb7 Rd2" line is 35.Qb7 35…Rd2 as a pair; the game actually had 34…Qe2 before it.
* Root-child consistency as defined (child at d−1) ignores LMR-induced differences at the root's own move;
  a mismatch of ≤ ~50 cp is treated as noise (quiet-position control sample: mean 18, max 67).
* The CorrHist `correct_eval` layer and the TT-based `refined` eval are not switchable via UCI; the
  attribution of H1 between the aspiration/PVS re-search logic, the TT-refined pruning baseline and the
  CorrHist update is a hypothesis the lead can separate by instrumenting a build (`-D` or a debug print of
  root-move scores at each depth).
