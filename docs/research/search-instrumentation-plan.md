# Search instrumentation + node-efficiency programme

Author: search-intelligence subagent. Date: 2027-01-01. Read-only on code; this file is the only artefact.
Everything below marked **[measured]** was produced on this box today with the shipped `bench_logs\uci_v03i.exe`
+ `weights\nnue_big_deep.bin` (1T, Hash 64 MB, single-threaded ⇒ node counts are deterministic) and
`C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe` (1T, Hash 64 MB).

---

## 0. Headline: the 2.5× node gap in the brief is measured at the WRONG EvalScale

`HANDOFF.md` §2 and the brief both quote `mid8` d16 `128,394` / d18 `337,220` as "ours vs SF19". Those two
numbers are the **EvalScale=1000** figures. Re-measured today at the shipped default (EvalScale=250):

| mid8, 1T, Hash 64 | nodes | vs SF19 |
|---|---|---|
| SF19 d16 | 53,575 | 1.00× |
| SF19 d18 | 130,423 | 1.00× |
| ours, EvalScale **1000** d16 | 128,394 | 2.40× |
| ours, EvalScale **1000** d18 | 337,220 | 2.59× |
| ours, EvalScale 500 d16 / d18 | 454,217 / 734,427 | 8.5× / 5.6× |
| ours, EvalScale 333 d16 / d18 | 627,593 / 1,365,772 | 11.7× / 10.5× |
| **ours, EvalScale 250 (default) d16 / d18** | **241,656 / 892,828** | **4.51× / 6.85×** |

Six-position fixed-depth total (`node_compare.py` positions, `go depth N`, 1T, Hash 64) **[measured]**:

| position | ours d16 | SF19 d16 | ratio | ours d18 | SF19 d18 | ratio |
|---|---|---|---|---|---|---|
| startpos | 408,711 | 75,655 | 5.40× | 1,089,860 | 112,909 | 9.65× |
| kiwipete | 1,060,042 | 250,945 | 4.22× | 2,074,469 | 516,083 | 4.02× |
| mid8 | 241,656 | 53,575 | 4.51× | 892,828 | 130,423 | 6.85× |
| mid_caro | 330,154 | 138,176 | 2.39× | 890,740 | 259,921 | 3.43× |
| tactical | 376,724 | 131,821 | 2.86× | 1,247,057 | 315,888 | 3.95× |
| endgame | 3,004,805 | 277,140 | **10.84×** | 6,525,725 | 349,024 | **18.70×** |
| **TOTAL** | **5,422,092** | **927,312** | **5.85×** | **12,720,679** | **1,684,248** | **7.55×** |

Two things follow, and they set the tone of the whole programme:

1. **The gap is ~4.5–7.5×, worst in the endgame (10.8×/18.7×), not 2.5×.** Anything measured against the
   "2.5×" baseline (including "we are only 300 Elo behind at blitz") is comparing the current search against
   the wrong reference.
2. **The main driver is EvalScale=250**, i.e. the eval is now 0.25× the net output while every pruning margin
   is a fixed number of cp. At 250 the selective mechanisms mostly stop firing. That is why it plays +160 Elo
   *and* costs 4× the nodes. The fix is not "revert the scale" (measured: that loses 160 Elo) — it is to give the
   search margins that are consistent with the eval in use (§4, E2).

---

## 1. Code-level audit (what the code actually does today)

Format: **finding — file:lines — why it costs nodes**. Ordered by expected node impact.

### A1. Root aspiration: fixed window, no depth backoff, no fail cap, per-move not per-depth
`search.rs:1247` `base_asp = tune.asp(16) + aspiration_offset`; window built at `search.rs:1282-1293`
(`prev_sc ± base_asp` for top-K root moves only); re-search loop `search.rs:1297-1333`: on fail-low
`beta=(alpha+beta)/2; delta += delta/2+5; alpha = sc-delta` (`1312-1315`), on fail-high only
`beta = sc+delta` (`1316-1318`). The loop is unbounded and **every re-search runs at the full `depth-1`
again**. Compare the SF17 shape (read for structure, not copied): window is centred on a running
*average* score with a score-dependent width `5 + avg²/13424`, and each re-search runs at
`max(1, rootDepth - failedHighCnt - 3*(searchAgainCounter+1)/4)` — a repeated fail-high makes the re-search
*shallower*, which is exactly the property we lack.

**[measured] the symptom**: `TuneAsp` sweep on mid8 d18:

| TuneAsp | d18 nodes | root score d17 → d18 |
|---|---|---|
| 4 | 665,087 | +4 → +3 |
| 8 | 354,650 | +8 → +11 |
| **16 (default)** | **892,828** | **−17 → +11** |
| 32 | 506,361 | +3 → −5 |
| 64 | 367,030 | +6 → −7 |
| 200 (≈ no aspiration) | 432,867 | −16 → −16 |

Node count varies **2.5× with aspiration width alone**, non-monotonically, and the root score jumps 28 cp
between consecutive iterations at the default. That is thrash, not search.

### A2. Every pruning margin is written in full-cp but compared against a 0.25×-scaled eval
The single scale point is `nnue.rs:1746` (`eval_scale: 250`) applied at `nnue.rs:1849/1852/1857`
(`(scale_nnue_eval(...) * eval_scale) / 1000`). Margins that were tuned against the old PST scale and were
never re-derived:

| mechanism | site | margin |
|---|---|---|
| RFP | `search.rs:626-631` | `eval − 75*(depth − improving) ≥ beta`, `depth ≤ 8` |
| Razoring | `search.rs:634` | `eval + 250*depth ≤ alpha`, `depth ≤ 3` |
| NMP reduction | `search.rs:652` | `r = 3 + depth/4 + min((eval−beta)/200, 3)` |
| ProbCut beta | `search.rs:699` | `beta + 180 − 40*improving` |
| ProbCut SEE gate | `search.rs:704` | `(pc_beta − eval).max(1)` |
| Futility (skip-all-quiets) | `search.rs:837` | `eval + 110 + 95*depth ≤ alpha`, `depth ≤ 7` |
| SEE noisy | `search.rs:850` | `−20*depth²` |
| SEE quiet | `search.rs:855` | `−60*depth` |
| Singular beta | `search.rs:890` | `entry.score − 2*depth` |
| SE double / triple | `search.rs:912-921` | `s_beta − 200` (depth≥10, non-PV) / `s_beta − 25` |
| do-deeper / do-shallower | `search.rs:987-988` | `+40 + 2*new_depth` / `+new_depth` |
| aspiration | `search.rs:79` | 16 |

**[measured] how much each is worth in nodes at mid8 d18 (default 892,828):**

| knob | value | nodes | ratio |
|---|---|---|---|
| default | — | 892,828 | 1.00 |
| TuneRfp | 20 (more aggressive) | 296,454 | 0.33 |
| TuneRfp | 110 (less aggressive) | 1,069,755 | 1.20 |
| TuneNmp | 4 | 462,886 | 0.52 |
| TuneFut / TuneFutDepth | 160 / 140 | 546,190 | 0.61 |
| TuneFut / TuneFutDepth | 0 / 0 (off) | 628,219 | 0.70 |
| TuneLmrScale | 1280 | 446,051 | 0.50 |
| TuneLmrScale | 1536 | 210,721 | 0.24 |
| TuneSeeNoisy | 0 / 80 | 380,093 / 705,405 | 0.43 / 0.79 |
| **TuneSeeQuiet** | **0 / 60 / 200** | **892,828 / 892,828 / 892,828** | **1.00 — inert** |

At scale 250 the default RFP fires so rarely that Rfp=20 cuts 67% of the tree; the whole "engine" of
selectivity is idling. Note the same table explains the EvalScale sweep in `EXPERIMENT_LOG.md` 020/021
(333/500/1000 each have *fewer* nodes and *less* Elo): a lower eval = fewer prunings = more search = more Elo
up to a point. That is a workaround for A2, not a solution to it.

### A3. `TuneSeeQuiet` is dead code in the shipped build — proven three ways
`search.rs:847-857`. `TuneSeeQuiet` ∈ {0, 60, 200} gives **digit-identical** node counts (892,828) at mid8 d18,
with futility on, with futility off (628,219 in all three), and under `TuneLmrScale=1536` (210,721 in both).
`TuneSeeNoisy` from the *same block* moves nodes 380k↔705k, so the block is reached. The mechanism:

* `see_ge(quiet, −60*depth)` early-returns **true** whenever the moving piece's value ≤ `|threshold|`
  (`board.rs:401-413`: `swap = 0 + 60*d`; `swap = value(moving) − swap`; `if swap <= 0 return true`).
  At depth 8 the threshold is 480 cp ⇒ every N(320)/B(335)/P(100) move is exempt by construction.
* at depth ≤ 6 the LMP branch above it (`search.rs:830-835`, `skip_remaining_quiets()`) has already removed
  the late quiets, so there is nothing left to SEE-prune.
* net: the only candidates left are rook/queen moves at depth 7–8 — an empty set in practice.

So the quiet SEE margin must be **small and/or quadratic in the reduced depth**, not `60*depth`.
Do not touch the knob again until the `prune_see_quiet` counter in §3 proves it fires.

### A4. No pawn history at all
`history.rs:93-114`: main (16 KB), threat (6 KB), capture (9 KB), `cont_opp`/`cont_own` (144 KB each, i8),
low_ply (32 KB), killers, counter moves, 4 corrhist tables. There is **no pawn-structure-keyed history**.
That table is the cheapest single ordering improvement available (it is a `[pawn_key][piece][to]` i16 table,
e.g. 16384 entries × 16 mm → 512 KB, or 4096 → 128 KB) and in SF-class engines it feeds four consumers:
move ordering, the quiet-history update (`bonus/2`), the reduction/pruning margin ("lmrDepth" in SF terms),
and the qsearch capture/quiet pruning. We have zero of those.

### A5. qsearch has no TT probe and no TT store, and its only pruning is a queen-sized delta
`search.rs:395-465` (doc comment at 395: "STRICTLY zero recursive TT probes/stores on Skylake 6 MB L3"),
pruning is a single `stand_pat + 950 < alpha` skip at `search.rs:443`, and *all* SEE<0 captures are dropped
earlier in `movepicker.rs:461`. No move-count+value futility, no per-capture SEE margin.

**Is the L3 argument still right?** Do the arithmetic, because it now points the other way:
node budget is ~1.25 µs node = 539 ns eval + ~480 ns search (`HANDOFF` §2). One extra TT probe on a qsearch
node costs a 64 B line that is usually **not** in the 6 MB L3 (TT is 64 MB; ~10 % resident) ⇒ ~40–70 ns with
`tt.prefetch` already issued by the parent (`search.rs:940`). If qsearch is 40 % of nodes (unknown — §3
measures it), that is +20 ns/node ≈ **+1.6 %** time for a node cut that is realistically 15–30 % (a TT hit
skips the entire subtree). The L3 argument was made when eval was 31 ns and nodes were 4–5× cheaper; at
1.25 µs/node it no longer dominates. Test it, measure `qfrac` first.

### A6. LMR: correct shape, wrong inputs
`search.rs:949-975`. Reduction is `lmr_table[depth][moves] * lmr_scale/1024 + lmr_offset`, table =
`0.75 + ln(d)·ln(m)/2.25` in 1024ths (`search.rs:35`), then `−1` if `IS_PV||tt_pv`, `+1` if `cut_node`,
`+1` if `!improving`, `−1` if `gives_check||is_priority_quiet`, `−clamp(quiet_hist*1024/4096, ±2048)`,
`+lmr_quiet / +lmr_noisy`; then `r_ply = r_1024/1024`, clamped to `[0, new_depth−1]`.

Gaps versus the SF17 structure (verified against `sf_17/src/search.cpp`, described not copied):
* **no window-width term.** SF subtracts `delta*746/rootDelta` from the numerator — a null-window search
  reduces more, the PV window less. Our substitute is the flat `IS_PV || tt_pv` ply.
* **no child-cutoff signal.** SF adds `1 + allNode` when the *child* recorded `cutoffCnt > 3`. We keep no
  per-stack cutoff counter at all (`StackEntry` `search.rs:173-193` has 7 fields, none of them).
* **history term uses main history only.** SF uses `2*main + cont[0] + cont[1] − 4664` normalised by 10898.
  We use `quiet_hist` (which already mixes main+threat+low_ply+cont at the picker, `movepicker.rs:341-351`)
  divided by 4 — i.e. the same scalar both orders moves and spans ±2 plies of reduction.
* **no `allNode` concept** (node that is neither PV nor cut) — SF gives it a different LMR ceiling
  (`min(newDepth − r, newDepth + !allNode)`) so a negative reduction may *extend* by one ply.
* **the base table is steeper than SF's** (0.444·ln d·ln m vs ~0.338·ln d·ln m + 1.24) — we reduce *more* at
  equal (d,m) while SF adds 5–8 single-ply increments elsewhere. That mismatch is why `TuneLmrScale` behaves
  so violently (0.24× nodes at 1.5×): we have one knob where SF has a dozen small terms.

### A7. Singular extension: absolute-cp margins, triple extension at half depth
`search.rs:876-931`. Fires whenever `depth ≥ 7 && mv == tt_move && entry.depth+3 ≥ depth && bound ∈ {Lower, Exact}`.
`s_beta = entry.score − 2*depth` (`890`) ⇒ ±36 cp at d18; `s_depth = (depth−1)/2` (`891`); then
`ext=3` when `!IS_PV && !noisy && depth ≥ 10 && s_score < s_beta − 200` (`910-917`), `ext=2` when
`s_score < s_beta − 25` (`918-921`). Two problems at EvalScale=250:
* the `−200` triple margin is ~2/3 of a standard deviation of the *raw* eval (and the candidate set is
  `s_depth = 9` null-window failures, i.e. cheap but not free) — either it never fires (dead) or it fires on
  noise. The counter `se_ext[3]` settles which;
* SF's margins scale with depth (`(54 + 76*(tt_pv && !PvNode))*depth/64` for `singularBeta`, and
  `doubleMargin`/`tripleMargin` that flip sign between PV and non-PV) and it also *increases* depth one ply
  for non-PV singular hits at `depth < 16`. Ours are flat cp — exactly the A2 problem inside the extension.
There is no counter for how much of the tree SE consumes; SF-class engines spend 5–15 % of nodes there.

### A8. History: no fail-low updates; cont tables collide across plies; bonus saturates at depth 5
* `search.rs:1027-1069`: history is updated **only** inside the `alpha >= beta` branch (fail-high). SF also
  updates on a fail-low: a bonus for the move that caused the fail-low (main + continuation + pawn history,
  weighted by how much damage has to be undone), and "fail low with a TT move" gets a main-history malus.
  We have no fail-low path at all.
* `history.rs:266-274` writes `prev2`, `prev4` and `prev6` into the **same** `cont_own` cell (weights 1, ½, ¼),
  and `history.rs:225-233` reads them back from the same cell with the same 1, ½, ¼ weights. SF keeps six
  separate continuation tables indexed by ply distance. Ours are mutually contaminating: a move that
  usually follows at distance 2 pollutes the distance-4 and distance-6 signal.
* `history.rs:30-40`: continuation entries are **i8 with bonus/64 scaling** — 64-unit quantisation, saturation
  at ±127 (±8128 when read back at ×64). Update granularity is 1/64 of a cp-equivalent, so at shallow depth
  (`history_bonus(2) = 608 → /64 = 9`) values move in ~9-unit steps of a ±127 range. Two different candidates
  routinely tie.
* `history.rs:342-345`: `history_bonus = min(depth²*120 + depth*64, 2400)` — quadratic, hits its cap at
  depth 5, cap 2400 against `HIST_MAX 16384` ⇒ 6.8 % gravity steps. SF's `stat_bonus` is linear
  (`min(190*d − 108, 1596)`), briefly: ours reaches 2400 by depth 5 and then every update is identical, so
  the table stops discriminating deep nodes.
* `history.rs:43-48` + `history.rs:316-339`: corrhist gravity `delta = err*256*w/1024 − cur/512`, `err`
  clamped ±256, `w = min(depth²+2d+1, 128)`, `CORR_MAX = 256*128 = ±128 cp` **per table** and
  `correct_eval` (`history.rs:304-311`) sums four tables with weight 1 each ⇒ **up to ±512 cp of correction**.
  SF applies a single scalar weight to one table (≈13 % of its stored value). This is almost certainly why the
  6-table CorrHist experiment (log entry 007) produced a 3.5× node explosion: five tables of ±128 cp sum to a
  correction larger than the eval itself at EvalScale=250.

### A9. Move ordering
`movepicker.rs:205-398`. Stages: TT → good noisy (`see_ge(mv,0)`) → killer1 → killer2 → countermove →
quiets (main + threat + low_ply(ply<4) + cont) → bad noisy. Missing vs SF-class:
* no pawn history, no capture-history-in-LMR, no countermove *by piece* pair table (we key countermoves by
  `[prev_piece][prev_to]` only, `history.rs:109`, and never by the opponent's move side),
* `pick_best` is O(n²) per node (`movepicker.rs:142-163`) and so is `QMovePicker::next` (`443-467`) — a
  *speed* cost at ~480 ns/node, not a node cost. Same for the ProbCut candidate sort (`search.rs:713-725`).
* killer/counter moves are returned with `score: 0` and `is_priority_quiet: true`, which exempts them from
  history pruning and gives them `−1` ply of LMR forever (`search.rs:965`), even when the "killer" is now a
  losing move.
* the quiet stage computes `hist.cont_score(...)` (3 table reads) for **every** quiet in the move list before
  the loop (`movepicker.rs:330-352`) rather than lazily; that is 30 × 3 random reads on the 288 KB i8 tables.

### A10. NMP reduction weaker than the reference and double-gated
`search.rs:645-651` requires `eval ≥ beta` **and** `static_eval ≥ beta` (SF: `eval ≥ beta && staticEval ≥
beta − 21*depth + 390`), and `r = 3 + depth/4 + min((eval−beta)/200, 3)` (`652`) versus SF's
`min((eval−beta)/202, 6) + depth/3 + 5` — at d18 that is r≈7–10 vs r≈11–14. Measured: `TuneNmp` 3→4 halves
nodes (892,828→462,886), so the base is a live lever, not dir.

Verification search `search.rs:674-693` runs a full `depth − r` null-window search **at the same ply** for
every NMP success at `depth ≥ 12` — SF does this only at `depth ≥ 16`. That is a hidden node sink; count it
(`nodes_nmp_verify`) before changing it.

### A11. ProbCut is paid for up front, on every depth≥5 non-PV node, before any move is searched
`search.rs:698-768`. It generates all noisy moves, scores them, does an O(n²) selection sort, then a qsearch
per candidate, then a null-window search at `depth−4` per candidate that passes `see_ge(pc_beta − eval)`
(`738-747`). SF runs the same idea *inside* the move loop (after the good captures have been tried), at
`beta + 168`-ish, and skips it when the TT already gives a verdict (`pc_skip`, `700-702`, ours has that).
Ours pays the generate+sort+qsearch tax on every node that never gets a beta cutoff afterwards. `nodes_probcut`
will show whether this is 3 % or 25 % of the tree.

### A12. Small / structural
* `search.rs:520-536`: TT cutoff only when `!IS_PV` (`524`). PV-node TT cutoffs (`entry.depth ≥ depth`,
  exact bound) are free nodes that we forgo; SF cuts in PV when the depth/bound condition holds.
* `search.rs:772-774` IIR is one ply for `depth ≥ 3` when the TT move is missing; SF-class does the same
  but only in PV/cut and can be 2 plies; low priority.
* `search.rs:1250-1257`: helper threads **skip every other depth** from depth 4 (`(depth+thread_id)&1 == 0`).
  A helper that skips d17 goes to d18 with a d16 PV and a TT full of d17-from-others. Cheap "diversity",
  expensive in nodes; and the reported `nodes` in a 3T match is the sum over threads (`smp.rs:348`), so this
  inflates the nodes/depth number that the whole report is about. Compare against SF's helper scheme
  (different aspiration offsets, same depth ladder) when the 1T work is done.
* `search.rs:1372-1391`: the root tail re-search uses `−SCORE_INF` as its alpha bound, i.e. a full-window PV
  search with no upper bound for every tail move that beats the K-th score. The resulting root score is a
  one-sided bound and is then used as `prev_score` (hence as next iteration's aspiration centre, `1282-1293`).
  This is the most likely *fuel* for A1's thrash. SF marks non-PV root scores `−VALUE_INFINITE` and keeps the
  ordering stable instead.
* `search.rs:831`: LMP limited to `depth ≤ 6`; SF keeps its move-count limit on at all depths
  (`(3+d²)/(2−improving)`), only the *futility* margins are depth-limited.
* `tt.rs:288`: bucket index from **low** hash bits (`hash & mask`). Zobrist is SplitMix64 (`zobrist.rs:3-9`)
  so the bits are fine; no action, noted because SF uses a multiply-shift on the high bits.
* `tt.rs:406-416`: victim = `old_depth − 8*age_diff + 6*pv + 4*exact`; `tt.rs:365-375` protects a same-key
  entry when `new_is_strong`. Reasonable; the only quirk is the 5-bit age (`tt.rs:279`, wraps every 32
  `go` commands) — with `-8` per generation the wrap can make a *fresh* entry look 31 generations old.
  One-line fix if you touch it: treat `age_diff > 16` as 0.
* `board.rs:986-1007`: `is_repetition` walks the game history at every node (up to `halfmove_clock`).
  Pure speed, ~5–15 ns/node; noted because speed work and node work must be traded off knowingly.

---

## 2. What the mainstream does that we do not (ranked by Elo per unit of risk)

"SF17" = the structure verified in `official-stockfish/Stockfish` `sf_17` `src/search.cpp` today
(**algorithms described, no code copied**); "SF-class" also covers Ethereal / Berserk / Viridithas /
Alexandria, which share these mechanisms in various combinations. Elo figures are my estimates for *us*
given our measured sensitivity above — treat them as priors, not promises.

| # | mechanism | what it is (clean-room description) | our state | est. Elo | risk | LOC |
|---|---|---|---|---|---|---|
| 1 | **Eval-consistent margins** | Derive every eval-comparing margin from one scale constant that is `eval_scale`-aware, so changing the net scale cannot silently disable the pruning. SF-family engines do not have a net-scale knob at all: margins are tuned *against the actual eval distribution*. | A2 — margins frozen at PST scale | **+20…+60** (through depth at fixed clock) | low | 30 |
| 2 | **Aspiration with depth backoff + fail cap** | Root aspiration over the root node: window centred on the move's running average score, width from the score magnitude; each repeated fail-high re-searches *shallower* (`depth − failCount`), delta grows ×4/3, the count resets on a fail-low. | A1 — thrash, measured | +5…+15 (and −30 % nodes) | medium | 45 |
| 3 | **Pawn history** | `[pawn_structure_key][piece][to] → i16`, updated (a) on a quiet fail-high with `bonus/2`, (b) by *every* node's static-eval-vs-child-eval difference ("the previous move was good/bad"), used in (c) move ordering, (d) the reduction/pruning margin scalar, (e) qsearch prune threshold. | absent | +10…+25 | low | 90 |
| 4 | **TT in qsearch** | Probe the TT at qsearch entry; cut for a non-PV node whose stored depth ≥ 0 and whose bound gives a cutoff; write back the qsearch result (`depth 0`, bound from alpha/beta, static eval). Also skip the probe for PV nodes and for rule50 ≥ 90. | A5 — none | +5…+15 | medium | 20 |
| 5 | **LMR v2** (window width, child-cutoff count, stat-score term, allNode ceiling) | Base reduction from a table, then: less when the window is narrow relative to the root delta, more when the child just fail-high'd 4+ times, less/more by a normalised history sum (`2·main + cont0 + cont1`), and a ceiling that lets a negative reduction extend by one ply at non-all nodes. | A6 — flat ply terms only | +10…+25 | medium | 70 |
| 6 | **lmrDepth-based move-loop pruning** | Compute `lmrDepth = newDepth − r (+ history/const)`; use it for (a) a *parent-node* futility test with a small formula, (b) a quadratic SEE prune `−24·lmrDepth²`, (c) a continuation-history prune `hist < −4165·depth`. History therefore modulates pruning, not just ordering. | A3 + missing entirely | +8…+20 | low | 60 |
| 7 | **Fail-low history updates** | When a node returns with no move beating alpha: give the *previous* move a bonus (scaled by how bad the fail-low was), and give a malus to a quiet TT move at a fail-low node. | A8 — fail-high only | +4…+10 | low | 50 |
| 8 | **Singular-extension recalibration** | Depth-scaled singular beta (`~ (54 + 76)·depth/64`), PV/non-PV-dependent double and triple margins, no multi-cut at excluded nodes, +1 ply depth for a non-PV singular hit below depth 16. | A7 — flat cp margins | +5…+12 | medium | 40 |
| 9 | **Correction-history normalisation** | One scalar weight on the corrhist sum (≈13 % of the stored value), tables clamped by *cp* not by grain, and never more correction than ~±60 cp total at the current eval scale. | A8 — up to ±512 cp over 4 tables | +5…+15 (and protects against the 007 repeat) | low | 20 |
| 10 | **Separate continuation tables per ply distance** | One table per distance (1,2,3,4,6), each i16 (or i8 with finer grain); the distance-2/4/6 signal currently shares one table. | A8 | +3…+8 | low | 40 |
| 11 | **Packed i16 histories / no quantisation** | Continuation history in i16 with a single gravity constant in cp units, so ties do not occur and `bonus` maps to a defined step. | A8 (i8, /64) | +2…+6 | low | 25 |
| 12 | **Score-based eval optimism** | Shift the eval by a term proportional to the root score's distance from zero (`~125·avg/(|avg|+89)`), giving the search a calibrated "how much does the side to move believe itself". | absent | +2…+6 | low | 15 |
| 13 | **PV-node TT cutoffs** | Cut at PV nodes when the entry's depth covers the requested depth and the bound is exact/consistent, instead of never. | A12 | +2…+5 | low | 10 |
| 14 | **All-node LMR ceilings / more LMR increments** | SF spends 6–8 separate single-ply increments (`ttCapture +1`, `!ttMove +2`, `cutoffCnt>3 +1..2`, `cutNode +2 − …`) where we have one tunable. Decompose ours before SPSA. | A6 | +5…+12 | medium | 40 |
| 15 | **Helper/depth ladder for SMP** | All threads walk the same depth ladder with different aspiration/LMR offsets instead of skipping alternate depths. | A12 | 0 at 1T, +5…+15 at 3T | low | 15 |

Note on #1: this is not the same thing as log entry 024 (which shrank *all* margins by hand at once with
`TuneRfp=20;TuneFut=28;TuneFutDepth=24` and lost 29 ± 52 Elo). 024 changed three mechanisms' *values*
simultaneously by ~4×; #1 changes *where the numbers live* (one multiplier, one sweep at a time) and then
sweeps each mechanism individually. The 892,828 → 296,454 (Rfp=20) measurement says the individual levers are
strong; they need to be explored one at a time, at the same clock.

---

## 3. Instrumentation plan

Design constraints: zero cost when off (one predicted branch), no change to behaviour, no change to the
eval or TT, everything printed as a single `info string` line at the end of a search so the existing
harnesses need no parsing changes. All counters are deterministic at 1T.

### 3.1 The struct (`crates/engine/src/search.rs`, next to `TuneParams`)

```rust
/// Node-accounting counters, enabled by `SearchLimits::bench_stats`
/// (UCI option `BenchStats`, default false). All counters are per-`go`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BenchStats {
    // --- node share -------------------------------------------------------------
    pub nodes_main: u64,        // negamax() entries
    pub nodes_qs: u64,          // qsearch() entries
    pub nodes_qs_in_check: u64, // qsearch() entries with in_check
    // --- where the nodes went (attributed by subtraction around the call) -------
    pub nodes_se: u64,          // singular-extension exclusion search
    pub nodes_probcut: u64,     // ProbCut candidate searches (qsearch + negamax leg)
    pub nodes_nmp: u64,         // null-move reduced search
    pub nodes_nmp_verify: u64,  // NMP verification search
    pub nodes_lmr_re: u64,      // LMR fail-high re-searches
    pub nodes_pv_re: u64,       // PV full-window re-searches (the IS_PV branch)
    pub nodes_root_asp_re: u64, // root aspiration re-searches
    pub nodes_root_tail: u64,   // root moves beyond multipv
    pub node_by_move_idx: [u64; 16], // Σ nodes per binned moves_searched
    // --- tree shape -------------------------------------------------------------
    pub pv_nodes: u64,
    pub cut_nodes: u64,
    pub cutoffs: u64,
    pub cutoffs_first_move: u64,
    pub cutoff_idx_hist: [u64; 16], // binned moves_searched at the first beta cutoff
    pub cutoff_move_idx_sum: u64,
    pub moves_searched_sum: u64,
    pub fail_lows: u64,
    pub exacts: u64,
    // --- LMR ---------------------------------------------------------------------
    pub lmr_moves: u64,
    pub lmr_r_sum: u64,
    pub lmr_by_r: [u64; 16],
    pub lmr_researches: u64,
    pub pv_researches: u64,
    // --- pruning fire counts ------------------------------------------------------
    pub prune_rfp: u64,
    pub prune_razor: u64,
    pub prune_nmp: u64,
    pub prune_probcut: u64,
    pub prune_lmp: u64,
    pub prune_fut: u64,
    pub prune_hist: u64,
    pub prune_see_quiet: u64,
    pub prune_see_noisy: u64,
    pub qs_delta_prune: u64,
    pub qs_see_skip: u64,
    pub qs_standpat_cut: u64,
    // --- singular extension --------------------------------------------------------
    pub se_fires: u64,
    pub se_ext: [u64; 4], // 0, 1, 2, 3
    pub se_neg_ext: u64,
    pub se_multicut: u64,
    // --- TT ------------------------------------------------------------------------
    pub tt_probes: u64,
    pub tt_hits: u64,
    pub tt_cutoffs: u64,
    pub tt_cut_lower: u64,
    pub tt_cut_upper: u64,
    pub tt_cut_exact: u64,
    pub tt_stores: u64,
    pub tt_move_absent: u64, // depth>=3 nodes with no TT move (IIR triggers)
    pub tt_eval_reuse: u64,
    // --- eval magnitude (answers "how do margins relate to eval?") -----------------
    pub eval_count: u64,
    pub eval_abs_sum: u64,
    pub eval_abs_max: i32,
    // --- root ------------------------------------------------------------------------
    pub root_asp_researches: u64,
    pub root_asp_fail_high: u64,
    pub root_asp_fail_low: u64,
}
```

`#[inline(always)] macro_rules! stat` (module scope, above `lmr_table`):

```rust
macro_rules! stat {
    ($s:expr, $f:ident) => {
        if let Some(b) = $s.bench.as_deref_mut() { b.$f += 1; }
    };
    ($s:expr, $f:ident, $v:expr) => {
        if let Some(b) = $s.bench.as_deref_mut() { b.$f += $v as u64; }
    };
}
```

`Searcher`: add `pub bench: Option<Box<BenchStats>>` (init `None` in all three constructors);
`SearchLimits`: add `pub bench_stats: bool` (Default `false`); `SearchResult`: add
`pub bench_line: Option<String>` (init `None` in the two early-return literals at `search.rs:1167` and the
final one at `1500`); set it in `search()` just before returning:

```rust
bench_line: self.bench.as_deref().map(|b| b.report(completed_depth, self.tune.asp)),
```

At the top of `search()` (`search.rs:1146`, next to `self.nodes = 0;`):

```rust
self.bench = if limits.bench_stats { Some(Box::new(BenchStats::default())) } else { None };
```

`BenchStats::report` (same file; `Vec<(&str, String)>` + join keeps the arg order honest):

```rust
impl BenchStats {
    pub fn report(&self, depth: u8, aspire: i32) -> String {
        let tot = (self.nodes_main + self.nodes_qs).max(1);
        let main = self.nodes_main.max(1);
        let pct = |n: u64| 100.0 * n as f64 / tot as f64;
        let mean = |s: u64, c: u64| if c == 0 { 0.0 } else { s as f64 / c as f64 };
        let mut f: Vec<(&str, String)> = Vec::new();
        f.push(("depth", depth.to_string()));
        f.push(("nodes", tot.to_string()));
        f.push(("main", self.nodes_main.to_string()));
        f.push(("qs", format!("{}", self.nodes_qs)));
        f.push(("qfrac_pct", format!("{:.1}", pct(self.nodes_qs))));
        f.push(("qs_incheck_pct", format!("{:.1}", pct(self.nodes_qs_in_check))));
        f.push(("se_pct", format!("{:.1}", pct(self.nodes_se))));
        f.push(("pc_pct", format!("{:.1}", pct(self.nodes_probcut))));
        f.push(("nmp_pct", format!("{:.2}", pct(self.nodes_nmp + self.nodes_nmp_verify))));
        f.push(("lmr_re_pct", format!("{:.1}", pct(self.nodes_lmr_re))));
        f.push(("pv_re_pct", format!("{:.1}", pct(self.nodes_pv_re))));
        f.push(("cutoff_rate_pct", format!("{:.1}", 100.0 * self.cutoffs as f64 / main as f64)));
        f.push(("first_move_cut_pct", format!("{:.1}",
            100.0 * self.cutoffs_first_move as f64 / self.cutoffs.max(1) as f64)));
        f.push(("mean_cutoff_idx", format!("{:.2}", mean(self.cutoff_move_idx_sum, self.cutoffs))));
        f.push(("mean_moves_per_node", format!("{:.2}", mean(self.moves_searched_sum, main))));
        f.push(("fail_low_pct", format!("{:.1}", 100.0 * self.fail_lows as f64 / main as f64)));
        f.push(("pvs_re_per_cut", format!("{:.2}", self.pv_researches as f64 / self.cutoffs.max(1) as f64)));
        f.push(("lmr_per_node", format!("{:.2}", self.lmr_moves as f64 / main as f64)));
        f.push(("lmr_avg_r", format!("{:.2}", mean(self.lmr_r_sum, self.lmr_moves))));
        f.push(("lmr_re_frac_pct", format!("{:.1}",
            100.0 * self.lmr_researches as f64 / self.lmr_moves.max(1) as f64)));
        f.push(("tt_hit_pct", format!("{:.1}", 100.0 * self.tt_hits as f64 / self.tt_probes.max(1) as f64)));
        f.push(("tt_cut_pct", format!("{:.1}", 100.0 * self.tt_cutoffs as f64 / self.tt_probes.max(1) as f64)));
        f.push(("tt_cut_L/U/E", format!("{}/{}/{}", self.tt_cut_lower, self.tt_cut_upper, self.tt_cut_exact)));
        f.push(("tt_move_absent_pct", format!("{:.1}", 100.0 * self.tt_move_absent as f64 / main as f64)));
        f.push(("ev_mean_abs", format!("{:.1}", mean(self.eval_abs_sum, self.eval_count))));
        f.push(("ev_max_abs", self.eval_abs_max.to_string()));
        f.push(("root_asp_re", format!("{}/{}", self.root_asp_researches, self.root_asp_fail_high)));
        f.push(("prunes", format!(
            "rfp{} razor{} nmp{} pc{} lmp{} fut{} hist{} seeq{} seen{}",
            self.prune_rfp, self.prune_razor, self.prune_nmp, self.prune_probcut, self.prune_lmp,
            self.prune_fut, self.prune_hist, self.prune_see_quiet, self.prune_see_noisy)));
        f.push(("qs_prunes", format!("delta{} see{} sp{}", self.qs_delta_prune, self.qs_see_skip, self.qs_standpat_cut)));
        f.push(("se", format!("fires{} e0 {} e1 {} e2 {} e3 {} neg{} mc{}",
            self.se_fires, self.se_ext[0], self.se_ext[1], self.se_ext[2], self.se_ext[3],
            self.se_neg_ext, self.se_multicut)));
        f.push(("hist_r", {
            let mut s = String::new();
            for (r, c) in self.lmr_by_r.iter().enumerate() { s.push_str(&format!("{r}:{c} ")); }
            s
        }));
        f.push(("hist_move_idx", {
            let mut s = String::new();
            for (i, c) in self.cutoff_idx_hist.iter().enumerate() { s.push_str(&format!("{i}:{c} ")); }
            s
        }));
        f.push(("hist_nodes_by_move_idx", {
            let mut s = String::new();
            for (i, c) in self.node_by_move_idx.iter().enumerate() { s.push_str(&format!("{i}:{c} ")); }
            s
        }));
        f.push(("asp", aspire.to_string()));
        f.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
    }
}
```

### 3.2 Exact increment sites (`search.rs` unless noted)

| counter | site | placement |
|---|---|---|
| `nodes_main` | 484 | right after `self.nodes += 1;` |
| `pv_nodes` / `cut_nodes` | 484 | `if IS_PV { stat!(self, pv_nodes) }`, `if cut_node { stat!(self, cut_nodes) }` |
| `nodes_qs`, `nodes_qs_in_check` | 403 | after `self.nodes += 1;`, `in_check` moved up before it (it is already computed at 420 — just hoist) |
| `qs_standpat_cut` | 429-431 | inside the `stand_pat >= beta` branch |
| `qs_delta_prune` | 443 | in the delta-prune branch |
| `qs_see_skip` | `movepicker.rs:461` | needs `&mut` hist or pass a counter out — cheapest: count inside `QMovePicker::next` and copy out at drop, or skip this counter in v1 |
| `tt_probes` / `tt_hits` | 521-523 | probe call / `Some(entry)` |
| `tt_eval_reuse` | 598 | `Some(v)` arm of `cached_raw` |
| `tt_cutoffs` + bound | 531-533 | inside the `if cutoff` |
| `tt_move_absent` | 772 | inside the IIR `if` (it is exactly the condition) |
| `prune_rfp` | 630 | before `return eval` |
| `prune_razor` | 640 | before `return q` |
| `prune_nmp` | 670-676 | inside the success branch |
| `nodes_nmp` | 656-666 | `let b = self.nodes;` before `pos.make_null_move()`, `stat!(self, nodes_nmp, self.nodes - b)` after `unmake` |
| `nodes_nmp_verify` | 678-687 | same pattern around the `negamax(..., depth-r, beta-1, beta, ply, false)` call |
| `prune_probcut` / `nodes_probcut` | 736-752 | snapshot `let b = self.nodes;` before `push_move`, add `self.nodes - b` after `unmake_move`, increment `prune_probcut` in the `s >= pc_beta` return |
| `prune_lmp`, `prune_fut`, `prune_hist` | 833 / 838 / 843 | next to each `continue`/`skip_remaining_quiets` |
| `prune_see_noisy` / `prune_see_quiet` | 852 / 856 | before the `continue`s |
| `se_fires` | 884-890 | inside the qualifying `if` (before the recursive call) |
| `nodes_se` | 894-901 | `let b = self.nodes;` before the `negamax(..., s_depth, s_beta-1, s_beta, ply, cut_node)` (note: same `ply`), add after |
| `se_ext[n]`, `se_neg_ext`, `se_multicut` | 908-928 | in each branch of the result handling |
| `lmr_moves`, `lmr_r_sum`, `lmr_by_r[min(r_ply,15)]` | 974 | right after `r_ply` is computed, inside `if r_ply > 0` (also count `lmr_moves` for the `r_ply == 0` LMR path if you want the denominator; recommendation: increment `lmr_moves` at 950 whenever the LMR branch is taken) |
| `lmr_researches`, `nodes_lmr_re` | 986-998 | around the re-search call; `let b = self.nodes;` before |
| `pv_researches`, `nodes_pv_re` | 999-1001 | around the PV re-search |
| `node_by_move_idx[min(moves_searched,15)]` | 944 | `let nb = self.nodes;` before the score computation at 945, `stat!(self, node_by_move_idx[min(moves_searched,15)]...)` — needs direct array access, do it inline: `if let Some(b)=self.bench.as_deref_mut(){ b.node_by_move_idx[...] += self.nodes - nb; }` |
| `cutoffs`, `cutoffs_first_move`, `cutoff_idx_hist`, `cutoff_move_idx_sum` | 1027-1028 | in the `alpha >= beta` branch |
| `moves_searched_sum` | 1080 | after the move loop: `stat!(self, moves_searched_sum, moves_searched)` |
| `fail_lows` / `exacts` | 1100-1109 | at bound computation: `best_score <= orig_alpha && !clamped_upper` → fail_low; `Exact` → exacts |
| `tt_stores` | 1110 | next to `self.tt.store` (and at 1110 only; the root store at 1448 is not a node store) |
| `eval_count`, `eval_abs_sum`, `eval_abs_max` | 601-602 | after `corr` is computed: `stat!(self, eval_count); stat!(self, eval_abs_sum, corr.unsigned_abs()); eval_abs_max = max(...)` |
| `root_asp_researches` | 1296-1333 | increment when the loop iterates past the first attempt |
| `root_asp_fail_high` / `root_asp_fail_low` | 1316 / 1312 | in the two branches |
| `nodes_root_asp_re` | 1299-1308 | snapshot around the `negamax` in the aspiration loop for attempts ≥ 2 |
| `nodes_root_tail` | 1335-1394 | the `spent` value computed at 1401: `if idx >= multipv { stat!(self, nodes_root_tail, spent) }` |

### 3.3 Printing

* `PvLine::format_uci` stays untouched (the harnesses parse it).
* In `crates/uci/src/main.rs` `on_done` (`main.rs:815-828`), **before** `writeln!(out, "bestmove ...")`:

```rust
if let Some(b) = &winner.bench_line {
    let _ = writeln!(out, "info string {b}");
}
```
* Wire the option: `"option name BenchStats type check default false"` next to the other options
  (`main.rs:544-557`), handler `"benchstats" => if let Ok(b) = val.parse::<bool>() { opts.bench_stats = b }`
  (`main.rs:665-720` block), `UciOptions.bench_stats: bool` default `false`, and
  `limits.bench_stats = opts.bench_stats;` next to `limits.tune = opts.tune;` (`main.rs:248`).
* Note: at `Threads > 1` the winner's line is `smp.rs::select_best_thread`'s chosen `SearchResult`, so the
  counter line describes the winning thread. Fine for the work in §4, which is all 1T.

Expected cost: only the `Option` test per hot site; ~2–4 % NPS when enabled, ~0.0 % when off (the branch is
perfectly predicted and `self.bench` is a single load). Do **not** measure NPS with `BenchStats=true`.

### 3.4 First read of the numbers (how to interpret)

* `qfrac_pct` — if > 40 %, A5/§2 #4 is worth it; below 25 % it is marginal.
* `first_move_cut_pct` and `mean_cutoff_idx` — the single best indicator of ordering quality. An engine with
  good ordering has a first-move cutoff rate > 85–90 % and a mean cutoff index around 1.3–1.8. Compare
  against SF19 by… it has no such counters; the benchmark is our own trend after each experiment.
* `cutoffs_first_move / cutoffs` is what "the first-move cutoff rate is likely low" in the brief needs to be
  replaced by — it becomes a number.
* `pvs_re_per_cut` and `pv_re_pct` — if a large share of nodes is spent in PV re-searches, the ordering is
  bad (or the aspiration is thrashing, cross-check `root_asp_re`).
* `se_pct`, `pc_pct`, `nmp_pct` — the "where did the nodes go" bill for A7/A11/A10. If `se_pct > 10 %`
  the singular-extension margins are the next thing to fix.
* `lmr_by_r` — the reduction distribution. Attach `lmr_scale`/`lmr_quiet` experiments to it.
* `ev_mean_abs` — the calibration number for every margin proposal: a margin of 75·depth is "75/|eval|mean"
  standard deviations of the eval. Use it instead of assuming a Stockfish cp scale.
* `prune_see_quiet` — must be > 0 after E6; if still 0 the branch is unreachable and the code is dead.
* `hist_nodes_by_move_idx` — per-move-index node distribution (the brief's ask): which index bins hoard the
  tree. Expect the tail bins to dominate; if bin 1 (index 1) dominates, the TT move is missing too often
  (`tt_move_absent_pct`).

---

## 4. Ranked experiments (each falsifiable, each with its gate)

Conventions used below.
* **N-table** (deterministic, seconds): `python bench_scripts\node_compare.py --a new.exe --b old.exe --depth 18`
  but with `EvalFile` loaded — the shipped `node_compare.py`/`nps_probe.run` passes no eval file, so use the
  same 6 positions via `go depth 18` with `EvalFile` set (a 20-line extension of `probe` or the harness
  `bench_logs\*.exe` + `setoption EvalFile`). Report the per-position ratio, not just the total.
* **EQ gate** (primary for anything that claims *strength at equal nodes*): 60 games, `nodes=50000`, `tc=inf`,
  1T, Hash 64, `openings.epd`. `run_eqnodes.ps1` currently has no `option.EvalFile=`, so either add the pair
  of args or call fastchess directly:
  `fastchess.exe -engine cmd=<A> name=A option.Threads=1 option.Hash=64 option.EvalFile=<W>
  -engine cmd=<B> name=B option.Threads=1 option.Hash=64 option.EvalFile=<W> -each nodes=50000 tc=inf
  -openings file=<epd> format=epd order=random -rounds 30 -repeat -concurrency 1 -pgnout file=bench_logs\<tag>.pgn -recover`
  (cwd = `bench_logs`).
* **TC gate** (primary for anything whose claim is *fewer nodes at equal strength*): 
  `powershell -File bench_scripts\run_net_duel.ps1 -Tag <t> -Games 60 -TC "5+0.05" -Concurrency 1
   -Engine <bin.exe> -OptA "EvalFile=<W>;<opts A>" -NameA A -OptB "EvalFile=<W>;<opts B>" -NameB B`
  Run **both** orders (A/B once, then B/A) before believing anything under ±12 Elo at 60 games.
* **NPS guard**: `python bench_scripts\nps_two.py --a new.exe --b old.exe --ms 700 --reps 3` — reject any
  change that costs > 3 % NPS unless the node table improves proportionally more.
* 60 games = ±~55–75 Elo 95 % CI. A "+10 Elo, LOS ≥ 90 %" gate at 60 games is a *screening* gate; the
  final accept needs a second 60-game confirmation (total 120 games) or 100K nodes.

### E1 — Root aspiration: depth backoff on fail-high, fail cap, score-scaled window
* **Hypothesis**: the measured 2.5× node spread across `TuneAsp` (354k ↔ 893k at mid8 d18, with a 28 cp root
  score jump on the default) is costed aspiration thrash. Removing the full-depth re-search on repeated
  fail-highs removes 25–45 % of the deep-iteration nodes with no information loss.
* **Change** (`search.rs:1247, 1282-1333`): keep the per-root-move window, add
  (a) `let mut fail_high_cnt = 0u32;` per root move per depth; on fail-high `fail_high_cnt += 1` and search
  attempt *n* at `depth_for_attempt = max(1, depth - fail_high_cnt as i32)` instead of always `depth`;
  accept the score only when the attempt at the full depth passes (iterate until `depth_for_attempt == depth`);
  (b) delta growth `delta += delta/3` (was `/2+5`);
  (c) window width `delta = 5 + prev_sc*prev_sc/13424` (clamped [4, 512]) instead of the fixed `TuneAsp`
  (keep `TuneAsp` as an additive minimum: `delta = TuneAsp.min(...)` so the option still works);
  (d) in the tail branch (`1335-1394`) stop re-searching a tail move that only beat `kth` by a hair:
  replace the `−SCORE_INF` PV re-search (`1372-1391`) with `negamax::<true,false>(pos, depth-1, -kth-1, -kth, …)`
  (keep it a null window; record the bound as the score).
* **Expected**: N-table `mid8` d18 −25…−45 %, all 6 positions −20…−40 % (the thrash is worst where the score
  moves most, i.e. endgame); TC gate +5…+15 Elo; EQ gate noisy-to-positive.
* **Cost**: ~45 LOC, `search.rs` only. **Risk**: medium — re-search bounds must stay fail-soft; keep the
  `self.aborted` checks exactly where they are.
* **Gate**: accept if (i) N-table total ≤ 0.80× and no position > 1.0×, (ii) `run_net_duel` 60 g `5+0.05`
  ≥ +10 Elo with LOS ≥ 90 % (both orders), (iii) EQ 50K ≥ −5 Elo (i.e. the tree is not weakened),
  (iv) `root_asp_re` and `nodes_root_asp_re` drop by ≥ 3× in the instrumented build.

### E2 — One `margin_scale`, and a per-mechanism sweep at EvalScale=250 (the big lever)
* **Hypothesis**: at EvalScale=250 every eval-comparing margin is ~4× too loose, which is why the default
  node count is 5.9–7.5× SF19 while the Elo is best there. Re-deriving the margins *mechanism by mechanism*
  at the new scale recovers a large part of the node gap at equal or better Elo.
* **Change** (`search.rs` only): add `margin_scale: i32` (1024 = current) and `eval_units: i32` to
  `TuneParams`, and multiply every eval-space margin by `margin_scale/1024`:
  RFP (`626-631`), razoring (`634`), futility (`837`), NMP's eval term (`652`), ProbCut `pc_beta` offset
  (`699`), SE's `2*depth` and the `200`/`25` margins (`890, 912-921`), do-deeper/shallower (`987-988`).
  Also expose `TuneSeSing` and `TuneNmpDepthDiv` (the `depth/4` divisor) as spinners.
  Then sweep **one mechanism at a time** with `run_net_duel.ps1` (option-only, no rebuild), 60 g `5+0.05`:
  `TuneRfp` ∈ {20, 30, 45, 60, 75}, `TuneNmp` ∈ {3, 4}, `TuneFut/TuneFutDepth` ∈ {(60,50), (85,70)},
  `TuneLmrScale` ∈ {1100, 1200}, `TuneAsp` per E1. Order by the measured node ratios: RFP first (0.33× at 20),
  then NMP, then futility, then LMR scale. Re-measure `ev_mean_abs` (§3 counters) after every accept so the
  margins are finally stated as multiples of the eval distribution, and freeze them as *named constants*.
* **Expected**: N-table never worse, target total ≤ 0.5× at equal Elo; TC gate +20…+60 Elo
  (log 024 failed because it moved three mechanisms at once in the same direction; this is a coordinate
  descent with a 60-game duel per step, ~15 min each).
* **Cost**: ~30 LOC in `search.rs` + ~0 in UCI (the knobs already exist for 8 of these; add the multiplier).
* **Gate**: per step, TC gate ≥ +10 Elo LOS ≥ 90 %; **after the sweep**, EQ 50K must be ≥ −10 Elo versus the
  v03i baseline (if the sweep buys 2× nodes for > 100 Elo at equal nodes to the opponent, it is still a win,
  but a *pure* selectivity gain shows up as EQ-negative / TC-positive; the accept criterion is the TC gate).
  Reject any step that loses 20 % of nodes but gains nothing at TC.

### E3 — Pawn history
* **Hypothesis**: the quiet ordering signal is missing its cheapest term; adding it improves
  `first_move_cut_pct` / lowers `mean_cutoff_idx` and pays off in both nodes and Elo.
* **Change**: (a) `history.rs`: add `pawn: Box<[[[i16; 64]; 6]; PAWN_BUCKETS]>` with `PAWN_BUCKETS = 1024`
  (key = `(pos.pawn_key as usize) & 1023`, i.e. 1024×6×64×2 B = 786 KB — if L2 pressure shows up in the NPS
  guard, cut to 512 buckets = 393 KB) and a `pawn_structure_index(pos)` helper; clear it in `clear()`.
  (b) `update_quiet` writes `pawn[pkey][pt][to]` with `bonus/2` (both on the failing move and, as a malus,
  on the tried quiets). (c) `movepicker.rs:341-351`: add `pawn.get(...) ` to the quiet score. (d) `search.rs`
  LMR (`969`): extend the history term with the pawn value (e.g. `(quiet_hist + pawn)/4`), behind a tunable
  weight. (e) optional (second pass): the "static eval difference" bonus — at node entry, after computing
  `static_eval`, if the previous move was quiet and not a capture, add `clamp(-10*(prev_eval + eval), -1664, 1471) + 752`
  to `main[~us][prev_move]` and `/2` to `pawn[pkey][prev_piece][prev_to]`.
* **Expected**: N-table −8…−18 %; first_move_cut_pct +1…3 points; TC gate +8…+20 Elo; EQ slightly positive.
* **Cost**: ~90 LOC across `history.rs` / `movepicker.rs` / `search.rs`. **Risk**: low (new table, no
  interaction with correctness), moderate on cache (NPS guard).
* **Gate**: N-table ≤ 0.92× and TC gate ≥ +10 Elo LOS ≥ 90 %; NPS within 3 %.

### E4 — TT probe + store in qsearch
* **Hypothesis**: the "zero TT in qsearch" rule was written against a 31 ns eval; at 1.25 µs/node the probe is
  cheap relative to the subtree it can skip (`qfrac_pct` from the counters is the check).
* **Change** (`search.rs:395-465`): after the draw checks, if `!IS_PV && ply > 0`, probe;
  cut when `entry.depth as i32 >= 0 && bound` gives a cutoff on the current (alpha, beta), with the
  rule50 guard (`pos.halfmove_clock < 90`) and the `abs(score) < SCORE_TB_THRESHOLD` guard; use `entry.best_move`
  as a qsearch ordering hint only if it is noisy or the position is in check. Store at the end with
  `depth = 0`, `bound = (Upper if best_score <= orig_alpha, Lower if best_score >= beta, else Exact)`,
  `raw_eval = stand_pat_uncorrected` (keep `static_eval` meaningful: store the pre-correction eval, as the main
  search does), `tt_pv = IS_PV`. Do **not** store mate-scores without normalisation.
* **Expected**: N-table −15…−30 % (largest where qsearch is large, i.e. the endgame — the worst line today);
  NPS −1…−3 %; TC gate +5…+15 Elo.
* **Cost**: ~20 LOC. **Risk**: medium (a qsearch TT cutoff can mask repetition/mate subtleties — gate the
  probe on `!in_check` in v1, and never cut when `ply == 0`).
* **Gate**: N-table ≤ 0.85×, NPS ≥ 0.97×, TC gate ≥ +10 Elo LOS ≥ 90 %, EQ 50K ≥ −5 Elo.

### E5 — LMR v2: window-width term, child-cutoff count, stat-score term
* **Hypothesis**: our single flat reduction with ±1 ply terms under-fits the tree; the three missing inputs
  SF-class engines use are cheap (a `u8` per stack entry + the window width already in scope).
* **Change** (`search.rs`):
  (a) `StackEntry.cutoff_cnt: u8` — increment when a child node took a beta cutoff (i.e. in the fail-high
      branch, do `self.stack[ply-1]` no — increment *our own* counter at the point where we break out, then
      the parent reads `self.stack[ply+1].cutoff_cnt` (reset it at node entry like SF does for `ss+2`).
      Simpler and equivalent: at the cut branch do `if ply < N { self.stack[ply].cutoff_cnt += 1 }` and reset
      `self.stack[ply+2].cutoff_cnt = 0` at node entry.
  (b) in the LMR block (`949-975`) add: `let delta = beta - alpha; r_1024 -= (delta * K) / 1024;` where the
      root delta is captured once per depth in `search()` and K is a tunable starting at ~0.3;
  (c) `if self.stack[ply+1].cutoff_cnt > 3 { r_1024 += 1024 }`  (child was already a cut node repeatedly);
  (d) replace the history term with `2*quiet_hist_main + cont1 + cont2` normalised by a tunable (rather than
      `quiet_hist/4`): this needs the main-only value in `PickedMove` — add `main_hist: i32` to `PickedMove`.
* **Expected**: N-table −10…−25 %; TC gate +10…+20 Elo; EQ roughly neutral.
* **Cost**: ~70 LOC. **Risk**: medium (four coupled terms — land them one at a time with the TC gate each;
  (b) and (c) are the ones to land first, each behind a knob).
* **Gate**: each sub-term: N-table and TC gate as above; final EQ 50K ≥ −5 Elo.

### E6 — Make the move-loop pruning real: lmrDepth-futility + quadratic SEE, fix `prune_see_quiet`
* **Hypothesis**: A3 (quiet SEE inert) + the missing parent-node futility with a history-adjusted depth is
  worth 8–15 % nodes at equal strength; the pruning currently only fires via a crude depth≤7 futility.
* **Change** (`search.rs:829-858`): compute `let lmr_depth = new_depth - r_ply_from_table_or_1;`
  (available before the move is made: use the tail of the reduction computation, or simply
  `new_depth - lmr[depth][moves_searched]/1024`), then
  (a) `if !in_check && lmr_depth < 12 && eval + margin(run) <= alpha { skip_remaining_quiets(); }` with
      `margin = 143 or 52` depending on whether `best_score < eval - 51` (a two-branch constant, tunable);
  (b) quiet SEE: `if !pos.see_ge(mv, -24 * lmr_depth * lmr_depth) { prune_see_quiet += 1; continue; }`
      with `lmr_depth = max(lmr_depth, 0)` — note this is 24·(1..8)² = 24…1536 cp, i.e. it actually
      *bites* at low reduced depth and relaxes at high, the opposite of the current `60*depth`;
  (c) for noisy moves replace `-20*depth²` with `-168*depth - clamp(cap_hist/32, -182*depth, 166*depth)`
      (capture-history-modulated), tunable;
  (d) move the `depth <= 6` cap off LMP and keep the `(3+d²)/(2-improving)` limit at all depths.
* **Expected**: N-table −8…−15 %; `prune_see_quiet` > 0 at every depth ≥ 2; TC gate +5…+15 Elo.
* **Cost**: ~60 LOC. **Risk**: low.
* **Gate**: accept if `prune_see_quiet > 0`, N-table ≤ 0.93×, TC gate ≥ +10 Elo LOS ≥ 90 %.

### E7 — Fail-low history updates
* **Hypothesis**: with no fail-low path the engine never learns that a quiet move was refuted *below* it;
  the ordering of moves 2..n at the parent stays stale.
* **Change** (`search.rs:1009-1071`, `history.rs`): after the move loop,
  if `best_score <= orig_alpha && !in_check && !prev.prev1.is_none()` → apply a bonus to the *previous* move
  (`self.push` chain: `update_low_ply(ply-1, prev_move, bonus)`, main history for `~side`, continuation for
  distance 1) with `bonus = a small positive constant scaled by depth` (start at 122·(depth>5)+39·!cut_node+165·(parent moveCount>8),
  as a first shape, then hand-tune), and a `+stat_bonus(depth)/4` bonus to `main[us][tt_move]` when a TT move
  exists at a fail-low node and `!cut_node`. Also add the "TT hit with a quiet fail-high move" update at
  `search.rs:531-533` (a TT cutoff with a quiet tt_move gives that move `stat_bonus(depth)`).
* **Expected**: N-table −5…−10 %; TC gate +4…+10 Elo.
* **Cost**: ~50 LOC. **Risk**: low.
* **Gate**: TC gate ≥ +8 Elo LOS ≥ 90 % (60 g) and N-table ≤ 0.96×.

### E8 — Singular extension recalibration + pricing it
* **Hypothesis**: at scale 250 the flat `−2*depth` singular beta and the `−200` triple margin do not match the
  eval distribution; `se_pct` is silently large (or `se_ext[3]` is 0 and the triple branch is dead).
* **Change** (`search.rs:876-931`): (a) `s_beta = entry.score - ((54 + 76*(tt_pv && !IS_PV)) * depth)/64`
  (depth-proportional, ~1.1–2.0 cp/ply instead of a flat 2 cp/ply); (b) double/triple margins as
  `(293*IS_PV as i32 - 195*(!is_noisy as i32))` shaped terms in *depth* units, not flat cp — concretely
  `let dbl = (293*IS_PV as i32 - 195*(capi as i32)) * depth / 64;` and keep the triple branch behind a knob;
  (c) drop the `ext = 3` branch until `se_ext[3]` proves it fires; (d) add `depth += 1` for `!IS_PV` singular
  hits with `depth < 16`.
* **Expected**: N-table −5…−15 %; TC gate +5…+12 Elo; `se_pct` falls.
* **Cost**: ~40 LOC. **Risk**: medium (extensions are where search instability lives — keep the
  `cur_double_exts` guard).
* **Gate**: `se_pct` reported, N-table ≤ 0.95×, TC gate ≥ +8 Elo LOS ≥ 90 %, EQ 50K ≥ −5 Elo.

*Also in the drawer, not in the top 8 (cheap, land after the above if the counters point at them):*
(i) corrhist normalisation (A8, 20 LOC, protects against the 007 repeat, `corrhist_weight` tunable);
(ii) split continuation tables per ply distance + i16 cont history (A8, 65 LOC);
(iii) PV-node TT cutoffs (A12, 10 LOC);
(iv) eval optimism (15 LOC);
(v) SMP helper ladder instead of depth-skipping (A12, 15 LOC — matters for 3T matches only);
(vi) the `tt.rs` age-wrap clamp.

---

## 5. Bottom line for the lead

1. Re-baseline the node table first (§0): the gap is **5.85× (d16) / 7.55× (d18)**, endgame 10.8×/18.7×.
2. Land §3 (counters) before any search change — it is ~150 LOC of pure accounting and it is the only way to
   tell a real fix from a tree shuffle. Print one `info string benchstats …` line per `go`.
3. Then E1 → E2 → E4 → E3 → E5 → E6 → E7 → E8. E1, E2 are free Elo (no information loss); E4/E3 are
   structural; E5–E8 are the selectivity re-derivation.
4. Every claim of "fewer nodes" is a N-table claim (deterministic, 30 s). Every claim of "stronger" is a
   60-game clasp; a selectivity change is expected to be **EQ-neutral or slightly EQ-negative and TC-positive**
   — the accept criterion for those is the TC gate, not the EQ gate.
5. Never compare an eval to a constant without dividing by `ev_mean_abs` (§3 counters). That is the lesson of
   EvalScale (log 019c–024) written as a measurement rather than a knob.

---

## Appendix — raw measurement log (reproducible, 2027-01-01, 1T, Hash 64, `position fen` / `go depth N`)

```
ours = bench_logs\uci_v03i.exe + weights\nnue_big_deep.bin   |   sf19 = stockfish19-turbo.exe
mid8 d16: scale250 241656 (319ms) | scale333 627593 | scale500 454217 | scale1000 128394
mid8 d18: scale250 892828 (1418ms) | scale333 1365772 | scale500 734427 | scale1000 337220
sf19 mid8 d16 53575 (146ms), d18 130423 (336ms)
sf19 d16/d18: startpos 75655/112909, kipiwete 250945/516083, mid_caro 138176/259921,
              tactical 131821/315888, endgame 277140/349024
ours d16/d18: startpos 408711/1089860, kipiwete 1060042/2074469, mid_caro 330154/890740,
              tactical 376724/1247057, endgame 3004805/6525725
mid8 d18 knob sweep (base 892828):
  TuneRfp 20 -> 296454 | 110 -> 1069755
  TuneNmp 4  -> 462886
  TuneFut 160/TuneFutDepth 140 -> 546190 | TuneFut 0/TuneFutDepth 0 -> 628219
  TuneLmrScale 1280 -> 446051 | 1536 -> 210721
  TuneLmrQuiet +128 -> 947447
  TuneSeeNoisy 0 -> 380093 | 80 -> 705405
  TuneSeeQuiet 0 -> 892828 | 200 -> 892828 | (with Fut=0) all 628219 | (with LmrScale=1536) all 210721  <-- INERT
  TuneAsp: 4->665087, 8->354650, 16->892828, 32->506361, 64->367030, 200->432867
  TuneLmrScale 1536 + TuneSeeQuiet 0 -> 210721
```

Files in `C:\Users\Affan\AppData\Local\Temp\opencode\`: `node_probe.py`, `probe2.py` … `probe6.py`
(the probe harness that produced the tables; it sets `EvalFile`, `Threads=1`, `Hash=64`, and reads the last
`info … nodes … pv …` line). Copy them into `bench_scripts/` if you want them in-repo.
`sf17_search.cpp` in the same temp dir is the SF17 source consulted for mechanism structure only.
