# HANDOFF — clean-room Rust chess engine vs Stockfish 19

Written 2027-01-01 ~18:15 local (UTC+5). Repo `C:\Users\Affan\Documents\Hackathon`
(`https://github.com/affxnx/gemini-chess-hackathon`, branch `main`). Uncommitted work at the
time of writing: the `BenchStats` instrumentation (see §9) — commit it before anything else.
Everything below is measured; numbers live in `EXPERIMENT_LOG.md` (entries 001–026).

**Priority per the owner's master directive (2027-01-01): engine only.** Gemini app, frontend,
deployment, video, branding are deferred. Audited HEAD was `c743efb`; that audit produced this
file's §5–§7.

## 1. Objective / context

- Working objective: **defeat Stockfish 19** (local `C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe`),
  in real games, equal-node efficiency and deep `go infinite`, staying lightweight
  (zero-copy `MapViewOfFile` weights, single engine for native + WASM).
- Hard rules: clean-room Rust, no copying Stockfish; `C:` free floor `>= 11 GiB` (now ~15.3 GiB free);
  never commit weights/binaries/PGNs; no LLM calls inside search.
- Machine: i5-6400 (4C/4T, AVX2/BMI2, no AVX-512), 16 GB RAM.
- Hackathon deadline Sun 2027-01-10 23:59 PT (not to distort engine research).

## 2. Where the engine stands

### Against Stockfish 19 (1T, 64 MB hash, Syzygy345 both unless noted)

| Match | Record | Elo |
|---|---|---|
| **v03i + Deep4L + EvalScale 250 vs SF19**, `15+0.15`, 40 g | **2W / 30L / 8D (15.00%)** | **−301.33 ± 147.66** (both wins = SF19 **time forfeits**) |
| same, EvalScale 1000 (`v03f`) | 1W / 36L / 3D (6.25%) | −470.44 ± 312.78 |
| **v03f + Deep4L (scale 1000) vs SF19, equal nodes 50K**, 60 g | 0W / 58L / 2D (1.67%) | −708.34 |
| **v03j + Deep4L (scale 250) vs SF19, equal nodes 50K**, 60 g | **1W / 56L / 3D (4.17%)** | **−544.69 ± 381.51** (nElo −993) |

The eval-scale fix bought ~+170 Elo at blitz **and** ~+164 Elo at equal nodes (v03f 1.67% → v03j
4.17%) — consistent, but equal-node intelligence per node is still ~540 Elo behind SF19.

### Speed (measured, idle machine)

| | ours (`v03i`+Deep4L) | SF19 | ratio |
|---|---|---|---|
| NPS 1T (`go depth 16`, startpos, 64 MB) | 802,968 | 501,026 | 1.60x |
| NPS 3T (256 MB) | 1,961,939 | 1,466,313 | 1.34x |

Eval microbenchmark (ns/eval): PST 31 | FastNet128 85 | Pairwise1L-1024 269 | Deep4L-1024 **539**.
SF19 loads a **109 MiB** net (`nn-1a298aa575a0.nnue (86896, 1024, 32, 32, 1)`); ours is 15.15 MiB.

### Node efficiency at EvalScale 250 (measured — the real gap)

`go depth N`, 1T, Hash 64, Deep4L loaded (`docs/research/search-instrumentation-plan.md` §0):

| position | ours d16 | SF19 d16 | ratio | ours d18 | SF19 d18 | ratio |
|---|---|---|---|---|---|---|
| startpos | 408,711 | 75,655 | 5.40x | 1,089,860 | 112,909 | 9.65x |
| kiwipete | 1,060,042 | 250,945 | 4.22x | 2,074,469 | 516,083 | 4.02x |
| mid8 | 241,656 | 53,575 | 4.51x | 892,828 | 130,423 | 6.85x |
| mid_caro | 330,154 | 138,176 | 2.39x | 890,740 | 259,921 | 3.43x |
| tactical | 376,724 | 131,821 | 2.86x | 1,247,057 | 315,888 | 3.95x |
| endgame | 3,004,805 | 277,140 | **10.8x** | 7,175,666 | 349,024 | **20.5x** |
| **TOTAL** | 5,422,092 | 927,312 | **5.85x** | 12,720,679 | 1,684,248 | **7.55x** |

Depth at `15+0.15` (recomputed with a correct PGN parser): ours late **12.80**, SF19 late **23.85**.

### Strength milestones vs own PST baseline (unchanged from previous handoff)

`v03f` vs `v02e` +70.44 (50K nodes, LOS 97.24%) / +82.59 (100K) / +43.66 blitz; Deep4L v1 vs PST
+544.69 ± 381.51; FastNet +52.51; Dual-Net rejected (24.17%); EvalScale chain 1000→500 +82.59,
→333 +46.60, →250 +29.02, 190 −17.39; margin-shrink `Rfp20/Fut28/FutDepth24` −29.02 ± 51.71 (kept defaults).

## 3. Correctness fixes shipped today (`v03j`, commit `170c129`)

1. **Horizon stalemate scored as a static eval.** `qsearch("7k/5K2/6Q1/8/8/8/8/8 b")` returned
   **−963** (fail→pass test `qsearch_scores_stalemate_as_draw`). Fixed with
   `movegen::has_any_legal()` (early-exit legality test) called before the stand-pat beta cutoff.
   Parity test `has_any_legal == !generate_legal.is_empty()` over 2000 fuzz plies.
   Cost: `go depth 16` startpos nodes **408,711 identical**; 663k vs 664k NPS (below noise).
2. **`go infinite` auto-exited at the depth-64 ceiling** (probe: `exited_early=True, depth=64`).
   Loop now caps at 200 and *saturates* in infinite mode → `exited_early=False`, `depth=200`,
   stop latency **28 ms**. `go infinite` at a stalemate root still returns `bestmove 0000` with no
   `info depth 0` line (SF prints `info depth 0 score cp 0` + `bestmove (none)`) — minor, open.
3. **Eval-option changes left stale caches.** `EvalFile` / `FastEvalFile` / `DualNetThreshold` /
   `EvalScale` now call `invalidate_eval_caches()` (stop + `clear_histories` + TT clear), so a
   reconfigured process behaves like a fresh one.
4. Tests: **26 engine + 3 uci pass** (Magic build), 0 warnings; Skylake build too.

## 4. Harness fixes shipped today (commit `170c129`)

- `spsa_tune.py`: parsed the **first** fastchess block (60-game match read as 20 games, −70.44
  instead of −29.02). Now: final block only, `validate_match_output` (exit code, `Finished match`,
  requested game count, W/L/D sum, crash count, PGN reconciliation), paired openings
  (`-srand seed+k -repeat`), normalised gradient `g=(s+−s−)/(2c_k)`, rejects
  `Warning; Invalid value for option …` (fastchess silently drops out-of-range knobs — the earlier
  `TuneRfp=19` runs were *not* tuned builds).
- `analyze_pgn.py` / `clock_curve.py`: python-chess parser, honours `[FEN]`/`SetUp`/move numbers,
  ignores comments. Recomputed SF19 match truth above.
- `bench_scripts/tests/test_bench_parsers.py` **18/18 pass** and fail on legacy code.
- Untouched-harness defects (file:line) listed in `docs/research/bench-infra-audit.md`
  (`run_net_duel.ps1`, `run_eqnodes.ps1`, `eval_suite.ps1`, `nps_*.py`, `deep_compare.py`,
  `pgo_build.ps1`). **Known hazard:** `run_eqnodes.ps1`/`eval_suite.ps1` set no `option.EvalFile`
  for engine B — heeding that is why `eval_suite.ps1 -EvalFileA` is used for our side only.

## 5. Research reports (all in `docs/research/`)

| file | what it gives you |
|---|---|
| `search-instrumentation-plan.md` | 697 lines. Node-efficiency programme: 12 code-level defects (A1–A12) with file:line, measured node tables, an instrumentation spec (implemented, §9), 8 ranked falsifiable experiments E1–E8 with gates. |
| `nnue-architecture-survey.md` | 537 lines. Trainer defects (no validation, v2 confounded, **v3 trains 9.1 epochs not 18 — set SUPERBATCHES=800**, `train_big.rs` clips L1W at ±1.98 for an i16/Q64 field, no seed). Net is already 15.146 MiB > 15 MiB cap; HL=960 → 14.20 MiB. Top 3 architectures, validation-set design. |
| `stockfish-loss-forensics.md` | 500+ lines. Replayed the 40-game SF19 match; 3 flagged games re-analysed with depth curves, MultiPV, ablations, root-vs-child consistency. |
| `forensics-cases.json` | 12 regression cases (FEN, move, check type, observed vs SF truth) — all fail on v03i today. |
| `bench-infra-audit.md` | §4 above in detail, plus untouched-harness defect list. |

### Forensics findings (highest signal)

1. **Root–child score inconsistency up to +259 cp** in sharp positions (`root_score(P,d)` vs
   `−root_score(P+bestmove,d−1)`), and **single-PV vs MultiPV=3 differ by 227 cp for the same move**
   (G30:P a8c8: −75 vs +152). Deterministic, TT-size independent. Prime suspects: history-dependent
   `correct_eval` (4-table CorrHist), TT-`refined` eval fed to pruning, aspiration/PVS window
   propagation. Control: 18 quiet PGN positions — only 1/18 > 60 cp (mean |Δ| 18).
2. **LMR over-prunes**: `TuneLmrScale=512` fixes G30:P's move to SF's choice (+68 vs SF +72) at 3.8x
   nodes; `TuneAsp=200` alone flips G25's blunder (25.c5) to SF's Qxe5. No single knob fixes G13;
   `all_lenient` does.
3. **Static-eval blindness** (net): −68 vs SF +222, −60 vs SF +278 in the G30 positions; every
   ablation/depth stays wrong → net/feature problem, not search.
4. Not the causes: qsearch/SEE (sees …Bxc5 at d12), TT capacity (Hash sweep flat).

## 6. My own measurement: root aspiration thrash (largest single node sink)

`BenchStats` output, 1T, Deep4L, d18:

| position | nodes | qfrac% | se% | pc% | nmp% | lmr_re% | pv_re% | first_move_cut% | root_asp_pct | root_asp_re (total/H/L) |
|---|---|---|---|---|---|---|---|---|---|---|
| startpos | 1,089,860 | 39.6 | 3.9 | 2.5 | 20.2 | 25.6 | 71.0 | 86.1 | 0.0 | 0/0/0 |
| kiwipete | 2,074,469 | 54.5 | 4.9 | 25.8 | 37.2 | 32.2 | 20.1 | 87.9 | **38.0** | 19/9/10 |
| mid8 | 892,828 | 45.6 | 4.0 | 7.4 | 26.1 | 41.2 | 133.6 | 84.2 | (3 re) | 3/1/2 |
| tactical | 1,247,057 | 42.2 | 3.7 | 4.6 | 21.9 | 46.4 | 66.4 | 85.3 | 20.6 | 5/2/3 |
| endgame | 7,175,666 | 21.4 | 11.4 | 3.3 | 0.4 | 15.0 | 22.3 | 90.1 | **62.6** | 23/1/22 |

- `TuneAsp` sweep (node counts at d18): kiwipete 16→2.07M, 32→2.17M, **64→1.49M**, 128→2.95M,
  256→1.58M; endgame 16→7.18M, 32→4.86M, **64→4.10M, 128→3.20M**, 256→4.65M.
  A wider window (64–128) removes the re-searches but is **non-monotonic** — best is a
  score-scaled window (planned), not a flat one. Aspiration re-searches are 62.6% of endgame nodes.
- `ev_mean_abs` = 122.5 (mid8), 665 (endgame): every cp-calibrated margin is ~4x too loose at
  EvalScale 250 (search plan §A2) — RFP=20 cuts mid8 d18 to 0.33x nodes, LmrScale 1536 to 0.24x.
- Other dead/inert code: `TuneSeeQuiet` is **inert** (node counts digit-identical at 0/60/200 — SEE
  early-returns true for any mover value ≤ |threshold|); qsearch delta prune `stand_pat + 950 < alpha`
  fires **0 times** in all six positions (`delta0`); `TuneSeeNoisy`, LMP, futility, history pruning
  do fire. TT hit 14–17%, TT cut 4.5–8.7% (low); LMR moves re-search rate 1.2–1.9% costing 15–46%
  of nodes; singular extension: endgame `se_fires=90,358`, 11.4% of nodes.

## 7. What is running / pending

1. **Colab A100 `trainer/colab_train_v2.ipynb`** — Deep4L **800 SB, WDL 0.75**, 8 S2 shards
   (140.09 GB, 4,377,738,697 positions), started ~14:10 local, ~4.5 h → expect ~18:40–19:00.
   Cell 6 output stays 62 chars until the cargo run ends; cell 8 verifies + downloads
   `nnue_big_deep.bin` to `C:\Users\Affan\Downloads`. **Rename the current v1 net (`nnue_big_deep_v1.bin`)
   before copying** (v1 SHA-256 `381db617f3a9d3b0b21e865983180dabeafcfe46cb8e6fbcf7e6c64f71a1d656`,
   FastNet v1 `487ec4417f0c966c498c325b0ce14d8282cb2e7581dbc1b42e220a87b17ae4e8`).
2. **Equal-node match `v03j` vs SF19** — **FINISHED**: 1W/56L/3D (4.17%), −544.69 ± 381.51,
   nElo −993.43, 12 min 40 s (`Tag v03j_eq50k`, PGN in `bench_logs`). Log in `EXPERIMENT_LOG.md`.
3. Nothing else running. `bench_logs\*\` gitignored: exes `uci_v03i/v03j/v03k.exe`, all logs/PGNs.
4. Note: `smp::tests::persistent_pool_stop_latency_and_voting` **flakes under CPU load**
   (failed while a 3-thread match ran, passes alone) — rerun before treating it as a regression.

## 8. Next steps (ordered, engine only)

1. **Commit §9's uncommitted instrumentation** + `bench_scripts/bench_stats.py` + `docs/research/*`.
2. **v2 net lands** → move v1 aside → `python trainer\verify_weights.py weights\nnue_big_deep.bin`
   → 60-game duel `5+0.05` v2 vs v1 (same binary `uci_v03k.exe`, `EvalFile` swapped) →
   re-sweep `EvalScale` (WDL 0.75 changes the output scale; 250 may no longer be optimal) →
   `15+0.15` vs SF19 rematch, equal-node 50K vs SF19.
3. **Fix `trainer/colab_train_v3_pairwise.ipynb`: `SUPERBATCHES` 400 → 800** (400 SB = 9.1 epochs,
   comment says 18), then run Pairwise1L-1024 (~2x faster eval, 269 ns) and duel at equal clock.
4. **Aspiration fix (E1)**: score-scaled window + depth backoff on repeated fail-high + fail cap;
   gate on node table (endgame/kiwipete should drop 1.7–2.2x) then 60-game `5+0.05` duel
   `run_net_duel.ps1 -OptA "TuneAsp=64"` vs default as a quick option-only screen first.
5. **Soundness investigation** (forensics finding 1): root-vs-child invariant test; ablate CorrHist
   (`correct_eval` clamp `CORR_MAX`, `history.rs:20`) and TT-`refined` eval; `single-PV == MultiPV`
   invariant. Turn `forensics-cases.json` into a Python regression harness
   (`bench_scripts/forensics_check.py`).
6. **Margin re-tune at EvalScale 250, one mechanism per 60-game duel** (E2): `TuneRfp`
   {20,30,45,60,75}, `TuneNmp` {3,4}, `TuneFut/TuneFutDepth`, `TuneLmrScale` {1100,1200}; never
   bundle them again (log 024). Option-only, no rebuild.
7. **Pawn history (E3)**, **TT in qsearch (E4)**, **LMR v2 (E5)**, **fix dead SEE-quiet prune (E6)**,
   fail-low history (E7), SE recalibration (E8) — per the search plan, each behind a knob + gate.
8. NNUE: `DeepNet<HL,IB>` generic refactor → `DeepNet<512,16>` (12.08 MiB, ~314 ns) or distilled
   Pairwise1L-512@16; independent validation set design in `nnue-architecture-survey.md`.
9. Final: PGO rebuild, full SF19 gates, docs sync.

## 9. Uncommitted work at handoff (`crates/engine/src/search.rs`, `crates/uci/src/main.rs`)

`BenchStats` node-accounting instrumentation — **built and working**, in `uci_v03k.exe`:

- `search.rs`: `pub struct BenchStats` (~48 counters) + `macro_rules! stat!`, `Searcher::bench:
  Option<Box<BenchStats>>`, `SearchLimits::bench_stats`, `SearchResult::bench_line`, counters at
  qsearch/negamax/root sites (`nodes_*`, `cutoffs*`, `prune_*`, `se_*`, `tt_*`, `lmr_*`,
  `eval_count/abs_sum/max`, `root_asp_*`, `nodes_root_asp_re`, `nodes_root_tail`,
  `node_by_move_idx`, `moves_searched_sum`, `fail_lows`, `exacts`). `BenchStats::report()` prints
  one `info string depth=… nodes=… qfrac_pct=… …` line.
- `crates/uci/src/main.rs`: `BenchStats` check option (default false), the line is printed before
  `bestmove` when enabled. **Node counts with BenchStats off are bit-identical to v03j.**
- `bench_scripts/bench_stats.py`: `--exe … --eval … --depth 18 --pos mid8|all --opt TuneAsp=8
  --threads 1 --hash 64` (defaults are 1T/64MB — the engine's UCI default is **Threads=3**, always
  set it explicitly or node counts are nondeterministic).

## 10. UCI options

`Hash`, `Threads` (default 3), `MultiPV`, `EvalFile`, `FastEvalFile`, `EvalScale` (default 250),
`DualNetThreshold` (0; do not enable with v1 nets), `SyzygyPath`, `IdleDecommitSec` (15),
`AutoStopStability` (0), `Move Overhead` (50), `BenchStats` (false), and the tuning knobs
`TuneLmrQuiet`, `TuneLmrNoisy`, `TuneRfp` (75, min 20), `TuneNmp` (3), `TuneFut` (110),
`TuneFutDepth` (95), `TuneSeeQuiet` (60 — inert), `TuneSeeNoisy` (20), `TuneLmrScale` (1024),
`TuneAsp` (16).

Load the net: `setoption name EvalFile value weights\nnue_big_deep.bin` → `info string nnue big=deep4l`.

## 11. Reproduce / commands

```powershell
# build + tests
$env:RUSTFLAGS = "-C target-cpu=skylake"
cargo test --workspace --target x86_64-pc-windows-msvc --release     # 26 engine + 3 uci
cargo build --release --target x86_64-pc-windows-msvc -p uci         # -> copy to bench_logs\uci_vXX.exe

# node-accounting report (1T, 64 MB, Deep4L)
python bench_scripts\bench_stats.py --exe bench_logs\uci_v03k.exe --eval weights\nnue_big_deep.bin --depth 18 --pos all

# equal-node 50K vs SF19 (60 games; NameB contains "sf" so SF also gets Syzygy)
powershell -File bench_scripts\eval_suite.ps1 -Mode equal_nodes -Games 60 `
  -EngineA C:\Users\Affan\Documents\Hackathon\bench_logs\uci_v03j.exe -NameA v03j_deep `
  -EvalFileA C:\Users\Affan\Documents\Hackathon\weights\nnue_big_deep.bin `
  -EngineB "C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe" -NameB sf19 -Threads 1 -HashMB 64 -Tag v03j_eq50k

# blitz 15+0.15 vs SF19
powershell -File bench_scripts\eval_suite.ps1 -Mode blitz -Games 40 -EngineA ... -NameA v03i_deep `
  -EvalFileA ...\weights\nnue_big_deep.bin -EngineB "C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe" -NameB sf19 `
  -Threads 1 -HashMB 64 -Tag v03i_vs_sf19

# option-only 60-game duel (5+0.05, concurrency 1) between two configs of one binary
powershell -File bench_scripts\run_net_duel.ps1 -Tag my_duel -Games 60 -TC "5+0.05" -Concurrency 1 `
  -Engine ...\uci_v03k.exe -NameA A -OptA "EvalFile=...\nnue_big_deep.bin;TuneAsp=64" `
  -NameB B -OptB "EvalFile=...\nnue_big_deep.bin"

python bench_scripts\tests\test_bench_parsers.py                              # 18/18
python bench_scripts\analyze_pgn.py bench_logs\foo.pgn --split 30             # correct ply/side parsing
python trainer\verify_weights.py weights\nnue_big_deep.bin
```

## 12. Environment gotchas (all learned the hard way)

- PowerShell 5.1: no `&&`, no heredocs; `$env:RUSTFLAGS = "-C target-cpu=skylake"`; always
  `--target x86_64-pc-windows-msvc`; cargo writes to stderr.
- `fastchess.exe` must run with cwd = `bench_logs`; use concurrency 1 for timing matches;
  `eval_suite.ps1` only passes `SyzygyPath` to engine B when its name contains `sf`.
- **Threads default is 3** — every deterministic node measurement must set `Threads=1`.
- Colab Pro: one active session; `bsk --scope colab-v3` session `xeqn` tab 1814608183; daemon was
  started with `--session-idle 12h` (background shell). Don't Run-All to check progress; read
  `document.querySelectorAll('.cell')[6]` output length via `bsk evaluate --unverified`.
- `cargo run --example X` needs the example in `crates/bullet_lib/Cargo.toml`; `CUDA_PATH=/usr/local/cuda`.
- Never rewrite UTF-8 files with PowerShell Get-Content/Set-Content; use the edit/write tools.
- Background `Start-Sleep` + log tail in one shell is fine; ≤60 s per sleep.
