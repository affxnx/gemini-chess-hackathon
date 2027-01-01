# HANDOFF — clean-room Rust chess engine vs Stockfish 19 (audit pack)

Written 2027-01-01 ~14:30 local (UTC+5). Repo `C:\Users\Affan\Documents\Hackathon`
(`https://github.com/affxnx/gemini-chess-hackathon`, branch `main`, HEAD `6857515`).
Everything below is measured; every number lives in `EXPERIMENT_LOG.md` with its conditions.

## 1. Objective / context

- Hackathon: **"Build the Future with the Gemini API"** (deadline Sun 2027-01-10 23:59 PT; app + video stay up to Jan 18).
- Working objective given to the agent: **defeat Stockfish 19** (local `C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe`),
  in real games, equal-node efficiency and deep `go infinite`, while staying lightweight
  (`< 15 MiB` idle Private RAM, zero-copy `MapViewOfFile` weights, single engine for native + WASM).
- Hard rules: clean-room Rust, no copying from Stockfish; `C:` SSD free floor `>= 11 GiB`; never commit weights/binaries/PGNs.

## 2. Where the engine stands

### Result against Stockfish 19 (1 thread, 64 MB hash, Syzygy345 for both unless noted)

| Match | Record | Elo | Conditions |
|---|---|---|---|
| **v03i + Deep4L (EvalScale 250) vs SF19** | **2W / 30L / 8D (15.00%)** | **−301.33 ± 147.66** | `tc=15+0.15`, 40 g, concurrency 1. Both wins are SF19 **time forfeits** |
| v03f + Deep4L (EvalScale 1000) vs SF19 | 1W / 36L / 3D (6.25%) | −470.44 ± 312.78 | same, 40 g |
| v03f + Deep4L vs SF19, equal nodes | 0W / 58L / 2D (1.67%) | −708.34 | `-each nodes=50000 tc=inf`, 60 g |

**SF19 is not defeated.** The gap is ~300 Elo at blitz and ~700 Elo at equal nodes.

### Speed (the edge collapsed with the 15 MiB net)

| | ours (`v03i`+Deep4L) | SF19 | ratio |
|---|---|---|---|
| NPS 1T (`go depth 16`, startpos, 64 MB) | 802,968 | 501,026 | 1.60x |
| NPS 3T (256 MB) | 1,961,939 | 1,466,313 | 1.34x |

Before the net (PST eval): 1.95–2.5 M NPS 1T (~4–5x SF). Per-eval cost (microbenchmark
`cargo test --release -p engine bench_eval_ns_per_node -- --ignored --nocapture`):
`PST 31 ns` | `FastNet128 85 ns` | `Pairwise1L-1024 269 ns` | `Deep4L-1024 539 ns` (was 794 before the
branchless 2x-unrolled L1). Per node we spend ~1.25 µs = 539 ns eval + ~480 ns search.

### Strength milestones vs our own PST baseline (`v02e`)

| Change | Gate | Result |
|---|---|---|
| search fix (`v03f` vs `v02e`) | equal nodes 50K / 100K | **+70.44 ± 75.32** (LOS 97.24%) / **+82.59 ± 80.80** (LOS 98.31%) |
| same | blitz `15+0.15` | **+43.66 ± 82.23** (12W/7L/21D, LOS 85.82%) |
| Deep4L v1 vs PST | equal nodes 50K | **+544.69 ± 381.51** (56W/1L/3D, nElo 993) |
| FastNet v1 vs PST | equal nodes 50K | +52.51 ± 82.30 |
| Deep4L vs FastNet | `5+0.05` | 45W/7L/8D (81.67%), Deep4L 2x slower but far stronger |
| Dual-Net (FastNet off-PV) vs Deep4L | `5+0.05` | **9W/40L/11D (24.17%) → REJECTED** |
| EvalScale 1000 → 250 (v1 net) | internal duels + SF19 | 1000→500 **+82.59**; 500→333 **+46.60**; 333→250 **+29.02**; 250→190 **−17.39**; **SF19 −470 → −301** |

### Other verified numbers

- Tests: `23/23 engine + 3/3 uci` pass on Skylake and Magic; 0 warnings; `Deep4L` SIMD/scalar parity, Finny parity, Syzygy WDL + cutoff, zero-copy `MapViewOfFile`.
- `uci.exe` ~657 KB; `engine_wasm.wasm` 324 KB (`+simd128`); idle Private RAM 5.50 MiB (3T, Hash 256 MB, Syzygy345) / 5.81 MiB post-decommit.
- `go infinite` 5 s, 3T, 256 MB (v03f, PST): Startpos **D26/seldepth 43** 5.11 MNPS; Kiwipete D22/sd 50; Middlegame D24; Syzygy KQvKR D21/sd 76 6.31 MNPS; mate-in-2 no auto-stop (`AutoStopStability=0`).
- `go infinite` 120 s, 3T (v03f, PST): Startpos **D31 / seldepth 53**, 444.7 M nodes, 4.26 MNPS avg. (Not re-measured with the NNUE.)
- PGO (`bench_scripts/pgo_build.ps1`): +4.7% NPS on a PST-profile build, +1.5% on an NNUE-profile build (measured under load).
- Warm-TT node compare (`node_compare_warm.py`, warm d15 then d17): v03d 1.25x nodes of v02e even though cold-TT was 0.86x. Endgame node counts swing wildly with tiny search changes — **node counts in the pawn endgame are NOT a strength oracle**.
- Depth at `15+0.15` (v03f, scale 1000): ours **13.46** (late 13.00) vs SF19 **23.55** (late 24.54), avg move time 0.364 s vs 0.372 s.
- Node efficiency, `mid8` `go depth N` (ours Deep4L vs SF19): d16 `128,394` vs `53,575`; d18 `337,220` vs `130,423` (**~2.5x more nodes per depth**).

## 3. What is in the repo

```
crates/engine/src/
  board.rs movegen.rs attacks.rs zobrist.rs types.rs   core (BMI2 PEXT + Magic fallback)
  tt.rs           64B lockless XOR TT, 16-byte entries, full 64-bit key check
  search.rs       negamax<IS_PV,ROOT>, PVS, aspiration, NMP+verify, RFP, razoring, LMP, futility,
                  SEE pruning, ProbCut, singular/multi-cut/double/triple/negative ext, fractional
                  tt_pv LMR, 4-table residual CorrHist, single-pass MultiPV, TuneParams (UCI knobs)
  history.rs      main/threat/capture history, cont-opp/own, low_ply, killers, counter, CorrHist
  movepicker.rs   staged picker (TT, good noisy, killer/counter, quiets by history+cont+low_ply)
  nnue.rs         unified inference: FastNet128 / Pairwise1L1024 / Deep4L1024, Finny tables,
                  lazy AccStack, AVX2 + WASM SIMD128 + scalar parity, scale_nnue_eval
                  (material-complexity + 50-move decay), EvalScale (permille, default 250)
  datagen.rs      4-way canon_key_4way dedup + 32-byte bulletformat writer + self-play CLI
  syzygy.rs       WDL behind feature `syzygy` (pyrrhic-rs 0.2.0), max_pieces cap, PV clamping
crates/uci/src/main.rs   native UCI + datagen CLI, Win32 VirtualAlloc TT + idle decommit watchdog,
                         MapViewOfFile weights, panic.log hook, all UCI options (see §5)
crates/wasm/src/lib.rs   wasm-bindgen wrapper (+simd128)
trainer/  train_fast.rs train_big.rs train_big_deep.rs verify_weights.py
          colab_train_nnue.ipynb   (v1: 4 shards, 400 SB, WDL 0.35 -> Deep4L 15.15 MiB)   DONE
          colab_train_v2.ipynb     (8 shards, 800 SB, WDL 0.75 -> Deep4L)                   RUNNING
          colab_train_v3_pairwise.ipynb (8 shards, 400 SB, WDL 0.75 -> Pairwise1L 15.02 MiB) NOT RUN
          colab_fastnet_only.ipynb (debug/early validation)
bench_scripts/  eval_suite.ps1 run_match.ps1 run_eqnodes.ps1 run_stress.ps1 run_net_duel.ps1
                analyze_pgn.py clock_curve.py nps_probe.py nps_ab.py nps_two.py node_compare.py
                node_compare_warm.py movetime_ab.py deep_compare.py spsa_tune.py pgo_build.ps1
                after_training.ps1 make_synth_net.py hf_shard_ratio.py
weights/        gitignored: nnue_fast.bin (198,976 B), nnue_big_deep.bin (15,880,768 B)  [v1]
                synth_*.bin (synthetic exact-size nets for NPS tests)
bench_logs/     gitignored: all PGNs, exes (uci_v03f/g/h/i.exe, v02e.exe ...), logs
```

Weights are **not** committed (`.gitignore`). `trainer/verify_weights.py` checks sizes, `max|l1w|`, NaN, and a startpos eval from the raw bytes.

## 4. Key findings an auditor should check first

1. **Eval-scale mismatch is worth ~+160 Elo.** The v1 Deep4L eval magnitudes are 3–6x the old PST (`kiwipete` d1: PST +85 vs NNUE −364; endgame: −150 vs −889). Scaling the final eval by 0.25 (`EvalScale=250`) via UCI recovers ~160 Elo and is now the default. This is a *compensation* for cp-calibrated search margins (RFP `75*depth`, futility `110+95*depth`, aspiration `16`, NMP `(eval-beta)/200`), not a proper re-tune. A proper SPSA/coordinate re-tune at the new scale has NOT been done (`Tune*` UCI options exist; `bench_scripts/spsa_tune.py` works but its first two runs barely moved the parameters — step sizes were too small, and 20-game evaluation points are noisy).
2. **The 6-table CorrHist (`minor_corr`/`major_corr`, gravities w/2,w/3,w/4) was a big regression** (3.5x node explosion in `mid8` at depth 17). Reverted. Same for the Phase 3A LMR tweaks (`tt_capture +1R`, `quiet_hist/8192`, capture-history reduction) and the widening time-management divisor (`49→22`, ~−50 Elo at blitz). All three were reverted; `v03f` = `v02e` TM + v03c search.
3. **Dual-Net as implemented (FastNet on non-PV, Deep4L on PV) loses ~200 Elo** because non-PV evals drive pruning. The FastNet alone is only +52 over PST (+1024 hidden is needed).
4. **The speed edge is gone with a 15 MiB net** (1.6x 1T vs 4–5x with PST). Speed must come from a smaller/faster net: Pairwise1L-1024 (269 ns/eval, notebook ready) or a 512-wide Deep4L (needs `DeepNet<512,10>` support in `nnue.rs`).
5. **Crashes**: one 40-game blitz match had 2 "disconnects" for v03c; never reproduced in 100-game `5+0.05` stress (0 crashes) or the later matches. A `panic.log` hook was added in `crates/uci` (cwd, appended) — no panic recorded since.
6. **Timeouts are environment noise**: at `5+0.05` with concurrency 2 on this 4-thread box (background Chrome/Spotify) there were 13-19 timeouts per 60-100 games for both sides. Use concurrency 1 and prefer `15+0.15` or LTC for real gates.
7. **Warm-TT node counts / single-position node counts are misleading** (see §2). Equal-node *matches* are the reliable oracle (`-each nodes=50000 tc=inf`, 60 games ≈ 4 min).

## 5. UCI options (all in `crates/uci/src/main.rs`)

`Hash`, `Threads` (default 3), `MultiPV`, `EvalFile`, `FastEvalFile`, `EvalScale` (**default 250**),
`DualNetThreshold` (>0 enables fast-on-non-PV routing; do NOT use with v1 nets), `SyzygyPath`,
`IdleDecommitSec` (15), `AutoStopStability` (0), `Move Overhead` (50),
and tuning knobs (default = current compiled constants; changing them is bit-identical at the defaults):
`TuneLmrQuiet`, `TuneLmrNoisy`, `TuneRfp`(75, min 20), `TuneNmp`(3), `TuneFut`(110), `TuneFutDepth`(95),
`TuneSeeQuiet`(60), `TuneSeeNoisy`(20), `TuneLmrScale`(1024), `TuneAsp`(16).

Load the net: `setoption name EvalFile value weights\nnue_big_deep.bin` → `info string nnue big=deep4l ...`.

## 6. How to reproduce the key measurements (PowerShell 5.1; no `&&`, no heredocs)

```powershell
# build + tests (Skylake BMI2/AVX2)
$env:RUSTFLAGS = "-C target-cpu=skylake"
cargo test --workspace --target x86_64-pc-windows-msvc --release          # 23 engine + 3 uci
cargo build --release --target x86_64-pc-windows-msvc -p uci              # target/.../release/uci.exe

# equal-node 60 games vs any opponent (fastchess must run with cwd = bench_logs)
powershell -File bench_scripts\eval_suite.ps1 -Mode equal_nodes -Games 60 `
  -EngineA C:\...\bench_logs\uci_v03i.exe -NameA v03i_deep `
  -EvalFileA C:\...\weights\nnue_big_deep.bin `
  -EngineB C:\...\v02e.exe -NameB v02e -Threads 1 -HashMB 64 -SyzygyPath "X:\none" -Tag my_test

# blitz 15+0.15 vs Stockfish 19 (NameB must contain "sf" so SF gets Syzygy too)
powershell -File bench_scripts\eval_suite.ps1 -Mode blitz -Games 40 `
  -EngineA ...\uci_v03i.exe -NameA v03i_deep -EvalFileA ...\weights\nnue_big_deep.bin `
  -EngineB "C:\Users\Affan\Apps\Stockfish19\stockfish19-turbo.exe" -NameB sf19 `
  -Threads 1 -HashMB 64 -Tag v03i_vs_sf19

# duels between two option sets of the same binary (5+0.05, 60 g, concurrency 1)
powershell -File bench_scripts\run_net_duel.ps1 -Tag my_duel -Games 60 -TC "5+0.05" -Concurrency 1 `
  -Engine ...\uci_v03i.exe -NameA A -OptA "EvalFile=...\nnue_big_deep.bin;TuneRfp=40" `
  -NameB B -OptB "EvalFile=...\nnue_big_deep.bin"

# diagnostics
python bench_scripts\node_compare.py --a X.exe --b Y.exe --depth 17
python bench_scripts\nps_two.py --a X.exe --b Y.exe --ms 700 --reps 3
python bench_scripts\analyze_pgn.py bench_logs\foo.pgn --split 30
python bench_scripts\clock_curve.py bench_logs\foo.pgn
python trainer\verify_weights.py weights\nnue_big_deep.bin
cargo test --release --target x86_64-pc-windows-msvc -p engine bench_eval_ns_per_node -- --ignored --nocapture
```

## 7. What is running right now (2027-01-01 ~14:20 local)

1. **Colab A100, `trainer/colab_train_v2.ipynb`** — started ~14:10 local: 8 `linrock/bullet-training-data` S2 shards
   (140.09 GB, 4,377,738,697 positions already streamed), **Deep4L 800 SB, WDL 0.75**; ~5 h; at the end cell 8
   verifies and downloads `nnue_big_deep.bin` to the browser (→ `C:\Users\Affan\Downloads`). Monitor with
   `bsk evaluate --scope colab-v3 ...` reading `document.querySelectorAll('.cell')[6]` output length (it stays
   ~62 chars until the cargo run finishes).
2. **Local** `bench_logs\scale250_margins.log` — 60-game duel `5+0.05`: `TuneRfp=20;TuneFut=28;TuneFutDepth=24`
   vs default, both at EvalScale 250 (tests whether the cp margins should shrink with the eval). Was at game 10/60.

## 8. Next steps (in order)

1. When v2 lands: `python trainer\verify_weights.py weights\nnue_big_deep.bin` (copy from Downloads, rename v1 to `nnue_big_deep_v1.bin` first),
   then **v2 vs v1 duel** at `5+0.05` (same binary, `EvalFile` swapped) and **equal-node 50K + `15+0.15` vs SF19**
   with the winner. Look for: does 800 SB / WDL 0.75 beat 400 SB / WDL 0.35, and does the optimal `EvalScale` shift?
2. **Train v3 `Pairwise1L-1024`** (`trainer/colab_train_v3_pairwise.ipynb`, ~1.5–2 h) and compare at equal clock
   against Deep4L v2 (expect ~1.9x NPS: 269 vs 539 ns/eval).
3. **Re-tune at the new eval scale**: the `Tune*` knobs were never tuned with a working step size. Fix `spsa_tune.py`
   steps (a ≈ 250+ with `--games 40`), or do coordinate descent on `TuneRfp`, `TuneLmrQuiet`, `TuneFut`, `TuneAsp`,
   `TuneLmrScale` at `EvalScale=250`, each 60-game duel (~15 min).
4. **Node efficiency** (2.5x worse than SF): candidates = pawn history, LMR/LMP formulas, better move ordering.
   Gate every change on equal-node matches ≥ 60 g; ignore endgame node counts.
5. Final: PGO rebuild (`bench_scripts\pgo_build.ps1`) with the chosen config, re-run the SF19 gates
   (equal-node 50K/100K, `15+0.15`, `60+0.6`, `go infinite` D35+ in 120 s), update `EXPERIMENT_LOG.md`/`ROADMAP.md`.
6. **Phase 5 (Gemini platform) has not been started** — see `README.md` §"Gemini API Runtime Architecture":
   `gemini-helium` primary, `gemini-decision-2` router, `gemini-helium` `thinking_level: "low"` fallback,
   no LLM calls in the search loop, `GEMINI_API_KEY` server-side only. Deadline Jan 10.

## 9. Environment / toolchain notes (all learned the hard way)

- Machine: i5-6400 (4C/4T, AVX2/BMI2/FMA3, **no AVX-512**), 16 GB RAM, `C:` free ~18-19 GiB (floor 11 GiB).
  Chrome/Spotify run in the background → NPS/time measurements are noisy; timing gates must run alone.
- PowerShell 5.1: no `&&`, no heredocs; set `$env:RUSTFLAGS = "-C target-cpu=skylake"`;
  always pass `--target x86_64-pc-windows-msvc`; cargo writes to stderr → `$ErrorActionPreference = "Continue"` in scripts.
- `fastchess.exe` must run with cwd = `bench_logs` (recovery files stay gitignored).
- Colab Pro: **one active session**; terminate the old runtime before starting another; `bsk` session has a 5-min idle
  timeout that CLOSES the tab → the daemon was restarted with `--session-idle 12h` (`bsk daemon start --foreground ...` running
  as a background shell). Notebook from GitHub shows a "not authored by Google" modal → click "Run anyway" → click "Run all" again.
  `cargo run --example X` needs the example registered in `crates/bullet_lib/Cargo.toml` (virtual workspace) and
  `CUDA_PATH=/usr/local/cuda` in the environment (bullet-gpu build script panics otherwise).
- `bsk` browser automation: `--scope <name>` on every call, single-quote `'@eN'` in PowerShell, `--unverified` for reads on
  pages that keep changing.
- Data: `linrock/bullet-training-data` S2 shard = 9.0 GB `.zst` → ~17.5 GB decompressed (1.96x, 32 B/position, ~550M positions).
  Decode with python-zstandard (`max_window_size=1<<31`); the zstd CLI failed on these frames.
