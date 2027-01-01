# Engineering Roadmap

## North Star — Talos, defeat Stockfish 19

Measured opponent (this machine, `stockfish19-turbo.exe`, 2027-01-01):

| Metric | Stockfish 19 turbo | Our engine | Gap |
|---|---|---|---|
| NPS 1T (startpos D20) | `0.49 MNPS` | `2.1–2.5 MNPS` | **we are ~4–5x faster per core** |
| NPS 3T (startpos D20) | `1.47 MNPS` | `5.2–7.3 MNPS` (v03b) | **we are ~3.5–5x faster** |
| Nodes to depth 20 (6 pos, 1T, 64 MB) | `3,805,888` | `19,023,500` (v03c) | **5.0x more nodes** (startpos 2.9x, endgame 14.9x) |
| Nodes to depth 20 (startpos) | `561,898` | `1,625,204` | 2.9x |

Strategy: NPS is already won. The gap is **elo per node** (eval accuracy + search selectivity).
Every step below is gated on measured numbers, not adjectives.

### Targets (in order, each measurable)
- **T1 — `Deep4L` v1 NNUE loaded** (Colab Pro A100, 4 S2 shards ≈ 2.2B positions): equal-node `50K` vs `v02e` PST **≥ +300 Elo**; `go infinite` 5s 3T startpos **≥ D28** (v03b was D26).
  - **MET (strength)**: `+544.69 ± 381.51` Elo at 50K nodes (56W/1L/3D), `LOS 100%`. Infinite-depth target not yet re-measured with the net.
- **T2 — node efficiency at depth**: close "nodes to depth 20" from **5.0x → ≤ 3.0x** of SF19 via eval + search selectivity.
  - **OPEN**: with Deep4L the *depth* gap inverted the other way (SF 23.5 vs ours 13.5 at `15+0.15`); the NNUE eval
    magnitudes are 3–6x the PST's so every cp-calibrated pruning margin is now mis-scaled (`EXPERIMENT_LOG.md` 019c).
- **T3 — real games**: beat SF19 head-to-head at `15+0.15` (40g+) or lose by < 50 Elo; then `60+0.6` (LTC) LLR > 0.
  - **NOT MET**: `v03f + Deep4L` vs SF19 `15+0.15` = **1W / 36L / 3D = 6.25%, −470.44 Elo**; equal-node 50K = 0W/58L/2D (−708).
    Our ~1.5x NPS edge recovers ~240 Elo of the node gap, so **eval + search selectivity is the deficit**.
- **T4 — infinite mode**: reach **D35+ within 120 s** on 3T (`go infinite`) and match SF19's depth on the same clock.
  - Baseline (PST, 3T): **D31 / seldepth 53** in 120 s (`444.7M` nodes, `4.26 MNPS` average).
- **T5 — PGO** Skylake binary: ≥ +5% NPS at equal depth, `C:` free disk ≥ 11 GiB maintained.
  - Measured `+4.7%` NPS on a PST-profile build, `+1.5%` on the NNUE-profile build (under load).
- **T6 — self-play v2/v3**: `datagen` at 15K–40K nodes/move with `canon_key_4way`, retrain, re-run T1–T4 with no regression.
  - Planned as the `trainer/colab_train_v2.ipynb` run (8 shards, 800 SB, WDL 0.75). Local datagen volume is negligible
    vs the 2.2B-position dataset (2 000 games at 20K nodes/move ≈ 160M nodes ≈ 1 minute of A100 training), so v2 is
    a dataset/superbatch scale-up rather than a self-play run.

## Phase 1 — Clean-Room Repo, Board, MoveGen, TT, Strict UCI & WASM SIMD128
- [x] Initialize clean-room Cargo workspace (`engine`, `uci`, `engine-wasm`), `.gitignore`, `.env.example`, docs
- [x] Implement `types`, `zobrist`, `attacks` (BMI2 `PEXT` + Magic Bitboards fallback), `board`, `movegen`
- [x] Implement 64B-aligned Lockless XOR `TranspositionTable` with pluggable Win32 `VirtualAlloc`/`MEM_DECOMMIT`
- [x] Minimal bootstrap `eval` + `search` (iterative deepening, `MultiPV`, `AutoStopStability=0`, strict stop/flush)
- [x] Implement `crates/uci` with Win32 `VirtualAlloc` + `MapViewOfFile` + `BelowNormal` priority + idle decommit watchdog
- [x] Implement `crates/wasm` (`wasm-bindgen` + `wasm32-unknown-unknown` `+simd128`)
- [x] Verify 5/5 Perft (`12,151,656`), invariant checks, attack equivalence, TT & Win32 memory tests on both backends
- [x] Benchmark Perft MNPS, verify UCI stop latency & idle RAM reclamation, log in `EXPERIMENT_LOG.md`, commit

## Phase 2 — Grandmaster Alpha-Beta & Infinite-Mode Search
- [x] Const-generic `negamax<const IS_PV: bool, const ROOT: bool>`, PVS, Aspiration Windows, Check Extensions, IIR (`d >= 3`)
- [x] Quiescence Search (SEE pruning, capture history, legal check evasions; NO recursive TT probe/store on 6 MB L3)
- [x] SPRT-gated layers: NMP + verification (`d >= 12`), RFP, Razoring, LMP, Futility/History/SEE pruning, ProbCut (`d >= 5`)
- [x] L2-resident compact history: Killer/Counter/Capture History, `1/2/4/6-ply` ContHist, Threat-Aware History, Multi-Table Residual CorrHist (`best_score - static_eval`)
- [x] Deep Infinite-Mode search: Singular Extensions + Multi-Cut + Double + Negative Extensions, `tt_pv` fractional LMR (1024ths + do-deeper/shallower)
- [x] Single-pass `MultiPV` (`1.75×–2.55×`, target `<= 1.2×` in Phase 4), Node-Fraction Time Management (0-timeout verified), Thread-Diverse Persistent Lazy SMP (`Threads=3` default, `177–247 µs` stop latency) + `best_thread` voting (`+168.40 Elo` 3T vs 1T)

## Phase 3 — Colab Pro A100 Dual-Net NNUE Architecture & Training
- [x] Unified SIMD NNUE inference (`crates/engine/src/nnue.rs`): AVX2 INT16/INT8 + WASM SIMD128 + scalar parity, horizontal king mirroring, `768x10hm` king buckets, `8` `MaterialCount` output buckets, Finny tables, lazy accumulator stack, 64B Bullet padding
- [x] Three topologies from one generic path: `FastNet = PairwiseNet<128,1>` (`194 KiB`), `BigNet::Pairwise1L = PairwiseNet<1024,10>` (`15.02 MiB`), `BigNet::Deep4L = DeepNet<1024,10>` (`15.15 MiB`, `16 -> 32 -> 1` head)
- [x] Zero-copy `MapViewOfFile` weight loading (`~0 MiB` Private RAM overhead) and Dual-Net threshold routing
- [x] `crates/engine/src/datagen.rs`: exact 32-byte `bulletformat::ChessBoard` writer, `canon_key_4way` 4-way reflection-safe dedup, multi-threaded self-play CLI
- [x] Bullet CUDA trainers + `verify_weights.py` + 1-click `trainer/colab_train_nnue.ipynb` (disk-safe shard streaming)
- [ ] Train `Deep4L` v1 + `FastNet` on Colab Pro A100 (`linrock/bullet-training-data` S2), validate vs PST baseline
- [ ] Self-play refinement (`datagen` at `15K–40K` nodes/move) + `v2`/`v3` retrain with calibrated low-WDL distillation on a held-out split
- [ ] Architecture scaling (`1024 -> 1536` pairwise hidden or `16` input buckets) only if measured beneficial

### v2 architecture candidates (driven by the measured NPS table in `EXPERIMENT_LOG.md` entry 010)
| Candidate | L0 bytes | Expected NPS (1T) | Why |
|---|---|---|---|
| `FastNet128` (`768x1 -> 128 pair`) | `196 KB` | `~1.9 M` | L2-resident, ~free vs PST; weakest eval |
| **`FastNet256`** (`768x1 -> 256 pair`) | `393 KB` | `~1.5 M` (estimate) | still L2/L3-resident, 2x capacity |
| `Pairwise1L1024` (`768x10hm -> 1024x1`) | `15.0 MiB` | `0.7–0.96 M` | 2x faster than Deep4L at same L0 |
| `Deep4L1024` (`768x10hm -> 1024 -> 16 -> 32 -> 1`) | `15.0 MiB` | `0.36–0.45 M` | strongest eval, SF-class speed only |
| `Deep4L512` (`768x10hm -> 512 -> 16 -> 32 -> 1`) | `7.5 MiB` | `~0.8 M` (estimate) | half the L0 traffic of 1024 |

Rule: pick the architecture that wins **equal-clock** play, not the one with the lowest equal-node loss.
Dual-Net routing (`DualNetThreshold > 0`) uses the fast net off-PV and the big net on PV, so the big net's
per-node cost only applies where moves are actually chosen.

## Phase 4 — SPSA Tuning, LLVM-23 PGO & Dual-Mode Stockfish 19 Push
- [x] Syzygy 3–4-piece WDL root + interior probing (`crates/engine/src/syzygy.rs`, `max_pieces=4` cap for the `Syzygy345` set, root blunder filter, PV score clamping)
- [x] Time management rebuilt after the blitz `15+0.15` starvation regression (see `EXPERIMENT_LOG.md` entries 006–007): widening moves-to-go `49 -> 22`, tight `40%/55%` caps, `max_mult = 2`, noise-tolerant score-drop factors
- [ ] SPSA / coordinate tuning of search margins, LMR curve, singular/ProbCut thresholds, TT PV preservation, history gravity, MultiPV reuse, TM — calibrated on the real `Deep4L` NNUE, gated on multi-TC + equal-node
- [ ] LLVM-23 PGO Skylake binary (`x86_64-pc-windows-msvc`, `-C target-cpu=skylake`, `lto=fat`, `codegen-units=1`, `panic=abort`), `.profraw`/`.profdata` deleted immediately after merge
- [ ] Dual-Mode benchmarks vs Stockfish 19: Equal-Node (`50K–500K` nodes/move), equal-clock STC/Blitz/LTC (`15+0.15`, `60+0.6`), and Infinite Mode (`D25 -> D35 -> D40+`, `MultiPV=5` overhead, deep tactical/fortress/positional suites)

## Phase 5 — Live Gemini API Runtime Web Platform & Public Deployment
- Browser-native WASM SIMD128 chess engine (`$0` server CPU, live `go infinite` + play)
- Thin server backend securely holding `GEMINI_API_KEY` (never leaked to client JS) with exponential backoff + jitter on `429`/`503`
- Interactions API model plan:
  - `gemini-helium` — primary reasoning + structured engine tool-calling agent (`analyze_multipv`, `verify_line`, `compare_moves`, `detect_tactics`, `audit_game`)
  - `gemini-decision-2` (`v1beta` Decisions API) — ultra-fast move/mistake classifier & router
  - **`gemini-helium` (`thinking_level: "low"`)** — default lightweight tier AND universal API fallback (replaces `gemini-3.8-flash` / `gemini-3.5-flash-lite`)
  - `gemini-3.8-flash-tts` / `gemini-live-1` — optional spoken analysis (falls back to `gemini-helium` `thinking_level: "low"` text)
- Engine Lab & Stockfish 19 Benchmark Telemetry view
- Public deploy (zero paywall, tested in Incognito) kept live through Jan 18, 2027

## Phase 6 — Pre-Submission Audit & Package
- Key-leak scan (repo + client bundle)
- Incognito URL verification
- Final `README.md` with transparent CC0 & open-source disclosures
- 150–300 word Gemini API write-up
- 60–120s public/unlisted demo video (real working app visible in first 20s)
- Submit before Sunday, January 10, 2027 at 11:59pm PT

## Skylake & Storage Hard Invariants
- Intel Core i5-6400: 32 KB L1d / 32 KB L1i, 256 KB L2, 6 MB shared L3; AVX2, BMI2, FMA3, POPCNT, LZCNT/TZCNT, SSE4.2 (no AVX-512)
- `C:` SSD free disk floor: NEVER below `11 GiB` free
- Idle Private RAM target: `< 10–15 MiB` via Win32 `VirtualAlloc` + `IdleDecommitSec=15` `MEM_DECOMMIT`
- Strict `AutoStopStability=0`, flush final completed depth `info` before `bestmove`, `< 1 ms` stop latency
- Protected paths untouched: `Chess-And-System`, `RX570FanGuard`, `KeyRemap`, `PCFixBackups`, En Croissant `engines.json`
