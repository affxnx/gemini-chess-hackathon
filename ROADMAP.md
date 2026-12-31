# Engineering Roadmap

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
- AVX2 INT16/INT8 + WASM SIMD128 SCReLU Pairwise NNUE with horizontal king mirroring, King Buckets (`768x16 -> 1024+`), `8` output buckets, Finny Tables
- Dual-Net inference: L2-resident Fast Net for easy/pruned nodes + Big Net for sharp/contested nodes (`< 15-20 MiB` native via `MapViewOfFile`)
- `Bullet` CUDA training on Colab Pro A100 streaming CC0 datasets + iterative self-play from 5 TB Google Drive
- Strict 4-way reflection-safe dedup (`canon_key_4way`) and calibrated low-WDL distillation on held-out validation

## Phase 4 — SPSA Tuning, LLVM-23 PGO & Dual-Mode Stockfish 19 Push
- SPSA / coordinate tuning of search margins, LMR curve, singular/ProbCut thresholds, TT PV preservation, history gravity, MultiPV reuse, TM
- True LLVM-23 PGO Skylake binary (`x86_64-pc-windows-msvc`, `-C target-cpu=skylake`, `lto=fat`, `codegen-units=1`, `panic=abort`)
- Syzygy 3-4-piece WDL root + interior probing
- Dual-Mode benchmarks vs Stockfish 19: Regular (`equal-node` + `equal-clock` STC/LTC/3T) & Infinite Mode (`D20->D30->D35->D40+`, `MultiPV=5` overhead, deep tactical/fortress/positional suites)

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
