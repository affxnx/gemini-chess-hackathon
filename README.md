# Clean-Room Rust Chess Engine (`[ENGINE_NAME]` TBD) + Gemini API Runtime Platform

A brand-new, clean-room chess engine written in Rust from scratch for the **"Build the Future with the Gemini API"** hackathon. Final branding/name is centralized in [`crates/engine/src/meta.rs`](crates/engine/src/meta.rs) so renaming `[ENGINE_NAME]` later is a single-line change.

## Core Goals
- **Dual-Mode Playing Strength:** Climb rapidly to Depth 35–50+ in `go infinite` analysis and rival/defeat Stockfish 19 in both infinite analysis and regular timed play.
- **Zero-Allocation, Skylake-Tuned Rust Core:** BMI2 `PEXT` sliding attacks on x86_64 with portable Magic Bitboards fallback for `wasm32` SIMD128.
- **Two Targets, One Engine:**
  - `crates/engine`: Pure Rust chess core, movegen, lockless XOR TT, search, Dual-Net SIMD NNUE inference (AVX2 / WASM SIMD128 / scalar parity) and 4-way canonical self-play data generation.
  - `crates/uci`: Native Skylake `x86_64-pc-windows-msvc` UCI executable with Win32 `VirtualAlloc`/`MEM_DECOMMIT` idle RAM reclamation (`< 15 MiB` idle), `MapViewOfFile` zero-copy NNUE loading, persistent Lazy SMP, Syzygy WDL, strict `AutoStopStability=0`, and LLVM-23 PGO.
  - `crates/wasm`: Thin `wasm-bindgen` wrapper targeting `wasm32-unknown-unknown` with `+simd128` so visitors run the engine locally in their browser at `$0` server CPU cost.

## Phase 3 Dual-Net NNUE (zero-copy, both targets)
- `crates/engine/src/nnue.rs`: one generic inference path shared by every topology (`L0Table<HL, IB>`, horizontal king mirroring, Finny tables, lazy `AccStack`, 64B Bullet padding, material-complexity + 50-move eval decay).
  - **`FastNet`** = `PairwiseNet<128, 1>` — `198,928 B` raw (`194 KiB`, L2-resident) and the WASM browser net.
  - **`BigNet::Deep4L`** = `DeepNet<1024, 10>` — `15,880,736 B` raw (`15.15 MiB`): `768x10hm -> 1024 Pairwise -> 16 (i8, sparse NNZ) -> 32 (f32 SCReLU) -> 1 (x8)`.
  - **`BigNet::Pairwise1L`** = `PairwiseNet<1024, 10>` — `15,747,088 B` (`15.02 MiB`).
- Native weights load via Win32 `MapViewOfFile`: `L0` stays zero-copy in the mapping, only the `148 KiB` `Deep4L` head is repacked at load.
- Dual-Net routing (`DualNetThreshold > 0` with both `EvalFile` and `FastEvalFile` set): non-PV nodes evaluate with the L2-resident `FastNet`, PV nodes with the `BigNet`. The big accumulator is only synced on PV nodes (`AccStack::ensure_synced` replays the recorded `DirtyMove`s from the nearest synced ancestor), so the fast path never pays for the big net.
- `crates/engine/src/datagen.rs`: 4-way reflection-safe canonical dedup (`canon_key_4way`) + exact 32-byte `bulletformat::ChessBoard` writer via `uci.exe datagen --out ... --games ... --nodes ... --threads ...`.
- `crates/engine/src/syzygy.rs`: pure-Rust WDL behind the optional `syzygy` feature (`pyrrhic-rs 0.2.0`), enabled in `uci`, excluded from the WASM build.
- `trainer/`: Bullet CUDA trainers (`train_fast.rs`, `train_big.rs`, `train_big_deep.rs`), `verify_weights.py`, and the 1-click `trainer/colab_train_nnue.ipynb` for Colab Pro A100.

### Loading the trained weights (v1, 2027-01-01)
`weights/` is gitignored; the trained nets are `nnue_big_deep.bin` (`15,880,768 B`) and `nnue_fast.bin` (`198,976 B`),
both bit-verified against `crates/engine/src/nnue.rs` by `trainer/verify_weights.py`.

```
setoption name EvalFile value weights\nnue_big_deep.bin     # Deep4L 1024 hidden - the strength net
```
Measured on the A100 run: `Deep4L` is `+544.69 Elo` over the PST at equal nodes; `FastNet` is only `+52.51`
and Dual-Net routing (`DualNetThreshold > 0`) *loses* ~200 Elo because non-PV evaluations drive most pruning
decisions. Keep `DualNetThreshold = 0` and load only `EvalFile`.

## Gemini API Runtime Architecture (Phase 5)
No LLM calls ever happen inside the alpha-beta search loop. The Rust engine stays 100% pure local compute and is exposed as structured tools (`analyze_multipv`, `verify_line`, `compare_moves`, `detect_tactics`, `audit_game`) to the server-side backend holding `GEMINI_API_KEY`:
- **Primary Reasoning & Tool-Calling Agent:** `gemini-helium` (Interactions API)
- **Fast Move/Position Classifier & Router:** `gemini-decision-2` (Decisions API, `v1beta`)
- **Default Lightweight Tier & Universal API Fallback:** `gemini-helium` with `generation_config: { thinking_level: "low" }` (replaces `gemini-3.8-flash` / `gemini-3.5-flash-lite` and serves as automatic fallback on `429`/`503`/timeout/errors with exponential backoff + jitter)
- **Optional Spoken Analysis / Accessibility:** `gemini-3.8-flash-tts` / `gemini-live-1` (falling back to text via `gemini-helium` with `thinking_level: "low"`)

> Deprecated models (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`, `gemini-4-argon`) are strictly forbidden.

## Build & Test Commands (Windows PowerShell 5.1)
```powershell
# Run full unit & Perft tests (portable magic bitboards backend)
cargo test --target x86_64-pc-windows-msvc --workspace --exclude engine-wasm

# Run full unit & Perft tests (Skylake BMI2 PEXT backend)
$env:RUSTFLAGS = "-C target-cpu=skylake"
cargo test --target x86_64-pc-windows-msvc --workspace --exclude engine-wasm

# Build native Skylake release UCI binary
$env:RUSTFLAGS = "-C target-cpu=skylake"
cargo build --release --target x86_64-pc-windows-msvc -p uci

# Build WASM SIMD128 library
$env:RUSTFLAGS = "-C target-feature=+simd128"
cargo build --release --target wasm32-unknown-unknown -p engine-wasm
```

## Setup (Gemini API Key for Phase 5)
Copy `.env.example` to `.env` and place a **fresh, dedicated hackathon-project `GEMINI_API_KEY`** into `.env`. Never hardcode API keys or expose them in client bundles.

## Open-Source & Dataset Disclosures
- **Clean-room status:** 100% original Rust code built from scratch in this repository. No files or git history copied from any prior repository.
- **Rust crates:** `crates/engine` with default features is `std`-only with zero dependencies. `pyrrhic-rs 0.2.0` (MIT) is an optional dependency behind the `syzygy` feature, enabled only by `crates/uci`. `crates/wasm` uses `wasm-bindgen` (MIT/Apache-2.0).
- **Training toolchain:** `jw1912/bullet` (MIT) CUDA trainer, used on Google Colab Pro (A100) to train the network topologies implemented in `crates/engine/src/nnue.rs`.
- **Datasets:** `linrock/bullet-training-data` (Hugging Face, `bulletformat::ChessBoard` shards derived from Leela Chess Zero training runs, ODbL). Data stays on Colab/Drive; only compact quantized weights (`< 20 MiB`) land in the gitignored `weights/` folder.
- **Benchmarking tools (external, read-only):** Stockfish 19 reference opponent, `fastchess` SPRT runner, Syzygy 3–4-piece WDL tablebases.
