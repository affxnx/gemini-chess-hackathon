# Clean-Room Rust Chess Engine (`[ENGINE_NAME]` TBD) + Gemini API Runtime Platform

A brand-new, clean-room chess engine written in Rust from scratch for the **"Build the Future with the Gemini API"** hackathon. Final branding/name is centralized in [`crates/engine/src/meta.rs`](crates/engine/src/meta.rs) so renaming `[ENGINE_NAME]` later is a single-line change.

## Core Goals
- **Dual-Mode Playing Strength:** Climb rapidly to Depth 35–50+ in `go infinite` analysis and rival/defeat Stockfish 19 in both infinite analysis and regular timed play.
- **Zero-Allocation, Skylake-Tuned Rust Core:** BMI2 `PEXT` sliding attacks on x86_64 with portable Magic Bitboards fallback for `wasm32` SIMD128.
- **Two Targets, One Engine:**
  - `crates/engine`: Pure Rust (`std`-only, zero external dependencies) chess core, movegen, lockless XOR TT, search, and (Phase 3) SIMD NNUE inference.
  - `crates/uci`: Native Skylake `x86_64-pc-windows-msvc` UCI executable with Win32 `VirtualAlloc`/`MEM_DECOMMIT` idle RAM reclamation (`< 15 MiB` idle), `MapViewOfFile` zero-copy NNUE loading, persistent Lazy SMP, Syzygy WDL, strict `AutoStopStability=0`, and LLVM-23 PGO.
  - `crates/wasm`: Thin `wasm-bindgen` wrapper targeting `wasm32-unknown-unknown` with `+simd128` so visitors run the engine locally in their browser at `$0` server CPU cost.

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
- **Rust crates:** `crates/engine` and `crates/uci` have zero external crate dependencies; `crates/wasm` uses `wasm-bindgen` (MIT/Apache-2.0).
- **Planned future components:** CC0 chess datasets and `Bullet` CUDA trainer (MIT) for Phase 3 NNUE training on Google Colab Pro will be itemized here as soon as introduced.
- **Benchmarking tools (external, read-only):** Stockfish 19 reference opponent, `fastchess` SPRT runner, Syzygy 3–4-piece WDL tablebases.
