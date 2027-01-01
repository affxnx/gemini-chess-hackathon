# Colab Pro A100 NNUE Training Pipeline (`jw1912/bullet` CUDA)

Trains our exact Dual-Net architectures matching [`crates/engine/src/nnue.rs`](../crates/engine/src/nnue.rs) **byte-for-byte** (supporting both raw and Bullet's 64-byte padded `quantised.bin`).

**1-Click Colab Pro A100 Notebook:**
https://colab.research.google.com/github/affxnx/gemini-chess-hackathon/blob/main/trainer/colab_train_nnue.ipynb

## Network Topologies & Exact Quantized Sizes
| Network | Topology | Output Buckets | Quantization | Raw / 64B-Padded Size | Role |
|---|---|---|---|---|---|
| **Deep4L Big Net** (`nnue_big_deep.bin`) | `768x10hm -> 1024 Pairwise -> 16 (i8, sparse NNZ) -> 32 (f32 SCReLU) -> 1` (`l0f` merged) | `MaterialCount<8>` | `QA=255`, `Q1=64`, `EVAL_SCALE=400` (`\|l1w_i8\| <= 127`) | `15,880,736 B` / `15,880,768 B` (`15.15 MiB`) | Primary high-expressiveness eval for **Blitz/Rapid/LTC & deep `go infinite`** |
| **Pairwise1L Big Net** (`nnue_big.bin`) | `768x10hm -> 1024x2 -> 1` (`l0f` merged) | `MaterialCount<8>` | `QA=255`, `QB=64`, `EVAL_SCALE=400` (`\|l1w_i16\| <= 127`) | `15,747,088 B` / `15,747,136 B` (`15.02 MiB`) | Optional A/B baseline vs `Deep4L` |
| **Fast Net** (`nnue_fast.bin`) | `768x1 -> 128x2 -> 1` | `MaterialCount<8>` | `QA=255`, `QB=64`, `EVAL_SCALE=400` (`\|l1w_i16\| <= 127`) | `198,928 B` / `198,976 B` (`194.3 KiB`) | L2-resident Dual-Net fast path + compact WASM SIMD128 browser net |

## Open Data Disclosures
- **`linrock/bullet-training-data`** (Hugging Face): S2 shards (`iter-1..iter-8`, ~800M+ positions) in `bulletformat::ChessBoard` 32-byte format (`.bullet.bin.zst`, derived from Leela Chess Zero ODbL/CC0 training runs).
- **`linrock/test80-2024`** (Hugging Face, optional expansion): open Leela Chess Zero `test80` self-play data.
- **Self-play refinement (Phase 3C+):** generated cleanly by our own engine via `uci.exe datagen --out ... --games ... --nodes 20000 --threads 3 --openings ...` (higher-depth targets, NOT just bullet data!) with **4-way symmetry deduplication (`canon_key_4way`)** and strict train/validation split separation.

## Running on Google Colab Pro (A100 GPU + 5 TB Google Drive)
1. Open the 1-click Colab URL above (or upload `trainer/colab_train_nnue.ipynb` to Drive).
2. Select **Runtime → Change runtime type → A100 GPU (High-RAM)**.
3. Run all cells top-to-bottom:
   - Streams 4 `linrock/bullet-training-data` S2 shards onto Colab NVMe one at a time
     (**0 bytes** on local `C:` SSD). One shard is ~9.0 GB compressed -> ~17.6 GB decompressed
     (measured 1.96x, 32 B/position, ~550M positions), so the 4-shard set is ~70 GB / ~2.2B
     positions and each `.zst` is deleted right after decompression. 8 shards (141 GB) does not
     fit a Colab disk.
   - Trains `FastNet` (`100` superbatches, ~3 min) and **`Deep4L BigNet`** (`400` superbatches,
     ~35–65 min; 40B samples = ~18 epochs over 2.2B positions).
   - Verifies both outputs with `verify_weights.py` (byte sizes, `|l1w| <= 127`, zero NaN/Inf, startpos sanity eval).
   - Saves final compact `.bin` weights to `/MyDrive/GeminiChessHackathon/weights/`.
4. Download **only** `nnue_big_deep.bin` (`15.15 MiB`) and `nnue_fast.bin` (`194 KiB`) into `C:\Users\Affan\Documents\Hackathon\weights\` (gitignored!).
5. Load in `uci.exe` via `setoption name EvalFile value ...`, `setoption name FastEvalFile value ...`, and `setoption name DualNetThreshold value 450` (auto-detected `deep4l` vs `pairwise1l`!).
