# NNUE architecture & training survey — clean-room Rust engine vs Stockfish 19

Author: architecture/literature research subagent (read-only), 2027-01-01.
Scope: (1) trainer-config audit, (2) validation-set architecture, (3) 2026 SOTA survey,
(4) next three networks, (5) distillation protocol.

**Evidence labels used throughout:** `[measured]` = in `EXPERIMENT_LOG.md` on this box;
`[derived]` = arithmetic from measured constants; `[lit]` = published source (URL given);
`[estimate]` = a model extrapolation — treat as a hypothesis with the stated band.

---

## 0. The five things that matter most (read this even if you read nothing else)

1. **The 15 MiB net cap is already breached.** `nnue_big_deep.bin` = 15,880,768 B =
   **15.146 MiB**, `nnue_big.bin` = 15,747,088 B = **15.018 MiB**. Worse, the L0 table alone at
   `INPUT_BUCKETS=10, HL=1024, i16` is `(10*768*1024 + 1024) * 2 = 15,730,688 B` = 15.002 MiB,
   i.e. **2,048 B over a strict 15 MiB budget before any head layer is added**. `[derived]`
   If "15 MiB max" is a hard rule, *no* 1024-wide 10-bucket i16 net can comply. Cheapest
   compliant variant: `HL = 960` (multiple of 32 for SIMD) → 14,889,408 B = 14.20 MiB;
   or reinterpret the limit as decimal 15 MB (then even HL=992 fits at 14.67 MiB).
   **Decision needed from the lead before more training time is spent.**
2. **v2 is a confounded, unvalidated run.** WDL 0.35→0.75, data 4→8 shards and 400→800 SB all
   changed in one step, and `test_set: None` means there is no held-out number anywhere. `[measured]`
3. **v3 (`colab_train_v3_pairwise.ipynb`) would be trained at HALF the data exposure of v2**
   (400 SB × 100.0M samples = 40B over 4.38B positions = **9.1 epochs**, not the "~18 epochs"
   the notebook comment claims). The Deep-vs-Pairwise comparison at equal width would be
   confounded by epochs. `[derived]`
4. **Speed is the wrong primary lever.** Deep4L beat FastNet by 45W/7L/8D **at equal clock
   despite being 2× slower** `[measured]`; and a 1.3× NPS gain is worth only ~+20–25 Elo
   (≈ +50–60 Elo per doubling). The 300 Elo gap to SF19 is eval quality + search efficiency,
   not ns/eval. Shrinking the net is worth doing only if the strength holds.
5. **The file budget's binding variable is `INPUT_BUCKETS × HL`, and `INPUT_BUCKETS` is free in
   time.** The accumulator update cost depends on `HL` only (row width), never on the number
   of buckets `[derived from nnue.rs L0Table::add1_sub1]`. More buckets cost bytes + data,
   not ns. So the 15 MiB should be spent on buckets/features, and only reciprocally on HL.

---

## 1. Trainer-config audit

### 1.1 What is correct (checked, do not re-derive)

| Check | Result |
|---|---|
| `train_big_deep.rs` is bullet's `examples/progression/4_multi_layer.rs` verbatim plus env overrides | ✅ `[lit]` https://github.com/jw1912/bullet/blob/main/examples/progression/4_multi_layer.rs |
| `BUCKET_LAYOUT` (32 entries, 10 buckets, horizontally mirrored) == `nnue.rs::BIG_BUCKET_LAYOUT` | ✅ identical arrays (`train_big_deep.rs:48-57` vs `nnue.rs:28-37`) |
| `MaterialCount::<8>` output bucket == `nnue.rs::output_bucket` | ✅ bullet: `divisor = 32.div_ceil(N)` → `(occ-2)/4`; engine: `(pcs-2)/4`, clamp 7. Same for 2..32 pieces. |
| Save format vs engine byte layout (Deep4L) | ✅ re-derived: `(10*768*1024+1024)*2 + 8*16*1024 + 8*16*4 + 8*32*16*4 + 8*32*4 + 8*32*4 + 8*4 = 15,880,736` = `nnue.rs:787` `raw_bytes()`. |
| Save format vs engine byte layout (Pairwise1L-1024) | ✅ `(7864320+1024)*2 + 8*1024*2 + 16 = 15,747,088` = `nnue.rs` `raw_bytes()`. |
| Pairwise product fixed point | ✅ engine `p = (a*b)>>9`, `p ∈ [0,127]`; `L1_DEQUANT = 512/(255²·64)` reproduces the float product `(a/255)(b/255)` to within 0.4 % (truncation bias). |
| `eval_scale: 400.0` (trainer) == `EVAL_SCALE=400` (`nnue.rs:17`) == `verify_weights.py:16` | ✅ consistent (but triplicated — see D-12) |
| Quantisation factors QA=255 / QB=64 | ✅ consistent between `quantise::<i16>(255)` / `quantise::<i8>(64)` and the engine. |
| `l1w` clip ±1.98 is exactly the i8/Q=64 representable range | ✅ and the trainer refuses to save on overflow `[lit]` bullet `docs/4-saved-networks.md`. |

### 1.2 Defects (severity, file:line, fix)

| # | Sev | Defect | Evidence / line | Fix |
|---|---|---|---|---|
| **D-1** | **HIGH** | **No validation set anywhere.** `test_set: None` in all three trainers; the run has no held-out loss, no early-stop signal, no way to detect over-fitting or a wrong LR schedule. | `train_big_deep.rs:146`, `train_big.rs:135`, `train_fast.rs:88` | bullet already supports it: `LocalSettings { test_set: Some(TestDataset::at("/content/data/val.data")), .. }` (`use bullet_lib::trainer::settings::TestDataset;`, default `freq: 32` batches). Needs a val file — §2. |
| **D-2** | **HIGH** | **Confounded v2.** Three variables moved at once: WDL 0.35→0.75, shards 2.19B→4.38B positions, SB 400→800. Nothing learned about which caused what. | `colab_train_v2.ipynb` cell 6 (`SUPERBATCHES: '800'`, `WDL_WEIGHT: '0.75'`), vs v1 (`colab_train_nnue.ipynb` 400 / 0.35) | Never change two of {data, WDL, SB, arch} in one arm. From here: one arm = one change, judged on val MSE **and** a 60-game equal-node match. |
| **D-3** | **HIGH** | **v3 trains for 9.1 epochs, not 18.** `400 SB × 6104 × 16384 = 40.0B` samples over 4.38B positions = 9.1 epochs. The comment in cell 6 says "~18 epochs over 4.38B positions" — arithmetic error carried over from v1 (which used 2.19B positions). Result: Pairwise1L-1024 would be compared to Deep4L-1024 (18.3 epochs) at half the data exposure. | `colab_train_v3_pairwise.ipynb` line 183 comment; cell 6 `SUPERBATCHES: '400'` | Set `SUPERBATCHES: '800'` for v3, or state explicitly that the arm is "equal *samples*, not equal *epochs*" and accept that the arch comparison is confounded. Also fix the comment. |
| **D-4** | **HIGH** | **WDL changes the output scale, and nothing re-measures the eval scale after a WDL change.** bullet target = `wdl·result + (1−wdl)·σ(score/400)` (source below), so raising wdl 0.35→0.75 pushes targets toward 0/1 → larger logit magnitudes → optimal `EvalScale` moves. v2 will need a fresh `EvalScale` sweep; reusing 250 is a guess. | bullet `crates/bullet_lib/src/value.rs` `make_mapper`: `targets[0] = blend*result + (1-blend)*score`; `[lit]` talkchess reports a WDL ramp inflating outputs and worth "+15.9 Elo" on its own: https://talkchess.com/viewtopic.php?t=86757 | After v2 lands: sweep `EvalScale` (e.g. 250/190/150/120, each 60 g at 5+0.05) *before* judging v2 vs v1. Use the calibration slope metric (§2.3) to predict the new optimum instead of a blind sweep. |
| **D-5** | MED | **`hl_size` is hardcoded, so 768/512 nets need a trainer edit that also silently changes the net identity** (no `NET_ID`), and the checkpoint dir `nnue_big_deep-<SB>` collides between v1 and v2 runs. | `train_big_deep.rs:43` (`let hl_size = 1024;`), `:127` (`net_id: "nnue_big_deep"`), `:130-134` steps | Add `HL`, `L2`, `NET_ID`, `SEED`, `BPS` env vars. `.seed(u64)` exists on `ValueTrainerBuilder` (`builder.rs: pub fn seed(mut self, seed: u64) -> Self`) and is never called — **every run is an unreproducible random init**, so run-to-run variance is unknown. |
| **D-6** | MED | **Not enough checkpoints, and only the last one is downloaded.** `save_rate: 40` → checkpoints at 40,80,…,800 exist on Colab's ephemeral disk; cell 8 copies only `-800`. No strength-vs-superbatch curve exists, so "is 800 SB enough / is the cosine decay well-placed" is unanswerable. | `train_big_deep.rs:141`, `colab_train_v2.ipynb` cell 8 | `save_rate: 10` (or 20) and download 2–3 checkpoints (e.g. 600/700/800) → val MSE per checkpoint + one equal-node match between the best two. This is the cheapest possible answer to "did we warm down too early/late". |
| **D-7** | MED | **The engine's eval is a *warped* version of the trained eval, and the warp is untrained.** `scale_nnue_eval` multiplies by `(206+npm)/256` (≈1.05 at startpos, 0.86 rook endgame, 0.80 pawn endgame) then by `(200−hmc)/200` (→ 0.5 at hmc=100); on top of that `EvalScale=250` divides by 4. Net effect ≈ 0.26× the net output near the opening `[derived]`. The net was trained against `σ(score/400)` with no such factors; the S2 record does not even contain a halfmove clock (bullet drops castling/ep/hmc: `[lit]` `docs/3-data.md`), so the 50-move decay can never be learned from this data. | `nnue.rs:67-78` (`scale_nnue_eval`), `nnue.rs:1746` (`eval_scale: 250`), `nnue.rs:1849,1852` application | (a) Short term: keep them, but recognise `EvalScale=250` + `scale_nnue_eval` as *one* fudge with two knobs; sweep only one at a time. (b) The principled fix is to re-tune the eval-sensitive search constants at `EvalScale=1000` over **all** of them (RFP, futility, NMP, aspiration, LMR, SEE, TT), not the 3 tested in EXP-024 — that experiment only moved `TuneRfp/TuneFut/TuneFutDepth`, so "scaling the eval beats scaling the margins" is not yet a conclusion. (c) `(200−hmc)/200` is a pure guess with no measurement behind it; test it as a single-knob duel or drop it. |
| **D-8** | MED | **`train_big.rs` writes `l1w` as i16/Q=64 and `l1b` as i16/(255·64)** and the comment on line 103 claims "guarantees |l1w_i16| ≤ 127" — the i16 range at Q=64 is ±511, so the ±1.98 clip is 4× tighter than needed for the pair-wise net; that clip is a capacity cap copied from the deep (i8) trainer. | `train_big.rs:75-76, 103-108` | Either justify with a measurement (does unclipped l1w beat clipped at equal SB?) or drop the l1 clip for the i16 pair-wise net. Trivially: run the same arm with the clip at ±7.9 and compare val MSE. |
| **D-9** | MED | **Verify script cannot see quantisation damage.** It checks size, `nonzero_l0`, `max|l1w|≤127` and one startpos eval. It never compares the *float* network with the *quantised* one, never reports how many weights sit at the clip, and never reports how often the accumulator clamp `[0,255]` fires. A net can pass all asserts and be 80 cp worse than its float twin. | `verify_weights.py:70-100, 117-175` | Add the quantisation-degradation block of §2.3 (needs `raw.bin`, which bullet already writes next to `quantised.bin`: `[lit]` `docs/4-saved-networks.md`). |
| **D-10** | MED | **No report of where the wall-clock goes.** v1 trained Deep4L at ~24 s/SB = 100.0M samples / 24 s = **4.17M pos/s** on an A100. For a 16-wide head this is far below the GPU's throughput; the suspicion is the CPU-side sparse-feature mapping / sequential disk read, not the GPU. If the GPU is starved, the same 5 h could buy ~2–3× the epochs or a wider net. `[derived, must be measured]` | v1 timing from EXP-015 (`2 h 37 min` for 400 SB); Deep4L GPU math not measured | Before the next long run: print `nvidia-smi --query-gpu=utilization.gpu` twice during a 5-min training slice and set `threads` to `nproc − 1` and `batch_queue_size` to 128. If GPU util < 70 %, the cheap win is more loader threads, not a new architecture. |
| **D-11** | LOW-MED | **v2 cell 5 re-trains FastNet (100 SB, WDL 0.75) and overwrites `nnue_fast.bin`**, so the downloaded FastNet is no longer the net that measured `+52.51 ± 82.30` over PST (EXP-016). Provenance break + ~10–18 min of A100. | `colab_train_v2.ipynb` cell 5 (`'SUPERBATCHES': '100'`, `'WDL_WEIGHT': '0.75'`) | Delete or gate behind `RUN_FAST=0`. |
| **D-12** | LOW | **`eval_scale`/`EVAL_SCALE` duplicated in 3 places** (trainer schedule, `nnue.rs:17`, `verify_weights.py:16`) with no cross-check. A change to one breaks the others silently (the verify script would still print a plausible number). | see above | Have `verify_weights.py` assert the trainer's scale (read from a `trainer/schedule.json` or the notebook) and add an in-engine test that `EVAL_SCALE` matches the constant baked into the weights header (a 4-byte CHNN field would do — the header already exists at `nnue.rs:21-24` and has spare bytes). |
| **D-13** | LOW | **Stale comments** in `train_big_deep.rs:11` ("increase to 640-800"), the v2 cell-6 header ("~35-65 min", "400 superbatches") and `train_big.rs:1`/`train_big_deep.rs:6` ("1024 Pairwise CReLU" — it is **512 pairwise products per perspective**, 1024 concatenated inputs into `l1`). Doc rot on the one detail that matters for parameter counting. | as listed | Fix in the same pass as D-3. |
| **D-14** | LOW | **No shuffling/interleaving of the 8 shards**; `DirectSequentialDataLoader` reads the concatenated file in order, so each 100M-sample super-batch is a contiguous slice of one shard, and the LR decay is correlated with which shard you are in. bullet's own workflow says "shuffle the individual converted files, interleave" `[lit]` `docs/3-data.md`. | `colab_train_v2.ipynb` cell 3 (plain append), cell 6 (`DirectSequentialDataLoader`) | Impact probably small (the S2 shards are sampled positions, so contiguous ≈ random). Do it only if the loader is already being touched for D-1. |

---

## 2. A permanent, independent NNUE validation architecture

### 2.1 What is and is not possible with the shard format

The 32-byte record is `bulletformat::ChessBoard`: `occ u64 | pcs[16] u8 | score i16 | result u8 |
ksq u8 | opp_ksq u8` + 3 padding bytes, **stored side-to-move-relative** (our own writer:
`datagen.rs:70-131`, which flips bitboards/score/result when Black is to move and zeroes
`rec[29..32]`). There is **no game id, no ply, no castling, no ep, no halfmove clock**
`[lit]` https://github.com/jw1912/bullet/blob/main/docs/3-data.md. Consequence:

> **A game-level split is IMPOSSIBLE from the S2 shards.** The position is the atom. Any split
> of S2 is a *position-level* split and therefore leaks: two positions from the same game, one
> ply apart, land on opposite sides of the split and the val loss is optimistic.

So the design is two-tier, and the tiers have different jobs:

| Set | Provenance | Leak-free? | Job |
|---|---|---|---|
| `val_s2.data` (~4.4M rows = 0.1 % of the 8 shards) | carved from the S2 stream by canonical-key hash | **No** (position-level only, exact/mirror duplicates removed) | cheap regression detector: over-fit, divergence, quantisation damage, **scale drift** |
| `val_self.data` (200k–1M rows) | our own `datagen`, from games **not** used for training | **Yes** — game-level, by construction | the strength-relevant OOD probe; the only set whose numbers track real play |

The game-level split the brief asks for is available **for data we generate ourselves** (we own
the game boundary), never for S2. That is the honest answer, and it is also why the equal-node
match stays the referee: a 2026 talkchess report puts a number on it — two nets whose Spearman
rank correlation against Stockfish 18 differed by 0.0017 were **37 Elo apart**, and a net with
*better* rank correlation (0.9026 vs 0.9036) **lost by ~50 Elo** `[lit]`
https://talkchess.com/viewtopic.php?t=86757. **Val loss ranks defects, not strength.**

### 2.2 Carving the immutable val set

**Canonical key.** Use `canon_key_4way` (`crates/engine/src/datagen.rs:26-65`) — min over
{identity, horizontal mirror, vertical colour flip, both}. Because the record is already
stm-relative, the decode is: set `side = White`, castling = 0, ep = None, rebuild the mailbox
from `pcs` (nibble = `color_bit<<3 | pt`, `pt ∈ 0..5`), and use `occ`. Two records that map to
the same key produce **identical network inputs** (the net is horizontally mirrored and
stm-relative), which is exactly the equivalence class that must not straddle the split.
Castling/ep being zeroed only makes the key *coarser* → collisions are conservative (both land
on the same side). No hashing surprise: `canon_key_4way` is deterministic and already unit-tested
(`datagen.rs:364`).

**Rule.** `is_val = canon_key_4way(decoded) % 1024 == 0` → ~4.28M rows out of 4.376B `[derived]`.
Selection is order-independent and reproducible from the shard alone, so the split can be
rebuilt if the val file is lost. Do **not** also remove the val rows from `train.data` unless it
is free: the leak is 0.1 % of rows and constant across nets, so it cannot flip a comparison.
(If you do filter, do it in the same streaming pass that already decompresses each shard —
never rewrite 140 GB twice. That, plus writing `val_s2.data` on the fly, costs one pass.)

**Manifest.** `val/manifest.json`:
```json
{
  "val_s2": {"rows": 4274821, "bytes": 136794272, "sha256": "…", "rule": "canon_key_4way % 1024 == 0",
             "sources": ["S2/…iter-1…8"], "created": "2027-01-01"},
  "val_self": {"rows": 410000, "bytes": 13120000, "sha256": "…",
               "rule": "games 0..40 of datagen run 2027-01-02, 4096 nodes/move, openings.epd",
               "engine": "uci_v03i.exe", "net": "nnue_big_deep.bin sha256 …"}
}
```
Immutable: `val/` is read-only, never regenerated in place; a new set gets a new name
(`val_self_2027Q1.data`). A hash change in `manifest.json` invalidates every comparison made
against the old file — that is the point.

**Size.** 4.4M rows is enough for an MSE standard error of a few 1e-5 (binomial σ ≈ 0.25/√N ≈
1.2e-4 per row, /√N). It costs **2.4 s** to evaluate a Deep4L over the whole set at 1T
(4.4M × 539 ns) `[derived]`, so the val pass is free relative to any match.

**Implementation — `uci datasplit` (new subcommand, next to `datagen`; ~80 lines).**
`crates/uci/src/main.rs:312` already parses a subcommand with `--out/--games/--threads`;
add `datasplit --in <shard-or-concat> --val-out val_s2.data --train-out train.data --mod 1024
--rem 0 [--apply-to val_s2.data]`. Reading: `std::fs::File` + 32 B chunks (no bulletformat dep
needed — the writer in `datagen.rs` defines the layout and a decoder is 20 lines).
Self-test (repo culture): `--selftest` builds 10k synthetic records, splits them, and asserts
(a) `key(val) ∩ key(train) = ∅`, (b) the split is invariant under record order, (c) it is
invariant under horizontal mirroring and colour flip of any record. Run it in CI.

**Why not Python.** 4.4B records in a Python loop is hours. A numpy version would need a
vectorised nibble/mirror canonicaliser; not worth it when the Rust side already has
`canon_key_4way`. If a Colab-only path is wanted later, keep it as a fallback, not the primary.

### 2.3 Metrics to report for every net (and what each one can and cannot prove)

`uci nnueval` (new subcommand) or an `#[ignore]` test reading env vars
`NNUE_VAL`, `NNUE_W1`, `NNUE_W2`, reusing `nn.rs`'s **real quantised forward path**
(`DeepNet::forward_simd` / `PairwiseNet::forward_simd`) — no second implementation to drift.
A separate `trainer/net_metrics.py` handles only the float-vs-quantised part (it needs numpy over
`raw.bin`, and only a 50k sample).

| Metric | Definition | Proves | Cannot prove |
|---|---|---|---|
| **M1 val MSE (eval target)** | MSE of `σ(y)` against `σ(score/400)` on `val_s2` (wdl=0 target) | learning signal, regression detection | strength |
| **M2 val MSE (deployment target)** | same, with `t = wdl·result + (1−wdl)·σ(score/400)` at the run's wdl | the actual loss the trainer optimises | — |
| **M3 phase slices** | M1/M2 per piece-count bucket: 32–25 / 24–17 / 16–9 / 8–3 / ≤2 | catches "the endgame got worse" (the classic width-cut symptom) | — |
| **M4 material slices** | has-queens vs no-queens; `npm=0` pawn endings; `npm≤6` | catches bucket collapse in the sparse output buckets | — |
| **M5 sharp vs quiet** | `|score| ≥ 400` ("sharp") vs `< 50` ("quiet") subsets of val | whether a new head helps tactics or only positional play | "sharp" is label-defined, not position-defined |
| **M6 log-loss + ECE** | −log p of the true result, 15-bin ECE, Brier | over/under-confidence | — |
| **M7 calibration slope → `EvalScale` prediction** | OLS of `y` on `score/400` over val: `ŝ = Σ(y·s)/Σ(y²)`; report `400·ŝ` | **predicts the multiplier at which the engine should read this net** — replaces a blind `EvalScale` sweep | it ignores the search; treat as a *starting point* for a 3-point sweep |
| **M8 quantisation damage** | float forward from `raw.bin` vs quantised forward on 50k rows: RMS Δcp, Pearson r, max Δ, and the ΔM1 | "did rounding/clipping/clamping cost strength" | — |
| **M9 saturation stats** | % of `l1w == ±127`; % of accumulator entries clamped at 0 or 255; **nnz fraction** of the pairwise layer (for the speed model) | whether a clip is binding; whether the sparse-L1 path could win | — |
| **M10 strength proxy** | equal-node 50k, 1T, 60 g vs the *previous* net (`fastchess -each nodes=50000 tc=inf`, concurrency 1/2) | the only thing that matters (with a ±75 Elo CI at 60 g) | — |
| **M11 cross-net correlation** | Spearman ρ and mean |Δcp| between new and old net on val | a cheap smoke alarm for "is this still the same eval?" | — |

Report template (one line per net, appended to `docs/research/net_reports.md`):

```
net=deep4l_v2  val_s2=4,274,821  M1=0.041973  M2=0.104118  epd=eo=  M3=[.0441,.0421,.0408,.0395,.0371]
queens=0.0419 noq=0.0424  sharp=0.0471 quiet=0.0402  M6_ll=0.5471 ece=0.019  M7_scale_pred=137
M8_dcp_rms=2.9 r=0.99971  M9_clip=0.0% clamp=3.1% nnz=0.41  M11_rho=0.9812 vs v1  eq-node=+38 ± 71 (60g)
```

**Implementation sketch (Rust, the primary path).**
```rust
// crates/engine/src/nnue_val.rs   (or an #[ignore] test in nnue.rs like bench_eval_ns_per_node)
pub struct Record { occ: u64, pcs: [u8;16], score: i16, result: u8, ksq: u8, opp_ksq: u8 }
pub fn read_records(path) -> impl Iterator<Item = Record>          // 32-byte chunks
pub fn decode(r: &Record) -> Position                              // side=White, no castling/ep
pub fn metrics(net: &BigNet, rows: &[Record]) -> Report {
    // for each row: AccStack::new().refresh_full(pos, persp=0/1); net.evaluate_stack(...)
    //  -> y_cp = engine eval (already includes EVAL_SCALE; report the raw too)
    // slice by piece count, |score|, npm  -> MSE / ECE / slope  (all O(1) accumulators)
}
// --selftest: 5 FENs, compare against forward_scalar (already bit-exact in nnue.rs tests)
```
Cost: 4.4M rows × (539 ns eval + ~1.5 µs full refresh, not incremental) ≈ 9 s `[derived]`;
parallelise over 4 threads if needed.

**Python companion (`trainer/net_metrics.py`, ~120 lines).**
- Parse the same 32 B records with numpy: `a = np.memmap(path, np.uint8).reshape(-1,32)`,
  `occ = a[:,0:8].copy().view('<u8')`, `pcs = a[:,8:24]`, `score = a[:,24:26].copy().view('<i2')`,
  `result = a[:,26]`.
- Phase/material slicing: `np.bitwise_count`-style popcounts → boolean masks.
- Float forward from `raw.bin` (f32, *unquantised*) on 50k sampled rows: re-implement the same
  layout already documented in `verify_weights.py` (`check_deep4l`), but with f32 weights and no
  rounding. Then Δ vs the Rust quantised output = **M8**.
- Print the same one-line template; exit non-zero if M1 regressed by > 3 %.

**Deployment of the val set into training (the only change needed for D-1):**
`LocalSettings { test_set: Some(TestDataset::at("/content/data/val.data")), .. }` — bullet
computes the loss on that file every 32 batches, with the *current* wdl lambda and eval_scale
(`value.rs` `make_read_map_loader` → `make_mapper(schedule.eval_scale, wdl)`), so the printed
number is M2 and is directly comparable across checkpoints of one run.

---

## 3. What the 2026 literature says (compact CPU NNUE)

### 3.1 Stockfish 19's own answer (SFNNv16), for scale

Read from the SF19 net-architecture source `[lit]`
https://github.com/official-stockfish/Stockfish/blob/f4bcd40409f94bd397a083c5d6243bac6dcc6d85/src/nnue/nnue_architecture.h:

- **L1 = 1024** — the same hidden width we use. `FC_0_OUTPUTS = 32`, `FC_1_OUTPUTS = 32`.
- `PSQTBuckets = 8`, `LayerStacks = 8` (8 output buckets by king/piece region).
- **Input features: `HalfKAv2_hm` + `FullThreats` + `PP_3Wide`** — i.e. piece-square + threat +
  pawn-pair blocks. SFNNv16 (the SF19 net) removed redundant threat features and added the
  pawn-pair block; SFNNv19 (`K32H3`) already exists in dev. `[lit]`
  https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue_architecture_history.html
- **Head**: `fc_0` is `AffineTransformSparseInput<1024, 32>` (sparse = the pairwise/nnz input),
  then **both** `SqrClippedReLU` **and** `ClippedReLU` of the same 32 are concatenated (64 → 32),
  again both activations concatenated (64), and `fc_2` also takes the skip
  `fc_0[30] − fc_0[31]`. Output scale: `1.0 ↔ 600 cp` (`multiplier = 600 * OutputScale`,
  `OutputScale = 16`); types `WeightType = i16` for the FT, `HiddenOneVal = 128`,
  `WeightScaleBits = 6` (Q=64). `[lit]` same tree, `src/nnue/nnue_common.h`.
- **Net file: 90.7 MB** (`nn-89cb98a217f7.nnue`) `[lit]`
  https://github.com/official-stockfish/networks/blob/master/nn-89cb98a217f7.nnue
- Training: 100B+ positions of Lc0-decision data, "automated and reproducible recipe chaining
  complex stages" `[lit]` https://stockfishchess.org/blog/2026/stockfish-18/

**The single most important reading of that**: SF is at **L1 = 1024**, exactly our width, and
its per-byte strength comes from **feature variety** (≈20× our feature count: the 90.7 MB is
~93 % FT weights on threats+pawn pairs), not from a wider hidden layer and not from more
layers. Our 15.15 MiB at 7680 features × 1024 is the *same width* with **1/20 of the input
diversity**. Any budget we free by shrinking HL is better spent on input features (buckets,
pawn structure) than on width or head layers.

### 3.2 What is measured about the pieces we are choosing between

| Question | Published answer | Source |
|---|---|---|
| SCReLU vs CReLU | SCReLU "dominates ... at higher neuron counts the loss difference is so stark as to make SCReLU worth almost the same as a 50 % network-size increase — the 1536-neuron CReLU net achieves the same final loss as the 1024-neuron SCReLU net" | Cosmo Bobak (Viridithas), 2024-06-25 https://asteri.sm/files/2024-06-25-nnue-research-01.html |
| Pairwise multiplication (our `crelu(a)*crelu(b)`) | the standard way to get depth without a 16× matmul; CReLU-into-pairwise keeps most of SCReLU's benefit because `cl(a)·cl(b)` behaves like a squared activation; later layers are done in f32 because they are tiny | Cosmo Bobak, "Deep NNUE", 2024-08-17 https://asteri.sm/files/2024-08-17-multilayer.html |
| Sparsity in the post-pairwise layer | Viridithas keeps an **nnz index list** (`nnz: [u16; L1/4]`, built while producing the u8 pairwise vector) and only touches non-zero chunks — the opposite engineering choice to our branchless-everything rewrite | same post (SIMD listing) |
| More than one hidden layer | "usually more beneficial to just increase the size of the first hidden layer (up to at least 1024). Whilst further layers gain at fixed nodes, it is non-trivial to get them to not lose lots of elo due to the speed hit." | bullet `docs/1-basics.md` https://github.com/jw1912/bullet/blob/main/docs/1-basics.md |
| Output buckets | "a modest but clear improvement over a single output layer" (material-count buckets) | Bobak 2024-06-25 |
| Batch size | large batches give *worse* loss but appear to generalise *better* in play; small batches worse for long runs | Bobak 2024-06-25 |
| LR schedule | "different learning rate schedules appear essentially indistinguishable, with cosine decay potentially edging the others out" | Bobak 2024-06-25 |
| How much data | "1M positions in dataset per neuron" for a 1-hidden-layer net; "king input buckets need magnitude more" | Aleks Peshkov, talkchess 2026-09-21 https://talkchess.com/viewtopic.php?t=86757 |
| Feature count vs data | "You won't have enough data for things like HalfKA/HalfKP at first (or perhaps ever), custom bucket schemes will generally serve better with less data" | bullet `docs/1-basics.md` |
| Val loss vs strength | ρ 0.9026 vs 0.9036 → the *better* metric lost ~50 Elo; ρ differing by 0.0017 → 37 Elo apart | talkchess 2026-10-01 |
| A WDL change alone | a WDL ramp inflated the output; that alone was "+15.9 Elo, SPRT accepted, LOS 99.5 %" | talkchess (same thread) |
| Self-distillation | transfer ratio drops every generation, plateaus after **three**; also "distillation is fundamentally bounded by the teacher" | talkchess thread; https://brainwagon.org/blog/2026_05_28_teaching_claudius_to_see.html |
| Teacher→student targets | `(1−w)·search label + w·teacher` win-rate blend, `--kd-weight` | https://github.com/jcjimenezvadillo/NoaChess |
| 4 king buckets vs more | switching 768x4-king-buckets to a wider scheme on the same 1B positions "won by +36.9 ± 20.5 Elo (SPRT H1 accepted in 529 games)" | talkchess 2026-09-26 |

### 3.3 What this says about *our* budget (15 MiB, < 15 MiB idle RAM, AVX2, 4 threads)

- We cannot buy features the way SF did (threats ≈ tens of thousands of features × 1024 × 2 B
  = way over 15 MiB). **At 15 MiB the only feature-axis levers are the king-bucket count and
  cheap structured blocks (pawn-pair), and both need HL ≤ 512 to fit.**
- Per byte, `INPUT_BUCKETS·HL` is the whole story: `bytes = IB·768·HL·2 + head`. `[derived]`
- Per ns, `HL` is the whole story for the FT (measured slope ≈ 0.205 ns per width unit `[derived]`),
  and the deep head is a ~270 ns floor that does not shrink linearly.
- Precision: SF19 keeps `WeightType = i16` for the FT. Our i16 choice is standard; an i8 FT
  would halve bytes *and* the measured memory-streaming cost of the accumulator update
  (~185 ns at HL=1024 → ~0.18 ns/weight ≈ 21 GB/s, i.e. bandwidth-bound `[derived from EXP-011]`),
  but it is a deviation from the reference point and must be measured before adoption.

---

## 4. Next three architectures

### 4.1 Cost model (so the numbers below are auditable, not hand-waved)

Calibrated to the three measured eval points `[measured]`: PST 31, FastNet-128 85,
Pairwise1L-1024 269, Deep4L-1024 539 ns/eval; engine cost ~600–700 ns/node outside the eval
(FastNet whole-engine 1,505,444 NPS = 664 ns/node with an 85 ns eval → ~579 ns fixed; Deep4L
802,968 NPS = 1245 ns/node with 539 → 706 ns fixed; take **650 ns fixed**).

```
pairwise(HL)   = 59.0 + 0.205·HL          [fit through (128, 85) and (1024, 269)]
deep_head(HL)  = 30.0 + 0.235·HL          [527 ns observed at HL=1024 minus pairwise(1024)]
deep4l(HL)     = pairwise(HL) + deep_head(HL)
file(HL, IB)   = (IB·768·HL + HL)·2 + (128·HL + 18,976)  [deep, L2=16, L3=32, OB=8]
whole-NPS(x)   = 1e9 / (x + 650)   →  ratio vs Deep4L-1024 = (539+650)/(x+650)
```
`[estimate]` — confidence: **medium-low for extrapolation (±15–20 %)**; the *shape* is solid
(HL is linear and measured at 4 points; the 650 ns fixed term is measured at 2), the *intercept*
is the shaky part.

Also `[derived]`: the deep head's per-bucket weight block is `L2·HL` bytes = 16 KiB today and
sits in a 32 KiB L1d. **Any head design with `L2·HL` > ~24 KiB will fall off that cliff.**
That is why "just widen L2 to 32 at HL=1024" is a trap even if the bytes were free.

### 4.2 The table

| Net | Bytes | MiB | ns/eval `[est]` | NPS ratio vs Deep4L-1024 (measured 803k) | Strength `[est]` | Engine change |
|---|---|---|---|---|---|---|
| **Deep4L-1024 (current v1/v2)** | 15,880,768 | **15.15 ⚠ over cap** | 539 `[measured]` | 1.00× | +545 ± 382 over PST `[measured]` | — |
| **Pairwise1L-1024 (v3, queued)** | 15,747,088 | **15.02 ⚠ over cap** | 269 `[measured]` | ≈1.3× | −0 to −80 vs Deep4L-1024 | none |
| P0-adjacent: **HL=960 compliance variant** | deep 14,889,408 / pairwise 14,762,944 | 14.20 / 14.08 | ≈511 deep / ≈256 pair | 1.03× / 1.31× | ≈ −10 | none (trainer env `HL`; engine needs the generic refactor for the deep variant) |
| **A. Deep4L-768** (`DeepNet<768,10>`) | 11,915,328 | 11.36 | ≈427 | ≈1.10× | **−20…−80** vs v2 | generic `DeepNet<HL,IB>` (below) |
| **B. Deep4L-512 @ 16 buckets** (`DeepNet<512,16>`) | 12,668,480 | 12.08 | ≈314 | ≈1.23× | **−40…−140** vs v2 (width loss), maybe recovered by buckets | generic + 16-bucket layout + `king_bucket_and_flip` |
| B′. **Pairwise1L-512 @ 10 buckets** | 7,873,600 | 7.51 | ≈164 | ≈1.46× | **−80…−200** vs v2 | generic only (PairwiseNet is *already* generic) |
| B″. **Pairwise1L-512 @ 16 buckets** | 12,592,192 | 12.01 | ≈164 | ≈1.46× | −60…−180 | 16-bucket layout |
| **C. Distilled Pairwise1L-512 @ 16 buckets** (teacher v2) | 12,592,192 | 12.01 | ≈164 | ≈1.46× | **−20…−120** (the distilled student recovers part of the width loss) | same as B″ + a label/loss path (§5) |

Strength bands are `[estimate]` and deliberately wide: **the width→Elo curve has only two
points** (HL=128 pairwise → +52; HL=1024 deep → +545) and they differ by *both* width and the
head, so nothing in between is anchored. That is the single biggest unknown in this whole
document, and **v3 answers it for free**, which is why v3 comes first.

### 4.3 Is `DeepNet` generic? **No — verified.**

`pub struct DeepNet<const HL: usize, const INPUT_BUCKETS: usize>` is generic at the type level
(`nnue.rs:752`), but **every impl block is `impl DeepNet<1024, 10>`** (`nnue.rs:762`) and all
the buffers are fixed-size:

| Location | Hard-coded | Needed for `DeepNet<HL,IB>` |
|---|---|---|
| `nnue.rs:736` | `struct AlignedL1W([i8; OUTPUT_BUCKETS * (1024 / 4) * 64]);` | `AlignedL1W<const HL: usize>([i8; OUTPUT_BUCKETS * (HL/4) * 64])` |
| `nnue.rs:753-760` | fields typed `Box<AlignedL1W>` | `Box<AlignedL1W<HL>>` (l2/l3 buffers are HL-independent — leave them) |
| `nnue.rs:762-928` | `impl DeepNet<1024,10>`; `l0w_len()` uses `L0Table::<1024,10>`; `l1w_bytes()` uses `1024`; the packing loops use `1024`, `256`, `0..256`, `1024` stride | `impl<const HL, const IB> DeepNet<HL,IB>`; `HL/4` blocks, `HL` stride, `from_storage(..., HL, IB, CHNN_ARCH_DEEP_4L)` |
| `nnue.rs:951-952, 964-985, 1001-1005` (`forward_scalar`) | `AlignedU8([0u8;1024])`, `for i in 0..512`, `for blk in 0..256`, `w_base = bucket*256*64` | `[0u8; HL]`, `0..HL/2`, `0..HL/4`, `bucket*(HL/4)*64` |
| `nnue.rs:1034-1121` (`forward_simd` AVX2) | `AlignedU8([0u8;1024])`, `while i < 512`, `i+512`, `i+512+16`, `blk < 256`, `p_u32.add(blk)` | `HL`, `HL/2`, and the 2×-unrolled block loop needs `HL/4` **even** (512→128 ✓, 768→192 ✓, 960→240 ✓, 992→248 ✓, 1024→256 ✓) |
| `nnue.rs:1187-1244` (WASM) | same constants | same |
| `nnue.rs:1642-1650` | `pub type DeepBigNet = DeepNet<1024,10>; enum BigNet { Pairwise1L, Deep4L }` | add `Deep4L512(DeepNet<512,10>)` etc., or make `BigNet` generic |
| `nnue.rs:1694, 1702-1720` | `l0() -> &L0Table<1024,10>`, `evaluate_stack(&mut AccStack<1024,10>)` | per-variant, or a `BigStack` enum |
| `nnue.rs:1773-1774` | `big_stack: Option<AccStack<1024, 10>>` | an enum or a second field |
| `nnue.rs:81-95` | `king_bucket_and_flip::<IB>` returns bucket **0 for any IB other than 1 or 10** | ⚠ **landmine**: a 16-bucket net would load and silently evaluate with bucket 0 for every position. Must add a `const BUCKETS_16: [u8;64]` table and a branch, plus a test. |
| `nnue.rs:1972-1979` | exact size asserts for 3 nets | add the new nets |
| `nnue.rs:1911-1958` | `make_synthetic_deep4l_weights` hard-codes 1024 | parameterise |

Estimated cost: **~150 lines of mechanical edits + 8 new unit tests**, half a day, and after it
`HL` becomes a *training-time choice* (512/768/960/1024 all loadable by one binary via size
dispatch). `PairwiseNet<HL,IB>` and `AccStack<HL,IB>` and `FinnyTable<HL,IB>` and `L0Table` are
**already generic** — nothing to do there. The 5-bucket case (IB not 1/10) is the only silent
correctness hazard.

### 4.4 Ranked proposals

**Ranking rule:** expected `ΔElo per (ns/eval × implementation cost)`, and "cost" weights the
engine+trainer edits heavily because the box is busy and Colab is single-session.

**#1 — Pairwise1L-1024 (v3, already scripted; cost ≈ 0 code, 1 training run).**
This is not a new architecture so much as **the experiment that anchors the whole trade
curve**: at *identical width and features*, it isolates the deep head's 270 ns. Two outcomes:
- v3 ≈ v2 (within ±40 Elo, both equal-node and at clock) → the deep head is nearly worthless;
  everything after it should be pairwise (then B′/B″ are the right direction and 164 ns is
  reachable).
- v3 ≪ v2 (−80 Elo or worse) → the deep head is real; then the direction is *capacity at lower
  ns*, i.e. A/B with the generic refactor.
**Fix before running: `SUPERBATCHES 400 → 800` (D-3), else it is 9.1 epochs vs v2's 18.3 and the
comparison is meaningless.**
Expected: 269 ns `[measured]`, ~1.3× NPS, amplitude ~+15–25 Elo from speed, offset by an
unknown −0…−80 from the lost head. `[estimate]`

**#2 — Deep4L-512 @ 16 input buckets (`DeepNet<512,16>`): 12.08 MiB, ≈314 ns, ~1.23× NPS.**
The reasoning, in one line: `ns` is set by `HL` (0.205 ns/unit), `bytes` are set by `IB·HL`,
and `IB` is time-free, so a 512-wide net frees 7.5 MiB which 6 extra buckets consume without
adding a single nanosecond. Feature rows go 7680 → 12,288 (> 1024×10) while the public
"width dominates" advice is respected for the part that matters (FT rows), and the bucket
specialisation is the one feature-axis lever SF's data says pays per byte.
Caveats, stated plainly: (i) the "1M positions/neuron, buckets need magnitude more" rule says
12,288 features at 512 wide wants **more** data than we have; 4.38B / 12,288 = 356M rows per
feature row, vs 4.38B / 7680 = 570M today — a 1.6× data dilution, so expect slower convergence
and judge on the 800-SB endpoint; (ii) the 16-bucket layout is a new array that must be mirrored
in `nnue.rs` **and** trained in a 9-line copy of the layout; (iii) `king_bucket_and_flip`
currently returns bucket 0 for `IB ∉ {1,10}` — must be fixed *and* tested, or the net will load
and play like a 1-bucket net.
Design the layout as a *proposal* (needs the lead's sign-off in both files):
```rust
// 16 buckets, horizontally mirrored, king-zone weighted (32 mirrored squares)
pub const BIG16_LAYOUT: [usize; 32] = [
  0, 1, 2, 3,   0, 1, 2, 3,      // ranks 1-2: near-king zone gets its own buckets
  4, 4, 5, 5,   4, 4, 5, 5,      // ranks 3-4
  6, 6, 7, 7,   6, 6, 7, 7,      // ranks 5-6
  8, 8, 9, 9,  10,10,11,11,      // ranks 7-8  (ranks 8 after mirroring)
  ...
];                                // fill to 16 by splitting edges vs centre files
```
Whatever the mapping, `verify_weights.py::EXPANDED_BIG` must be regenerated from the same array
and a new `startpos` parity check added (it currently hard-codes `ib == 10` at line 49).
Expected strength: **−40…−140 Elo vs v2** from the width cut, with the bucket increase
*possibly* buying back part of it; the honest expectation is "weaker than v2, much faster".
`[estimate]`

**#3 — Distilled Pairwise1L-512 @ 16 buckets (teacher = v2 Deep4L-1024 or better).**
7.51 MiB (10 buckets) / 12.01 MiB (16 buckets), ≈164 ns, ~1.46× NPS. This is #2's net with a
label change and it is the only proposal here that could plausibly **beat** a same-wide net
trained on game results, because the teacher's static eval is a far cleaner target than
`σ(data_score/400)` blended with noisy 0/1 results. One generation only: the literature is
consistent that distillation transfer *plateaus after ~3 generations* and is bounded by the
teacher. Protocol in §5.
Expected: **−20…−120 Elo vs v2**, with the upper end reachable only if the teacher is
meaningfully better than the data labels (unknown until measured). `[estimate]`

**Explicitly NOT recommended as its own run: Deep4L-768.** It is the *weakest* point on the
curve: 1.10× NPS (427 vs 539 ns) for a real −20…−80 Elo width loss; per ns it is strictly
dominated by #2 (512 is faster and gets 16 buckets), and by #1. Do it only as a free third
checkpoint *after* the generic refactor exists (then it is "one more env var + one training
run"), and only if #2's 512 turns out to lose too much strength — 768 is the hedge in between.

**Also on the list, cheap and orthogonal (do these before any new training):**
- **Compliance variant**: if 15 MiB is a hard rule, retrain at `HL=960` (deep: 14.20 MiB;
  pairwise: 14.10 MiB) — 3 env-var lines once the generic refactor exists, and it also *re-tunes*
  the search margin mismatch (D-7) as a bonus. Alternatively `HL=992` (14.67 MiB).
- **i8 feature transformer** (deviation, must be measured): `quantise::<i8>(127)` on `l0w`,
  `_mm256_cvtepi8_epi16` on load, `QA 255→127` and `>>8` for the pairwise product (p ∈ 0..63
  stays `vpmaddubsw`-safe against i8 `l1w`). Halves the FT bytes → HL=1984 fits in 14.8 MiB, or
  HL=1024 in 7.6 MiB. Halves the accumulator-update memory traffic, which the measured 0.18 ns
  per weight says is the binding cost. Cost: ~1 bit of weight precision; measure M8 first.
- **Head upgrade to SF19's shape** (`L2 = 16 → 32` with `SqrClippedReLU ⊕ ClippedReLU` and the
  `fc_0[30]−fc_0[31]` skip): only viable at `HL ≤ 512` (16 KiB per-bucket block limit!), and
  it doubles head MACs. Park it; it is the natural #4 if #2 shows the head is the strength.

---

## 5. Testing distillation cleanly

Constraints: 4.38B positions already on HuggingFace, one Colab session at a time, A100, the
existing bullet pipeline, no GPU at inference, no new code for the trainer.

**5.1 The label mechanism (no new trainer needed).**
Distillation in bullet is just a different `score` column: the loss target is
`σ(score/400)` when `wdl = 0` (bullet `value.rs`), so a file whose `score` field holds the
teacher's static eval in cp *is* a soft-label dataset. So:

1. `uci label --in <rows.data> --out <labels.data> --eval <teacher.bin> [--limit N]` — a new
   subcommand that, for each 32-byte record, decodes to a `Position` (`datagen.rs` decoder),
   evaluates with the **teacher net through the real quantised path**, and writes the same record
   with `score = clamp(round(teacher_cp), −32000, 32000)` and `result` kept (or zeroed, since
   `wdl = 0` ignores it).
   Cost: 4.4M rows × ~1.5 µs (full refresh) ≈ **7 s** `[derived]`; 100M rows ≈ 3 min single-thread.
   **This is the reason distillation is cheap here**: the engine evaluates its own 32-byte records
   faster than the trainer can consume them.
2. Train the student with `WDL_WEIGHT=0` on `labels.data` (and `eval_scale` unchanged at 400 so
   the teacher's cp units are preserved end to end).

**5.2 The clean two-arm test (pre-registered).**
| Arm | Data | Labels | Everything else |
|---|---|---|---|
| S0 (control) | `train_s2.data` | S2 `score` (data engine) | same arch, same seed, same SB, same LR, same `hl_size` |
| S1 (treatment) | `labels.data` from the **same** rows | teacher static eval | identical |

- **Only the label column differs**, and it is a byte-for-byte identical row order if `uci label`
  preserves order → no shuffling/epochs confound. Seed the arms identically (`.seed()`; D-5).
- Metric gate **before any match**: M1/M3/M4 on `val_s2` (student vs teacher's own val MSE).
  A student that cannot match the teacher's loss on val cannot be rescued by a match.
- **Screening run first** (single session, ~40 min): 100M rows, 150 SB per arm → M1 only.
  Kill an arm that is > 3 % worse on M1 (val runs every 32 batches via `test_set`).
- **Full run only on the winner** (or on both if within 1 %): 800 SB, 18 epochs.
- **Referee**: equal-node 50k, 1T, 60 g, student(S1) vs student(S0) — same binary, `EvalFile`
  swapped. That is the only number that counts. Then one `5+0.05` 100 g match vs v2 if it wins.
- **Scale**: after any winner, run the `EvalScale` 3-point check (M7's prediction ± one step),
  because wdl=0 changes the output magnitude relative to the wdl=0.75 runs (D-4, `[lit]` the
  "+15.9 Elo" WDL-ramp report).

**5.3 Session budget (single Colab session, one notebook).**
`labels` for the 4.38B pool = 4.38B × ~1.5 µs ≈ **110 min** single-threaded — but you do not need
the whole pool: 400M labels (6 min) at 18 epochs is the same 7.2B sample-presentations and
covers 10 % of the data per epoch with full-data reuse across epochs. Recommended:
`--limit 400M` → 12.8 GB `labels.data`, one 800-SB run ≈ 5 h, and the control arm S0 trains on
the first 400M rows of `train_s2.data` (also 5 h). One session covers one arm; the other runs next.
**Do not** distil and change arch in the same step: the S1-vs-S0 pair must be the same
architecture (that is the whole point of a clean test).

**5.4 Honest limits.**
- The teacher is our own net, so **the student is bounded by the teacher** `[lit]` — a
  distilled student cannot exceed the teacher's eval; it can only be cheaper.
- Transfer plateaus after ~3 generations `[lit]`; budget for **one** iteration, not a loop.
- Teacher labels are *static* eval; they throw away the search's information and the game
  result's information. If the S2 label `score` is already a deep-search score from a strong
  generator, the teacher's static eval may be *worse* labels. Detect with M1 on val (teacher vs
  S2-label fit); if the teacher's own val MSE is worse than the S2 target's noise floor, stop —
  distillation cannot help.
- The clean test needs a *meaningfully stronger* teacher to be worth the run; the honest
  fallback if no teacher is available is **#1/#2 only**.

---

## 6. Ranked action list (with ownership boundaries)

| # | Action | Cost | Why now |
|---|---|---|---|
| 1 | **Decide the 15 MiB question** (strict MiB vs decimal MB vs "~15 MiB"), then pick `HL=960` (14.20 MiB) or accept the breach | 0.5 h + a lead decision | it blocks every training run; today's nets are 15.146 MiB |
| 2 | **Fix `train_big_deep.rs` D-1/D-5**: env `HL`, `NET_ID`, `SEED`, `BPS`, `test_set: Some(TestDataset::at(val))`; `save_rate 10` | ~40 lines, 0 GPU | applies to v2's successor and to all future arms |
| 3 | **Build `val_s2.data` + manifest** (`uci datasplit --selftest`, then the one-pass filter in the notebook) | ~0.5 day, 1 CPU pass | every later comparison needs it; costs 2.4 s per net |
| 4 | **Run the val metrics on v1** (`nnue_big_deep.bin`, `nnue_big.bin` if trained) and on v2 the moment it lands — M1/M3/M4/M7 before any match | 10 min | M7 tells you the new `EvalScale` instead of spending 4 × 60-game duels; `[lit]` a WDL change alone was worth 15.9 Elo of pure calibration |
| 5 | **Fix v3 to 800 SB** and run it (arch 1) | 1 Colab run | anchors the width/head trade curve; decides whether #2 is Deep or Pairwise |
| 6 | **Generic `DeepNet<HL,IB>` refactor** + 16-bucket layout + `king_bucket_and_flip` fix + tests | 0.5 day | unblocks 512/768/960 without another engine edit |
| 7 | **Train `Deep4L-512@16` (arch 2)** and duel at equal node vs v2 | 1 Colab run (≈2.5 h) | 1.23× NPS, 12.08 MiB, the "spend bytes on buckets" hypothesis |
| 8 | **Add M8/M9 to `verify_weights.py`** (float-vs-quantised Δ, clip-saturation, clamp rate, nnz fraction) | 1 h | required before i8-FT or any head change |
| 9 | Only then: distillation arm (arch 3) | 2 Colab runs | needs a teacher that is actually better; `[lit]` plateau after ~3 generations |
| 10 | Only after the arch series settles: the real search re-tune at `EvalScale=1000` over *all* eval-sensitive constants (D-7), not the 3 tested in EXP-024 | SPSA/coordinate, local | the 250 fudge is the biggest known un-measured compensation; EXP-024 only moved 3 knobs |

**What I did not verify (do not treat as measured):** all `ns/eval` extrapolations below
HL=1024; every Elo band for the new architectures; the GPU-starvation hypothesis (D-10);
whether the L1 16 KiB/bucket block is faster branchless or with a Viridithas-style nnz list on
*real* weights (nnz fraction is unmeasured — M9 is the missing number); the exact `raw.bin`
float layout of bullet's save format (the docs say "transforms applied, quantisation not", which
is what `net_metrics.py` assumes — confirm on a real `raw.bin` before trusting M8).

---

## Sources

- Stockfish NNUE architecture history (SFNNv1…v20): https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue_architecture_history.html
- SFNNv16 (SF19) architecture constants: https://github.com/official-stockfish/Stockfish/blob/f4bcd40409f94bd397a083c5d6243bac6dcc6d85/src/nnue/nnue_architecture.h
- SF19 NNUE types/scale: same tree, `src/nnue/nnue_common.h`
- SF19 net file (90.7 MB): https://github.com/official-stockfish/networks/blob/master/nn-89cb98a217f7.nnue
- Stockfish 18 release (SFNNv10, 100B Lc0 positions, staged recipes): https://stockfishchess.org/blog/2026/stockfish-18/
- bullet trainer docs (basics / data / saved networks): https://github.com/jw1912/bullet/tree/main/docs
- bullet value trainer target blend + WDL schedule: https://github.com/jw1912/bullet/blob/main/crates/bullet_lib/src/value.rs , `.../trainer/schedule/wdl.rs`, `.../trainer/settings.rs`
- bullet 4-layer example that our trainer copies: https://github.com/jw1912/bullet/blob/main/examples/progression/4_multi_layer.rs
- Cosmo Bobak, "Experimenting with NNUE configurations" (SCReLU ≈ +50 % width; batch size; output buckets; LR schedules): https://asteri.sm/files/2024-06-25-nnue-research-01.html
- Cosmo Bobak, "Deep NNUE" (pairwise multiplication, nnz list, f32 later layers): https://asteri.sm/files/2024-08-17-multilayer.html
- Cosmo Bobak, "NNUE performance improvements": https://asteri.sm/files/2024-06-01-nnue.html
- talkchess, "Self-distillation NNUE …" (rank-correlation vs Elo gap, WDL-ramp calibration, 1M positions/neuron, bucket widening +36.9 Elo): https://talkchess.com/viewtopic.php?t=86757
- NoaChess `--kd-weight` (teacher-blended targets): https://github.com/jcjimenezvadillo/NoaChess
- "Teaching Claudius to See" (distillation bounded by the teacher): https://brainwagon.org/blog/2026_05_28_teaching_claudius_to_see.html
- akimbo (jw1912), reference small NNUE engine with an MIT net: https://github.com/jw1912/akimbo
- Chessprogramming wiki, NNUE (SCReLU prevalence): https://chessprogramming.org/NNUE
- S2 training data used by the repo: `linrock/bullet-training-data` on HuggingFace
