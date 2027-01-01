//! Clean-room self-play data generator, 4-way reflection-safe deduplication (`canon_key_4way`),
//! and exact 32-byte `bulletformat::ChessBoard` serialization.

use crate::board::Position;
use crate::movegen::{generate_legal, MoveList};
use crate::search::{SearchLimits, Searcher};
use crate::tt::{TranspositionTable, SCORE_MATE_THRESHOLD};
use crate::types::{Color, PieceType};
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

/// Deterministic SplitMix64 helper for `canon_key_4way`.
#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 4-way symmetry-invariant canonical board hash (minimum across identity, horizontal mirror,
/// vertical color-flip, and both), safe against mirror/color duplicates across train/val splits.
pub fn canon_key_4way(pos: &Position) -> u64 {
    let mut keys = [0u64; 4];
    for sym in 0..4usize {
        let flip_h = (sym & 1) != 0;
        let flip_v = (sym & 2) != 0;
        let mut h = if (pos.side == Color::Black) ^ flip_v {
            0x9E37_79B9_7F4A_7C15u64
        } else {
            0x517C_C1B7_2722_0A95u64
        };
        for sq in 0..64usize {
            let p = pos.mailbox[sq];
            if p.is_none() {
                continue;
            }
            let mapped_sq = sq ^ (if flip_h { 7 } else { 0 }) ^ (if flip_v { 56 } else { 0 });
            let mapped_color = if flip_v {
                p.color().flip().index()
            } else {
                p.color().index()
            };
            let code = (mapped_color * 6 + p.piece_type().index()) as u64;
            h ^= mix64((code << 10) ^ (mapped_sq as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
        }
        if let Some(ep) = pos.ep_sq {
            let f = if flip_h { 7 - ep.file() } else { ep.file() };
            h ^= mix64(0xA5A5_5A5A_1234_0000 ^ (f as u64));
        }
        let mut cr = pos.castling.0;
        if flip_v {
            cr = ((cr & 0x03) << 2) | ((cr & 0x0C) >> 2);
        }
        if flip_h {
            cr = ((cr & 0x05) << 1) | ((cr & 0x0A) >> 1);
        }
        h ^= mix64(0xC3C3_3C3C_0000_FFFF ^ (cr as u64));
        keys[sym] = h;
    }
    *keys.iter().min().unwrap()
}

/// Exact 32-byte `jw1912/bulletformat::ChessBoard` binary serialization (STM-relative).
/// - `score_cp` is White-relative centipawns; flipped automatically when Black is to move.
/// - `result_white` is `1.0` (White win), `0.5` (Draw), or `0.0` (Black win).
pub fn to_bullet_record(pos: &Position, mut score_cp: i16, mut result_white: f32) -> [u8; 32] {
    // Bitboards: White, Black, Pawn, Knight, Bishop, Rook, Queen, King.
    let mut bbs = [
        pos.color_bb[0],
        pos.color_bb[1],
        pos.piece_bb[PieceType::Pawn.index()],
        pos.piece_bb[PieceType::Knight.index()],
        pos.piece_bb[PieceType::Bishop.index()],
        pos.piece_bb[PieceType::Rook.index()],
        pos.piece_bb[PieceType::Queen.index()],
        pos.piece_bb[PieceType::King.index()],
    ];
    if pos.side == Color::Black {
        for bb in &mut bbs {
            *bb = bb.swap_bytes();
        }
        bbs.swap(0, 1);
        score_cp = score_cp.saturating_neg();
        result_white = 1.0 - result_white;
    }

    let occ = bbs[0] | bbs[1];
    let mut pcs = [0u8; 16];
    let mut idx = 0usize;
    let mut occ_iter = occ;
    while occ_iter != 0 {
        let sq = occ_iter.trailing_zeros();
        let bit = 1u64 << sq;
        occ_iter &= occ_iter - 1;

        let color_bit = u8::from((bit & bbs[1]) != 0) << 3;
        let pt = if (bit & bbs[2]) != 0 {
            0u8
        } else if (bit & bbs[3]) != 0 {
            1u8
        } else if (bit & bbs[4]) != 0 {
            2u8
        } else if (bit & bbs[5]) != 0 {
            3u8
        } else if (bit & bbs[6]) != 0 {
            4u8
        } else {
            5u8
        };
        let pc = color_bit | pt;
        pcs[idx / 2] |= pc << (4 * (idx & 1));
        idx += 1;
    }

    let ksq = (bbs[0] & bbs[7]).trailing_zeros() as u8;
    let opp_ksq = ((bbs[1] & bbs[7]).trailing_zeros() as u8) ^ 56;
    let result_byte = (2.0 * result_white).round().clamp(0.0, 2.0) as u8;

    let mut rec = [0u8; 32];
    rec[0..8].copy_from_slice(&occ.to_le_bytes());
    rec[8..24].copy_from_slice(&pcs);
    rec[24..26].copy_from_slice(&score_cp.to_le_bytes());
    rec[26] = result_byte;
    rec[27] = ksq;
    rec[28] = opp_ksq;
    rec
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.0)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n.max(1)
    }
}

pub struct DatagenConfig {
    pub games: usize,
    pub nodes_per_move: u64,
    pub threads: usize,
    pub openings: Vec<String>,
    pub out_path: String,
    pub nnue: crate::nnue::NnueBundle,
}

/// Multi-threaded clean-room self-play generator outputting deduplicated 32-byte `.bullet` records.
pub fn run_datagen(cfg: DatagenConfig) -> Result<(usize, usize), String> {
    let out_file = std::fs::File::create(Path::new(&cfg.out_path))
        .map_err(|e| format!("failed to create {}: {e}", cfg.out_path))?;
    let writer = Arc::new(Mutex::new(std::io::BufWriter::with_capacity(
        1024 * 1024,
        out_file,
    )));
    let seen = Arc::new(Mutex::new(HashSet::<u64>::new()));
    let next_game = Arc::new(AtomicU64::new(0));
    let written_positions = Arc::new(AtomicU64::new(0));
    let threads = cfg.threads.clamp(1, 64);
    let openings = Arc::new(cfg.openings);
    let nnue = cfg.nnue;
    let total_games = cfg.games as u64;
    let nodes = cfg.nodes_per_move.max(500);

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let writer = Arc::clone(&writer);
        let seen = Arc::clone(&seen);
        let next_game = Arc::clone(&next_game);
        let written = Arc::clone(&written_positions);
        let openings = Arc::clone(&openings);
        let nnue = nnue.clone();
        handles.push(thread::spawn(move || {
            let mut rng = Rng(0xDEAD_BEEF_0000_0001u64 ^ ((tid as u64) * 0x9E37_79B9));
            let tt = TranspositionTable::with_mb(16);
            let stop = Arc::new(AtomicBool::new(false));
            let mut searcher = Searcher::new_with_nnue(&tt, stop, nnue);
            let mut local_buf: Vec<u8> = Vec::with_capacity(32 * 4096);

            loop {
                let g_idx = next_game.fetch_add(1, Ordering::Relaxed);
                if g_idx >= total_games {
                    break;
                }
                let mut pos = if !openings.is_empty() {
                    let fen = &openings[rng.pick(openings.len())];
                    Position::from_fen(fen).unwrap_or_else(|_| Position::startpos())
                } else {
                    Position::startpos()
                };

                // Add 4–8 random legal plies for opening diversity.
                let rand_plies = if openings.is_empty() {
                    8
                } else {
                    2 + rng.pick(3)
                };
                let mut aborted_opening = false;
                for _ in 0..rand_plies {
                    let mut list = MoveList::new();
                    generate_legal(&pos, &mut list);
                    if list.is_empty() {
                        aborted_opening = true;
                        break;
                    }
                    let mv = list.get(rng.pick(list.len()));
                    pos.make_move(mv);
                }
                if aborted_opening {
                    continue;
                }

                tt.clear();
                searcher.clear_history();
                let mut samples: Vec<(u64, [u8; 32], bool)> = Vec::with_capacity(128);
                let mut win_streak = 0u32;
                let mut loss_streak = 0u32;
                let mut draw_streak = 0u32;
                let mut result_white = 0.5f32;

                for ply_idx in 0..240usize {
                    let mut list = MoveList::new();
                    generate_legal(&pos, &mut list);
                    if list.is_empty() {
                        result_white = if pos.in_check() {
                            if pos.side == Color::White {
                                0.0
                            } else {
                                1.0
                            }
                        } else {
                            0.5
                        };
                        break;
                    }
                    if pos.is_repetition(0) || pos.is_fifty_move_draw() || pos.is_insufficient_material() {
                        result_white = 0.5;
                        break;
                    }

                    let limits = SearchLimits {
                        max_depth: 24,
                        max_nodes: Some(nodes),
                        ..Default::default()
                    };
                    let res = searcher.search(&mut pos, &limits, |_| {});
                    let mv = res.best_move;
                    if mv.is_none() {
                        result_white = 0.5;
                        break;
                    }
                    let score_stm = res.score;
                    let score_white = if pos.side == Color::White {
                        score_stm
                    } else {
                        -score_stm
                    };

                    // Filter quiet non-extreme positions (never record checks, captures, promos, or mate scores).
                    if !pos.in_check()
                        && !mv.is_noisy()
                        && score_white.abs() <= 2500
                        && score_stm.abs() < SCORE_MATE_THRESHOLD
                    {
                        let key = canon_key_4way(&pos);
                        // Store placeholder result=0.5, stamped after game ends.
                        let rec = to_bullet_record(
                            &pos,
                            score_white.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            0.5,
                        );
                        samples.push((key, rec, pos.side == Color::Black));
                    }

                    // Simple clean adjudication.
                    if score_white >= 1200 {
                        win_streak += 1;
                        loss_streak = 0;
                        draw_streak = 0;
                        if win_streak >= 4 {
                            result_white = 1.0;
                            break;
                        }
                    } else if score_white <= -1200 {
                        loss_streak += 1;
                        win_streak = 0;
                        draw_streak = 0;
                        if loss_streak >= 4 {
                            result_white = 0.0;
                            break;
                        }
                    } else if ply_idx >= 60 && score_white.abs() <= 15 {
                        draw_streak += 1;
                        win_streak = 0;
                        loss_streak = 0;
                        if draw_streak >= 10 {
                            result_white = 0.5;
                            break;
                        }
                    } else {
                        win_streak = 0;
                        loss_streak = 0;
                        draw_streak = 0;
                    }

                    pos.make_move(mv);
                }

                // Stamp final outcome and 4-way deduplicate.
                let mut seen_guard = seen.lock().unwrap();
                for (key, mut rec, is_black_stm) in samples {
                    if seen_guard.insert(key) {
                        let res_stm = if is_black_stm {
                            1.0 - result_white
                        } else {
                            result_white
                        };
                        rec[26] = (2.0 * res_stm).round().clamp(0.0, 2.0) as u8;
                        local_buf.extend_from_slice(&rec);
                    }
                }
                drop(seen_guard);

                if local_buf.len() >= 32 * 2048 {
                    let count = (local_buf.len() / 32) as u64;
                    let mut w = writer.lock().unwrap();
                    let _ = w.write_all(&local_buf);
                    local_buf.clear();
                    written.fetch_add(count, Ordering::Relaxed);
                }
            }

            if !local_buf.is_empty() {
                let count = (local_buf.len() / 32) as u64;
                let mut w = writer.lock().unwrap();
                let _ = w.write_all(&local_buf);
                written.fetch_add(count, Ordering::Relaxed);
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    writer
        .lock()
        .unwrap()
        .flush()
        .map_err(|e| format!("flush failed: {e}"))?;
    Ok((cfg.games, written_positions.load(Ordering::Relaxed) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::STARTPOS_FEN;

    #[test]
    fn canon_key_4way_invariant_under_mirror_flip_and_rotation() {
        crate::init();
        let base = Position::from_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4").unwrap();
        let mirror_h = Position::from_fen("r2kqb1r/ppp1pppp/2n2n2/3p1b2/3P1B2/2N5/PPP1PPPP/R2KQBNR w KQkq - 4 4").unwrap();
        let flip_v = Position::from_fen("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4").unwrap();
        let both_180 = Position::from_fen("r2kqbnr/ppp1pppp/2n5/3p1b2/3P1B2/2N2N2/PPP1PPPP/R2KQB1R b KQkq - 4 4").unwrap();
        let diff = Position::from_fen(STARTPOS_FEN).unwrap();

        let k0 = canon_key_4way(&base);
        assert_eq!(k0, canon_key_4way(&mirror_h), "horizontal mirror mismatch");
        assert_eq!(k0, canon_key_4way(&flip_v), "vertical color flip mismatch");
        assert_eq!(k0, canon_key_4way(&both_180), "180-deg flip mismatch");
        assert_ne!(k0, canon_key_4way(&diff), "distinct positions collided");
    }

    #[test]
    fn bullet_record_layout_exact_white_and_black_stm() {
        crate::init();
        let wpos = Position::from_fen(STARTPOS_FEN).unwrap();
        let wr = to_bullet_record(&wpos, 35, 1.0);
        assert_eq!(wr.len(), 32);
        assert_eq!(u64::from_le_bytes(wr[0..8].try_into().unwrap()), wpos.occupancy());
        assert_eq!(i16::from_le_bytes(wr[24..26].try_into().unwrap()), 35);
        assert_eq!(wr[26], 2); // 1.0 win
        assert_eq!(wr[27], 4); // White Ke1 = 4
        assert_eq!(wr[28], 4); // Black Ke8 ^ 56 = 60 ^ 56 = 4

        let bpos = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        let br = to_bullet_record(&bpos, 35, 1.0);
        assert_eq!(i16::from_le_bytes(br[24..26].try_into().unwrap()), -35); // flipped to STM (Black)
        assert_eq!(br[26], 0); // flipped to STM (Black loses)
        assert_eq!(br[27], 4); // Black Ke8 swapped to rank 0 -> e1 = 4
        assert_eq!(br[28], 4); // White Ke1 swapped to rank 7 -> e8 ^ 56 = 4
    }
}
