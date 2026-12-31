//! Milestone 2C: Grandmaster alpha-beta search with:
//! - Const-generic `negamax<const IS_PV: bool, const ROOT: bool>`
//! - PVS, Aspiration Windows, Check Extensions, IIR (`d >= 3`)
//! - QSearch with stand-pat, delta pruning, SEE pruning, legal check evasions (ZERO recursive TT!)
//! - Residual Correction History + TT eval refinement + `improving` flag
//! - RFP, Razoring, NMP + Verification (`d >= 12`)
//! - Fixed-point 1024ths `tt_pv` fractional LMR + do-deeper/do-shallower re-search
//! - LMP, Futility, History, and SEE move-loop pruning
//! - Full quiet & capture history bonus/malus updates on beta cutoff

use crate::attacks::{bishop_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Position;
use crate::eval::evaluate;
use crate::history::{history_bonus, HistoryTables};
use crate::movegen::{generate_legal, MoveList};
use crate::movepicker::{MovePicker, PrevMoves, QMovePicker};
use crate::time_mgmt::{Clock, TimeManager};
use crate::tt::{
    TranspositionTable, TTBound, MAX_PLY, SCORE_INF, SCORE_MATE, SCORE_MATE_THRESHOLD, SCORE_NONE,
};
use crate::types::{Move, PieceType, Square};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

fn lmr_table() -> &'static [[i32; 64]; 64] {
    static TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
                t[d][m] = (r * 1024.0) as i32;
            }
        }
        t
    })
}

#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub infinite: bool,
    pub max_depth: u8,
    pub max_nodes: Option<u64>,
    pub max_time_ms: Option<u64>,
    pub opt_time_ms: Option<u64>,
    pub multipv: usize,
    /// `0` disables stability auto-stop completely (strict infinite analysis).
    pub auto_stop_stability: u8,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            infinite: false,
            max_depth: 64,
            max_nodes: None,
            max_time_ms: None,
            opt_time_ms: None,
            multipv: 1,
            auto_stop_stability: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub multipv_idx: usize,
    pub depth: u8,
    pub seldepth: u8,
    pub score: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub hashfull: u32,
    pub pv: Vec<Move>,
}

impl PvLine {
    pub fn format_uci(&self) -> String {
        let score_str = if self.score.abs() >= SCORE_MATE_THRESHOLD {
            let plies = SCORE_MATE - self.score.abs();
            let moves = (plies + 1) / 2;
            if self.score > 0 {
                format!("mate {moves}")
            } else {
                format!("mate -{moves}")
            }
        } else {
            format!("cp {}", self.score)
        };
        let nps = if self.time_ms > 0 {
            (self.nodes as u128 * 1000) / (self.time_ms as u128)
        } else {
            (self.nodes as u128) * 1000
        };
        let pv_str = self
            .pv
            .iter()
            .map(|m| m.to_uci())
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {} pv {}",
            self.depth,
            self.seldepth,
            self.multipv_idx,
            score_str,
            self.nodes,
            nps,
            self.hashfull,
            self.time_ms,
            pv_str
        )
    }
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub completed_depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub lines: Vec<PvLine>,
}

#[derive(Copy, Clone)]
struct StackEntry {
    static_eval: i32,
    moved_pt: PieceType,
    moved_piece: usize,
    moved_to: Square,
    excluded: Move,
    #[allow(dead_code)]
    double_exts: u8,
    pv_len: usize,
}

impl StackEntry {
    const EMPTY: StackEntry = StackEntry {
        static_eval: SCORE_NONE,
        moved_pt: PieceType::None,
        moved_piece: 12,
        moved_to: Square(0),
        excluded: Move::NONE,
        double_exts: 0,
        pv_len: 0,
    };
}

pub struct Searcher<'a> {
    pub tt: &'a TranspositionTable,
    pub stop: Arc<AtomicBool>,
    pub hist: HistoryTables,
    pub nodes: u64,
    seldepth: u8,
    aborted: bool,
    start: Clock,
    max_nodes: Option<u64>,
    tm: TimeManager,
    nmp_min_ply: i32,
    stack: [StackEntry; (MAX_PLY as usize) + 8],
    pv_table: [[Move; 64]; 64],
}

impl<'a> Searcher<'a> {
    pub fn new(tt: &'a TranspositionTable, stop: Arc<AtomicBool>) -> Self {
        Self {
            tt,
            stop,
            hist: HistoryTables::new(),
            nodes: 0,
            seldepth: 0,
            aborted: false,
            start: Clock::now(),
            max_nodes: None,
            tm: TimeManager::disabled(),
            nmp_min_ply: 0,
            stack: [StackEntry::EMPTY; (MAX_PLY as usize) + 8],
            pv_table: [[Move::NONE; 64]; 64],
        }
    }

    pub fn clear_history(&mut self) {
        self.hist.clear();
    }

    #[inline(always)]
    fn prev_moves(&self, ply: usize) -> PrevMoves {
        let p1 = if ply >= 1 && self.stack[ply - 1].moved_pt != PieceType::None {
            Some((self.stack[ply - 1].moved_pt, self.stack[ply - 1].moved_to))
        } else {
            None
        };
        let p2 = if ply >= 2 && self.stack[ply - 2].moved_pt != PieceType::None {
            Some((self.stack[ply - 2].moved_pt, self.stack[ply - 2].moved_to))
        } else {
            None
        };
        let p4 = if ply >= 4 && self.stack[ply - 4].moved_pt != PieceType::None {
            Some((self.stack[ply - 4].moved_pt, self.stack[ply - 4].moved_to))
        } else {
            None
        };
        let p6 = if ply >= 6 && self.stack[ply - 6].moved_pt != PieceType::None {
            Some((self.stack[ply - 6].moved_pt, self.stack[ply - 6].moved_to))
        } else {
            None
        };
        let (prev1_piece, prev1_to) = if p1.is_some() {
            (
                self.stack[ply - 1].moved_piece,
                self.stack[ply - 1].moved_to.index(),
            )
        } else {
            (12, 64)
        };
        PrevMoves {
            prev1: p1,
            prev2: p2,
            prev4: p4,
            prev6: p6,
            prev1_piece,
            prev1_to,
        }
    }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if (self.nodes & 511) == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.aborted = true;
                return true;
            }
            if let Some(limit) = self.max_nodes {
                if self.nodes >= limit {
                    self.aborted = true;
                    return true;
                }
            }
            if self.tm.hard_expired(self.start.elapsed_ms()) {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    /// Quiescence search — STRICTLY zero recursive TT probes/stores on Skylake 6 MB L3.
    fn qsearch<const IS_PV: bool>(
        &mut self,
        pos: &mut Position,
        mut alpha: i32,
        beta: i32,
        ply: usize,
    ) -> i32 {
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= (MAX_PLY as usize) - 2 {
            return evaluate(pos);
        }
        if pos.is_repetition(ply) || pos.is_fifty_move_draw() || pos.is_insufficient_material() {
            return 0;
        }

        let in_check = pos.in_check();
        let mut best_score = -SCORE_INF;
        let mut stand_pat = -SCORE_INF;

        if !in_check {
            let prev1 = self.prev_moves(ply).prev1;
            let raw = evaluate(pos);
            stand_pat = self.hist.correct_eval(pos, raw, prev1);
            best_score = stand_pat;
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut picker = QMovePicker::new(pos, &self.hist, in_check);
        if in_check && picker.is_empty() {
            return -SCORE_MATE + (ply as i32);
        }

        while let Some(mv) = picker.next(pos) {
            if !in_check && !mv.is_promotion() && stand_pat + 950 < alpha {
                // Delta pruning: even capturing a queen cannot raise alpha.
                continue;
            }
            pos.make_move(mv);
            let score = -self.qsearch::<IS_PV>(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(mv);
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best_score
    }

    fn negamax<const IS_PV: bool, const ROOT: bool>(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        if ply < 64 {
            self.stack[ply].pv_len = 0;
        }
        let in_check = pos.in_check();
        if depth <= 0 && !in_check {
            return self.qsearch::<IS_PV>(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= (MAX_PLY as usize) - 2 {
            return evaluate(pos);
        }

        if !ROOT {
            if pos.is_repetition(ply) || pos.is_fifty_move_draw() || pos.is_insufficient_material()
            {
                return 0;
            }
            // Mate-distance pruning.
            let m_alpha = alpha.max(-SCORE_MATE + (ply as i32));
            let m_beta = beta.min(SCORE_MATE - (ply as i32) - 1);
            if m_alpha >= m_beta {
                return m_alpha;
            }
        }

        // Check extension (bounded near MAX_PLY).
        if in_check && ply < (MAX_PLY as usize) - 6 {
            depth += 1;
        }

        let excluded = self.stack[ply].excluded;
        let orig_alpha = alpha;
        let mut tt_move = Move::NONE;
        let mut tt_hit = None;

        if excluded.is_none() {
            tt_hit = self.tt.probe(pos.hash, ply as i32);
            if let Some(entry) = tt_hit {
                tt_move = entry.best_move;
                if !IS_PV && !ROOT && (entry.depth as i32) >= depth {
                    let cutoff = match entry.bound {
                        TTBound::Exact => true,
                        TTBound::Lower => entry.score >= beta,
                        TTBound::Upper => entry.score <= alpha,
                        TTBound::None => false,
                    };
                    if cutoff {
                        return entry.score;
                    }
                }
            }
        }

        let prev = self.prev_moves(ply);
        let tt_pv = IS_PV || tt_hit.map(|e| e.tt_pv).unwrap_or(false);

        // Compute corrected static eval & improving flag.
        let (static_eval, eval) = if in_check {
            self.stack[ply].static_eval = SCORE_NONE;
            (SCORE_NONE, SCORE_NONE)
        } else {
            let raw = evaluate(pos);
            let corr = self.hist.correct_eval(pos, raw, prev.prev1);
            self.stack[ply].static_eval = corr;
            let mut refined = corr;
            if let Some(entry) = tt_hit {
                let bound_ok = (entry.bound == TTBound::Exact)
                    || (entry.bound == TTBound::Lower && entry.score > refined)
                    || (entry.bound == TTBound::Upper && entry.score < refined);
                if bound_ok && entry.score.abs() < SCORE_MATE_THRESHOLD {
                    refined = entry.score;
                }
            }
            (corr, refined)
        };

        let improving = if in_check {
            false
        } else if ply >= 2 && self.stack[ply - 2].static_eval != SCORE_NONE {
            static_eval > self.stack[ply - 2].static_eval
        } else {
            true
        };

        // Pre-move pruning (non-PV, not in check, not excluded).
        if !IS_PV && !ROOT && !in_check && excluded.is_none() {
            // Reverse Futility Pruning (RFP).
            if depth <= 8
                && eval - 75 * (depth - (improving as i32)).max(0) >= beta
                && eval < SCORE_MATE_THRESHOLD
            {
                return eval;
            }

            // Razoring.
            if depth <= 3 && eval + 250 * depth <= alpha {
                let q = self.qsearch::<false>(pos, alpha, alpha + 1, ply);
                if self.aborted {
                    return 0;
                }
                if q <= alpha {
                    return q;
                }
            }

            // Null Move Pruning with verification search at depth >= 12.
            if depth >= 3
                && eval >= beta
                && static_eval >= beta
                && (ply as i32) >= self.nmp_min_ply
                && pos.has_non_pawn_material(pos.side)
                && beta.abs() < SCORE_MATE_THRESHOLD
            {
                let r = 3 + depth / 4 + ((eval - beta) / 200).min(3);
                self.stack[ply].moved_pt = PieceType::None;
                self.stack[ply].moved_piece = 12;
                pos.make_null_move();
                let nmp_score = -self.negamax::<false, false>(
                    pos,
                    depth - 1 - r,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    !cut_node,
                );
                pos.unmake_null_move();
                if self.aborted {
                    return 0;
                }
                if nmp_score >= beta {
                    if nmp_score >= SCORE_MATE_THRESHOLD {
                        return beta;
                    }
                    if depth < 12 || self.nmp_min_ply > 0 {
                        return nmp_score;
                    }
                    // Verification search to guard against deep Zugzwang blunders.
                    self.nmp_min_ply = (ply as i32) + ((depth - r) * 3) / 4;
                    let verif = self.negamax::<false, false>(
                        pos,
                        depth - r,
                        beta - 1,
                        beta,
                        ply,
                        false,
                    );
                    self.nmp_min_ply = 0;
                    if self.aborted {
                        return 0;
                    }
                    if verif >= beta {
                        return verif;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR).
        if tt_move.is_none() && depth >= 3 && (IS_PV || cut_node) {
            depth -= 1;
        }

        let lmr = lmr_table();
        let mut direct_check_mask: Option<[u64; 6]> = None;

        let mut picker = MovePicker::new(pos, &self.hist, ply, tt_move, prev);
        let mut best_score = -SCORE_INF;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0u32;
        let mut moves_searched = 0u32;
        let mut tried_quiets: [MaybeUninit<(Move, PieceType)>; 64] = [MaybeUninit::uninit(); 64];
        let mut tried_q_len = 0usize;
        let mut tried_caps: [MaybeUninit<(Move, usize, PieceType)>; 32] = [MaybeUninit::uninit(); 32];
        let mut tried_c_len = 0usize;

        while let Some(picked) = picker.next(pos, &self.hist) {
            let mv = picked.mv;
            let is_noisy = picked.is_noisy;
            if !excluded.is_none() && mv == excluded {
                continue;
            }
            legal_moves += 1;

            let moving = pos.piece_at(mv.from());
            let moving_pt = moving.piece_type();
            let quiet_hist = picked.score;
            let mut see_state = picked.see_state;

            // Move-loop pruning (non-PV, not in check, past first searched move, non-mate).
            if !IS_PV
                && !ROOT
                && !in_check
                && moves_searched > 0
                && best_score > -SCORE_MATE_THRESHOLD
            {
                let dcm = if let Some(m) = direct_check_mask {
                    m
                } else {
                    let opp_ksq = pos.king_square(pos.side.flip());
                    let occ = pos.occupancy();
                    let b = bishop_attacks(opp_ksq, occ);
                    let r = rook_attacks(opp_ksq, occ);
                    let m = [
                        pawn_attacks(pos.side.flip(), opp_ksq),
                        knight_attacks(opp_ksq),
                        b,
                        r,
                        b | r,
                        0,
                    ];
                    direct_check_mask = Some(m);
                    m
                };
                let direct_check = (dcm[moving_pt.index()] & mv.to().bit()) != 0;

                if !is_noisy && !direct_check {
                    // Late Move Pruning (LMP) — skip all remaining quiets immediately!
                    let lmp_limit = (3 + depth * depth) / (2 - (improving as i32));
                    if depth <= 6 && (moves_searched as i32) >= lmp_limit {
                        picker.skip_remaining_quiets();
                        continue;
                    }
                    // Futility Pruning — skip all remaining quiets immediately!
                    if depth <= 7 && eval + 110 + 95 * depth <= alpha {
                        picker.skip_remaining_quiets();
                        continue;
                    }
                    // History Pruning.
                    if depth <= 4 && !picked.is_priority_quiet && quiet_hist < -2048 * depth {
                        continue;
                    }
                }
                // SEE Pruning (skip redundant `see_ge` when GoodNoisy already passed >= 0).
                if depth <= 8 && !mv.is_promotion() && !direct_check {
                    if is_noisy {
                        if see_state != 1 {
                            let see_margin = -20 * depth * depth;
                            if !pos.see_ge(mv, see_margin) {
                                continue;
                            }
                        }
                    } else if !pos.see_ge(mv, -60 * depth) {
                        continue;
                    }
                }
            }

            let captured_pt = if mv.is_en_passant() {
                PieceType::Pawn
            } else if mv.is_capture() {
                pos.piece_at(mv.to()).piece_type()
            } else {
                PieceType::None
            };
            // Resolve `is_good_noisy` lazily only if LMR will inspect it.
            let need_lmr_see =
                is_noisy && moves_searched >= 1 + (IS_PV as u32) && depth >= 3 && see_state == 0;
            if need_lmr_see {
                see_state = if pos.see_ge(mv, 0) { 1 } else { -1 };
            }
            let is_good_noisy = is_noisy && see_state == 1;

            self.stack[ply].moved_pt = moving_pt;
            self.stack[ply].moved_piece = moving.index();
            self.stack[ply].moved_to = mv.to();

            pos.make_move(mv);
            self.tt.prefetch(pos.hash);
            let gives_check = pos.in_check();
            moves_searched += 1;

            let score = if moves_searched == 1 {
                -self.negamax::<IS_PV, false>(pos, depth - 1, -beta, -alpha, ply + 1, false)
            } else {
                // Fractional tt_pv LMR in 1024ths of a ply.
                let mut r_ply = 0i32;
                if depth >= 3 && moves_searched >= 2 + (IS_PV as u32) && !is_good_noisy {
                    let mut r_1024 = lmr[depth.min(63) as usize][(moves_searched.min(63)) as usize];
                    if IS_PV || tt_pv {
                        r_1024 -= 1024;
                    }
                    if cut_node {
                        r_1024 += 1024;
                    }
                    if !improving {
                        r_1024 += 1024;
                    }
                    if gives_check || picked.is_priority_quiet {
                        r_1024 -= 1024;
                    }
                    if !is_noisy {
                        r_1024 -= ((quiet_hist * 1024) / 4096).clamp(-2048, 2048);
                    }
                    r_ply = (r_1024 / 1024).clamp(0, (depth - 2).max(0));
                }

                let new_depth = depth - 1;
                let mut s = -self.negamax::<false, false>(
                    pos,
                    new_depth - r_ply,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                );
                // Re-search at full depth if LMR failed high (with do-deeper/do-shallower check).
                if r_ply > 0 && s > alpha && !self.aborted {
                    let do_deeper = s > best_score + 40 + 2 * new_depth;
                    let do_shallower = s < best_score + new_depth;
                    let re_depth = (new_depth + (do_deeper as i32) - (do_shallower as i32)).max(1);
                    s = -self.negamax::<false, false>(
                        pos,
                        re_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        !cut_node,
                    );
                }
                if IS_PV && s > alpha && s < beta && !self.aborted {
                    s = -self.negamax::<true, false>(pos, new_depth, -beta, -alpha, ply + 1, false);
                }
                s
            };
            pos.unmake_move(mv);
            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if IS_PV && ply < 64 {
                        self.pv_table[ply][0] = mv;
                        let child_len = if ply + 1 < 64 {
                            self.stack[ply + 1].pv_len
                        } else {
                            0
                        };
                        let copy_len = child_len.min(63 - ply);
                        for k in 0..copy_len {
                            self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                        }
                        self.stack[ply].pv_len = copy_len + 1;
                    }
                    if alpha >= beta {
                        let bonus = history_bonus(depth);
                        if !is_noisy {
                            let threats = picker.enemy_threats(pos);
                            self.hist.add_killer(ply, mv);
                            self.hist.set_counter_move(prev.prev1_piece, prev.prev1_to, mv);
                            self.hist.update_quiet(
                                pos.side,
                                moving_pt,
                                mv,
                                threats,
                                prev.prev1,
                                prev.prev2,
                                prev.prev4,
                                prev.prev6,
                                bonus,
                            );
                            for idx in 0..tried_q_len {
                                let (qmv, qpt) = unsafe { tried_quiets[idx].assume_init() };
                                self.hist.update_quiet(
                                    pos.side,
                                    qpt,
                                    qmv,
                                    threats,
                                    prev.prev1,
                                    prev.prev2,
                                    prev.prev4,
                                    prev.prev6,
                                    -bonus,
                                );
                            }
                        } else if captured_pt != PieceType::None {
                            self.hist
                                .update_capture(moving.index(), mv.to(), captured_pt, bonus);
                        }
                        for idx in 0..tried_c_len {
                            let (cmv, cpiece, ccap) = unsafe { tried_caps[idx].assume_init() };
                            self.hist.update_capture(cpiece, cmv.to(), ccap, -bonus);
                        }
                        break;
                    }
                }
            }

            if !is_noisy && tried_q_len < tried_quiets.len() {
                tried_quiets[tried_q_len].write((mv, moving_pt));
                tried_q_len += 1;
            } else if is_noisy && captured_pt != PieceType::None && tried_c_len < tried_caps.len() {
                tried_caps[tried_c_len].write((mv, moving.index(), captured_pt));
                tried_c_len += 1;
            }
        }

        if legal_moves == 0 {
            return if !excluded.is_none() {
                alpha
            } else if in_check {
                -SCORE_MATE + (ply as i32)
            } else {
                0
            };
        }

        if excluded.is_none() && !self.aborted && !best_move.is_none() {
            let bound = if best_score <= orig_alpha {
                TTBound::Upper
            } else if best_score >= beta {
                TTBound::Lower
            } else {
                TTBound::Exact
            };
            self.tt.store(
                pos.hash,
                best_move,
                best_score,
                if static_eval == SCORE_NONE {
                    0
                } else {
                    static_eval
                },
                depth.max(0).min(255) as u8,
                bound,
                tt_pv,
                ply as i32,
            );

            // Residual Correction History update (only when eval is meaningful and bound agrees).
            if !in_check
                && !best_move.is_noisy()
                && best_score.abs() < SCORE_MATE_THRESHOLD
                && (bound == TTBound::Exact
                    || (bound == TTBound::Lower && best_score > static_eval)
                    || (bound == TTBound::Upper && best_score < static_eval))
            {
                self.hist
                    .update_corr_residual(pos, prev.prev1, best_score, static_eval, depth);
            }
        }

        best_score
    }

    pub fn search<F>(&mut self, pos: &mut Position, limits: &SearchLimits, mut on_info: F) -> SearchResult
    where
        F: FnMut(&PvLine),
    {
        self.tt.ensure_committed();
        self.tt.new_search();
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.nmp_min_ply = 0;
        self.start = Clock::now();
        self.max_nodes = limits.max_nodes;
        self.tm = if limits.infinite {
            TimeManager::disabled()
        } else if let (Some(opt), Some(max)) = (limits.opt_time_ms, limits.max_time_ms) {
            TimeManager::from_soft_hard(opt, max)
        } else if let Some(max) = limits.max_time_ms {
            TimeManager::from_fixed_ms(max)
        } else {
            TimeManager::disabled()
        };

        let mut root_moves = MoveList::new();
        generate_legal(pos, &mut root_moves);
        if root_moves.is_empty() {
            return SearchResult {
                best_move: Move::NONE,
                completed_depth: 0,
                score: if pos.in_check() { -SCORE_MATE } else { 0 },
                nodes: 0,
                elapsed_ms: 0,
                lines: Vec::new(),
            };
        }

        let multipv = limits.multipv.max(1).min(root_moves.len());
        let mut last_lines: Vec<PvLine> = Vec::new();
        let mut best_move = root_moves.get(0);
        let mut best_score = 0;
        let mut completed_depth = 0u8;

        for depth in 1..=limits.max_depth {
            let mut depth_lines: Vec<PvLine> = Vec::with_capacity(multipv);
            let mut excluded_root: Vec<Move> = Vec::with_capacity(multipv);
            let mut best_move_nodes = 0u64;

            for pv_idx in 0..multipv {
                let (mut alpha, mut beta, mut delta) = if depth >= 4 && pv_idx == 0 && completed_depth >= 3 {
                    let d = 16;
                    (
                        (best_score - d).max(-SCORE_INF),
                        (best_score + d).min(SCORE_INF),
                        d,
                    )
                } else {
                    (-SCORE_INF, SCORE_INF, SCORE_INF)
                };

                loop {
                    let mut line_best_score = -SCORE_INF;
                    let mut line_best_move = Move::NONE;
                    let mut line_pv: Vec<Move> = Vec::new();
                    let mut cur_alpha = alpha;

                    let tt_move = self
                        .tt
                        .probe(pos.hash, 0)
                        .map(|p| p.best_move)
                        .unwrap_or(Move::NONE);
                    let mut root_scores = [0i32; 256];
                    for i in 0..root_moves.len() {
                        let mv = root_moves.get(i);
                        root_scores[i] = if pv_idx == 0 && mv == best_move && completed_depth > 0 {
                            2_000_000
                        } else if mv == tt_move {
                            1_500_000
                        } else if mv.is_capture() {
                            100_000
                        } else {
                            0
                        };
                    }

                    for i in 0..root_moves.len() {
                        let mut best_i = i;
                        let mut bs = root_scores[i];
                        for j in (i + 1)..root_moves.len() {
                            if root_scores[j] > bs {
                                bs = root_scores[j];
                                best_i = j;
                            }
                        }
                        if best_i != i {
                            root_moves.swap(i, best_i);
                            root_scores.swap(i, best_i);
                        }
                        let mv = root_moves.get(i);
                        if excluded_root.contains(&mv) {
                            continue;
                        }
                        let moving = pos.piece_at(mv.from());
                        self.stack[0].moved_pt = moving.piece_type();
                        self.stack[0].moved_piece = moving.index();
                        self.stack[0].moved_to = mv.to();
                        self.stack[0].excluded = Move::NONE;

                        let n_before = self.nodes;
                        pos.make_move(mv);
                        let score = if line_best_move.is_none() {
                            -self.negamax::<true, false>(
                                pos,
                                (depth as i32) - 1,
                                -beta,
                                -cur_alpha,
                                1,
                                false,
                            )
                        } else {
                            let mut s = -self.negamax::<false, false>(
                                pos,
                                (depth as i32) - 1,
                                -cur_alpha - 1,
                                -cur_alpha,
                                1,
                                true,
                            );
                            if s > cur_alpha && s < beta && !self.aborted {
                                s = -self.negamax::<true, false>(
                                    pos,
                                    (depth as i32) - 1,
                                    -beta,
                                    -cur_alpha,
                                    1,
                                    false,
                                );
                            }
                            s
                        };
                        pos.unmake_move(mv);
                        if self.aborted {
                            break;
                        }
                        let spent = self.nodes - n_before;

                        if score > line_best_score {
                            line_best_score = score;
                            line_best_move = mv;
                            if pv_idx == 0 {
                                best_move_nodes = spent;
                            }
                            let mut pv = Vec::with_capacity(self.stack[1].pv_len + 1);
                            pv.push(mv);
                            for k in 0..self.stack[1].pv_len {
                                let pm = self.pv_table[1][k];
                                if pm.is_none() {
                                    break;
                                }
                                pv.push(pm);
                            }
                            line_pv = pv;
                            if score > cur_alpha {
                                cur_alpha = score;
                            }
                            if score >= beta {
                                break;
                            }
                        }
                    }

                    if self.aborted {
                        break;
                    }
                    if line_best_score <= alpha && alpha > -SCORE_INF {
                        beta = (alpha + beta) / 2;
                        delta += delta / 2 + 5;
                        alpha = (line_best_score - delta).max(-SCORE_INF);
                    } else if line_best_score >= beta && beta < SCORE_INF {
                        delta += delta / 2 + 5;
                        beta = (line_best_score + delta).min(SCORE_INF);
                    } else {
                        if !line_best_move.is_none() {
                            excluded_root.push(line_best_move);
                            if pv_idx == 0 {
                                self.tt.store(
                                    pos.hash,
                                    line_best_move,
                                    line_best_score,
                                    evaluate(pos),
                                    depth,
                                    TTBound::Exact,
                                    true,
                                    0,
                                );
                            }
                            depth_lines.push(PvLine {
                                multipv_idx: pv_idx + 1,
                                depth,
                                seldepth: self.seldepth,
                                score: line_best_score,
                                nodes: self.nodes,
                                time_ms: self.start.elapsed_ms(),
                                hashfull: self.tt.hashfull(),
                                pv: line_pv,
                            });
                        }
                        break;
                    }
                }

                if self.aborted {
                    break;
                }
            }

            if self.aborted {
                break;
            }

            if let Some(first) = depth_lines.first() {
                best_move = first.pv.first().copied().unwrap_or(best_move);
                best_score = first.score;
                completed_depth = depth;
                for line in &depth_lines {
                    on_info(line);
                }
                last_lines = depth_lines;
            }

            if !limits.infinite {
                if self.tm.should_stop_after_depth(
                    self.start.elapsed_ms(),
                    depth,
                    best_move.0,
                    best_score,
                    best_move_nodes,
                    self.nodes,
                ) {
                    break;
                }
                if best_score.abs() >= SCORE_MATE_THRESHOLD {
                    break;
                }
            }
        }

        if completed_depth == 0 {
            let fallback = PvLine {
                multipv_idx: 1,
                depth: 0,
                seldepth: self.seldepth,
                score: best_score,
                nodes: self.nodes,
                time_ms: self.start.elapsed_ms(),
                hashfull: self.tt.hashfull(),
                pv: vec![best_move],
            };
            on_info(&fallback);
            last_lines = vec![fallback];
        }

        SearchResult {
            best_move,
            completed_depth,
            score: best_score,
            nodes: self.nodes,
            elapsed_ms: self.start.elapsed_ms(),
            lines: last_lines,
        }
    }
}
