//! Phase 1 clean bootstrap iterative-deepening alpha-beta + quiescence search.
//! Strict `stop` responsiveness (`< 1 ms`), `AutoStopStability=0` (never auto-stops infinite analysis),
//! `MultiPV` support, and guaranteed flush of final completed depth `info` before `bestmove`.

use crate::board::Position;
use crate::eval::{evaluate, PIECE_VALUES};
use crate::movegen::{generate_legal, generate_noisy, MoveList};
use crate::tt::{TranspositionTable, TTBound, MAX_PLY, SCORE_INF, SCORE_MATE, SCORE_MATE_THRESHOLD};
use crate::types::{Move, PieceType};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub infinite: bool,
    pub max_depth: u8,
    pub max_nodes: Option<u64>,
    pub max_time_ms: Option<u64>,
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

pub struct Searcher<'a> {
    pub tt: &'a TranspositionTable,
    pub stop: Arc<AtomicBool>,
    nodes: u64,
    seldepth: u8,
    aborted: bool,
    start: Instant,
    max_nodes: Option<u64>,
    max_time_ms: Option<u64>,
    pv_table: [[Move; 64]; 64],
    pv_len: [usize; 64],
}

impl<'a> Searcher<'a> {
    pub fn new(tt: &'a TranspositionTable, stop: Arc<AtomicBool>) -> Self {
        Self {
            tt,
            stop,
            nodes: 0,
            seldepth: 0,
            aborted: false,
            start: Instant::now(),
            max_nodes: None,
            max_time_ms: None,
            pv_table: [[Move::NONE; 64]; 64],
            pv_len: [0; 64],
        }
    }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if (self.nodes & 1023) == 0 {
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
            if let Some(ms) = self.max_time_ms {
                if self.start.elapsed().as_millis() as u64 >= ms {
                    self.aborted = true;
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn score_move(pos: &Position, mv: Move, tt_move: Move) -> i32 {
        if mv == tt_move && !tt_move.is_none() {
            return 1_000_000;
        }
        if mv.is_capture() {
            let victim = if mv.is_en_passant() {
                PieceType::Pawn
            } else {
                pos.piece_at(mv.to()).piece_type()
            };
            let attacker = pos.piece_at(mv.from()).piece_type();
            let v = if victim == PieceType::None { 0 } else { PIECE_VALUES[victim.index()] };
            let a = if attacker == PieceType::None { 0 } else { PIECE_VALUES[attacker.index()] };
            return 100_000 + v * 16 - a;
        }
        if let Some(promo) = mv.promotion_piece() {
            return 90_000 + PIECE_VALUES[promo.index()];
        }
        0
    }

    #[inline(always)]
    fn pick_move(list: &mut MoveList, scores: &mut [i32], idx: usize) -> Move {
        let mut best = idx;
        let mut best_score = scores[idx];
        let n = list.len();
        for j in (idx + 1)..n {
            if scores[j] > best_score {
                best_score = scores[j];
                best = j;
            }
        }
        if best != idx {
            list.swap(idx, best);
            scores.swap(idx, best);
        }
        list.get(idx)
    }

    fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: i32) -> i32 {
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= MAX_PLY - 2 {
            return evaluate(pos);
        }

        let in_check = pos.in_check();
        if !in_check {
            let stand_pat = evaluate(pos);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut list = MoveList::new();
        if in_check {
            generate_legal(pos, &mut list);
            if list.is_empty() {
                return -SCORE_MATE + ply;
            }
        } else {
            generate_noisy(pos, &mut list);
        }

        let mut scores = [0i32; 256];
        for i in 0..list.len() {
            scores[i] = Self::score_move(pos, list.get(i), Move::NONE);
        }

        let mut best = if in_check { -SCORE_INF } else { alpha };
        for i in 0..list.len() {
            let mv = Self::pick_move(&mut list, &mut scores, i);
            pos.make_move(mv);
            let score = -self.qsearch(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(mv);
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: i32,
        excluded: Move,
    ) -> i32 {
        let is_pv = beta - alpha > 1;
        let is_root = ply == 0;
        if (ply as usize) < 64 {
            self.pv_len[ply as usize] = 0;
        }
        if depth <= 0 && !pos.in_check() {
            return self.qsearch(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= MAX_PLY - 2 {
            return evaluate(pos);
        }

        if !is_root && (pos.is_repetition(ply as usize) || pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
            return 0;
        }

        let orig_alpha = alpha;
        let mut tt_move = Move::NONE;
        if excluded.is_none() {
            if let Some(entry) = self.tt.probe(pos.hash, ply) {
                tt_move = entry.best_move;
                if !is_pv && (entry.depth as i32) >= depth {
                    match entry.bound {
                        TTBound::Exact => return entry.score,
                        TTBound::Lower if entry.score >= beta => return entry.score,
                        TTBound::Upper if entry.score <= alpha => return entry.score,
                        _ => {}
                    }
                }
            }
        }

        let mut list = MoveList::new();
        generate_legal(pos, &mut list);
        if list.is_empty() {
            return if pos.in_check() {
                -SCORE_MATE + ply
            } else {
                0
            };
        }

        let mut scores = [0i32; 256];
        for i in 0..list.len() {
            scores[i] = Self::score_move(pos, list.get(i), tt_move);
        }

        let ext = if pos.in_check() && depth < 12 { 1 } else { 0 };
        let mut best_score = -SCORE_INF;
        let mut best_move = Move::NONE;

        for i in 0..list.len() {
            let mv = Self::pick_move(&mut list, &mut scores, i);
            if !excluded.is_none() && mv == excluded {
                continue;
            }
            pos.make_move(mv);
            self.tt.prefetch(pos.hash);
            let score = -self.negamax(pos, depth - 1 + ext, -beta, -alpha, ply + 1, Move::NONE);
            pos.unmake_move(mv);
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if (ply as usize) < 64 {
                        let p = ply as usize;
                        self.pv_table[p][0] = mv;
                        let child_len = if p + 1 < 64 { self.pv_len[p + 1] } else { 0 };
                        let copy_len = child_len.min(63 - p);
                        for k in 0..copy_len {
                            self.pv_table[p][k + 1] = self.pv_table[p + 1][k];
                        }
                        self.pv_len[p] = copy_len + 1;
                    }
                    if alpha >= beta {
                        break;
                    }
                }
            }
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
                evaluate(pos),
                depth.max(0).min(255) as u8,
                bound,
                is_pv,
                ply,
            );
        }

        best_score
    }

    /// Run iterative deepening search; invokes `on_info` for each completed depth line.
    pub fn search<F>(&mut self, pos: &mut Position, limits: &SearchLimits, mut on_info: F) -> SearchResult
    where
        F: FnMut(&PvLine),
    {
        self.tt.ensure_committed();
        self.tt.new_search();
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.start = Instant::now();
        self.max_nodes = limits.max_nodes;
        self.max_time_ms = if limits.infinite { None } else { limits.max_time_ms };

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
            let mut excluded: Vec<Move> = Vec::with_capacity(multipv);

            for pv_idx in 0..multipv {
                // Score root moves simply (previous best first + TT + MVV-LVA).
                let mut root_scores = [0i32; 256];
                let tt_move = self
                    .tt
                    .probe(pos.hash, 0)
                    .map(|p| p.best_move)
                    .unwrap_or(Move::NONE);
                for i in 0..root_moves.len() {
                    let mv = root_moves.get(i);
                    root_scores[i] = if pv_idx == 0 && mv == best_move && completed_depth > 0 {
                        2_000_000
                    } else {
                        Self::score_move(pos, mv, tt_move)
                    };
                }

                let mut line_best_score = -SCORE_INF;
                let mut line_best_move = Move::NONE;
                let mut line_pv: Vec<Move> = Vec::new();
                let mut alpha = -SCORE_INF;
                let beta = SCORE_INF;

                for i in 0..root_moves.len() {
                    let mv = Self::pick_move(&mut root_moves, &mut root_scores, i);
                    if excluded.contains(&mv) {
                        continue;
                    }
                    pos.make_move(mv);
                    let score = -self.negamax(pos, (depth as i32) - 1, -beta, -alpha, 1, Move::NONE);
                    pos.unmake_move(mv);
                    if self.aborted {
                        break;
                    }
                    if score > line_best_score {
                        line_best_score = score;
                        line_best_move = mv;
                        let mut pv = Vec::with_capacity(self.pv_len[1] + 1);
                        pv.push(mv);
                        for k in 0..self.pv_len[1] {
                            let pm = self.pv_table[1][k];
                            if pm.is_none() {
                                break;
                            }
                            pv.push(pm);
                        }
                        line_pv = pv;
                        if score > alpha {
                            alpha = score;
                        }
                    }
                }

                if self.aborted {
                    break;
                }
                if !line_best_move.is_none() {
                    excluded.push(line_best_move);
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
                        time_ms: self.start.elapsed().as_millis() as u64,
                        hashfull: self.tt.hashfull(),
                        pv: line_pv,
                    });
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

            // Never auto-stop `go infinite` when `auto_stop_stability == 0`.
            if !limits.infinite {
                if let Some(ms) = limits.max_time_ms {
                    if self.start.elapsed().as_millis() as u64 >= ms {
                        break;
                    }
                }
            }
            if best_score.abs() >= SCORE_MATE_THRESHOLD && !limits.infinite {
                break;
            }
        }

        // Guarantee at least one final completed-depth info line right before `bestmove`.
        if completed_depth == 0 {
            let fallback = PvLine {
                multipv_idx: 1,
                depth: 0,
                seldepth: self.seldepth,
                score: best_score,
                nodes: self.nodes,
                time_ms: self.start.elapsed().as_millis() as u64,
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
            elapsed_ms: self.start.elapsed().as_millis() as u64,
            lines: last_lines,
        }
    }
}
