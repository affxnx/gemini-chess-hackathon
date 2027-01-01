//! Milestone 2D: Grandmaster alpha-beta search with:
//! - Const-generic `negamax<const IS_PV: bool, const ROOT: bool>`
//! - PVS, Aspiration Windows, Check Extensions, IIR (`d >= 3`)
//! - QSearch with stand-pat, delta pruning, SEE pruning, legal check evasions (ZERO recursive TT!)
//! - Residual Correction History + TT eval refinement + `improving` flag
//! - RFP, Razoring, NMP + Verification (`d >= 12`), ProbCut (`d >= 5`)
//! - Singular Extensions + Multi-Cut + Double + Negative (`d >= 7`)
//! - Fixed-point 1024ths `tt_pv` fractional LMR + do-deeper/do-shallower re-search
//! - LMP, Futility, History, and SEE move-loop pruning
//! - Single-pass low-overhead `MultiPV` (`root_moves` top-K aspiration + null-window tail)

use crate::attacks::{bishop_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Position;
use crate::history::{history_bonus, HistoryTables};
use crate::movegen::{generate_legal, generate_noisy, has_any_legal, MoveList};
use crate::movepicker::{MovePicker, PrevMoves, QMovePicker};
use crate::nnue::{NnueBundle, NnueEvalState};
use crate::syzygy::{SyzygyTb, TbWdl};
use crate::time_mgmt::{Clock, TimeManager};
use crate::tt::{
    TranspositionTable, TTBound, MAX_PLY, SCORE_INF, SCORE_MATE, SCORE_MATE_THRESHOLD, SCORE_NONE,
    SCORE_TB_THRESHOLD, SCORE_TB_WIN,
};
use crate::types::{Move, PieceType, Square};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// Tunable search constants (exposed as UCI options so SPSA can drive them without a rebuild).
#[derive(Clone, Copy, Debug)]
pub struct TuneParams {
    /// Added to the fractional LMR reduction (1024ths of a ply) for quiet moves.
    pub lmr_quiet: i32,
    /// Added to the fractional LMR reduction (1024ths of a ply) for noisy moves.
    pub lmr_noisy: i32,
    /// Reverse futility pruning margin per depth (`eval - rfp * depth >= beta`).
    pub rfp: i32,
    /// Null-move pruning base (`r = nmp + depth / 4 + ...`).
    pub nmp: i32,
    /// Futility pruning: `eval + fut + fut_depth * depth <= alpha`.
    pub fut: i32,
    pub fut_depth: i32,
    /// SEE pruning margin per depth for quiet moves.
    pub see_quiet: i32,
    /// SEE pruning margin for noisy moves (`-see_noisy * depth * depth`).
    pub see_noisy: i32,
    /// Linear scale on the LMR table (1024 = unchanged).
    pub lmr_scale: i32,
    /// Aspiration window half-width at the root (cp).
    pub asp: i32,
}

impl Default for TuneParams {
    fn default() -> Self {
        Self {
            lmr_quiet: 0,
            lmr_noisy: 0,
            rfp: 75,
            nmp: 3,
            fut: 110,
            fut_depth: 95,
            see_quiet: 60,
            see_noisy: 20,
            lmr_scale: 1024,
            asp: 16,
        }
    }
}

/// Per-`go` node-accounting counters, enabled by `SearchLimits::bench_stats`
/// (UCI option `BenchStats`, default false). All counters are deterministic at 1T and cost
/// one predicted branch per site when disabled. Printed once before `bestmove`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BenchStats {
    // node share
    pub nodes_main: u64,
    pub nodes_qs: u64,
    pub nodes_qs_in_check: u64,
    // where the nodes went (attributed by subtraction around the call)
    pub nodes_se: u64,
    pub nodes_probcut: u64,
    pub nodes_nmp: u64,
    pub nodes_nmp_verify: u64,
    pub nodes_lmr_re: u64,
    pub nodes_pv_re: u64,
    pub nodes_root_asp_re: u64,
    pub nodes_root_tail: u64,
    pub node_by_move_idx: [u64; 16],
    // tree shape
    pub pv_nodes: u64,
    pub cut_nodes: u64,
    pub cutoffs: u64,
    pub cutoffs_first_move: u64,
    pub cutoff_move_idx_sum: u64,
    pub moves_searched_sum: u64,
    pub fail_lows: u64,
    pub exacts: u64,
    // LMR
    pub lmr_moves: u64,
    pub lmr_r_sum: u64,
    pub lmr_by_r: [u64; 16],
    pub lmr_researches: u64,
    pub pv_researches: u64,
    // pruning fire counts
    pub prune_rfp: u64,
    pub prune_razor: u64,
    pub prune_nmp: u64,
    pub prune_probcut: u64,
    pub prune_lmp: u64,
    pub prune_fut: u64,
    pub prune_hist: u64,
    pub prune_see_quiet: u64,
    pub prune_see_noisy: u64,
    pub qs_delta_prune: u64,
    pub qs_standpat_cut: u64,
    // singular extension
    pub se_fires: u64,
    pub se_ext: [u64; 4],
    pub se_neg_ext: u64,
    pub se_multicut: u64,
    // TT
    pub tt_probes: u64,
    pub tt_hits: u64,
    pub tt_cutoffs: u64,
    // eval magnitude (states every margin as a multiple of the eval distribution)
    pub eval_count: u64,
    pub eval_abs_sum: u64,
    pub eval_abs_max: i32,
    // root
    pub root_asp_researches: u64,
    pub root_asp_fail_high: u64,
    pub root_asp_fail_low: u64,
}

impl BenchStats {
    pub fn report(&self, depth: u8, aspire: i32) -> String {
        let tot = (self.nodes_main + self.nodes_qs).max(1);
        let main = self.nodes_main.max(1);
        let pct = |n: u64| 100.0 * n as f64 / tot as f64;
        let mean = |s: u64, c: u64| if c == 0 { 0.0 } else { s as f64 / c as f64 };
        let mut f: Vec<(&str, String)> = Vec::new();
        f.push(("depth", depth.to_string()));
        f.push(("nodes", tot.to_string()));
        f.push(("main", self.nodes_main.to_string()));
        f.push(("qs", self.nodes_qs.to_string()));
        f.push(("qfrac_pct", format!("{:.1}", pct(self.nodes_qs))));
        f.push(("qs_incheck_pct", format!("{:.1}", pct(self.nodes_qs_in_check))));
        f.push(("se_pct", format!("{:.1}", pct(self.nodes_se))));
        f.push(("pc_pct", format!("{:.1}", pct(self.nodes_probcut))));
        f.push(("nmp_pct", format!("{:.2}", pct(self.nodes_nmp + self.nodes_nmp_verify))));
        f.push(("lmr_re_pct", format!("{:.1}", pct(self.nodes_lmr_re))));
        f.push(("pv_re_pct", format!("{:.1}", pct(self.nodes_pv_re))));
        f.push((
            "cutoff_rate_pct",
            format!("{:.1}", 100.0 * self.cutoffs as f64 / main as f64),
        ));
        f.push((
            "first_move_cut_pct",
            format!("{:.1}", 100.0 * self.cutoffs_first_move as f64 / self.cutoffs.max(1) as f64),
        ));
        f.push((
            "mean_cutoff_idx",
            format!("{:.2}", mean(self.cutoff_move_idx_sum, self.cutoffs)),
        ));
        f.push((
            "mean_moves_per_node",
            format!("{:.2}", mean(self.moves_searched_sum, main)),
        ));
        f.push((
            "fail_low_pct",
            format!("{:.1}", 100.0 * self.fail_lows as f64 / main as f64),
        ));
        f.push((
            "pvs_re_per_cut",
            format!("{:.2}", self.pv_researches as f64 / self.cutoffs.max(1) as f64),
        ));
        f.push(("lmr_per_node", format!("{:.2}", self.lmr_moves as f64 / main as f64)));
        f.push(("lmr_avg_r", format!("{:.2}", mean(self.lmr_r_sum, self.lmr_moves))));
        f.push((
            "lmr_re_frac_pct",
            format!("{:.1}", 100.0 * self.lmr_researches as f64 / self.lmr_moves.max(1) as f64),
        ));
        f.push((
            "tt_hit_pct",
            format!("{:.1}", 100.0 * self.tt_hits as f64 / self.tt_probes.max(1) as f64),
        ));
        f.push((
            "tt_cut_pct",
            format!("{:.1}", 100.0 * self.tt_cutoffs as f64 / self.tt_probes.max(1) as f64),
        ));
        f.push((
            "ev_mean_abs",
            format!("{:.1}", mean(self.eval_abs_sum, self.eval_count)),
        ));
        f.push(("ev_max_abs", self.eval_abs_max.to_string()));
        f.push((
            "root_asp_re",
            format!("{}/{}/{}", self.root_asp_researches, self.root_asp_fail_high, self.root_asp_fail_low),
        ));
        f.push(("root_asp_pct", format!("{:.1}", pct(self.nodes_root_asp_re))));
        f.push(("root_tail_pct", format!("{:.1}", pct(self.nodes_root_tail))));
        f.push((
            "prunes",
            format!(
                "rfp{} razor{} nmp{} pc{} lmp{} fut{} hist{} seeq{} seen{}",
                self.prune_rfp,
                self.prune_razor,
                self.prune_nmp,
                self.prune_probcut,
                self.prune_lmp,
                self.prune_fut,
                self.prune_hist,
                self.prune_see_quiet,
                self.prune_see_noisy
            ),
        ));
        f.push((
            "qs_prunes",
            format!("delta{} sp{}", self.qs_delta_prune, self.qs_standpat_cut),
        ));
        f.push((
            "se",
            format!(
                "fires{} e0 {} e1 {} e2 {} e3 {} neg{} mc{}",
                self.se_fires,
                self.se_ext[0],
                self.se_ext[1],
                self.se_ext[2],
                self.se_ext[3],
                self.se_neg_ext,
                self.se_multicut
            ),
        ));
        f.push(("hist_r", {
            let mut s = String::new();
            for (r, c) in self.lmr_by_r.iter().enumerate() {
                s.push_str(&format!("{r}:{c} "));
            }
            s
        }));
        f.push(("hist_nodes_by_move_idx", {
            let mut s = String::new();
            for (i, c) in self.node_by_move_idx.iter().enumerate() {
                s.push_str(&format!("{i}:{c} "));
            }
            s
        }));
        f.push(("asp", aspire.to_string()));
        f.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
    }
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
    pub tune: TuneParams,
    /// Collect `BenchStats` for this search and return the report in `SearchResult::bench_line`.
    pub bench_stats: bool,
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
            tune: TuneParams::default(),
            bench_stats: false,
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
    /// `BenchStats::report(..)` when `SearchLimits::bench_stats` was set.
    pub bench_line: Option<String>,
}

/// Increment a `BenchStats` counter when instrumentation is enabled (one predicted branch).
macro_rules! stat {
    ($s:expr, $f:ident) => {
        if let Some(b) = $s.bench.as_deref_mut() {
            b.$f += 1;
        }
    };
    ($s:expr, $f:ident, $v:expr) => {
        if let Some(b) = $s.bench.as_deref_mut() {
            b.$f += $v as u64;
        }
    };
}

#[derive(Copy, Clone)]
struct StackEntry {
    static_eval: i32,
    moved_pt: PieceType,
    moved_piece: usize,
    moved_to: Square,
    excluded: Move,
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
    pub nnue: NnueEvalState,
    pub tb: Option<SyzygyTb>,
    pub shared_nodes: Option<Arc<AtomicU64>>,
    pub nodes: u64,
    nodes_flushed: u64,
    pub thread_id: usize,
    pub lmr_offset: i32,
    pub aspiration_offset: i32,
    pub tune: TuneParams,
    pub bump_tt_age: bool,
    seldepth: u8,
    aborted: bool,
    start: Clock,
    max_nodes: Option<u64>,
    tm: TimeManager,
    nmp_min_ply: i32,
    stack: [StackEntry; (MAX_PLY as usize) + 8],
    pv_table: [[Move; 64]; 64],
    /// Node-accounting counters (None unless `SearchLimits::bench_stats`).
    pub bench: Option<Box<BenchStats>>,
}

impl<'a> Searcher<'a> {
    pub fn new(tt: &'a TranspositionTable, stop: Arc<AtomicBool>) -> Self {
        Self::new_with_history(tt, stop, HistoryTables::new(), NnueBundle::none())
    }

    pub fn new_with_nnue(
        tt: &'a TranspositionTable,
        stop: Arc<AtomicBool>,
        nnue: NnueBundle,
    ) -> Self {
        Self::new_with_history(tt, stop, HistoryTables::new(), nnue)
    }

    pub fn new_with_history(
        tt: &'a TranspositionTable,
        stop: Arc<AtomicBool>,
        hist: HistoryTables,
        nnue: NnueBundle,
    ) -> Self {
        Self {
            tt,
            stop,
            hist,
            nnue: NnueEvalState::new(nnue, MAX_PLY as usize),
            tb: None,
            shared_nodes: None,
            nodes: 0,
            nodes_flushed: 0,
            thread_id: 0,
            lmr_offset: 0,
            aspiration_offset: 0,
            tune: TuneParams::default(),
            bump_tt_age: true,
            seldepth: 0,
            aborted: false,
            start: Clock::now(),
            max_nodes: None,
            tm: TimeManager::disabled(),
            nmp_min_ply: 0,
            stack: [StackEntry::EMPTY; (MAX_PLY as usize) + 8],
            pv_table: [[Move::NONE; 64]; 64],
            bench: None,
        }
    }

    pub fn new_with_state(
        tt: &'a TranspositionTable,
        stop: Arc<AtomicBool>,
        hist: HistoryTables,
        nnue: NnueEvalState,
    ) -> Self {
        Self {
            tt,
            stop,
            hist,
            nnue,
            tb: None,
            shared_nodes: None,
            nodes: 0,
            nodes_flushed: 0,
            thread_id: 0,
            lmr_offset: 0,
            aspiration_offset: 0,
            tune: TuneParams::default(),
            bump_tt_age: true,
            seldepth: 0,
            aborted: false,
            start: Clock::now(),
            max_nodes: None,
            tm: TimeManager::disabled(),
            nmp_min_ply: 0,
            stack: [StackEntry::EMPTY; (MAX_PLY as usize) + 8],
            pv_table: [[Move::NONE; 64]; 64],
            bench: None,
        }
    }

    #[inline(always)]
    fn flush_nodes(&mut self) {
        if let Some(ref sn) = self.shared_nodes {
            let delta = self.nodes - self.nodes_flushed;
            if delta > 0 {
                sn.fetch_add(delta, Ordering::Relaxed);
                self.nodes_flushed = self.nodes;
            }
        }
    }

    #[inline(always)]
    fn aggregate_nodes(&mut self) -> u64 {
        self.flush_nodes();
        if let Some(ref sn) = self.shared_nodes {
            sn.load(Ordering::Relaxed)
        } else {
            self.nodes
        }
    }

    pub fn into_state(self) -> (HistoryTables, NnueEvalState) {
        (self.hist, self.nnue)
    }

    pub fn into_history(self) -> HistoryTables {
        self.hist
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
        if (self.nodes & 255) == 0 {
            if (self.nodes & 2047) == 0 {
                self.flush_nodes();
            }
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
        let in_check = pos.in_check();
        stat!(self, nodes_qs);
        if in_check {
            stat!(self, nodes_qs_in_check);
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= (MAX_PLY as usize) - 2 {
            return self.nnue.evaluate(pos, ply, IS_PV);
        }
        if pos.is_repetition(ply) || pos.is_fifty_move_draw() {
            return 1 - ((self.nodes & 2) as i32);
        }
        if pos.is_insufficient_material() {
            return 0;
        }

        let mut best_score = -SCORE_INF;
        let mut stand_pat = -SCORE_INF;

        if !in_check {
            let prev1 = self.prev_moves(ply).prev1;
            let raw = self.nnue.evaluate(pos, ply, IS_PV);
            stand_pat = self.hist.correct_eval(pos, raw, prev1);
            // Horizon stalemate exactness: with no legal move anywhere the score is 0 (draw),
            // never the static eval. `has_any_legal` returns on the first legal move it finds
            // and must run before the stand-pat beta cutoff, which would otherwise return a
            // (usually hopeless) eval as a fail-high for the stalemated side.
            if !has_any_legal(pos) {
                return 0;
            }
            best_score = stand_pat;
            if stand_pat >= beta {
                stat!(self, qs_standpat_cut);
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
                stat!(self, qs_delta_prune);
                continue;
            }
            self.nnue.push_move(ply, pos, mv);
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
        stat!(self, nodes_main);
        if IS_PV {
            stat!(self, pv_nodes);
        }
        if cut_node {
            stat!(self, cut_nodes);
        }
        if ply as u8 > self.seldepth {
            self.seldepth = ply as u8;
        }
        if ply >= (MAX_PLY as usize) - 2 {
            return self.nnue.evaluate(pos, ply, IS_PV);
        }

        if !ROOT {
            if pos.is_repetition(ply) || pos.is_fifty_move_draw() {
                return 1 - ((self.nodes & 2) as i32);
            }
            if pos.is_insufficient_material() {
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
            stat!(self, tt_probes);
            if let Some(entry) = tt_hit {
                stat!(self, tt_hits);
                tt_move = entry.best_move;
                if !IS_PV && !ROOT && (entry.depth as i32) >= depth {
                    let cutoff = match entry.bound {
                        TTBound::Exact => true,
                        TTBound::Lower => entry.score >= beta,
                        TTBound::Upper => entry.score <= alpha,
                        TTBound::None => false,
                    };
                    if cutoff {
                        stat!(self, tt_cutoffs);
                        return entry.score;
                    }
                }
            }
        }

        let prev = self.prev_moves(ply);
        let tt_pv = IS_PV || tt_hit.map(|e| e.tt_pv).unwrap_or(false);

        // Interior Syzygy WDL tablebase cutoff + exact TB min/max clamping (50-move safe).
        let mut tb_min_score = -SCORE_INF;
        let mut tb_max_score = SCORE_INF;
        if !ROOT
            && excluded.is_none()
            && pos.halfmove_clock == 0
            && pos.castling.0 == 0
            && depth >= 1
        {
            if let Some(ref tb) = self.tb {
                if pos.occupancy().count_ones() <= tb.max_pieces() {
                    if let Some(wdl) = tb.probe_wdl(pos) {
                        let (tb_score, tb_bound) = match wdl {
                            TbWdl::Win => (SCORE_TB_WIN - (ply as i32), TTBound::Lower),
                            TbWdl::Loss => (-SCORE_TB_WIN + (ply as i32), TTBound::Upper),
                            TbWdl::Draw | TbWdl::CursedWin | TbWdl::BlessedLoss => {
                                (0, TTBound::Exact)
                            }
                        };
                        if tb_bound == TTBound::Exact
                            || (tb_bound == TTBound::Lower && tb_score >= beta)
                            || (tb_bound == TTBound::Upper && tb_score <= alpha)
                        {
                            self.tt.store(
                                pos.hash,
                                Move::NONE,
                                tb_score,
                                SCORE_NONE,
                                (depth + 6).min(MAX_PLY - 1) as u8,
                                tb_bound,
                                tt_pv,
                                ply as i32,
                            );
                            return tb_score;
                        }
                        if tb_bound == TTBound::Lower {
                            tb_min_score = tb_score;
                            if tb_score > alpha {
                                alpha = tb_score;
                            }
                        } else {
                            tb_max_score = tb_score;
                        }
                    }
                }
            }
        }

        // Compute raw eval (reusing cached TT raw eval when available), corrected eval & improving.
        let (raw_eval, static_eval, eval) = if in_check {
            self.stack[ply].static_eval = SCORE_NONE;
            (SCORE_NONE, SCORE_NONE, SCORE_NONE)
        } else {
            let cached_raw = tt_hit
                .map(|e| e.static_eval)
                .filter(|&v| v != SCORE_NONE && v.abs() < SCORE_TB_THRESHOLD);
            let raw = match cached_raw {
                Some(v) => v,
                None => self.nnue.evaluate(pos, ply, IS_PV),
            };
            let corr = self.hist.correct_eval(pos, raw, prev.prev1);
            stat!(self, eval_count);
            stat!(self, eval_abs_sum, corr.unsigned_abs());
            if let Some(b) = self.bench.as_deref_mut() {
                if corr.abs() > b.eval_abs_max {
                    b.eval_abs_max = corr.abs();
                }
            }
            self.stack[ply].static_eval = corr;
            let mut refined = corr;
            if let Some(entry) = tt_hit {
                let bound_ok = (entry.bound == TTBound::Exact)
                    || (entry.bound == TTBound::Lower && entry.score > refined)
                    || (entry.bound == TTBound::Upper && entry.score < refined);
                if bound_ok && entry.score.abs() < SCORE_TB_THRESHOLD {
                    refined = entry.score;
                }
            }
            (raw, corr, refined)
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
                && eval - self.tune.rfp * (depth - (improving as i32)).max(0) >= beta
                && eval < SCORE_MATE_THRESHOLD
            {
                stat!(self, prune_rfp);
                return eval;
            }

            // Razoring.
            if depth <= 3 && eval + 250 * depth <= alpha {
                let q = self.qsearch::<false>(pos, alpha, alpha + 1, ply);
                if self.aborted {
                    return 0;
                }
                if q <= alpha {
                    stat!(self, prune_razor);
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
                let r = self.tune.nmp + depth / 4 + ((eval - beta) / 200).min(3);
                self.stack[ply].moved_pt = PieceType::None;
                self.stack[ply].moved_piece = 12;
                self.nnue.push_null(ply);
                pos.make_null_move();
                self.tt.prefetch(pos.hash);
                let nmp_nodes_before = self.nodes;
                let nmp_score = -self.negamax::<false, false>(
                    pos,
                    depth - 1 - r,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    !cut_node,
                );
                stat!(self, nodes_nmp, self.nodes - nmp_nodes_before);
                pos.unmake_null_move();
                if self.aborted {
                    return 0;
                }
                if nmp_score >= beta {
                    if nmp_score >= SCORE_MATE_THRESHOLD {
                        return beta;
                    }
                    if depth < 12 || self.nmp_min_ply > 0 {
                        stat!(self, prune_nmp);
                        return nmp_score;
                    }
                    // Verification search to guard against deep Zugzwang blunders.
                    self.nmp_min_ply = (ply as i32) + ((depth - r) * 3) / 4;
                    let verif_nodes_before = self.nodes;
                    let verif = self.negamax::<false, false>(
                        pos,
                        depth - r,
                        beta - 1,
                        beta,
                        ply,
                        false,
                    );
                    stat!(self, nodes_nmp_verify, self.nodes - verif_nodes_before);
                    self.nmp_min_ply = 0;
                    if self.aborted {
                        return 0;
                    }
                    if verif >= beta {
                        stat!(self, prune_nmp);
                        return verif;
                    }
                }
            }

            // ProbCut (depth >= 5, capture/promotion screening against raised beta).
            if depth >= 5 && beta.abs() < SCORE_MATE_THRESHOLD {
                let pc_beta = (beta + 180 - 40 * (improving as i32)).min(SCORE_MATE_THRESHOLD - 1);
                let pc_skip = tt_hit
                    .map(|e| (e.depth as i32) >= depth - 3 && e.score < pc_beta)
                    .unwrap_or(false);
                if !pc_skip {
                    let pc_see_thresh = (pc_beta - eval).max(1);
                    let mut pc_list = MoveList::new();
                    generate_noisy(pos, &mut pc_list);
                    let mut pc_scores = [MaybeUninit::<i32>::uninit(); 256];
                    for i in 0..pc_list.len() {
                        pc_scores[i].write(MovePicker::score_noisy(pos, &self.hist, pc_list.get(i)));
                    }
                    let n_pc = pc_list.len();
                    let pc_nodes_before = self.nodes;
                    for i in 0..n_pc {
                        let mut best_i = i;
                        let mut bs = unsafe { pc_scores[i].assume_init() };
                        for j in (i + 1)..n_pc {
                            let sc = unsafe { pc_scores[j].assume_init() };
                            if sc > bs {
                                bs = sc;
                                best_i = j;
                            }
                        }
                        if best_i != i {
                            pc_list.swap(i, best_i);
                            pc_scores.swap(i, best_i);
                        }
                        let pmv = pc_list.get(i);
                        if !pos.see_ge(pmv, pc_see_thresh) {
                            continue;
                        }
                        let moving = pos.piece_at(pmv.from());
                        self.stack[ply].moved_pt = moving.piece_type();
                        self.stack[ply].moved_piece = moving.index();
                        self.stack[ply].moved_to = pmv.to();
                        self.stack[ply + 1].double_exts = self.stack[ply].double_exts;

                        self.nnue.push_move(ply, pos, pmv);
                        pos.make_move(pmv);
                        let mut s = -self.qsearch::<false>(pos, -pc_beta, -pc_beta + 1, ply + 1);
                        if s >= pc_beta && !self.aborted {
                            s = -self.negamax::<false, false>(
                                pos,
                                depth - 4,
                                -pc_beta,
                                -pc_beta + 1,
                                ply + 1,
                                !cut_node,
                            );
                        }
                        pos.unmake_move(pmv);
                        if self.aborted {
                            return 0;
                        }
                        if s >= pc_beta {
                            stat!(self, prune_probcut);
                            stat!(self, nodes_probcut, self.nodes - pc_nodes_before);
                            self.tt.store(
                                pos.hash,
                                pmv,
                                s,
                                raw_eval,
                                (depth - 3).max(0) as u8,
                                TTBound::Lower,
                                tt_pv,
                                ply as i32,
                            );
                            return s;
                        }
                    }
                    stat!(self, nodes_probcut, self.nodes - pc_nodes_before);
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
                        stat!(self, prune_lmp);
                        picker.skip_remaining_quiets();
                        continue;
                    }
                    // Futility Pruning — skip all remaining quiets immediately!
                    if depth <= 7 && eval + self.tune.fut + self.tune.fut_depth * depth <= alpha {
                        stat!(self, prune_fut);
                        picker.skip_remaining_quiets();
                        continue;
                    }
                    // History Pruning.
                    if depth <= 4 && !picked.is_priority_quiet && quiet_hist < -2048 * depth {
                        stat!(self, prune_hist);
                        continue;
                    }
                }
                // SEE Pruning (skip redundant `see_ge` when GoodNoisy already passed >= 0).
                if depth <= 8 && !mv.is_promotion() && !direct_check {
                    if is_noisy {
                        if see_state != 1 {
                            let see_margin = -self.tune.see_noisy * depth * depth;
                            if !pos.see_ge(mv, see_margin) {
                                stat!(self, prune_see_noisy);
                                continue;
                            }
                        }
                    } else if !pos.see_ge(mv, -self.tune.see_quiet * depth) {
                        stat!(self, prune_see_quiet);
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

            // Singular Extensions + Multi-Cut + Double + Triple + Negative Extensions.
            let mut ext = 0i32;
            let mut cur_double_exts = self.stack[ply].double_exts;
            if !ROOT
                && depth >= 7
                && mv == tt_move
                && excluded.is_none()
                && ply < (MAX_PLY as usize) - 10
            {
                if let Some(entry) = tt_hit {
                    if (entry.depth as i32) + 3 >= depth
                        && matches!(entry.bound, TTBound::Lower | TTBound::Exact)
                        && entry.score.abs() < SCORE_TB_THRESHOLD
                    {
                        let s_beta = (entry.score - 2 * depth).max(-SCORE_TB_THRESHOLD + 1);
                        let s_depth = (depth - 1) / 2;
                        let saved_eval = self.stack[ply].static_eval;
                        self.stack[ply].excluded = mv;
                        stat!(self, se_fires);
                        let se_nodes_before = self.nodes;
                        let s_score = self.negamax::<false, false>(
                            pos,
                            s_depth,
                            s_beta - 1,
                            s_beta,
                            ply,
                            cut_node,
                        );
                        stat!(self, nodes_se, self.nodes - se_nodes_before);
                        self.stack[ply].excluded = Move::NONE;
                        self.stack[ply].static_eval = saved_eval;
                        if self.aborted {
                            return 0;
                        }

                        if s_score < s_beta {
                            ext = 1;
                            if !IS_PV
                                && !is_noisy
                                && depth >= 10
                                && s_score < s_beta - 200
                                && cur_double_exts < 4
                            {
                                ext = 3;
                                cur_double_exts += 1;
                            } else if !IS_PV && s_score < s_beta - 25 && cur_double_exts < 6 {
                                ext = 2;
                                cur_double_exts += 1;
                            }
                            if let Some(b) = self.bench.as_deref_mut() {
                                b.se_ext[ext.min(3) as usize] += 1;
                            }
                        } else if s_beta >= beta {
                            // Multi-Cut: alternative moves already beat beta!
                            stat!(self, se_multicut);
                            return s_beta;
                        } else if entry.score >= beta || entry.score <= alpha {
                            // Negative Extension: TT move is non-singular and strongly bounded.
                            ext = -1;
                            stat!(self, se_neg_ext);
                        }
                    }
                }
            }

            self.stack[ply].moved_pt = moving_pt;
            self.stack[ply].moved_piece = moving.index();
            self.stack[ply].moved_to = mv.to();
            self.stack[ply + 1].double_exts = cur_double_exts;

            self.nnue.push_move(ply, pos, mv);
            pos.make_move(mv);
            self.tt.prefetch(pos.hash);
            let gives_check = pos.in_check();
            moves_searched += 1;
            let new_depth = (depth - 1 + ext).max(0);

            let attempt_nodes_before = self.nodes;
            let score = if moves_searched == 1 {
                -self.negamax::<IS_PV, false>(pos, new_depth, -beta, -alpha, ply + 1, false)
            } else {
                // Fractional tt_pv LMR in 1024ths of a ply (keep SEE>=0 good captures unreduced).
                let mut r_ply = 0i32;
                if depth >= 3 && moves_searched >= 2 + (IS_PV as u32) && !is_good_noisy {
                    let mut r_1024 =
                        lmr[depth.min(63) as usize][(moves_searched.min(63)) as usize]
                            * self.tune.lmr_scale
                            / 1024
                            + self.lmr_offset;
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
                        r_1024 += self.tune.lmr_quiet;
                    } else {
                        r_1024 += self.tune.lmr_noisy;
                    }
                    r_ply = (r_1024 / 1024).clamp(0, (new_depth - 1).max(0));
                    stat!(self, lmr_moves);
                    stat!(self, lmr_r_sum, r_ply);
                    if let Some(b) = self.bench.as_deref_mut() {
                        b.lmr_by_r[(r_ply.min(15)) as usize] += 1;
                    }
                }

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
                    let lmr_re_before = self.nodes;
                    s = -self.negamax::<false, false>(
                        pos,
                        re_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        !cut_node,
                    );
                    stat!(self, lmr_researches);
                    stat!(self, nodes_lmr_re, self.nodes - lmr_re_before);
                }
                if IS_PV && s > alpha && s < beta && !self.aborted {
                    let pv_re_before = self.nodes;
                    s = -self.negamax::<true, false>(pos, new_depth, -beta, -alpha, ply + 1, false);
                    stat!(self, pv_researches);
                    stat!(self, nodes_pv_re, self.nodes - pv_re_before);
                }
                s
            };
            if let Some(b) = self.bench.as_deref_mut() {
                b.node_by_move_idx[(moves_searched.min(15)) as usize] +=
                    self.nodes - attempt_nodes_before;
            }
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
                        stat!(self, cutoffs);
                        stat!(self, cutoff_move_idx_sum, moves_searched);
                        if moves_searched == 1 {
                            stat!(self, cutoffs_first_move);
                        }
                        let bonus = history_bonus(depth);
                        if !is_noisy {
                            let threats = picker.enemy_threats(pos);
                            self.hist.add_killer(ply, mv);
                            self.hist.set_counter_move(prev.prev1_piece, prev.prev1_to, mv);
                            self.hist.update_low_ply(ply, mv, bonus);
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
                                self.hist.update_low_ply(ply, qmv, -bonus);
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

        stat!(self, moves_searched_sum, moves_searched);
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
            let mut clamped_lower = false;
            let mut clamped_upper = false;
            if best_score < tb_min_score {
                best_score = tb_min_score;
                clamped_lower = true;
            }
            if best_score > tb_max_score {
                best_score = tb_max_score;
                clamped_upper = true;
            }
            let bound = if clamped_upper || best_score <= orig_alpha {
                TTBound::Upper
            } else if clamped_lower || best_score >= beta {
                TTBound::Lower
            } else {
                TTBound::Exact
            };
            if !clamped_lower && !clamped_upper {
                if bound == TTBound::Exact {
                    stat!(self, exacts);
                } else if bound == TTBound::Upper {
                    stat!(self, fail_lows);
                }
            }
            self.tt.store(
                pos.hash,
                best_move,
                best_score,
                raw_eval,
                depth.max(0).min(255) as u8,
                bound,
                tt_pv,
                ply as i32,
            );

            // Residual Correction History update (only when eval is meaningful and bound agrees).
            if !in_check
                && !best_move.is_noisy()
                && best_score.abs() < SCORE_TB_THRESHOLD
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
        if self.bump_tt_age {
            self.tt.new_search();
        }
        self.nnue.reset_root();
        self.nodes = 0;
        self.nodes_flushed = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.nmp_min_ply = 0;
        self.bench = if limits.bench_stats {
            Some(Box::new(BenchStats::default()))
        } else {
            None
        };
        self.start = Clock::now();
        self.max_nodes = limits.max_nodes;
        self.tune = limits.tune;
        self.tm = if limits.infinite {
            TimeManager::disabled()
        } else if let (Some(opt), Some(max)) = (limits.opt_time_ms, limits.max_time_ms) {
            TimeManager::from_soft_hard(opt, max)
        } else if let Some(max) = limits.max_time_ms {
            TimeManager::from_fixed_ms(max)
        } else {
            TimeManager::disabled()
        };

        let mut raw_moves = MoveList::new();
        generate_legal(pos, &mut raw_moves);
        if raw_moves.is_empty() {
            return SearchResult {
                best_move: Move::NONE,
                completed_depth: 0,
                score: if pos.in_check() { -SCORE_MATE } else { 0 },
                nodes: 0,
                elapsed_ms: 0,
                lines: Vec::new(),
                bench_line: None,
            };
        }

        #[derive(Clone)]
        struct RootMove {
            mv: Move,
            score: i32,
            prev_score: i32,
            nodes: u64,
            pv: Vec<Move>,
        }

        let tt_root_move = self
            .tt
            .probe(pos.hash, 0)
            .map(|p| p.best_move)
            .unwrap_or(Move::NONE);
        let mut root_moves: Vec<RootMove> = raw_moves
            .as_slice()
            .iter()
            .map(|&mv| RootMove {
                mv,
                score: -SCORE_INF,
                prev_score: if mv == tt_root_move {
                    1_000_000
                } else if mv.is_noisy() {
                    100
                } else {
                    0
                },
                nodes: 0,
                pv: vec![mv],
            })
            .collect();

        let multipv = limits.multipv.max(1).min(root_moves.len());

        // Root Syzygy WDL filtering: never blunder a won endgame or miss a saving draw!
        if multipv == 1 && pos.castling.0 == 0 && root_moves.len() > 1 {
            if let Some(tb) = self.tb.clone() {
                if pos.occupancy().count_ones() <= tb.max_pieces() {
                    let mut probed: Vec<(RootMove, TbWdl)> = Vec::with_capacity(root_moves.len());
                    let mut all_ok = true;
                    for rm in &root_moves {
                        pos.make_move(rm.mv);
                        let wdl = tb.probe_wdl(pos).map(|w| w.negate());
                        pos.unmake_move(rm.mv);
                        if let Some(w) = wdl {
                            probed.push((rm.clone(), w));
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && !probed.is_empty() {
                        let best_wdl = probed.iter().map(|(_, w)| *w).max().unwrap();
                        let filtered: Vec<RootMove> = probed
                            .into_iter()
                            .filter(|(_, w)| *w == best_wdl)
                            .map(|(rm, _)| rm)
                            .collect();
                        if !filtered.is_empty() {
                            root_moves = filtered;
                        }
                    }
                }
            }
        }

        let mut last_lines: Vec<PvLine> = Vec::new();
        let mut best_move = root_moves[0].mv;
        let mut best_score = 0;
        let mut completed_depth = 0u8;
        let base_asp = self.tune.asp + self.aspiration_offset;

        // UCI `go infinite` must not stop on its own: allow the iteration loop to keep
        // deepening past the default 64-ply ceiling (simple endgames reach it in seconds
        // because of the TT) until the GUI sends `stop`.
        const INFINITE_MAX_DEPTH: u8 = 200;
        let depth_cap = if limits.infinite {
            INFINITE_MAX_DEPTH
        } else {
            limits.max_depth
        };

        let mut depth = 0u8;
        loop {
            // `go infinite` must never leave the loop on its own (UCI: the search runs
            // until `stop`). At the depth cap the search simply re-iterates the same depth
            // until the GUI stops it instead of exiting; a non-infinite search ends here.
            if depth < depth_cap {
                depth += 1;
            } else if limits.infinite {
                // saturated: repeat the cap depth until `stop`
            } else {
                break;
            }
            // Helper thread diversity: skip alternating even/odd depths starting at depth 4.
            if self.thread_id > 0
                && depth >= 4
                && depth < depth_cap
                && ((depth as usize + self.thread_id) & 1) == 0
            {
                continue;
            }

            // Sort by previous depth score (exact ordering for single-pass MultiPV).
            root_moves.sort_by(|a, b| b.prev_score.cmp(&a.prev_score));
            for rm in &mut root_moves {
                rm.score = -SCORE_INF;
            }

            let mut top_scores: Vec<i32> = Vec::with_capacity(multipv);
            let mut depth_aborted = false;

            // Single-pass root loop sharing one TT generation per depth!
            for idx in 0..root_moves.len() {
                let mv = root_moves[idx].mv;
                let moving = pos.piece_at(mv.from());
                self.stack[0].moved_pt = moving.piece_type();
                self.stack[0].moved_piece = moving.index();
                self.stack[0].moved_to = mv.to();
                self.stack[0].excluded = Move::NONE;
                self.stack[1].double_exts = 0;

                let n_before = self.nodes;
                let (score, pv) = if idx < multipv {
                    // Top-K PV candidate: tight aspiration window around previous score.
                    let prev_sc = root_moves[idx].prev_score;
                    let (mut alpha, mut beta, mut delta) = if depth >= 4
                        && completed_depth >= 3
                        && prev_sc.abs() < SCORE_MATE_THRESHOLD
                    {
                        (
                            (prev_sc - base_asp).max(-SCORE_INF),
                            (prev_sc + base_asp).min(SCORE_INF),
                            base_asp,
                        )
                    } else {
                        (-SCORE_INF, SCORE_INF, SCORE_INF)
                    };

                    let mut final_sc = -SCORE_INF;
                    let mut final_pv = vec![mv];
                    let mut asp_attempts = 0u32;
                    loop {
                        asp_attempts += 1;
                        if asp_attempts > 1 {
                            stat!(self, root_asp_researches);
                        }
                        let asp_nodes_before = self.nodes;
                        self.nnue.push_move(0, pos, mv);
                        pos.make_move(mv);
                        let sc = -self.negamax::<true, false>(
                            pos,
                            (depth as i32) - 1,
                            -beta,
                            -alpha,
                            1,
                            false,
                        );
                        pos.unmake_move(mv);
                        if asp_attempts > 1 {
                            stat!(self, nodes_root_asp_re, self.nodes - asp_nodes_before);
                        }
                        if self.aborted {
                            break;
                        }
                        if sc <= alpha && alpha > -SCORE_INF {
                            stat!(self, root_asp_fail_low);
                            beta = (alpha + beta) / 2;
                            delta += delta / 2 + 5;
                            alpha = (sc - delta).max(-SCORE_INF);
                        } else if sc >= beta && beta < SCORE_INF {
                            stat!(self, root_asp_fail_high);
                            delta += delta / 2 + 5;
                            beta = (sc + delta).min(SCORE_INF);
                        } else {
                            final_sc = sc;
                            let mut p = Vec::with_capacity(self.stack[1].pv_len + 1);
                            p.push(mv);
                            for k in 0..self.stack[1].pv_len {
                                let pm = self.pv_table[1][k];
                                if pm.is_none() {
                                    break;
                                }
                                p.push(pm);
                            }
                            final_pv = p;
                            break;
                        }
                    }
                    (final_sc, final_pv)
                } else {
                    // Tail move beyond MultiPV K: scaled Root LMR + null-window against K-th best.
                    let kth = *top_scores.last().unwrap_or(&-SCORE_INF);
                    self.nnue.push_move(0, pos, mv);
                    pos.make_move(mv);
                    let gives_check = pos.in_check();
                    let r = if depth >= 5
                        && idx >= multipv + 3
                        && !mv.is_noisy()
                        && !mv.is_promotion()
                    {
                        let base_r = (lmr_table()[depth.min(63) as usize][(idx + 1).min(63)]
                            / 1024)
                            - 1;
                        (base_r - (gives_check as i32)).clamp(0, 2.min((depth as i32 - 2).max(0)))
                    } else {
                        0
                    };
                    let mut sc = -self.negamax::<false, false>(
                        pos,
                        (depth as i32) - 1 - r,
                        -kth - 1,
                        -kth,
                        1,
                        true,
                    );
                    if r > 0 && sc > kth && !self.aborted {
                        sc = -self.negamax::<false, false>(
                            pos,
                            (depth as i32) - 1,
                            -kth - 1,
                            -kth,
                            1,
                            true,
                        );
                    }
                    let mut final_pv = vec![mv];
                    if sc > kth && !self.aborted {
                        sc = -self.negamax::<true, false>(
                            pos,
                            (depth as i32) - 1,
                            -SCORE_INF,
                            -kth,
                            1,
                            false,
                        );
                        let mut p = Vec::with_capacity(self.stack[1].pv_len + 1);
                        p.push(mv);
                        for k in 0..self.stack[1].pv_len {
                            let pm = self.pv_table[1][k];
                            if pm.is_none() {
                                break;
                            }
                            p.push(pm);
                        }
                        final_pv = p;
                    }
                    pos.unmake_move(mv);
                    (sc, final_pv)
                };

                if self.aborted {
                    depth_aborted = true;
                    break;
                }

                let spent = self.nodes - n_before;
                if idx >= multipv {
                    stat!(self, nodes_root_tail, spent);
                }
                root_moves[idx].score = score;
                root_moves[idx].nodes = spent;
                root_moves[idx].pv = pv;

                // Keep top-K threshold updated immediately so subsequent tail moves tighten further.
                if top_scores.len() < multipv {
                    top_scores.push(score);
                    top_scores.sort_by(|a, b| b.cmp(a));
                } else if score > top_scores[multipv - 1] {
                    top_scores[multipv - 1] = score;
                    top_scores.sort_by(|a, b| b.cmp(a));
                }
            }

            if depth_aborted {
                break;
            }

            for rm in &mut root_moves {
                rm.prev_score = rm.score;
            }
            root_moves.sort_by(|a, b| b.score.cmp(&a.score));

            let mut depth_lines: Vec<PvLine> = Vec::with_capacity(multipv);
            let now_ms = self.start.elapsed_ms();
            let hf = self.tt.hashfull();
            let agg_nodes = self.aggregate_nodes();
            for pv_idx in 0..multipv {
                let rm = &root_moves[pv_idx];
                depth_lines.push(PvLine {
                    multipv_idx: pv_idx + 1,
                    depth,
                    seldepth: self.seldepth,
                    score: rm.score,
                    nodes: agg_nodes,
                    time_ms: now_ms,
                    hashfull: hf,
                    pv: rm.pv.clone(),
                });
            }

            best_move = root_moves[0].mv;
            best_score = root_moves[0].score;
            let best_move_nodes = root_moves[0].nodes;
            completed_depth = depth;

            self.tt.store(
                pos.hash,
                best_move,
                best_score,
                self.nnue.evaluate(pos, 0, true),
                depth,
                TTBound::Exact,
                true,
                0,
            );

            for line in &depth_lines {
                on_info(line);
            }
            last_lines = depth_lines;

            if !limits.infinite {
                if root_moves.len() == 1 && depth >= 1 {
                    break;
                }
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
            if !limits.infinite && depth >= depth_cap {
                break;
            }
        }

        let agg_nodes = self.aggregate_nodes();
        if completed_depth == 0 {
            let fallback = PvLine {
                multipv_idx: 1,
                depth: 0,
                seldepth: self.seldepth,
                score: best_score,
                nodes: agg_nodes,
                time_ms: self.start.elapsed_ms(),
                hashfull: self.tt.hashfull(),
                pv: vec![best_move],
            };
            on_info(&fallback);
            last_lines = vec![fallback];
        }

        let bench_line = self
            .bench
            .as_deref()
            .map(|b| b.report(completed_depth, self.tune.asp));
        SearchResult {
            best_move,
            completed_depth,
            score: best_score,
            nodes: self.nodes,
            elapsed_ms: self.start.elapsed_ms(),
            lines: last_lines,
            bench_line,
        }
    }
}

#[cfg(test)]
impl Searcher<'_> {
    /// Test-only direct quiescence entry (fresh state, stm POV, cp).
    ///
    /// Used by the regression tests for horizon correctness (stalemate in qsearch).
    pub(crate) fn debug_qsearch(&mut self, pos: &mut Position) -> i32 {
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.start = Clock::now();
        self.tm = TimeManager::disabled();
        self.nnue.reset_root();
        self.qsearch::<false>(pos, -SCORE_INF, SCORE_INF, 0)
    }
}
