//! L2-resident compact search history heuristics and residual-gravity Correction History.
//!
//! Skylake 256 KB L2 invariants:
//! - `MainHistory`: `16 KB`
//! - `ThreatHistory`: `6 KB`
//! - `CaptureHistory`: `9 KB`
//! - `ContHistory`: compact `i8` opp (1-ply) + own (2/4/6-ply shared) = `288 KB` total virtual,
//!   active slice well inside L2 cache.
//! - `CorrHist`: 4 tables (`pawn`, 2x `non_pawn`, `cont`) = `49.5 KB`, updated ONLY with the
//!   residual error `best_score - corrected_eval`.

use crate::board::Position;
use crate::tt::SCORE_MATE_THRESHOLD;
use crate::types::{Color, Move, PieceType, Square};

pub const HIST_MAX: i32 = 16384;
pub const CORR_SIZE: usize = 4096;
pub const CORR_MASK: usize = CORR_SIZE - 1;
pub const CORR_GRAIN: i32 = 256;
pub const CORR_MAX: i32 = CORR_GRAIN * 128; // max +/-128 cp correction per table

#[inline(always)]
fn gravity_i16(entry: &mut i16, bonus: i32) {
    let b = bonus.clamp(-HIST_MAX, HIST_MAX);
    let cur = *entry as i32;
    let next = cur + b - (cur * b.abs()) / HIST_MAX;
    *entry = next.clamp(-HIST_MAX, HIST_MAX) as i16;
}

#[inline(always)]
fn gravity_i8(entry: &mut i8, bonus: i32) {
    // Smoothly scale bonus into [-127, 127] with gravity saturation.
    let b = (bonus / 64).clamp(-127, 127);
    if b == 0 {
        return;
    }
    let cur = *entry as i32;
    let next = cur + b - (cur * b.abs()) / 127;
    *entry = next.clamp(-127, 127) as i8;
}

#[inline(always)]
fn corr_gravity(entry: &mut i16, err_cp: i32, weight_num: i32) {
    let cur = *entry as i32;
    let delta = (err_cp * CORR_GRAIN * weight_num) / 1024 - cur / 512;
    let next = (cur + delta).clamp(-CORR_MAX, CORR_MAX);
    *entry = next as i16;
}

/// Rank-normalized square relative to `side` so White and Black share ContHistory symmetrically.
#[inline(always)]
fn rel_sq(side: Color, sq: Square) -> usize {
    if side == Color::White {
        sq.index()
    } else {
        sq.flip_rank().index()
    }
}

/// Compact continuation history indexed by `[prev_pt][prev_to_rel][cur_pt][cur_to_rel]`.
#[repr(C)]
struct ContTable {
    data: Box<[[[[i8; 64]; 6]; 64]; 6]>,
}

impl ContTable {
    fn new() -> Self {
        let size = 6 * 64 * 6 * 64;
        let layout = std::alloc::Layout::array::<i8>(size).expect("valid ContTable layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut [[[[i8; 64]; 6]; 64]; 6] };
        assert!(!ptr.is_null(), "OOM allocating ContTable");
        let data = unsafe { Box::from_raw(ptr) };
        Self { data }
    }

    fn clear(&mut self) {
        unsafe {
            core::ptr::write_bytes(self.data.as_mut_ptr() as *mut u8, 0, 6 * 64 * 6 * 64);
        }
    }

    #[inline(always)]
    fn get(&self, prev_pt: PieceType, prev_to: usize, pt: PieceType, to: usize) -> i32 {
        (self.data[prev_pt.index()][prev_to][pt.index()][to] as i32) * 64
    }

    #[inline(always)]
    fn update(&mut self, prev_pt: PieceType, prev_to: usize, pt: PieceType, to: usize, bonus: i32) {
        gravity_i8(&mut self.data[prev_pt.index()][prev_to][pt.index()][to], bonus);
    }
}

pub struct HistoryTables {
    /// `[side][from][to]` = `16 KB`.
    main: Box<[[[i16; 64]; 64]; 2]>,
    /// `[side][moving_pt][to][from_threat][to_threat]` = `6 KB`.
    threat: Box<[[[[[i16; 2]; 2]; 64]; 6]; 2]>,
    /// `[moving_piece][to][captured_pt]` = `9 KB`.
    capture: Box<[[[i16; 6]; 64]; 12]>,
    /// 1-ply opponent -> us continuation (`i8`, `144 KB`).
    cont_opp: ContTable,
    /// Shared 2/4/6-ply own -> us continuation (`i8`, `144 KB`).
    cont_own: ContTable,
    /// Low-ply butterfly history (`[ply < 4][from][to]` = `32 KB`).
    low_ply: Box<[[[i16; 64]; 64]; 4]>,
    /// Killer moves per ply.
    pub killers: [[Move; 2]; 128],
    /// Countermoves indexed by `[prev_piece][prev_to]`.
    pub counter_moves: [[Move; 64]; 12],
    /// Residual Correction History tables (`81.5 KB`).
    pawn_corr: Box<[[i16; CORR_SIZE]; 2]>,
    non_pawn_corr: Box<[[[i16; CORR_SIZE]; 2]; 2]>,
    minor_corr: Box<[[i16; CORR_SIZE]; 2]>,
    major_corr: Box<[[i16; CORR_SIZE]; 2]>,
    cont_corr: Box<[[[i16; 64]; 6]; 2]>,
}

impl Default for HistoryTables {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryTables {
    pub fn new() -> Self {
        Self {
            main: box_zeroed(),
            threat: box_zeroed(),
            capture: box_zeroed(),
            cont_opp: ContTable::new(),
            cont_own: ContTable::new(),
            low_ply: box_zeroed(),
            killers: [[Move::NONE; 2]; 128],
            counter_moves: [[Move::NONE; 64]; 12],
            pawn_corr: box_zeroed(),
            non_pawn_corr: box_zeroed(),
            minor_corr: box_zeroed(),
            major_corr: box_zeroed(),
            cont_corr: box_zeroed(),
        }
    }

    pub fn clear(&mut self) {
        zero_box(&mut self.main);
        zero_box(&mut self.threat);
        zero_box(&mut self.capture);
        self.cont_opp.clear();
        self.cont_own.clear();
        zero_box(&mut self.low_ply);
        self.killers = [[Move::NONE; 2]; 128];
        self.counter_moves = [[Move::NONE; 64]; 12];
        zero_box(&mut self.pawn_corr);
        zero_box(&mut self.non_pawn_corr);
        zero_box(&mut self.minor_corr);
        zero_box(&mut self.major_corr);
        zero_box(&mut self.cont_corr);
    }

    #[inline(always)]
    pub fn low_ply_score(&self, ply: usize, mv: Move) -> i32 {
        if ply < 4 {
            (self.low_ply[ply][mv.from().index()][mv.to().index()] as i32) / 2
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn update_low_ply(&mut self, ply: usize, mv: Move, bonus: i32) {
        if ply < 4 {
            gravity_i16(&mut self.low_ply[ply][mv.from().index()][mv.to().index()], bonus);
        }
    }

    #[inline(always)]
    pub fn add_killer(&mut self, ply: usize, mv: Move) {
        if ply < 128 && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    #[inline(always)]
    pub fn set_counter_move(&mut self, prev_piece: usize, prev_to: usize, mv: Move) {
        if prev_piece < 12 && prev_to < 64 {
            self.counter_moves[prev_piece][prev_to] = mv;
        }
    }

    #[inline(always)]
    pub fn get_counter_move(&self, prev_piece: usize, prev_to: usize) -> Move {
        if prev_piece < 12 && prev_to < 64 {
            self.counter_moves[prev_piece][prev_to]
        } else {
            Move::NONE
        }
    }

    #[inline(always)]
    pub fn main_and_threat_score(
        &self,
        side: Color,
        pt: PieceType,
        mv: Move,
        enemy_threats: u64,
    ) -> i32 {
        let from = mv.from();
        let to = mv.to();
        let ft = ((enemy_threats & from.bit()) != 0) as usize;
        let tt = ((enemy_threats & to.bit()) != 0) as usize;
        (self.main[side.index()][from.index()][to.index()] as i32)
            + (self.threat[side.index()][pt.index()][to.index()][ft][tt] as i32)
    }

    #[inline(always)]
    pub fn cont_score(
        &self,
        side: Color,
        pt: PieceType,
        to: Square,
        prev1: Option<(PieceType, Square)>,
        prev2: Option<(PieceType, Square)>,
        prev4: Option<(PieceType, Square)>,
        prev6: Option<(PieceType, Square)>,
    ) -> i32 {
        let cur_to = rel_sq(side, to);
        let mut s = 0i32;
        if let Some((ppt, pto)) = prev1 {
            s += self.cont_opp.get(ppt, rel_sq(side.flip(), pto), pt, cur_to);
        }
        if let Some((ppt, pto)) = prev2 {
            s += self.cont_own.get(ppt, rel_sq(side, pto), pt, cur_to);
        }
        if let Some((ppt, pto)) = prev4 {
            s += self.cont_own.get(ppt, rel_sq(side, pto), pt, cur_to) / 2;
        }
        if let Some((ppt, pto)) = prev6 {
            s += self.cont_own.get(ppt, rel_sq(side, pto), pt, cur_to) / 4;
        }
        s
    }

    #[inline(always)]
    pub fn capture_score(&self, moving_piece: usize, to: Square, captured_pt: PieceType) -> i32 {
        self.capture[moving_piece][to.index()][captured_pt.index()] as i32
    }

    #[inline]
    pub fn update_quiet(
        &mut self,
        side: Color,
        pt: PieceType,
        mv: Move,
        enemy_threats: u64,
        prev1: Option<(PieceType, Square)>,
        prev2: Option<(PieceType, Square)>,
        prev4: Option<(PieceType, Square)>,
        prev6: Option<(PieceType, Square)>,
        bonus: i32,
    ) {
        let from = mv.from();
        let to = mv.to();
        let ft = ((enemy_threats & from.bit()) != 0) as usize;
        let tt = ((enemy_threats & to.bit()) != 0) as usize;
        gravity_i16(&mut self.main[side.index()][from.index()][to.index()], bonus);
        gravity_i16(&mut self.threat[side.index()][pt.index()][to.index()][ft][tt], bonus);

        let cur_to = rel_sq(side, to);
        if let Some((ppt, pto)) = prev1 {
            self.cont_opp.update(ppt, rel_sq(side.flip(), pto), pt, cur_to, bonus);
        }
        if let Some((ppt, pto)) = prev2 {
            self.cont_own.update(ppt, rel_sq(side, pto), pt, cur_to, bonus);
        }
        if let Some((ppt, pto)) = prev4 {
            self.cont_own.update(ppt, rel_sq(side, pto), pt, cur_to, bonus / 2);
        }
        if let Some((ppt, pto)) = prev6 {
            self.cont_own.update(ppt, rel_sq(side, pto), pt, cur_to, bonus / 4);
        }
    }

    #[inline(always)]
    pub fn update_capture(
        &mut self,
        moving_piece: usize,
        to: Square,
        captured_pt: PieceType,
        bonus: i32,
    ) {
        gravity_i16(
            &mut self.capture[moving_piece][to.index()][captured_pt.index()],
            bonus,
        );
    }

    /// Apply all 6 Correction History tables (`pawn`, 2x `non_pawn`, `minor`, `major`, `cont`).
    #[inline]
    pub fn correct_eval(
        &self,
        pos: &Position,
        raw_eval: i32,
        prev1: Option<(PieceType, Square)>,
    ) -> i32 {
        let us = pos.side.index();
        let pawn_idx = (pos.pawn_key as usize) & CORR_MASK;
        let w_np_idx = (pos.non_pawn_key[0] as usize) & CORR_MASK;
        let b_np_idx = (pos.non_pawn_key[1] as usize) & CORR_MASK;
        let minor_idx = (pos.minor_key as usize) & CORR_MASK;
        let major_idx = (pos.major_key as usize) & CORR_MASK;

        let mut corr = self.pawn_corr[us][pawn_idx] as i32
            + self.non_pawn_corr[us][0][w_np_idx] as i32
            + self.non_pawn_corr[us][1][b_np_idx] as i32
            + self.minor_corr[us][minor_idx] as i32
            + self.major_corr[us][major_idx] as i32;
        if let Some((ppt, pto)) = prev1 {
            corr += self.cont_corr[us][ppt.index()][rel_sq(pos.side.flip(), pto)] as i32;
        }
        (raw_eval + corr / CORR_GRAIN)
            .clamp(-SCORE_MATE_THRESHOLD + 1, SCORE_MATE_THRESHOLD - 1)
    }

    /// Residual-gravity update: ALWAYS pass `corrected_eval` (never raw `static_eval`),
    /// so the exact SGD fixed point is `corrected_eval == best_score`.
    #[inline]
    pub fn update_corr_residual(
        &mut self,
        pos: &Position,
        prev1: Option<(PieceType, Square)>,
        best_score: i32,
        corrected_eval: i32,
        depth: i32,
    ) {
        let err = (best_score - corrected_eval).clamp(-256, 256);
        let w = (depth * depth + 2 * depth + 1).min(128);
        let us = pos.side.index();
        let pawn_idx = (pos.pawn_key as usize) & CORR_MASK;
        let w_np_idx = (pos.non_pawn_key[0] as usize) & CORR_MASK;
        let b_np_idx = (pos.non_pawn_key[1] as usize) & CORR_MASK;
        let minor_idx = (pos.minor_key as usize) & CORR_MASK;
        let major_idx = (pos.major_key as usize) & CORR_MASK;

        corr_gravity(&mut self.pawn_corr[us][pawn_idx], err, w / 2);
        corr_gravity(&mut self.non_pawn_corr[us][0][w_np_idx], err, w / 3);
        corr_gravity(&mut self.non_pawn_corr[us][1][b_np_idx], err, w / 3);
        corr_gravity(&mut self.minor_corr[us][minor_idx], err, w / 3);
        corr_gravity(&mut self.major_corr[us][major_idx], err, w / 3);
        if let Some((ppt, pto)) = prev1 {
            let p_idx = rel_sq(pos.side.flip(), pto);
            corr_gravity(&mut self.cont_corr[us][ppt.index()][p_idx], err, w / 4);
        }
    }
}

#[inline(always)]
pub fn history_bonus(depth: i32) -> i32 {
    (depth * depth * 120 + depth * 64).min(2400)
}

fn box_zeroed<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut T };
    assert!(!ptr.is_null(), "OOM allocating zeroed history table");
    unsafe { Box::from_raw(ptr) }
}

fn zero_box<T>(b: &mut Box<T>) {
    unsafe {
        core::ptr::write_bytes(b.as_mut() as *mut T as *mut u8, 0, core::mem::size_of::<T>());
    }
}
