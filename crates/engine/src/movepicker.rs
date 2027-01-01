//! Staged zero-memset move picker for main alpha-beta and quiescence search
//! (lazy `enemy_threats`, `generate_quiets`, `skip_remaining_quiets`, cached SEE & history score).

use crate::board::Position;
use crate::eval::PIECE_VALUES;
use crate::history::HistoryTables;
use crate::movegen::{generate_legal, generate_noisy, generate_quiets, MoveList};
use crate::types::{Move, PieceType, Square};
use core::mem::MaybeUninit;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Stage {
    TTMove,
    GenNoisy,
    GoodNoisy,
    Killer1,
    Killer2,
    CounterMove,
    GenQuiet,
    Quiet,
    BadNoisy,
    Done,
}

#[derive(Copy, Clone)]
pub struct PrevMoves {
    pub prev1: Option<(PieceType, Square)>,
    pub prev2: Option<(PieceType, Square)>,
    pub prev4: Option<(PieceType, Square)>,
    pub prev6: Option<(PieceType, Square)>,
    pub prev1_piece: usize,
    pub prev1_to: usize,
}

impl PrevMoves {
    pub const NONE: PrevMoves = PrevMoves {
        prev1: None,
        prev2: None,
        prev4: None,
        prev6: None,
        prev1_piece: 12,
        prev1_to: 64,
    };
}

#[derive(Copy, Clone)]
pub struct PickedMove {
    pub mv: Move,
    pub is_noisy: bool,
    /// For noisy moves: `1` = `see_ge(0)` passed, `-1` = `see_ge(0)` failed, `0` = unchecked (TT move).
    pub see_state: i8,
    pub is_priority_quiet: bool,
    /// Precomputed quiet history score (valid for `Stage::Quiet`) or capture history score (for noisy).
    pub score: i32,
}

pub struct MovePicker {
    stage: Stage,
    skip_quiets: bool,
    ply: usize,
    tt_move: Move,
    killer1: Move,
    killer2: Move,
    counter: Move,
    list: MoveList,
    scores: [MaybeUninit<i32>; 256],
    idx: usize,
    bad_noisy: [MaybeUninit<(Move, i32)>; 64],
    bad_len: usize,
    bad_idx: usize,
    enemy_threats: Option<u64>,
    prev: PrevMoves,
}

impl MovePicker {
    #[inline]
    pub fn new(
        pos: &Position,
        hist: &HistoryTables,
        ply: usize,
        tt_move: Move,
        prev: PrevMoves,
    ) -> Self {
        let valid_tt = if !tt_move.is_none() && pos.is_legal_move(tt_move) {
            tt_move
        } else {
            Move::NONE
        };
        let (k1, k2) = if ply < 128 {
            (hist.killers[ply][0], hist.killers[ply][1])
        } else {
            (Move::NONE, Move::NONE)
        };
        let counter = hist.get_counter_move(prev.prev1_piece, prev.prev1_to);
        Self {
            stage: if !valid_tt.is_none() {
                Stage::TTMove
            } else {
                Stage::GenNoisy
            },
            skip_quiets: false,
            ply,
            tt_move: valid_tt,
            killer1: k1,
            killer2: k2,
            counter,
            list: MoveList::new(),
            scores: [MaybeUninit::uninit(); 256],
            idx: 0,
            bad_noisy: [MaybeUninit::uninit(); 64],
            bad_len: 0,
            bad_idx: 0,
            enemy_threats: None,
            prev,
        }
    }

    #[inline(always)]
    pub fn enemy_threats(&mut self, pos: &Position) -> u64 {
        if let Some(t) = self.enemy_threats {
            t
        } else {
            let t = pos.enemy_attack_map(pos.side.flip());
            self.enemy_threats = Some(t);
            t
        }
    }

    #[inline(always)]
    pub fn skip_remaining_quiets(&mut self) {
        self.skip_quiets = true;
        match self.stage {
            Stage::Killer1 | Stage::Killer2 | Stage::CounterMove | Stage::GenQuiet | Stage::Quiet => {
                self.bad_idx = 0;
                self.stage = Stage::BadNoisy;
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn pick_best(&mut self) -> Option<(Move, i32)> {
        let n = self.list.len();
        if self.idx >= n {
            return None;
        }
        let mut best = self.idx;
        let mut best_score = unsafe { self.scores[self.idx].assume_init() };
        for j in (self.idx + 1)..n {
            let sc = unsafe { self.scores[j].assume_init() };
            if sc > best_score {
                best_score = sc;
                best = j;
            }
        }
        if best != self.idx {
            self.list.swap(self.idx, best);
            self.scores.swap(self.idx, best);
        }
        let mv = self.list.get(self.idx);
        self.idx += 1;
        Some((mv, best_score))
    }

    #[inline(always)]
    fn capture_hist(pos: &Position, hist: &HistoryTables, mv: Move) -> i32 {
        let moving = pos.piece_at(mv.from());
        let captured_pt = if mv.is_en_passant() {
            PieceType::Pawn
        } else {
            pos.piece_at(mv.to()).piece_type()
        };
        if captured_pt != PieceType::None && moving.is_some() {
            hist.capture_score(moving.index(), mv.to(), captured_pt)
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn score_noisy(pos: &Position, hist: &HistoryTables, mv: Move) -> i32 {
        let moving = pos.piece_at(mv.from());
        let captured_pt = if mv.is_en_passant() {
            PieceType::Pawn
        } else {
            pos.piece_at(mv.to()).piece_type()
        };
        let vic_val = if captured_pt == PieceType::None {
            0
        } else {
            PIECE_VALUES[captured_pt.index()]
        };
        let promo_bonus = mv
            .promotion_piece()
            .map(|p| PIECE_VALUES[p.index()] * 10)
            .unwrap_or(0);
        let cap_hist = if captured_pt != PieceType::None && moving.is_some() {
            hist.capture_score(moving.index(), mv.to(), captured_pt)
        } else {
            0
        };
        vic_val * 16 + promo_bonus + cap_hist
    }

    pub fn next(&mut self, pos: &Position, hist: &HistoryTables) -> Option<PickedMove> {
        loop {
            match self.stage {
                Stage::TTMove => {
                    self.stage = Stage::GenNoisy;
                    if !self.tt_move.is_none() {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            is_noisy: self.tt_move.is_noisy(),
                            see_state: 0,
                            is_priority_quiet: false,
                            score: 0,
                        });
                    }
                }
                Stage::GenNoisy => {
                    generate_noisy(pos, &mut self.list);
                    self.idx = 0;
                    for i in 0..self.list.len() {
                        let mv = self.list.get(i);
                        self.scores[i].write(Self::score_noisy(pos, hist, mv));
                    }
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    while let Some((mv, _)) = self.pick_best() {
                        if mv == self.tt_move {
                            continue;
                        }
                        let cap_h = Self::capture_hist(pos, hist, mv);
                        if pos.see_ge(mv, 0) {
                            return Some(PickedMove {
                                mv,
                                is_noisy: true,
                                see_state: 1,
                                is_priority_quiet: false,
                                score: cap_h,
                            });
                        } else if self.bad_len < self.bad_noisy.len() {
                            self.bad_noisy[self.bad_len].write((mv, cap_h));
                            self.bad_len += 1;
                        }
                    }
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                    } else {
                        self.stage = Stage::Killer1;
                    }
                }
                Stage::Killer1 => {
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    self.stage = Stage::Killer2;
                    let k = self.killer1;
                    if !k.is_none() && k != self.tt_move && !k.is_noisy() && pos.is_legal_move(k) {
                        return Some(PickedMove {
                            mv: k,
                            is_noisy: false,
                            see_state: 0,
                            is_priority_quiet: true,
                            score: 0,
                        });
                    }
                }
                Stage::Killer2 => {
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    self.stage = Stage::CounterMove;
                    let k = self.killer2;
                    if !k.is_none()
                        && k != self.tt_move
                        && k != self.killer1
                        && !k.is_noisy()
                        && pos.is_legal_move(k)
                    {
                        return Some(PickedMove {
                            mv: k,
                            is_noisy: false,
                            see_state: 0,
                            is_priority_quiet: true,
                            score: 0,
                        });
                    }
                }
                Stage::CounterMove => {
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    self.stage = Stage::GenQuiet;
                    let c = self.counter;
                    if !c.is_none()
                        && c != self.tt_move
                        && c != self.killer1
                        && c != self.killer2
                        && !c.is_noisy()
                        && pos.is_legal_move(c)
                    {
                        return Some(PickedMove {
                            mv: c,
                            is_noisy: false,
                            see_state: 0,
                            is_priority_quiet: true,
                            score: 0,
                        });
                    }
                }
                Stage::GenQuiet => {
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    let threats = self.enemy_threats(pos);
                    generate_quiets(pos, &mut self.list);
                    self.idx = 0;
                    let side = pos.side;
                    for i in 0..self.list.len() {
                        let mv = self.list.get(i);
                        if mv == self.tt_move
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.counter
                        {
                            self.scores[i].write(i32::MIN);
                            continue;
                        }
                        let pt = pos.piece_at(mv.from()).piece_type();
                        let s = hist.main_and_threat_score(side, pt, mv, threats)
                            + hist.low_ply_score(self.ply, mv)
                            + hist.cont_score(
                                side,
                                pt,
                                mv.to(),
                                self.prev.prev1,
                                self.prev.prev2,
                                self.prev.prev4,
                                self.prev.prev6,
                            );
                        self.scores[i].write(s);
                    }
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet => {
                    if self.skip_quiets {
                        self.bad_idx = 0;
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    while let Some((mv, score)) = self.pick_best() {
                        if mv == self.tt_move
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.counter
                        {
                            continue;
                        }
                        return Some(PickedMove {
                            mv,
                            is_noisy: false,
                            see_state: 0,
                            is_priority_quiet: false,
                            score,
                        });
                    }
                    self.bad_idx = 0;
                    self.stage = Stage::BadNoisy;
                }
                Stage::BadNoisy => {
                    if self.bad_idx < self.bad_len {
                        let (mv, cap_h) = unsafe { self.bad_noisy[self.bad_idx].assume_init() };
                        self.bad_idx += 1;
                        return Some(PickedMove {
                            mv,
                            is_noisy: true,
                            see_state: -1,
                            is_priority_quiet: false,
                            score: cap_h,
                        });
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }
}

/// Quiescence move picker (noisy only, or all evasions when in check; NO TT lookups, zero memset).
pub struct QMovePicker {
    list: MoveList,
    scores: [MaybeUninit<i32>; 256],
    idx: usize,
    in_check: bool,
}

impl QMovePicker {
    #[inline]
    pub fn new(pos: &Position, hist: &HistoryTables, in_check: bool) -> Self {
        let mut list = MoveList::new();
        if in_check {
            generate_legal(pos, &mut list);
        } else {
            generate_noisy(pos, &mut list);
        }
        let mut scores = [MaybeUninit::uninit(); 256];
        for i in 0..list.len() {
            let mv = list.get(i);
            let s = if mv.is_noisy() {
                100_000 + MovePicker::score_noisy(pos, hist, mv)
            } else {
                let pt = pos.piece_at(mv.from()).piece_type();
                hist.main_and_threat_score(pos.side, pt, mv, 0)
            };
            scores[i].write(s);
        }
        Self {
            list,
            scores,
            idx: 0,
            in_check,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    #[inline]
    pub fn next(&mut self, pos: &Position) -> Option<Move> {
        let n = self.list.len();
        while self.idx < n {
            let mut best = self.idx;
            let mut best_score = unsafe { self.scores[self.idx].assume_init() };
            for j in (self.idx + 1)..n {
                let sc = unsafe { self.scores[j].assume_init() };
                if sc > best_score {
                    best_score = sc;
                    best = j;
                }
            }
            if best != self.idx {
                self.list.swap(self.idx, best);
                self.scores.swap(self.idx, best);
            }
            let mv = self.list.get(self.idx);
            self.idx += 1;
            if !self.in_check && !pos.see_ge(mv, 0) {
                continue;
            }
            return Some(mv);
        }
        None
    }
}
