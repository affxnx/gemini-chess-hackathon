//! Staged move picker for main alpha-beta and quiescence search (strictly NO TT in qsearch).

use crate::board::Position;
use crate::eval::PIECE_VALUES;
use crate::history::HistoryTables;
use crate::movegen::{generate_legal, generate_noisy, MoveList};
use crate::types::{Move, PieceType, Square};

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

pub struct MovePicker {
    stage: Stage,
    tt_move: Move,
    killer1: Move,
    killer2: Move,
    counter: Move,
    list: MoveList,
    scores: [i32; 256],
    idx: usize,
    bad_noisy: [Move; 64],
    bad_len: usize,
    bad_idx: usize,
    enemy_threats: u64,
    prev: PrevMoves,
}

impl MovePicker {
    pub fn new(
        pos: &Position,
        hist: &HistoryTables,
        ply: usize,
        tt_move: Move,
        enemy_threats: u64,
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
            tt_move: valid_tt,
            killer1: k1,
            killer2: k2,
            counter,
            list: MoveList::new(),
            scores: [0; 256],
            idx: 0,
            bad_noisy: [Move::NONE; 64],
            bad_len: 0,
            bad_idx: 0,
            enemy_threats,
            prev,
        }
    }

    #[inline(always)]
    fn pick_best(&mut self) -> Option<Move> {
        let n = self.list.len();
        if self.idx >= n {
            return None;
        }
        let mut best = self.idx;
        let mut best_score = self.scores[self.idx];
        for j in (self.idx + 1)..n {
            if self.scores[j] > best_score {
                best_score = self.scores[j];
                best = j;
            }
        }
        if best != self.idx {
            self.list.swap(self.idx, best);
            self.scores.swap(self.idx, best);
        }
        let mv = self.list.get(self.idx);
        self.idx += 1;
        Some(mv)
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

    pub fn next(&mut self, pos: &Position, hist: &HistoryTables) -> Option<(Move, bool)> {
        loop {
            match self.stage {
                Stage::TTMove => {
                    self.stage = Stage::GenNoisy;
                    if !self.tt_move.is_none() {
                        return Some((self.tt_move, self.tt_move.is_noisy()));
                    }
                }
                Stage::GenNoisy => {
                    generate_noisy(pos, &mut self.list);
                    self.idx = 0;
                    for i in 0..self.list.len() {
                        let mv = self.list.get(i);
                        self.scores[i] = Self::score_noisy(pos, hist, mv);
                    }
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    while let Some(mv) = self.pick_best() {
                        if mv == self.tt_move {
                            continue;
                        }
                        if pos.see_ge(mv, 0) {
                            return Some((mv, true));
                        } else if self.bad_len < self.bad_noisy.len() {
                            self.bad_noisy[self.bad_len] = mv;
                            self.bad_len += 1;
                        }
                    }
                    self.stage = Stage::Killer1;
                }
                Stage::Killer1 => {
                    self.stage = Stage::Killer2;
                    let k = self.killer1;
                    if !k.is_none()
                        && k != self.tt_move
                        && !k.is_noisy()
                        && pos.is_legal_move(k)
                    {
                        return Some((k, false));
                    }
                }
                Stage::Killer2 => {
                    self.stage = Stage::CounterMove;
                    let k = self.killer2;
                    if !k.is_none()
                        && k != self.tt_move
                        && k != self.killer1
                        && !k.is_noisy()
                        && pos.is_legal_move(k)
                    {
                        return Some((k, false));
                    }
                }
                Stage::CounterMove => {
                    self.stage = Stage::GenQuiet;
                    let c = self.counter;
                    if !c.is_none()
                        && c != self.tt_move
                        && c != self.killer1
                        && c != self.killer2
                        && !c.is_noisy()
                        && pos.is_legal_move(c)
                    {
                        return Some((c, false));
                    }
                }
                Stage::GenQuiet => {
                    generate_legal(pos, &mut self.list);
                    self.idx = 0;
                    let side = pos.side;
                    for i in 0..self.list.len() {
                        let mv = self.list.get(i);
                        if mv.is_noisy()
                            || mv == self.tt_move
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.counter
                        {
                            self.scores[i] = i32::MIN;
                            continue;
                        }
                        let pt = pos.piece_at(mv.from()).piece_type();
                        let s = hist.main_and_threat_score(side, pt, mv, self.enemy_threats)
                            + hist.cont_score(
                                side,
                                pt,
                                mv.to(),
                                self.prev.prev1,
                                self.prev.prev2,
                                self.prev.prev4,
                                self.prev.prev6,
                            );
                        self.scores[i] = s;
                    }
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet => {
                    while let Some(mv) = self.pick_best() {
                        if mv.is_noisy()
                            || mv == self.tt_move
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.counter
                        {
                            continue;
                        }
                        return Some((mv, false));
                    }
                    self.bad_idx = 0;
                    self.stage = Stage::BadNoisy;
                }
                Stage::BadNoisy => {
                    if self.bad_idx < self.bad_len {
                        let mv = self.bad_noisy[self.bad_idx];
                        self.bad_idx += 1;
                        return Some((mv, true));
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }

    /// Returns true if `mv` is one of the priority quiet moves (killer1, killer2, counter).
    #[inline(always)]
    pub fn is_priority_quiet(&self, mv: Move) -> bool {
        mv == self.killer1 || mv == self.killer2 || mv == self.counter
    }
}

/// Quiescence move picker (noisy only, or all evasions when in check; NO TT lookups).
pub struct QMovePicker {
    list: MoveList,
    scores: [i32; 256],
    idx: usize,
    in_check: bool,
}

impl QMovePicker {
    pub fn new(pos: &Position, hist: &HistoryTables, in_check: bool) -> Self {
        let mut list = MoveList::new();
        if in_check {
            generate_legal(pos, &mut list);
        } else {
            generate_noisy(pos, &mut list);
        }
        let mut scores = [0i32; 256];
        for i in 0..list.len() {
            let mv = list.get(i);
            scores[i] = if mv.is_noisy() {
                100_000 + MovePicker::score_noisy(pos, hist, mv)
            } else {
                0
            };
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
            let mut best_score = self.scores[self.idx];
            for j in (self.idx + 1)..n {
                if self.scores[j] > best_score {
                    best_score = self.scores[j];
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
