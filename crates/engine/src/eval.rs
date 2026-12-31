//! Minimal clean bootstrap evaluation (Phase 1–2 only; replaced by Dual-Net NNUE in Phase 3).
//! Adds only a tiny phase-interpolated endgame king centralization table to avoid untuned HCE bloat.

use crate::board::Position;
use crate::types::{pop_lsb, Color, PieceType};

pub const PIECE_VALUES: [i32; 6] = [100, 320, 335, 500, 950, 0];

// Compact center-bias PSTs (indexed from White's perspective: rank 0 = 1st rank).
const PAWN_PST: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
];

const KNIGHT_PST: [i32; 64] = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
];

const BISHOP_PST: [i32; 64] = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
];

const ROOK_PST: [i32; 64] = [
     0,  0,  5, 10, 10,  5,  0,  0,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     5, 10, 10, 10, 10, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];

const QUEEN_PST: [i32; 64] = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -10,  5,  5,  5,  5,  5,  0,-10,
     0,  0,  5,  5,  5,  5,  0, -5,
    -5,  0,  5,  5,  5,  5,  0, -5,
   -10,  0,  5,  5,  5,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
];

const KING_MG_PST: [i32; 64] = [
    20, 30, 10,  0,  0, 10, 30, 20,
    20, 20,  0,  0,  0,  0, 20, 20,
   -10,-20,-20,-20,-20,-20,-20,-10,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
];

const KING_EG_PST: [i32; 64] = [
   -50,-30,-30,-30,-30,-30,-30,-50,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -50,-40,-30,-20,-20,-30,-40,-50,
];

#[inline(always)]
fn pst_score(pt: PieceType, sq_idx: usize) -> i32 {
    match pt {
        PieceType::Pawn => PAWN_PST[sq_idx],
        PieceType::Knight => KNIGHT_PST[sq_idx],
        PieceType::Bishop => BISHOP_PST[sq_idx],
        PieceType::Rook => ROOK_PST[sq_idx],
        PieceType::Queen => QUEEN_PST[sq_idx],
        PieceType::King | PieceType::None => 0,
    }
}

/// Fast side-to-move relative bootstrap evaluation in centipawns.
pub fn evaluate(pos: &Position) -> i32 {
    let mut score = 0i32;
    let mut phase = 0i32;
    const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];

    for pt in [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ] {
        let val = PIECE_VALUES[pt.index()];
        let pw = PHASE_WEIGHT[pt.index()];
        let mut w = pos.pieces(Color::White, pt);
        while w != 0 {
            let sq = pop_lsb(&mut w);
            score += val + pst_score(pt, sq.index());
            phase += pw;
        }
        let mut b = pos.pieces(Color::Black, pt);
        while b != 0 {
            let sq = pop_lsb(&mut b);
            score -= val + pst_score(pt, sq.flip_rank().index());
            phase += pw;
        }
    }

    let mg_phase = phase.min(24);
    let eg_phase = 24 - mg_phase;
    let wk = pos.king_square(Color::White).index();
    let bk = pos.king_square(Color::Black).flip_rank().index();
    let k_mg = KING_MG_PST[wk] - KING_MG_PST[bk];
    let k_eg = KING_EG_PST[wk] - KING_EG_PST[bk];
    score += (k_mg * mg_phase + k_eg * eg_phase) / 24;

    if pos.side == Color::White {
        score + 10
    } else {
        -score + 10
    }
}
