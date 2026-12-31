//! Minimal clean bootstrap evaluation (Phase 1 only).
//! Replaced in Phase 3 by AVX2 / WASM SIMD128 Dual-Net SCReLU Pairwise NNUE.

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

const KING_PST: [i32; 64] = [
    20, 30, 10,  0,  0, 10, 30, 20,
    20, 20,  0,  0,  0,  0, 20, 20,
   -10,-20,-20,-20,-20,-20,-20,-10,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
];

#[inline(always)]
fn pst_score(pt: PieceType, sq_idx: usize) -> i32 {
    match pt {
        PieceType::Pawn => PAWN_PST[sq_idx],
        PieceType::Knight => KNIGHT_PST[sq_idx],
        PieceType::Bishop => BISHOP_PST[sq_idx],
        PieceType::Rook => ROOK_PST[sq_idx],
        PieceType::Queen => QUEEN_PST[sq_idx],
        PieceType::King => KING_PST[sq_idx],
        PieceType::None => 0,
    }
}

/// Fast side-to-move relative bootstrap evaluation in centipawns.
pub fn evaluate(pos: &Position) -> i32 {
    let mut score = 0i32;
    for pt in PieceType::ALL {
        let val = PIECE_VALUES[pt.index()];
        let mut w = pos.pieces(Color::White, pt);
        while w != 0 {
            let sq = pop_lsb(&mut w);
            score += val + pst_score(pt, sq.index());
        }
        let mut b = pos.pieces(Color::Black, pt);
        while b != 0 {
            let sq = pop_lsb(&mut b);
            score -= val + pst_score(pt, sq.flip_rank().index());
        }
    }
    if pos.side == Color::White {
        score + 10
    } else {
        -score + 10
    }
}
