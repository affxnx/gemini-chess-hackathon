//! Zero-allocation strictly legal move generator and Perft verification helpers.

use crate::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, line, pawn_attacks, rook_attacks,
};
use crate::board::Position;
use crate::types::{
    more_than_one, pop_lsb, CastlingRights, Color, Move, PieceType, Square, NOT_FILE_A, NOT_FILE_H,
    RANK_2, RANK_7,
};
use core::mem::MaybeUninit;

const MODE_ALL: u8 = 0;
const MODE_NOISY: u8 = 1;
const MODE_QUIET: u8 = 2;

/// Fixed-capacity stack-allocated move list (zero heap allocations, zero memset on init).
pub struct MoveList {
    moves: [MaybeUninit<Move>; 256],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [MaybeUninit::uninit(); 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len].write(mv);
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        unsafe { core::slice::from_raw_parts(self.moves.as_ptr() as *const Move, self.len) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        unsafe { core::slice::from_raw_parts_mut(self.moves.as_mut_ptr() as *mut Move, self.len) }
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Move {
        debug_assert!(idx < self.len);
        unsafe { self.moves[idx].assume_init() }
    }

    #[inline(always)]
    pub fn swap(&mut self, a: usize, b: usize) {
        debug_assert!(a < self.len && b < self.len);
        self.moves.swap(a, b);
    }
}

/// Exact en passant legality check handling horizontal/diagonal 2-pawn removal discoveries.
#[inline(always)]
fn is_ep_legal(pos: &Position, ksq: Square, from: Square, to: Square) -> bool {
    let us = pos.side;
    let them = us.flip();
    let cap_sq = if us == Color::White {
        Square(to.0 - 8)
    } else {
        Square(to.0 + 8)
    };
    let occ = (pos.occupancy() ^ from.bit() ^ cap_sq.bit()) | to.bit();
    let them_bb = pos.color_bb[them.index()];
    let ortho = (pos.piece_bb[PieceType::Rook.index()] | pos.piece_bb[PieceType::Queen.index()])
        & them_bb;
    if (rook_attacks(ksq, occ) & ortho) != 0 {
        return false;
    }
    let diag = (pos.piece_bb[PieceType::Bishop.index()] | pos.piece_bb[PieceType::Queen.index()])
        & them_bb;
    if (bishop_attacks(ksq, occ) & diag) != 0 {
        return false;
    }
    true
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, is_capture: bool) {
    if is_capture {
        list.push(Move::new(from, to, Move::FLAG_CAP_PROMO_Q));
        list.push(Move::new(from, to, Move::FLAG_CAP_PROMO_R));
        list.push(Move::new(from, to, Move::FLAG_CAP_PROMO_B));
        list.push(Move::new(from, to, Move::FLAG_CAP_PROMO_N));
    } else {
        list.push(Move::new(from, to, Move::FLAG_PROMO_Q));
        list.push(Move::new(from, to, Move::FLAG_PROMO_R));
        list.push(Move::new(from, to, Move::FLAG_PROMO_B));
        list.push(Move::new(from, to, Move::FLAG_PROMO_N));
    }
}

/// Generate all strictly legal moves into `list`.
#[inline]
pub fn generate_legal(pos: &Position, list: &mut MoveList) {
    generate_impl::<MODE_ALL>(pos, list);
}

/// Generate all strictly legal noisy moves (captures, en passant, promotions).
#[inline]
pub fn generate_noisy(pos: &Position, list: &mut MoveList) {
    generate_impl::<MODE_NOISY>(pos, list);
}

/// Generate all strictly legal quiet moves (non-captures, non-promotions, including castling).
#[inline]
pub fn generate_quiets(pos: &Position, list: &mut MoveList) {
    generate_impl::<MODE_QUIET>(pos, list);
}

/// Early-exit test: does the side to move have at least one strictly legal move?
///
/// Semantically identical to `!generate_legal(pos, ..).is_empty()` but returns true as soon
/// as the first legal move is found, with no move list built. Used by quiescence search to
/// tell a horizon stalemate (score 0) from an ordinary quiet position (stand-pat eval).
#[inline]
pub fn has_any_legal(pos: &Position) -> bool {
    let us = pos.side;
    let them = us.flip();
    let occ = pos.occupancy();
    let us_bb = pos.color_bb[us.index()];
    let them_bb = pos.color_bb[them.index()];
    let empty = !occ;
    let ksq = pos.king_square(us);
    let occ_no_king = occ ^ ksq.bit();

    // 1. King moves.
    let mut k_moves = king_attacks(ksq) & !us_bb;
    while k_moves != 0 {
        let to = pop_lsb(&mut k_moves);
        if !pos.is_square_attacked(to, them, occ_no_king) {
            return true;
        }
    }

    // Double check: only king moves are legal.
    if more_than_one(pos.checkers) {
        return false;
    }

    let (target_mask, in_single_check, checker_sq) = if pos.checkers != 0 {
        let csq = Square(pos.checkers.trailing_zeros() as u8);
        (between(ksq, csq) | csq.bit(), true, csq)
    } else {
        (!0u64, false, Square(0))
    };
    let move_targets = target_mask & !us_bb;
    let pinned = pos.pinned;

    // 2. Pawns (pushes, double pushes, captures, promotions).
    let pawns = pos.pieces(us, PieceType::Pawn);
    let double_start_mask = if us == Color::White { RANK_2 } else { RANK_7 };
    let mut pawn_bb = pawns;
    while pawn_bb != 0 {
        let from = pop_lsb(&mut pawn_bb);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        let push_sq = if us == Color::White {
            Square(from.0 + 8)
        } else {
            Square(from.0 - 8)
        };
        let push_bit = push_sq.bit();
        if (empty & push_bit) != 0 {
            if (push_bit & target_mask & pin_mask) != 0 {
                return true;
            }
            if (from.bit() & double_start_mask) != 0 {
                let d_bit = if us == Color::White {
                    Square(from.0 + 16).bit()
                } else {
                    Square(from.0 - 16).bit()
                };
                if (empty & d_bit) != 0 && (d_bit & target_mask & pin_mask) != 0 {
                    return true;
                }
            }
        }
        if (pawn_attacks(us, from) & them_bb & target_mask & pin_mask) != 0 {
            return true;
        }
    }

    // En passant.
    if let Some(ep_sq) = pos.ep_sq {
        let ep_cap_sq = if us == Color::White {
            Square(ep_sq.0 - 8)
        } else {
            Square(ep_sq.0 + 8)
        };
        let ep_allowed_in_check = !in_single_check
            || checker_sq == ep_cap_sq
            || (between(ksq, checker_sq) & ep_sq.bit()) != 0;
        if ep_allowed_in_check {
            let mut ep_from_bb = pawn_attacks(them, ep_sq) & pawns;
            let file_mask = match ep_sq.file() {
                0 => NOT_FILE_H,
                7 => NOT_FILE_A,
                _ => !0u64,
            };
            ep_from_bb &= file_mask;
            while ep_from_bb != 0 {
                let from = pop_lsb(&mut ep_from_bb);
                if is_ep_legal(pos, ksq, from, ep_sq) {
                    return true;
                }
            }
        }
    }

    // 3. Knights (pinned knights can never move).
    let mut knights = pos.pieces(us, PieceType::Knight) & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        if (knight_attacks(from) & move_targets) != 0 {
            return true;
        }
    }

    // 4. Bishops + Queens (diagonal).
    let mut diag = (pos.pieces(us, PieceType::Bishop) | pos.pieces(us, PieceType::Queen)) & us_bb;
    while diag != 0 {
        let from = pop_lsb(&mut diag);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        if (bishop_attacks(from, occ) & move_targets & pin_mask) != 0 {
            return true;
        }
    }

    // 5. Rooks + Queens (orthogonal).
    let mut ortho = (pos.pieces(us, PieceType::Rook) | pos.pieces(us, PieceType::Queen)) & us_bb;
    while ortho != 0 {
        let from = pop_lsb(&mut ortho);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        if (rook_attacks(from, occ) & move_targets & pin_mask) != 0 {
            return true;
        }
    }

    // 6. Castling.
    if !in_single_check {
        if us == Color::White {
            if pos.castling.has(CastlingRights::WK)
                && (occ & 0x60) == 0
                && !pos.is_square_attacked(Square(5), them, occ)
                && !pos.is_square_attacked(Square(6), them, occ)
            {
                return true;
            }
            if pos.castling.has(CastlingRights::WQ)
                && (occ & 0x0E) == 0
                && !pos.is_square_attacked(Square(3), them, occ)
                && !pos.is_square_attacked(Square(2), them, occ)
            {
                return true;
            }
        } else {
            if pos.castling.has(CastlingRights::BK)
                && (occ & (0x60u64 << 56)) == 0
                && !pos.is_square_attacked(Square(61), them, occ)
                && !pos.is_square_attacked(Square(62), them, occ)
            {
                return true;
            }
            if pos.castling.has(CastlingRights::BQ)
                && (occ & (0x0Eu64 << 56)) == 0
                && !pos.is_square_attacked(Square(59), them, occ)
                && !pos.is_square_attacked(Square(58), them, occ)
            {
                return true;
            }
        }
    }

    false
}

#[inline]
fn generate_impl<const MODE: u8>(pos: &Position, list: &mut MoveList) {
    list.clear();
    let us = pos.side;
    let them = us.flip();
    let occ = pos.occupancy();
    let us_bb = pos.color_bb[us.index()];
    let them_bb = pos.color_bb[them.index()];
    let empty = !occ;
    let ksq = pos.king_square(us);
    let occ_no_king = occ ^ ksq.bit();

    // 1. King moves.
    let mut k_moves = match MODE {
        MODE_NOISY => king_attacks(ksq) & them_bb,
        MODE_QUIET => king_attacks(ksq) & empty,
        _ => king_attacks(ksq) & !us_bb,
    };
    while k_moves != 0 {
        let to = pop_lsb(&mut k_moves);
        if !pos.is_square_attacked(to, them, occ_no_king) {
            let flag = if MODE != MODE_QUIET && (them_bb & to.bit()) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(ksq, to, flag));
        }
    }

    // Double check: only king moves are legal.
    if more_than_one(pos.checkers) {
        return;
    }

    let (target_mask, in_single_check, checker_sq) = if pos.checkers != 0 {
        let csq = Square(pos.checkers.trailing_zeros() as u8);
        (between(ksq, csq) | csq.bit(), true, csq)
    } else {
        (!0u64, false, Square(0))
    };

    let move_targets = match MODE {
        MODE_NOISY => target_mask & them_bb,
        MODE_QUIET => target_mask & empty,
        _ => target_mask & !us_bb,
    };

    let pinned = pos.pinned;

    // 2. Pawns.
    let pawns = pos.pieces(us, PieceType::Pawn);
    let promo_rank_mask = if us == Color::White { RANK_7 } else { RANK_2 };
    let double_start_mask = if us == Color::White { RANK_2 } else { RANK_7 };

    let mut pawn_bb = pawns;
    while pawn_bb != 0 {
        let from = pop_lsb(&mut pawn_bb);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        let is_promo = (from.bit() & promo_rank_mask) != 0;

        let push_sq = if us == Color::White {
            Square(from.0 + 8)
        } else {
            Square(from.0 - 8)
        };
        let push_bit = push_sq.bit();
        if (empty & push_bit) != 0 {
            let emit_push = match MODE {
                MODE_NOISY => is_promo,
                MODE_QUIET => !is_promo,
                _ => true,
            };
            if emit_push && (push_bit & target_mask & pin_mask) != 0 {
                if is_promo {
                    push_promotions(list, from, push_sq, false);
                } else {
                    list.push(Move::new(from, push_sq, Move::FLAG_QUIET));
                }
            }
            if MODE != MODE_NOISY && (from.bit() & double_start_mask) != 0 {
                let d_sq = if us == Color::White {
                    Square(from.0 + 16)
                } else {
                    Square(from.0 - 16)
                };
                let d_bit = d_sq.bit();
                if (empty & d_bit) != 0 && (d_bit & target_mask & pin_mask) != 0 {
                    list.push(Move::new(from, d_sq, Move::FLAG_DOUBLE_PUSH));
                }
            }
        }

        if MODE != MODE_QUIET {
            let mut caps = pawn_attacks(us, from) & them_bb & target_mask & pin_mask;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                if is_promo {
                    push_promotions(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, Move::FLAG_CAPTURE));
                }
            }
        }
    }

    // En passant captures.
    if MODE != MODE_QUIET {
        if let Some(ep_sq) = pos.ep_sq {
            let ep_cap_sq = if us == Color::White {
                Square(ep_sq.0 - 8)
            } else {
                Square(ep_sq.0 + 8)
            };
            let ep_allowed_in_check = !in_single_check
                || checker_sq == ep_cap_sq
                || (between(ksq, checker_sq) & ep_sq.bit()) != 0;
            if ep_allowed_in_check {
                let mut ep_from_bb = pawn_attacks(them, ep_sq) & pawns;
                let file_mask = match ep_sq.file() {
                    0 => NOT_FILE_H,
                    7 => NOT_FILE_A,
                    _ => !0u64,
                };
                ep_from_bb &= file_mask;
                while ep_from_bb != 0 {
                    let from = pop_lsb(&mut ep_from_bb);
                    if is_ep_legal(pos, ksq, from, ep_sq) {
                        list.push(Move::new(from, ep_sq, Move::FLAG_EN_PASSANT));
                    }
                }
            }
        }
    }

    // 3. Knights (pinned knights can never move).
    let mut knights = pos.pieces(us, PieceType::Knight) & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut targets = knight_attacks(from) & move_targets;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            let flag = if MODE != MODE_QUIET && (them_bb & to.bit()) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 4. Bishops + Queens (diagonal).
    let mut diag = (pos.pieces(us, PieceType::Bishop) | pos.pieces(us, PieceType::Queen)) & us_bb;
    while diag != 0 {
        let from = pop_lsb(&mut diag);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        let mut targets = bishop_attacks(from, occ) & move_targets & pin_mask;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            let flag = if MODE != MODE_QUIET && (them_bb & to.bit()) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 5. Rooks + Queens (orthogonal).
    let mut ortho = (pos.pieces(us, PieceType::Rook) | pos.pieces(us, PieceType::Queen)) & us_bb;
    while ortho != 0 {
        let from = pop_lsb(&mut ortho);
        let pin_mask = if (pinned & from.bit()) != 0 {
            line(ksq, from)
        } else {
            !0u64
        };
        let mut targets = rook_attacks(from, occ) & move_targets & pin_mask;
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            let flag = if MODE != MODE_QUIET && (them_bb & to.bit()) != 0 {
                Move::FLAG_CAPTURE
            } else {
                Move::FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 6. Castling.
    if MODE != MODE_NOISY && !in_single_check {
        if us == Color::White {
            if pos.castling.has(CastlingRights::WK)
                && (occ & 0x60) == 0
                && !pos.is_square_attacked(Square(5), them, occ)
                && !pos.is_square_attacked(Square(6), them, occ)
            {
                list.push(Move::new(Square::E1, Square(6), Move::FLAG_KING_CASTLE));
            }
            if pos.castling.has(CastlingRights::WQ)
                && (occ & 0x0E) == 0
                && !pos.is_square_attacked(Square(3), them, occ)
                && !pos.is_square_attacked(Square(2), them, occ)
            {
                list.push(Move::new(Square::E1, Square(2), Move::FLAG_QUEEN_CASTLE));
            }
        } else {
            if pos.castling.has(CastlingRights::BK)
                && (occ & (0x60u64 << 56)) == 0
                && !pos.is_square_attacked(Square(61), them, occ)
                && !pos.is_square_attacked(Square(62), them, occ)
            {
                list.push(Move::new(Square::E8, Square(62), Move::FLAG_KING_CASTLE));
            }
            if pos.castling.has(CastlingRights::BQ)
                && (occ & (0x0Eu64 << 56)) == 0
                && !pos.is_square_attacked(Square(59), them, occ)
                && !pos.is_square_attacked(Square(58), them, occ)
            {
                list.push(Move::new(Square::E8, Square(58), Move::FLAG_QUEEN_CASTLE));
            }
        }
    }
}

/// Fast Perft with bulk counting at `depth == 1`.
pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if depth == 1 {
        return list.len() as u64;
    }
    let mut nodes = 0u64;
    for i in 0..list.len() {
        let mv = list.get(i);
        pos.make_move(mv);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(mv);
    }
    nodes
}

/// Perft divide returning per-root-move node counts.
pub fn divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let mut out = Vec::with_capacity(list.len());
    for i in 0..list.len() {
        let mv = list.get(i);
        pos.make_move(mv);
        let n = if depth <= 1 { 1 } else { perft(pos, depth - 1) };
        pos.unmake_move(mv);
        out.push((mv, n));
    }
    out
}

/// Full invariant-checking Perft (no bulk counting) verifying incremental state on every node.
pub fn perft_verify_invariants(pos: &mut Position, depth: u32) -> Result<u64, String> {
    pos.verify_invariants()?;
    if depth == 0 {
        return Ok(1);
    }
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    let mut nodes = 0u64;
    let hash_before = pos.hash;
    let fen_before = if depth <= 2 { String::new() } else { pos.to_fen() };
    for i in 0..list.len() {
        let mv = list.get(i);
        pos.make_move(mv);
        nodes += perft_verify_invariants(pos, depth - 1)?;
        pos.unmake_move(mv);
        if pos.hash != hash_before {
            return Err(format!("hash not restored after unmake {mv} in {fen_before}"));
        }
    }
    Ok(nodes)
}
