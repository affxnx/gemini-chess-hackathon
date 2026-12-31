//! Chess position state with incremental bitboards, mailbox, Zobrist hash, pawn key,
//! check/pin masks, in-place make/unmake, null moves, and exact draw/repetition detection.

use crate::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
};
use crate::movegen::{generate_legal, MoveList};
use crate::types::{
    more_than_one, pop_lsb, popcnt, CastlingRights, Color, Move, Piece, PieceType, Square,
};
use crate::zobrist::{CASTLING_KEYS, EP_FILE_KEYS, PIECE_KEYS, SIDE_KEY};

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Copy, Clone, Debug)]
pub struct UndoState {
    captured: Piece,
    castling: CastlingRights,
    ep_sq: Option<Square>,
    halfmove_clock: u16,
    hash: u64,
    pawn_key: u64,
    checkers: u64,
    pinned: u64,
}

#[derive(Clone)]
pub struct Position {
    pub piece_bb: [u64; 6],
    pub color_bb: [u64; 2],
    pub mailbox: [Piece; 64],
    pub side: Color,
    pub castling: CastlingRights,
    pub ep_sq: Option<Square>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub pawn_key: u64,
    pub checkers: u64,
    pub pinned: u64,
    pub history: Vec<UndoState>,
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    pub fn empty() -> Self {
        Self {
            piece_bb: [0; 6],
            color_bb: [0; 2],
            mailbox: [Piece::NONE; 64],
            side: Color::White,
            castling: CastlingRights::empty(),
            ep_sq: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            pawn_key: 0,
            checkers: 0,
            pinned: 0,
            history: Vec::with_capacity(1024),
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("valid startpos FEN")
    }

    #[inline(always)]
    pub fn occupancy(&self) -> u64 {
        self.color_bb[0] | self.color_bb[1]
    }

    #[inline(always)]
    pub fn pieces(&self, color: Color, pt: PieceType) -> u64 {
        self.piece_bb[pt.index()] & self.color_bb[color.index()]
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: Square) -> Piece {
        self.mailbox[sq.index()]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        let bb = self.pieces(color, PieceType::King);
        debug_assert!(bb != 0, "missing king for {color:?}");
        Square(bb.trailing_zeros() as u8)
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    #[inline(always)]
    pub fn put_piece(&mut self, sq: Square, piece: Piece) {
        debug_assert!(self.mailbox[sq.index()].is_none());
        let bit = sq.bit();
        self.piece_bb[piece.piece_type().index()] |= bit;
        self.color_bb[piece.color().index()] |= bit;
        self.mailbox[sq.index()] = piece;
        self.hash ^= PIECE_KEYS[piece.index()][sq.index()];
        if piece.piece_type() == PieceType::Pawn {
            self.pawn_key ^= PIECE_KEYS[piece.index()][sq.index()];
        }
    }

    #[inline(always)]
    pub fn remove_piece(&mut self, sq: Square) -> Piece {
        let piece = self.mailbox[sq.index()];
        debug_assert!(piece.is_some());
        let bit = sq.bit();
        self.piece_bb[piece.piece_type().index()] ^= bit;
        self.color_bb[piece.color().index()] ^= bit;
        self.mailbox[sq.index()] = Piece::NONE;
        self.hash ^= PIECE_KEYS[piece.index()][sq.index()];
        if piece.piece_type() == PieceType::Pawn {
            self.pawn_key ^= PIECE_KEYS[piece.index()][sq.index()];
        }
        piece
    }

    #[inline(always)]
    pub fn move_piece(&mut self, from: Square, to: Square) {
        let piece = self.mailbox[from.index()];
        debug_assert!(piece.is_some());
        debug_assert!(self.mailbox[to.index()].is_none());
        let mask = from.bit() | to.bit();
        self.piece_bb[piece.piece_type().index()] ^= mask;
        self.color_bb[piece.color().index()] ^= mask;
        self.mailbox[from.index()] = Piece::NONE;
        self.mailbox[to.index()] = piece;
        let idx = piece.index();
        self.hash ^= PIECE_KEYS[idx][from.index()] ^ PIECE_KEYS[idx][to.index()];
        if piece.piece_type() == PieceType::Pawn {
            self.pawn_key ^= PIECE_KEYS[idx][from.index()] ^ PIECE_KEYS[idx][to.index()];
        }
    }

    /// Raw set of pieces of `by` attacking `sq` under occupancy `occ`.
    #[inline(always)]
    pub fn attackers_to_by(&self, sq: Square, by: Color, occ: u64) -> u64 {
        let them_bb = self.color_bb[by.index()];
        let opp_pawns = pawn_attacks(by.flip(), sq) & self.piece_bb[PieceType::Pawn.index()];
        let knights = knight_attacks(sq) & self.piece_bb[PieceType::Knight.index()];
        let kings = king_attacks(sq) & self.piece_bb[PieceType::King.index()];
        let diag_sliders =
            self.piece_bb[PieceType::Bishop.index()] | self.piece_bb[PieceType::Queen.index()];
        let ortho_sliders =
            self.piece_bb[PieceType::Rook.index()] | self.piece_bb[PieceType::Queen.index()];
        let bishops = bishop_attacks(sq, occ) & diag_sliders;
        let rooks = rook_attacks(sq, occ) & ortho_sliders;
        (opp_pawns | knights | kings | bishops | rooks) & them_bb
    }

    /// All pieces (both colors) attacking `sq` under occupancy `occ`.
    #[inline(always)]
    pub fn attackers_to(&self, sq: Square, occ: u64) -> u64 {
        let w_pawns = pawn_attacks(Color::Black, sq) & self.pieces(Color::White, PieceType::Pawn);
        let b_pawns = pawn_attacks(Color::White, sq) & self.pieces(Color::Black, PieceType::Pawn);
        let knights = knight_attacks(sq) & self.piece_bb[PieceType::Knight.index()];
        let kings = king_attacks(sq) & self.piece_bb[PieceType::King.index()];
        let diag = self.piece_bb[PieceType::Bishop.index()] | self.piece_bb[PieceType::Queen.index()];
        let ortho = self.piece_bb[PieceType::Rook.index()] | self.piece_bb[PieceType::Queen.index()];
        w_pawns | b_pawns | knights | kings | (bishop_attacks(sq, occ) & diag) | (rook_attacks(sq, occ) & ortho)
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: Square, by: Color, occ: u64) -> bool {
        let them_bb = self.color_bb[by.index()];
        if (pawn_attacks(by.flip(), sq) & self.piece_bb[PieceType::Pawn.index()] & them_bb) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.piece_bb[PieceType::Knight.index()] & them_bb) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.piece_bb[PieceType::King.index()] & them_bb) != 0 {
            return true;
        }
        let diag =
            (self.piece_bb[PieceType::Bishop.index()] | self.piece_bb[PieceType::Queen.index()])
                & them_bb;
        if diag != 0 && (bishop_attacks(sq, occ) & diag) != 0 {
            return true;
        }
        let ortho =
            (self.piece_bb[PieceType::Rook.index()] | self.piece_bb[PieceType::Queen.index()])
                & them_bb;
        if ortho != 0 && (rook_attacks(sq, occ) & ortho) != 0 {
            return true;
        }
        false
    }

    /// Recompute `checkers` and `pinned` for the side to move.
    #[inline]
    pub fn update_check_and_pins(&mut self) {
        let us = self.side;
        let them = us.flip();
        let ksq = self.king_square(us);
        let occ = self.occupancy();
        let us_bb = self.color_bb[us.index()];
        let them_bb = self.color_bb[them.index()];

        self.checkers = self.attackers_to_by(ksq, them, occ);

        let diag_sliders =
            (self.piece_bb[PieceType::Bishop.index()] | self.piece_bb[PieceType::Queen.index()])
                & them_bb;
        let ortho_sliders =
            (self.piece_bb[PieceType::Rook.index()] | self.piece_bb[PieceType::Queen.index()])
                & them_bb;

        // X-ray enemy sliders on an empty board intersecting king rays.
        let mut pinners = (bishop_attacks(ksq, 0) & diag_sliders) | (rook_attacks(ksq, 0) & ortho_sliders);
        let mut pinned = 0u64;
        while pinners != 0 {
            let pinner_sq = pop_lsb(&mut pinners);
            let blockers = between(ksq, pinner_sq) & occ;
            if blockers != 0 && !more_than_one(blockers) && (blockers & us_bb) != 0 {
                pinned |= blockers;
            }
        }
        self.pinned = pinned;
    }

    /// Check if `ep_sq` is capturable by at least one pawn of `side`.
    #[inline(always)]
    fn normalize_ep(&self, candidate: Option<Square>) -> Option<Square> {
        let sq = candidate?;
        let our_pawns = self.pieces(self.side, PieceType::Pawn);
        if (pawn_attacks(self.side.flip(), sq) & our_pawns) != 0 {
            Some(sq)
        } else {
            None
        }
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p.is_some() {
                h ^= PIECE_KEYS[p.index()][sq];
            }
        }
        h ^= CASTLING_KEYS[self.castling.index()];
        if let Some(ep) = self.ep_sq {
            h ^= EP_FILE_KEYS[ep.file() as usize];
        }
        if self.side == Color::Black {
            h ^= SIDE_KEY;
        }
        h
    }

    pub fn compute_pawn_key(&self) -> u64 {
        let mut h = 0u64;
        for color in [Color::White, Color::Black] {
            let mut bb = self.pieces(color, PieceType::Pawn);
            let base = Piece::new(color, PieceType::Pawn).index();
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                h ^= PIECE_KEYS[base][sq.index()];
            }
        }
        h
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut pos = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN requires at least 4 fields: {fen}"));
        }

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("FEN board must have 8 ranks: {fen}"));
        }
        for (ri, rank_str) in ranks.iter().enumerate() {
            let rank = (7 - ri) as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if d == 0 || file + (d as u8) > 8 {
                        return Err(format!("invalid empty run '{ch}' in rank {rank_str}"));
                    }
                    file += d as u8;
                } else if let Some(piece) = Piece::from_fen_char(ch) {
                    if file >= 8 {
                        return Err(format!("rank overflow in {rank_str}"));
                    }
                    pos.put_piece(Square::from_coords(file, rank), piece);
                    file += 1;
                } else {
                    return Err(format!("invalid FEN piece char '{ch}'"));
                }
            }
            if file != 8 {
                return Err(format!("incomplete FEN rank '{rank_str}'"));
            }
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => return Err(format!("invalid side to move '{s}'")),
        };

        let mut castling = 0u8;
        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => castling |= CastlingRights::WK,
                    'Q' => castling |= CastlingRights::WQ,
                    'k' => castling |= CastlingRights::BK,
                    'q' => castling |= CastlingRights::BQ,
                    _ => return Err(format!("invalid castling char '{ch}'")),
                }
            }
        }
        pos.castling = CastlingRights(castling);

        let raw_ep = if parts[3] == "-" {
            None
        } else {
            Some(Square::parse(parts[3]).ok_or_else(|| format!("invalid ep square '{}'", parts[3]))?)
        };
        // Normalize EP identically to make_move so FEN-loaded positions and reached positions hash identically.
        pos.ep_sq = pos.normalize_ep(raw_ep);

        pos.halfmove_clock = if parts.len() >= 5 {
            parts[4]
                .parse::<u16>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?
        } else {
            0
        };
        pos.fullmove_number = if parts.len() >= 6 {
            parts[5]
                .parse::<u16>()
                .map_err(|_| format!("invalid fullmove number '{}'", parts[5]))?
        } else {
            1
        };

        if popcnt(pos.pieces(Color::White, PieceType::King)) != 1
            || popcnt(pos.pieces(Color::Black, PieceType::King)) != 1
        {
            return Err("position must contain exactly one king per side".to_string());
        }

        pos.hash = pos.compute_hash();
        pos.pawn_key = pos.compute_pawn_key();
        pos.update_check_and_pins();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(90);
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                let p = self.mailbox[Square::from_coords(file, rank).index()];
                if p.is_none() {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(p.to_fen_char());
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == Color::White { 'w' } else { 'b' });
        s.push(' ');
        if self.castling.0 == 0 {
            s.push('-');
        } else {
            if self.castling.has(CastlingRights::WK) {
                s.push('K');
            }
            if self.castling.has(CastlingRights::WQ) {
                s.push('Q');
            }
            if self.castling.has(CastlingRights::BK) {
                s.push('k');
            }
            if self.castling.has(CastlingRights::BQ) {
                s.push('q');
            }
        }
        s.push(' ');
        match self.ep_sq {
            Some(sq) => s.push_str(sq.to_str()),
            None => s.push('-'),
        }
        s.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove_number));
        s
    }

    /// Execute a strictly legal move in place, saving undo metadata for `unmake_move`.
    pub fn make_move(&mut self, mv: Move) {
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();
        let us = self.side;
        let them = us.flip();
        let moving = self.mailbox[from.index()];
        debug_assert!(moving.is_some());
        debug_assert_eq!(moving.color(), us);

        let captured = if flags == Move::FLAG_EN_PASSANT {
            Piece::new(them, PieceType::Pawn)
        } else if mv.is_capture() {
            self.mailbox[to.index()]
        } else {
            Piece::NONE
        };

        self.history.push(UndoState {
            captured,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
            pawn_key: self.pawn_key,
            checkers: self.checkers,
            pinned: self.pinned,
        });

        // Clear old ep hash contribution.
        if let Some(old_ep) = self.ep_sq {
            self.hash ^= EP_FILE_KEYS[old_ep.file() as usize];
            self.ep_sq = None;
        }

        // Remove old castling hash contribution.
        self.hash ^= CASTLING_KEYS[self.castling.index()];

        // Update clocks.
        if moving.piece_type() == PieceType::Pawn || mv.is_capture() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }

        // Handle capture removal.
        if flags == Move::FLAG_EN_PASSANT {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.remove_piece(cap_sq);
        } else if mv.is_capture() {
            let rem = self.remove_piece(to);
            debug_assert_eq!(rem, captured);
        }

        // Move the piece (and handle promotions/castling rook).
        if let Some(promo_pt) = mv.promotion_piece() {
            self.remove_piece(from);
            self.put_piece(to, Piece::new(us, promo_pt));
        } else {
            self.move_piece(from, to);
            if flags == Move::FLAG_KING_CASTLE {
                let (r_from, r_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                self.move_piece(r_from, r_to);
            } else if flags == Move::FLAG_QUEEN_CASTLE {
                let (r_from, r_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                self.move_piece(r_from, r_to);
            }
        }

        // Update castling rights.
        self.castling.update_for_move(from, to);
        self.hash ^= CASTLING_KEYS[self.castling.index()];

        // Flip side to move.
        self.side = them;
        self.hash ^= SIDE_KEY;

        // Set normalized EP square on double pawn push (only if enemy pawn can legally capture it).
        if flags == Move::FLAG_DOUBLE_PUSH {
            let ep = if us == Color::White {
                Square(from.0 + 8)
            } else {
                Square(from.0 - 8)
            };
            let enemy_pawns = self.pieces(them, PieceType::Pawn);
            if (pawn_attacks(us, ep) & enemy_pawns) != 0 {
                self.ep_sq = Some(ep);
                self.hash ^= EP_FILE_KEYS[ep.file() as usize];
            }
        }

        self.update_check_and_pins();
    }

    /// Undo the most recent move in O(1).
    pub fn unmake_move(&mut self, mv: Move) {
        let undo = self.history.pop().expect("empty undo history");
        let them = self.side;
        let us = them.flip();
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        self.side = us;
        if us == Color::Black {
            self.fullmove_number -= 1;
        }

        if mv.is_promotion() {
            self.remove_piece(to);
            self.put_piece(from, Piece::new(us, PieceType::Pawn));
        } else {
            self.move_piece(to, from);
            if flags == Move::FLAG_KING_CASTLE {
                let (r_from, r_to) = if us == Color::White {
                    (Square::H1, Square::F1)
                } else {
                    (Square::H8, Square::F8)
                };
                self.move_piece(r_to, r_from);
            } else if flags == Move::FLAG_QUEEN_CASTLE {
                let (r_from, r_to) = if us == Color::White {
                    (Square::A1, Square::D1)
                } else {
                    (Square::A8, Square::D8)
                };
                self.move_piece(r_to, r_from);
            }
        }

        if flags == Move::FLAG_EN_PASSANT {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            self.put_piece(cap_sq, undo.captured);
        } else if mv.is_capture() {
            self.put_piece(to, undo.captured);
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
        self.pawn_key = undo.pawn_key;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
    }

    /// Pass the turn without moving a piece (for null-move pruning in Phase 2).
    pub fn make_null_move(&mut self) {
        self.history.push(UndoState {
            captured: Piece::NONE,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
            pawn_key: self.pawn_key,
            checkers: self.checkers,
            pinned: self.pinned,
        });
        if let Some(old_ep) = self.ep_sq {
            self.hash ^= EP_FILE_KEYS[old_ep.file() as usize];
            self.ep_sq = None;
        }
        self.halfmove_clock += 1;
        self.side = self.side.flip();
        self.hash ^= SIDE_KEY;
        self.update_check_and_pins();
    }

    pub fn unmake_null_move(&mut self) {
        let undo = self.history.pop().expect("empty undo history");
        self.side = self.side.flip();
        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
        self.pawn_key = undo.pawn_key;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
    }

    /// Repetition check: 2-fold inside the search tree (`dist < ply`),
    /// 3-fold across the game history (`dist >= ply`).
    pub fn is_repetition(&self, ply: usize) -> bool {
        let max_dist = (self.halfmove_clock as usize).min(self.history.len());
        if max_dist < 4 {
            return false;
        }
        let mut seen = 0u8;
        let len = self.history.len();
        let mut dist = 2usize;
        while dist <= max_dist {
            if self.history[len - dist].hash == self.hash {
                if dist < ply {
                    return true;
                }
                seen += 1;
                if seen >= 2 {
                    return true;
                }
            }
            dist += 2;
        }
        false
    }

    #[inline(always)]
    pub fn is_fifty_move_rule(&self) -> bool {
        self.halfmove_clock >= 100
    }

    /// Exact 50-move draw check: checkmate on the 100th halfmove takes precedence over the draw.
    pub fn is_fifty_move_draw(&self) -> bool {
        if self.halfmove_clock < 100 {
            return false;
        }
        if self.in_check() {
            let mut list = MoveList::new();
            generate_legal(self, &mut list);
            if list.is_empty() {
                return false;
            }
        }
        true
    }

    /// FIDE-safe basic insufficient material draw detection (K vs K, K+N/B vs K, same-color bishops).
    pub fn is_insufficient_material(&self) -> bool {
        if (self.piece_bb[PieceType::Pawn.index()]
            | self.piece_bb[PieceType::Rook.index()]
            | self.piece_bb[PieceType::Queen.index()])
            != 0
        {
            return false;
        }
        let knights = popcnt(self.piece_bb[PieceType::Knight.index()]);
        let bishops = popcnt(self.piece_bb[PieceType::Bishop.index()]);
        let minors = knights + bishops;
        if minors <= 1 {
            return true;
        }
        if knights == 0 && bishops == 2 {
            let b_bb = self.piece_bb[PieceType::Bishop.index()];
            const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
            let on_light = (b_bb & LIGHT) != 0;
            let on_dark = (b_bb & !LIGHT) != 0;
            return on_light != on_dark;
        }
        false
    }

    /// Parse a UCI move string (e.g. `e2e4`, `e7e8q`) against strictly legal moves.
    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let mut list = MoveList::new();
        generate_legal(self, &mut list);
        for &mv in list.as_slice() {
            if mv.to_uci() == s {
                return Some(mv);
            }
        }
        None
    }

    /// Verify incremental state invariants against full recomputation (used in debug & tests).
    pub fn verify_invariants(&self) -> Result<(), String> {
        let mut recomputed_piece = [0u64; 6];
        let mut recomputed_color = [0u64; 2];
        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p.is_some() {
                let bit = 1u64 << sq;
                recomputed_piece[p.piece_type().index()] |= bit;
                recomputed_color[p.color().index()] |= bit;
            }
        }
        if self.piece_bb != recomputed_piece {
            return Err("piece_bb mismatch vs mailbox".to_string());
        }
        if self.color_bb != recomputed_color {
            return Err("color_bb mismatch vs mailbox".to_string());
        }
        if self.hash != self.compute_hash() {
            return Err(format!(
                "hash mismatch: inc={:#x} full={:#x} fen={}",
                self.hash,
                self.compute_hash(),
                self.to_fen()
            ));
        }
        if self.pawn_key != self.compute_pawn_key() {
            return Err("pawn_key mismatch".to_string());
        }
        let mut clone = self.clone();
        clone.update_check_and_pins();
        if clone.checkers != self.checkers || clone.pinned != self.pinned {
            return Err("checkers/pinned mismatch".to_string());
        }
        if let Some(ep) = self.ep_sq {
            let our_pawns = self.pieces(self.side, PieceType::Pawn);
            if (pawn_attacks(self.side.flip(), ep) & our_pawns) == 0 {
                return Err(format!("unnormalized ep_sq {ep} in {}", self.to_fen()));
            }
        }
        Ok(())
    }

    /// Human-readable ASCII board diagram (`d` command).
    pub fn debug_diagram(&self) -> String {
        let mut out = String::new();
        out.push_str("\n +---+---+---+---+---+---+---+---+\n");
        for rank in (0..8).rev() {
            out.push_str(&format!(" |"));
            for file in 0..8 {
                let p = self.mailbox[Square::from_coords(file, rank).index()];
                let ch = if p.is_none() { ' ' } else { p.to_fen_char() };
                out.push_str(&format!(" {ch} |"));
            }
            out.push_str(&format!(" {}\n +---+---+---+---+---+---+---+---+\n", rank + 1));
        }
        out.push_str("   a   b   c   d   e   f   g   h\n\n");
        out.push_str(&format!("Fen: {}\n", self.to_fen()));
        out.push_str(&format!("Key: {:016X}\n", self.hash));
        out.push_str(&format!("PawnKey: {:016X}\n", self.pawn_key));
        out
    }
}
