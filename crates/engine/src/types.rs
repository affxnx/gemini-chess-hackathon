//! Fundamental chess primitives, bitboard helpers, castling masks, and compact 16-bit moves.

use core::fmt;

/// Side to move or piece color.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn flip(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

/// Piece type without color.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
    None = 6,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => PieceType::Pawn,
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            5 => PieceType::King,
            _ => PieceType::None,
        }
    }

    #[inline(always)]
    pub const fn to_char_lower(self) -> char {
        match self {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
            PieceType::None => ' ',
        }
    }
}

/// Colored piece encoded as `color * 6 + piece_type` (`0..12`), with `12` as empty.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Piece(pub u8);

impl Piece {
    pub const NONE: Piece = Piece(12);

    pub const W_PAWN: Piece = Piece(0);
    pub const W_KNIGHT: Piece = Piece(1);
    pub const W_BISHOP: Piece = Piece(2);
    pub const W_ROOK: Piece = Piece(3);
    pub const W_QUEEN: Piece = Piece(4);
    pub const W_KING: Piece = Piece(5);

    pub const B_PAWN: Piece = Piece(6);
    pub const B_KNIGHT: Piece = Piece(7);
    pub const B_BISHOP: Piece = Piece(8);
    pub const B_ROOK: Piece = Piece(9);
    pub const B_QUEEN: Piece = Piece(10);
    pub const B_KING: Piece = Piece(11);

    #[inline(always)]
    pub const fn new(color: Color, pt: PieceType) -> Self {
        Piece((color as u8) * 6 + (pt as u8))
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 >= 12
    }

    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.0 < 12
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn color(self) -> Color {
        if self.0 < 6 {
            Color::White
        } else {
            Color::Black
        }
    }

    #[inline(always)]
    pub const fn piece_type(self) -> PieceType {
        if self.0 < 6 {
            PieceType::from_u8(self.0)
        } else if self.0 < 12 {
            PieceType::from_u8(self.0 - 6)
        } else {
            PieceType::None
        }
    }

    #[inline(always)]
    pub const fn from_fen_char(c: char) -> Option<Self> {
        match c {
            'P' => Some(Piece::W_PAWN),
            'N' => Some(Piece::W_KNIGHT),
            'B' => Some(Piece::W_BISHOP),
            'R' => Some(Piece::W_ROOK),
            'Q' => Some(Piece::W_QUEEN),
            'K' => Some(Piece::W_KING),
            'p' => Some(Piece::B_PAWN),
            'n' => Some(Piece::B_KNIGHT),
            'b' => Some(Piece::B_BISHOP),
            'r' => Some(Piece::B_ROOK),
            'q' => Some(Piece::B_QUEEN),
            'k' => Some(Piece::B_KING),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn to_fen_char(self) -> char {
        match self.0 {
            0 => 'P',
            1 => 'N',
            2 => 'B',
            3 => 'R',
            4 => 'Q',
            5 => 'K',
            6 => 'p',
            7 => 'n',
            8 => 'b',
            9 => 'r',
            10 => 'q',
            11 => 'k',
            _ => '.',
        }
    }
}

impl fmt::Debug for Piece {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Piece({})", self.to_fen_char())
    }
}

/// Board square (`0..64`, `A1 = 0`, `B1 = 1`, ..., `H8 = 63`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Square(pub u8);

impl Square {
    pub const A1: Square = Square(0);
    pub const B1: Square = Square(1);
    pub const C1: Square = Square(2);
    pub const D1: Square = Square(3);
    pub const E1: Square = Square(4);
    pub const F1: Square = Square(5);
    pub const G1: Square = Square(6);
    pub const H1: Square = Square(7);
    pub const A8: Square = Square(56);
    pub const B8: Square = Square(57);
    pub const C8: Square = Square(58);
    pub const D8: Square = Square(59);
    pub const E8: Square = Square(60);
    pub const F8: Square = Square(61);
    pub const G8: Square = Square(62);
    pub const H8: Square = Square(63);

    #[inline(always)]
    pub const fn new(idx: u8) -> Self {
        Square(idx)
    }

    #[inline(always)]
    pub const fn from_coords(file: u8, rank: u8) -> Self {
        Square(rank * 8 + file)
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline(always)]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline(always)]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    #[inline(always)]
    pub const fn flip_rank(self) -> Self {
        Square(self.0 ^ 56)
    }

    #[inline(always)]
    pub const fn flip_file(self) -> Self {
        Square(self.0 ^ 7)
    }

    #[inline(always)]
    pub fn parse(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() != 2 {
            return None;
        }
        let file = b[0].wrapping_sub(b'a');
        let rank = b[1].wrapping_sub(b'1');
        if file < 8 && rank < 8 {
            Some(Square::from_coords(file, rank))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn to_str(self) -> &'static str {
        const NAMES: [&str; 64] = [
            "a1", "b1", "c1", "d1", "e1", "f1", "g1", "h1",
            "a2", "b2", "c2", "d2", "e2", "f2", "g2", "h2",
            "a3", "b3", "c3", "d3", "e3", "f3", "g3", "h3",
            "a4", "b4", "c4", "d4", "e4", "f4", "g4", "h4",
            "a5", "b5", "c5", "d5", "e5", "f5", "g5", "h5",
            "a6", "b6", "c6", "d6", "e6", "f6", "g6", "h6",
            "a7", "b7", "c7", "d7", "e7", "f7", "g7", "h7",
            "a8", "b8", "c8", "d8", "e8", "f8", "g8", "h8",
        ];
        NAMES[self.0 as usize]
    }
}

impl fmt::Debug for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_str())
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_str())
    }
}

/// Bitmask for castling rights: WK=1, WQ=2, BK=4, BQ=8.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const NONE: u8 = 0;
    pub const WK: u8 = 1;
    pub const WQ: u8 = 2;
    pub const BK: u8 = 4;
    pub const BQ: u8 = 8;
    pub const ALL: u8 = 15;

    #[inline(always)]
    pub const fn empty() -> Self {
        CastlingRights(0)
    }

    #[inline(always)]
    pub const fn all() -> Self {
        CastlingRights(Self::ALL)
    }

    #[inline(always)]
    pub const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        (self.0 & 0x0F) as usize
    }

    #[inline(always)]
    pub fn update_for_move(&mut self, from: Square, to: Square) {
        self.0 &= CASTLING_MASK[from.index()] & CASTLING_MASK[to.index()];
    }
}

/// Branchless castling rights preservation mask indexed by square.
pub const CASTLING_MASK: [u8; 64] = {
    let mut m = [CastlingRights::ALL; 64];
    m[Square::A1.0 as usize] = CastlingRights::ALL & !CastlingRights::WQ;
    m[Square::E1.0 as usize] = CastlingRights::ALL & !(CastlingRights::WK | CastlingRights::WQ);
    m[Square::H1.0 as usize] = CastlingRights::ALL & !CastlingRights::WK;
    m[Square::A8.0 as usize] = CastlingRights::ALL & !CastlingRights::BQ;
    m[Square::E8.0 as usize] = CastlingRights::ALL & !(CastlingRights::BK | CastlingRights::BQ);
    m[Square::H8.0 as usize] = CastlingRights::ALL & !CastlingRights::BK;
    m
};

/// Compact 16-bit move representation:
/// - bits `0..6`: `from` square
/// - bits `6..12`: `to` square
/// - bits `12..16`: `flags`
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    pub const FLAG_QUIET: u16 = 0;
    pub const FLAG_DOUBLE_PUSH: u16 = 1;
    pub const FLAG_KING_CASTLE: u16 = 2;
    pub const FLAG_QUEEN_CASTLE: u16 = 3;
    pub const FLAG_CAPTURE: u16 = 4;
    pub const FLAG_EN_PASSANT: u16 = 5;
    pub const FLAG_PROMO_N: u16 = 8;
    pub const FLAG_PROMO_B: u16 = 9;
    pub const FLAG_PROMO_R: u16 = 10;
    pub const FLAG_PROMO_Q: u16 = 11;
    pub const FLAG_CAP_PROMO_N: u16 = 12;
    pub const FLAG_CAP_PROMO_B: u16 = 13;
    pub const FLAG_CAP_PROMO_R: u16 = 14;
    pub const FLAG_CAP_PROMO_Q: u16 = 15;

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flags: u16) -> Self {
        Move((from.0 as u16) | ((to.0 as u16) << 6) | (flags << 12))
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn from(self) -> Square {
        Square((self.0 & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        (self.flags() & 12) != 0
    }

    #[inline(always)]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == Self::FLAG_EN_PASSANT
    }

    #[inline(always)]
    pub const fn is_double_push(self) -> bool {
        self.flags() == Self::FLAG_DOUBLE_PUSH
    }

    #[inline(always)]
    pub const fn is_castling(self) -> bool {
        let f = self.flags();
        f == Self::FLAG_KING_CASTLE || f == Self::FLAG_QUEEN_CASTLE
    }

    #[inline(always)]
    pub const fn promotion_piece(self) -> Option<PieceType> {
        if !self.is_promotion() {
            return None;
        }
        Some(match self.flags() & 3 {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => PieceType::Queen,
        })
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let mut s = String::with_capacity(5);
        s.push_str(self.from().to_str());
        s.push_str(self.to().to_str());
        if let Some(pt) = self.promotion_piece() {
            s.push(pt.to_char_lower());
        }
        s
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

// File and rank bitboard masks.
pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;
pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline(always)]
pub const fn popcnt(bb: u64) -> u32 {
    bb.count_ones()
}

#[inline(always)]
pub const fn lsb(bb: u64) -> Square {
    Square(bb.trailing_zeros() as u8)
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> Square {
    let sq = lsb(*bb);
    *bb &= *bb - 1;
    sq
}

#[inline(always)]
pub const fn more_than_one(bb: u64) -> bool {
    (bb & bb.wrapping_sub(1)) != 0
}
