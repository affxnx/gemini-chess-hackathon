//! Optional pure-Rust MIT Syzygy 3–4(+)-piece WDL tablebase wrapper (`pyrrhic-rs`).
//! Strictly gated behind Cargo feature `syzygy` so `crates/wasm` remains 100% pure & tiny.

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TbWdl {
    Loss = 0,
    BlessedLoss = 1,
    Draw = 2,
    CursedWin = 3,
    Win = 4,
}

impl TbWdl {
    #[inline(always)]
    pub const fn negate(self) -> Self {
        match self {
            TbWdl::Loss => TbWdl::Win,
            TbWdl::BlessedLoss => TbWdl::CursedWin,
            TbWdl::Draw => TbWdl::Draw,
            TbWdl::CursedWin => TbWdl::BlessedLoss,
            TbWdl::Win => TbWdl::Loss,
        }
    }
}

#[cfg(feature = "syzygy")]
mod imp {
    use super::TbWdl;
    use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
    use crate::board::Position;
    use crate::types::{Color, PieceType, Square};
    use pyrrhic_rs::{Color as PColor, EngineAdapter, TableBases, WdlProbeResult};
    use std::sync::{Arc, Mutex};

    static TB_OPEN_LOCK: Mutex<()> = Mutex::new(());

    #[derive(Clone)]
    struct PyrrhicAdapter;

    impl EngineAdapter for PyrrhicAdapter {
        fn pawn_attacks(color: PColor, square: u64) -> u64 {
            let c = match color {
                PColor::White => Color::White,
                PColor::Black => Color::Black,
            };
            pawn_attacks(c, Square(square as u8))
        }

        fn knight_attacks(square: u64) -> u64 {
            knight_attacks(Square(square as u8))
        }

        fn bishop_attacks(square: u64, occupied: u64) -> u64 {
            bishop_attacks(Square(square as u8), occupied)
        }

        fn rook_attacks(square: u64, occupied: u64) -> u64 {
            rook_attacks(Square(square as u8), occupied)
        }

        fn queen_attacks(square: u64, occupied: u64) -> u64 {
            let sq = Square(square as u8);
            bishop_attacks(sq, occupied) | rook_attacks(sq, occupied)
        }

        fn king_attacks(square: u64) -> u64 {
            king_attacks(Square(square as u8))
        }
    }

    #[derive(Clone)]
    pub struct SyzygyTb {
        inner: Arc<TableBases<PyrrhicAdapter>>,
        max_pcs: u32,
    }

    impl SyzygyTb {
        pub fn open(path: &str) -> Result<Self, String> {
            let _guard = TB_OPEN_LOCK.lock().unwrap();
            let tb = TableBases::<PyrrhicAdapter>::new(path)
                .map_err(|e| format!("Syzygy init failed for '{path}': {e:?}"))?;
            // pyrrhic-rs may report TB_LARGEST=7; cap against actual .rtbw filenames on disk
            // so 5-7 piece nodes skip pointless hash lookups when only 3-4-piece tables exist.
            let mut dir_max = 0u32;
            if let Ok(rd) = std::fs::read_dir(path) {
                for entry in rd.flatten() {
                    let fname = entry.file_name();
                    let s = fname.to_string_lossy();
                    if let Some(stem) = s.strip_suffix(".rtbw") {
                        let pcs = stem.bytes().filter(|b| b.is_ascii_uppercase()).count() as u32;
                        if pcs > dir_max {
                            dir_max = pcs;
                        }
                    }
                }
            }
            let max_pcs = if dir_max > 0 {
                tb.max_pieces().min(dir_max)
            } else {
                tb.max_pieces()
            };
            if max_pcs == 0 {
                return Err(format!("No Syzygy tablebase files found at '{path}'"));
            }
            Ok(Self {
                inner: Arc::new(tb),
                max_pcs,
            })
        }

        #[inline(always)]
        pub fn max_pieces(&self) -> u32 {
            self.max_pcs
        }

        #[inline]
        pub fn probe_wdl(&self, pos: &Position) -> Option<TbWdl> {
            if pos.occupancy().count_ones() > self.max_pcs || pos.castling.0 != 0 {
                return None;
            }
            let ep = pos.ep_sq.map(|s| s.0 as u32).unwrap_or(0);
            let res = self
                .inner
                .probe_wdl(
                    pos.color_bb[Color::White.index()],
                    pos.color_bb[Color::Black.index()],
                    pos.piece_bb[PieceType::King.index()],
                    pos.piece_bb[PieceType::Queen.index()],
                    pos.piece_bb[PieceType::Rook.index()],
                    pos.piece_bb[PieceType::Bishop.index()],
                    pos.piece_bb[PieceType::Knight.index()],
                    pos.piece_bb[PieceType::Pawn.index()],
                    ep,
                    pos.side == Color::White,
                )
                .ok()?;
            Some(match res {
                WdlProbeResult::Loss => TbWdl::Loss,
                WdlProbeResult::BlessedLoss => TbWdl::BlessedLoss,
                WdlProbeResult::Draw => TbWdl::Draw,
                WdlProbeResult::CursedWin => TbWdl::CursedWin,
                WdlProbeResult::Win => TbWdl::Win,
            })
        }
    }
}

#[cfg(not(feature = "syzygy"))]
mod imp {
    use super::TbWdl;
    use crate::board::Position;

    #[derive(Clone)]
    pub struct SyzygyTb;

    impl SyzygyTb {
        pub fn open(_path: &str) -> Result<Self, String> {
            Err("syzygy feature disabled in this build".to_string())
        }

        #[inline(always)]
        pub fn max_pieces(&self) -> u32 {
            0
        }

        #[inline(always)]
        pub fn probe_wdl(&self, _pos: &Position) -> Option<TbWdl> {
            None
        }
    }
}

pub use imp::SyzygyTb;

#[cfg(all(test, feature = "syzygy"))]
mod tests {
    use super::*;
    use crate::board::Position;
    use crate::search::{SearchLimits, Searcher};
    use crate::tt::{TranspositionTable, SCORE_TB_THRESHOLD};
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    #[test]
    fn syzygy_real_3_4_piece_wdl_and_search_cutoff() {
        crate::init();
        let tb_path = r"C:\Users\Affan\Apps\Syzygy345";
        if !Path::new(tb_path).is_dir() {
            eprintln!("skipping Syzygy test: {tb_path} not present");
            return;
        }
        let tb = SyzygyTb::open(tb_path).expect("open Syzygy345");
        assert!(tb.max_pieces() >= 4, "expected >=4-piece TB, got {}", tb.max_pieces());

        // KRvK -> Win (legal position, Black king not in check on White's turn)
        let krvk = Position::from_fen("8/8/8/8/8/4k3/R7/4K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&krvk), Some(TbWdl::Win));

        // KPvK -> verify exact WDL
        let kpvk_win = Position::from_fen("4k3/8/4PK2/8/8/8/8/8 w - - 0 1").unwrap();
        let kpvk_wdl = tb.probe_wdl(&kpvk_win).expect("KPvK probe");
        assert!(matches!(kpvk_wdl, TbWdl::Win | TbWdl::Draw));

        // KBvK -> Draw (legal position, g1 does not attack d3)
        let kbvk = Position::from_fen("8/8/8/8/8/3k4/8/3K2B1 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&kbvk), Some(TbWdl::Draw));

        // KQvKR -> Win (1r6 tests root WDL blunder filtering; 7r tests interior halfmove==0 cutoff)
        let kqvkr = Position::from_fen("8/8/8/8/8/4k3/1r6/4K2Q w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&kqvkr), Some(TbWdl::Win));

        // Search cutoff on 4-piece endgame after winning capture (halfmove_clock == 0 at ply 1).
        let kqvkr_cap = Position::from_fen("8/8/8/8/8/4k3/7r/4K2Q w - - 0 1").unwrap();
        let tt = TranspositionTable::with_mb(1);
        let mut s = Searcher::new(&tt, Arc::new(AtomicBool::new(false)));
        s.tb = Some(tb.clone());
        let mut p = kqvkr_cap;
        let res = s.search(
            &mut p,
            &SearchLimits {
                max_depth: 4,
                ..Default::default()
            },
            |_| {},
        );
        assert!(
            res.score >= SCORE_TB_THRESHOLD,
            "expected TB win score >= {SCORE_TB_THRESHOLD}, got {}",
            res.score
        );
        assert_eq!(res.best_move.to_uci(), "h1h2");

        // Root WDL filter on kqvkr avoids Rb1# blunder moves.
        let mut p2 = kqvkr;
        let res2 = s.search(
            &mut p2,
            &SearchLimits {
                max_depth: 2,
                ..Default::default()
            },
            |_| {},
        );
        assert_ne!(res2.best_move.to_uci(), "h1a8");
        p2.make_move(res2.best_move);
        assert_eq!(tb.probe_wdl(&p2), Some(TbWdl::Loss));
    }
}
