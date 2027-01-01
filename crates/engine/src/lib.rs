//! Pure Rust clean-room chess engine core (`std`-only, zero external dependencies).

pub mod attacks;
pub mod board;
#[cfg(not(target_arch = "wasm32"))]
pub mod datagen;
pub mod eval;
pub mod history;
pub mod meta;
pub mod movegen;
pub mod movepicker;
pub mod nnue;
pub mod search;
#[cfg(not(target_arch = "wasm32"))]
pub mod smp;
pub mod syzygy;
pub mod time_mgmt;
pub mod tt;
pub mod types;
pub mod zobrist;

pub use board::{Position, STARTPOS_FEN};
pub use history::HistoryTables;
pub use movegen::{
    divide, generate_legal, generate_noisy, generate_quiets, perft, perft_verify_invariants,
    MoveList,
};
pub use nnue::{
    BigNet, BigPairwiseNet, DeepBigNet, FastNet, NnueBundle, NnueEvalState, PairwiseNet,
    WeightBytes,
};
pub use search::{PvLine, SearchLimits, SearchResult, Searcher, TuneParams};
#[cfg(not(target_arch = "wasm32"))]
pub use smp::SearchPool;
pub use syzygy::{SyzygyTb, TbWdl};
pub use time_mgmt::{Clock, TimeManager};
pub use tt::{
    buckets_for_mb, score_from_tt, score_to_tt, HeapTTStorage, TTBound, TTBucket, TTProbe,
    TTStorage, TranspositionTable, MAX_PLY, SCORE_INF, SCORE_MATE, SCORE_MATE_THRESHOLD,
    SCORE_NONE, SCORE_TB_THRESHOLD, SCORE_TB_WIN,
};
pub use types::{CastlingRights, Color, Move, Piece, PieceType, Square};

/// Eagerly initialize attack lookup tables.
pub fn init() {
    attacks::init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const POS3: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    const POS4: &str = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    const POS5: &str = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    const POS6: &str =
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
    const POS4_MIRRORED: &str =
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1";

    #[test]
    fn sliding_attacks_both_backends_match_slow_raycaster() {
        attacks::test_both_sliding_backends();
    }

    #[test]
    fn official_5_of_5_perft() {
        init();
        let cases: [(&str, &str, u32, u64); 5] = [
            ("Startpos", STARTPOS_FEN, 5, 4_865_609),
            ("Kiwipete", KIWIPETE, 4, 4_085_603),
            ("Pos3", POS3, 5, 674_624),
            ("Pos4", POS4, 4, 422_333),
            ("Pos5", POS5, 4, 2_103_487),
        ];
        let mut total = 0u64;
        for (name, fen, depth, expected) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let got = perft(&mut pos, depth);
            assert_eq!(got, expected, "{name} D{depth} mismatch: got {got}, expected {expected}");
            total += got;
        }
        assert_eq!(total, 12_151_656);
    }

    #[test]
    fn extra_perft_pos6_and_mirrored_pos4() {
        init();
        let mut p6 = Position::from_fen(POS6).unwrap();
        assert_eq!(perft(&mut p6, 4), 3_894_594);

        let mut p4m = Position::from_fen(POS4_MIRRORED).unwrap();
        assert_eq!(perft(&mut p4m, 4), 422_333);
    }

    #[test]
    fn perft_incremental_invariants_all_5_positions() {
        init();
        let cases: [(&str, &str, u32, u64); 5] = [
            ("Startpos", STARTPOS_FEN, 3, 8_902),
            ("Kiwipete", KIWIPETE, 3, 97_862),
            ("Pos3", POS3, 4, 43_238),
            ("Pos4", POS4, 3, 9_467),
            ("Pos5", POS5, 3, 62_379),
        ];
        for (name, fen, depth, expected) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let got = perft_verify_invariants(&mut pos, depth).expect(name);
            assert_eq!(got, expected, "{name} invariant perft D{depth} mismatch");
        }
    }

    #[test]
    fn horizontal_and_diagonal_ep_pins_and_check_ep() {
        init();
        // Horizontal EP pin: White king on a5, Black rook on h5, White pawn b5, Black pawn c5 just double-pushed.
        let h_pin = Position::from_fen("8/8/8/KPp4r/8/8/8/7k w - c6 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal(&h_pin, &mut list);
        assert!(
            !list.as_slice().iter().any(|m| m.is_en_passant()),
            "horizontal EP pin should be illegal"
        );
        // Verify FEN round-trip stays valid and b5c6 is rejected.
        assert!(h_pin.parse_uci_move("b5c6").is_none());
        h_pin.verify_invariants().unwrap();

        // Diagonal EP pin: White king c3, Black bishop g7, White pawn e5, Black pawn d5 (capturing e5xd6 uncovers g7-c3 check).
        let w_diag = Position::from_fen("7k/6b1/8/3pP3/8/2K5/8/8 w - d6 0 1").unwrap();
        let mut wd_list = MoveList::new();
        generate_legal(&w_diag, &mut wd_list);
        assert!(
            !wd_list.as_slice().iter().any(|m| m.is_en_passant()),
            "diagonal EP pin should be illegal"
        );

        // Single check by pawn on d5 attacking Ke4 that can be captured en passant!
        let ep_check = Position::from_fen("7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1").unwrap();
        assert!(ep_check.in_check());
        let mut ec_list = MoveList::new();
        generate_legal(&ep_check, &mut ec_list);
        assert!(
            ec_list.as_slice().iter().any(|m| m.to_uci() == "e5d6"),
            "EP capturing checking pawn must be legal"
        );
    }

    #[test]
    fn castling_and_ep_hash_normalization() {
        init();
        // Cannot castle through attacked f1 square.
        let no_castle = Position::from_fen("4k3/8/8/8/8/5r2/8/R3K2R w KQ - 0 1").unwrap();
        let mut list = MoveList::new();
        generate_legal(&no_castle, &mut list);
        assert!(!list.as_slice().iter().any(|m| m.to_uci() == "e1g1"));
        assert!(list.as_slice().iter().any(|m| m.to_uci() == "e1c1"));
        no_castle.verify_invariants().unwrap();

        // Uncapturable ep target in FEN must normalize to None and match reached position hash.
        let fen_ep = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let mut start = Position::startpos();
        start.make_move(start.parse_uci_move("e2e4").unwrap());
        assert_eq!(fen_ep.ep_sq, None);
        assert_eq!(start.ep_sq, None);
        assert_eq!(fen_ep.hash, start.hash);
    }

    #[test]
    fn checkmate_on_halfmove_100_precedes_50_move_draw() {
        init();
        // Black king trapped on h8 mated by Qg7 defended by Kf6, halfmove clock == 100.
        let mated = Position::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 100 90").unwrap();
        assert!(mated.in_check());
        assert!(mated.is_fifty_move_rule());
        assert!(!mated.is_fifty_move_draw(), "mate must override 50-move draw");

        // Stalemate/normal position at halfmove 100 IS a 50-move draw.
        let not_mated = Position::from_fen("7k/5Q2/5K2/8/8/8/8/8 b - - 100 90").unwrap();
        assert!(not_mated.is_fifty_move_draw());
    }

    #[test]
    fn repetition_2fold_search_vs_3fold_game_and_insufficient_material() {
        init();
        let mut pos = Position::startpos();
        let seq = ["g1f3", "g8f6", "f3g1", "f6g8"];
        for u in seq {
            let mv = pos.parse_uci_move(u).unwrap();
            pos.make_move(mv);
        }
        // Appears twice total (dist=4): NOT a draw at ply<=4 (root/game history needs 3-fold),
        // IS a draw at ply=5 (both occurrences strictly inside the search tree -> 2-fold repeats).
        assert!(!pos.is_repetition(0));
        assert!(!pos.is_repetition(4));
        assert!(pos.is_repetition(5));
        for u in seq {
            let mv = pos.parse_uci_move(u).unwrap();
            pos.make_move(mv);
        }
        assert!(pos.is_repetition(0), "3-fold repetition must be detected across game history");

        // Insufficient material cases.
        assert!(Position::from_fen("8/8/8/8/8/4k3/8/4K3 w - - 0 1").unwrap().is_insufficient_material());
        assert!(Position::from_fen("8/8/8/8/8/4k3/3n4/4K3 w - - 0 1").unwrap().is_insufficient_material());
        assert!(Position::from_fen("8/8/8/8/8/4k3/2b5/4KB2 w - - 0 1").unwrap().is_insufficient_material()); // f1 light, c2 light
        assert!(!Position::from_fen("8/8/8/8/8/4k3/3b4/4KB2 w - - 0 1").unwrap().is_insufficient_material()); // f1 light, d2 dark
    }

    #[test]
    fn tt_lockless_xor_mate_ply_and_deep_pv_protection() {
        let tt = TranspositionTable::with_mb(1);
        let h = 0xDEAD_BEEF_CAFE_BABEu64;
        let mv1 = Move::new(Square::parse("e2").unwrap(), Square::parse("e4").unwrap(), Move::FLAG_DOUBLE_PUSH);

        // Mate score round-trip.
        let mate_in_5 = SCORE_MATE - 10;
        assert_eq!(score_from_tt(score_to_tt(mate_in_5, 4), 4), mate_in_5);
        assert_eq!(score_from_tt(score_to_tt(-mate_in_5, 4), 4), -mate_in_5);

        // Store deep PV Exact entry.
        tt.store(h, mv1, 120, 100, 18, TTBound::Exact, true, 0);
        let p = tt.probe(h, 0).expect("probe hit");
        assert_eq!(p.best_move, mv1);
        assert_eq!(p.depth, 18);
        assert_eq!(p.score, 120);
        assert!(p.tt_pv);

        // Attempt shallow fail-low overwrite without move -> deep PV entry must survive!
        tt.store(h, Move::NONE, -50, 90, 4, TTBound::Upper, false, 0);
        let p2 = tt.probe(h, 0).expect("deep pv survived");
        assert_eq!(p2.best_move, mv1);
        assert_eq!(p2.depth, 18);
        assert_eq!(p2.score, 120);
        assert_eq!(p2.bound, TTBound::Exact);
        assert!(p2.tt_pv);

        // Ensure bucket size is exact 64-byte Skylake cache line.
        assert_eq!(core::mem::size_of::<TTBucket>(), 64);
        assert_eq!(core::mem::align_of::<TTBucket>(), 64);
    }

    #[test]
    fn bootstrap_search_finds_mate_in_1() {
        init();
        let tt = TranspositionTable::with_mb(1);
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&tt, stop);
        let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
        let limits = SearchLimits {
            max_depth: 3,
            multipv: 2,
            ..Default::default()
        };
        let mut infos = Vec::new();
        let res = searcher.search(&mut pos, &limits, |l| infos.push(l.format_uci()));
        assert_eq!(res.best_move.to_uci(), "e1e8");
        assert!(res.score >= SCORE_MATE_THRESHOLD);
        assert!(!infos.is_empty());
    }

    #[test]
    fn has_any_legal_parity_with_generate_legal() {
        init();
        // Explicit edge positions: stalemate / checkmate / startpos.
        let stalemate = Position::from_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 1 1").unwrap();
        assert!(!crate::movegen::has_any_legal(&stalemate));
        let mate = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 1 1").unwrap();
        assert!(mate.in_check());
        assert!(!crate::movegen::has_any_legal(&mate));
        assert!(crate::movegen::has_any_legal(&Position::startpos()));

        // Deterministic random playouts from the 5 standard positions.
        let mut checked = 0u64;
        let mut list = MoveList::new();
        for fen in [STARTPOS_FEN, KIWIPETE, POS3, POS4, POS5] {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ pos.hash;
            for _ in 0..400 {
                generate_legal(&pos, &mut list);
                assert_eq!(
                    crate::movegen::has_any_legal(&pos),
                    !list.is_empty(),
                    "has_any_legal mismatch in {}",
                    pos.to_fen()
                );
                checked += 1;
                if list.is_empty() {
                    break;
                }
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mv = list.as_slice()[((seed >> 33) as usize) % list.len()];
                pos.make_move(mv);
            }
        }
        assert!(checked >= 1500, "fuzz coverage too small: {checked}");
    }

    #[test]
    fn qsearch_scores_stalemate_as_draw() {
        init();
        let tt = TranspositionTable::with_mb(1);
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&tt, stop);
        // Black to move: h8 is not attacked, g8/g7/h7 are all covered -> stalemate.
        let mut stalemate = Position::from_fen("7k/5K2/6Q1/8/8/8/8/8 b - - 1 1").unwrap();
        assert!(!stalemate.in_check());
        let mut list = MoveList::new();
        generate_legal(&stalemate, &mut list);
        assert!(list.is_empty(), "FEN must be a stalemate");
        let score = searcher.debug_qsearch(&mut stalemate);
        assert_eq!(
            score, 0,
            "qsearch must score a stalemate node as 0 (draw), got {score}"
        );

        // Same node one ply earlier: after g5g6 the position is stalemate, so the
        // search of the parent must see a draw, not a winning eval.
        let mut parent = Position::from_fen("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1").unwrap();
        let g5g6 = parent.parse_uci_move("g5g6").unwrap();
        parent.make_move(g5g6);
        assert!(!parent.in_check());
        let mut list2 = MoveList::new();
        generate_legal(&parent, &mut list2);
        assert!(list2.is_empty(), "g5g6 must stalemate");
        assert_eq!(searcher.debug_qsearch(&mut parent), 0);
    }

    #[test]
    fn qsearch_checkmate_is_mate_not_stalemate() {
        init();
        let tt = TranspositionTable::with_mb(1);
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&tt, stop);
        // Black to move, in check (Qg7#) and with no legal move.
        let mut mated = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 1 1").unwrap();
        assert!(mated.in_check());
        let score = searcher.debug_qsearch(&mut mated);
        assert_eq!(score, -SCORE_MATE, "checkmate at ply 0 must be -MATE");
        // A quiet position must not be scored as a draw by the stalemate guard.
        let mut quiet = Position::from_fen(STARTPOS_FEN).unwrap();
        let s = searcher.debug_qsearch(&mut quiet);
        assert!(s.abs() < 200, "startpos qsearch should be a normal eval, got {s}");
    }

    #[test]
    fn is_legal_move_exact_parity_and_fuzz() {
        init();
        let fens = [STARTPOS_FEN, KIWIPETE, POS3, POS4, POS5];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut list = MoveList::new();
            generate_legal(&pos, &mut list);
            let mut legal_set = std::collections::HashSet::new();
            for &mv in list.as_slice() {
                assert!(pos.is_legal_move(mv), "false negative for {mv} in {fen}");
                legal_set.insert(mv.0);
            }
            // Deterministic fuzz covering 4096 random u16 encodings + all flag variants.
            let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ pos.hash;
            for _ in 0..4096 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let raw = (seed >> 48) as u16;
                let mv = Move(raw);
                assert_eq!(
                    pos.is_legal_move(mv),
                    legal_set.contains(&raw),
                    "is_legal_move mismatch on raw={raw:#x} ({mv}) in {fen}"
                );
            }
        }
    }

    #[test]
    fn see_ge_classic_tactical_cases() {
        init();
        // PxQ undefended -> winning (+950)
        let p1 = Position::from_fen("7k/8/8/3q4/4P3/8/8/7K w - - 0 1").unwrap();
        let m1 = p1.parse_uci_move("e4d5").unwrap();
        assert!(p1.see_ge(m1, 900));
        assert!(!p1.see_ge(m1, 1000));

        // QxP defended by P -> losing (-850)
        let p2 = Position::from_fen("7k/4p3/3p4/8/8/3Q4/8/7K w - - 0 1").unwrap();
        let m2 = p2.parse_uci_move("d3d6").unwrap();
        assert!(!p2.see_ge(m2, 0));
        assert!(!p2.see_ge(m2, -800));
        assert!(p2.see_ge(m2, -900));

        // X-ray rook battery: White Rd1 + Rd2 vs Black Rd6 + Rd8 -> Rd2xd6 Rd8xd6 Rd1xd6 (+500)
        let p3 = Position::from_fen("3r3k/8/3r4/8/8/8/3R4/3R3K w - - 0 1").unwrap();
        let m3 = p3.parse_uci_move("d2d6").unwrap();
        assert!(p3.see_ge(m3, 500));
        assert!(!p3.see_ge(m3, 501));

        // En passant capture winning a pawn (undefended)
        let p4 = Position::from_fen("7k/8/8/3pP3/8/8/8/7K w - d6 0 1").unwrap();
        let m4 = p4.parse_uci_move("e5d6").unwrap();
        assert!(p4.see_ge(m4, 100));
        assert!(!p4.see_ge(m4, 101));

        // King cannot recapture if square is defended by White rook
        let p5 = Position::from_fen("3k4/3p4/8/8/8/8/3R4/3RK3 w - - 0 1").unwrap();
        let m5 = p5.parse_uci_move("d2d7").unwrap();
        assert!(p5.see_ge(m5, 100));
    }

    #[test]
    fn corr_hist_residual_converges_without_overshoot() {
        init();
        let pos = Position::startpos();
        let mut hist = HistoryTables::new();
        let raw_eval = 0;
        let target = 80;
        let prev = Some((PieceType::Pawn, Square::parse("e5").unwrap()));
        for _ in 0..40 {
            let corrected = hist.correct_eval(&pos, raw_eval, prev);
            hist.update_corr_residual(&pos, prev, target, corrected, 8);
        }
        let final_eval = hist.correct_eval(&pos, raw_eval, prev);
        assert!(
            (final_eval - target).abs() <= 5,
            "residual corrhist did not converge: final={final_eval}, target={target}"
        );
    }
}
