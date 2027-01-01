//! Thin `wasm-bindgen` wrapper compiling `crates/engine` into WASM SIMD128
//! (with browser-loadable FastNet/BigNet NNUE weights) at `$0` server CPU cost.

use engine::meta::{ENGINE_AUTHOR, ENGINE_NAME, ENGINE_VERSION};
use engine::nnue::simd_backend_name;
use engine::{
    attacks, generate_legal, perft, BigNet, FastNet, MoveList, NnueBundle, Position, SearchLimits,
    Searcher, TranspositionTable,
};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmEngine {
    pos: Position,
    tt: TranspositionTable,
    nnue: NnueBundle,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        engine::init();
        Self {
            pos: Position::startpos(),
            tt: TranspositionTable::with_mb(8),
            nnue: NnueBundle::none(),
        }
    }

    pub fn engine_info(&self) -> String {
        format!(
            "{{\"name\":\"{}\",\"version\":\"{}\",\"author\":\"{}\",\"backend\":\"{}\",\"nnue_simd\":\"{}\",\"nnue_big\":{},\"nnue_fast\":{}}}",
            ENGINE_NAME,
            ENGINE_VERSION,
            ENGINE_AUTHOR,
            attacks::backend_name(),
            simd_backend_name(),
            self.nnue.big.is_some(),
            self.nnue.fast.is_some()
        )
    }

    pub fn load_fast_nnue(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let net = FastNet::from_bytes(bytes.to_vec()).map_err(|e| JsValue::from_str(&e))?;
        self.nnue.fast = Some(Arc::new(net));
        Ok(())
    }

    pub fn load_big_nnue(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let net = BigNet::from_bytes(bytes.to_vec()).map_err(|e| JsValue::from_str(&e))?;
        self.nnue.big = Some(Arc::new(net));
        Ok(())
    }

    pub fn set_dual_net_threshold(&mut self, threshold: i32) {
        self.nnue.dual_threshold = threshold.clamp(0, 2000);
    }

    pub fn set_fen(&mut self, fen: &str) -> Result<(), JsValue> {
        self.pos = Position::from_fen(fen).map_err(|e| JsValue::from_str(&e))?;
        Ok(())
    }

    pub fn get_fen(&self) -> String {
        self.pos.to_fen()
    }

    pub fn apply_uci_move(&mut self, uci: &str) -> bool {
        if let Some(mv) = self.pos.parse_uci_move(uci) {
            self.pos.make_move(mv);
            true
        } else {
            false
        }
    }

    pub fn legal_moves_uci(&self) -> String {
        let mut list = MoveList::new();
        generate_legal(&self.pos, &mut list);
        let items: Vec<String> = list
            .as_slice()
            .iter()
            .map(|m| format!("\"{}\"", m.to_uci()))
            .collect();
        format!("[{}]", items.join(","))
    }

    pub fn perft(&mut self, depth: u32) -> f64 {
        let mut p = self.pos.clone();
        perft(&mut p, depth) as f64
    }

    pub fn search_depth(&mut self, depth: u8, multipv: usize) -> String {
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new_with_nnue(&self.tt, stop, self.nnue.clone());
        let limits = SearchLimits {
            max_depth: depth.max(1).min(32),
            multipv: multipv.max(1).min(16),
            ..Default::default()
        };
        let mut p = self.pos.clone();
        let res = searcher.search(&mut p, &limits, |_| {});
        let pv = res
            .lines
            .first()
            .map(|l| {
                l.pv.iter()
                    .map(|m| format!("\"{}\"", m.to_uci()))
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        format!(
            "{{\"bestmove\":\"{}\",\"depth\":{},\"score_cp\":{},\"nodes\":{},\"pv\":[{}]}}",
            res.best_move.to_uci(),
            res.completed_depth,
            res.score,
            res.nodes,
            pv
        )
    }
}

impl Default for WasmEngine {
    fn default() -> Self {
        Self::new()
    }
}
