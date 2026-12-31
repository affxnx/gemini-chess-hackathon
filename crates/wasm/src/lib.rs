//! Thin `wasm-bindgen` wrapper compiling `crates/engine` into WASM SIMD128
//! so visitors run the engine directly in their browser at `$0` server CPU cost.

use engine::meta::{ENGINE_AUTHOR, ENGINE_NAME, ENGINE_VERSION};
use engine::{
    attacks, generate_legal, perft, MoveList, Position, SearchLimits, Searcher, TranspositionTable,
};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct WasmEngine {
    pos: Position,
    tt: TranspositionTable,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        engine::init();
        Self {
            pos: Position::startpos(),
            tt: TranspositionTable::with_mb(8),
        }
    }

    pub fn engine_info(&self) -> String {
        format!(
            "{{\"name\":\"{}\",\"version\":\"{}\",\"author\":\"{}\",\"backend\":\"{}\"}}",
            ENGINE_NAME,
            ENGINE_VERSION,
            ENGINE_AUTHOR,
            attacks::backend_name()
        )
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
        let mut searcher = Searcher::new(&self.tt, stop);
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
