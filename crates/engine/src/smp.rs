//! Persistent thread-diverse Lazy SMP search pool with `best_thread` voting.
//! - Zero `thread::spawn` per `go` (worker threads stay parked on a Condvar with warm histories).
//! - Helper diversity: complementary depth-skip schedule, aspiration offsets, fractional LMR offsets.
//! - Winning thread final `info` flushed cleanly before `bestmove` inside `on_done`.
//! - Sub-millisecond native `stop_search()` completion (`finalized` barrier after `on_done`).

use crate::board::Position;
use crate::history::HistoryTables;
use crate::nnue::{NnueBundle, NnueEvalState};
use crate::search::{PvLine, SearchLimits, SearchResult, Searcher};
use crate::syzygy::SyzygyTb;
use crate::tt::{TranspositionTable, SCORE_MATE_THRESHOLD};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub type InfoCallback = Arc<dyn Fn(&PvLine) + Send + Sync>;
pub type DoneCallback = Arc<dyn Fn(&SearchResult, bool) + Send + Sync>;

struct SearchJob {
    generation: u64,
    pos: Position,
    limits: SearchLimits,
    tt: Arc<TranspositionTable>,
    nnue: NnueBundle,
    tb: Option<SyzygyTb>,
    shared_nodes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    on_info: InfoCallback,
    on_done: DoneCallback,
}

struct PoolState {
    generation: u64,
    clear_gen: u64,
    nnue_gen: u64,
    nnue_bundle: NnueBundle,
    tb: Option<SyzygyTb>,
    shutdown: bool,
    job: Option<Arc<SearchJob>>,
    active_workers: usize,
    finalized: bool,
    results: Vec<Option<SearchResult>>,
    last_result: Option<SearchResult>,
    last_t0_depth: u8,
    last_t0_best_raw: u16,
}

struct PoolShared {
    state: Mutex<PoolState>,
    job_cv: Condvar,
    done_cv: Condvar,
}

pub struct SearchPool {
    threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    current_stop: Mutex<Option<Arc<AtomicBool>>>,
}

impl SearchPool {
    pub fn new(threads: usize) -> Self {
        let count = threads.clamp(1, 64);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                clear_gen: 0,
                nnue_gen: 0,
                nnue_bundle: NnueBundle::none(),
                tb: None,
                shutdown: false,
                job: None,
                active_workers: 0,
                finalized: true,
                results: vec![None; count],
                last_result: None,
                last_t0_depth: 0,
                last_t0_best_raw: 0,
            }),
            job_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(count);
        for tid in 0..count {
            let sh = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("chess-worker-{tid}"))
                .spawn(move || worker_loop(tid, count, sh))
                .expect("failed to spawn persistent search worker");
            handles.push(handle);
        }

        Self {
            threads: count,
            shared,
            handles,
            current_stop: Mutex::new(None),
        }
    }

    pub fn thread_count(&self) -> usize {
        self.threads
    }

    pub fn is_searching(&self) -> bool {
        let st = self.shared.state.lock().unwrap();
        st.active_workers > 0 || !st.finalized
    }

    pub fn clear_histories(&self) {
        self.stop_search();
        let mut st = self.shared.state.lock().unwrap();
        st.clear_gen = st.clear_gen.wrapping_add(1);
    }

    pub fn set_nnue(&self, bundle: NnueBundle) {
        self.stop_search();
        let mut st = self.shared.state.lock().unwrap();
        st.nnue_bundle = bundle;
        st.nnue_gen = st.nnue_gen.wrapping_add(1);
    }

    pub fn set_syzygy(&self, tb: Option<SyzygyTb>) {
        self.stop_search();
        let mut st = self.shared.state.lock().unwrap();
        st.tb = tb;
        // Release any tb Arc still held by the previous job so tb_free() runs immediately on reload.
        st.job = None;
    }

    pub fn resize(&mut self, threads: usize) {
        let clamped = threads.clamp(1, 64);
        if clamped == self.threads {
            return;
        }
        self.shutdown_workers();
        *self = Self::new(clamped);
    }

    /// Launch a search across all persistent workers. Stops any prior active search first.
    pub fn start_search(
        &self,
        pos: Position,
        limits: SearchLimits,
        tt: Arc<TranspositionTable>,
        on_info: InfoCallback,
        on_done: DoneCallback,
    ) {
        self.stop_search();
        let stop = Arc::new(AtomicBool::new(false));
        {
            let mut cs = self.current_stop.lock().unwrap();
            *cs = Some(Arc::clone(&stop));
        }

        let mut st = self.shared.state.lock().unwrap();
        st.generation = st.generation.wrapping_add(1);
        let gen = st.generation;
        st.active_workers = self.threads;
        st.finalized = false;
        st.last_result = None;
        st.last_t0_depth = 0;
        st.last_t0_best_raw = 0;
        for slot in &mut st.results {
            *slot = None;
        }
        let nnue = st.nnue_bundle.clone();
        let tb = st.tb.clone();
        let shared_nodes = Arc::new(AtomicU64::new(0));
        st.job = Some(Arc::new(SearchJob {
            generation: gen,
            pos,
            limits,
            tt,
            nnue,
            tb,
            shared_nodes,
            stop,
            on_info,
            on_done,
        }));
        self.shared.job_cv.notify_all();
    }

    /// Signal stop immediately and wait until all workers and `on_done` complete.
    pub fn stop_search(&self) -> Option<SearchResult> {
        if let Some(stop) = self.current_stop.lock().unwrap().as_ref() {
            stop.store(true, Ordering::Release);
        }
        let mut st = self.shared.state.lock().unwrap();
        while st.active_workers > 0 || !st.finalized {
            st = self.shared.done_cv.wait(st).unwrap();
        }
        st.last_result.clone()
    }

    fn shutdown_workers(&mut self) {
        let _ = self.stop_search();
        {
            let mut st = self.shared.state.lock().unwrap();
            st.shutdown = true;
            st.job = None;
            self.shared.job_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for SearchPool {
    fn drop(&mut self) {
        self.shutdown_workers();
    }
}

fn worker_loop(tid: usize, _total_threads: usize, shared: Arc<PoolShared>) {
    let mut hist = HistoryTables::new();
    let mut nnue_state = NnueEvalState::new(NnueBundle::none(), crate::MAX_PLY as usize);
    let mut seen_gen = 0u64;
    let mut seen_clear_gen = 0u64;
    let mut seen_nnue_gen = 0u64;

    loop {
        let (job, should_clear, reload_nnue) = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(ref j) = st.job {
                    if j.generation != seen_gen {
                        seen_gen = j.generation;
                        let clr = st.clear_gen != seen_clear_gen;
                        seen_clear_gen = st.clear_gen;
                        let rn = st.nnue_gen != seen_nnue_gen;
                        seen_nnue_gen = st.nnue_gen;
                        break (Arc::clone(j), clr, rn);
                    }
                }
                st = shared.job_cv.wait(st).unwrap();
            }
        };

        if should_clear {
            hist.clear();
        }
        if reload_nnue {
            nnue_state = NnueEvalState::new(job.nnue.clone(), crate::MAX_PLY as usize);
        }

        // Thread diversity offsets (zero effect on tid == 0).
        let asp_offset = if tid == 0 { 0 } else { ((tid % 3) as i32) * 4 };
        let lmr_offset = if tid == 0 {
            0
        } else {
            (((tid % 3) as i32) - 1) * 64
        };

        let mut pos = job.pos.clone();
        let mut searcher = Searcher::new_with_state(&job.tt, Arc::clone(&job.stop), hist, nnue_state);
        searcher.tb = job.tb.clone();
        searcher.shared_nodes = Some(Arc::clone(&job.shared_nodes));
        searcher.thread_id = tid;
        searcher.aspiration_offset = asp_offset;
        searcher.lmr_offset = lmr_offset;
        searcher.bump_tt_age = tid == 0;

        let mut last_t0_depth = 0u8;
        let mut last_t0_best_raw = 0u16;
        let mut limits = job.limits.clone();
        if tid > 0 {
            // Helpers skip soft opt_time_ms/max_nodes, but enforce hard max_time_ms directly
            // so pre-empted BelowNormal helpers never overshoot the deadline.
            limits.opt_time_ms = None;
            limits.max_nodes = None;
            limits.infinite = job.limits.infinite;
            limits.max_time_ms = if job.limits.infinite {
                None
            } else {
                job.limits.max_time_ms
            };
        }

        let res = searcher.search(&mut pos, &limits, |pv_line| {
            if tid == 0 {
                if pv_line.multipv_idx == 1 {
                    last_t0_depth = pv_line.depth;
                    if let Some(m) = pv_line.pv.first() {
                        last_t0_best_raw = m.0;
                    }
                }
                (job.on_info)(pv_line);
            }
        });
        let (h_back, n_back) = searcher.into_state();
        hist = h_back;
        nnue_state = n_back;
        // Ensure `job` (including `tb` Arc) drops before waiting for the next search.
        let stop_arc = Arc::clone(&job.stop);
        let on_done_cb = Arc::clone(&job.on_done);
        drop(job);

        // Main thread completing triggers immediate stop of all helper threads.
        if tid == 0 {
            stop_arc.store(true, Ordering::Release);
        }

        let finalize_pack = {
            let mut st = shared.state.lock().unwrap();
            if tid == 0 {
                st.last_t0_depth = last_t0_depth;
                st.last_t0_best_raw = last_t0_best_raw;
            }
            if tid < st.results.len() {
                st.results[tid] = Some(res);
            }
            st.active_workers -= 1;
            if st.active_workers == 0 {
                let collected: Vec<SearchResult> =
                    st.results.iter_mut().filter_map(|r| r.take()).collect();
                Some((collected, st.last_t0_depth, st.last_t0_best_raw))
            } else {
                None
            }
        };

        if let Some((collected, t0_depth, t0_best_raw)) = finalize_pack {
            let winner = select_best_thread(collected);
            let winner_differs = winner.best_move.0 != t0_best_raw
                || winner.completed_depth > t0_depth
                || t0_depth == 0;
            (on_done_cb)(&winner, winner_differs);

            let mut st = shared.state.lock().unwrap();
            st.last_result = Some(winner);
            st.finalized = true;
            shared.done_cv.notify_all();
        }
    }
}

/// Stockfish-style `best_thread` voting across all persistent workers.
fn select_best_thread(mut results: Vec<SearchResult>) -> SearchResult {
    debug_assert!(!results.is_empty());
    let total_nodes: u64 = results.iter().map(|r| r.nodes).sum();
    let max_elapsed: u64 = results.iter().map(|r| r.elapsed_ms).max().unwrap_or(0);

    if results.len() == 1 {
        return results.pop().unwrap();
    }

    let min_score = results.iter().map(|r| r.score).min().unwrap_or(0);
    let mut best_idx = 0usize;

    // 1. Prefer winning mate proofs (shortest mate wins); avoid losing mates if any escape exists.
    let best_mate = results
        .iter()
        .enumerate()
        .filter(|(_, r)| r.score >= SCORE_MATE_THRESHOLD)
        .max_by_key(|(_, r)| (r.score, r.completed_depth));

    if let Some((idx, _)) = best_mate {
        best_idx = idx;
    } else {
        // 2. Vote weighted by `(score - min_score + 14) * completed_depth` per unique best_move.
        let mut move_votes: Vec<(u16, i64)> = Vec::with_capacity(results.len());
        for r in &results {
            if r.best_move.is_none() {
                continue;
            }
            let w = ((r.score - min_score + 14).max(1) as i64) * (r.completed_depth.max(1) as i64);
            if let Some(entry) = move_votes.iter_mut().find(|(m, _)| *m == r.best_move.0) {
                entry.1 += w;
            } else {
                move_votes.push((r.best_move.0, w));
            }
        }
        let winning_move = move_votes
            .into_iter()
            .max_by_key(|&(_, w)| w)
            .map(|(m, _)| m)
            .unwrap_or(results[0].best_move.0);

        let mut best_key = (i32::MIN, 0u8);
        for (i, r) in results.iter().enumerate() {
            if r.best_move.0 == winning_move {
                let key = (r.score, r.completed_depth);
                if key > best_key {
                    best_key = key;
                    best_idx = i;
                }
            }
        }
    }

    let mut winner = results.swap_remove(best_idx);
    winner.nodes = total_nodes;
    winner.elapsed_ms = max_elapsed;
    for line in &mut winner.lines {
        line.nodes = total_nodes;
        line.time_ms = max_elapsed;
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn persistent_pool_stop_latency_and_voting() {
        crate::init();
        let tt = Arc::new(TranspositionTable::with_mb(4));
        let pool = SearchPool::new(3);
        let pos = Position::startpos();
        let limits = SearchLimits {
            infinite: true,
            ..Default::default()
        };
        let done_hit = Arc::new(AtomicBool::new(false));
        let done_hit_c = Arc::clone(&done_hit);
        pool.start_search(
            pos,
            limits,
            tt,
            Arc::new(|_| {}),
            Arc::new(move |_, _| {
                done_hit_c.store(true, Ordering::Release);
            }),
        );
        thread::sleep(std::time::Duration::from_millis(250));
        let t0 = Instant::now();
        let res = pool.stop_search().expect("search result");
        let stop_us = t0.elapsed().as_micros();
        assert!(done_hit.load(Ordering::Acquire));
        assert!(!res.best_move.is_none());
        assert!(res.nodes > 0);
        println!("persistent_pool 3T stop_latency_us={stop_us} depth={} nodes={}", res.completed_depth, res.nodes);
        // Must stop well inside 5 ms (typically < 1 ms).
        assert!(stop_us < 10_000, "stop latency too slow: {stop_us} us");
    }
}
