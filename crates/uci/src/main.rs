//! Native Skylake UCI executable with persistent thread-diverse Lazy SMP (`Threads=3` default),
//! Win32 lazy-commit/idle-decommit TT, `BelowNormal` priority, strict `AutoStopStability=0`,
//! soft/hard Node-Fraction time management, and `< 1 ms` stop responsiveness.

mod win32_mem;

use engine::meta::{ENGINE_AUTHOR, ENGINE_NAME, ENGINE_VERSION};
use engine::{
    attacks, divide, perft, Position, SearchLimits, SearchPool, TranspositionTable, STARTPOS_FEN,
};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_HASH_MB: usize = 64;
const DEFAULT_THREADS: usize = 3;
const DEFAULT_MULTIPV: usize = 1;
const DEFAULT_IDLE_DECOMMIT_SEC: u64 = 15;
const DEFAULT_AUTO_STOP_STABILITY: u8 = 0;
const DEFAULT_MOVE_OVERHEAD_MS: u64 = 50;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn create_tt(mb: usize) -> Arc<TranspositionTable> {
    #[cfg(windows)]
    {
        match win32_mem::VirtualAllocTTStorage::new_mb(mb) {
            Ok(storage) => return Arc::new(TranspositionTable::with_storage(Box::new(storage))),
            Err(e) => eprintln!("info string warning: Win32 VirtualAlloc failed ({e}), using heap"),
        }
    }
    Arc::new(TranspositionTable::with_mb(mb))
}

#[derive(Clone)]
struct UciOptions {
    hash_mb: usize,
    threads: usize,
    multipv: usize,
    syzygy_path: String,
    idle_decommit_sec: u64,
    auto_stop_stability: u8,
    move_overhead_ms: u64,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            hash_mb: DEFAULT_HASH_MB,
            threads: DEFAULT_THREADS,
            multipv: DEFAULT_MULTIPV,
            syzygy_path: String::new(),
            idle_decommit_sec: DEFAULT_IDLE_DECOMMIT_SEC,
            auto_stop_stability: DEFAULT_AUTO_STOP_STABILITY,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
        }
    }
}

struct SharedState {
    tt: Mutex<Arc<TranspositionTable>>,
    searching: AtomicBool,
    last_activity_ms: AtomicU64,
    idle_decommit_sec: AtomicU64,
    quit_flag: AtomicBool,
    tt_lifecycle: Mutex<()>,
}

fn compute_time_budgets(
    pos: &Position,
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: Option<u64>,
    binc: Option<u64>,
    movestogo: Option<u64>,
    overhead_ms: u64,
) -> Option<(u64, u64)> {
    let (time, inc) = if pos.side == engine::Color::White {
        (wtime?, winc.unwrap_or(0))
    } else {
        (btime?, binc.unwrap_or(0))
    };
    let usable = time.saturating_sub(overhead_ms);
    if usable <= 2 {
        return Some((1, 1));
    }
    let div = movestogo.unwrap_or(30).max(1);
    let safe_opt_cap = (usable * 35 / 100).max(1);
    let safe_max_cap = (usable * 50 / 100).max(safe_opt_cap);
    let opt = (usable / div)
        .saturating_add((inc * 3) / 4)
        .min(safe_opt_cap)
        .max(1);
    let max_ms = (opt * 2).min(safe_max_cap).max(opt);
    Some((opt, max_ms))
}

fn parse_go_limits(
    tokens: &[&str],
    pos: &Position,
    opts: &UciOptions,
) -> (SearchLimits, Option<u32>) {
    let mut limits = SearchLimits {
        multipv: opts.multipv,
        auto_stop_stability: opts.auto_stop_stability,
        ..Default::default()
    };
    let mut wtime = None;
    let mut btime = None;
    let mut winc = None;
    let mut binc = None;
    let mut movestogo = None;
    let mut movetime = None;
    let mut perft_depth = None;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "infinite" => limits.infinite = true,
            "depth" if i + 1 < tokens.len() => {
                i += 1;
                if let Ok(d) = tokens[i].parse::<u8>() {
                    limits.max_depth = d.max(1);
                }
            }
            "nodes" if i + 1 < tokens.len() => {
                i += 1;
                if let Ok(n) = tokens[i].parse::<u64>() {
                    limits.max_nodes = Some(n);
                }
            }
            "movetime" if i + 1 < tokens.len() => {
                i += 1;
                if let Ok(ms) = tokens[i].parse::<u64>() {
                    movetime = Some(ms.saturating_sub(opts.move_overhead_ms).max(1));
                }
            }
            "wtime" if i + 1 < tokens.len() => {
                i += 1;
                wtime = tokens[i].parse::<u64>().ok();
            }
            "btime" if i + 1 < tokens.len() => {
                i += 1;
                btime = tokens[i].parse::<u64>().ok();
            }
            "winc" if i + 1 < tokens.len() => {
                i += 1;
                winc = tokens[i].parse::<u64>().ok();
            }
            "binc" if i + 1 < tokens.len() => {
                i += 1;
                binc = tokens[i].parse::<u64>().ok();
            }
            "movestogo" if i + 1 < tokens.len() => {
                i += 1;
                movestogo = tokens[i].parse::<u64>().ok();
            }
            "perft" if i + 1 < tokens.len() => {
                i += 1;
                perft_depth = tokens[i].parse::<u32>().ok();
            }
            _ => {}
        }
        i += 1;
    }

    if !limits.infinite {
        if let Some(mt) = movetime {
            limits.opt_time_ms = Some(mt);
            limits.max_time_ms = Some(mt);
        } else if wtime.is_some() || btime.is_some() {
            if let Some((opt, max_ms)) =
                compute_time_budgets(pos, wtime, btime, winc, binc, movestogo, opts.move_overhead_ms)
            {
                limits.opt_time_ms = Some(opt);
                limits.max_time_ms = Some(max_ms);
            }
        }
    }

    (limits, perft_depth)
}

fn handle_position(tokens: &[&str], pos: &mut Position) {
    if tokens.is_empty() {
        return;
    }
    let mut idx = 0;
    let new_pos = if tokens[0] == "startpos" {
        idx = 1;
        Ok(Position::startpos())
    } else if tokens[0] == "fen" {
        idx = 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        Position::from_fen(&fen_parts.join(" "))
    } else {
        Err("expected startpos or fen".to_string())
    };

    match new_pos {
        Ok(p) => *pos = p,
        Err(e) => {
            println!("info string invalid position: {e}");
            let _ = io::stdout().flush();
            return;
        }
    }

    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            let uci = tokens[idx];
            if let Some(mv) = pos.parse_uci_move(uci) {
                pos.make_move(mv);
            } else {
                println!("info string illegal move ignored: {uci}");
                let _ = io::stdout().flush();
                break;
            }
            idx += 1;
        }
    }
}

fn main() {
    let _ = win32_mem::set_below_normal_priority();
    engine::init();

    let mut opts = UciOptions::default();
    let mut pos = Position::startpos();
    let mut pool = SearchPool::new(opts.threads);

    let shared = Arc::new(SharedState {
        tt: Mutex::new(create_tt(opts.hash_mb)),
        searching: AtomicBool::new(false),
        last_activity_ms: AtomicU64::new(now_ms()),
        idle_decommit_sec: AtomicU64::new(opts.idle_decommit_sec),
        quit_flag: AtomicBool::new(false),
        tt_lifecycle: Mutex::new(()),
    });

    let (watchdog_tx, watchdog_rx) = mpsc::channel::<()>();
    let wd_shared = Arc::clone(&shared);
    let watchdog = thread::spawn(move || loop {
        match watchdog_rx.recv_timeout(Duration::from_secs(1)) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if wd_shared.quit_flag.load(Ordering::Acquire) {
            break;
        }
        let sec = wd_shared.idle_decommit_sec.load(Ordering::Relaxed);
        if sec == 0 || wd_shared.searching.load(Ordering::Acquire) {
            continue;
        }
        let elapsed_ms = now_ms().saturating_sub(wd_shared.last_activity_ms.load(Ordering::Relaxed));
        if elapsed_ms >= sec * 1000 {
            if let Ok(_guard) = wd_shared.tt_lifecycle.try_lock() {
                if !wd_shared.searching.load(Ordering::Acquire) {
                    if let Ok(tt) = wd_shared.tt.lock() {
                        if tt.is_committed() {
                            tt.decommit();
                        }
                    }
                }
            }
        }
    });

    let stdin = io::stdin();
    let mut line = String::new();

    loop {
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                println!("id name {ENGINE_NAME} {ENGINE_VERSION}");
                println!("id author {ENGINE_AUTHOR}");
                println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max 4096");
                println!("option name Threads type spin default {DEFAULT_THREADS} min 1 max 64");
                println!("option name MultiPV type spin default {DEFAULT_MULTIPV} min 1 max 256");
                println!("option name SyzygyPath type string default <empty>");
                println!(
                    "option name IdleDecommitSec type spin default {DEFAULT_IDLE_DECOMMIT_SEC} min 0 max 3600"
                );
                println!(
                    "option name AutoStopStability type spin default {DEFAULT_AUTO_STOP_STABILITY} min 0 max 100"
                );
                println!(
                    "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min 0 max 5000"
                );
                println!("info string backend {}", attacks::backend_name());
                println!("uciok");
                let _ = io::stdout().flush();
            }
            "isready" => {
                println!("readyok");
                let _ = io::stdout().flush();
            }
            "setoption" => {
                let mut name_parts = Vec::new();
                let mut val_parts = Vec::new();
                let mut mode = 0u8;
                for &t in &tokens[1..] {
                    if t.eq_ignore_ascii_case("name") {
                        mode = 1;
                    } else if t.eq_ignore_ascii_case("value") {
                        mode = 2;
                    } else if mode == 1 {
                        name_parts.push(t);
                    } else if mode == 2 {
                        val_parts.push(t);
                    }
                }
                let name = name_parts.join(" ").to_ascii_lowercase();
                let val = val_parts.join(" ");
                match name.as_str() {
                    "hash" => {
                        if let Ok(mb) = val.parse::<usize>() {
                            pool.stop_search();
                            let clamped = mb.clamp(1, 4096);
                            opts.hash_mb = clamped;
                            let _guard = shared.tt_lifecycle.lock().unwrap();
                            *shared.tt.lock().unwrap() = create_tt(clamped);
                            shared.last_activity_ms.store(now_ms(), Ordering::Relaxed);
                        }
                    }
                    "threads" => {
                        if let Ok(t) = val.parse::<usize>() {
                            let clamped = t.clamp(1, 64);
                            opts.threads = clamped;
                            pool.resize(clamped);
                        }
                    }
                    "multipv" => {
                        if let Ok(m) = val.parse::<usize>() {
                            opts.multipv = m.clamp(1, 256);
                        }
                    }
                    "syzygypath" => {
                        opts.syzygy_path = if val == "<empty>" { String::new() } else { val };
                    }
                    "idledecommitsec" => {
                        if let Ok(s) = val.parse::<u64>() {
                            let clamped = s.min(3600);
                            opts.idle_decommit_sec = clamped;
                            shared.idle_decommit_sec.store(clamped, Ordering::Relaxed);
                        }
                    }
                    "autostopstability" => {
                        if let Ok(s) = val.parse::<u8>() {
                            opts.auto_stop_stability = s.min(100);
                        }
                    }
                    "move overhead" => {
                        if let Ok(m) = val.parse::<u64>() {
                            opts.move_overhead_ms = m.min(5000);
                        }
                    }
                    _ => {}
                }
            }
            "ucinewgame" => {
                pool.stop_search();
                pool.clear_histories();
                let _guard = shared.tt_lifecycle.lock().unwrap();
                shared.tt.lock().unwrap().clear();
                shared.last_activity_ms.store(now_ms(), Ordering::Relaxed);
            }
            "position" => {
                handle_position(&tokens[1..], &mut pos);
            }
            "go" => {
                pool.stop_search();
                let (limits, perft_depth) = parse_go_limits(&tokens[1..], &pos, &opts);
                if let Some(d) = perft_depth {
                    let start = Instant::now();
                    let mut p = pos.clone();
                    let rows = divide(&mut p, d);
                    let mut total = 0u64;
                    for (mv, count) in rows {
                        println!("{}: {}", mv.to_uci(), count);
                        total += count;
                    }
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    let mnps = if ms > 0.0 {
                        (total as f64) / (ms * 1000.0)
                    } else {
                        0.0
                    };
                    println!("\nNodes searched: {total} ({ms:.2} ms, {mnps:.2} MNPS)");
                    let _ = io::stdout().flush();
                    continue;
                }

                let tt_arc = {
                    let _guard = shared.tt_lifecycle.lock().unwrap();
                    shared.searching.store(true, Ordering::Release);
                    let tt = Arc::clone(&shared.tt.lock().unwrap());
                    let _ = tt.ensure_committed();
                    tt
                };

                let sh_done = Arc::clone(&shared);
                let on_info = Arc::new(|pv_line: &engine::PvLine| {
                    let mut out = io::stdout().lock();
                    let _ = writeln!(out, "{}", pv_line.format_uci());
                    let _ = out.flush();
                });
                let on_done = Arc::new(move |winner: &engine::SearchResult, emit_winner_info: bool| {
                    {
                        let mut out = io::stdout().lock();
                        if emit_winner_info {
                            for line in &winner.lines {
                                let _ = writeln!(out, "{}", line.format_uci());
                            }
                        }
                        let _ = writeln!(out, "bestmove {}", winner.best_move.to_uci());
                        let _ = out.flush();
                    }
                    sh_done.last_activity_ms.store(now_ms(), Ordering::Relaxed);
                    sh_done.searching.store(false, Ordering::Release);
                });

                pool.start_search(pos.clone(), limits, tt_arc, on_info, on_done);
            }
            "stop" => {
                pool.stop_search();
            }
            "d" => {
                print!("{}", pos.debug_diagram());
                let _ = io::stdout().flush();
            }
            "bench" => {
                let start = Instant::now();
                let mut sp = Position::from_fen(STARTPOS_FEN).unwrap();
                let n1 = perft(&mut sp, 5);
                let mut kp = Position::from_fen(
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                )
                .unwrap();
                let n2 = perft(&mut kp, 4);
                let total = n1 + n2;
                let secs = start.elapsed().as_secs_f64();
                let mnps = if secs > 0.0 {
                    (total as f64) / (secs * 1_000_000.0)
                } else {
                    0.0
                };
                println!(
                    "info string bench backend={} nodes={} time_ms={:.2} mnps={:.2}",
                    attacks::backend_name(),
                    total,
                    secs * 1000.0,
                    mnps
                );
                let _ = io::stdout().flush();
            }
            "quit" => {
                pool.stop_search();
                shared.quit_flag.store(true, Ordering::Release);
                break;
            }
            _ => {}
        }
    }

    pool.stop_search();
    shared.quit_flag.store(true, Ordering::Release);
    let _ = watchdog_tx.send(());
    let _ = watchdog.join();
}
