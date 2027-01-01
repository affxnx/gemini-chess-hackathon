//! Native Skylake UCI executable with persistent thread-diverse Lazy SMP (`Threads=3` default),
//! zero-copy `MapViewOfFile` Dual-Net NNUE (`EvalFile`, `FastEvalFile`, `DualNetThreshold`),
//! Win32 lazy-commit/idle-decommit TT, `BelowNormal` priority, strict `AutoStopStability=0`,
//! soft/hard Node-Fraction time management, `< 1 ms` stop responsiveness, and `datagen` CLI.

mod win32_mem;

use engine::datagen::{run_datagen, DatagenConfig};
use engine::meta::{ENGINE_AUTHOR, ENGINE_NAME, ENGINE_VERSION};
use engine::nnue::simd_backend_name;
use engine::{
    attacks, divide, perft, BigNet, FastNet, NnueBundle, Position, SearchLimits, SearchPool,
    SyzygyTb, TranspositionTable, STARTPOS_FEN,
};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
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
const DEFAULT_DUAL_NET_THRESHOLD: i32 = 0;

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

fn load_big_net(path: &Path) -> Result<Arc<BigNet>, String> {
    #[cfg(windows)]
    {
        let mapped = win32_mem::MappedFile::open(path)?;
        return BigNet::from_storage(Box::new(mapped)).map(Arc::new);
    }
    #[cfg(not(windows))]
    {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        BigNet::from_bytes(bytes).map(Arc::new)
    }
}

fn load_fast_net(path: &Path) -> Result<Arc<FastNet>, String> {
    #[cfg(windows)]
    {
        let mapped = win32_mem::MappedFile::open(path)?;
        return FastNet::from_storage(Box::new(mapped)).map(Arc::new);
    }
    #[cfg(not(windows))]
    {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        FastNet::from_bytes(bytes).map(Arc::new)
    }
}

fn exe_sibling(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let p = exe.parent()?.join(name);
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn try_autoload_nnue() -> (NnueBundle, String, String) {
    let mut bundle = NnueBundle::none();
    let mut big_path_str = String::new();
    let mut fast_path_str = String::new();
    if let Some(p) = exe_sibling("nnue_big.bin") {
        if let Ok(net) = load_big_net(&p) {
            big_path_str = p.display().to_string();
            bundle.big = Some(net);
        }
    }
    if let Some(p) = exe_sibling("nnue_fast.bin") {
        if let Ok(net) = load_fast_net(&p) {
            fast_path_str = p.display().to_string();
            bundle.fast = Some(net);
        }
    }
    (bundle, big_path_str, fast_path_str)
}

#[derive(Clone)]
struct UciOptions {
    hash_mb: usize,
    threads: usize,
    multipv: usize,
    syzygy_path: String,
    eval_file: String,
    fast_eval_file: String,
    dual_net_threshold: i32,
    idle_decommit_sec: u64,
    auto_stop_stability: u8,
    move_overhead_ms: u64,
    tune: engine::TuneParams,
    bench_stats: bool,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            hash_mb: DEFAULT_HASH_MB,
            threads: DEFAULT_THREADS,
            multipv: DEFAULT_MULTIPV,
            syzygy_path: String::new(),
            eval_file: String::new(),
            fast_eval_file: String::new(),
            dual_net_threshold: DEFAULT_DUAL_NET_THRESHOLD,
            idle_decommit_sec: DEFAULT_IDLE_DECOMMIT_SEC,
            auto_stop_stability: DEFAULT_AUTO_STOP_STABILITY,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            tune: engine::TuneParams::default(),
            bench_stats: false,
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

/// Drop every cached search artefact that was derived from the previous network / eval scale.
///
/// NNUE-derived TT bounds, correction histories and history tables are stale the instant the
/// evaluation function changes: a persistent process that swaps `EvalFile`, `FastEvalFile`,
/// `DualNetThreshold` or `EvalScale` must behave exactly like a fresh process configured with
/// the new evaluation (correctness audit, 2027-01-01).
fn invalidate_eval_caches(pool: &SearchPool, shared: &SharedState) {
    pool.stop_search();
    pool.clear_histories();
    let _guard = shared.tt_lifecycle.lock().unwrap();
    shared.tt.lock().unwrap().clear();
    shared.last_activity_ms.store(now_ms(), Ordering::Relaxed);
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
    // Reverted to the v02e pacing (flat 30 moves-to-go, 35%/50% caps, 2x max multiplier).
    // Measured 2027-01-01: the widening 49->22 divisor + 40%/55% caps (`v03b`..`v03d`) reached a
    // LOWER depth per move than v02e in 15+0.15 games (17.30 vs 17.81 early, 16.79 vs 17.02 late)
    // even though it left more clock on the board; v02e's flat pacing converts better.
    let div = movestogo.unwrap_or(30).max(1);
    let safe_opt_cap = (usable * 35 / 100).max(1);
    let safe_max_cap = (usable * 50 / 100).max(safe_opt_cap);
    let max_mult = 2u64;
    let opt = (usable / div)
        .saturating_add((inc * 3) / 4)
        .min(safe_opt_cap)
        .max(1);
    let max_ms = (opt * max_mult).min(safe_max_cap).max(opt);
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

    limits.tune = opts.tune;
    limits.bench_stats = opts.bench_stats;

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

fn handle_datagen_cli(args: &[String]) {
    let mut out_path = String::from("selfplay.bullet");
    let mut games = 100usize;
    let mut nodes = 5000u64;
    let mut threads = DEFAULT_THREADS;
    let mut openings_path = String::new();
    let mut eval_file = String::new();
    let mut fast_file = String::new();
    let mut dual_threshold = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                i += 1;
                out_path = args[i].clone();
            }
            "--games" if i + 1 < args.len() => {
                i += 1;
                games = args[i].parse().unwrap_or(games);
            }
            "--nodes" if i + 1 < args.len() => {
                i += 1;
                nodes = args[i].parse().unwrap_or(nodes);
            }
            "--threads" if i + 1 < args.len() => {
                i += 1;
                threads = args[i].parse().unwrap_or(threads);
            }
            "--openings" if i + 1 < args.len() => {
                i += 1;
                openings_path = args[i].clone();
            }
            "--eval" if i + 1 < args.len() => {
                i += 1;
                eval_file = args[i].clone();
            }
            "--fast-eval" if i + 1 < args.len() => {
                i += 1;
                fast_file = args[i].clone();
            }
            "--dual-threshold" if i + 1 < args.len() => {
                i += 1;
                dual_threshold = args[i].parse().unwrap_or(0);
            }
            _ => {}
        }
        i += 1;
    }

    let mut nnue = try_autoload_nnue().0;
    nnue.dual_threshold = dual_threshold;
    if !eval_file.is_empty() {
        match load_big_net(Path::new(&eval_file)) {
            Ok(n) => nnue.big = Some(n),
            Err(e) => {
                eprintln!("datagen error loading big net: {e}");
                std::process::exit(1);
            }
        }
    }
    if !fast_file.is_empty() {
        match load_fast_net(Path::new(&fast_file)) {
            Ok(n) => nnue.fast = Some(n),
            Err(e) => {
                eprintln!("datagen error loading fast net: {e}");
                std::process::exit(1);
            }
        }
    }

    let openings = if !openings_path.is_empty() {
        std::fs::read_to_string(&openings_path)
            .map(|txt| {
                txt.lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let t0 = Instant::now();
    match run_datagen(DatagenConfig {
        games,
        nodes_per_move: nodes,
        threads,
        openings,
        out_path: out_path.clone(),
        nnue,
    }) {
        Ok((g, pos_count)) => {
            let secs = t0.elapsed().as_secs_f64();
            let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            println!(
                "datagen complete: games={g} unique_positions={pos_count} bytes={bytes} elapsed_s={secs:.2} out={out_path}"
            );
        }
        Err(e) => {
            eprintln!("datagen failed: {e}");
            std::process::exit(1);
        }
    }
}

/// Persist any panic to `panic.log` (cwd) before the process aborts.
/// A crash in a match is otherwise invisible: `panic = "abort"` kills the
/// process and fastchess only reports "disconnects".
fn install_crash_hook() {
    std::panic::set_hook(Box::new(|info| {
        use std::io::Write as _;
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic payload".to_string());
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "?".to_string());
        let line = format!("PANIC at {loc}: {payload}\n");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("panic.log")
        {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
        let _ = std::io::stderr().write_all(line.as_bytes());
    }));
}

fn main() {
    install_crash_hook();
    let _ = win32_mem::set_below_normal_priority();
    engine::init();

    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "datagen" {
        handle_datagen_cli(&args[2..]);
        return;
    }

    let mut opts = UciOptions::default();
    let (mut nnue_bundle, auto_big, auto_fast) = try_autoload_nnue();
    opts.eval_file = auto_big;
    opts.fast_eval_file = auto_fast;
    let mut active_tb: Option<SyzygyTb> = None;

    let mut pos = Position::startpos();
    let mut pool = SearchPool::new(opts.threads);
    if !nnue_bundle.is_empty() {
        pool.set_nnue(nnue_bundle.clone());
    }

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
        let trimmed = line.trim().trim_start_matches('\u{feff}');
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
                println!("option name EvalFile type string default <empty>");
                println!("option name FastEvalFile type string default <empty>");
                println!(
                    "option name DualNetThreshold type spin default {DEFAULT_DUAL_NET_THRESHOLD} min 0 max 2000"
                );
                println!("option name SyzygyPath type string default <empty>");
                println!("option name EvalScale type spin default 250 min 100 max 2000");
                println!(
                    "option name IdleDecommitSec type spin default {DEFAULT_IDLE_DECOMMIT_SEC} min 0 max 3600"
                );
                println!(
                    "option name AutoStopStability type spin default {DEFAULT_AUTO_STOP_STABILITY} min 0 max 100"
                );
                println!(
                    "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min 0 max 5000"
                );
                // Tunable search constants (SPSA / coordinate tuning without a rebuild).
                let d = engine::TuneParams::default();
                println!("option name TuneLmrQuiet type spin default {} min -1024 max 1024", d.lmr_quiet);
                println!("option name TuneLmrNoisy type spin default {} min -1024 max 1024", d.lmr_noisy);
                println!("option name TuneRfp type spin default {} min 20 max 200", d.rfp);
                println!("option name TuneNmp type spin default {} min 0 max 8", d.nmp);
                println!("option name TuneFut type spin default {} min 0 max 400", d.fut);
                println!("option name TuneFutDepth type spin default {} min 0 max 300", d.fut_depth);
                println!("option name TuneSeeQuiet type spin default {} min 0 max 200", d.see_quiet);
                println!("option name TuneSeeNoisy type spin default {} min 0 max 80", d.see_noisy);
                println!("option name TuneLmrScale type spin default {} min 512 max 1536", d.lmr_scale);
                println!("option name TuneAsp type spin default {} min 4 max 200", d.asp);
                println!("option name BenchStats type check default false");
                println!(
                    "info string backend {} nnue_simd {} {}",
                    attacks::backend_name(),
                    simd_backend_name(),
                    nnue_bundle.summary()
                );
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
                            if !nnue_bundle.is_empty() {
                                pool.set_nnue(nnue_bundle.clone());
                            }
                            if active_tb.is_some() {
                                pool.set_syzygy(active_tb.clone());
                            }
                        }
                    }
                    "multipv" => {
                        if let Ok(m) = val.parse::<usize>() {
                            opts.multipv = m.clamp(1, 256);
                        }
                    }
                    "evalfile" => {
                        if val.is_empty() || val == "<empty>" {
                            opts.eval_file.clear();
                            nnue_bundle.big = None;
                            pool.set_nnue(nnue_bundle.clone());
                            invalidate_eval_caches(&pool, &shared);
                            println!("info string nnue {}", nnue_bundle.summary());
                        } else {
                            match load_big_net(Path::new(&val)) {
                                Ok(net) => {
                                    opts.eval_file = val;
                                    nnue_bundle.big = Some(net);
                                    pool.set_nnue(nnue_bundle.clone());
                                    invalidate_eval_caches(&pool, &shared);
                                    println!("info string nnue {}", nnue_bundle.summary());
                                }
                                Err(e) => println!("info string error loading EvalFile: {e}"),
                            }
                        }
                        let _ = io::stdout().flush();
                    }
                    "fastevalfile" => {
                        if val.is_empty() || val == "<empty>" {
                            opts.fast_eval_file.clear();
                            nnue_bundle.fast = None;
                            pool.set_nnue(nnue_bundle.clone());
                            invalidate_eval_caches(&pool, &shared);
                            println!("info string nnue {}", nnue_bundle.summary());
                        } else {
                            match load_fast_net(Path::new(&val)) {
                                Ok(net) => {
                                    opts.fast_eval_file = val;
                                    nnue_bundle.fast = Some(net);
                                    pool.set_nnue(nnue_bundle.clone());
                                    invalidate_eval_caches(&pool, &shared);
                                    println!("info string nnue {}", nnue_bundle.summary());
                                }
                                Err(e) => println!("info string error loading FastEvalFile: {e}"),
                            }
                        }
                        let _ = io::stdout().flush();
                    }
                    "dualnetthreshold" => {
                        if let Ok(t) = val.parse::<i32>() {
                            let clamped = t.clamp(0, 2000);
                            opts.dual_net_threshold = clamped;
                            nnue_bundle.dual_threshold = clamped;
                            pool.set_nnue(nnue_bundle.clone());
                            invalidate_eval_caches(&pool, &shared);
                            println!("info string nnue {}", nnue_bundle.summary());
                            let _ = io::stdout().flush();
                        }
                    }
                    "tunelmrquiet" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.lmr_quiet = v.clamp(-1024, 1024);
                        }
                    }
                    "tunelmrnoisy" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.lmr_noisy = v.clamp(-1024, 1024);
                        }
                    }
                    "tunerfp" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.rfp = v.clamp(20, 200);
                        }
                    }
                    "tunenmp" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.nmp = v.clamp(0, 8);
                        }
                    }
                    "tunefut" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.fut = v.clamp(0, 400);
                        }
                    }
                    "tunefutdepth" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.fut_depth = v.clamp(0, 300);
                        }
                    }
                    "tuneseenoisy" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.see_noisy = v.clamp(0, 80);
                        }
                    }
                    "tunesequiet" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.see_quiet = v.clamp(0, 200);
                        }
                    }
                    "tunelmrscale" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.lmr_scale = v.clamp(512, 1536);
                        }
                    }
                    "tuneasp" => {
                        if let Ok(v) = val.parse::<i32>() {
                            opts.tune.asp = v.clamp(4, 200);
                        }
                    }
                    "evalscale" => {
                        if let Ok(v) = val.parse::<i32>() {
                            let clamped = v.clamp(100, 2000);
                            nnue_bundle.eval_scale = clamped;
                            pool.set_nnue(nnue_bundle.clone());
                            invalidate_eval_caches(&pool, &shared);
                            println!("info string nnue {}", nnue_bundle.summary());
                            let _ = io::stdout().flush();
                        }
                    }
                    "syzygypath" => {
                        pool.set_syzygy(None);
                        active_tb = None;
                        if val.is_empty() || val == "<empty>" {
                            opts.syzygy_path.clear();
                        } else {
                            match SyzygyTb::open(&val) {
                                Ok(tb) => {
                                    let max_p = tb.max_pieces();
                                    opts.syzygy_path = val.clone();
                                    pool.set_syzygy(Some(tb.clone()));
                                    active_tb = Some(tb);
                                    println!(
                                        "info string syzygy loaded max_pieces={max_p} path={val}"
                                    );
                                }
                                Err(e) => {
                                    opts.syzygy_path.clear();
                                    println!("info string error loading SyzygyPath: {e}");
                                }
                            }
                            let _ = io::stdout().flush();
                        }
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
                    "benchstats" => {
                        opts.bench_stats = val == "true" || val == "1";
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
                        if let Some(b) = &winner.bench_line {
                            let _ = writeln!(out, "info string {b}");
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
