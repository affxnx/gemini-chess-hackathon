//! 64-byte cache-line aligned Lockless XOR Transposition Table with pluggable backing storage
//! (default aligned heap buffer for WASM/tests, Win32 `VirtualAlloc` + `MEM_DECOMMIT` for native UCI).

use crate::types::Move;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const SCORE_INF: i32 = 32000;
pub const SCORE_MATE: i32 = 31000;
pub const MAX_PLY: i32 = 256;
pub const SCORE_MATE_THRESHOLD: i32 = SCORE_MATE - MAX_PLY;
pub const SCORE_TB_WIN: i32 = SCORE_MATE - 1000;
pub const SCORE_TB_THRESHOLD: i32 = SCORE_TB_WIN - MAX_PLY;
pub const SCORE_NONE: i32 = -32001;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TTBound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

impl TTBound {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v & 3 {
            1 => TTBound::Upper,
            2 => TTBound::Lower,
            3 => TTBound::Exact,
            _ => TTBound::None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct TTProbe {
    pub best_move: Move,
    pub score: i32,
    pub static_eval: i32,
    pub depth: u8,
    pub bound: TTBound,
    pub tt_pv: bool,
}

/// 16-byte lockless XOR entry (`key_xor_data = hash ^ data`).
#[repr(C)]
pub struct TTEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

impl TTEntry {
    #[inline(always)]
    fn pack(
        best_move: Move,
        score: i16,
        static_eval: i16,
        depth: u8,
        bound: TTBound,
        tt_pv: bool,
        age: u8,
    ) -> u64 {
        (best_move.0 as u64)
            | ((score as u16 as u64) << 16)
            | ((static_eval as u16 as u64) << 32)
            | ((depth as u64) << 48)
            | ((bound as u64) << 56)
            | ((tt_pv as u64) << 58)
            | (((age & 0x1F) as u64) << 59)
    }

    #[inline(always)]
    fn unpack_move(data: u64) -> Move {
        Move((data & 0xFFFF) as u16)
    }

    #[inline(always)]
    fn unpack_score(data: u64) -> i16 {
        ((data >> 16) & 0xFFFF) as u16 as i16
    }

    #[inline(always)]
    fn unpack_eval(data: u64) -> i16 {
        ((data >> 32) & 0xFFFF) as u16 as i16
    }

    #[inline(always)]
    fn unpack_depth(data: u64) -> u8 {
        ((data >> 48) & 0xFF) as u8
    }

    #[inline(always)]
    fn unpack_bound(data: u64) -> TTBound {
        TTBound::from_u8(((data >> 56) & 0x03) as u8)
    }

    #[inline(always)]
    fn unpack_pv(data: u64) -> bool {
        ((data >> 58) & 0x01) != 0
    }

    #[inline(always)]
    fn unpack_age(data: u64) -> u8 {
        ((data >> 59) & 0x1F) as u8
    }
}

/// 64-byte Skylake cache-line aligned cluster of 4 entries.
#[repr(C, align(64))]
pub struct TTBucket {
    entries: [TTEntry; 4],
}

/// Pluggable backing memory so `crates/uci` can supply Win32 `VirtualAlloc`/`MEM_DECOMMIT`
/// without polluting `crates/engine` with OS-specific FFI.
pub trait TTStorage: Send + Sync {
    /// Total number of 64-byte buckets addressable in this table.
    fn bucket_count(&self) -> usize;
    /// Ensure physical pages are committed and zeroed on first commit after reserve/decommit.
    fn ensure_committed(&self) -> bool;
    /// Return physical pages to the OS when idle (best-effort no-op on heap storage).
    fn decommit(&self);
    /// Return whether physical memory is currently committed.
    fn is_committed(&self) -> bool;
    /// Base pointer to `bucket_count()` contiguous `TTBucket` elements (valid when committed).
    fn as_ptr(&self) -> *const TTBucket;
    /// Zero all entries while keeping pages committed.
    fn clear(&self);
}

/// Default portable heap storage (used on `wasm32` and unit tests).
pub struct HeapTTStorage {
    ptr: *mut TTBucket,
    buckets: usize,
    layout: std::alloc::Layout,
    committed: AtomicBool,
}

unsafe impl Send for HeapTTStorage {}
unsafe impl Sync for HeapTTStorage {}

impl HeapTTStorage {
    pub fn new(buckets: usize) -> Self {
        let count = buckets.max(1);
        let size = count * core::mem::size_of::<TTBucket>();
        let align = core::mem::align_of::<TTBucket>();
        let layout = std::alloc::Layout::from_size_align(size, align).expect("valid TT layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut TTBucket };
        assert!(!ptr.is_null(), "failed to allocate TT heap storage ({size} bytes)");
        Self {
            ptr,
            buckets: count,
            layout,
            committed: AtomicBool::new(true),
        }
    }
}

impl Drop for HeapTTStorage {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr as *mut u8, self.layout);
        }
    }
}

impl TTStorage for HeapTTStorage {
    fn bucket_count(&self) -> usize {
        self.buckets
    }

    fn ensure_committed(&self) -> bool {
        self.committed.store(true, Ordering::Release);
        true
    }

    fn decommit(&self) {}

    fn is_committed(&self) -> bool {
        self.committed.load(Ordering::Acquire)
    }

    fn as_ptr(&self) -> *const TTBucket {
        self.ptr
    }

    fn clear(&self) {
        unsafe {
            core::ptr::write_bytes(
                self.ptr as *mut u8,
                0,
                self.buckets * core::mem::size_of::<TTBucket>(),
            );
        }
    }
}

/// Normalize mate and TB win/loss scores to be ply-independent inside the TT.
#[inline(always)]
pub fn score_to_tt(score: i32, ply: i32) -> i16 {
    if score >= SCORE_TB_THRESHOLD {
        (score + ply) as i16
    } else if score <= -SCORE_TB_THRESHOLD {
        (score - ply) as i16
    } else {
        score as i16
    }
}

#[inline(always)]
pub fn score_from_tt(score: i16, ply: i32) -> i32 {
    let s = score as i32;
    if s >= SCORE_TB_THRESHOLD {
        s - ply
    } else if s <= -SCORE_TB_THRESHOLD {
        s + ply
    } else {
        s
    }
}

pub fn buckets_for_mb(mb: usize) -> usize {
    let bytes = mb.max(1).saturating_mul(1024 * 1024);
    let raw = bytes / core::mem::size_of::<TTBucket>();
    // Round down to power of two for single-cycle bitmask indexing.
    let mut pow2 = 1usize;
    while pow2.saturating_mul(2) <= raw {
        pow2 *= 2;
    }
    pow2
}

pub struct TranspositionTable {
    storage: Box<dyn TTStorage>,
    mask: usize,
    generation: AtomicU64,
}

impl TranspositionTable {
    pub fn with_mb(mb: usize) -> Self {
        let buckets = buckets_for_mb(mb);
        Self::with_storage(Box::new(HeapTTStorage::new(buckets)))
    }

    pub fn with_storage(storage: Box<dyn TTStorage>) -> Self {
        let count = storage.bucket_count();
        debug_assert!(count.is_power_of_two(), "TT bucket count must be power of 2");
        Self {
            storage,
            mask: count - 1,
            generation: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn ensure_committed(&self) -> bool {
        self.storage.ensure_committed()
    }

    #[inline(always)]
    pub fn decommit(&self) {
        self.storage.decommit();
    }

    #[inline(always)]
    pub fn is_committed(&self) -> bool {
        self.storage.is_committed()
    }

    pub fn clear(&self) {
        if self.storage.is_committed() {
            self.storage.clear();
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let g = (self.generation.load(Ordering::Relaxed) + 1) & 0x1F;
        self.generation.store(g, Ordering::Relaxed);
    }

    pub fn size_mb(&self) -> usize {
        (self.storage.bucket_count() * core::mem::size_of::<TTBucket>()) / (1024 * 1024)
    }

    #[inline(always)]
    pub fn bucket_index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    #[inline(always)]
    fn bucket(&self, hash: u64) -> &TTBucket {
        let idx = self.bucket_index(hash);
        unsafe { &*self.storage.as_ptr().add(idx) }
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if self.storage.is_committed() {
                let ptr = self.storage.as_ptr().add(self.bucket_index(hash)) as *const i8;
                core::arch::x86_64::_mm_prefetch(ptr, core::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline]
    pub fn probe(&self, hash: u64, ply: i32) -> Option<TTProbe> {
        let bucket = self.bucket(hash);
        for entry in &bucket.entries {
            let data = entry.data.load(Ordering::Relaxed);
            if data == 0 {
                continue;
            }
            let key_xor = entry.key_xor_data.load(Ordering::Relaxed);
            if (key_xor ^ data) == hash {
                return Some(TTProbe {
                    best_move: TTEntry::unpack_move(data),
                    score: score_from_tt(TTEntry::unpack_score(data), ply),
                    static_eval: TTEntry::unpack_eval(data) as i32,
                    depth: TTEntry::unpack_depth(data),
                    bound: TTEntry::unpack_bound(data),
                    tt_pv: TTEntry::unpack_pv(data),
                });
            }
        }
        None
    }

    /// Deep-PV-safe lockless XOR store preserving existing best move when `best_move` is `NONE`.
    #[inline]
    pub fn store(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        static_eval: i32,
        depth: u8,
        bound: TTBound,
        tt_pv: bool,
        ply: i32,
    ) {
        let age = (self.generation.load(Ordering::Relaxed) & 0x1F) as u8;
        let bucket = self.bucket(hash);

        let mut victim_idx = 0usize;
        let mut worst_value = i32::MAX;

        for (i, entry) in bucket.entries.iter().enumerate() {
            let old_data = entry.data.load(Ordering::Relaxed);
            if old_data == 0 {
                victim_idx = i;
                break;
            }
            let old_key_xor = entry.key_xor_data.load(Ordering::Relaxed);
            let old_depth = TTEntry::unpack_depth(old_data);
            let old_age = TTEntry::unpack_age(old_data);
            let old_pv = TTEntry::unpack_pv(old_data);
            let old_bound = TTEntry::unpack_bound(old_data);

            if (old_key_xor ^ old_data) == hash {
                let keep_move = if best_move.is_none() {
                    TTEntry::unpack_move(old_data)
                } else {
                    best_move
                };
                // Protect deep PV / Exact entries from shallow fail-low noise in infinite analysis.
                let new_is_strong = bound == TTBound::Exact
                    || age != old_age
                    || (depth as i32) + 4 + if tt_pv { 2 } else { 0 } >= (old_depth as i32);
                if new_is_strong || !old_pv {
                    let packed = TTEntry::pack(
                        keep_move,
                        score_to_tt(score, ply),
                        if static_eval == SCORE_NONE {
                            SCORE_NONE as i16
                        } else {
                            static_eval.clamp(-32000, 32000) as i16
                        },
                        depth,
                        bound,
                        tt_pv || (old_pv && depth + 2 >= old_depth),
                        age,
                    );
                    entry.data.store(packed, Ordering::Relaxed);
                    entry.key_xor_data.store(hash ^ packed, Ordering::Relaxed);
                } else if !best_move.is_none() && TTEntry::unpack_move(old_data).is_none() {
                    let packed = TTEntry::pack(
                        best_move,
                        TTEntry::unpack_score(old_data),
                        TTEntry::unpack_eval(old_data),
                        old_depth,
                        old_bound,
                        old_pv,
                        old_age,
                    );
                    entry.data.store(packed, Ordering::Relaxed);
                    entry.key_xor_data.store(hash ^ packed, Ordering::Relaxed);
                }
                return;
            }

            let age_diff = ((age.wrapping_sub(old_age)) & 0x1F) as i32;
            let value = (old_depth as i32)
                - 8 * age_diff
                + if old_pv { 6 } else { 0 }
                + if old_bound == TTBound::Exact { 4 } else { 0 };
            if value < worst_value {
                worst_value = value;
                victim_idx = i;
            }
        }

        let packed = TTEntry::pack(
            best_move,
            score_to_tt(score, ply),
            if static_eval == SCORE_NONE {
                SCORE_NONE as i16
            } else {
                static_eval.clamp(-32000, 32000) as i16
            },
            depth,
            bound,
            tt_pv,
            age,
        );
        let entry = &bucket.entries[victim_idx];
        entry.data.store(packed, Ordering::Relaxed);
        entry.key_xor_data.store(hash ^ packed, Ordering::Relaxed);
    }

    /// Approximate hashfull in per-mille (sampled from the first 1000 buckets).
    pub fn hashfull(&self) -> u32 {
        if !self.storage.is_committed() {
            return 0;
        }
        let sample = self.storage.bucket_count().min(250);
        if sample == 0 {
            return 0;
        }
        let mut used = 0u32;
        let ptr = self.storage.as_ptr();
        for i in 0..sample {
            let bucket = unsafe { &*ptr.add(i) };
            for e in &bucket.entries {
                if e.data.load(Ordering::Relaxed) != 0 {
                    used += 1;
                }
            }
        }
        (used * 1000) / ((sample * 4) as u32)
    }
}
