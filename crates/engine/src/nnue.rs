//! Clean-room Dual-Net NNUE supporting:
//! - `FastNet` = `PairwiseNet<128, 1>` (`198,928 B` raw / `198,976 B` padded, L2-resident & WASM)
//! - `BigNet::Pairwise1L` = `PairwiseNet<1024, 10>` (`15,747,088 B` raw / `15,747,136 B` padded)
//! - `BigNet::Deep4L` = `DeepNet<1024, 10>` (`15,880,736 B` raw / `15,880,768 B` padded)
//!
//! Matches `jw1912/bullet` `examples/progression/3_input_buckets.rs` and `4_multi_layer.rs`
//! byte-for-byte, with zero-copy `MapViewOfFile` L0 storage, AVX2 (`x86_64`), WASM SIMD128
//! (`wasm32`), Finny Tables, lazy incremental accumulators, and material/50-move eval scaling.

use crate::board::Position;
use crate::tt::SCORE_TB_THRESHOLD;
use crate::types::{pop_lsb, Color, Move, Piece, PieceType, Square};
use std::sync::Arc;

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const OUTPUT_BUCKETS: usize = 8;
pub const DEEP_L2: usize = 16;
pub const DEEP_L3: usize = 32;
pub const CHNN_HEADER_LEN: usize = 64;
pub const CHNN_MAGIC: &[u8; 4] = b"CHNN";
pub const CHNN_ARCH_PAIRWISE_1L: u8 = 1;
pub const CHNN_ARCH_DEEP_4L: u8 = 2;

/// Bullet `3_input_buckets.rs` / `4_multi_layer.rs` 10-bucket horizontally mirrored king layout.
#[rustfmt::skip]
pub const BIG_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

const fn expand_mirrored_layout(layout: [usize; 32]) -> [u8; 64] {
    const FILE_MIRROR: [usize; 8] = [0, 1, 2, 3, 3, 2, 1, 0];
    let mut out = [0u8; 64];
    let mut sq = 0;
    while sq < 64 {
        let rank = sq / 8;
        let file = sq % 8;
        out[sq] = layout[rank * 4 + FILE_MIRROR[file]] as u8;
        sq += 1;
    }
    out
}

pub const BIG_EXPANDED_BUCKETS: [u8; 64] = expand_mirrored_layout(BIG_BUCKET_LAYOUT);

/// Backing byte slice for zero-copy NNUE weight loading (`Vec<u8>`, `&'static [u8]`, Win32 `MappedFile`).
pub trait WeightBytes: AsRef<[u8]> + Send + Sync + 'static {}
impl WeightBytes for Vec<u8> {}
impl WeightBytes for &'static [u8] {}

#[inline(always)]
pub fn output_bucket(pos: &Position) -> usize {
    let pcs = pos.occupancy().count_ones() as usize;
    (pcs.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1)
}

/// Apply material-complexity scaling and 50-move draw decay to raw NNUE centipawn scores.
#[inline(always)]
pub fn scale_nnue_eval(pos: &Position, raw_cp: i32) -> i32 {
    let n = pos.piece_bb[PieceType::Knight.index()].count_ones() as i32;
    let b = pos.piece_bb[PieceType::Bishop.index()].count_ones() as i32;
    let r = pos.piece_bb[PieceType::Rook.index()].count_ones() as i32;
    let q = pos.piece_bb[PieceType::Queen.index()].count_ones() as i32;
    let npm = 3 * (n + b) + 5 * r + 9 * q; // 0..=62+
    let mut scaled = (raw_cp * (206 + npm)) / 256;
    let hmc = (pos.halfmove_clock as i32).min(100);
    scaled = (scaled * (200 - hmc)) / 200;
    let lim = SCORE_TB_THRESHOLD - 256;
    scaled.clamp(-lim, lim)
}

#[inline(always)]
fn king_bucket_and_flip<const INPUT_BUCKETS: usize>(ksq_rel: u8) -> (usize, u8) {
    let flip = if INPUT_BUCKETS > 1 && (ksq_rel & 7) > 3 {
        7
    } else {
        0
    };
    let bucket = if INPUT_BUCKETS == 1 {
        0
    } else if INPUT_BUCKETS == 10 {
        BIG_EXPANDED_BUCKETS[ksq_rel as usize] as usize
    } else {
        0
    };
    (bucket, flip)
}

#[inline(always)]
fn perspective_ksq_rel(pos: &Position, persp: usize) -> u8 {
    if persp == 0 {
        pos.king_square(Color::White).0
    } else {
        pos.king_square(Color::Black).0 ^ 56
    }
}

#[inline(always)]
fn feature_index(bucket: usize, flip: u8, persp: usize, piece: Piece, sq: Square) -> usize {
    let c = if piece.color().index() == persp {
        0usize
    } else {
        384usize
    };
    let sq_rel = if persp == 0 { sq.0 } else { sq.0 ^ 56 };
    let sq_hm = (sq_rel ^ flip) as usize;
    bucket * 768 + c + piece.piece_type().index() * 64 + sq_hm
}

#[inline(always)]
fn read_i16_le(bytes: &[u8], byte_off: usize) -> i16 {
    i16::from_le_bytes([bytes[byte_off], bytes[byte_off + 1]])
}

#[inline(always)]
fn read_f32_le(bytes: &[u8], byte_off: usize) -> f32 {
    f32::from_le_bytes([
        bytes[byte_off],
        bytes[byte_off + 1],
        bytes[byte_off + 2],
        bytes[byte_off + 3],
    ])
}

/// 32-byte aligned accumulator vector for optimal AVX2 & WASM SIMD128 loads/stores.
#[repr(C, align(32))]
#[derive(Clone)]
pub struct AlignedAcc<const HL: usize> {
    pub data: [i16; HL],
}

impl<const HL: usize> Default for AlignedAcc<HL> {
    fn default() -> Self {
        Self { data: [0i16; HL] }
    }
}

impl<const HL: usize> AlignedAcc<HL> {
    #[inline(always)]
    pub fn copy_from(&mut self, other: &Self) {
        self.data.copy_from_slice(&other.data);
    }
}

#[repr(C, align(32))]
#[derive(Clone)]
struct AlignedU8<const N: usize>([u8; N]);

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[repr(C, align(32))]
#[derive(Clone)]
struct AlignedF32<const N: usize>([f32; N]);

/// Shared zero-copy L0 feature-transformer table backing both `PairwiseNet` and `DeepNet`.
pub struct L0Table<const HL: usize, const INPUT_BUCKETS: usize> {
    storage: Box<dyn WeightBytes>,
    data_offset: usize,
    l0w_off: usize,
    l0b_off: usize,
}

impl<const HL: usize, const INPUT_BUCKETS: usize> L0Table<HL, INPUT_BUCKETS> {
    pub const fn l0w_len() -> usize {
        INPUT_BUCKETS * 768 * HL
    }
    pub const fn l0b_len() -> usize {
        HL
    }

    pub fn new(storage: Box<dyn WeightBytes>, data_offset: usize) -> Self {
        let l0w_off = data_offset;
        let l0b_off = l0w_off + Self::l0w_len() * 2;
        Self {
            storage,
            data_offset,
            l0w_off,
            l0b_off,
        }
    }

    #[inline(always)]
    pub fn raw(&self) -> &[u8] {
        self.storage.as_ref().as_ref()
    }

    #[inline(always)]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline(always)]
    pub fn feature_row_bytes(&self, feat: usize) -> *const u8 {
        debug_assert!(feat < INPUT_BUCKETS * 768);
        let off = self.l0w_off + feat * HL * 2;
        unsafe { self.raw().as_ptr().add(off) }
    }

    #[inline(always)]
    pub fn load_l0b(&self, out: &mut AlignedAcc<HL>) {
        let bytes = self.raw();
        for i in 0..HL {
            out.data[i] = read_i16_le(bytes, self.l0b_off + i * 2);
        }
    }

    /// Vectorized `dst = src + add1 - sub1` accumulator update kernel.
    #[inline]
    pub fn add1_sub1(
        &self,
        src: &AlignedAcc<HL>,
        dst: &mut AlignedAcc<HL>,
        add1: usize,
        sub1: usize,
    ) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let (a1, s1) = (self.feature_row_bytes(add1), self.feature_row_bytes(sub1));

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i < HL {
                let v = _mm256_load_si256(src.data.as_ptr().add(i) as *const __m256i);
                let va = _mm256_loadu_si256(a1.add(i * 2) as *const __m256i);
                let vs = _mm256_loadu_si256(s1.add(i * 2) as *const __m256i);
                let r = _mm256_sub_epi16(_mm256_add_epi16(v, va), vs);
                _mm256_store_si256(dst.data.as_mut_ptr().add(i) as *mut __m256i, r);
                i += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            while i < HL {
                let v = v128_load(src.data.as_ptr().add(i) as *const v128);
                let va = v128_load(a1.add(i * 2) as *const v128);
                let vs = v128_load(s1.add(i * 2) as *const v128);
                let r = i16x8_sub(i16x8_add(v, va), vs);
                v128_store(dst.data.as_mut_ptr().add(i) as *mut v128, r);
                i += 8;
            }
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for i in 0..HL {
            let va = read_i16_le(self.raw(), self.l0w_off + (add1 * HL + i) * 2);
            let vs = read_i16_le(self.raw(), self.l0w_off + (sub1 * HL + i) * 2);
            dst.data[i] = src.data[i].wrapping_add(va).wrapping_sub(vs);
        }
    }

    /// Vectorized `dst = src + add1 - sub1 - sub2` (captures, EP, capture-promotions).
    #[inline]
    pub fn add1_sub2(
        &self,
        src: &AlignedAcc<HL>,
        dst: &mut AlignedAcc<HL>,
        add1: usize,
        sub1: usize,
        sub2: usize,
    ) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let (a1, s1, s2) = (
            self.feature_row_bytes(add1),
            self.feature_row_bytes(sub1),
            self.feature_row_bytes(sub2),
        );

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i < HL {
                let v = _mm256_load_si256(src.data.as_ptr().add(i) as *const __m256i);
                let va = _mm256_loadu_si256(a1.add(i * 2) as *const __m256i);
                let vs1 = _mm256_loadu_si256(s1.add(i * 2) as *const __m256i);
                let vs2 = _mm256_loadu_si256(s2.add(i * 2) as *const __m256i);
                let r = _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(v, va), vs1), vs2);
                _mm256_store_si256(dst.data.as_mut_ptr().add(i) as *mut __m256i, r);
                i += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            while i < HL {
                let v = v128_load(src.data.as_ptr().add(i) as *const v128);
                let va = v128_load(a1.add(i * 2) as *const v128);
                let vs1 = v128_load(s1.add(i * 2) as *const v128);
                let vs2 = v128_load(s2.add(i * 2) as *const v128);
                let r = i16x8_sub(i16x8_sub(i16x8_add(v, va), vs1), vs2);
                v128_store(dst.data.as_mut_ptr().add(i) as *mut v128, r);
                i += 8;
            }
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for i in 0..HL {
            let va = read_i16_le(self.raw(), self.l0w_off + (add1 * HL + i) * 2);
            let vs1 = read_i16_le(self.raw(), self.l0w_off + (sub1 * HL + i) * 2);
            let vs2 = read_i16_le(self.raw(), self.l0w_off + (sub2 * HL + i) * 2);
            dst.data[i] = src.data[i].wrapping_add(va).wrapping_sub(vs1).wrapping_sub(vs2);
        }
    }

    /// Vectorized `dst = src + add1 + add2 - sub1 - sub2` (castling).
    #[inline]
    pub fn add2_sub2(
        &self,
        src: &AlignedAcc<HL>,
        dst: &mut AlignedAcc<HL>,
        add1: usize,
        add2: usize,
        sub1: usize,
        sub2: usize,
    ) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let (a1, a2, s1, s2) = (
            self.feature_row_bytes(add1),
            self.feature_row_bytes(add2),
            self.feature_row_bytes(sub1),
            self.feature_row_bytes(sub2),
        );

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i < HL {
                let v = _mm256_load_si256(src.data.as_ptr().add(i) as *const __m256i);
                let va1 = _mm256_loadu_si256(a1.add(i * 2) as *const __m256i);
                let va2 = _mm256_loadu_si256(a2.add(i * 2) as *const __m256i);
                let vs1 = _mm256_loadu_si256(s1.add(i * 2) as *const __m256i);
                let vs2 = _mm256_loadu_si256(s2.add(i * 2) as *const __m256i);
                let added = _mm256_add_epi16(_mm256_add_epi16(v, va1), va2);
                let r = _mm256_sub_epi16(_mm256_sub_epi16(added, vs1), vs2);
                _mm256_store_si256(dst.data.as_mut_ptr().add(i) as *mut __m256i, r);
                i += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            while i < HL {
                let v = v128_load(src.data.as_ptr().add(i) as *const v128);
                let va1 = v128_load(a1.add(i * 2) as *const v128);
                let va2 = v128_load(a2.add(i * 2) as *const v128);
                let vs1 = v128_load(s1.add(i * 2) as *const v128);
                let vs2 = v128_load(s2.add(i * 2) as *const v128);
                let added = i16x8_add(i16x8_add(v, va1), va2);
                let r = i16x8_sub(i16x8_sub(added, vs1), vs2);
                v128_store(dst.data.as_mut_ptr().add(i) as *mut v128, r);
                i += 8;
            }
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for i in 0..HL {
            let va1 = read_i16_le(self.raw(), self.l0w_off + (add1 * HL + i) * 2);
            let va2 = read_i16_le(self.raw(), self.l0w_off + (add2 * HL + i) * 2);
            let vs1 = read_i16_le(self.raw(), self.l0w_off + (sub1 * HL + i) * 2);
            let vs2 = read_i16_le(self.raw(), self.l0w_off + (sub2 * HL + i) * 2);
            dst.data[i] = src.data[i]
                .wrapping_add(va1)
                .wrapping_add(va2)
                .wrapping_sub(vs1)
                .wrapping_sub(vs2);
        }
    }

    #[inline]
    pub fn add_feature_inplace(&self, acc: &mut AlignedAcc<HL>, feat: usize) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let row = self.feature_row_bytes(feat);

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i < HL {
                let v = _mm256_load_si256(acc.data.as_ptr().add(i) as *const __m256i);
                let va = _mm256_loadu_si256(row.add(i * 2) as *const __m256i);
                _mm256_store_si256(
                    acc.data.as_mut_ptr().add(i) as *mut __m256i,
                    _mm256_add_epi16(v, va),
                );
                i += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            while i < HL {
                let v = v128_load(acc.data.as_ptr().add(i) as *const v128);
                let va = v128_load(row.add(i * 2) as *const v128);
                v128_store(
                    acc.data.as_mut_ptr().add(i) as *mut v128,
                    i16x8_add(v, va),
                );
                i += 8;
            }
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for i in 0..HL {
            let va = read_i16_le(self.raw(), self.l0w_off + (feat * HL + i) * 2);
            acc.data[i] = acc.data[i].wrapping_add(va);
        }
    }

    #[inline]
    pub fn sub_feature_inplace(&self, acc: &mut AlignedAcc<HL>, feat: usize) {
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let row = self.feature_row_bytes(feat);

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i < HL {
                let v = _mm256_load_si256(acc.data.as_ptr().add(i) as *const __m256i);
                let vs = _mm256_loadu_si256(row.add(i * 2) as *const __m256i);
                _mm256_store_si256(
                    acc.data.as_mut_ptr().add(i) as *mut __m256i,
                    _mm256_sub_epi16(v, vs),
                );
                i += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let mut i = 0usize;
            while i < HL {
                let v = v128_load(acc.data.as_ptr().add(i) as *const v128);
                let vs = v128_load(row.add(i * 2) as *const v128);
                v128_store(
                    acc.data.as_mut_ptr().add(i) as *mut v128,
                    i16x8_sub(v, vs),
                );
                i += 8;
            }
            return;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        for i in 0..HL {
            let vs = read_i16_le(self.raw(), self.l0w_off + (feat * HL + i) * 2);
            acc.data[i] = acc.data[i].wrapping_sub(vs);
        }
    }

    /// Full from-scratch accumulator refresh (used for parity verification & tests).
    pub fn refresh_full(&self, pos: &Position, persp: usize, out: &mut AlignedAcc<HL>) {
        self.load_l0b(out);
        let ksq_rel = perspective_ksq_rel(pos, persp);
        let (bucket, flip) = king_bucket_and_flip::<INPUT_BUCKETS>(ksq_rel);
        for color in [Color::White, Color::Black] {
            for pt in PieceType::ALL {
                let mut bb = pos.pieces(color, pt);
                let piece = Piece::new(color, pt);
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    let feat = feature_index(bucket, flip, persp, piece, sq);
                    self.add_feature_inplace(out, feat);
                }
            }
        }
    }
}

fn resolve_data_offset(
    bytes: &[u8],
    raw_len: usize,
    padded_len: usize,
    hl: usize,
    ib: usize,
    arch_id: u8,
) -> Result<usize, String> {
    if bytes.len() == raw_len || bytes.len() == padded_len {
        return Ok(0);
    }
    if (bytes.len() == raw_len + CHNN_HEADER_LEN || bytes.len() == padded_len + CHNN_HEADER_LEN)
        && &bytes[0..4] == CHNN_MAGIC
    {
        let hdr_arch = bytes[6];
        let hdr_hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let hdr_ib = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
        let hdr_ob = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
        if (hdr_arch != 0 && hdr_arch != arch_id)
            || hdr_hl != hl
            || hdr_ib != ib
            || hdr_ob != OUTPUT_BUCKETS
        {
            return Err(format!(
                "CHNN header mismatch: got (arch={hdr_arch}, {hdr_hl}, {hdr_ib}, {hdr_ob}), expected (arch={arch_id}, {hl}, {ib}, {OUTPUT_BUCKETS})"
            ));
        }
        return Ok(CHNN_HEADER_LEN);
    }
    Err(format!(
        "invalid NNUE byte size: got {}, expected {} (or padded {}, +/- {}B CHNN header)",
        bytes.len(),
        raw_len,
        padded_len,
        CHNN_HEADER_LEN
    ))
}

/// Zero-copy quantized Pairwise CReLU 1-layer network (`FastNet = <128, 1>`, `BigPairwise = <1024, 10>`).
pub struct PairwiseNet<const HL: usize, const INPUT_BUCKETS: usize> {
    l0: L0Table<HL, INPUT_BUCKETS>,
    l1w_off: usize,
    l1b_off: usize,
}

impl<const HL: usize, const INPUT_BUCKETS: usize> PairwiseNet<HL, INPUT_BUCKETS> {
    pub const fn l0w_len() -> usize {
        L0Table::<HL, INPUT_BUCKETS>::l0w_len()
    }
    pub const fn l0b_len() -> usize {
        L0Table::<HL, INPUT_BUCKETS>::l0b_len()
    }
    pub const fn l1w_len() -> usize {
        OUTPUT_BUCKETS * HL
    }
    pub const fn l1b_len() -> usize {
        OUTPUT_BUCKETS
    }
    pub const fn raw_bytes() -> usize {
        (Self::l0w_len() + Self::l0b_len() + Self::l1w_len() + Self::l1b_len()) * 2
    }
    pub const fn padded_bytes() -> usize {
        (Self::raw_bytes() + 63) & !63
    }

    pub fn from_storage(storage: Box<dyn WeightBytes>) -> Result<Self, String> {
        let data_offset = resolve_data_offset(
            storage.as_ref().as_ref(),
            Self::raw_bytes(),
            Self::padded_bytes(),
            HL,
            INPUT_BUCKETS,
            CHNN_ARCH_PAIRWISE_1L,
        )?;
        let l1w_off = data_offset + (Self::l0w_len() + Self::l0b_len()) * 2;
        let l1b_off = l1w_off + Self::l1w_len() * 2;
        Ok(Self {
            l0: L0Table::new(storage, data_offset),
            l1w_off,
            l1b_off,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_storage(Box::new(bytes))
    }

    #[inline(always)]
    pub fn l0(&self) -> &L0Table<HL, INPUT_BUCKETS> {
        &self.l0
    }

    #[inline(always)]
    pub fn data_offset(&self) -> usize {
        self.l0.data_offset()
    }

    #[inline(always)]
    pub fn l1_bias(&self, bucket: usize) -> i32 {
        read_i16_le(self.l0.raw(), self.l1b_off + bucket * 2) as i32
    }

    #[inline(always)]
    pub fn l1w_row_ptr(&self, bucket: usize) -> *const u8 {
        debug_assert!(bucket < OUTPUT_BUCKETS);
        unsafe { self.l0.raw().as_ptr().add(self.l1w_off + bucket * HL * 2) }
    }

    #[inline]
    pub fn refresh_full(&self, pos: &Position, persp: usize, out: &mut AlignedAcc<HL>) {
        self.l0.refresh_full(pos, persp, out);
    }

    /// Exact scalar reference Pairwise CReLU forward pass (i64 reduction prevents overflow in fuzz tests).
    pub fn forward_scalar(&self, stm_acc: &[i16; HL], ntm_acc: &[i16; HL], out_bucket: usize) -> i32 {
        let half = HL / 2;
        let bytes = self.l0.raw();
        let w_base = self.l1w_off + out_bucket * HL * 2;
        let mut sum = 0i64;
        for i in 0..half {
            let a = stm_acc[i].clamp(0, QA as i16);
            let b = stm_acc[i + half].clamp(0, QA as i16);
            let w = read_i16_le(bytes, w_base + i * 2);
            sum += (a.wrapping_mul(w) as i64) * (b as i64);
        }
        for i in 0..half {
            let a = ntm_acc[i].clamp(0, QA as i16);
            let b = ntm_acc[i + half].clamp(0, QA as i16);
            let w = read_i16_le(bytes, w_base + (half + i) * 2);
            sum += (a.wrapping_mul(w) as i64) * (b as i64);
        }
        let bias = self.l1_bias(out_bucket) as i64;
        (((sum / (QA as i64)) + bias) * (EVAL_SCALE as i64) / ((QA * QB) as i64)) as i32
    }

    /// SIMD Pairwise CReLU forward pass (AVX2 on Skylake, SIMD128 on WASM, scalar fallback).
    /// Bit-identical to `forward_scalar`.
    #[inline]
    pub fn forward_simd(&self, stm_acc: &[i16; HL], ntm_acc: &[i16; HL], out_bucket: usize) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            let half = HL / 2;
            let zero = _mm256_setzero_si256();
            let qmax = _mm256_set1_epi16(QA as i16);
            let w_ptr = self.l1w_row_ptr(out_bucket);
            let mut sum_total = 0i64;

            for (acc_ptr, w_off) in [(stm_acc.as_ptr(), 0usize), (ntm_acc.as_ptr(), half * 2)] {
                let mut acc_i32 = _mm256_setzero_si256();
                let mut i = 0usize;
                while i < half {
                    let a_raw = _mm256_load_si256(acc_ptr.add(i) as *const __m256i);
                    let b_raw = _mm256_load_si256(acc_ptr.add(i + half) as *const __m256i);
                    let a = _mm256_min_epi16(_mm256_max_epi16(a_raw, zero), qmax);
                    let b = _mm256_min_epi16(_mm256_max_epi16(b_raw, zero), qmax);
                    let w = _mm256_loadu_si256(w_ptr.add(w_off + i * 2) as *const __m256i);
                    let aw = _mm256_mullo_epi16(a, w);
                    acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(aw, b));
                    i += 16;
                }
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_i32);
                for v in lanes {
                    sum_total += v as i64;
                }
            }

            let bias = self.l1_bias(out_bucket) as i64;
            return (((sum_total / (QA as i64)) + bias) * (EVAL_SCALE as i64) / ((QA * QB) as i64))
                as i32;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            let half = HL / 2;
            let zero = i16x8_splat(0);
            let qmax = i16x8_splat(QA as i16);
            let w_ptr = self.l1w_row_ptr(out_bucket);
            let mut sum_total = 0i64;

            for (acc_ptr, w_off) in [(stm_acc.as_ptr(), 0usize), (ntm_acc.as_ptr(), half * 2)] {
                let mut acc_i32 = i32x4_splat(0);
                let mut i = 0usize;
                while i < half {
                    let a_raw = v128_load(acc_ptr.add(i) as *const v128);
                    let b_raw = v128_load(acc_ptr.add(i + half) as *const v128);
                    let a = i16x8_min(i16x8_max(a_raw, zero), qmax);
                    let b = i16x8_min(i16x8_max(b_raw, zero), qmax);
                    let w = v128_load(w_ptr.add(w_off + i * 2) as *const v128);
                    let aw = i16x8_mul(a, w);
                    acc_i32 = i32x4_add(acc_i32, i32x4_dot_i16x8(aw, b));
                    i += 8;
                }
                sum_total += (i32x4_extract_lane::<0>(acc_i32) as i64)
                    + (i32x4_extract_lane::<1>(acc_i32) as i64)
                    + (i32x4_extract_lane::<2>(acc_i32) as i64)
                    + (i32x4_extract_lane::<3>(acc_i32) as i64);
            }

            let bias = self.l1_bias(out_bucket) as i64;
            return (((sum_total / (QA as i64)) + bias) * (EVAL_SCALE as i64) / ((QA * QB) as i64))
                as i32;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            self.forward_scalar(stm_acc, ntm_acc, out_bucket)
        }
    }
}

/// 64-byte aligned, cache-line-packed `L1` weights for `DeepNet<1024, 10>`:
/// `[bucket: 0..8][blk4: 0..256][half: 0..2][out_in_half: 0..8][in_off: 0..4]` (`i8`).
/// Each `blk4` occupies exactly one Skylake 64-byte cache line.
#[repr(C, align(64))]
struct AlignedL1W([i8; OUTPUT_BUCKETS * (1024 / 4) * 64]);

#[repr(C, align(32))]
struct AlignedL2W([f32; OUTPUT_BUCKETS * DEEP_L2 * DEEP_L3]);

#[repr(C, align(32))]
struct AlignedL2B([f32; OUTPUT_BUCKETS * DEEP_L3]);

#[repr(C, align(32))]
struct AlignedL3W([f32; OUTPUT_BUCKETS * DEEP_L3]);

/// Deep 4-layer network matching `jw1912/bullet` `examples/progression/4_multi_layer.rs`:
/// `768x10hm -> 1024 Pairwise (u8 in 0..=127) -> 16 (i8, sparse NNZ) -> 32 (f32 SCReLU) -> 1 (x8)`.
///
/// L0 (`15.00 MiB`) remains strictly zero-copy inside `storage` (`MapViewOfFile`).
/// Dense head layers (`148 KiB` total) are repacked ONCE at load time for cache-line SIMD.
pub struct DeepNet<const HL: usize, const INPUT_BUCKETS: usize> {
    l0: L0Table<HL, INPUT_BUCKETS>,
    l1w_packed: Box<AlignedL1W>,
    l1b: [[f32; DEEP_L2]; OUTPUT_BUCKETS],
    l2w_t: Box<AlignedL2W>,
    l2b: Box<AlignedL2B>,
    l3w: Box<AlignedL3W>,
    l3b: [f32; OUTPUT_BUCKETS],
}

impl DeepNet<1024, 10> {
    pub const fn l0w_len() -> usize {
        L0Table::<1024, 10>::l0w_len()
    }
    pub const fn l0b_len() -> usize {
        L0Table::<1024, 10>::l0b_len()
    }
    pub const fn l1w_bytes() -> usize {
        OUTPUT_BUCKETS * DEEP_L2 * 1024
    }
    pub const fn l1b_bytes() -> usize {
        OUTPUT_BUCKETS * DEEP_L2 * 4
    }
    pub const fn l2w_bytes() -> usize {
        OUTPUT_BUCKETS * DEEP_L3 * DEEP_L2 * 4
    }
    pub const fn l2b_bytes() -> usize {
        OUTPUT_BUCKETS * DEEP_L3 * 4
    }
    pub const fn l3w_bytes() -> usize {
        OUTPUT_BUCKETS * DEEP_L3 * 4
    }
    pub const fn l3b_bytes() -> usize {
        OUTPUT_BUCKETS * 4
    }
    pub const fn raw_bytes() -> usize {
        (Self::l0w_len() + Self::l0b_len()) * 2
            + Self::l1w_bytes()
            + Self::l1b_bytes()
            + Self::l2w_bytes()
            + Self::l2b_bytes()
            + Self::l3w_bytes()
            + Self::l3b_bytes()
    }
    pub const fn padded_bytes() -> usize {
        (Self::raw_bytes() + 63) & !63
    }

    pub fn from_storage(storage: Box<dyn WeightBytes>) -> Result<Self, String> {
        let data_offset = resolve_data_offset(
            storage.as_ref().as_ref(),
            Self::raw_bytes(),
            Self::padded_bytes(),
            1024,
            10,
            CHNN_ARCH_DEEP_4L,
        )?;

        let mut l1w_packed = unsafe {
            let layout = std::alloc::Layout::new::<AlignedL1W>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut AlignedL1W;
            assert!(!ptr.is_null(), "OOM allocating AlignedL1W");
            Box::from_raw(ptr)
        };
        let mut l2w_t = unsafe {
            let layout = std::alloc::Layout::new::<AlignedL2W>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut AlignedL2W;
            assert!(!ptr.is_null(), "OOM allocating AlignedL2W");
            Box::from_raw(ptr)
        };
        let mut l2b = unsafe {
            let layout = std::alloc::Layout::new::<AlignedL2B>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut AlignedL2B;
            assert!(!ptr.is_null(), "OOM allocating AlignedL2B");
            Box::from_raw(ptr)
        };
        let mut l3w = unsafe {
            let layout = std::alloc::Layout::new::<AlignedL3W>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut AlignedL3W;
            assert!(!ptr.is_null(), "OOM allocating AlignedL3W");
            Box::from_raw(ptr)
        };

        let mut l1b = [[0.0f32; DEEP_L2]; OUTPUT_BUCKETS];
        let mut l3b = [0.0f32; OUTPUT_BUCKETS];

        {
            let bytes = storage.as_ref().as_ref();
            let l1w_off = data_offset + (Self::l0w_len() + Self::l0b_len()) * 2;
            let l1b_off = l1w_off + Self::l1w_bytes();
            let l2w_off = l1b_off + Self::l1b_bytes();
            let l2b_off = l2w_off + Self::l2w_bytes();
            let l3w_off = l2b_off + Self::l2b_bytes();
            let l3b_off = l3w_off + Self::l3w_bytes();

            // Pack l1w from [bucket][out_j: 0..16][in_i: 0..1024] -> [bucket][blk4: 0..256][64 i8].
            for b in 0..OUTPUT_BUCKETS {
                for out_j in 0..DEEP_L2 {
                    let half = out_j / 8;
                    let lane = out_j % 8;
                    let src_row = l1w_off + (b * DEEP_L2 + out_j) * 1024;
                    for blk in 0..256 {
                        let dst_base = (b * 256 + blk) * 64 + half * 32 + lane * 4;
                        let s_base = src_row + blk * 4;
                        for k in 0..4 {
                            l1w_packed.0[dst_base + k] = bytes[s_base + k] as i8;
                        }
                    }
                }
            }

            // Read l1b: [bucket][out_j: 0..16] f32.
            for b in 0..OUTPUT_BUCKETS {
                for j in 0..DEEP_L2 {
                    let v = read_f32_le(bytes, l1b_off + (b * DEEP_L2 + j) * 4);
                    if !v.is_finite() {
                        return Err(format!("non-finite l1b[{b}][{j}]"));
                    }
                    l1b[b][j] = v;
                }
            }

            // Transpose l2w from [bucket][out_k: 0..32][in_j: 0..16] -> [bucket][in_j: 0..16][out_k: 0..32].
            for b in 0..OUTPUT_BUCKETS {
                for out_k in 0..DEEP_L3 {
                    for in_j in 0..DEEP_L2 {
                        let v = read_f32_le(
                            bytes,
                            l2w_off + ((b * DEEP_L3 + out_k) * DEEP_L2 + in_j) * 4,
                        );
                        if !v.is_finite() {
                            return Err(format!("non-finite l2w[{b}][{out_k}][{in_j}]"));
                        }
                        l2w_t.0[(b * DEEP_L2 + in_j) * DEEP_L3 + out_k] = v;
                    }
                }
            }

            for b in 0..OUTPUT_BUCKETS {
                for k in 0..DEEP_L3 {
                    let v = read_f32_le(bytes, l2b_off + (b * DEEP_L3 + k) * 4);
                    if !v.is_finite() {
                        return Err(format!("non-finite l2b[{b}][{k}]"));
                    }
                    l2b.0[b * DEEP_L3 + k] = v;
                }
            }

            for b in 0..OUTPUT_BUCKETS {
                for k in 0..DEEP_L3 {
                    let v = read_f32_le(bytes, l3w_off + (b * DEEP_L3 + k) * 4);
                    if !v.is_finite() {
                        return Err(format!("non-finite l3w[{b}][{k}]"));
                    }
                    l3w.0[b * DEEP_L3 + k] = v;
                }
            }

            for b in 0..OUTPUT_BUCKETS {
                let v = read_f32_le(bytes, l3b_off + b * 4);
                if !v.is_finite() {
                    return Err(format!("non-finite l3b[{b}]"));
                }
                l3b[b] = v;
            }
        }

        Ok(Self {
            l0: L0Table::new(storage, data_offset),
            l1w_packed,
            l1b,
            l2w_t,
            l2b,
            l3w,
            l3b,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_storage(Box::new(bytes))
    }

    #[inline(always)]
    pub fn l0(&self) -> &L0Table<1024, 10> {
        &self.l0
    }

    #[inline]
    pub fn refresh_full(&self, pos: &Position, persp: usize, out: &mut AlignedAcc<1024>) {
        self.l0.refresh_full(pos, persp, out);
    }

    /// Exact scalar reference `Deep4L` forward pass matching `forward_simd` within `<= 1 cp`.
    pub fn forward_scalar(
        &self,
        stm_acc: &[i16; 1024],
        ntm_acc: &[i16; 1024],
        out_bucket: usize,
    ) -> i32 {
        const L1_DEQUANT: f32 = 512.0 / (255.0 * 255.0 * 64.0);
        let mut p = AlignedU8([0u8; 1024]);
        for i in 0..512 {
            let a = stm_acc[i].clamp(0, QA as i16) as u32;
            let b = stm_acc[i + 512].clamp(0, QA as i16) as u32;
            p.0[i] = ((a * b) >> 9) as u8;
        }
        for i in 0..512 {
            let a = ntm_acc[i].clamp(0, QA as i16) as u32;
            let b = ntm_acc[i + 512].clamp(0, QA as i16) as u32;
            p.0[512 + i] = ((a * b) >> 9) as u8;
        }

        let mut acc1 = [0i32; DEEP_L2];
        let b_off = out_bucket * 256 * 64;
        for blk in 0..256 {
            let base = blk * 4;
            let v0 = p.0[base];
            let v1 = p.0[base + 1];
            let v2 = p.0[base + 2];
            let v3 = p.0[base + 3];
            if (v0 | v1 | v2 | v3) == 0 {
                continue;
            }
            let w_blk = b_off + blk * 64;
            for out_j in 0..DEEP_L2 {
                let half = out_j / 8;
                let lane = out_j % 8;
                let w_off = w_blk + half * 32 + lane * 4;
                acc1[out_j] += (v0 as i32) * (self.l1w_packed.0[w_off] as i32)
                    + (v1 as i32) * (self.l1w_packed.0[w_off + 1] as i32)
                    + (v2 as i32) * (self.l1w_packed.0[w_off + 2] as i32)
                    + (v3 as i32) * (self.l1w_packed.0[w_off + 3] as i32);
            }
        }

        let mut hl2 = [0.0f32; DEEP_L2];
        for j in 0..DEEP_L2 {
            let x = ((acc1[j] as f32) * L1_DEQUANT + self.l1b[out_bucket][j]).clamp(0.0, 1.0);
            hl2[j] = x * x;
        }

        let mut hl3 = [0.0f32; DEEP_L3];
        let l2b_base = out_bucket * DEEP_L3;
        hl3.copy_from_slice(&self.l2b.0[l2b_base..l2b_base + DEEP_L3]);
        for j in 0..DEEP_L2 {
            let a = hl2[j];
            if a == 0.0 {
                continue;
            }
            let w_base = (out_bucket * DEEP_L2 + j) * DEEP_L3;
            for k in 0..DEEP_L3 {
                hl3[k] += a * self.l2w_t.0[w_base + k];
            }
        }

        let mut out = self.l3b[out_bucket];
        let l3w_base = out_bucket * DEEP_L3;
        for k in 0..DEEP_L3 {
            let x = hl3[k].clamp(0.0, 1.0);
            out += (x * x) * self.l3w.0[l3w_base + k];
        }
        (out * (EVAL_SCALE as f32)).round() as i32
    }

    /// SIMD `Deep4L` forward pass:
    /// - Pairwise CReLU -> `u8` in `0..=127` (`>> 9`, overflow-proof for `_mm256_maddubs_epi16`)
    /// - Sparse NNZ-skipped `L1` (`1024 -> 16`, 1 cache line per non-zero 4-byte block)
    /// - Vectorized `L2` (`16 -> 32` SCReLU) and `L3` (`32 -> 1`)
    #[inline]
    pub fn forward_simd(
        &self,
        stm_acc: &[i16; 1024],
        ntm_acc: &[i16; 1024],
        out_bucket: usize,
    ) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use core::arch::x86_64::*;
            const L1_DEQUANT: f32 = 512.0 / (255.0 * 255.0 * 64.0);

            let zero_i = _mm256_setzero_si256();
            let qmax = _mm256_set1_epi16(QA as i16);
            let mut p = AlignedU8([0u8; 1024]);

            // 1. Pairwise CReLU -> u8[1024] in 0..=127.
            for (acc_ptr, dst_off) in [(stm_acc.as_ptr(), 0usize), (ntm_acc.as_ptr(), 512usize)] {
                let mut i = 0usize;
                while i < 512 {
                    let a0 = _mm256_min_epi16(
                        _mm256_max_epi16(
                            _mm256_load_si256(acc_ptr.add(i) as *const __m256i),
                            zero_i,
                        ),
                        qmax,
                    );
                    let b0 = _mm256_min_epi16(
                        _mm256_max_epi16(
                            _mm256_load_si256(acc_ptr.add(i + 512) as *const __m256i),
                            zero_i,
                        ),
                        qmax,
                    );
                    let a1 = _mm256_min_epi16(
                        _mm256_max_epi16(
                            _mm256_load_si256(acc_ptr.add(i + 16) as *const __m256i),
                            zero_i,
                        ),
                        qmax,
                    );
                    let b1 = _mm256_min_epi16(
                        _mm256_max_epi16(
                            _mm256_load_si256(acc_ptr.add(i + 528) as *const __m256i),
                            zero_i,
                        ),
                        qmax,
                    );
                    let lo = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);
                    let hi = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 9);
                    let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xD8);
                    _mm256_store_si256(p.0.as_mut_ptr().add(dst_off + i) as *mut __m256i, packed);
                    i += 32;
                }
            }

            // 2. L1: 1024 u8 -> 16 i32 using AVX2 vpmaddubsw + vpmaddwd.
            // Branchless, 2x unrolled, 4 independent accumulators: a `if v32 == 0 { continue }`
            // skip here costs ~15-20 cycles of misprediction per block on real (sparse) input,
            // which measured 544 ns/eval vs ~200 ns branchless.
            let ones = _mm256_set1_epi16(1);
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();
            let w_base = self.l1w_packed.0.as_ptr().add(out_bucket * 256 * 64);
            let p_u32 = p.0.as_ptr() as *const u32;
            let mut blk = 0usize;
            while blk < 256 {
                let v0 = _mm256_set1_epi32(*p_u32.add(blk) as i32);
                let v1 = _mm256_set1_epi32(*p_u32.add(blk + 1) as i32);
                let w = w_base.add(blk * 64);
                let a0 = _mm256_load_si256(w as *const __m256i);
                let a1 = _mm256_load_si256(w.add(32) as *const __m256i);
                let b0 = _mm256_load_si256(w.add(64) as *const __m256i);
                let b1 = _mm256_load_si256(w.add(96) as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, a0), ones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, a1), ones));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, b0), ones));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, b1), ones));
                blk += 2;
            }
            acc0 = _mm256_add_epi32(acc0, acc2);
            acc1 = _mm256_add_epi32(acc1, acc3);

            // 3. Dequantize & SCReLU L1 -> hl2[16].
            let dq = _mm256_set1_ps(L1_DEQUANT);
            let zero_f = _mm256_setzero_ps();
            let one_f = _mm256_set1_ps(1.0);
            let b0 = _mm256_loadu_ps(self.l1b[out_bucket].as_ptr());
            let b1 = _mm256_loadu_ps(self.l1b[out_bucket].as_ptr().add(8));
            let f0 = _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc0), dq), b0), zero_f),
                one_f,
            );
            let f1 = _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc1), dq), b1), zero_f),
                one_f,
            );
            let mut hl2 = AlignedF32([0.0f32; DEEP_L2]);
            _mm256_store_ps(hl2.0.as_mut_ptr(), _mm256_mul_ps(f0, f0));
            _mm256_store_ps(hl2.0.as_mut_ptr().add(8), _mm256_mul_ps(f1, f1));

            // 4. L2: 16 -> 32 SCReLU (4x __m256 accumulators).
            let l2b_ptr = self.l2b.0.as_ptr().add(out_bucket * DEEP_L3);
            let mut o0 = _mm256_load_ps(l2b_ptr);
            let mut o1 = _mm256_load_ps(l2b_ptr.add(8));
            let mut o2 = _mm256_load_ps(l2b_ptr.add(16));
            let mut o3 = _mm256_load_ps(l2b_ptr.add(24));
            let l2w_base = self.l2w_t.0.as_ptr().add(out_bucket * DEEP_L2 * DEEP_L3);
            for j in 0..DEEP_L2 {
                let a_scalar = hl2.0[j];
                if a_scalar == 0.0 {
                    continue;
                }
                let a_vec = _mm256_set1_ps(a_scalar);
                let wp = l2w_base.add(j * DEEP_L3);
                #[cfg(target_feature = "fma")]
                {
                    o0 = _mm256_fmadd_ps(a_vec, _mm256_load_ps(wp), o0);
                    o1 = _mm256_fmadd_ps(a_vec, _mm256_load_ps(wp.add(8)), o1);
                    o2 = _mm256_fmadd_ps(a_vec, _mm256_load_ps(wp.add(16)), o2);
                    o3 = _mm256_fmadd_ps(a_vec, _mm256_load_ps(wp.add(24)), o3);
                }
                #[cfg(not(target_feature = "fma"))]
                {
                    o0 = _mm256_add_ps(o0, _mm256_mul_ps(a_vec, _mm256_load_ps(wp)));
                    o1 = _mm256_add_ps(o1, _mm256_mul_ps(a_vec, _mm256_load_ps(wp.add(8))));
                    o2 = _mm256_add_ps(o2, _mm256_mul_ps(a_vec, _mm256_load_ps(wp.add(16))));
                    o3 = _mm256_add_ps(o3, _mm256_mul_ps(a_vec, _mm256_load_ps(wp.add(24))));
                }
            }

            // 5. SCReLU + L3 dot: 32 -> 1.
            let c0 = _mm256_min_ps(_mm256_max_ps(o0, zero_f), one_f);
            let c1 = _mm256_min_ps(_mm256_max_ps(o1, zero_f), one_f);
            let c2 = _mm256_min_ps(_mm256_max_ps(o2, zero_f), one_f);
            let c3 = _mm256_min_ps(_mm256_max_ps(o3, zero_f), one_f);
            let l3w_ptr = self.l3w.0.as_ptr().add(out_bucket * DEEP_L3);
            let mut sum_v = _mm256_mul_ps(_mm256_mul_ps(c0, c0), _mm256_load_ps(l3w_ptr));
            sum_v = _mm256_add_ps(
                sum_v,
                _mm256_mul_ps(_mm256_mul_ps(c1, c1), _mm256_load_ps(l3w_ptr.add(8))),
            );
            sum_v = _mm256_add_ps(
                sum_v,
                _mm256_mul_ps(_mm256_mul_ps(c2, c2), _mm256_load_ps(l3w_ptr.add(16))),
            );
            sum_v = _mm256_add_ps(
                sum_v,
                _mm256_mul_ps(_mm256_mul_ps(c3, c3), _mm256_load_ps(l3w_ptr.add(24))),
            );
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum_v);
            let mut total = self.l3b[out_bucket];
            for v in lanes {
                total += v;
            }
            return (total * (EVAL_SCALE as f32)).round() as i32;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::*;
            const L1_DEQUANT: f32 = 512.0 / (255.0 * 255.0 * 64.0);

            let zero_i = i16x8_splat(0);
            let qmax = i16x8_splat(QA as i16);
            let mut p = AlignedU8([0u8; 1024]);

            for (acc_ptr, dst_off) in [(stm_acc.as_ptr(), 0usize), (ntm_acc.as_ptr(), 512usize)] {
                let mut i = 0usize;
                while i < 512 {
                    let a0 = i16x8_min(
                        i16x8_max(v128_load(acc_ptr.add(i) as *const v128), zero_i),
                        qmax,
                    );
                    let b0 = i16x8_min(
                        i16x8_max(v128_load(acc_ptr.add(i + 512) as *const v128), zero_i),
                        qmax,
                    );
                    let a1 = i16x8_min(
                        i16x8_max(v128_load(acc_ptr.add(i + 8) as *const v128), zero_i),
                        qmax,
                    );
                    let b1 = i16x8_min(
                        i16x8_max(v128_load(acc_ptr.add(i + 520) as *const v128), zero_i),
                        qmax,
                    );
                    let lo = u16x8_shr(i16x8_mul(a0, b0), 9);
                    let hi = u16x8_shr(i16x8_mul(a1, b1), 9);
                    v128_store(
                        p.0.as_mut_ptr().add(dst_off + i) as *mut v128,
                        u8x16_narrow_i16x8(lo, hi),
                    );
                    i += 16;
                }
            }

            let mut acc = [0i32; DEEP_L2];
            let w_base = self.l1w_packed.0.as_ptr().add(out_bucket * 256 * 64);
            let p_u32 = p.0.as_ptr() as *const u32;
            for blk in 0..256 {
                let v32 = *p_u32.add(blk);
                if v32 == 0 {
                    continue;
                }
                let base = blk * 4;
                let v0 = p.0[base] as i32;
                let v1 = p.0[base + 1] as i32;
                let v2 = p.0[base + 2] as i32;
                let v3 = p.0[base + 3] as i32;
                let wp = w_base.add(blk * 64);
                for half in 0..2 {
                    let hp = wp.add(half * 32);
                    for lane in 0..8 {
                        let lp = hp.add(lane * 4);
                        acc[half * 8 + lane] += v0 * (*lp as i32)
                            + v1 * (*lp.add(1) as i32)
                            + v2 * (*lp.add(2) as i32)
                            + v3 * (*lp.add(3) as i32);
                    }
                }
            }

            let mut hl2 = [0.0f32; DEEP_L2];
            for j in 0..DEEP_L2 {
                let x = ((acc[j] as f32) * L1_DEQUANT + self.l1b[out_bucket][j]).clamp(0.0, 1.0);
                hl2[j] = x * x;
            }

            let l2b_ptr = self.l2b.0.as_ptr().add(out_bucket * DEEP_L3);
            let mut o = [v128_load(l2b_ptr as *const v128); 8];
            for g in 0..8 {
                o[g] = v128_load(l2b_ptr.add(g * 4) as *const v128);
            }
            let l2w_base = self.l2w_t.0.as_ptr().add(out_bucket * DEEP_L2 * DEEP_L3);
            for j in 0..DEEP_L2 {
                if hl2[j] == 0.0 {
                    continue;
                }
                let av = f32x4_splat(hl2[j]);
                let wp = l2w_base.add(j * DEEP_L3);
                for g in 0..8 {
                    o[g] = f32x4_add(o[g], f32x4_mul(av, v128_load(wp.add(g * 4) as *const v128)));
                }
            }
            let zero_f = f32x4_splat(0.0);
            let one_f = f32x4_splat(1.0);
            let l3w_ptr = self.l3w.0.as_ptr().add(out_bucket * DEEP_L3);
            let mut sum_v = f32x4_splat(0.0);
            for g in 0..8 {
                let c = f32x4_min(f32x4_max(o[g], zero_f), one_f);
                let sq = f32x4_mul(c, c);
                sum_v = f32x4_add(sum_v, f32x4_mul(sq, v128_load(l3w_ptr.add(g * 4) as *const v128)));
            }
            let total = self.l3b[out_bucket]
                + f32x4_extract_lane::<0>(sum_v)
                + f32x4_extract_lane::<1>(sum_v)
                + f32x4_extract_lane::<2>(sum_v)
                + f32x4_extract_lane::<3>(sum_v);
            return (total * (EVAL_SCALE as f32)).round() as i32;
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            self.forward_scalar(stm_acc, ntm_acc, out_bucket)
        }
    }
}

#[derive(Clone)]
struct FinnyEntry<const HL: usize> {
    piece_bb: [u64; 6],
    color_bb: [u64; 2],
    acc: AlignedAcc<HL>,
    initialized: bool,
}

impl<const HL: usize> Default for FinnyEntry<HL> {
    fn default() -> Self {
        Self {
            piece_bb: [0; 6],
            color_bb: [0; 2],
            acc: AlignedAcc::default(),
            initialized: false,
        }
    }
}

/// Finny Table caching `(piece_bb, color_bb, acc)` per `[perspective][mirror][bucket]`.
pub struct FinnyTable<const HL: usize, const INPUT_BUCKETS: usize> {
    entries: Vec<FinnyEntry<HL>>,
}

impl<const HL: usize, const INPUT_BUCKETS: usize> Default for FinnyTable<HL, INPUT_BUCKETS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const HL: usize, const INPUT_BUCKETS: usize> FinnyTable<HL, INPUT_BUCKETS> {
    pub fn new() -> Self {
        Self {
            entries: vec![FinnyEntry::default(); 2 * 2 * INPUT_BUCKETS],
        }
    }

    pub fn clear(&mut self) {
        for e in &mut self.entries {
            e.initialized = false;
        }
    }

    #[inline]
    pub fn refresh_perspective(
        &mut self,
        l0: &L0Table<HL, INPUT_BUCKETS>,
        pos: &Position,
        persp: usize,
        out: &mut AlignedAcc<HL>,
    ) {
        let ksq_rel = perspective_ksq_rel(pos, persp);
        let (bucket, flip) = king_bucket_and_flip::<INPUT_BUCKETS>(ksq_rel);
        let mirror_idx = (flip != 0) as usize;
        let idx = (persp * 2 + mirror_idx) * INPUT_BUCKETS + bucket;
        let entry = &mut self.entries[idx];

        if !entry.initialized {
            entry.piece_bb = [0; 6];
            entry.color_bb = [0; 2];
            l0.load_l0b(&mut entry.acc);
            entry.initialized = true;
        }

        for color in [Color::White, Color::Black] {
            let c_idx = color.index();
            for pt in PieceType::ALL {
                let p_idx = pt.index();
                let old_bb = entry.piece_bb[p_idx] & entry.color_bb[c_idx];
                let new_bb = pos.piece_bb[p_idx] & pos.color_bb[c_idx];
                if old_bb == new_bb {
                    continue;
                }
                let piece = Piece::new(color, pt);
                let mut added = new_bb & !old_bb;
                while added != 0 {
                    let sq = pop_lsb(&mut added);
                    let feat = feature_index(bucket, flip, persp, piece, sq);
                    l0.add_feature_inplace(&mut entry.acc, feat);
                }
                let mut removed = old_bb & !new_bb;
                while removed != 0 {
                    let sq = pop_lsb(&mut removed);
                    let feat = feature_index(bucket, flip, persp, piece, sq);
                    l0.sub_feature_inplace(&mut entry.acc, feat);
                }
            }
        }
        entry.piece_bb = pos.piece_bb;
        entry.color_bb = pos.color_bb;
        out.copy_from(&entry.acc);
    }
}

#[derive(Copy, Clone)]
pub struct DirtyMove {
    from: Square,
    to: Square,
    moving: Piece,
    captured: Piece,
    promo: Piece,
    cap_sq: Square,
    rook_from: Square,
    rook_to: Square,
    rook_piece: Piece,
    is_castle: bool,
    is_null: bool,
    w_ksq_after: u8,
    b_ksq_after: u8,
    w_ksq_before: u8,
    b_ksq_before: u8,
}

impl DirtyMove {
    pub const NULL: DirtyMove = DirtyMove {
        from: Square(0),
        to: Square(0),
        moving: Piece::NONE,
        captured: Piece::NONE,
        promo: Piece::NONE,
        cap_sq: Square(0),
        rook_from: Square(0),
        rook_to: Square(0),
        rook_piece: Piece::NONE,
        is_castle: false,
        is_null: true,
        w_ksq_after: 0,
        b_ksq_after: 0,
        w_ksq_before: 0,
        b_ksq_before: 0,
    };

    #[inline(always)]
    pub fn from_position_move(pos_before: &Position, mv: Move) -> Self {
        let from = mv.from();
        let to = mv.to();
        let us = pos_before.side;
        let them = us.flip();
        let moving = pos_before.piece_at(from);
        let flags = mv.flags();
        let w_before = pos_before.king_square(Color::White).0;
        let b_before = pos_before.king_square(Color::Black).0;
        let mut w_after = w_before;
        let mut b_after = b_before;
        if moving.piece_type() == PieceType::King {
            if us == Color::White {
                w_after = to.0;
            } else {
                b_after = to.0;
            }
        }

        let (captured, cap_sq) = if flags == Move::FLAG_EN_PASSANT {
            let cs = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            (Piece::new(them, PieceType::Pawn), cs)
        } else if mv.is_capture() {
            (pos_before.piece_at(to), to)
        } else {
            (Piece::NONE, Square(0))
        };

        let promo = mv
            .promotion_piece()
            .map(|pt| Piece::new(us, pt))
            .unwrap_or(Piece::NONE);

        let (is_castle, rook_from, rook_to, rook_piece) = if flags == Move::FLAG_KING_CASTLE {
            if us == Color::White {
                (true, Square::H1, Square::F1, Piece::W_ROOK)
            } else {
                (true, Square::H8, Square::F8, Piece::B_ROOK)
            }
        } else if flags == Move::FLAG_QUEEN_CASTLE {
            if us == Color::White {
                (true, Square::A1, Square::D1, Piece::W_ROOK)
            } else {
                (true, Square::A8, Square::D8, Piece::B_ROOK)
            }
        } else {
            (false, Square(0), Square(0), Piece::NONE)
        };

        Self {
            from,
            to,
            moving,
            captured,
            promo,
            cap_sq,
            rook_from,
            rook_to,
            rook_piece,
            is_castle,
            is_null: false,
            w_ksq_after: w_after,
            b_ksq_after: b_after,
            w_ksq_before: w_before,
            b_ksq_before: b_before,
        }
    }
}

/// Lazy incremental accumulator stack paired with a `FinnyTable`.
pub struct AccStack<const HL: usize, const INPUT_BUCKETS: usize> {
    accs: Vec<[AlignedAcc<HL>; 2]>,
    synced: Vec<[bool; 2]>,
    dirty: Vec<DirtyMove>,
    finny: FinnyTable<HL, INPUT_BUCKETS>,
}

impl<const HL: usize, const INPUT_BUCKETS: usize> AccStack<HL, INPUT_BUCKETS> {
    pub fn new(max_ply: usize) -> Self {
        let cap = max_ply + 8;
        Self {
            accs: vec![[AlignedAcc::default(), AlignedAcc::default()]; cap],
            synced: vec![[false; 2]; cap],
            dirty: vec![DirtyMove::NULL; cap],
            finny: FinnyTable::new(),
        }
    }

    #[inline(always)]
    pub fn reset_root(&mut self) {
        self.synced[0] = [false, false];
    }

    #[inline(always)]
    pub fn push_move(&mut self, ply: usize, dm: DirtyMove) {
        let next = ply + 1;
        if next < self.dirty.len() {
            self.dirty[next] = dm;
            self.synced[next] = [false, false];
        }
    }

    #[inline(always)]
    pub fn push_null(&mut self, ply: usize) {
        let next = ply + 1;
        if next < self.dirty.len() {
            self.dirty[next] = DirtyMove::NULL;
            self.synced[next] = [false, false];
        }
    }

    #[inline]
    pub fn ensure_synced(&mut self, l0: &L0Table<HL, INPUT_BUCKETS>, pos: &Position, ply: usize) {
        for persp in 0..2 {
            if self.synced[ply][persp] {
                continue;
            }
            let mut base = ply;
            let mut needs_refresh = false;
            while base > 0 && !self.synced[base][persp] {
                let dm = self.dirty[base];
                if !dm.is_null {
                    let (kb, ka) = if persp == 0 {
                        (dm.w_ksq_before, dm.w_ksq_after)
                    } else {
                        (dm.b_ksq_before ^ 56, dm.b_ksq_after ^ 56)
                    };
                    if kb != ka
                        && king_bucket_and_flip::<INPUT_BUCKETS>(kb)
                            != king_bucket_and_flip::<INPUT_BUCKETS>(ka)
                    {
                        needs_refresh = true;
                        break;
                    }
                }
                base -= 1;
            }

            if needs_refresh || !self.synced[base][persp] {
                self.finny
                    .refresh_perspective(l0, pos, persp, &mut self.accs[ply][persp]);
                self.synced[ply][persp] = true;
                continue;
            }

            for cur in (base + 1)..=ply {
                let dm = self.dirty[cur];
                let (src_slice, dst_slice) = self.accs.split_at_mut(cur);
                let src = &src_slice[cur - 1][persp];
                let dst = &mut dst_slice[0][persp];
                if dm.is_null {
                    dst.copy_from(src);
                } else {
                    let ksq_rel = if persp == 0 {
                        dm.w_ksq_after
                    } else {
                        dm.b_ksq_after ^ 56
                    };
                    let (bucket, flip) = king_bucket_and_flip::<INPUT_BUCKETS>(ksq_rel);
                    let placed = if dm.promo.is_some() {
                        dm.promo
                    } else {
                        dm.moving
                    };
                    let add1 = feature_index(bucket, flip, persp, placed, dm.to);
                    let sub1 = feature_index(bucket, flip, persp, dm.moving, dm.from);

                    if dm.is_castle {
                        let add2 = feature_index(bucket, flip, persp, dm.rook_piece, dm.rook_to);
                        let sub2 = feature_index(bucket, flip, persp, dm.rook_piece, dm.rook_from);
                        l0.add2_sub2(src, dst, add1, add2, sub1, sub2);
                    } else if dm.captured.is_some() {
                        let sub2 = feature_index(bucket, flip, persp, dm.captured, dm.cap_sq);
                        l0.add1_sub2(src, dst, add1, sub1, sub2);
                    } else {
                        l0.add1_sub1(src, dst, add1, sub1);
                    }
                }
                self.synced[cur][persp] = true;
            }
        }
    }

    #[inline(always)]
    pub fn evaluate_synced(
        &self,
        net: &PairwiseNet<HL, INPUT_BUCKETS>,
        pos: &Position,
        ply: usize,
    ) -> i32 {
        let stm = pos.side.index();
        let ntm = stm ^ 1;
        let ob = output_bucket(pos);
        net.forward_simd(&self.accs[ply][stm].data, &self.accs[ply][ntm].data, ob)
    }

    #[inline]
    pub fn evaluate(
        &mut self,
        net: &PairwiseNet<HL, INPUT_BUCKETS>,
        pos: &Position,
        ply: usize,
    ) -> i32 {
        self.ensure_synced(net.l0(), pos, ply);
        self.evaluate_synced(net, pos, ply)
    }

    #[inline(always)]
    pub fn acc_at(&self, ply: usize, persp: usize) -> &[i16; HL] {
        &self.accs[ply][persp].data
    }
}

pub type BigPairwiseNet = PairwiseNet<1024, 10>;
pub type DeepBigNet = DeepNet<1024, 10>;
pub type FastNet = PairwiseNet<128, 1>;

/// Unified primary big network supporting BOTH single-layer Pairwise CReLU and Deep 4-layer nets.
pub enum BigNet {
    Pairwise1L(BigPairwiseNet),
    Deep4L(DeepBigNet),
}

impl BigNet {
    pub fn from_storage(storage: Box<dyn WeightBytes>) -> Result<Self, String> {
        let bytes = storage.as_ref().as_ref();
        let len = bytes.len();
        let is_chnn = len >= CHNN_HEADER_LEN && &bytes[0..4] == CHNN_MAGIC;
        let eff_len = if is_chnn { len - CHNN_HEADER_LEN } else { len };
        let arch_hint = if is_chnn { bytes[6] } else { 0 };

        if arch_hint == CHNN_ARCH_DEEP_4L
            || eff_len == DeepBigNet::raw_bytes()
            || eff_len == DeepBigNet::padded_bytes()
        {
            return DeepBigNet::from_storage(storage).map(BigNet::Deep4L);
        }
        if arch_hint == CHNN_ARCH_PAIRWISE_1L
            || eff_len == BigPairwiseNet::raw_bytes()
            || eff_len == BigPairwiseNet::padded_bytes()
        {
            return BigPairwiseNet::from_storage(storage).map(BigNet::Pairwise1L);
        }
        Err(format!(
            "unrecognized BigNet byte size: {len} (expected Pairwise1L {}/{} or Deep4L {}/{} +/- {}B CHNN header)",
            BigPairwiseNet::raw_bytes(),
            BigPairwiseNet::padded_bytes(),
            DeepBigNet::raw_bytes(),
            DeepBigNet::padded_bytes(),
            CHNN_HEADER_LEN
        ))
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_storage(Box::new(bytes))
    }

    pub fn arch_name(&self) -> &'static str {
        match self {
            BigNet::Pairwise1L(_) => "pairwise1l",
            BigNet::Deep4L(_) => "deep4l",
        }
    }

    #[inline(always)]
    pub fn l0(&self) -> &L0Table<1024, 10> {
        match self {
            BigNet::Pairwise1L(n) => n.l0(),
            BigNet::Deep4L(n) => n.l0(),
        }
    }

    #[inline]
    pub fn evaluate_stack(
        &self,
        stack: &mut AccStack<1024, 10>,
        pos: &Position,
        ply: usize,
    ) -> i32 {
        stack.ensure_synced(self.l0(), pos, ply);
        let stm = pos.side.index();
        let ntm = stm ^ 1;
        let ob = output_bucket(pos);
        match self {
            BigNet::Pairwise1L(n) => {
                n.forward_simd(stack.acc_at(ply, stm), stack.acc_at(ply, ntm), ob)
            }
            BigNet::Deep4L(n) => {
                n.forward_simd(stack.acc_at(ply, stm), stack.acc_at(ply, ntm), ob)
            }
        }
    }
}

/// Shared read-only Dual-Net handle cloned cheaply across all Lazy SMP threads.
#[derive(Clone)]
pub struct NnueBundle {
    pub big: Option<Arc<BigNet>>,
    pub fast: Option<Arc<FastNet>>,
    /// When BOTH `big` and `fast` are loaded and `dual_threshold > 0`, non-PV nodes
    /// return `fast_eval` directly whenever `fast_eval.abs() > dual_threshold`.
    pub dual_threshold: i32,
    /// Permille scale applied to the final eval (1000 = unchanged). The v1 Deep4L evals are
    /// ~3-6x the magnitude of the old PST eval, so the cp-calibrated pruning margins
    /// (RFP / futility / NMP / aspiration) can be re-scaled without a rebuild.
    pub eval_scale: i32,
}

impl Default for NnueBundle {
    fn default() -> Self {
        Self {
            big: None,
            fast: None,
            dual_threshold: 0,
            // 250 measured best for the v1 Deep4L net: every doubling of the eval scale above
            // this lost Elo (`1000 -> 500 +82.59`, `500 -> 333 +46.60`, `333 -> 250 +29.02`,
            // `250 -> 190 -17.39` at 5+0.05, 60 games each).
            eval_scale: 250,
        }
    }
}

impl NnueBundle {
    pub fn none() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.big.is_none() && self.fast.is_none()
    }

    pub fn summary(&self) -> String {
        let big_label = self.big.as_ref().map(|b| b.arch_name()).unwrap_or("none");
        format!(
            "big={big_label} fast={} dual_threshold={}",
            if self.fast.is_some() { "loaded" } else { "none" },
            self.dual_threshold
        )
    }
}

/// Per-thread Dual-Net accumulator stacks & Finny Tables (allocated only for loaded nets).
pub struct NnueEvalState {
    bundle: NnueBundle,
    big_stack: Option<AccStack<1024, 10>>,
    fast_stack: Option<AccStack<128, 1>>,
}

impl NnueEvalState {
    pub fn new(bundle: NnueBundle, max_ply: usize) -> Self {
        let big_stack = bundle.big.as_ref().map(|_| AccStack::new(max_ply));
        let fast_stack = bundle.fast.as_ref().map(|_| AccStack::new(max_ply));
        Self {
            bundle,
            big_stack,
            fast_stack,
        }
    }

    #[inline(always)]
    pub fn has_nnue(&self) -> bool {
        self.bundle.big.is_some() || self.bundle.fast.is_some()
    }

    #[inline(always)]
    pub fn reset_root(&mut self) {
        if let Some(s) = &mut self.big_stack {
            s.reset_root();
        }
        if let Some(s) = &mut self.fast_stack {
            s.reset_root();
        }
    }

    #[inline(always)]
    pub fn push_move(&mut self, ply: usize, pos_before: &Position, mv: Move) {
        if self.big_stack.is_none() && self.fast_stack.is_none() {
            return;
        }
        let dm = DirtyMove::from_position_move(pos_before, mv);
        if let Some(s) = &mut self.big_stack {
            s.push_move(ply, dm);
        }
        if let Some(s) = &mut self.fast_stack {
            s.push_move(ply, dm);
        }
    }

    #[inline(always)]
    pub fn push_null(&mut self, ply: usize) {
        if let Some(s) = &mut self.big_stack {
            s.push_null(ply);
        }
        if let Some(s) = &mut self.fast_stack {
            s.push_null(ply);
        }
    }

    #[inline(always)]
    pub fn evaluate(&mut self, pos: &Position, ply: usize, is_pv: bool) -> i32 {
        // Fast exit for the no-network configuration (pre-NNUE PST bootstrap):
        // one predictable branch, keeps `eval::evaluate` inlinable in the hot search loop.
        if self.bundle.big.is_none() && self.bundle.fast.is_none() {
            return crate::eval::evaluate(pos);
        }
        // Dual-Net routing (`DualNetThreshold > 0` with BOTH nets loaded):
        //   PV nodes      -> BigNet  (accuracy where moves are actually chosen)
        //   non-PV nodes  -> FastNet (L2-resident, ~1.9 MNPS vs ~0.4 MNPS for Deep4L)
        // The BigNet accumulator is only synced on PV nodes: `AccStack::ensure_synced`
        // walks back to the nearest synced ancestor and replays the recorded DirtyMoves,
        // so skipping non-PV evaluations is correct and keeps the fast path cheap.
        let raw_ev = if self.bundle.dual_threshold > 0 && !is_pv && self.bundle.big.is_some() {
            match (self.bundle.fast.as_ref(), self.fast_stack.as_mut()) {
                (Some(fast), Some(fast_st)) => Some(fast_st.evaluate(fast, pos, ply)),
                _ => None,
            }
        } else {
            None
        };
        if let Some(ev) = raw_ev {
            return (scale_nnue_eval(pos, ev) * self.bundle.eval_scale) / 1000;
        }
        if let (Some(big), Some(big_st)) = (self.bundle.big.as_ref(), self.big_stack.as_mut()) {
            return (scale_nnue_eval(pos, big.evaluate_stack(big_st, pos, ply))
                * self.bundle.eval_scale)
                / 1000;
        }
        if let (Some(fast), Some(fast_st)) = (self.bundle.fast.as_ref(), self.fast_stack.as_mut()) {
            return (scale_nnue_eval(pos, fast_st.evaluate(fast, pos, ply))
                * self.bundle.eval_scale)
                / 1000;
        }
        crate::eval::evaluate(pos)
    }
}

/// Active SIMD kernel label for diagnostics.
pub const fn simd_backend_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        "avx2"
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

/// Generate a deterministic synthetic weight buffer matching `PairwiseNet<HL, INPUT_BUCKETS>` for tests.
pub fn make_synthetic_weights<const HL: usize, const INPUT_BUCKETS: usize>(seed: u64) -> Vec<u8> {
    let total_i16 = PairwiseNet::<HL, INPUT_BUCKETS>::raw_bytes() / 2;
    let l0_end =
        PairwiseNet::<HL, INPUT_BUCKETS>::l0w_len() + PairwiseNet::<HL, INPUT_BUCKETS>::l0b_len();
    let l1w_end = l0_end + PairwiseNet::<HL, INPUT_BUCKETS>::l1w_len();
    let mut out = Vec::with_capacity(total_i16 * 2);
    let mut s = seed;
    for idx in 0..total_i16 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let val: i16 = if idx < l0_end {
            ((z % 41) as i16) - 18
        } else if idx < l1w_end {
            ((z % 127) as i16) - 63
        } else {
            ((z % 2001) as i16) - 1000
        };
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Generate a deterministic synthetic weight buffer matching `DeepNet<1024, 10>` for tests.
pub fn make_synthetic_deep4l_weights(seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(DeepBigNet::raw_bytes());
    let mut s = seed;
    let mut next_u64 = || -> u64 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    // l0w + l0b (i16, exercise full clamping & non-zero sparse activations).
    for _ in 0..(DeepBigNet::l0w_len() + DeepBigNet::l0b_len()) {
        let v = ((next_u64() % 45) as i16) - 14;
        out.extend_from_slice(&v.to_le_bytes());
    }
    // l1w (i8 in [-127, 127]).
    for _ in 0..DeepBigNet::l1w_bytes() {
        let v = ((next_u64() % 127) as i8) - 63;
        out.push(v as u8);
    }
    // l1b (f32 around +0.25 so SCReLU stays active!).
    for _ in 0..(OUTPUT_BUCKETS * DEEP_L2) {
        let v = (((next_u64() % 1000) as f32) / 1000.0) - 0.15;
        out.extend_from_slice(&v.to_le_bytes());
    }
    // l2w (f32).
    for _ in 0..(OUTPUT_BUCKETS * DEEP_L3 * DEEP_L2) {
        let v = (((next_u64() % 1000) as f32) / 1000.0) - 0.45;
        out.extend_from_slice(&v.to_le_bytes());
    }
    // l2b (f32 around +0.2).
    for _ in 0..(OUTPUT_BUCKETS * DEEP_L3) {
        let v = (((next_u64() % 1000) as f32) / 2000.0) + 0.05;
        out.extend_from_slice(&v.to_le_bytes());
    }
    // l3w (f32).
    for _ in 0..(OUTPUT_BUCKETS * DEEP_L3) {
        let v = (((next_u64() % 1000) as f32) / 500.0) - 1.0;
        out.extend_from_slice(&v.to_le_bytes());
    }
    // l3b (f32).
    for _ in 0..OUTPUT_BUCKETS {
        let v = (((next_u64() % 1000) as f32) / 2000.0) - 0.25;
        out.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(out.len(), DeepBigNet::raw_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_legal, MoveList};
    use crate::STARTPOS_FEN;

    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const POS3: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    const POS4: &str = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    const POS5: &str = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";

    #[test]
    fn exact_model_byte_sizes() {
        assert_eq!(FastNet::raw_bytes(), 198_928);
        assert_eq!(FastNet::padded_bytes(), 198_976);
        assert_eq!(BigPairwiseNet::raw_bytes(), 15_747_088);
        assert_eq!(BigPairwiseNet::padded_bytes(), 15_747_136);
        assert_eq!(DeepBigNet::raw_bytes(), 15_880_736);
        assert_eq!(DeepBigNet::padded_bytes(), 15_880_768);
    }

    #[test]
    fn accepts_bullet_64b_padded_quantised_bin() {
        let mut fast_p = make_synthetic_weights::<128, 1>(0x5555);
        fast_p.resize(FastNet::padded_bytes(), 0);
        assert!(FastNet::from_bytes(fast_p).is_ok());

        let mut big_p = make_synthetic_weights::<1024, 10>(0x6666);
        big_p.resize(BigPairwiseNet::padded_bytes(), 0);
        assert_eq!(BigNet::from_bytes(big_p).unwrap().arch_name(), "pairwise1l");

        let mut deep_p = make_synthetic_deep4l_weights(0x7777);
        deep_p.resize(DeepBigNet::padded_bytes(), 0);
        assert_eq!(BigNet::from_bytes(deep_p).unwrap().arch_name(), "deep4l");
    }

    #[test]
    fn simd_matches_scalar_bit_exact_big_and_fast() {
        crate::init();
        let big = BigPairwiseNet::from_bytes(make_synthetic_weights::<1024, 10>(0x1111)).unwrap();
        let fast = FastNet::from_bytes(make_synthetic_weights::<128, 1>(0x2222)).unwrap();

        let fens = [STARTPOS_FEN, KIWIPETE, POS3, POS4, POS5];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let ob = output_bucket(&pos);
            let mut b0 = AlignedAcc::<1024>::default();
            let mut b1 = AlignedAcc::<1024>::default();
            big.refresh_full(&pos, 0, &mut b0);
            big.refresh_full(&pos, 1, &mut b1);
            let (bs, bn) = if pos.side == Color::White {
                (&b0.data, &b1.data)
            } else {
                (&b1.data, &b0.data)
            };
            assert_eq!(
                big.forward_simd(bs, bn, ob),
                big.forward_scalar(bs, bn, ob),
                "BigNet SIMD != scalar ({}) in {fen}",
                simd_backend_name()
            );

            let mut f0 = AlignedAcc::<128>::default();
            let mut f1 = AlignedAcc::<128>::default();
            fast.refresh_full(&pos, 0, &mut f0);
            fast.refresh_full(&pos, 1, &mut f1);
            let (fs, fn_) = if pos.side == Color::White {
                (&f0.data, &f1.data)
            } else {
                (&f1.data, &f0.data)
            };
            assert_eq!(
                fast.forward_simd(fs, fn_, ob),
                fast.forward_scalar(fs, fn_, ob),
                "FastNet SIMD != scalar ({}) in {fen}",
                simd_backend_name()
            );
        }
    }

    #[test]
    fn deep4l_simd_matches_scalar_all_5_positions() {
        crate::init();
        let deep = DeepBigNet::from_bytes(make_synthetic_deep4l_weights(0xABCD)).unwrap();
        let fens = [STARTPOS_FEN, KIWIPETE, POS3, POS4, POS5];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let ob = output_bucket(&pos);
            let mut a0 = AlignedAcc::<1024>::default();
            let mut a1 = AlignedAcc::<1024>::default();
            deep.refresh_full(&pos, 0, &mut a0);
            deep.refresh_full(&pos, 1, &mut a1);
            let (s, n) = if pos.side == Color::White {
                (&a0.data, &a1.data)
            } else {
                (&a1.data, &a0.data)
            };
            let simd = deep.forward_simd(s, n, ob);
            let scalar = deep.forward_scalar(s, n, ob);
            assert!(
                (simd - scalar).abs() <= 1,
                "Deep4L SIMD ({simd}) != scalar ({scalar}) on {fen} [{}]",
                simd_backend_name()
            );
        }
    }

    fn verify_incremental_perft<const HL: usize, const IB: usize>(
        l0: &L0Table<HL, IB>,
        eval_fn: &impl Fn(&[i16; HL], &[i16; HL], usize) -> i32,
        scalar_fn: &impl Fn(&[i16; HL], &[i16; HL], usize) -> i32,
        stack: &mut AccStack<HL, IB>,
        pos: &mut Position,
        depth: u32,
        ply: usize,
        tol: i32,
    ) {
        stack.ensure_synced(l0, pos, ply);
        let stm = pos.side.index();
        let ntm = stm ^ 1;
        let ob = output_bucket(pos);
        let inc_eval = eval_fn(stack.acc_at(ply, stm), stack.acc_at(ply, ntm), ob);

        let mut ref0 = AlignedAcc::<HL>::default();
        let mut ref1 = AlignedAcc::<HL>::default();
        l0.refresh_full(pos, 0, &mut ref0);
        l0.refresh_full(pos, 1, &mut ref1);
        assert_eq!(
            stack.acc_at(ply, 0),
            &ref0.data,
            "W acc mismatch ply={ply} fen={}",
            pos.to_fen()
        );
        assert_eq!(
            stack.acc_at(ply, 1),
            &ref1.data,
            "B acc mismatch ply={ply} fen={}",
            pos.to_fen()
        );
        let (rs, rn) = if pos.side == Color::White {
            (&ref0.data, &ref1.data)
        } else {
            (&ref1.data, &ref0.data)
        };
        let ref_eval = scalar_fn(rs, rn, ob);
        assert!(
            (inc_eval - ref_eval).abs() <= tol,
            "eval mismatch inc={inc_eval} ref={ref_eval} ply={ply} fen={}",
            pos.to_fen()
        );

        if depth == 0 {
            return;
        }
        let mut list = MoveList::new();
        generate_legal(pos, &mut list);
        let step = if depth >= 3 && list.len() > 24 { 2 } else { 1 };
        let mut i = 0;
        while i < list.len() {
            let mv = list.get(i);
            let dm = DirtyMove::from_position_move(pos, mv);
            stack.push_move(ply, dm);
            pos.make_move(mv);
            verify_incremental_perft(l0, eval_fn, scalar_fn, stack, pos, depth - 1, ply + 1, tol);
            pos.unmake_move(mv);
            i += step;
        }
    }

    #[test]
    fn incremental_and_finny_parity_all_5_positions() {
        crate::init();
        let fast = FastNet::from_bytes(make_synthetic_weights::<128, 1>(0x3333)).unwrap();
        let big = BigPairwiseNet::from_bytes(make_synthetic_weights::<1024, 10>(0x4444)).unwrap();
        let deep = DeepBigNet::from_bytes(make_synthetic_deep4l_weights(0x8888)).unwrap();

        let cases = [
            (STARTPOS_FEN, 2),
            (KIWIPETE, 2),
            (POS3, 2),
            (POS4, 2),
            (POS5, 2),
        ];
        for (fen, depth) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut fast_st = AccStack::<128, 1>::new(64);
            fast_st.reset_root();
            verify_incremental_perft(
                fast.l0(),
                &|s, n, ob| fast.forward_simd(s, n, ob),
                &|s, n, ob| fast.forward_scalar(s, n, ob),
                &mut fast_st,
                &mut pos,
                depth,
                0,
                0,
            );

            let mut big_st = AccStack::<1024, 10>::new(64);
            big_st.reset_root();
            verify_incremental_perft(
                big.l0(),
                &|s, n, ob| big.forward_simd(s, n, ob),
                &|s, n, ob| big.forward_scalar(s, n, ob),
                &mut big_st,
                &mut pos,
                depth,
                0,
                0,
            );

            let mut deep_st = AccStack::<1024, 10>::new(64);
            deep_st.reset_root();
            verify_incremental_perft(
                deep.l0(),
                &|s, n, ob| deep.forward_simd(s, n, ob),
                &|s, n, ob| deep.forward_scalar(s, n, ob),
                &mut deep_st,
                &mut pos,
                depth,
                0,
                1,
            );
        }

        // Explicitly exercise king bucket crossing + horizontal file mirroring (d1 -> e1 -> g1).
        let mut mirror_pos =
            Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let mut big_st = AccStack::<1024, 10>::new(64);
        big_st.reset_root();
        verify_incremental_perft(
            deep.l0(),
            &|s, n, ob| deep.forward_simd(s, n, ob),
            &|s, n, ob| deep.forward_scalar(s, n, ob),
            &mut big_st,
            &mut mirror_pos,
            2,
            0,
            1,
        );
    }

    #[test]
    fn scale_nnue_eval_complexity_and_50move_decay() {
        crate::init();
        let sp = Position::startpos();
        let eg = Position::from_fen("8/8/8/8/8/4k3/4R3/4K3 w - - 0 1").unwrap();
        let eg_hmc = Position::from_fen("8/8/8/8/8/4k3/4R3/4K3 w - - 80 1").unwrap();
        let s_sp = scale_nnue_eval(&sp, 200);
        let s_eg = scale_nnue_eval(&eg, 200);
        let s_hmc = scale_nnue_eval(&eg_hmc, 200);
        assert!(s_sp > s_eg, "middlegame should retain more eval than low-material endgame");
        assert!(s_eg > s_hmc, "high halfmove clock should decay eval toward 0");
    }

    /// Per-node inference cost microbenchmark (run with `--ignored --nocapture`).
    /// Models the real search pattern: one incremental accumulator update + one eval per node.
    #[test]
    #[ignore]
    fn bench_eval_ns_per_node() {
        use std::time::Instant;
        crate::init();
        let pos =
            Position::from_fen("r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 2 8")
                .unwrap();
        let mut list = MoveList::new();
        generate_legal(&pos, &mut list);
        // quiet, non-king moves so the Finny refresh path is not triggered
        let mvs: Vec<Move> = (0..list.len())
            .map(|i| list.get(i))
            .filter(|m| !m.is_capture() && !m.is_promotion() && pos.piece_at(m.from()).piece_type() != PieceType::King)
            .collect();
        assert!(!mvs.is_empty());

        let deep = BigNet::Deep4L(DeepBigNet::from_bytes(make_synthetic_deep4l_weights(0x7777)).unwrap());
        let big = BigNet::Pairwise1L(BigPairwiseNet::from_bytes(make_synthetic_weights::<1024, 10>(0x1111)).unwrap());
        let fast = FastNet::from_bytes(make_synthetic_weights::<128, 1>(0x2222)).unwrap();

        let cases: Vec<(&str, NnueBundle)> = vec![
            ("pst", NnueBundle::none()),
            ("fast128", NnueBundle { big: None, fast: Some(std::sync::Arc::new(fast)), dual_threshold: 0, eval_scale: 1000 }),
            ("pairwise1024", NnueBundle { big: Some(std::sync::Arc::new(big)), fast: None, dual_threshold: 0, eval_scale: 1000 }),
            ("deep4l1024", NnueBundle { big: Some(std::sync::Arc::new(deep)), fast: None, dual_threshold: 0, eval_scale: 1000 }),
        ];

        for (name, bundle) in cases {
            let mut st = NnueEvalState::new(bundle, 140);
            st.reset_root();
            let _ = st.evaluate(&pos, 0, true);
            let n = 200_000usize;
            let t0 = Instant::now();
            let mut acc = 0i64;
            for i in 0..n {
                let mv = mvs[i % mvs.len()];
                st.push_move(0, &pos, mv);
                acc = acc.wrapping_add(st.evaluate(&pos, 1, false) as i64);
            }
            let ns = t0.elapsed().as_nanos() as f64 / n as f64;
            println!("{name:14} {ns:8.1} ns/eval   ({:.2} M eval/s)   checksum={acc}", 1000.0 / ns);
        }
    }
}
