//! Precomputed attack tables, collinear ray masks, and dual-backend sliding attacks
//! (Skylake hardware BMI2 `_pext_u64` + portable plain magic bitboards fallback).

use crate::types::{Color, Square};
use std::sync::OnceLock;

pub const KNIGHT_ATTACKS: [u64; 64] = init_knight_attacks();
pub const KING_ATTACKS: [u64; 64] = init_king_attacks();
pub const PAWN_ATTACKS: [[u64; 64]; 2] = init_pawn_attacks();
pub const BETWEEN: [[u64; 64]; 64] = init_between();
pub const LINE: [[u64; 64]; 64] = init_line();
pub const BISHOP_MASKS: [u64; 64] = init_bishop_masks();
pub const ROOK_MASKS: [u64; 64] = init_rook_masks();

const fn init_knight_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let deltas: [(i8, i8); 8] = [
        (-2, -1), (-2, 1), (-1, -2), (-1, 2),
        (1, -2), (1, 2), (2, -1), (2, 1),
    ];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i8;
        let r = (sq >> 3) as i8;
        let mut bb = 0u64;
        let mut i = 0;
        while i < 8 {
            let nf = f + deltas[i].0;
            let nr = r + deltas[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                bb |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        table[sq] = bb;
        sq += 1;
    }
    table
}

const fn init_king_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i8;
        let r = (sq >> 3) as i8;
        let mut bb = 0u64;
        let mut df = -1i8;
        while df <= 1 {
            let mut dr = -1i8;
            while dr <= 1 {
                if df != 0 || dr != 0 {
                    let nf = f + df;
                    let nr = r + dr;
                    if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                        bb |= 1u64 << (nr * 8 + nf);
                    }
                }
                dr += 1;
            }
            df += 1;
        }
        table[sq] = bb;
        sq += 1;
    }
    table
}

const fn init_pawn_attacks() -> [[u64; 64]; 2] {
    let mut table = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i8;
        let r = (sq >> 3) as i8;
        let mut w = 0u64;
        if r < 7 {
            if f > 0 {
                w |= 1u64 << ((r + 1) * 8 + (f - 1));
            }
            if f < 7 {
                w |= 1u64 << ((r + 1) * 8 + (f + 1));
            }
        }
        let mut b = 0u64;
        if r > 0 {
            if f > 0 {
                b |= 1u64 << ((r - 1) * 8 + (f - 1));
            }
            if f < 7 {
                b |= 1u64 << ((r - 1) * 8 + (f + 1));
            }
        }
        table[0][sq] = w;
        table[1][sq] = b;
        sq += 1;
    }
    table
}

const fn sign_i8(x: i8) -> i8 {
    if x > 0 {
        1
    } else if x < 0 {
        -1
    } else {
        0
    }
}

const fn abs_i8(x: i8) -> i8 {
    if x < 0 { -x } else { x }
}

const fn init_between() -> [[u64; 64]; 64] {
    let mut table = [[0u64; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let af = (a & 7) as i8;
        let ar = (a >> 3) as i8;
        let mut b = 0;
        while b < 64 {
            let bf = (b & 7) as i8;
            let br = (b >> 3) as i8;
            let df = bf - af;
            let dr = br - ar;
            if (df == 0 || dr == 0 || abs_i8(df) == abs_i8(dr)) && a != b {
                let sf = sign_i8(df);
                let sr = sign_i8(dr);
                let mut cf = af + sf;
                let mut cr = ar + sr;
                let mut bb = 0u64;
                while cf != bf || cr != br {
                    bb |= 1u64 << (cr * 8 + cf);
                    cf += sf;
                    cr += sr;
                }
                table[a][b] = bb;
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const fn init_line() -> [[u64; 64]; 64] {
    let mut table = [[0u64; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let af = (a & 7) as i8;
        let ar = (a >> 3) as i8;
        let mut b = 0;
        while b < 64 {
            let bf = (b & 7) as i8;
            let br = (b >> 3) as i8;
            let df = bf - af;
            let dr = br - ar;
            if (df == 0 || dr == 0 || abs_i8(df) == abs_i8(dr)) && a != b {
                let sf = sign_i8(df);
                let sr = sign_i8(dr);
                let mut bb = 0u64;
                let mut cf = af;
                let mut cr = ar;
                while cf >= 0 && cf < 8 && cr >= 0 && cr < 8 {
                    bb |= 1u64 << (cr * 8 + cf);
                    cf += sf;
                    cr += sr;
                }
                cf = af - sf;
                cr = ar - sr;
                while cf >= 0 && cf < 8 && cr >= 0 && cr < 8 {
                    bb |= 1u64 << (cr * 8 + cf);
                    cf -= sf;
                    cr -= sr;
                }
                table[a][b] = bb;
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const fn init_bishop_masks() -> [u64; 64] {
    let mut masks = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i8;
        let r = (sq >> 3) as i8;
        let mut bb = 0u64;
        let mut i = 1i8;
        while f + i < 7 && r + i < 7 {
            bb |= 1u64 << ((r + i) * 8 + (f + i));
            i += 1;
        }
        i = 1;
        while f - i > 0 && r + i < 7 {
            bb |= 1u64 << ((r + i) * 8 + (f - i));
            i += 1;
        }
        i = 1;
        while f + i < 7 && r - i > 0 {
            bb |= 1u64 << ((r - i) * 8 + (f + i));
            i += 1;
        }
        i = 1;
        while f - i > 0 && r - i > 0 {
            bb |= 1u64 << ((r - i) * 8 + (f - i));
            i += 1;
        }
        masks[sq] = bb;
        sq += 1;
    }
    masks
}

const fn init_rook_masks() -> [u64; 64] {
    let mut masks = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq & 7) as i8;
        let r = (sq >> 3) as i8;
        let mut bb = 0u64;
        let mut nf = f + 1;
        while nf < 7 {
            bb |= 1u64 << (r * 8 + nf);
            nf += 1;
        }
        nf = f - 1;
        while nf > 0 {
            bb |= 1u64 << (r * 8 + nf);
            nf -= 1;
        }
        let mut nr = r + 1;
        while nr < 7 {
            bb |= 1u64 << (nr * 8 + f);
            nr += 1;
        }
        nr = r - 1;
        while nr > 0 {
            bb |= 1u64 << (nr * 8 + f);
            nr -= 1;
        }
        masks[sq] = bb;
        sq += 1;
    }
    masks
}

/// Exact reference ray-caster for bishop attacks (used for table init & tests).
pub const fn bishop_attacks_slow(sq: Square, occ: u64) -> u64 {
    let f = (sq.0 & 7) as i8;
    let r = (sq.0 >> 3) as i8;
    let dirs: [(i8, i8); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut bb = 0u64;
    let mut d = 0;
    while d < 4 {
        let mut nf = f + dirs[d].0;
        let mut nr = r + dirs[d].1;
        while nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
            let bit = 1u64 << (nr * 8 + nf);
            bb |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nf += dirs[d].0;
            nr += dirs[d].1;
        }
        d += 1;
    }
    bb
}

/// Exact reference ray-caster for rook attacks (used for table init & tests).
pub const fn rook_attacks_slow(sq: Square, occ: u64) -> u64 {
    let f = (sq.0 & 7) as i8;
    let r = (sq.0 >> 3) as i8;
    let dirs: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut bb = 0u64;
    let mut d = 0;
    while d < 4 {
        let mut nf = f + dirs[d].0;
        let mut nr = r + dirs[d].1;
        while nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
            let bit = 1u64 << (nr * 8 + nf);
            bb |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nf += dirs[d].0;
            nr += dirs[d].1;
        }
        d += 1;
    }
    bb
}

const BISHOP_TABLE_SIZE: usize = 5248;
const ROOK_TABLE_SIZE: usize = 102400;

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "bmi2")))]
struct PextTables {
    bishop_offsets: [usize; 64],
    rook_offsets: [usize; 64],
    bishop_attacks: Box<[u64]>,
    rook_attacks: Box<[u64]>,
}

/// Portable plain magic bitboards tables (used on `wasm32`, non-BMI2 CPUs, and tested on x86_64).
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
pub struct MagicTables {
    bishop_entries: [MagicEntry; 64],
    rook_entries: [MagicEntry; 64],
    bishop_attacks: Box<[u64]>,
    rook_attacks: Box<[u64]>,
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
#[derive(Copy, Clone)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

#[cfg(all(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
#[inline(always)]
fn pext_software(val: u64, mut mask: u64) -> usize {
    let mut res = 0usize;
    let mut bit = 1usize;
    while mask != 0 {
        let lsb = mask & mask.wrapping_neg();
        if (val & lsb) != 0 {
            res |= bit;
        }
        mask ^= lsb;
        bit <<= 1;
    }
    res
}

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "bmi2")))]
fn init_pext_tables() -> PextTables {
    let mut bishop_offsets = [0usize; 64];
    let mut rook_offsets = [0usize; 64];
    let mut bishop_attacks = vec![0u64; BISHOP_TABLE_SIZE].into_boxed_slice();
    let mut rook_attacks = vec![0u64; ROOK_TABLE_SIZE].into_boxed_slice();

    let mut b_off = 0usize;
    let mut r_off = 0usize;
    for sq in 0..64 {
        let sq_t = Square(sq as u8);
        bishop_offsets[sq] = b_off;
        let bmask = BISHOP_MASKS[sq];
        let mut subset = 0u64;
        loop {
            let idx = pext_index(subset, bmask);
            bishop_attacks[b_off + idx] = bishop_attacks_slow(sq_t, subset);
            subset = subset.wrapping_sub(bmask) & bmask;
            if subset == 0 {
                break;
            }
        }
        b_off += 1usize << bmask.count_ones();

        rook_offsets[sq] = r_off;
        let rmask = ROOK_MASKS[sq];
        subset = 0u64;
        loop {
            let idx = pext_index(subset, rmask);
            rook_attacks[r_off + idx] = rook_attacks_slow(sq_t, subset);
            subset = subset.wrapping_sub(rmask) & rmask;
            if subset == 0 {
                break;
            }
        }
        r_off += 1usize << rmask.count_ones();
    }
    debug_assert_eq!(b_off, BISHOP_TABLE_SIZE);
    debug_assert_eq!(r_off, ROOK_TABLE_SIZE);

    PextTables {
        bishop_offsets,
        rook_offsets,
        bishop_attacks,
        rook_attacks,
    }
}

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline(always)]
fn pext_index(occ: u64, mask: u64) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        core::arch::x86_64::_pext_u64(occ, mask) as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        pext_software(occ, mask)
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
#[inline(always)]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
#[inline(always)]
fn sparse_rand(state: &mut u64) -> u64 {
    splitmix64_next(state) & splitmix64_next(state) & splitmix64_next(state)
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
fn find_magic(
    sq: Square,
    mask: u64,
    is_bishop: bool,
    seed: &mut u64,
    dest: &mut [u64],
) -> u64 {
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let size = 1usize << bits;

    let mut occs = vec![0u64; size];
    let mut ref_atk = vec![0u64; size];
    let mut subset = 0u64;
    let mut n = 0usize;
    loop {
        occs[n] = subset;
        ref_atk[n] = if is_bishop {
            bishop_attacks_slow(sq, subset)
        } else {
            rook_attacks_slow(sq, subset)
        };
        n += 1;
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }

    let mut used = vec![0u64; size];
    let mut epoch = vec![0u32; size];
    let mut cur_epoch = 0u32;

    loop {
        let magic = sparse_rand(seed);
        if (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        cur_epoch = cur_epoch.wrapping_add(1);
        if cur_epoch == 0 {
            epoch.fill(0);
            cur_epoch = 1;
        }
        let mut ok = true;
        for i in 0..size {
            let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != cur_epoch {
                epoch[idx] = cur_epoch;
                used[idx] = ref_atk[i];
            } else if used[idx] != ref_atk[i] {
                ok = false;
                break;
            }
        }
        if ok {
            dest[..size].copy_from_slice(&used[..size]);
            return magic;
        }
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "bmi2"))))]
fn init_magic_tables() -> MagicTables {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let dummy = MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };
    let mut bishop_entries = [dummy; 64];
    let mut rook_entries = [dummy; 64];
    let mut bishop_attacks = vec![0u64; BISHOP_TABLE_SIZE].into_boxed_slice();
    let mut rook_attacks = vec![0u64; ROOK_TABLE_SIZE].into_boxed_slice();

    let mut b_off = 0usize;
    let mut r_off = 0usize;
    for sq in 0..64 {
        let sq_t = Square(sq as u8);
        let bmask = BISHOP_MASKS[sq];
        let bsize = 1usize << bmask.count_ones();
        let bmagic = find_magic(sq_t, bmask, true, &mut seed, &mut bishop_attacks[b_off..b_off + bsize]);
        bishop_entries[sq] = MagicEntry {
            mask: bmask,
            magic: bmagic,
            shift: 64 - bmask.count_ones(),
            offset: b_off,
        };
        b_off += bsize;

        let rmask = ROOK_MASKS[sq];
        let rsize = 1usize << rmask.count_ones();
        let rmagic = find_magic(sq_t, rmask, false, &mut seed, &mut rook_attacks[r_off..r_off + rsize]);
        rook_entries[sq] = MagicEntry {
            mask: rmask,
            magic: rmagic,
            shift: 64 - rmask.count_ones(),
            offset: r_off,
        };
        r_off += rsize;
    }

    MagicTables {
        bishop_entries,
        rook_entries,
        bishop_attacks,
        rook_attacks,
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
static PEXT_TABLES: OnceLock<PextTables> = OnceLock::new();

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
static MAGIC_TABLES: OnceLock<MagicTables> = OnceLock::new();

/// Initialize active sliding attack lookup tables eagerly.
pub fn init() {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let _ = PEXT_TABLES.get_or_init(init_pext_tables);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let _ = MAGIC_TABLES.get_or_init(init_magic_tables);
    }
}

/// Active sliding-attack backend label for UCI/WASM diagnostics.
pub const fn backend_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        "bmi2-pext"
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        "magic-bitboards"
    }
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> u64 {
    KNIGHT_ATTACKS[sq.index()]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> u64 {
    KING_ATTACKS[sq.index()]
}

#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> u64 {
    PAWN_ATTACKS[color.index()][sq.index()]
}

#[inline(always)]
pub fn between(a: Square, b: Square) -> u64 {
    BETWEEN[a.index()][b.index()]
}

#[inline(always)]
pub fn line(a: Square, b: Square) -> u64 {
    LINE[a.index()][b.index()]
}

#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let t = PEXT_TABLES.get_or_init(init_pext_tables);
        let s = sq.index();
        let idx = unsafe { core::arch::x86_64::_pext_u64(occ, BISHOP_MASKS[s]) as usize };
        unsafe { *t.bishop_attacks.get_unchecked(t.bishop_offsets[s] + idx) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let t = MAGIC_TABLES.get_or_init(init_magic_tables);
        let e = t.bishop_entries[sq.index()];
        let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
        unsafe { *t.bishop_attacks.get_unchecked(e.offset + idx) }
    }
}

#[inline(always)]
pub fn rook_attacks(sq: Square, occ: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let t = PEXT_TABLES.get_or_init(init_pext_tables);
        let s = sq.index();
        let idx = unsafe { core::arch::x86_64::_pext_u64(occ, ROOK_MASKS[s]) as usize };
        unsafe { *t.rook_attacks.get_unchecked(t.rook_offsets[s] + idx) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let t = MAGIC_TABLES.get_or_init(init_magic_tables);
        let e = t.rook_entries[sq.index()];
        let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
        unsafe { *t.rook_attacks.get_unchecked(e.offset + idx) }
    }
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

/// Expose portable magic table construction + lookup for cross-backend unit tests.
#[cfg(test)]
pub fn test_both_sliding_backends() {
    let pext = init_pext_tables();
    let magic = init_magic_tables();
    let test_occs: [u64; 10] = [
        0,
        u64::MAX,
        0x0000_0000_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
        0x00FF_00FF_00FF_00FF,
        0xAA55_AA55_AA55_AA55,
        0x0102_0408_1020_4080,
        0x8040_2010_0804_0201,
        0x1234_5678_9ABC_DEF0,
        0x0000_183C_3C18_0000,
    ];
    for sq in 0..64 {
        let sq_t = Square(sq as u8);
        let be = magic.bishop_entries[sq];
        let re = magic.rook_entries[sq];
        for &occ in &test_occs {
            let b_ref = bishop_attacks_slow(sq_t, occ);
            let r_ref = rook_attacks_slow(sq_t, occ);

            let bp = pext.bishop_attacks[pext.bishop_offsets[sq] + pext_index(occ, BISHOP_MASKS[sq])];
            let rp = pext.rook_attacks[pext.rook_offsets[sq] + pext_index(occ, ROOK_MASKS[sq])];
            assert_eq!(bp, b_ref, "pext bishop mismatch sq={sq_t} occ={occ:#x}");
            assert_eq!(rp, r_ref, "pext rook mismatch sq={sq_t} occ={occ:#x}");

            let bm = magic.bishop_attacks[be.offset + (((occ & be.mask).wrapping_mul(be.magic)) >> be.shift) as usize];
            let rm = magic.rook_attacks[re.offset + (((occ & re.mask).wrapping_mul(re.magic)) >> re.shift) as usize];
            assert_eq!(bm, b_ref, "magic bishop mismatch sq={sq_t} occ={occ:#x}");
            assert_eq!(rm, r_ref, "magic rook mismatch sq={sq_t} occ={occ:#x}");
        }
    }
}
