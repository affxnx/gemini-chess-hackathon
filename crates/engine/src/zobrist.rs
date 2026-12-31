//! Deterministic clean-room Zobrist hash keys generated at compile time via SplitMix64.

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ZobristKeys {
    pieces: [[u64; 64]; 12],
    castling: [u64; 16],
    ep_files: [u64; 8],
    side: u64,
}

const KEYS: ZobristKeys = {
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut pieces = [[0u64; 64]; 12];
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            pieces[p][sq] = splitmix64(&mut seed);
            sq += 1;
        }
        p += 1;
    }

    let mut castling = [0u64; 16];
    let mut c = 0;
    while c < 16 {
        castling[c] = splitmix64(&mut seed);
        c += 1;
    }

    let mut ep_files = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        ep_files[f] = splitmix64(&mut seed);
        f += 1;
    }

    let side = splitmix64(&mut seed);
    ZobristKeys {
        pieces,
        castling,
        ep_files,
        side,
    }
};

pub const PIECE_KEYS: [[u64; 64]; 12] = KEYS.pieces;
pub const CASTLING_KEYS: [u64; 16] = KEYS.castling;
pub const EP_FILE_KEYS: [u64; 8] = KEYS.ep_files;
pub const SIDE_KEY: u64 = KEYS.side;
