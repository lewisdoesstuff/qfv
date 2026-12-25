//! The raymarched atmosphere's tile lists hold no tile past the picture's edge.
//!
//! `CS_GenerateRayCoords` (the title, 1.0.2.1) sorts the 8 x 8 tiles of its low-resolution
//! picture (3/8 of the scene's) into two lists in one buffer of two times `columns * rows`
//! entries: the first list from 0, the second from `columns * rows`. A group of it covers
//! 2 x 2 tiles, so where the picture has an odd number of tile rows (or columns) the last
//! groups also list tiles outside the picture. The second list then runs past the buffer's
//! end and its last entries are dropped; which tiles those are is up to the order the groups
//! ran in. A dropped tile keeps the light it had a frame before.
//!
//! At the scene sizes the title was made for the count is even (2560 x 1440: 120 x 68 tiles).
//! At 1920 x 1080, DLSS Performance's scene for a 4K picture, it is 90 x 51: 4,680 entries for
//! 4,590 places, so up to 90 tiles a frame (22 blocks of 43 x 43 scene pixels) showed old fog
//! and sky: white puffs on trees for a frame. Where the first list holds 90 tiles or more
//! (thick fog, most rooms) the second one still fits.
//!
//! Here a lane lists its tile only if the tile is in the picture. The program has the two
//! counts loaded already (it multiplies them for the second list's start); two compares of
//! the lane's tile with them now stand before the counter's add. The change is made in the
//! console program's own code, before translation: what comes after the early out moves up
//! over its jump, which leaves the room; the tables after the code keep their place.
//!
//! `VICTORY_RAY_TILE_ROWS=0`: the program as it is.

use crate::native::{HwStage, NativeProgram};

/// The container's digest (bytes 4..20 of the container).
pub(super) const CONTAINER: [u8; 16] = [
    0x82, 0x21, 0x1d, 0xca, 0x23, 0x31, 0x07, 0x40, 0xe7, 0x86, 0x28, 0xc3, 0x88, 0xca, 0x0a, 0x5c,
];
/// The program's length and the FNV-1a hash of its bytes.
const BYTES: usize = 2240;
const CODE: u64 = 0x344d_95a2_00f6_26b7;

/// The early out of the lanes that list no tile (`s_cbranch_execz`, `s_branch`, `s_endpgm`,
/// a `s_nop`), then the listing up to its `s_endpgm`.
const BODY: std::ops::Range<usize> = 0x708..0x7b8;

/// `s_cbranch_execz` to the listing's `s_endpgm`, 0x7b0 now.
const SKIP: u32 = 0xbf88_0029;
/// `v_cmpx_gt_u32 exec, s4, v0` and `.. s5, v5`: columns > the tile's column, rows > its row.
const INSIDE: [u32; 2] = [0x7da8_0004, 0x7da8_0a05];

/// The listing's pieces in their new order, before and after [`INSIDE`].
const BEFORE: &[std::ops::Range<usize>] = &[
    // The lane's tile (v0, v5) and the lists' descriptors.
    0x718..0x754,
    // Not `v_lshl_or_b32 v0` (the tile packed) yet; the wait and the tile's list.
    0x75c..0x788,
    // The wait for the two counts (s4, s5).
    0x794..0x798,
];
const AFTER: &[std::ops::Range<usize>] = &[
    // The tile packed, the counter's add.
    0x754..0x75c,
    0x788..0x794,
    // The place in the buffer, the store, `s_endpgm`.
    0x798..0x7b8,
];

pub(super) fn on() -> bool {
    std::env::var_os("VICTORY_RAY_TILE_ROWS").is_none_or(|v| v != "0")
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Whether `native` is the program this change knows byte for byte.
fn known(native: &NativeProgram) -> bool {
    native.stage == HwStage::Cs && native.code.len() == BYTES && fnv(&native.code) == CODE
}

/// Puts the two compares into the known program; any other program is left as it is.
/// Returns whether it changed the program.
pub(super) fn rewrite(native: &mut NativeProgram) -> bool {
    if !known(native) {
        return false;
    }
    list_inside(&mut native.code);
    true
}

/// [`rewrite`]'s change of the code.
fn list_inside(code: &mut [u8]) {
    let before = code.to_vec();
    let mut new = SKIP.to_le_bytes().to_vec();
    for piece in BEFORE {
        new.extend_from_slice(&before[piece.clone()]);
    }
    for word in INSIDE {
        new.extend_from_slice(&word.to_le_bytes());
    }
    for piece in AFTER {
        new.extend_from_slice(&before[piece.clone()]);
    }
    // The room left keeps the old `s_endpgm` (nothing runs there).
    let body = &mut code[BODY];
    assert!(new.len() <= body.len(), "the listing outgrew its room");
    body[..new.len()].copy_from_slice(&new);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(code: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(code[at..at + 4].try_into().expect("four bytes"))
    }

    /// A program whose every word is its own place.
    fn stand_in() -> Vec<u8> {
        (0..0x810u32)
            .step_by(4)
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    #[test]
    fn another_program_is_left_as_it_is() {
        let code = stand_in();
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 48,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 0,
                threads: [8, 8, 1],
            }),
            code: code.clone(),
        };
        assert!(!rewrite(&mut native));
        assert_eq!(native.code, code);
    }

    /// The compares stand between the counts' wait and the counter's add, every instruction
    /// of the listing is still there once, and nothing outside the listing moved.
    #[test]
    fn a_tile_is_compared_with_the_counts_before_it_takes_a_place() {
        let before = stand_in();
        let mut code = before.clone();
        list_inside(&mut code);
        assert_eq!(code[..BODY.start], before[..BODY.start]);
        assert_eq!(code[BODY.end..], before[BODY.end..]);
        assert_eq!(word(&code, 0x708), SKIP);
        let at = |w: u32| {
            BODY.step_by(4)
                .position(|a| word(&code, a) == w)
                .map(|n| BODY.start + n * 4)
        };
        // The wait for the counts, the compares, the tile packed, the add (kept in place).
        let wait = at(0x794).expect("the wait");
        assert!(at(0x774).expect("the counts' load") < wait);
        assert_eq!(word(&code, wait + 4), INSIDE[0]);
        assert_eq!(word(&code, wait + 8), INSIDE[1]);
        assert_eq!(at(0x754), Some(wait + 12));
        assert_eq!(at(0x788), Some(0x788));
        // The skip lands on the listing's `s_endpgm`.
        let skip = 0x70c + 4 * (SKIP & 0xffff) as usize;
        assert_eq!(at(0x7b4), Some(skip));
        for old in (0x718..0x7b8usize).step_by(4) {
            let n = (BODY.start..=skip)
                .step_by(4)
                .filter(|&a| word(&code, a) == old as u32)
                .count();
            assert_eq!(n, 1, "{old:#x}");
        }
    }
}
