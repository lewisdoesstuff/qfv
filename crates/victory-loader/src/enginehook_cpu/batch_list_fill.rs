//! `policy/batch-list-fill` from `SavageCore/EngineHook` (`a0f91fcef`,
//! GPL-3.0-or-later).
//!
//! Replaces the first 50 bytes of the title's 84-byte masked 8-lane SIMD store
//! loop (filling GPU culling batch lists in card memory) with a 45-byte plain
//! `vmovdqu` / `vmovd` loop + 5 bytes of `int3` padding. No hook, no call,
//! nothing of ours on the frame path.

/// Set-up instructions immediately before the loop.
pub(crate) const SET_UP_RVA: usize = 0x25D_8888;
pub(crate) const SET_UP_BYTES: [u8; 58] = [
    0x44, 0x89, 0xE1, 0xC5, 0xFE, 0x6F, 0x7C, 0x24, 0x70, 0xC4, 0xE2, 0x7D, 0x22, 0x25, 0x66, 0xAF,
    0x96, 0x03, 0xC4, 0xE2, 0x7D, 0x22, 0x2D, 0x61, 0xAF, 0x96, 0x03, 0xC4, 0x41, 0x3D, 0x76, 0xC0,
    0x4C, 0x8D, 0x41, 0xFF, 0x48, 0x8D, 0x51, 0x07, 0xC4, 0xC1, 0xF9, 0x6E, 0xC0, 0x48, 0x83, 0xE2,
    0xF8, 0xC4, 0xE2, 0x7D, 0x59, 0xC8, 0xC5, 0xF9, 0x6E, 0xC0,
];
pub(crate) const SET_UP_BLAKE3: &str =
    "f2c71dcb34cbd1fb851fc3ce1b026d80c54602210e9fbeeaadc481f887b9e5f6";

/// Loop header + first 50 bytes (replaced in place).
pub(crate) const LOOP_RVA: usize = 0x25D_88C2;
pub(crate) const LOOP_BYTES: [u8; 61] = [
    0x31, 0xC0, 0xC4, 0xE2, 0x7D, 0x58, 0xC0, 0xC5, 0xF5, 0xEF, 0xCF, 0xC4, 0xE1, 0xF9, 0x6E, 0xD0,
    0xC4, 0xE2, 0x7D, 0x59, 0xD2, 0xC5, 0xED, 0xEB, 0xDC, 0xC5, 0xED, 0xEB, 0xD5, 0xC5, 0xED, 0xEF,
    0xD7, 0xC5, 0xE5, 0xEF, 0xDF, 0xC4, 0xE2, 0x6D, 0x37, 0xD1, 0xC4, 0xE2, 0x65, 0x37, 0xD9, 0xC5,
    0xE5, 0x6B, 0xD2, 0xC5, 0xBD, 0xEF, 0xD2, 0xC4, 0xE3, 0x7D, 0x39, 0xD3, 0x01,
];
pub(crate) const LOOP_BLAKE3: &str =
    "fe0be636f9a8b7a39ba017b3b2c9e194c3932ec9ab24f50359a8d07cbe1170d4";

/// Remainder of the loop plus `WAY_OUT = [0xEB, 0x02, 0x31, 0xC9]`.
pub(crate) const LOOP_END_RVA: usize = 0x25D_88FF;
pub(crate) const LOOP_END_BYTES: [u8; 38] = [
    0xC5, 0xE9, 0x6B, 0xD3, 0xC5, 0xF9, 0x70, 0xD2, 0xD8, 0xC4, 0xE2, 0x7D, 0x33, 0xD2, 0xC5, 0xED,
    0x72, 0xF2, 0x1F, 0xC4, 0xC2, 0x6D, 0x8E, 0x04, 0x86, 0x48, 0x83, 0xC0, 0x08, 0x48, 0x39, 0xC2,
    0x75, 0xAC, 0xEB, 0x02, 0x31, 0xC9,
];
pub(crate) const LOOP_END_BLAKE3: &str =
    "94659f44d4f7ecad6bf9e58866b2d9807f323b6aec32332c1a18d87e40633e9e";

/// `jmp +2; xor ecx, ecx` immediately after the title's loop.
pub(crate) const WAY_OUT: [u8; 4] = [0xEB, 0x02, 0x31, 0xC9];

/// Original loop length and how many leading bytes are overwritten.
pub(crate) const LOOP_LEN: usize = 84;
pub(crate) const WRITTEN: usize = 50;
pub(crate) const PATCH_RVA: usize = LOOP_RVA + (LOOP_BYTES.len() - WRITTEN);
const FILL: u8 = 0xCC;

/// 45-byte replacement: `ymm0` holds value x8, `rcx` holds N >= 1, `r14` holds
/// destination, `rax` starts at 0. Stores 8 lanes via `vmovdqu` while 8 remain,
/// then 1 lane at a time via `vmovd`, jumping to `LOOP_LEN + 4` from start.
pub(crate) const PLAIN: [u8; 45] = [
    0x48, 0x89, 0xCA, // mov rdx, rcx
    0x48, 0x83, 0xE2, 0xF8, // and rdx, -8
    0x74, 0x0F, // je the rest
    0xC4, 0xC1, 0x7E, 0x7F, 0x04, 0x86, // eight: vmovdqu [r14+rax*4], ymm0
    0x48, 0x83, 0xC0, 0x08, // add rax, 8
    0x48, 0x39, 0xD0, // cmp rax, rdx
    0x75, 0xF1, // jne eight
    0x48, 0x39, 0xC8, // the rest: cmp rax, rcx
    0x74, 0x3B, // je the end
    0xC4, 0xC1, 0x79, 0x7E, 0x04, 0x86, // one: vmovd [r14+rax*4], xmm0
    0x48, 0xFF, 0xC0, // inc rax
    0x48, 0x39, 0xC8, // cmp rax, rcx
    0x75, 0xF2, // jne one
    0xEB, 0x2B, // jmp the end
];

/// Returns the 50 bytes written at `PATCH_RVA` (`PLAIN` + `int3` padding).
pub(crate) fn plain_loop() -> [u8; WRITTEN] {
    let mut new = [FILL; WRITTEN];
    new[..PLAIN.len()].copy_from_slice(&PLAIN);
    new
}

/// Verifies all 3 contiguous spans and their BLAKE3 digests, then overwrites
/// the first 50 bytes of the loop with plain `vmovdqu`/`vmovd` stores.
///
/// # Safety
/// The title image of `size` bytes is mapped at `base` and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    use crate::peng_cpu::patch::{check_blake3, check_bytes, write_in_place};

    if SET_UP_RVA + SET_UP_BYTES.len() != LOOP_RVA
        || LOOP_RVA + LOOP_BYTES.len() != LOOP_END_RVA
        || LOOP_END_BYTES.len() != LOOP_LEN - WRITTEN + WAY_OUT.len()
        || !LOOP_END_BYTES.ends_with(&WAY_OUT)
    {
        return Err("span layout mismatch");
    }
    // SAFETY: caller's promise.
    unsafe {
        check_bytes(base, size, SET_UP_RVA, &SET_UP_BYTES)?;
        check_bytes(base, size, LOOP_RVA, &LOOP_BYTES)?;
        check_bytes(base, size, LOOP_END_RVA, &LOOP_END_BYTES)?;
        check_blake3(
            base,
            size,
            SET_UP_RVA,
            SET_UP_RVA + SET_UP_BYTES.len(),
            SET_UP_BLAKE3,
        )?;
        check_blake3(
            base,
            size,
            LOOP_RVA,
            LOOP_RVA + LOOP_BYTES.len(),
            LOOP_BLAKE3,
        )?;
        check_blake3(
            base,
            size,
            LOOP_END_RVA,
            LOOP_END_RVA + LOOP_END_BYTES.len(),
            LOOP_END_BLAKE3,
        )?;
    }
    let old = &LOOP_BYTES[LOOP_BYTES.len() - WRITTEN..];
    let new = plain_loop();
    // SAFETY: verified above; no title thread runs yet.
    unsafe { write_in_place(base, size, PATCH_RVA, old, &new) }
}
