//! uProf-guided in-place store-to-load forwarding (STLF) stall elimination
//! inside `0x04e94350..0x04e94aac` (`#3332`: `2,089` ops = `0.72 t-ms/f`,
//! `7.1%` branch mispredict).
//!
//! In the hot inner loop (`0x04e944b0..0x04e9456b`):
//! ```text
//! 04e944df: vmovaps xmmword ptr [rsp + r13 + 0x90], xmm9
//! 04e944e9: vshufps xmm11, xmm9, xmm9, 0xff
//! 04e944ef: vmovaps xmm10, xmmword ptr [rsp + r13 + 0x90]   ; STLF stall!
//! 04e944f9: vmulps xmm11, xmm11, xmm8
//! 04e944fe: xor r13d, r13d
//! 04e94501: vmovaps xmmword ptr [r11], xmm10
//! ```
//! `xmm9` is untouched between the store at `0x04e944df` and the reload at
//! `0x04e944ef`. Replacing the 10-byte stack reload in-place with
//! `vmovaps xmm10, xmm9` (5 B) + 5-byte NOP keeps the stack store intact for
//! downstream readers while eliminating the STLF stall and L1 load uop on every
//! iteration.

/// Hot loop reload site (`vmovaps xmm10, xmmword ptr [rsp + r13 + 0x90]`).
pub(crate) const SITE_RVA: usize = 0x04E9_44EF;
pub(crate) const SITE_BYTES: [u8; 10] =
    [0xC4, 0x21, 0x78, 0x28, 0x94, 0x2C, 0x90, 0x00, 0x00, 0x00];

/// Exact preceding store proving `xmm9` holds the identical 128-bit value.
pub(crate) const STORE_RVA: usize = 0x04E9_44DF;
pub(crate) const STORE_BYTES: [u8; 10] =
    [0xC4, 0x21, 0x78, 0x29, 0x8C, 0x2C, 0x90, 0x00, 0x00, 0x00];

/// In-place replacement: `vmovaps xmm10, xmm9` (5 B) + `nop dword ptr [rax + rax]` (5 B).
pub(crate) const PATCH_BYTES: [u8; 10] =
    [0xC4, 0x41, 0x78, 0x28, 0xD1, 0x0F, 0x1F, 0x44, 0x00, 0x00];

/// Verifies retail bytes at `0x04e944df` and `0x04e944ef`, then patches the
/// stack reload in-place to a register-to-register `vmovaps xmm10, xmm9`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, STORE_RVA, &STORE_BYTES)?;
        super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &PATCH_BYTES)?;
    }
    tracing::info!(
        "peng_cpu frustum_stlf_fix: replaced 0x04e944ef stack reload with vmovaps xmm10, xmm9"
    );
    Ok(())
}
