//! uProf-guided branchless `vblendvps` patch for `0x4e9a620..0x4e9a6c3`
//! (hot PC `0x4e9a636`: `2,816` cyc, IPC `0.36`, `11.83%` branch mispredict in
//! `city-dense-drive`).
//!
//! Replaces the unpredictable conditional jump (`vptest xmm5, xmm6; jne`) and
//! its side-effect-free SIMD computation (`0x4e9a65a..0x4e9a6a2`, 72 bytes) with
//! a jump to a branchless trampoline using `vblendvps` and in-register
//! `0x7fffffff` abs-mask generation (`vpcmpeqd` + `vpsrld`, eliminating the
//! `.rdata` constant load as well).

/// Replaced conditional-branch + SIMD region (`0x4e9a65a..0x4e9a6a2`, 72 bytes).
pub(crate) const SITE_RVA: usize = 0x4E9_A65A;
pub(crate) const SITE_BYTES: [u8; 72] = [
    0xC4, 0xE2, 0x79, 0x17, 0xEE, 0x75, 0x41, 0xC4, 0xE2, 0x79, 0x18, 0x2D, 0xE2, 0xC8, 0x12, 0x01,
    0xC5, 0xF8, 0x5C, 0xE4, 0xC5, 0xE0, 0x5C, 0xD2, 0xC5, 0xF8, 0x59, 0xD8, 0xC5, 0xD8, 0xC6, 0xE4,
    0xAA, 0xC5, 0xE0, 0xC6, 0xDB, 0xFF, 0xC5, 0xD8, 0x54, 0xE5, 0xC5, 0xE8, 0x54, 0xD5, 0xC5, 0xE8,
    0x5D, 0xD4, 0xC4, 0xE2, 0x69, 0xBC, 0xDA, 0xC5, 0xE8, 0xC2, 0xC9, 0x02, 0xC5, 0xF8, 0x52, 0xD3,
    0xC5, 0xF8, 0x53, 0xD2, 0xC5, 0xF0, 0x54, 0xCA,
];

/// Resume target immediately after the replaced 72 bytes (`vinsertps xmm0, xmm0, xmm1, 0x30`).
pub(crate) const RESUME_RVA: usize = SITE_RVA + SITE_BYTES.len();

/// Verified `.rdata` float abs-mask constant RVA (`0x7fffffff`).
pub(crate) const ABS_MASK_RVA: usize = 0x5FC_6F4C;
pub(crate) const ABS_MASK_BYTES: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

/// 75-byte branchless trampoline prefix (without trailing `jmp rel32`).
pub(crate) const TRAMPOLINE_PREFIX: [u8; 75] = [
    0xC5, 0xD0, 0x54, 0xF6, //  0: vandps xmm6, xmm5, xmm6
    0xC5, 0xD1, 0x76, 0xED, //  4: vpcmpeqd xmm5, xmm5, xmm5
    0xC5, 0xD1, 0x72, 0xD5, 0x01, //  8: vpsrld xmm5, xmm5, 1
    0xC5, 0xF8, 0x5C, 0xE4, // 13: vsubps xmm4, xmm0, xmm4
    0xC5, 0xE0, 0x5C, 0xD2, // 17: vsubps xmm2, xmm3, xmm2
    0xC5, 0xF8, 0x59, 0xD8, // 21: vmulps xmm3, xmm0, xmm0
    0xC5, 0xD8, 0xC6, 0xE4, 0xAA, // 25: vshufps xmm4, xmm4, xmm4, 0xaa
    0xC5, 0xE0, 0xC6, 0xDB, 0xFF, // 30: vshufps xmm3, xmm3, xmm3, 0xff
    0xC5, 0xD8, 0x54, 0xE5, // 35: vandps xmm4, xmm4, xmm5
    0xC5, 0xE8, 0x54, 0xD5, // 39: vandps xmm2, xmm2, xmm5
    0xC5, 0xE8, 0x5D, 0xD4, // 43: vminps xmm2, xmm2, xmm4
    0xC4, 0xE2, 0x69, 0xBC, 0xDA, // 47: vfnmadd231ps xmm3, xmm2, xmm2
    0xC5, 0xE8, 0xC2, 0xE9, 0x02, // 52: vcmpleps xmm5, xmm2, xmm1
    0xC5, 0xF8, 0x52, 0xD3, // 57: vrsqrtps xmm2, xmm3
    0xC5, 0xF8, 0x53, 0xD2, // 61: vrcpps xmm2, xmm2
    0xC5, 0xD0, 0x54, 0xEA, // 65: vandps xmm5, xmm5, xmm2
    0xC4, 0xE3, 0x51, 0x4A, 0xC9, 0x60, // 69: vblendvps xmm1, xmm5, xmm1, xmm6
];

/// Verifies retail bytes at `0x4e9a65a` and the `0x7fffffff` constant at
/// `0x5fc6f4c`, emits the branchless trampoline into `arena`, and redirects
/// `0x4e9a65a` to it.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)?;
        super::patch::check_bytes(base, size, ABS_MASK_RVA, &ABS_MASK_BYTES)?;
    }

    let mut stub = [0u8; TRAMPOLINE_PREFIX.len() + 5];
    stub[..TRAMPOLINE_PREFIX.len()].copy_from_slice(&TRAMPOLINE_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + TRAMPOLINE_PREFIX.len(), base + RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (stub_addr + TRAMPOLINE_PREFIX.len()) as *mut u8,
            5,
        );
    }

    let entry_jmp = super::patch::rel_jump(base + SITE_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; SITE_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&entry_jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu branchless_dist: replaced 0x4e9a65f branch with vblendvps");
    Ok(())
}
