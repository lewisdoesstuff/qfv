//! uProf-guided shrink-wrapped early-out for `0x04e9a6d0..0x04e9ae8e`
//! (`#3332`: `1,510` ops = `0.52 t-ms/f`, `11.0%` branch mispredict; right next
//! to `branchless_dist`).
//!
//! The retail prologue saves 5 GPRs (`r15, r14, rsi, rdi, rbx`), allocates
//! `0x90` bytes on the stack, and spills 9 XMM registers (`xmm6..xmm14`) before
//! checking `0.0f >= [rdx + 0xc]`. When true (non-positive sphere radius), it
//! immediately restores everything and returns `0`.
//!
//! Replacing the first 5 bytes (`push r15; push r14; push rsi`) with a jump to
//! an arena stub runs the exact `vxorps` / `vucomiss` / `jae` check before
//! touching the stack or XMMs (NaN preserves unordered `CF=1` and falls through
//! identically to retail).

/// Entry RVA and displaced 5-byte prologue (`push r15; push r14; push rsi`).
pub(crate) const SITE_RVA: usize = 0x04E9_A6D0;
pub(crate) const SITE_BYTES: [u8; 5] = [0x41, 0x57, 0x41, 0x56, 0x56];
pub(crate) const RESUME_RVA: usize = SITE_RVA + SITE_BYTES.len();

/// Verified early-out comparison sequence immediately following the prologue.
pub(crate) const CHECK_RVA: usize = 0x04E9_A716;
pub(crate) const CHECK_BYTES: [u8; 15] = [
    0xC5, 0xE8, 0x57, 0xD2, // vxorps xmm2, xmm2, xmm2
    0xC5, 0xF8, 0x2E, 0x52, 0x0C, // vucomiss xmm2, dword ptr [rdx + 0xc]
    0x0F, 0x83, 0x81, 0x05, 0x00, 0x00, // jae 0x4e9aca6
];

/// Verified early-out return stub (`xor eax, eax; jmp 0x4e9a974`).
pub(crate) const EARLY_TARGET_RVA: usize = 0x04E9_ACA6;
pub(crate) const EARLY_TARGET_BYTES: [u8; 7] = [0x31, 0xC0, 0xE9, 0xC7, 0xFC, 0xFF, 0xFF];

/// Offset of the `jmp rel32` back to [`RESUME_RVA`] inside [`STUB_TEMPLATE`].
const JMP_OFF: usize = 0x10;

/// 24-byte shrink-wrap trampoline template (rel32 at [`JMP_OFF`] patched on emit).
pub(crate) const STUB_TEMPLATE: [u8; 24] = [
    0xC5, 0xE8, 0x57, 0xD2, // 00: vxorps xmm2, xmm2, xmm2
    0xC5, 0xF8, 0x2E, 0x52, 0x0C, // 04: vucomiss xmm2, dword ptr [rdx + 0xc]
    0x73, 0x0A, // 09: jae +10 (to 0x15)
    0x41, 0x57, // 0b: push r15
    0x41, 0x56, // 0d: push r14
    0x56, // 0f: push rsi
    0xE9, 0x00, 0x00, 0x00, 0x00, // 10: jmp RESUME_RVA
    0x31, 0xC0, // 15: xor eax, eax
    0xC3, // 17: ret
];

/// Verifies retail bytes at `0x04e9a6d0`, `0x04e9a716`, and `0x04e9aca6`, emits
/// the shrink-wrapped early-out trampoline into `arena`, and redirects entry.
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
        super::patch::check_bytes(base, size, CHECK_RVA, &CHECK_BYTES)?;
        super::patch::check_bytes(base, size, EARLY_TARGET_RVA, &EARLY_TARGET_BYTES)?;
    }

    let stub_addr = arena.emit_bytes(&STUB_TEMPLATE)?;
    let back = super::patch::rel_jump(stub_addr + JMP_OFF, base + RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + JMP_OFF) as *mut u8, 5);
    }

    let entry_jmp = super::patch::rel_jump(base + SITE_RVA, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &entry_jmp)?;
    }
    tracing::info!(
        "peng_cpu shrink_wrap_sphere_grid: installed early-out at 0x04e9a6d0 (rdx+0xc <= 0.0f)"
    );
    Ok(())
}
