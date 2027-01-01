//! uProf-guided shrink-wrapped early-out + pointer prefetch for
//! `0x000792d0..0x00079d7b` (`#3332`: `1,454` ops = `0.50 t-ms/f`, `23.0%` L1M).
//!
//! The retail prologue saves 8 GPRs (`rbp, r15..r12, rsi, rdi, rbx`), allocates
//! `0x68` bytes of stack, and saves `xmm6..xmm7` before checking
//! `byte [rcx + 0x33d] & 2`. When set, it simply writes
//! `dword [rcx + 0x10] = r8d` and returns.
//!
//! On the non-early path, it immediately reads `[rdx + 0xb4]` and chases
//! `[rdx + 0x110]`, causing the `23.0%` L1 miss rate. Our trampoline tests the
//! flag before any prologue work, returning directly on the early path and
//! issuing `prefetcht0 [rdx + 0xb0]` / `prefetcht0 [rdx + 0x110]` on the slow
//! path.

/// Entry RVA and displaced 5-byte prologue (`push rbp; push r15; push r14`).
pub(crate) const SITE_RVA: usize = 0x0007_92D0;
pub(crate) const SITE_BYTES: [u8; 5] = [0x55, 0x41, 0x57, 0x41, 0x56];
pub(crate) const RESUME_RVA: usize = SITE_RVA + SITE_BYTES.len();

/// Verified flag check and early-exit jump inside `0x000792d0`.
pub(crate) const CHECK_RVA: usize = 0x0007_92EF;
pub(crate) const CHECK_BYTES: [u8; 16] = [
    0x8A, 0x81, 0x3D, 0x03, 0x00, 0x00, // mov al, byte ptr [rcx + 0x33d]
    0x44, 0x89, 0xC3, // mov ebx, r8d
    0x48, 0x89, 0xCE, // mov rsi, rcx
    0xA8, 0x02, // test al, 2
    0x75, 0x3C, // jne 0x7933b
];

/// Verified early-exit store + jump to epilogue (`0x7933b`).
pub(crate) const EARLY_STORE_RVA: usize = 0x0007_933B;
pub(crate) const EARLY_STORE_BYTES: [u8; 8] = [
    0x89, 0x5E, 0x10, // mov dword ptr [rsi + 0x10], ebx
    0xE9, 0x6D, 0x07, 0x00, 0x00, // jmp 0x79ab0
];

/// Offset of the `jmp rel32` back to [`RESUME_RVA`] inside [`STUB_TEMPLATE`].
const JMP_OFF: usize = 0x1C;

/// 38-byte shrink-wrap + prefetch trampoline template.
pub(crate) const STUB_TEMPLATE: [u8; 38] = [
    0xF6, 0x81, 0x3D, 0x03, 0x00, 0x00, 0x02, // 00: test byte ptr [rcx + 0x33d], 2
    0x75, 0x18, // 07: jne +24 (to 0x21)
    0x0F, 0x18, 0x8A, 0xB0, 0x00, 0x00, 0x00, // 09: prefetcht0 [rdx + 0xb0]
    0x0F, 0x18, 0x8A, 0x10, 0x01, 0x00, 0x00, // 10: prefetcht0 [rdx + 0x110]
    0x55, // 17: push rbp
    0x41, 0x57, // 18: push r15
    0x41, 0x56, // 1a: push r14
    0xE9, 0x00, 0x00, 0x00, 0x00, // 1c: jmp RESUME_RVA
    0x44, 0x89, 0x41, 0x10, // 21: mov dword ptr [rcx + 0x10], r8d
    0xC3, // 25: ret
];

/// Verifies retail bytes at `0x000792d0`, `0x000792ef`, and `0x0007933b`, emits
/// the shrink-wrap + prefetch trampoline into `arena`, and redirects entry.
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
        super::patch::check_bytes(base, size, EARLY_STORE_RVA, &EARLY_STORE_BYTES)?;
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
        "peng_cpu entity_flag_early_out: installed shrink-wrap + prefetch at 0x000792d0"
    );
    Ok(())
}
