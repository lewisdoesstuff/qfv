//! uProf-guided leaf-inlining replacement for `0x4da2450..0x4da2460`
//! (`strStreamingModule::GetDefPtr`, hot PC `0x4da245c`: `4,149` cyc,
//! IPC `0.43`, 5.0% L1 miss in `city-dense-drive` `dense2`).
//!
//! Original function is a 17-byte frame wrapper around `0x4da24a0`:
//! ```text
//! 0x4da2450: sub  rsp, 0x28
//! 0x4da2454: call 0x4da24a0
//! 0x4da2459: mov  rax, [rax]
//! 0x4da245c: add  rsp, 0x28
//! 0x4da2460: ret
//! ```
//!
//! Inlines `0x4da24a0` + `mov rax, [rax]` into a zero-stack-frame leaf stub in
//! `arena`, eliminating `sub rsp, 0x28`, `call`, `add rsp, 0x28`, and the
//! nested `ret` while preserving 100% identical behavior on every input
//! (including the `0x3fffff` sentinel and unallocated NULL dereference).

/// Wrapper entry RVA (17 bytes).
pub(crate) const FN_RVA: usize = 0x4DA_2450;
pub(crate) const FN_BYTES: [u8; 17] = [
    0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
    0xE8, 0x47, 0x00, 0x00, 0x00, // call 0x4da24a0
    0x48, 0x8B, 0x00, // mov rax, [rax]
    0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28
    0xC3, // ret
];

/// Callee body RVA verified before inlining (62 bytes).
pub(crate) const CALLEE_RVA: usize = 0x4DA_24A0;
pub(crate) const CALLEE_BYTES: [u8; 62] = [
    0x89, 0xD0, 0x25, 0xFF, 0xFF, 0x3F, 0x00, 0x3D, 0xFF, 0xFF, 0x3F, 0x00, 0x74, 0x26, 0x48, 0x8B,
    0x51, 0x60, 0x41, 0x89, 0xC0, 0x41, 0xC1, 0xE8, 0x03, 0x42, 0x0F, 0xB6, 0x14, 0x02, 0x41, 0x89,
    0xC0, 0x41, 0x83, 0xE0, 0x07, 0x44, 0x0F, 0xA3, 0xC2, 0x73, 0x10, 0x0F, 0xAF, 0x41, 0x40, 0x48,
    0x03, 0x41, 0x38, 0xC3, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0xD3, 0x31, 0xC0, 0xC3,
];

/// Self-contained 66-byte inlined leaf replacement.
pub(crate) const REPLACEMENT: [u8; 66] = [
    0x89, 0xD0, //  0: mov eax, edx
    0x25, 0xFF, 0xFF, 0x3F, 0x00, //  2: and eax, 0x3fffff
    0x3D, 0xFF, 0xFF, 0x3F, 0x00, //  7: cmp eax, 0x3fffff
    0x75, 0x05, // 12: jne +5 -> 19
    0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // 14: mov eax, 0xffffffff
    0x48, 0x8B, 0x51, 0x60, // 19: mov rdx, [rcx + 0x60]
    0x41, 0x89, 0xC0, // 23: mov r8d, eax
    0x41, 0xC1, 0xE8, 0x03, // 26: shr r8d, 3
    0x42, 0x0F, 0xB6, 0x14, 0x02, // 30: movzx edx, byte [rdx + r8]
    0x41, 0x89, 0xC0, // 35: mov r8d, eax
    0x41, 0x83, 0xE0, 0x07, // 38: and r8d, 7
    0x44, 0x0F, 0xA3, 0xC2, // 42: bt edx, r8d
    0x73, 0x0C, // 46: jae +12 -> 60 (.null)
    0x0F, 0xAF, 0x41, 0x40, // 48: imul eax, dword [rcx + 0x40]
    0x48, 0x03, 0x41, 0x38, // 52: add rax, [rcx + 0x38]
    0x48, 0x8B, 0x00, // 56: mov rax, [rax]
    0xC3, // 59: ret
    0x31, 0xC0, // 60: xor eax, eax
    0x48, 0x8B, 0x00, // 62: mov rax, [rax]
    0xC3, // 65: ret
];

/// Verifies `0x4da2450` and `0x4da24a0`, emits `REPLACEMENT` into `arena`, and
/// redirects `0x4da2450` to it.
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
        super::patch::check_bytes(base, size, FN_RVA, &FN_BYTES)?;
        super::patch::check_bytes(base, size, CALLEE_RVA, &CALLEE_BYTES)?;
    }

    let stub_addr = arena.emit_bytes(&REPLACEMENT)?;
    let entry_jmp = super::patch::rel_jump(base + FN_RVA, stub_addr)?;

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, FN_RVA, &FN_BYTES[..5], &entry_jmp)?;
    }
    tracing::info!("peng_cpu getdef_inline: inlined 0x4da24a0 into 0x4da2450");
    Ok(())
}
