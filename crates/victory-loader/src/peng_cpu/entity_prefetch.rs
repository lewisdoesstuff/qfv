//! uProf-guided AoS entity-pointer prefetch patch (`city-dense-drive` `3128`
//! hotspot at `0x227A3B0..0x227A3D8`: `5,738` cyc, IPC `0.14`, 24% L1 miss).
//!
//! Original loop head:
//! ```text
//! 0x227a3b0: mov rax, [rsi + 0x4d0]
//! 0x227a3b7: mov r14, [rax + r13*8]
//! 0x227a3bb: cmp byte ptr [r14 + 0x31], 0   ; L1 miss line 0x00..0x3f
//! 0x227a3c0: js  0x227a517
//! 0x227a3c6: test byte ptr [r14 + 0x35], 0x40
//! 0x227a3cb: jne 0x227a517
//! 0x227a3d1: mov eax, [r14 + 0xb4]          ; L1 miss line 0x80..0xbf
//! ```
//!
//! Replaces the 11 bytes at `0x227A3B0..0x227A3BB` with `jmp rel32; nop*6` to
//! an executable trampoline that executes the original two loads, checks
//! `ebx > 4` (so `r13 + 4` is guaranteed in-bounds of the pointer array), and
//! issues `prefetcht0` on cache lines `+0x00` and `+0x80` of the entity pointer
//! 4 iterations ahead. `rcx` is saved/restored around the prefetch.

/// Loop head RVA (`mov rax, [rsi+0x4d0]; mov r14, [rax+r13*8]`).
pub(crate) const LOOP_RVA: usize = 0x227_A3B0;
pub(crate) const LOOP_BYTES: [u8; 11] = [
    0x48, 0x8B, 0x86, 0xD0, 0x04, 0x00, 0x00, // mov rax, [rsi + 0x4d0]
    0x4E, 0x8B, 0x34, 0xE8, // mov r14, [rax + r13*8]
];

/// Following filter bytes verified to confirm we are at the exact retail loop.
pub(crate) const FILTER_RVA: usize = 0x227_A3BB;
pub(crate) const FILTER_BYTES: [u8; 27] = [
    0x41, 0x80, 0x7E, 0x31, 0x00, // cmp byte [r14 + 0x31], 0
    0x0F, 0x88, 0x51, 0x01, 0x00, 0x00, // js 0x227a517
    0x41, 0xF6, 0x46, 0x35, 0x40, // test byte [r14 + 0x35], 0x40
    0x0F, 0x85, 0x46, 0x01, 0x00, 0x00, // jne 0x227a517
    0x41, 0x8B, 0x86, 0xB4, 0x00, // mov eax, [r14 + 0xb4] (first 5 of 7 bytes)
];

/// Resume target immediately after the replaced 11 bytes.
pub(crate) const RESUME_RVA: usize = LOOP_RVA + LOOP_BYTES.len();

/// Encodes the 38-byte prefetch prefix (without trailing `jmp rel32`).
pub(crate) const TRAMPOLINE_PREFIX: [u8; 38] = [
    0x48, 0x8B, 0x86, 0xD0, 0x04, 0x00, 0x00, //  0: mov rax, [rsi + 0x4d0]
    0x4E, 0x8B, 0x34, 0xE8, //  7: mov r14, [rax + r13*8]
    0x83, 0xFB, 0x04, // 11: cmp ebx, 4
    0x76, 0x16, // 14: jbe +22 -> 38 (jmp back)
    0x51, // 16: push rcx
    0x4A, 0x8B, 0x4C, 0xE8, 0x20, // 17: mov rcx, [rax + r13*8 + 0x20]
    0x48, 0x85, 0xC9, // 22: test rcx, rcx
    0x74, 0x0A, // 25: jz +10 -> 37 (pop rcx)
    0x0F, 0x18, 0x09, // 27: prefetcht0 [rcx]
    0x0F, 0x18, 0x89, 0x80, 0x00, 0x00, 0x00, // 30: prefetcht0 [rcx + 0x80]
    0x59, // 37: pop rcx
];

/// Verifies the loop head and filter bytes, emits the prefetch trampoline into
/// `arena`, and redirects `LOOP_RVA` to it.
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
        super::patch::check_bytes(base, size, LOOP_RVA, &LOOP_BYTES)?;
        super::patch::check_bytes(base, size, FILTER_RVA, &FILTER_BYTES)?;
    }

    // Reserve 43 bytes (38 prefix + 5 jmp rel32) inside `arena` after we know
    // its address; emit a placeholder first, then patch the trailing jump.
    let mut stub = [0u8; TRAMPOLINE_PREFIX.len() + 5];
    stub[..TRAMPOLINE_PREFIX.len()].copy_from_slice(&TRAMPOLINE_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + TRAMPOLINE_PREFIX.len(), base + RESUME_RVA)?;
    // SAFETY: `arena` is still writable before `arena.seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (stub_addr + TRAMPOLINE_PREFIX.len()) as *mut u8,
            5,
        );
    }

    let entry_jmp = super::patch::rel_jump(base + LOOP_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; LOOP_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&entry_jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, LOOP_RVA, &LOOP_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu entity_prefetch: placed prefetcht0 (+4 lookahead) at 0x227a3b0");
    Ok(())
}
