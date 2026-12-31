//! uProf-guided backwards AABB/OBB pointer-chase `prefetcht0` patch at
//! `0x5383480..0x5383594` (hot PC `0x53834ec`: `2,356` cyc, IPC `0.20`,
//! 15.8% L1 miss in `city-dense-drive` `dense2`).
//!
//! Loop head:
//! ```text
//! 0x5383480: mov  r10, [rax + rcx]        ; counts down by -8 until -8
//! 0x5383484: test r10, r10
//! 0x5383487: je   0x538358c
//! ...
//! 0x53834e6: vmovaps xmm5, [r10 + 0x20]   ; L1/L2 miss line +0x20..0x3f
//! 0x53834ec: vaddps  xmm4, xmm5, [r10 + 0x30]
//! ```
//!
//! Replaces the 7 bytes at `0x5383480..0x5383487` with `jmp rel32; nop; nop` to
//! an executable trampoline that executes `mov r10, [rax + rcx]`, checks
//! `rcx >= 0x20` (so `rcx - 0x20` is strictly in-bounds), issues
//! `prefetcht0 [r11 + 0x20]` for the non-null pointer 4 iterations ahead,
//! preserves `r11`, and executes `test r10, r10` right before jumping back to
//! `0x5383487` so flags are identical for `je`.

/// Loop head RVA (`mov r10, [rax + rcx]; test r10, r10`).
pub(crate) const LOOP_RVA: usize = 0x538_3480;
pub(crate) const LOOP_BYTES: [u8; 7] = [
    0x4C, 0x8B, 0x14, 0x08, // mov r10, [rax + rcx]
    0x4D, 0x85, 0xD2, // test r10, r10
];

/// Loop head + branch verified to confirm exact retail loop.
pub(crate) const CTX_BYTES: [u8; 13] = [
    0x4C, 0x8B, 0x14, 0x08, // mov r10, [rax + rcx]
    0x4D, 0x85, 0xD2, // test r10, r10
    0x0F, 0x84, 0xFF, 0x00, 0x00, 0x00, // je 0x538358c
];

/// Resume target immediately after the replaced 7 bytes.
pub(crate) const RESUME_RVA: usize = LOOP_RVA + LOOP_BYTES.len();

/// 32-byte trampoline prefix (without trailing `jmp rel32`).
pub(crate) const TRAMPOLINE_PREFIX: [u8; 32] = [
    0x4C, 0x8B, 0x14, 0x08, //  0: mov r10, [rax + rcx]
    0x48, 0x83, 0xF9, 0x20, //  4: cmp rcx, 0x20
    0x72, 0x13, //  8: jb +19 -> 29 (test r10, r10)
    0x41, 0x53, // 10: push r11
    0x4C, 0x8B, 0x5C, 0x08, 0xE0, // 12: mov r11, [rax + rcx - 0x20]
    0x4D, 0x85, 0xDB, // 17: test r11, r11
    0x74, 0x05, // 20: jz +5 -> 27 (pop r11)
    0x41, 0x0F, 0x18, 0x4B, 0x20, // 22: prefetcht0 [r11 + 0x20]
    0x41, 0x5B, // 27: pop r11
    0x4D, 0x85, 0xD2, // 29: test r10, r10
];

/// Verifies retail bytes at `0x5383480`, emits the prefetch trampoline into
/// `arena`, and redirects `0x5383480` to it.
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
        super::patch::check_bytes(base, size, LOOP_RVA, &CTX_BYTES)?;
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

    let entry_jmp = super::patch::rel_jump(base + LOOP_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; LOOP_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&entry_jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, LOOP_RVA, &LOOP_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu aabb_prefetch: placed prefetcht0 (+4 lookahead) at 0x5383480");
    Ok(())
}
