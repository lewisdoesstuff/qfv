//! uProf-guided dead overlapping YMM store removal + `prefetcht0` patch at
//! `0x0075809..0x0075821` (hot PC `0x0075813`: `2,025` cyc, IPC `0.11`,
//! 7.7% L1 miss in `city-dense-drive` `dense2`).
//!
//! Original 96-byte-stride loop head:
//! ```text
//! 0x0075809: vxorps  xmm0, xmm0, xmm0
//! 0x007580d: vmovups ymmword [rsp + 0x40], ymm0   ; dead overlapping store!
//! 0x0075813: vmovups ymmword [rsp + 0x30], ymm0   ; dead overlapping store!
//! 0x0075819: mov     r14, [rsi]
//! 0x007581c: mov     r15, [r14 + r13 + 0x48]
//! ...
//! 0x0075830: je      0x007589b                    ; skips item (nothing reads stack)
//! ...
//! 0x007583e: call    0x55ace30                    ; overwrites all 48 bytes [rsp+0x30..0x60)
//! ```
//!
//! Both `vmovups ymmword` stores are mathematically dead on every path (skipped
//! iterations never read `[rsp+0x30..0x60)`, and taken iterations call
//! `0x55ace30`, which unconditionally writes all 12 floats at offsets
//! `+0x00..+0x2c`). Replaces `0x0075809..0x0075821` (24 bytes) with a jump to
//! a 36-byte trampoline that drops the dead stores, executes the two loads, and
//! prefetches `[r14 + r13 + 0x1c8]` (+4 iterations at stride `0x60`) when
//! `rbp + 4 < (eax & 0x3ffffff)`.

/// Loop head RVA (24 bytes).
pub(crate) const LOOP_RVA: usize = 0x007_5809;
pub(crate) const LOOP_BYTES: [u8; 24] = [
    0xC5, 0xF8, 0x57, 0xC0, // vxorps xmm0, xmm0, xmm0
    0xC5, 0xFC, 0x11, 0x44, 0x24, 0x40, // vmovups ymmword [rsp + 0x40], ymm0
    0xC5, 0xFC, 0x11, 0x44, 0x24, 0x30, // vmovups ymmword [rsp + 0x30], ymm0
    0x4C, 0x8B, 0x36, // mov r14, [rsi]
    0x4F, 0x8B, 0x7C, 0x2E, 0x48, // mov r15, [r14 + r13 + 0x48]
];

/// Verified `call 0x55ace30` proving the stack buffer is unconditionally overwritten.
pub(crate) const CALL_RVA: usize = 0x007_583E;
pub(crate) const CALL_BYTES: [u8; 5] = [0xE8, 0xED, 0x75, 0x53, 0x05];

/// Resume target immediately after the replaced 24 bytes.
pub(crate) const RESUME_RVA: usize = LOOP_RVA + LOOP_BYTES.len();

/// 36-byte trampoline prefix (without trailing `jmp rel32`).
pub(crate) const TRAMPOLINE_PREFIX: [u8; 36] = [
    0x4C, 0x8B, 0x36, //  0: mov r14, [rsi]
    0x4F, 0x8B, 0x7C, 0x2E, 0x48, //  3: mov r15, [r14 + r13 + 0x48]
    0x51, //  8: push rcx
    0x89, 0xC1, //  9: mov ecx, eax
    0x81, 0xE1, 0xFF, 0xFF, 0xFF, 0x03, // 11: and ecx, 0x3ffffff
    0x48, 0x29, 0xE9, // 17: sub rcx, rbp
    0x48, 0x83, 0xF9, 0x04, // 20: cmp rcx, 4
    0x76, 0x09, // 24: jbe +9 -> 35 (pop rcx)
    0x43, 0x0F, 0x18, 0x8C, 0x2E, 0xC8, 0x01, 0x00,
    0x00, // 26: prefetcht0 [r14 + r13 + 0x1c8]
    0x59, // 35: pop rcx
];

/// Verifies retail bytes at `0x0075809` and `0x007583e`, emits the trampoline
/// into `arena`, and redirects `0x0075809` to it.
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
        super::patch::check_bytes(base, size, CALL_RVA, &CALL_BYTES)?;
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
    tracing::info!(
        "peng_cpu dead_ymm_prefetch: removed dead YMM zero-stores + added +4 prefetcht0 at 0x0075809"
    );
    Ok(())
}
