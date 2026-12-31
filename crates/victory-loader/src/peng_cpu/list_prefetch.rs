//! uProf-guided intrusive linked-list `prefetcht0` patch for the three virtual
//! dispatch loops in `0x0110ed0..0x0111391` (hot PC `0x0111226`, part of
//! `~4,100` cyc combined with `0x01110e1`, IPC `0.33–0.41`, `9.4%` L1 miss).
//!
//! Each loop loads `next = [rcx + 0x10]` and immediately invokes
//! `call [vtable + 0x10]`. Issuing `prefetcht0 [next]` (when non-null) right
//! before the virtual call overlaps the next node's cache-line fill (vtable
//! pointer `+0x00` and `next` pointer `+0x10`) with the callee's execution.

/// Site 1: `0x0111086` (`mov rax,[rcx]; mov r13,[rcx+0x10]; mov rdx,r14`).
pub(crate) const SITE1_RVA: usize = 0x011_1086;
pub(crate) const SITE1_BYTES: [u8; 10] =
    [0x48, 0x8B, 0x01, 0x4C, 0x8B, 0x69, 0x10, 0x4C, 0x89, 0xF2];
pub(crate) const SITE1_PREFIX: [u8; 20] = [
    0x48, 0x8B, 0x01, //  0: mov rax, [rcx]
    0x4C, 0x8B, 0x69, 0x10, //  3: mov r13, [rcx + 0x10]
    0x4D, 0x85, 0xED, //  7: test r13, r13
    0x74, 0x05, // 10: je +5 -> 17
    0x41, 0x0F, 0x18, 0x4D, 0x00, // 12: prefetcht0 [r13]
    0x4C, 0x89, 0xF2, // 17: mov rdx, r14
];

/// Site 2 (HOT `0x0111226`): `0x0111223` (`mov rax,[rcx]; mov r13,[rcx+0x10]; mov rdx,r12`).
pub(crate) const SITE2_RVA: usize = 0x011_1223;
pub(crate) const SITE2_BYTES: [u8; 10] =
    [0x48, 0x8B, 0x01, 0x4C, 0x8B, 0x69, 0x10, 0x4C, 0x89, 0xE2];
pub(crate) const SITE2_PREFIX: [u8; 20] = [
    0x48, 0x8B, 0x01, //  0: mov rax, [rcx]
    0x4C, 0x8B, 0x69, 0x10, //  3: mov r13, [rcx + 0x10]
    0x4D, 0x85, 0xED, //  7: test r13, r13
    0x74, 0x05, // 10: je +5 -> 17
    0x41, 0x0F, 0x18, 0x4D, 0x00, // 12: prefetcht0 [r13]
    0x4C, 0x89, 0xE2, // 17: mov rdx, r12
];

/// Site 3: `0x01112a0` (`mov rax,[rcx]; mov rbx,[rcx+0x10]; mov rdx,r12`).
pub(crate) const SITE3_RVA: usize = 0x011_12A0;
pub(crate) const SITE3_BYTES: [u8; 10] =
    [0x48, 0x8B, 0x01, 0x48, 0x8B, 0x59, 0x10, 0x4C, 0x89, 0xE2];
pub(crate) const SITE3_PREFIX: [u8; 19] = [
    0x48, 0x8B, 0x01, //  0: mov rax, [rcx]
    0x48, 0x8B, 0x59, 0x10, //  3: mov rbx, [rcx + 0x10]
    0x48, 0x85, 0xDB, //  7: test rbx, rbx
    0x74, 0x04, // 10: je +4 -> 16
    0x0F, 0x18, 0x4B, 0x00, // 12: prefetcht0 [rbx]
    0x4C, 0x89, 0xE2, // 16: mov rdx, r12
];

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn patch_one(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
    rva: usize,
    expected: &[u8; 10],
    prefix: &[u8],
) -> Result<(), &'static str> {
    let mut stub = Vec::with_capacity(prefix.len() + 5);
    stub.extend_from_slice(prefix);
    stub.extend_from_slice(&[0u8; 5]);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + prefix.len(), base + rva + expected.len())?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + prefix.len()) as *mut u8, 5);
    }

    let entry_jmp = super::patch::rel_jump(base + rva, stub_addr)?;
    let mut patch_bytes = [0x90u8; 10];
    patch_bytes[..5].copy_from_slice(&entry_jmp);

    // SAFETY: verified by caller; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, rva, expected, &patch_bytes)?;
    }
    Ok(())
}

/// Verifies all three retail sites and redirects each to a next-node
/// `prefetcht0` trampoline.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // Verify all three before writing any of them.
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, SITE1_RVA, &SITE1_BYTES)?;
        super::patch::check_bytes(base, size, SITE2_RVA, &SITE2_BYTES)?;
        super::patch::check_bytes(base, size, SITE3_RVA, &SITE3_BYTES)?;
        patch_one(base, size, arena, SITE1_RVA, &SITE1_BYTES, &SITE1_PREFIX)?;
        patch_one(base, size, arena, SITE2_RVA, &SITE2_BYTES, &SITE2_PREFIX)?;
        patch_one(base, size, arena, SITE3_RVA, &SITE3_BYTES, &SITE3_PREFIX)?;
    }
    tracing::info!(
        "peng_cpu list_prefetch: placed next-node prefetcht0 at 0x111086, 0x111223, 0x1112a0"
    );
    Ok(())
}
