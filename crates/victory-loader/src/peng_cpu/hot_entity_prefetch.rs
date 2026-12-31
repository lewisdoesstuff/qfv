//! uProf-guided AoS entity-pointer `prefetchw` / `prefetcht0` patch for the
//! #1 hottest title function (`0x4f2ab60..0x4f2b0e0`, hot PC `0x4f2acfb`:
//! `5,265` cyc, IPC `0.36`, 9.2% L1 miss in `city-dense-drive` `dense2`).
//!
//! Loop body (stride `0x20`, end offset `r13`):
//! ```text
//! 0x4f2ac9d: test byte ptr [rbp + r14 + 0xc], 1
//! 0x4f2aca3: je   0x4f2b08b
//! 0x4f2aca9: mov  r12, qword ptr [rbp + r14]         ; entity ptr
//! 0x4f2acae: mov  rax, qword ptr [rbp + r14 + 0x10]
//! ...
//! 0x4f2acea: mov  byte ptr [r12 + 0x90], al          ; RFO cache miss (line +0x80)
//! 0x4f2acf2: and  byte ptr [r12 + 0x94], 0xbf        ; same line +0x80
//! 0x4f2acfb: mov  rcx, qword ptr [rbp + r14 + 0x18]  ; <-- stalled on RFO fill
//! ```
//!
//! Replaces the 10 bytes at `0x4f2aca9..0x4f2acb3` with `jmp rel32; nop*5` to
//! an executable trampoline that executes the original two loads, checks
//! `r14 + 0x80 < r13` (strictly in-bounds +4 lookahead), prefetches the
//! descriptor table `+8` entries ahead (`[rbp + rcx + 0x80]`), verifies the
//! active bit and non-null entity pointer, and issues `prefetchw [rcx + 0x80]`
//! (falling back to `prefetcht0` if the CPU lacks `PREFETCHW`).
//! Only `rcx` is temporarily used and is restored via `push/pop`.

/// Entry of the active-entity load sequence (`mov r12, [rbp+r14]; mov rax, [rbp+r14+0x10]`).
pub(crate) const SITE_RVA: usize = 0x4F2_ACA9;
pub(crate) const SITE_BYTES: [u8; 10] = [
    0x4E, 0x8B, 0x64, 0x35, 0x00, // mov r12, [rbp + r14]
    0x4A, 0x8B, 0x44, 0x35, 0x10, // mov rax, [rbp + r14 + 0x10]
];

/// Surrounding active-flag check verified to confirm the exact retail loop.
pub(crate) const CTX_RVA: usize = 0x4F2_AC9D;
pub(crate) const CTX_BYTES: [u8; 17] = [
    0x42, 0xF6, 0x44, 0x35, 0x0C, 0x01, // test byte [rbp + r14 + 0xc], 1
    0x0F, 0x84, 0xE2, 0x03, 0x00, 0x00, // je 0x4f2b08b
    0x4E, 0x8B, 0x64, 0x35, 0x00, // mov r12, [rbp + r14]
];

/// Resume target immediately after the replaced 10 bytes.
pub(crate) const RESUME_RVA: usize = SITE_RVA + SITE_BYTES.len();

/// 56-byte trampoline prefix (without trailing `jmp rel32`) using `prefetchw`.
pub(crate) const TRAMPOLINE_PREFIX_PFW: [u8; 56] = [
    0x4E, 0x8B, 0x64, 0x35, 0x00, //  0: mov r12, [rbp + r14]
    0x4A, 0x8B, 0x44, 0x35, 0x10, //  5: mov rax, [rbp + r14 + 0x10]
    0x51, // 10: push rcx
    0x49, 0x8D, 0x8E, 0x80, 0x00, 0x00, 0x00, // 11: lea rcx, [r14 + 0x80]
    0x4C, 0x39, 0xE9, // 18: cmp rcx, r13
    0x73, 0x20, // 21: jae +32 -> 55 (pop rcx)
    0x0F, 0x18, 0x8C, 0x0D, 0x80, 0x00, 0x00, 0x00, // 23: prefetcht0 [rbp + rcx + 0x80]
    0xF6, 0x44, 0x0D, 0x0C, 0x01, // 31: test byte [rbp + rcx + 0xc], 1
    0x74, 0x11, // 36: jz +17 -> 55 (pop rcx)
    0x48, 0x8B, 0x4C, 0x0D, 0x00, // 38: mov rcx, [rbp + rcx]
    0x48, 0x85, 0xC9, // 43: test rcx, rcx
    0x74, 0x07, // 46: jz +7 -> 55 (pop rcx)
    0x0F, 0x0D, 0x89, 0x80, 0x00, 0x00, 0x00, // 48: prefetchw [rcx + 0x80]
    0x59, // 55: pop rcx
];

/// Returns `true` if the CPU supports `PREFETCHW` (CPUID `0x80000001` ECX bit 8).
#[cfg(all(windows, target_arch = "x86_64"))]
fn has_prefetchw() -> bool {
    // SAFETY: CPUID leaf 0x80000000/0x80000001 are always supported on x86-64.
    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return false;
    }
    (core::arch::x86_64::__cpuid(0x8000_0001).ecx & (1 << 8)) != 0
}

/// Verifies retail bytes at `0x4f2ac9d` and `0x4f2aca9`, emits the trampoline
/// into `arena`, and redirects `0x4f2aca9` to it.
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
        super::patch::check_bytes(base, size, CTX_RVA, &CTX_BYTES)?;
        super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)?;
    }

    let use_pfw = has_prefetchw();
    let mut stub = [0u8; TRAMPOLINE_PREFIX_PFW.len() + 5];
    stub[..TRAMPOLINE_PREFIX_PFW.len()].copy_from_slice(&TRAMPOLINE_PREFIX_PFW);
    if !use_pfw {
        // Turn `0F 0D 89 80 00 00 00` (`prefetchw`) into `0F 18 89 80 00 00 00` (`prefetcht0`).
        stub[49] = 0x18;
    }
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + TRAMPOLINE_PREFIX_PFW.len(), base + RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (stub_addr + TRAMPOLINE_PREFIX_PFW.len()) as *mut u8,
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
    tracing::info!(
        mode = if use_pfw { "prefetchw" } else { "prefetcht0" },
        "peng_cpu hot_entity_prefetch: placed +4 lookahead at 0x4f2aca9"
    );
    Ok(())
}
