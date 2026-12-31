//! uProf-guided 4-way MLP component-lookup replacement for leaf function
//! `0x50705d0..0x507060b` (hot PC `0x50705ff`: `3,369` cyc, IPC `0.36`,
//! 9.6% L1 miss in `city-dense-drive` `dense2`).
//!
//! Original function checks a bitmask, loads `(count, items_ptr)`, then runs a
//! serial pointer-chasing linear scan comparing `*(u32*)(items[i] + 0x10) == edx`.
//!
//! Replacement preserves exact first-match return semantics and uses only
//! volatile registers (`rax, rcx, rdx, r8, r9, r10, r11`) with zero stack
//! frame. When `remaining >= 4`, it loads all 4 pointers and issues
//! `prefetcht0 [ptr + 0x10]` for entries `+1, +2, +3` before comparing in
//! order `0, 1, 2, 3`, overlapping up to 4 L1/L2 cache misses per iteration.

/// Leaf function entry RVA.
pub(crate) const FN_RVA: usize = 0x507_05D0;
pub(crate) const FN_BYTES: [u8; 60] = [
    0x48, 0x8B, 0x41, 0x10, 0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC4, 0x42, 0xE9, 0xF7, 0xC0, 0x48,
    0xC1, 0xE8, 0x1F, 0x41, 0x85, 0xC0, 0x74, 0x21, 0x44, 0x8B, 0x41, 0x04, 0x4D, 0x85, 0xC0, 0x74,
    0x18, 0x48, 0x8B, 0x49, 0x08, 0x45, 0x31, 0xC9, 0x4A, 0x8B, 0x04, 0xC9, 0x39, 0x50, 0x10, 0x74,
    0x0A, 0x49, 0xFF, 0xC1, 0x4D, 0x39, 0xC8, 0x75, 0xEF, 0x31, 0xC0, 0xC3,
];

/// Self-contained 150-byte 4-way MLP replacement function.
pub(crate) const REPLACEMENT: [u8; 150] = [
    0x48, 0x8B, 0x41, 0x10, //   0: mov rax, [rcx + 0x10]
    0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, //   4: mov r8d, 1
    0xC4, 0x42, 0xE9, 0xF7, 0xC0, //  10: shlx r8, r8, rdx
    0x48, 0xC1, 0xE8, 0x1F, //  15: shr rax, 0x1f
    0x41, 0x85, 0xC0, //  19: test r8d, eax
    0x74, 0x7B, //  22: je .ret_null (147)
    0x44, 0x8B, 0x41, 0x04, //  24: mov r8d, [rcx + 4]
    0x4D, 0x85, 0xC0, //  28: test r8, r8
    0x74, 0x72, //  31: je .ret_null (147)
    0x48, 0x8B, 0x49, 0x08, //  33: mov rcx, [rcx + 8]
    0x45, 0x31, 0xC9, //  37: xor r9d, r9d
    // .vec_loop (40):
    0x4D, 0x89, 0xC2, //  40: mov r10, r8
    0x4D, 0x29, 0xCA, //  43: sub r10, r9
    0x49, 0x83, 0xFA, 0x04, //  46: cmp r10, 4
    0x72, 0x49, //  50: jb .scalar_check (125)
    0x4A, 0x8B, 0x04, 0xC9, //  52: mov rax, [rcx + r9*8]
    0x4E, 0x8B, 0x54, 0xC9, 0x08, //  56: mov r10, [rcx + r9*8 + 8]
    0x4E, 0x8B, 0x5C, 0xC9, 0x10, //  61: mov r11, [rcx + r9*8 + 16]
    0x41, 0x0F, 0x18, 0x4A, 0x10, //  66: prefetcht0 [r10 + 0x10]
    0x41, 0x0F, 0x18, 0x4B, 0x10, //  71: prefetcht0 [r11 + 0x10]
    0x4E, 0x8B, 0x54, 0xC9, 0x18, //  76: mov r10, [rcx + r9*8 + 24]
    0x41, 0x0F, 0x18, 0x4A, 0x10, //  81: prefetcht0 [r10 + 0x10]
    0x39, 0x50, 0x10, //  86: cmp dword [rax + 0x10], edx
    0x74, 0x3A, //  89: je .ret (149)
    0x4A, 0x8B, 0x44, 0xC9, 0x08, //  91: mov rax, [rcx + r9*8 + 8]
    0x39, 0x50, 0x10, //  96: cmp dword [rax + 0x10], edx
    0x74, 0x30, //  99: je .ret (149)
    0x4A, 0x8B, 0x44, 0xC9, 0x10, // 101: mov rax, [rcx + r9*8 + 16]
    0x39, 0x50, 0x10, // 106: cmp dword [rax + 0x10], edx
    0x74, 0x26, // 109: je .ret (149)
    0x4C, 0x89, 0xD0, // 111: mov rax, r10
    0x39, 0x50, 0x10, // 114: cmp dword [rax + 0x10], edx
    0x74, 0x1E, // 117: je .ret (149)
    0x49, 0x83, 0xC1, 0x04, // 119: add r9, 4
    0xEB, 0xAB, // 123: jmp .vec_loop (40)
    // .scalar_check (125):
    0x4D, 0x39, 0xC1, // 125: cmp r9, r8
    0x73, 0x11, // 128: jae .ret_null (147)
    // .scalar_loop (130):
    0x4A, 0x8B, 0x04, 0xC9, // 130: mov rax, [rcx + r9*8]
    0x39, 0x50, 0x10, // 134: cmp dword [rax + 0x10], edx
    0x74, 0x0A, // 137: je .ret (149)
    0x49, 0xFF, 0xC1, // 139: inc r9
    0x4D, 0x39, 0xC8, // 142: cmp r8, r9
    0x75, 0xEF, // 145: jne .scalar_loop (130)
    // .ret_null (147):
    0x31, 0xC0, // 147: xor eax, eax
    // .ret (149):
    0xC3, // 149: ret
];

/// Verifies `0x50705d0` (all 60 bytes), emits `REPLACEMENT` into `arena`, and
/// redirects the function entry to it.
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
    }

    let stub_addr = arena.emit_bytes(&REPLACEMENT)?;
    let entry_jmp = super::patch::rel_jump(base + FN_RVA, stub_addr)?;

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, FN_RVA, &FN_BYTES[..5], &entry_jmp)?;
    }
    tracing::info!("peng_cpu comp_find: placed 4-way MLP replacement at 0x50705d0");
    Ok(())
}
