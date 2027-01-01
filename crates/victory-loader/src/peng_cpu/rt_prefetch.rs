//! uProf-guided render-thread software prefetch patches for:
//! - `0x04ebd630` (#1 unpatched GTA 6 function on 5 render threads: `3,841` ops,
//!   `1.46%` 5RT, `L1M=8.7%, L2M=2.8%, T2R=425.1`): lookahead `prefetcht0` at
//!   `0x04ebd743` (`+4` table slot and `+2` dereferenced object pointer).
//! - `0x00033cc0` (`refresh_small`, `1,524` ops, `0.58%` 5RT,
//!   `L1M=24.0%, L2M=14.4%, T2R=296.9`): entry `prefetcht0` of `[rcx+0x40]` &
//!   `[rcx+0x08]` at `0x00033cd0`, plus `prefetcht0 [rcx]` before
//!   `call 0x4d9db40` at `0x00033db0` to hide the `L2M=136` double-deref miss
//!   at `0x00033f22..0x00033f32`.

// --- 0x04ebd630 (rt_draw_loop) ---
#[cfg(test)]
pub(crate) const RT_FN_START: usize = 0x04EB_D630;
#[cfg(test)]
pub(crate) const RT_FN_END: usize = 0x04EB_E50E;
#[cfg(test)]
pub(crate) const RT_FN_BLAKE3: &str =
    "ab3f5c5ef7e243d4efb964953d8e832be77749b31f7dbe4395e9d758b29cf120";

pub(crate) const RT_SITE_RVA: usize = 0x04EB_D743;
pub(crate) const RT_SITE_BYTES: [u8; 12] = [
    0x49, 0x8B, 0x46, 0x20, // mov rax, [r14 + 0x20]
    0x49, 0x89, 0xFF, // mov r15, rdi
    0x42, 0x0F, 0xB7, 0x04, 0x60, // movzx eax, word [rax + r12*2]
];
pub(crate) const RT_CHECK_RVA: usize = 0x04EB_D74F;
pub(crate) const RT_CHECK_BYTES: [u8; 13] = [
    0x48, 0x85, 0xFF, // test rdi, rdi
    0x75, 0x08, // jne +8
    0x49, 0x8B, 0x4D, 0x10, // mov rcx, [r13 + 0x10]
    0x4C, 0x8B, 0x3C, 0xC1, // mov r15, [rcx + rax*8]
];

/// 78-byte capstone-verified lookahead `prefetcht0` prefix (followed by
/// `jmp rel32` to `RT_CHECK_RVA`). Always prefetches `[r14 + 0x14]` (hot
/// struct fields `+0x14..+0x36`), prefetches `[rdi + 0x10]` when `rdi != 0`,
/// and keeps the `+4`/`+2` table & object lookahead when `rdi == 0`.
pub(crate) const RT_STUB_PREFIX: [u8; 78] = [
    0x49, 0x8B, 0x46, 0x20, //  0: mov rax, [r14 + 0x20]
    0x41, 0x0F, 0x18, 0x4E, 0x14, //  4: prefetcht0 [r14 + 0x14]
    0x49, 0x89, 0xFF, //  9: mov r15, rdi
    0x48, 0x85, 0xFF, // 12: test rdi, rdi
    0x74, 0x06, // 15: je .rdi_null (23)
    0x0F, 0x18, 0x4F, 0x10, // 17: prefetcht0 [rdi + 0x10]
    0xEB, 0x32, // 21: jmp .done (73)
    // .rdi_null (23):
    0x49, 0x8D, 0x54, 0x24, 0x04, // 23: lea rdx, [r12 + 4]
    0x48, 0x3B, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00, // 28: cmp rdx, [rsp + 0xa0]
    0x73, 0x23, // 36: jae .done (73)
    0x49, 0x8B, 0x4D, 0x10, // 38: mov rcx, [r13 + 0x10]
    0x48, 0x85, 0xC9, // 42: test rcx, rcx
    0x74, 0x1A, // 45: je .done (73)
    0x0F, 0xB7, 0x14, 0x50, // 47: movzx edx, word [rax + rdx*2]
    0x0F, 0x18, 0x0C, 0xD1, // 51: prefetcht0 [rcx + rdx*8]
    0x42, 0x0F, 0xB7, 0x54, 0x60, 0x04, // 55: movzx edx, word [rax + r12*2 + 4]
    0x48, 0x8B, 0x0C, 0xD1, // 61: mov rcx, [rcx + rdx*8]
    0x48, 0x85, 0xC9, // 65: test rcx, rcx
    0x74, 0x03, // 68: je .done (73)
    0x0F, 0x18, 0x09, // 70: prefetcht0 [rcx]
    // .done (73):
    0x42, 0x0F, 0xB7, 0x04, 0x60, // 73: movzx eax, word [rax + r12*2]
];

// --- 0x00033cc0 (refresh_small) ---
pub(crate) const RS_FN_START: usize = 0x0003_3CC0;
#[cfg(test)]
pub(crate) const RS_FN_END: usize = 0x0003_4460;
#[cfg(test)]
pub(crate) const RS_FN_BLAKE3: &str =
    "ca1d2e8b87fcfd03bc0ded1964f00029591f11bd490fc9941cadacd90035d0b0";
pub(crate) const RS_PROLOGUE_BYTES: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, // push r15..r12
    0x56, 0x57, 0x55, 0x53, // push rsi, rdi, rbp, rbx
    0x48, 0x83, 0xEC, 0x48, // sub rsp, 0x48
];

pub(crate) const RS_ENTRY_RVA: usize = 0x0003_3CD0;
pub(crate) const RS_ENTRY_BYTES: [u8; 8] = [
    0x48, 0x89, 0x54, 0x24, 0x38, // mov [rsp + 0x38], rdx
    0x49, 0x89, 0xCE, // mov r14, rcx
];
pub(crate) const RS_ENTRY_STUB_PREFIX: [u8; 16] = [
    0x48, 0x89, 0x54, 0x24, 0x38, //  0: mov [rsp + 0x38], rdx
    0x49, 0x89, 0xCE, //  5: mov r14, rcx
    0x0F, 0x18, 0x49, 0x40, //  8: prefetcht0 [rcx + 0x40]
    0x0F, 0x18, 0x49, 0x08, // 12: prefetcht0 [rcx + 0x08]
];

pub(crate) const RS_CALL_RVA: usize = 0x0003_3DB0;
pub(crate) const RS_CALL_TARGET_RVA: usize = 0x04D9_DB40;
pub(crate) const RS_CALL_BYTES: [u8; 9] = [
    0x49, 0x8B, 0x4E, 0x40, // mov rcx, [r14 + 0x40]
    0xE8, 0x87, 0x9D, 0xD6, 0x04, // call 0x4d9db40
];
/// Two-level null-safe prefetch covering both `[r14+0x40]` and the hot
/// double-deref target `[[r14+0x40]]+0x28` (108 DRAM misses at `0x00033f32`!).
pub(crate) const RS_CALL_STUB_PREFIX: [u8; 24] = [
    0x49, 0x8B, 0x4E, 0x40, //  0: mov rcx, [r14 + 0x40]
    0x48, 0x85, 0xC9, //  4: test rcx, rcx
    0x74, 0x0F, //  7: je .skip (24)
    0x0F, 0x18, 0x09, //  9: prefetcht0 [rcx]
    0x48, 0x8B, 0x01, // 12: mov rax, [rcx]
    0x48, 0x85, 0xC0, // 15: test rax, rax
    0x74, 0x04, // 18: je .skip (24)
    0x0F, 0x18, 0x48, 0x28, // 20: prefetcht0 [rax + 0x28]
];

/// Installs the `0x04ebd630` render-thread draw-loop prefetch trampoline.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_rt_draw(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise. Check exact contiguous site+following bytes
    // (25 B) rather than hashing the 3.8 KB body, which contains PE relocations
    // patched by the loader before `peng_cpu` runs.
    unsafe {
        super::patch::check_bytes(base, size, RT_SITE_RVA, &RT_SITE_BYTES)?;
        super::patch::check_bytes(base, size, RT_CHECK_RVA, &RT_CHECK_BYTES)?;
    }

    let mut stub = [0u8; RT_STUB_PREFIX.len() + 5];
    stub[..RT_STUB_PREFIX.len()].copy_from_slice(&RT_STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + RT_STUB_PREFIX.len(), base + RT_CHECK_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (stub_addr + RT_STUB_PREFIX.len()) as *mut u8,
            5,
        );
    }

    let entry_jmp = super::patch::rel_jump(base + RT_SITE_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; RT_SITE_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&entry_jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, RT_SITE_RVA, &RT_SITE_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu rt_prefetch: placed +4/+2 lookahead prefetcht0 at 0x04ebd743");
    Ok(())
}

/// Installs the `0x00033cc0` (`refresh_small`) entry & double-deref prefetch
/// trampolines.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install_refresh_small(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise. Check exact prologue (16 B) + entry (8 B) +
    // call site (9 B) bytes rather than hashing the 1.9 KB body, which contains
    // PE relocations patched before `peng_cpu` runs.
    unsafe {
        super::patch::check_bytes(base, size, RS_FN_START, &RS_PROLOGUE_BYTES)?;
        super::patch::check_bytes(base, size, RS_ENTRY_RVA, &RS_ENTRY_BYTES)?;
        super::patch::check_bytes(base, size, RS_CALL_RVA, &RS_CALL_BYTES)?;
    }

    // Site 1: entry prefetch at 0x00033cd0 (8 bytes).
    let mut e_stub = [0u8; RS_ENTRY_STUB_PREFIX.len() + 5];
    e_stub[..RS_ENTRY_STUB_PREFIX.len()].copy_from_slice(&RS_ENTRY_STUB_PREFIX);
    let e_addr = arena.emit_bytes(&e_stub)?;
    let e_back = super::patch::rel_jump(
        e_addr + RS_ENTRY_STUB_PREFIX.len(),
        base + RS_ENTRY_RVA + RS_ENTRY_BYTES.len(),
    )?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            e_back.as_ptr(),
            (e_addr + RS_ENTRY_STUB_PREFIX.len()) as *mut u8,
            5,
        );
    }

    // Site 2: prefetch [rcx] before call 0x4d9db40 at 0x00033db0 (9 bytes).
    let mut c_stub = [0u8; RS_CALL_STUB_PREFIX.len() + 10];
    c_stub[..RS_CALL_STUB_PREFIX.len()].copy_from_slice(&RS_CALL_STUB_PREFIX);
    let c_addr = arena.emit_bytes(&c_stub)?;
    let c_call = super::patch::rel_call(
        c_addr + RS_CALL_STUB_PREFIX.len(),
        base + RS_CALL_TARGET_RVA,
    )?;
    let c_back = super::patch::rel_jump(
        c_addr + RS_CALL_STUB_PREFIX.len() + 5,
        base + RS_CALL_RVA + RS_CALL_BYTES.len(),
    )?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            c_call.as_ptr(),
            (c_addr + RS_CALL_STUB_PREFIX.len()) as *mut u8,
            5,
        );
        std::ptr::copy_nonoverlapping(
            c_back.as_ptr(),
            (c_addr + RS_CALL_STUB_PREFIX.len() + 5) as *mut u8,
            5,
        );
    }

    let e_jmp = super::patch::rel_jump(base + RS_ENTRY_RVA, e_addr)?;
    let mut e_patch = [0x90u8; RS_ENTRY_BYTES.len()];
    e_patch[..5].copy_from_slice(&e_jmp);

    let c_jmp = super::patch::rel_jump(base + RS_CALL_RVA, c_addr)?;
    let mut c_patch = [0x90u8; RS_CALL_BYTES.len()];
    c_patch[..5].copy_from_slice(&c_jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, RS_ENTRY_RVA, &RS_ENTRY_BYTES, &e_patch)?;
        super::patch::write_in_place(base, size, RS_CALL_RVA, &RS_CALL_BYTES, &c_patch)?;
    }
    tracing::info!(
        "peng_cpu refresh_prefetch: placed entry/deref prefetcht0 at 0x00033cd0 and 0x00033db0"
    );
    Ok(())
}
