//! uProf-guided in-place store-forwarding stall fix for GTA 6
//! `0x04e33532..0x04e3354a` (inside `0x04e333f0`, skeletal bone eval,
//! `2,963` ops in IBS #3265, `L1M=7.0%, L2M=5.5%, DRAM=5.0%, T2R=235.2`).
//!
//! Retail loads two overlapping `ymm`s from `[rax + rcx + 0x30]` and `+0x40`,
//! stores both to `[rsp + 0x30]`/`[rsp + 0x40]`, then immediately reloads
//! `xmm10`, `xmm9`, `xmm11` from `[rsp + 0x30/0x40/0x50]` — causing a classic
//! store-forwarding stall.
//!
//! **CRITICAL (`#3273` regression):** the root-bone branch `0x04e336ef` jumps
//! directly to `0x04e3354a` (`vmovaps xmm10, [rsp + 0x30]`) after calling
//! `0x04da5ae0(rsi, [rsp + 0x30], ebp)`. So we patch **only** `0x04e33532..0x04e3354a`
//! (24 bytes): direct `vmovups xmm10/9/11` loads + `jmp 0x04e3355c`, leaving
//! `0x04e3354a..0x04e3355c` completely untouched for the root-bone branch!

pub(crate) const PATCH_RVA: usize = 0x04E3_3532;
pub(crate) const PATCH_ORIGINAL: [u8; 24] = [
    0xC5, 0xFC, 0x10, 0x44, 0x08, 0x30, // vmovups ymm0, [rax + rcx + 0x30]
    0xC5, 0xFC, 0x10, 0x4C, 0x08, 0x40, // vmovups ymm1, [rax + rcx + 0x40]
    0xC5, 0xFC, 0x11, 0x4C, 0x24, 0x40, // vmovups [rsp + 0x40], ymm1
    0xC5, 0xFC, 0x11, 0x44, 0x24, 0x30, // vmovups [rsp + 0x30], ymm0
];

/// Guard confirming `0x04e3354a..0x04e3355c` stays untouched for `0x04e336ef`.
pub(crate) const RELOAD_RVA: usize = 0x04E3_354A;
pub(crate) const RELOAD_ORIGINAL: [u8; 18] = [
    0xC5, 0x78, 0x28, 0x54, 0x24, 0x30, // vmovaps xmm10, [rsp + 0x30]
    0xC5, 0x78, 0x28, 0x4C, 0x24, 0x40, // vmovaps xmm9,  [rsp + 0x40]
    0xC5, 0x78, 0x28, 0x5C, 0x24, 0x50, // vmovaps xmm11, [rsp + 0x50]
];

pub(crate) const PATCH_REPLACEMENT: [u8; 24] = [
    0xC5, 0x78, 0x10, 0x54, 0x08, 0x30, //  0: vmovups xmm10, [rax + rcx + 0x30]
    0xC5, 0x78, 0x10, 0x4C, 0x08, 0x40, //  6: vmovups xmm9,  [rax + rcx + 0x40]
    0xC5, 0x78, 0x10, 0x5C, 0x08, 0x50, // 12: vmovups xmm11, [rax + rcx + 0x50]
    0xEB, 0x16, // 18: jmp 0x04e3355c (20 + 0x16 = 42)
    0x0F, 0x1F, 0x40, 0x00, // 20: nop (4 B)
];

/// Parent 4x3 matrix prefetch site (immediately after computing `rax` + `rcx`,
/// ~40 bytes ahead of `vbroadcastss xmm12, [rax + rcx + 0x38]` at `0x04e335b4`).
pub(crate) const PARENT_PF_RVA: usize = 0x04E3_3593;
pub(crate) const PARENT_PF_ORIGINAL: [u8; 10] = [
    0x48, 0x8B, 0x00, // mov rax, [rax]
    0x48, 0x63, 0xCD, // movsxd rcx, ebp
    0x48, 0xC1, 0xE1, 0x06, // shl rcx, 6
];
pub(crate) const PARENT_PF_STUB_PREFIX: [u8; 19] = [
    0x48, 0x8B, 0x00, //  0: mov rax, [rax]
    0x48, 0x63, 0xCD, //  3: movsxd rcx, ebp
    0x48, 0xC1, 0xE1, 0x06, //  6: shl rcx, 6
    0x0F, 0x18, 0x0C, 0x08, // 10: prefetcht0 [rax + rcx]
    0x0F, 0x18, 0x4C, 0x08, 0x38, // 14: prefetcht0 [rax + rcx + 0x38]
];

/// Second STLF stall site (`0x04e33784..0x04e3379c`). Leaves `0x04e3379c..0x04e337ad`
/// completely untouched for jumps from `0x04e33abd` and `0x04e33cbd`.
pub(crate) const STLF2_RVA: usize = 0x04E3_3784;
pub(crate) const STLF2_ORIGINAL: [u8; 24] = [
    0xC5, 0xFC, 0x10, 0x44, 0x08, 0x30, // vmovups ymm0, [rax + rcx + 0x30]
    0xC5, 0xFC, 0x10, 0x4C, 0x08, 0x40, // vmovups ymm1, [rax + rcx + 0x40]
    0xC5, 0xFC, 0x11, 0x4C, 0x24, 0x40, // vmovups [rsp + 0x40], ymm1
    0xC5, 0xFC, 0x11, 0x44, 0x24, 0x30, // vmovups [rsp + 0x30], ymm0
];
pub(crate) const STLF2_GUARD_RVA: usize = 0x04E3_379C;
pub(crate) const STLF2_GUARD_ORIGINAL: [u8; 17] = [
    0x4C, 0x8B, 0x7C, 0x24, 0x20, // mov r15, [rsp + 0x20]
    0xC5, 0x78, 0x28, 0x54, 0x24, 0x30, // vmovaps xmm10, [rsp + 0x30]
    0xC5, 0x78, 0x28, 0x4C, 0x24, 0x40, // vmovaps xmm9,  [rsp + 0x40]
];
pub(crate) const STLF2_REPLACEMENT: [u8; 24] = [
    0xC5, 0x78, 0x10, 0x54, 0x08, 0x30, //  0: vmovups xmm10, [rax + rcx + 0x30]
    0xC5, 0x78, 0x10, 0x4C, 0x08, 0x40, //  6: vmovups xmm9,  [rax + rcx + 0x40]
    0x4C, 0x8B, 0x7C, 0x24, 0x20, // 12: mov r15, [rsp + 0x20]
    0xEB, 0x16, // 17: jmp 0x04e337ad (19 + 0x16 = 41)
    0x0F, 0x1F, 0x44, 0x00, 0x00, // 19: nop (5 B)
];

/// Verifies local-site bytes and writes the bone-eval STLF + parent prefetch patches.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // Verify all sites before writing anything.
    unsafe {
        super::patch::check_bytes(base, size, RELOAD_RVA, &RELOAD_ORIGINAL)?;
        super::patch::check_bytes(base, size, PATCH_RVA, &PATCH_ORIGINAL)?;
        super::patch::check_bytes(base, size, PARENT_PF_RVA, &PARENT_PF_ORIGINAL)?;
        super::patch::check_bytes(base, size, STLF2_GUARD_RVA, &STLF2_GUARD_ORIGINAL)?;
        super::patch::check_bytes(base, size, STLF2_RVA, &STLF2_ORIGINAL)?;
    }

    let mut pf_stub = [0u8; PARENT_PF_STUB_PREFIX.len() + 5];
    pf_stub[..PARENT_PF_STUB_PREFIX.len()].copy_from_slice(&PARENT_PF_STUB_PREFIX);
    let pf_addr = arena.emit_bytes(&pf_stub)?;
    let pf_back = super::patch::rel_jump(
        pf_addr + PARENT_PF_STUB_PREFIX.len(),
        base + PARENT_PF_RVA + PARENT_PF_ORIGINAL.len(),
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            pf_back.as_ptr(),
            (pf_addr + PARENT_PF_STUB_PREFIX.len()) as *mut u8,
            5,
        );
    }
    let pf_jmp = super::patch::rel_jump(base + PARENT_PF_RVA, pf_addr)?;
    let mut pf_patch = [0x90u8; PARENT_PF_ORIGINAL.len()];
    pf_patch[..5].copy_from_slice(&pf_jmp);

    unsafe {
        super::patch::write_group(
            base,
            size,
            &[
                (PATCH_RVA, &PATCH_REPLACEMENT),
                (PARENT_PF_RVA, &pf_patch),
                (STLF2_RVA, &STLF2_REPLACEMENT),
            ],
        )?;
    }
    tracing::info!(
        "peng_cpu bone_prefetch: STLF fix at 0x04e33532 + 0x04e33784 + parent matrix prefetcht0 at 0x04e33593"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn bone_prefetch_skips_untouched_reload_block() {
        // `jmp rel8` at offset 18..20 must land right after RELOAD_ORIGINAL (0x04e3355c).
        assert_eq!(PATCH_REPLACEMENT[18], 0xEB);
        let target = PATCH_RVA + 20 + PATCH_REPLACEMENT[19] as usize;
        assert_eq!(target, RELOAD_RVA + RELOAD_ORIGINAL.len());

        // Second STLF `jmp rel8` at offset 17..19 must land right after STLF2_GUARD_ORIGINAL (0x04e337ad).
        assert_eq!(STLF2_REPLACEMENT[17], 0xEB);
        let target2 = STLF2_RVA + 19 + STLF2_REPLACEMENT[18] as usize;
        assert_eq!(target2, STLF2_GUARD_RVA + STLF2_GUARD_ORIGINAL.len());
    }

    #[test]
    fn bone_prefetch_stlf2_loads_exact_xmm10_9_and_r15() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        let mut code = Vec::new();
        code.extend_from_slice(&[0x41, 0x57]); // push r15
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x50]); // sub rsp, 0x50
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x0C, 0x24]); // vmovups [rsp], xmm9
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x54, 0x24, 0x10]); // vmovups [rsp+0x10], xmm10
        code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x78, 0x56, 0x34, 0x12]); // mov qword [rsp+0x20], 0x12345678
        code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        code.extend_from_slice(&STLF2_REPLACEMENT);
        code.extend_from_slice(&[0xCC; STLF2_GUARD_ORIGINAL.len()]); // trap if jmp misses!
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x12]); // vmovups [rdx], xmm10
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x4A, 0x10]); // vmovups [rdx+0x10], xmm9
        code.extend_from_slice(&[0x4C, 0x89, 0xF8]); // mov rax, r15
        code.extend_from_slice(&[0xC5, 0x78, 0x10, 0x0C, 0x24]); // vmovups xmm9, [rsp]
        code.extend_from_slice(&[0xC5, 0x78, 0x10, 0x54, 0x24, 0x10]); // vmovups xmm10, [rsp+0x10]
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x50]); // add rsp, 0x50
        code.extend_from_slice(&[0x41, 0x5F]); // pop r15
        code.push(0xC3); // ret

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let func: unsafe extern "system" fn(*const f32, *mut f32) -> u64 =
                std::mem::transmute(page);
            let mut src = [0.0f32; 64];
            for (i, v) in src.iter_mut().enumerate() {
                *v = i as f32 + 0.5;
            }
            let mut out = [0.0f32; 8];
            let got_r15 = func(src.as_ptr(), out.as_mut_ptr());
            assert_eq!(got_r15, 0x1234_5678);
            assert_eq!(&out[0..8], &src[12..20]);
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn bone_prefetch_replacement_loads_exact_xmm10_9_11() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Layout: save xmm9..11, run PATCH_REPLACEMENT (jumps over RELOAD_ORIGINAL), store to [rdx], restore.
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]); // sub rsp, 0x38
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x0C, 0x24]); // vmovups [rsp], xmm9
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x54, 0x24, 0x10]); // vmovups [rsp+0x10], xmm10
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x5C, 0x24, 0x20]); // vmovups [rsp+0x20], xmm11
        code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        code.extend_from_slice(&PATCH_REPLACEMENT);
        code.extend_from_slice(&[0xCC; RELOAD_ORIGINAL.len()]); // trap if jmp misses!
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x12]); // vmovups [rdx], xmm10
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x4A, 0x10]); // vmovups [rdx+0x10], xmm9
        code.extend_from_slice(&[0xC5, 0x78, 0x11, 0x5A, 0x20]); // vmovups [rdx+0x20], xmm11
        code.extend_from_slice(&[0xC5, 0x78, 0x10, 0x0C, 0x24]); // vmovups xmm9, [rsp]
        code.extend_from_slice(&[0xC5, 0x78, 0x10, 0x54, 0x24, 0x10]); // vmovups xmm10, [rsp+0x10]
        code.extend_from_slice(&[0xC5, 0x78, 0x10, 0x5C, 0x24, 0x20]); // vmovups xmm11, [rsp+0x20]
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38]); // add rsp, 0x38
        code.push(0xC3); // ret

        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };
        let func: unsafe extern "system" fn(*const f32, *mut f32) =
            unsafe { std::mem::transmute(page) };

        let mut src = [0.0f32; 64];
        for (i, v) in src.iter_mut().enumerate() {
            *v = i as f32 + 0.25;
        }
        let mut out = [0.0f32; 12];
        unsafe { func(src.as_ptr(), out.as_mut_ptr()) };

        assert_eq!(&out[0..12], &src[12..24]);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
