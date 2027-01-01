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

/// Verifies local-site bytes and writes the in-place bone-eval patch.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, RELOAD_RVA, &RELOAD_ORIGINAL)?;
        super::patch::write_in_place(base, size, PATCH_RVA, &PATCH_ORIGINAL, &PATCH_REPLACEMENT)?;
    }
    tracing::info!(
        "peng_cpu bone_prefetch: killed ymm->stack->xmm stall at 0x04e33532 (0x04e3354a preserved)"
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
