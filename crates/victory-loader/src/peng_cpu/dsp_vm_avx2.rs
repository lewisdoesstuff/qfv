//! uProf-guided in-place 256-bit AVX2 upgrade for the three hottest
//! `0x400`-byte (256-float) audio DSP VM loops inside GTA 6 `0x00040ec0`
//! (Priority 3, `211` ops combined in IBS #3265):
//!
//! - `0x00044038..0x00044053` (`vmulps`, `104` ops — #1 hottest PC in `0x00040ec0`)
//! - `0x00044d3d..0x00044d58` (`vaddps`, `89` ops — #2 hottest PC in `0x00040ec0`)
//! - `0x000445bc..0x000445d7` (`vsubps`, `18` ops)
//!
//! Every loop is exactly 27 bytes, processes 256 `f32` values (`0x400` bytes,
//! an exact multiple of 32), has zero internal branch targets into its body
//! other than its own loop header, and lives inside a 100% VEX-encoded
//! function (0 legacy SSE instructions). Upgrading `vmovaps xmm0 / v{op}ps xmm0
//! / vmovaps xmm0 / add rdx, 0x10` (64 iters) to `vmovups ymm0 / v{op}ps ymm0
//! / vmovups ymm0 / add rdx, 0x20` (32 iters) is 100% bit-exact, same-size
//! (27 B in-place, zero trampoline), and halves loop iterations.
//! `vmovups` is used rather than `vmovaps` so 16-byte-aligned buffers never fault.

pub(crate) const MUL_RVA: usize = 0x0004_4038;
pub(crate) const MUL_ORIGINAL: [u8; 27] = [
    0xC5, 0xF8, 0x28, 0x04, 0x10, // vmovaps xmm0, [rax + rdx]
    0xC5, 0xF8, 0x59, 0x04, 0x11, // vmulps  xmm0, xmm0, [rcx + rdx]
    0xC5, 0xF8, 0x29, 0x04, 0x10, // vmovaps [rax + rdx], xmm0
    0x48, 0x83, 0xC2, 0x10, // add     rdx, 0x10
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];
pub(crate) const MUL_REPLACEMENT: [u8; 27] = [
    0xC5, 0xFC, 0x10, 0x04, 0x10, // vmovups ymm0, [rax + rdx]
    0xC5, 0xFC, 0x59, 0x04, 0x11, // vmulps  ymm0, ymm0, [rcx + rdx]
    0xC5, 0xFC, 0x11, 0x04, 0x10, // vmovups [rax + rdx], ymm0
    0x48, 0x83, 0xC2, 0x20, // add     rdx, 0x20
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];

pub(crate) const ADD_RVA: usize = 0x0004_4D3D;
pub(crate) const ADD_ORIGINAL: [u8; 27] = [
    0xC5, 0xF8, 0x28, 0x04, 0x10, // vmovaps xmm0, [rax + rdx]
    0xC5, 0xF8, 0x58, 0x04, 0x11, // vaddps  xmm0, xmm0, [rcx + rdx]
    0xC5, 0xF8, 0x29, 0x04, 0x10, // vmovaps [rax + rdx], xmm0
    0x48, 0x83, 0xC2, 0x10, // add     rdx, 0x10
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];
pub(crate) const ADD_REPLACEMENT: [u8; 27] = [
    0xC5, 0xFC, 0x10, 0x04, 0x10, // vmovups ymm0, [rax + rdx]
    0xC5, 0xFC, 0x58, 0x04, 0x11, // vaddps  ymm0, ymm0, [rcx + rdx]
    0xC5, 0xFC, 0x11, 0x04, 0x10, // vmovups [rax + rdx], ymm0
    0x48, 0x83, 0xC2, 0x20, // add     rdx, 0x20
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];

pub(crate) const SUB_RVA: usize = 0x0004_45BC;
pub(crate) const SUB_ORIGINAL: [u8; 27] = [
    0xC5, 0xF8, 0x28, 0x04, 0x10, // vmovaps xmm0, [rax + rdx]
    0xC5, 0xF8, 0x5C, 0x04, 0x11, // vsubps  xmm0, xmm0, [rcx + rdx]
    0xC5, 0xF8, 0x29, 0x04, 0x10, // vmovaps [rax + rdx], xmm0
    0x48, 0x83, 0xC2, 0x10, // add     rdx, 0x10
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];
pub(crate) const SUB_REPLACEMENT: [u8; 27] = [
    0xC5, 0xFC, 0x10, 0x04, 0x10, // vmovups ymm0, [rax + rdx]
    0xC5, 0xFC, 0x5C, 0x04, 0x11, // vsubps  ymm0, ymm0, [rcx + rdx]
    0xC5, 0xFC, 0x11, 0x04, 0x10, // vmovups [rax + rdx], ymm0
    0x48, 0x83, 0xC2, 0x20, // add     rdx, 0x20
    0x81, 0xFA, 0x00, 0x04, 0x00, 0x00, // cmp     edx, 0x400
    0x75, 0xE5, // jne     -27
];

/// Verifies local-site bytes for all three audio DSP VM loops and patches them
/// in-place to 256-bit AVX2.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, size: usize) -> Result<(), &'static str> {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return Err("AVX2 not available");
    }
    // SAFETY: caller's promise; verify all three before modifying any.
    unsafe {
        super::patch::check_bytes(base, size, MUL_RVA, &MUL_ORIGINAL)?;
        super::patch::check_bytes(base, size, ADD_RVA, &ADD_ORIGINAL)?;
        super::patch::check_bytes(base, size, SUB_RVA, &SUB_ORIGINAL)?;
        super::patch::write_in_place(base, size, MUL_RVA, &MUL_ORIGINAL, &MUL_REPLACEMENT)?;
        super::patch::write_in_place(base, size, ADD_RVA, &ADD_ORIGINAL, &ADD_REPLACEMENT)?;
        super::patch::write_in_place(base, size, SUB_RVA, &SUB_ORIGINAL, &SUB_REPLACEMENT)?;
    }
    tracing::info!(
        "peng_cpu dsp_vm_avx2: upgraded 3 audio DSP VM loops (mul/add/sub) at 0x00044038/0x00044d3d/0x000445bc to 256-bit AVX2"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };

    unsafe fn run_loop(body: &[u8; 27], dst: *mut f32, src: *const f32) {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Win64 ABI: rcx = dst, rdx = src -> put dst in rax, src in rcx, zero rdx, run loop, vzeroupper, ret.
        let mut code = Vec::with_capacity(64);
        code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        code.extend_from_slice(&[0x48, 0x89, 0xD1]); // mov rcx, rdx
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        code.extend_from_slice(body);
        code.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]); // vzeroupper; ret

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let f: unsafe extern "system" fn(*mut f32, *const f32) = std::mem::transmute(page);
            f(dst, src);
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    fn test_data() -> (Vec<f32>, Vec<f32>) {
        // 256 floats with edge values (0, -0, subnormal, Inf, -Inf, NaN, normal positives/negatives).
        let mut a = vec![0.0f32; 256];
        let mut b = vec![0.0f32; 256];
        for i in 0..256 {
            a[i] = ((i as f32) - 127.5) * 0.25;
            b[i] = ((i as f32) * 0.125) - 16.0;
        }
        a[0] = 0.0;
        b[0] = -0.0;
        a[1] = -0.0;
        b[1] = 0.0;
        a[2] = f32::INFINITY;
        b[2] = 0.0;
        a[3] = f32::NEG_INFINITY;
        b[3] = f32::INFINITY;
        a[4] = f32::from_bits(0x7FC0_1234); // quiet NaN payload
        b[4] = 2.0;
        a[5] = f32::from_bits(0x0000_0001); // min subnormal
        b[5] = 0.5;
        a[15] = 1.0e38;
        b[15] = 1.0e38;
        a[255] = -123.456;
        b[255] = 78.901;
        (a, b)
    }

    #[test]
    fn dsp_vm_avx2_mul_add_sub_are_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cases = [
            ("mul", &MUL_ORIGINAL, &MUL_REPLACEMENT),
            ("add", &ADD_ORIGINAL, &ADD_REPLACEMENT),
            ("sub", &SUB_ORIGINAL, &SUB_REPLACEMENT),
        ];
        // Test both 32-byte aligned and 16-byte-only aligned offsets.
        for align_shift in [0usize, 4usize] {
            for (name, orig, repl) in cases {
                let (a_init, b_init) = test_data();
                let mut a_ref = vec![0.0f32; 256 + align_shift];
                let mut a_got = vec![0.0f32; 256 + align_shift];
                let mut b_buf = vec![0.0f32; 256 + align_shift];
                a_ref[align_shift..].copy_from_slice(&a_init);
                a_got[align_shift..].copy_from_slice(&a_init);
                b_buf[align_shift..].copy_from_slice(&b_init);

                unsafe {
                    run_loop(
                        orig,
                        a_ref.as_mut_ptr().add(align_shift),
                        b_buf.as_ptr().add(align_shift),
                    );
                    run_loop(
                        repl,
                        a_got.as_mut_ptr().add(align_shift),
                        b_buf.as_ptr().add(align_shift),
                    );
                }

                for i in 0..256 {
                    assert_eq!(
                        a_got[align_shift + i].to_bits(),
                        a_ref[align_shift + i].to_bits(),
                        "{name} mismatch at i={i} (align_shift={align_shift})"
                    );
                }

                // Also test aliasing (dst == src).
                let mut self_ref = a_init.clone();
                let mut self_got = a_init.clone();
                unsafe {
                    run_loop(orig, self_ref.as_mut_ptr(), self_ref.as_ptr());
                    run_loop(repl, self_got.as_mut_ptr(), self_got.as_ptr());
                }
                for i in 0..256 {
                    assert_eq!(
                        self_got[i].to_bits(),
                        self_ref[i].to_bits(),
                        "{name} alias mismatch at i={i}"
                    );
                }
            }
        }
    }
}
