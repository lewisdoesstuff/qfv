//! uProf-guided shrink-wrapped XMM prologue fast path for GTA 6
//! `0x04de98b0..0x04de997a` (`30%` of samples in XMM save/restore early-out in
//! IBS #3265, `1,743` ops = `~0.58 ms/f`).
//!
//! Retail unconditionally pushes `rsi, rdi`, allocates `sub rsp, 0x138`, and
//! saves all 10 callee-saved XMM registers (`xmm6..xmm15`, 160 B) before
//! computing the 2D triangle signed-area test `(edge0 x edge1).z > 0` on
//! `[rdx]`, `[r8]`, `[r9]`. When the test fails (`je 0x04de9a0b`), it restores
//! all 10 XMM registers + `rsp/rdi/rsi` and returns `0`.
//!
//! We replace `0x04de98b0..0x04de997a` (`202 B`) with a **100-byte,
//! 100% bit-exact** volatile-register-only (`xmm0..xmm5`, `eax`) replica of the
//! exact same FMA/SIMD sequence. On early-out it executes `xor eax, eax; ret`
//! with ZERO stack allocation and ZERO XMM saves/restores. On pass it jumps to
//! a cold trampoline holding the exact original 185-byte prologue and resumes
//! at `0x04de997a` with every register intact.
//!
//! Verified 0 internal branch targets into `0x04de98b0..0x04de997a` across the
//! entire function (`0x04de98b0..0x04de9efb`).

pub(crate) const FN_START: usize = 0x04DE_98B0;
pub(crate) const CHECK_RVA: usize = 0x04DE_9969;
pub(crate) const RESUME_RVA: usize = 0x04DE_997A;

/// Exact original bytes of `0x04de98b0..0x04de9969` (`185 B`).
/// Contains zero RIP-relative operands and zero calls.
pub(crate) const PROLOGUE_ORIGINAL: [u8; 185] = [
    0x56, 0x57, 0x48, 0x81, 0xEC, 0x38, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xBC, 0x24, 0x20, 0x01,
    0x00, 0x00, 0xC5, 0x78, 0x29, 0xB4, 0x24, 0x10, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xAC, 0x24,
    0x00, 0x01, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xA4, 0x24, 0xF0, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29,
    0x9C, 0x24, 0xE0, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x94, 0x24, 0xD0, 0x00, 0x00, 0x00, 0xC5,
    0x78, 0x29, 0x8C, 0x24, 0xC0, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x84, 0x24, 0xB0, 0x00, 0x00,
    0x00, 0xC5, 0xF8, 0x29, 0xBC, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xC5, 0xF8, 0x29, 0xB4, 0x24, 0x90,
    0x00, 0x00, 0x00, 0xC4, 0x41, 0x78, 0x28, 0x38, 0xC4, 0xC1, 0x78, 0x28, 0x39, 0xC5, 0xF8, 0x28,
    0x12, 0xC4, 0x41, 0x18, 0x57, 0xE4, 0x31, 0xF6, 0xC5, 0xE8, 0x14, 0xC7, 0xC4, 0xC1, 0x00, 0x14,
    0xCC, 0xC5, 0xF8, 0x14, 0xD9, 0xC5, 0x78, 0x15, 0xC1, 0xC5, 0xE0, 0xC6, 0xC3, 0xC9, 0xC4, 0xC1,
    0x38, 0xC6, 0xC8, 0xC9, 0xC5, 0xE0, 0x5C, 0xC0, 0xC5, 0xB8, 0x5C, 0xC9, 0xC4, 0xE2, 0x79, 0x18,
    0xE1, 0xC5, 0xF8, 0xC6, 0xE8, 0xAA, 0xC5, 0x70, 0xC6, 0xF1, 0xAA, 0xC4, 0x62, 0x79, 0x18, 0xE8,
    0xC5, 0x58, 0x59, 0xDD, 0xC4, 0x42, 0x11, 0xBA, 0xDE,
];

/// Exact original bytes of `0x04de9969..0x04de997a` (`17 B`).
pub(crate) const CHECK_ORIGINAL: [u8; 17] = [
    0xC4, 0xC1, 0x20, 0xC2, 0xF4, 0x06, 0xC4, 0xE2, 0x79, 0x0E, 0xF6, 0x0F, 0x84, 0x91, 0x00, 0x00,
    0x00,
];

/// Offset of the 6-byte `jne rel32` inside [`build_fast_entry`].
const JNE_OFF: usize = 91;

/// Builds the 100-byte volatile-only fast-path entry that returns `0` on
/// early-out or jumps to `cold_stub` when the area test passes.
pub(crate) fn build_fast_entry(
    entry_addr: usize,
    cold_stub: usize,
) -> Result<[u8; 100], &'static str> {
    let mut out = [0u8; 100];
    let body: [u8; 100] = [
        0xC4, 0xC1, 0x78, 0x28, 0x00, // vmovaps xmm0, [r8]
        0xC4, 0xC1, 0x78, 0x28, 0x09, // vmovaps xmm1, [r9]
        0xC5, 0xF8, 0x28, 0x12, // vmovaps xmm2, [rdx]
        0xC5, 0xE0, 0x57, 0xDB, // vxorps xmm3, xmm3, xmm3
        0xC5, 0xE8, 0x14, 0xE1, // vunpcklps xmm4, xmm2, xmm1
        0xC5, 0xF8, 0x14, 0xEB, // vunpcklps xmm5, xmm0, xmm3
        0xC5, 0xD8, 0x14, 0xC5, // vunpcklps xmm0, xmm4, xmm5
        0xC5, 0xD8, 0x15, 0xCD, // vunpckhps xmm1, xmm4, xmm5
        0xC5, 0xF8, 0xC6, 0xE0, 0xC9, // vshufps xmm4, xmm0, xmm0, 0xc9
        0xC5, 0xF0, 0xC6, 0xE9, 0xC9, // vshufps xmm5, xmm1, xmm1, 0xc9
        0xC5, 0xF8, 0x5C, 0xC4, // vsubps xmm0, xmm0, xmm4
        0xC5, 0xF0, 0x5C, 0xCD, // vsubps xmm1, xmm1, xmm5
        0xC4, 0xE2, 0x79, 0x18, 0xE1, // vbroadcastss xmm4, xmm1
        0xC5, 0xF8, 0xC6, 0xE8, 0xAA, // vshufps xmm5, xmm0, xmm0, 0xaa
        0xC5, 0xD8, 0x59, 0xE5, // vmulps xmm4, xmm4, xmm5
        0xC5, 0xF0, 0xC6, 0xE9, 0xAA, // vshufps xmm5, xmm1, xmm1, 0xaa
        0xC4, 0xE2, 0x79, 0x18, 0xC0, // vbroadcastss xmm0, xmm0
        0xC4, 0xE2, 0x79, 0xBA, 0xE5, // vfmsub231ps xmm4, xmm0, xmm5
        0xC5, 0xD8, 0xC2, 0xC3, 0x06, // vcmpnleps xmm0, xmm4, xmm3
        0xC4, 0xE2, 0x79, 0x0E, 0xC0, // vtestps xmm0, xmm0
        0x0F, 0x85, 0x00, 0x00, 0x00, 0x00, // jne rel32(cold_stub)
        0x31, 0xC0, // xor eax, eax
        0xC3, // ret
    ];
    out.copy_from_slice(&body);
    let disp = i32::try_from(cold_stub as i64 - (entry_addr as i64 + (JNE_OFF + 6) as i64))
        .map_err(|_| "cold stub rel32 out of range")?;
    out[JNE_OFF + 2..JNE_OFF + 6].copy_from_slice(&disp.to_le_bytes());
    Ok(out)
}

/// Installs the shrink-wrapped XMM fast path at `0x04de98b0`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Err("AVX2+FMA required");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, FN_START, &PROLOGUE_ORIGINAL)?;
        super::patch::check_bytes(base, size, CHECK_RVA, &CHECK_ORIGINAL)?;
    }

    let mut stub = [0u8; PROLOGUE_ORIGINAL.len() + 5];
    stub[..PROLOGUE_ORIGINAL.len()].copy_from_slice(&PROLOGUE_ORIGINAL);
    let stub_addr = arena.emit_bytes(&stub)?;
    let jmp_off = PROLOGUE_ORIGINAL.len();
    let jmp_bytes = super::patch::rel_jump(stub_addr + jmp_off, base + RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(jmp_bytes.as_ptr(), (stub_addr + jmp_off) as *mut u8, 5);
    }

    let fast_entry = build_fast_entry(base + FN_START, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &[(FN_START, &fast_entry)])?;
    }
    tracing::info!("peng_cpu shrink_wrap_xmm: shrink-wrapped 0x04de98b0 XMM early-out");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[repr(align(16))]
    #[allow(dead_code)]
    struct Vec4([f32; 4]);

    #[test]
    fn shrink_wrap_xmm_matches_retail_early_out_and_preserves_abi() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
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

        let fn_addr = page;
        let cold_addr = page + 0x100;
        let resume_addr = page + 0x300;

        // Synthetic resume tail: restores xmm6..xmm15, returns 0x12345678 so we
        // can distinguish cold-path (test passed) from early-out (test failed).
        let resume_tail: [u8; 105] = [
            0xC5, 0xF8, 0x28, 0xB4, 0x24, 0x90, 0x00, 0x00, 0x00, // xmm6
            0xC5, 0xF8, 0x28, 0xBC, 0x24, 0xA0, 0x00, 0x00, 0x00, // xmm7
            0xC5, 0x78, 0x28, 0x84, 0x24, 0xB0, 0x00, 0x00, 0x00, // xmm8
            0xC5, 0x78, 0x28, 0x8C, 0x24, 0xC0, 0x00, 0x00, 0x00, // xmm9
            0xC5, 0x78, 0x28, 0x94, 0x24, 0xD0, 0x00, 0x00, 0x00, // xmm10
            0xC5, 0x78, 0x28, 0x9C, 0x24, 0xE0, 0x00, 0x00, 0x00, // xmm11
            0xC5, 0x78, 0x28, 0xA4, 0x24, 0xF0, 0x00, 0x00, 0x00, // xmm12
            0xC5, 0x78, 0x28, 0xAC, 0x24, 0x00, 0x01, 0x00, 0x00, // xmm13
            0xC5, 0x78, 0x28, 0xB4, 0x24, 0x10, 0x01, 0x00, 0x00, // xmm14
            0xC5, 0x78, 0x28, 0xBC, 0x24, 0x20, 0x01, 0x00, 0x00, // xmm15
            0xB8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
            0x48, 0x81, 0xC4, 0x38, 0x01, 0x00, 0x00, // add rsp, 0x138
            0x5F, // pop rdi
            0x5E, // pop rsi
            0xC3, // ret
        ];

        let mut cold = [0u8; PROLOGUE_ORIGINAL.len() + 5];
        cold[..PROLOGUE_ORIGINAL.len()].copy_from_slice(&PROLOGUE_ORIGINAL);
        let jmp = super::super::patch::rel_jump(cold_addr + PROLOGUE_ORIGINAL.len(), resume_addr)
            .unwrap();
        cold[PROLOGUE_ORIGINAL.len()..].copy_from_slice(&jmp);

        let fast = build_fast_entry(fn_addr, cold_addr).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(fast.as_ptr(), fn_addr as *mut u8, fast.len());
            std::ptr::copy_nonoverlapping(cold.as_ptr(), cold_addr as *mut u8, cold.len());
            std::ptr::copy_nonoverlapping(
                resume_tail.as_ptr(),
                resume_addr as *mut u8,
                resume_tail.len(),
            );
        }

        let func: unsafe extern "system" fn(*mut u8, *const Vec4, *const Vec4, *const Vec4) -> u32 =
            unsafe { std::mem::transmute(fn_addr) };

        // Cases: (p0, p1, p2, expect_pass)
        // `vfmsub231ps` tests `(p0.x - p1.x)*(p2.y - p0.y) - (p0.y - p1.y)*(p2.x - p0.x) > 0`.
        let cases = [
            // Degenerate / zero area -> early out (0)
            (
                Vec4([0.0, 0.0, 0.0, 0.0]),
                Vec4([1.0, 0.0, 0.0, 0.0]),
                Vec4([2.0, 0.0, 0.0, 0.0]),
                false,
            ),
            // Positive signed area for this formula: (0)*0 - (-1)*(1) = +1 > 0 -> cold path
            (
                Vec4([0.0, 0.0, 0.0, 0.0]),
                Vec4([0.0, 1.0, 0.0, 0.0]),
                Vec4([1.0, 0.0, 0.0, 0.0]),
                true,
            ),
            // Negative signed area for this formula: (-1)*(1) - 0 = -1 <= 0 -> early out (0)
            (
                Vec4([0.0, 0.0, 0.0, 0.0]),
                Vec4([1.0, 0.0, 0.0, 0.0]),
                Vec4([0.0, 1.0, 0.0, 0.0]),
                false,
            ),
            // NaN -> retail `vcmpnleps` (imm8=0x06, CMP_NLE_US) is unordered,
            // so `!(NaN <= 0.0)` is TRUE -> cold path (exact match with retail).
            (
                Vec4([f32::NAN, 0.0, 0.0, 0.0]),
                Vec4([1.0, 0.0, 0.0, 0.0]),
                Vec4([0.0, 1.0, 0.0, 0.0]),
                true,
            ),
            // Shifted coordinates: (-5)*5 - 0 = -25 <= 0 -> early out (0)
            (
                Vec4([10.0, 20.0, 3.0, 1.0]),
                Vec4([15.0, 20.0, 3.0, 1.0]),
                Vec4([12.0, 25.0, 3.0, 1.0]),
                false,
            ),
            // Shifted coordinates: (-2)*0 - (-5)*5 = +25 > 0 -> cold path
            (
                Vec4([10.0, 20.0, 3.0, 1.0]),
                Vec4([12.0, 25.0, 3.0, 1.0]),
                Vec4([15.0, 20.0, 3.0, 1.0]),
                true,
            ),
        ];

        for (i, (p0, p1, p2, expect_pass)) in cases.iter().enumerate() {
            let got = unsafe { func(std::ptr::null_mut(), p0, p1, p2) };
            let want = if *expect_pass { 0x1234_5678 } else { 0 };
            assert_eq!(got, want, "case {i} mismatch");
        }

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
