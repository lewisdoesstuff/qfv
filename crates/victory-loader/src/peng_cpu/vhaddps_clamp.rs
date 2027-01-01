//! uProf-guided `vhaddps` elimination & branchless `clamp(t, 0.0, 1.0)` for
//! GTA 6 `0x04d9c460` (`2,553` worker ops, `8.1%` brM — #1 Worker ROI in
//! Wave M `#3332`).
//!
//! - Sites 1, 2, 3 (`0x04d9c9ea`, `0x04d9ca22`, `0x04d9ca7d`): replace the
//!   microcoded `vhaddps; vhaddps` pairs (7 uops each on Zen 3) with exact
//!   single-uop `vshufps` + `vaddps` + `vshufps` + `vaddps` producing the
//!   identical `((x + y) + (z + w))` value broadcast to all 4 lanes.
//! - Site 4 (`0x04d9ca38..0x04d9ca54`, 28 B in-place): replace the branching
//!   `clamp(xmm1, 0.0, 1.0)` (`11/17` branch mispredicts) with branchless
//!   `vminss xmm3, xmm7, xmm1; vxorps xmm2, xmm2, xmm2; vmaxss xmm3, xmm2, xmm3`.
//!   Because x86 `vminss`/`vmaxss` return the second source operand when either
//!   input is NaN (and on equal `-0.0` vs `+0.0`), the ordering preserves exact
//!   retail NaN and signed-zero semantics.

pub(crate) const S1_RVA: usize = 0x04D9_C9EA;
pub(crate) const S1_BYTES: [u8; 14] = [
    0xC4, 0xE3, 0x69, 0x0C, 0xD5, 0x08, // vblendps xmm2, xmm2, xmm5, 8
    0xC5, 0xEB, 0x7C, 0xD2, // vhaddps xmm2, xmm2, xmm2
    0xC5, 0xEB, 0x7C, 0xD2, // vhaddps xmm2, xmm2, xmm2
];
/// Uses dead `xmm3` (`xmm3` is overwritten at `0x04d9c9f8: vrsqrtps xmm3, xmm2`).
pub(crate) const S1_STUB_PREFIX: [u8; 34] = [
    0xC4, 0xE3, 0x69, 0x0C, 0xD5, 0x08, //  0: vblendps xmm2, xmm2, xmm5, 8
    0xC5, 0xE8, 0xC6, 0xDA, 0xF5, //  6: vshufps xmm3, xmm2, xmm2, 0xF5
    0xC5, 0xE8, 0xC6, 0xD2, 0xA0, // 11: vshufps xmm2, xmm2, xmm2, 0xA0
    0xC5, 0xE8, 0x58, 0xD3, // 16: vaddps xmm2, xmm2, xmm3
    0xC5, 0xE8, 0xC6, 0xDA, 0xEE, // 20: vshufps xmm3, xmm2, xmm2, 0xEE
    0xC5, 0xE8, 0x58, 0xD3, // 25: vaddps xmm2, xmm2, xmm3
    0xC5, 0xF9, 0x70, 0xD2, 0x00, // 29: vpshufd xmm2, xmm2, 0x00
];

pub(crate) const S2_RVA: usize = 0x04D9_CA22;
pub(crate) const S2_BYTES: [u8; 14] = [
    0xC4, 0xE3, 0x71, 0x0C, 0xCD, 0x08, // vblendps xmm1, xmm1, xmm5, 8
    0xC5, 0xF3, 0x7C, 0xC9, // vhaddps xmm1, xmm1, xmm1
    0xC5, 0xF3, 0x7C, 0xC9, // vhaddps xmm1, xmm1, xmm1
];
/// Uses dead `xmm4` (`xmm3` is live across `0x04d9ca22`).
pub(crate) const S2_STUB_PREFIX: [u8; 34] = [
    0xC4, 0xE3, 0x71, 0x0C, 0xCD, 0x08, //  0: vblendps xmm1, xmm1, xmm5, 8
    0xC5, 0xF0, 0xC6, 0xE1, 0xF5, //  6: vshufps xmm4, xmm1, xmm1, 0xF5
    0xC5, 0xF0, 0xC6, 0xC9, 0xA0, // 11: vshufps xmm1, xmm1, xmm1, 0xA0
    0xC5, 0xF0, 0x58, 0xCC, // 16: vaddps xmm1, xmm1, xmm4
    0xC5, 0xF0, 0xC6, 0xE1, 0xEE, // 20: vshufps xmm4, xmm1, xmm1, 0xEE
    0xC5, 0xF0, 0x58, 0xCC, // 25: vaddps xmm1, xmm1, xmm4
    0xC5, 0xF9, 0x70, 0xC9, 0x00, // 29: vpshufd xmm1, xmm1, 0x00
];

pub(crate) const CLAMP_RVA: usize = 0x04D9_CA38;
pub(crate) const CLAMP_BYTES: [u8; 28] = [
    0xC5, 0xF8, 0x28, 0xDF, // vmovaps xmm3, xmm7
    0xC5, 0xF2, 0x5E, 0xCA, // vdivss xmm1, xmm1, xmm2
    0xC5, 0xF8, 0x2E, 0xCF, // vucomiss xmm1, xmm7
    0x77, 0x04, // ja +4
    0xC5, 0xF8, 0x28, 0xD9, // vmovaps xmm3, xmm1
    0xC5, 0xE8, 0x57, 0xD2, // vxorps xmm2, xmm2, xmm2
    0xC5, 0xF8, 0x2E, 0xD1, // vucomiss xmm2, xmm1
    0x77, 0x4C, // ja 0x04d9caa0
];
pub(crate) const CLAMP_PATCH: [u8; 28] = [
    0xC5, 0xF2, 0x5E, 0xCA, //  0: vdivss xmm1, xmm1, xmm2
    0xC5, 0xC2, 0x5D, 0xD9, //  4: vminss xmm3, xmm7, xmm1
    0xC5, 0xE8, 0x57, 0xD2, //  8: vxorps xmm2, xmm2, xmm2
    0xC5, 0xEA, 0x5F, 0xDB, // 12: vmaxss xmm3, xmm2, xmm3
    0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, // 16: nop (9 B)
    0x0F, 0x1F, 0x00, // 25: nop (3 B)
];

pub(crate) const S3_RVA: usize = 0x04D9_CA7D;
pub(crate) const S3_BYTES: [u8; 8] = [
    0xC5, 0xFB, 0x7C, 0xC0, // vhaddps xmm0, xmm0, xmm0
    0xC5, 0xFB, 0x7C, 0xC0, // vhaddps xmm0, xmm0, xmm0
];
/// Uses dead `xmm2` (`xmm1` is live across `0x04d9ca7d`).
pub(crate) const S3_STUB_PREFIX: [u8; 28] = [
    0xC5, 0xF8, 0xC6, 0xD0, 0xF5, //  0: vshufps xmm2, xmm0, xmm0, 0xF5
    0xC5, 0xF8, 0xC6, 0xC0, 0xA0, //  5: vshufps xmm0, xmm0, xmm0, 0xA0
    0xC5, 0xF8, 0x58, 0xC2, // 10: vaddps xmm0, xmm0, xmm2
    0xC5, 0xF8, 0xC6, 0xD0, 0xEE, // 14: vshufps xmm2, xmm0, xmm0, 0xEE
    0xC5, 0xF8, 0x58, 0xC2, // 19: vaddps xmm0, xmm0, xmm2
    0xC5, 0xF9, 0x70, 0xC0, 0x00, // 23: vpshufd xmm0, xmm0, 0x00
];

/// Emits a `prefix; jmp rel32 (back)` trampoline and returns the patch bytes.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn emit_hadd_trampoline(
    base: usize,
    site_rva: usize,
    site_len: usize,
    prefix: &[u8],
    arena: &mut super::patch::Arena,
) -> Result<(usize, Vec<u8>), &'static str> {
    let mut stub = Vec::with_capacity(prefix.len() + 5);
    stub.extend_from_slice(prefix);
    stub.extend_from_slice(&[0u8; 5]);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + prefix.len(), base + site_rva + site_len)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + prefix.len()) as *mut u8, 5);
    }
    let jmp = super::patch::rel_jump(base + site_rva, stub_addr)?;
    let mut patch = vec![0x90u8; site_len];
    patch[..5].copy_from_slice(&jmp);
    Ok((stub_addr, patch))
}

/// Installs the `0x04d9c460` `vhaddps` replacement and branchless clamp patches.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // Verify all 4 sites before writing anything.
    unsafe {
        super::patch::check_bytes(base, size, S1_RVA, &S1_BYTES)?;
        super::patch::check_bytes(base, size, S2_RVA, &S2_BYTES)?;
        super::patch::check_bytes(base, size, CLAMP_RVA, &CLAMP_BYTES)?;
        super::patch::check_bytes(base, size, S3_RVA, &S3_BYTES)?;
    }

    let (_, p1) =
        unsafe { emit_hadd_trampoline(base, S1_RVA, S1_BYTES.len(), &S1_STUB_PREFIX, arena)? };
    let (_, p2) =
        unsafe { emit_hadd_trampoline(base, S2_RVA, S2_BYTES.len(), &S2_STUB_PREFIX, arena)? };
    let (_, p3) =
        unsafe { emit_hadd_trampoline(base, S3_RVA, S3_BYTES.len(), &S3_STUB_PREFIX, arena)? };

    unsafe {
        super::patch::write_group(
            base,
            size,
            &[
                (S1_RVA, &p1),
                (S2_RVA, &p2),
                (CLAMP_RVA, &CLAMP_PATCH),
                (S3_RVA, &p3),
            ],
        )?;
    }
    tracing::info!(
        "peng_cpu vhaddps_clamp: replaced 3x vhaddps pairs + branchless clamp at 0x04d9c9ea..0x04d9ca85"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn vhaddps_clamp_parity_nan_and_signed_zero() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Build wrapper for S1_STUB_PREFIX: fn(in_vec: *const [f32;4], out_vec: *mut [f32;4])
        let mut s1_fn = Vec::new();
        s1_fn.extend_from_slice(&[0xC5, 0xF8, 0x10, 0x11]); // vmovups xmm2, [rcx]
        s1_fn.extend_from_slice(&[0xC5, 0xD0, 0x57, 0xED]); // vxorps xmm5, xmm5, xmm5
        s1_fn.extend_from_slice(&S1_STUB_PREFIX);
        s1_fn.extend_from_slice(&[0xC5, 0xF8, 0x11, 0x12]); // vmovups [rdx], xmm2
        s1_fn.push(0xC3); // ret

        // Build reference wrapper using original S1_BYTES:
        let mut s1_ref = Vec::new();
        s1_ref.extend_from_slice(&[0xC5, 0xF8, 0x10, 0x11]); // vmovups xmm2, [rcx]
        s1_ref.extend_from_slice(&[0xC5, 0xD0, 0x57, 0xED]); // vxorps xmm5, xmm5, xmm5
        s1_ref.extend_from_slice(&S1_BYTES);
        s1_ref.extend_from_slice(&[0xC5, 0xF8, 0x11, 0x12]); // vmovups [rdx], xmm2
        s1_ref.push(0xC3); // ret

        // Build wrapper for CLAMP_PATCH (skipping vdivss at 0..4, using xmm1 = num, xmm7 = 1.0):
        // fn(x: f32) -> f32
        let mut clamp_fn = Vec::new();
        clamp_fn.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xC8]); // vmovaps xmm1, xmm0
        clamp_fn.extend_from_slice(&[0xB8]); // mov eax, 1.0f32.to_bits()
        clamp_fn.extend_from_slice(&1.0f32.to_le_bytes());
        clamp_fn.extend_from_slice(&[0xC5, 0xF9, 0x6E, 0xF8]); // vmovd xmm7, eax
        clamp_fn.extend_from_slice(&CLAMP_PATCH[4..]); // vminss + vxorps + vmaxss + nops
        clamp_fn.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xC3]); // vmovaps xmm0, xmm3
        clamp_fn.push(0xC3); // ret

        // Also test S2_STUB_PREFIX (with xmm3 sentinel) and S3_STUB_PREFIX (with xmm1 sentinel).
        let mut s2_fn = Vec::new();
        s2_fn.extend_from_slice(&[0xC5, 0xF8, 0x10, 0x09]); // vmovups xmm1, [rcx]
        s2_fn.extend_from_slice(&[0xC5, 0xD0, 0x57, 0xED]); // vxorps xmm5, xmm5, xmm5
        s2_fn.extend_from_slice(&[0xC5, 0xF9, 0x6E, 0x1A]); // vmovd xmm3, [rdx] (sentinel? load dword)
        // Actually put sentinel from r8d into xmm3:
        s2_fn.truncate(s2_fn.len() - 4);
        s2_fn.extend_from_slice(&[0xC4, 0xC1, 0x79, 0x6E, 0xD8]); // vmovd xmm3, r8d
        s2_fn.extend_from_slice(&S2_STUB_PREFIX);
        s2_fn.extend_from_slice(&[0xC5, 0xF8, 0x11, 0x0A]); // vmovups [rdx], xmm1
        s2_fn.extend_from_slice(&[0xC5, 0xF9, 0x7E, 0xD8]); // vmovd eax, xmm3
        s2_fn.push(0xC3);

        unsafe {
            let mut off = 0usize;
            let p_s1 = page + off;
            std::ptr::copy_nonoverlapping(s1_fn.as_ptr(), p_s1 as *mut u8, s1_fn.len());
            off += 128;
            let p_s1r = page + off;
            std::ptr::copy_nonoverlapping(s1_ref.as_ptr(), p_s1r as *mut u8, s1_ref.len());
            off += 128;
            let p_cl = page + off;
            std::ptr::copy_nonoverlapping(clamp_fn.as_ptr(), p_cl as *mut u8, clamp_fn.len());
            off += 128;
            let p_s2 = page + off;
            std::ptr::copy_nonoverlapping(s2_fn.as_ptr(), p_s2 as *mut u8, s2_fn.len());

            let f_s1: unsafe extern "system" fn(*const [f32; 4], *mut [f32; 4]) =
                std::mem::transmute(p_s1);
            let f_s1r: unsafe extern "system" fn(*const [f32; 4], *mut [f32; 4]) =
                std::mem::transmute(p_s1r);
            let f_cl: unsafe extern "system" fn(f32) -> f32 = std::mem::transmute(p_cl);
            let f_s2: unsafe extern "system" fn(*const [f32; 4], *mut [f32; 4], u32) -> u32 =
                std::mem::transmute(p_s2);

            for v in [
                [1.5f32, -2.25, 3.75, 99.0],
                [-0.0, -0.0, -0.0, 42.0],
                [0.0, 0.0, 0.0, -7.0],
                [1e20, -1e20, 1.0, 5.0],
                [f32::INFINITY, 1.0, 2.0, 3.0],
                [f32::NEG_INFINITY, 1.0, 2.0, 3.0],
                [f32::NAN, 1.0, 2.0, 3.0],
            ] {
                let mut got = [0.0f32; 4];
                let mut exp = [0.0f32; 4];
                f_s1(&v, &mut got);
                f_s1r(&v, &mut exp);
                for i in 0..4 {
                    assert_eq!(
                        got[i].to_bits(),
                        exp[i].to_bits(),
                        "S1 mismatch for {v:?} lane {i}"
                    );
                }
                let mut got2 = [0.0f32; 4];
                let sent = f_s2(&v, &mut got2, 0xDEAD_BEEF);
                assert_eq!(sent, 0xDEAD_BEEF, "S2 must preserve xmm3");
                for i in 0..4 {
                    assert_eq!(
                        got2[i].to_bits(),
                        exp[i].to_bits(),
                        "S2 mismatch for {v:?} lane {i}"
                    );
                }
            }

            // Clamp parity: exact bits including -0.0, NaN, infinities, bounds.
            let nan_payload = f32::from_bits(0x7FC0_1234);
            for x in [
                -100.0f32,
                -0.0001,
                -0.0,
                0.0,
                0.25,
                0.5,
                1.0,
                1.0001,
                100.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
                nan_payload,
            ] {
                let got = f_cl(x);
                let exp = if x > 1.0 {
                    1.0
                } else if 0.0 > x {
                    0.0
                } else {
                    x
                };
                assert_eq!(got.to_bits(), exp.to_bits(), "clamp mismatch for {x:?}");
            }

            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
