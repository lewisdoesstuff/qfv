//! uProf-guided de-cross-lane inner-loop replacement for GTA 6
//! `0x04dcd7d0..0x04dcdfbf` (audio SIMD IIR hot loop `0x04dcdf00..0x04dcdf54`,
//! `3,627` ops / `0.34%` proc in IBS #3255, `L1M=0.3%, L2M=0.0%, T2R=157.4`).
//!
//! The retail 64-iteration loop executes 3× `vpermpd ymm, 0x50` and 1×
//! `vextractf128` directly on its loop-carried dependency chain (~6–9 cycles
//! of Zen 3 cross-lane shuffle latency per iteration with zero cache misses).
//!
//! This trampoline splits the four constant 256-bit coefficient registers into
//! independent 128-bit `xmm` low/high halves once before the loop, runs the
//! 64-iteration recurrence purely in-lane with 1-cycle `vpermilps` broadcasts
//! (zero `vpermpd` and zero `vextractf128` inside the loop!), reconstructs the
//! live-out `ymm2`/`ymm3` once on exit, and jumps back to `0x04dcdf54`.

/// Full function range verified via BLAKE3 before patching.
pub(crate) const FN_START: usize = 0x04DC_D7D0;
pub(crate) const FN_END: usize = 0x04DC_DFBF;
pub(crate) const FN_BLAKE3: &str =
    "5fb61ca9908acb931943628320002ff74b28bce180585d8e706d59272f053385";

/// Inner loop start and resume RVA (`0x04dcdf00..0x04dcdf54`, 84 bytes).
pub(crate) const LOOP_RVA: usize = 0x04DC_DF00;
pub(crate) const RESUME_RVA: usize = 0x04DC_DF54;
pub(crate) const LOOP_BLAKE3: &str =
    "f3d8e5f03b608a7e1b0c3221928b5331adf0aa075f16c743492cb0c72dd5f0ae";
pub(crate) const LOOP_ENTRY: [u8; 5] = [0xC5, 0xE4, 0x59, 0xCE, 0xC4];

/// 213-byte capstone-verified pure-128-bit in-lane FMA loop stub (followed by
/// a 5-byte `jmp rel32` to `RESUME_RVA`).
///
/// Register usage:
/// - `rsi`, `rbx` (loop counter exits at `0x400`, identical to retail)
/// - `xmm6..xmm12` are saved/restored by retail prologue/epilogue (`0x04dcdf64`)
/// - `xmm13..xmm15` are Win64 non-volatile and NOT saved by `0x04dcd7d0`, so
///   the stub saves/restores them on the stack around the loop
/// - Reconstructs live-out `ymm2` and `ymm3` before jumping to `0x04dcdf54`
pub(crate) const STUB_PREFIX: [u8; 213] = [
    // Preserve Win64 callee-saved xmm13..xmm15 (not saved by 0x04dcd7d0).
    0x48, 0x83, 0xEC, 0x30, // sub rsp, 0x30
    0xC5, 0x78, 0x11, 0x2C, 0x24, // vmovups [rsp], xmm13
    0xC5, 0x78, 0x11, 0x74, 0x24, 0x10, // vmovups [rsp + 0x10], xmm14
    0xC5, 0x78, 0x11, 0x7C, 0x24, 0x20, // vmovups [rsp + 0x20], xmm15
    // Split 256-bit constant matrices into independent 128-bit xmm halves once.
    0xC4, 0xE1, 0x78, 0x28, 0xF8, //   0: vmovaps xmm7, xmm0           (M0_lo)
    0xC4, 0xC3, 0x7D, 0x19, 0xC0, 0x01, //   5: vextractf128 xmm8, ymm0, 1   (M0_hi)
    0xC4, 0x61, 0x78, 0x28, 0xCE, //  11: vmovaps xmm9, xmm6           (M1_lo)
    0xC4, 0xC3, 0x7D, 0x19, 0xF2, 0x01, //  16: vextractf128 xmm10, ymm6, 1  (M1_hi)
    0xC4, 0x61, 0x78, 0x28, 0xDC, //  22: vmovaps xmm11, xmm4          (M2_lo)
    0xC4, 0xC3, 0x7D, 0x19, 0xE4, 0x01, //  27: vextractf128 xmm12, ymm4, 1  (M2_hi)
    0xC4, 0x61, 0x78, 0x28, 0xED, //  33: vmovaps xmm13, xmm5          (M3_lo)
    0xC4, 0xC3, 0x7D, 0x19, 0xEE, 0x01, //  38: vextractf128 xmm14, ymm5, 1  (M3_hi)
    0xC4, 0xC3, 0x7D, 0x19, 0xD7, 0x01, //  44: vextractf128 xmm15, ymm2, 1  (y_prev2)
    0xC4, 0xE3, 0x7D, 0x19, 0xDC, 0x01, //  50: vextractf128 xmm4, ymm3, 1   (x_prev2)
    // .loop (offset 56): pure in-lane 128-bit FMA, ZERO cross-lane ops!
    0xC4, 0xE1, 0x30, 0x59, 0xC3, //  56: vmulps xmm0, xmm9, xmm3
    0xC4, 0xE1, 0x28, 0x59, 0xCC, //  61: vmulps xmm1, xmm10, xmm4
    0xC5, 0xF8, 0x28, 0x2C, 0x1E, //  66: vmovaps xmm5, [rsi + rbx]
    0xC4, 0xE2, 0x41, 0xB8, 0xC2, //  71: vfmadd231ps xmm0, xmm7, xmm2
    0xC4, 0xC2, 0x39, 0xB8, 0xCF, //  76: vfmadd231ps xmm1, xmm8, xmm15
    0xC4, 0xE3, 0x79, 0x04, 0xDD, 0xFF, //  81: vpermilps xmm3, xmm5, 0xff
    0xC4, 0xE3, 0x79, 0x04, 0xE5, 0xAA, //  87: vpermilps xmm4, xmm5, 0xaa
    0xC4, 0xE2, 0x21, 0xB8, 0xC3, //  93: vfmadd231ps xmm0, xmm11, xmm3
    0xC4, 0xE2, 0x19, 0xB8, 0xCC, //  98: vfmadd231ps xmm1, xmm12, xmm4
    0xC4, 0xE3, 0x79, 0x04, 0xF5, 0x00, // 103: vpermilps xmm6, xmm5, 0x00
    0xC4, 0xE3, 0x79, 0x04, 0xED, 0x55, // 109: vpermilps xmm5, xmm5, 0x55
    0xC4, 0xE2, 0x11, 0xB8, 0xC5, // 115: vfmadd231ps xmm0, xmm13, xmm5
    0xC4, 0xE2, 0x09, 0xB8, 0xCE, // 120: vfmadd231ps xmm1, xmm14, xmm6
    0xC4, 0xE1, 0x78, 0x58, 0xC1, // 125: vaddps xmm0, xmm0, xmm1
    0xC5, 0xF8, 0x29, 0x04, 0x1E, // 130: vmovaps [rsi + rbx], xmm0
    0xC4, 0xE3, 0x79, 0x04, 0xD0, 0xFF, // 135: vpermilps xmm2, xmm0, 0xff
    0xC4, 0x63, 0x79, 0x04, 0xF8, 0xAA, // 141: vpermilps xmm15, xmm0, 0xaa
    0x48, 0x83, 0xC3, 0x10, // 147: add rbx, 0x10
    0x81, 0xFB, 0x00, 0x04, 0x00, 0x00, // 151: cmp ebx, 0x400
    0x75, 0x99, // 157: jne .loop (56)
    // Reconstruct live-out ymm2 = [y_prev3 | y_prev2], ymm3 = [x_prev3 | x_prev2].
    0xC4, 0xC3, 0x6D, 0x18, 0xD7, 0x01, // 159: vinsertf128 ymm2, ymm2, xmm15, 1
    0xC4, 0xE3, 0x65, 0x18, 0xDC, 0x01, // 165: vinsertf128 ymm3, ymm3, xmm4, 1
    // Restore Win64 callee-saved xmm13..xmm15.
    0xC5, 0x78, 0x10, 0x2C, 0x24, // vmovups xmm13, [rsp]
    0xC5, 0x78, 0x10, 0x74, 0x24, 0x10, // vmovups xmm14, [rsp + 0x10]
    0xC5, 0x78, 0x10, 0x7C, 0x24, 0x20, // vmovups xmm15, [rsp + 0x20]
    0x48, 0x83, 0xC4, 0x30, // add rsp, 0x30
];

/// Verifies retail `1.0.2.1` BLAKE3 digests of both `0x04dcd7d0` and the inner
/// loop `0x04dcdf00..0x04dcdf54`, emits the in-lane trampoline into `arena`,
/// and redirects `0x04dcdf00` to it.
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
        return Err("AVX2+FMA not available");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_blake3(base, size, FN_START, FN_END, FN_BLAKE3)?;
        super::patch::check_blake3(base, size, LOOP_RVA, RESUME_RVA, LOOP_BLAKE3)?;
    }

    let mut stub = [0u8; STUB_PREFIX.len() + 5];
    stub[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + STUB_PREFIX.len(), base + RESUME_RVA)?;
    // SAFETY: `arena` is still writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + STUB_PREFIX.len()) as *mut u8, 5);
    }

    let entry_jmp = super::patch::rel_jump(base + LOOP_RVA, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, LOOP_RVA, &LOOP_ENTRY, &entry_jmp)?;
    }
    tracing::info!("peng_cpu audio_iir: replaced 0x04dcdf00 loop with in-lane 128-bit FMA");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::STUB_PREFIX;
    use std::arch::asm;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[repr(C, align(32))]
    struct AlignedBuf([f32; 256]);

    #[repr(C, align(32))]
    struct Mat([f32; 8]);

    #[test]
    fn audio_iir_stub_bit_exact_with_scalar_ref() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        // Build an executable page containing STUB_PREFIX + vzeroupper + ret
        // wrapped in a small prologue that saves xmm6..xmm15 and loads inputs.
        let mut code = Vec::with_capacity(STUB_PREFIX.len() + 16);
        code.extend_from_slice(&STUB_PREFIX);
        code.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]); // vzeroupper; ret

        // SAFETY: allocating our own executable test page and sealing RX.
        let stub_ptr = unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            ) as *mut u8;
            assert!(!p.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            let mut old = 0u32;
            assert_ne!(
                VirtualProtect(p.cast(), 4096, PAGE_EXECUTE_READ, &mut old),
                0
            );
            FlushInstructionCache(GetCurrentProcess(), p.cast(), code.len());
            p
        };

        let m0 = Mat([0.1, -0.05, 0.02, 0.01, -0.03, 0.04, -0.01, 0.02]);
        let m1 = Mat([0.05, 0.02, -0.03, 0.01, 0.04, -0.02, 0.01, -0.01]);
        let m2 = Mat([0.2, 0.1, -0.05, 0.03, 0.15, -0.04, 0.02, 0.01]);
        let m3 = Mat([0.25, -0.1, 0.08, -0.02, 0.3, 0.05, -0.03, 0.02]);
        let y_init = Mat([0.1, 0.1, 0.1, 0.1, -0.2, -0.2, -0.2, -0.2]);
        let x_init = Mat([0.3, 0.3, 0.3, 0.3, -0.4, -0.4, -0.4, -0.4]);

        let mut ref_buf = AlignedBuf([0.0; 256]);
        for (i, s) in ref_buf.0.iter_mut().enumerate() {
            *s = (i as f32 * 0.11).sin() * 0.5;
        }
        let mut got_buf = AlignedBuf(ref_buf.0);

        // Reference execution matching retail 0x04dcdf00..0x04dcdf52 exactly.
        let mut y_prev = y_init.0;
        let mut x_prev = x_init.0;
        for chunk in ref_buf.0.chunks_exact_mut(4) {
            let x = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let mut y = [0.0f32; 4];
            for k in 0..4 {
                let lo = m3.0[k].mul_add(
                    x[1],
                    m2.0[k].mul_add(x[3], m0.0[k].mul_add(y_prev[k], m1.0[k] * x_prev[k])),
                );
                let hi = m3.0[k + 4].mul_add(
                    x[0],
                    m2.0[k + 4].mul_add(
                        x[2],
                        m0.0[k + 4].mul_add(y_prev[k + 4], m1.0[k + 4] * x_prev[k + 4]),
                    ),
                );
                y[k] = lo + hi;
            }
            chunk.copy_from_slice(&y);
            y_prev = [y[3], y[3], y[3], y[3], y[2], y[2], y[2], y[2]];
            x_prev = [x[3], x[3], x[3], x[3], x[2], x[2], x[2], x[2]];
        }

        // Execute our actual machine-code stub and assert Win64 non-volatile
        // xmm13..xmm15 survive bit-for-bit intact!
        let sent_in: [[u32; 4]; 3] = [
            [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888],
            [0x9999_AAAA, 0xBBBB_CCCC, 0xDDDD_EEEE, 0x1234_5678],
            [0xCAFE_BABE, 0xDEAD_BEEF, 0x0123_4567, 0x89AB_CDEF],
        ];
        let mut sent_out = [[0u32; 4]; 3];
        // SAFETY: stub preserves callee-saved GPRs and xmm13..xmm15; pin `buf`
        // and `stub` to caller-saved `rcx`/`rax` and load all inputs before
        // touching `rsi`/`rbx`.
        unsafe {
            asm!(
                "vmovaps ymm0, ymmword ptr [{m0}]",
                "vmovaps ymm6, ymmword ptr [{m1}]",
                "vmovaps ymm4, ymmword ptr [{m2}]",
                "vmovaps ymm5, ymmword ptr [{m3}]",
                "vmovaps ymm2, ymmword ptr [{y_init}]",
                "vmovaps ymm3, ymmword ptr [{x_init}]",
                "vmovups xmm13, xmmword ptr [{s_in}]",
                "vmovups xmm14, xmmword ptr [{s_in} + 16]",
                "vmovups xmm15, xmmword ptr [{s_in} + 32]",
                "push rbx",
                "push rsi",
                "mov rsi, rcx",
                "xor ebx, ebx",
                "call rax",
                "pop rsi",
                "pop rbx",
                "vmovups xmmword ptr [{s_out}], xmm13",
                "vmovups xmmword ptr [{s_out} + 16], xmm14",
                "vmovups xmmword ptr [{s_out} + 32], xmm15",
                in("rcx") got_buf.0.as_mut_ptr(),
                in("rax") stub_ptr,
                m0 = in(reg) m0.0.as_ptr(),
                m1 = in(reg) m1.0.as_ptr(),
                m2 = in(reg) m2.0.as_ptr(),
                m3 = in(reg) m3.0.as_ptr(),
                y_init = in(reg) y_init.0.as_ptr(),
                x_init = in(reg) x_init.0.as_ptr(),
                s_in = in(reg) sent_in.as_ptr(),
                s_out = in(reg) sent_out.as_mut_ptr(),
                out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                clobber_abi("system"),
            );
            VirtualFree(stub_ptr.cast(), 0, MEM_RELEASE);
        }

        assert_eq!(
            sent_out, sent_in,
            "audio_iir stub clobbered Win64 non-volatile xmm13..xmm15"
        );

        for i in 0..256 {
            assert_eq!(
                got_buf.0[i].to_bits(),
                ref_buf.0[i].to_bits(),
                "sample mismatch at i={i}: got={} want={}",
                got_buf.0[i],
                ref_buf.0[i]
            );
        }
    }
}
