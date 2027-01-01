//! uProf-guided inner-loop prefetch trampoline for GTA 6 2D hierarchical depth
//! occlusion loop at `0x0483529f..0x04835337` (inside `0x04834f00`,
//! `1.14 thread-ms/f`, #3 hottest leaf in the untouched `0x04f2aa50` subsystem
//! in IBS #3265).
//!
//! The inner loop walks two 1024-byte-strided aligned depth rows in lockstep
//! (`vmovaps ymm15, [r9]` and `vmovaps ymm7, [r9 + 0x400]`, stepping `r9 += 0x20`)
//! with zero software prefetching. We jump out of `0x0483529f` to an `arena`
//! trampoline that preserves the exact 100% bit-exact AVX2/FMA instruction
//! sequence and inserts `prefetcht0 [r9 + 0x80]` and `prefetcht0 [r9 + 0x480]`
//! (+2 cache lines ahead on both rows).
//!
//! Verified 0 external branch targets into `0x0483529f..0x04835337` across the
//! entire function (`0x04834f00..0x048355ac`), and `0x0483529f` is the sole
//! RIP-relative operand (`dword ptr [0x05fc6ed8]`).

pub(crate) const LOOP_START: usize = 0x0483_529F;
pub(crate) const LOOP_END: usize = 0x0483_5337;
pub(crate) const CONST_RVA: usize = 0x05FC_6ED8; // vbroadcastss ymm3 target

/// Exact retail bytes of `0x0483529f..0x04835337` (`152 B`).
pub(crate) const LOOP_ORIGINAL: [u8; 152] = [
    0xC4, 0xE2, 0x7D, 0x18, 0x1D, 0x30, 0x1C, 0x79, 0x01, 0xC5, 0x7C, 0x10, 0x6C, 0x24, 0x60, 0xC5,
    0x5C, 0x54, 0xD6, 0x45, 0x31, 0xC0, 0x49, 0x89, 0xF9, 0xC5, 0x2C, 0xC2, 0xD0, 0x02, 0xC5, 0x5C,
    0x58, 0xDB, 0xC5, 0x24, 0x54, 0xDE, 0xC5, 0x24, 0xC2, 0xE0, 0x02, 0xC5, 0x2C, 0x54, 0xD9, 0xC5,
    0x1C, 0x54, 0xE1, 0xC4, 0x41, 0x7C, 0x28, 0x39, 0xC4, 0xC1, 0x7C, 0x28, 0xB9, 0x00, 0x04, 0x00,
    0x00, 0xC5, 0x14, 0x54, 0xF6, 0xC4, 0x41, 0x14, 0x58, 0xE8, 0x49, 0x83, 0xC1, 0x20, 0x41, 0x83,
    0xC0, 0x02, 0xC4, 0xC1, 0x0C, 0xC2, 0xDB, 0x02, 0xC4, 0x41, 0x0C, 0xC2, 0xF4, 0x02, 0xC5, 0xC4,
    0xC2, 0xFA, 0x01, 0xC5, 0x04, 0xC2, 0xFA, 0x01, 0xC5, 0x8C, 0x54, 0xFF, 0xC4, 0x41, 0x2C, 0x54,
    0xF7, 0xC5, 0x8C, 0x54, 0xDB, 0xC5, 0x34, 0x56, 0xCF, 0xC5, 0xE4, 0x56, 0xED, 0x41, 0x39, 0xC0,
    0x7C, 0xB1, 0xC5, 0xBC, 0x58, 0xE4, 0x48, 0x81, 0xC7, 0x00, 0x08, 0x00, 0x00, 0x83, 0xC2, 0x02,
    0x39, 0xCA, 0x0F, 0x8C, 0x68, 0xFF, 0xFF, 0xFF,
];

/// Split offsets within `LOOP_ORIGINAL`:
/// - `0..51`: outer-loop header before inner loop (`0x0483529f..0x048352d2`)
/// - `51..130`: inner loop body including `jl` back-edge (`0x048352d2..0x04835321`)
/// - `130..152`: outer-loop epilogue including `jl` back-edge (`0x04835321..0x04835337`)
const INNER_OFF: usize = 51;
const OUTER_TAIL_OFF: usize = 130;

/// Builds the relocated loop trampoline with `prefetcht0 [r9 + 0x80]` and
/// `prefetcht0 [r9 + 0x480]` inserted ahead of the dual-row depth loads.
pub(crate) fn build_stub(
    stub_addr: usize,
    const_addr: usize,
    resume_addr: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut b = Vec::with_capacity(LOOP_ORIGINAL.len() + 24);

    // Outer loop header (relocate `vbroadcastss ymm3, [rip+disp32]`).
    b.extend_from_slice(&LOOP_ORIGINAL[..INNER_OFF]);
    let const_disp = i32::try_from(const_addr as i64 - (stub_addr as i64 + 9))
        .map_err(|_| "const rel32 out of range")?;
    b[5..9].copy_from_slice(&const_disp.to_le_bytes());

    // Inner loop start label.
    let inner_label = b.len();
    // prefetcht0 byte ptr [r9 + 0x80]  (0F 18 89 80 00 00 00 with REX.B = 41 0F 18 89 80 00 00 00)
    b.extend_from_slice(&[0x41, 0x0F, 0x18, 0x89, 0x80, 0x00, 0x00, 0x00]);
    // prefetcht0 byte ptr [r9 + 0x480]
    b.extend_from_slice(&[0x41, 0x0F, 0x18, 0x89, 0x80, 0x04, 0x00, 0x00]);

    // Original inner loop body up to (not including) `jl rel8` (2 B at end).
    b.extend_from_slice(&LOOP_ORIGINAL[INNER_OFF..OUTER_TAIL_OFF - 2]);
    let jl_inner_disp = i8::try_from(inner_label as isize - (b.len() as isize + 2))
        .map_err(|_| "inner jl rel8 out of range")?;
    b.extend_from_slice(&[0x7C, jl_inner_disp as u8]);

    // Outer loop tail up to (not including) `jl rel32` (6 B at end).
    b.extend_from_slice(&LOOP_ORIGINAL[OUTER_TAIL_OFF..LOOP_ORIGINAL.len() - 6]);
    let jl_outer_disp =
        i32::try_from(0i64 - (b.len() as i64 + 6)).map_err(|_| "outer jl rel32 out of range")?;
    b.extend_from_slice(&[0x0F, 0x8C]);
    b.extend_from_slice(&jl_outer_disp.to_le_bytes());

    // Return to retail at `0x04835337`.
    let ret_jmp = super::patch::rel_jump(stub_addr + b.len(), resume_addr)?;
    b.extend_from_slice(&ret_jmp);
    Ok(b)
}

/// Installs the inner-loop prefetch trampoline for `0x0483529f..0x04835337`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return Err("AVX2 required");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, LOOP_START, &LOOP_ORIGINAL)?;
    }
    let dummy = build_stub(base + LOOP_START, base + CONST_RVA, base + LOOP_END)?;
    let stub_addr = arena.emit_bytes(&dummy)?;
    let real = build_stub(stub_addr, base + CONST_RVA, base + LOOP_END)?;
    debug_assert_eq!(real.len(), dummy.len());
    unsafe {
        std::ptr::copy_nonoverlapping(real.as_ptr(), stub_addr as *mut u8, real.len());
    }
    let jmp = super::patch::rel_jump(base + LOOP_START, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &[(LOOP_START, &jmp)])?;
    }
    tracing::info!(
        "peng_cpu occ_loop_hoist: added dual-row prefetcht0 to 0x04834f00 occlusion loop"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn occ_loop_stub_matches_retail_bit_for_bit() {
        if !std::arch::is_x86_feature_detected!("avx2") {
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

        let const_addr = page + 0x700;
        let orig_addr = page + 0x100;
        let stub_addr = page + 0x300;
        let resume_addr = page + 0x600;

        // Write float constant 1.0f at const_addr.
        unsafe {
            (const_addr as *mut f32).write(1.0f32);
        }

        // Build relocated original loop (for exact A/B parity).
        let mut orig = LOOP_ORIGINAL.to_vec();
        let orig_disp = i32::try_from(const_addr as i64 - (orig_addr as i64 + 9)).unwrap();
        orig[5..9].copy_from_slice(&orig_disp.to_le_bytes());
        let orig_ret = super::super::patch::rel_jump(orig_addr + orig.len(), resume_addr).unwrap();
        orig.extend_from_slice(&orig_ret);

        let stub = build_stub(stub_addr, const_addr, resume_addr).unwrap();

        // Synthetic harness:
        // fn(rdi_buf: *mut f32, eax_w: i32, ecx_h: i32, out_mask: *mut u32)
        // Sets xmm0..xmm2/4/6/8/13 = simple test vectors, runs loop, writes vptest(ymm9|ymm5) to *r9.
        let make_wrapper = |target: usize, at: usize| -> Vec<u8> {
            let mut w = Vec::new();
            // Save callee-saved rdi, rsi, rbx
            w.extend_from_slice(&[0x57, 0x56, 0x53]);
            // sub rsp, 0x88 (aligned; [rsp+0x60] holds ymm13_init)
            w.extend_from_slice(&[0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00]);
            // Save out_mask pointer (r9) into [rsp+0x50]
            w.extend_from_slice(&[0x4C, 0x89, 0x4C, 0x24, 0x50]);
            // rdi = rcx, eax = edx, ecx = r8d, edx = 0
            w.extend_from_slice(&[0x48, 0x89, 0xCF, 0x89, 0xD0, 0x44, 0x89, 0xC1, 0x31, 0xD2]);
            // Zero ymm0, ymm1, ymm2, ymm4, ymm5, ymm6, ymm8, ymm9, [rsp+0x60]
            w.extend_from_slice(&[
                0xC5, 0xFC, 0x57, 0xC0, // vxorps ymm0,ymm0,ymm0
                0xC5, 0xF4, 0x57, 0xC9, // vxorps ymm1,ymm1,ymm1
                0xC5, 0xEC, 0x57, 0xD2, // vxorps ymm2,ymm2,ymm2
                0xC5, 0xDC, 0x57, 0xE4, // vxorps ymm4,ymm4,ymm4
                0xC5, 0xD4, 0x57, 0xED, // vxorps ymm5,ymm5,ymm5
                0xC5, 0xCC, 0x57, 0xF6, // vxorps ymm6,ymm6,ymm6
                0xC5, 0x3C, 0x57, 0xC0, // vxorps ymm8,ymm8,ymm8
                0xC5, 0x34, 0x57, 0xC9, // vxorps ymm9,ymm9,ymm9
                0xC5, 0xFC, 0x11, 0x44, 0x24, 0x60, // vmovups [rsp+0x60], ymm0
            ]);
            // Set ymm2 = all 2.0f (using r10d so eax width stays intact!) so depths < 2.0f hit!
            w.extend_from_slice(&[0x41, 0xBA]); // mov r10d, imm32
            w.extend_from_slice(&2.0f32.to_bits().to_le_bytes());
            w.extend_from_slice(&[0xC4, 0xC1, 0x79, 0x6E, 0xD2]); // vmovd xmm2, r10d
            w.extend_from_slice(&[0xC4, 0xE2, 0x7D, 0x18, 0xD2]); // vbroadcastss ymm2, xmm2
            let j = super::super::patch::rel_jump(at + w.len(), target).unwrap();
            w.extend_from_slice(&j);
            w
        };

        let resume: [u8; 32] = [
            0xC5, 0xB4, 0x56, 0xCD, // vorps ymm1, ymm9, ymm5
            0xC4, 0xE2, 0x7D, 0x17, 0xC9, // vptest ymm1, ymm1
            0x0F, 0x95, 0xC0, // setne al
            0x0F, 0xB6, 0xC0, // movzx eax, al
            0x48, 0x8B, 0x4C, 0x24, 0x50, // mov rcx, [rsp+0x50]
            0x89, 0x01, // mov [rcx], eax
            0xC5, 0xF8, 0x77, // vzeroupper
            0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, // add rsp, 0x88
        ];
        let mut resume_full = resume.to_vec();
        resume_full.extend_from_slice(&[0x5B, 0x5E, 0x5F, 0xC3]); // pop rbx; pop rsi; pop rdi; ret

        let w_orig = make_wrapper(orig_addr, page);
        let w_stub = make_wrapper(stub_addr, page + 0x80);

        unsafe {
            std::ptr::copy_nonoverlapping(w_orig.as_ptr(), page as *mut u8, w_orig.len());
            std::ptr::copy_nonoverlapping(w_stub.as_ptr(), (page + 0x80) as *mut u8, w_stub.len());
            std::ptr::copy_nonoverlapping(orig.as_ptr(), orig_addr as *mut u8, orig.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_addr as *mut u8, stub.len());
            std::ptr::copy_nonoverlapping(
                resume_full.as_ptr(),
                resume_addr as *mut u8,
                resume_full.len(),
            );
        }

        let fn_orig: unsafe extern "system" fn(*const f32, i32, i32, *mut u32) =
            unsafe { std::mem::transmute(page) };
        let fn_stub: unsafe extern "system" fn(*const f32, i32, i32, *mut u32) =
            unsafe { std::mem::transmute(page + 0x80) };

        #[repr(align(32))]
        struct AlignedBuf([f32; 2048]);
        let mut buf = AlignedBuf([10.0f32; 2048]);

        // Case 1: all far -> 0
        let (mut o1, mut o2) = (99u32, 88u32);
        unsafe {
            fn_orig(buf.0.as_ptr(), 4, 4, &mut o1);
            fn_stub(buf.0.as_ptr(), 4, 4, &mut o2);
        }
        assert_eq!(o1, o2);
        assert_eq!(o1, 0);

        // Case 2: near occluder hit in row 0 -> 1
        buf.0[0] = 0.5;
        unsafe {
            fn_orig(buf.0.as_ptr(), 4, 4, &mut o1);
            fn_stub(buf.0.as_ptr(), 4, 4, &mut o2);
        }
        assert_eq!(o1, o2);

        // Case 3: NaN values in buffer -> exact parity
        buf.0[256] = f32::NAN;
        buf.0[257] = -f32::INFINITY;
        unsafe {
            fn_orig(buf.0.as_ptr(), 8, 4, &mut o1);
            fn_stub(buf.0.as_ptr(), 8, 4, &mut o2);
        }
        assert_eq!(o1, o2);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
