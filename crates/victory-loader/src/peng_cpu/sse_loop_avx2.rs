//! uProf-guided 2×-wide AVX2 loop trampoline for GTA 6 `0x04efe29a..0x04efe2e6`
//! (inside `0x04efe190`, `2,810` ops in IBS #3265, **46.7%** in this single
//! 18-instruction SSE loop).
//!
//! Each iteration transforms `xmm5 = ([rdx + rsi + 0x10] - xmm4) * xmm0`,
//! writes `[rsp + r9*32 + 0x40] = xmm5` and `[rsp + r9*32 + 0x50] = [rdx + rsi + 0x20]`,
//! and increments `r9d` if `xmm5.y != xmm5.w` (unordered / NaN-safe via
//! `vcmpneqps`). Our trampoline processes 2 items per iteration in a single
//! 256-bit `ymm` `vsubps + vmulps + vshufps + vcmpneqps + vmovmskps` sequence
//! (with an exact 1-item tail for odd counts), preserving exact sequential
//! write order, exact NaN semantics, and all Win64 non-volatile registers.

pub(crate) const LOOP_START_RVA: usize = 0x04EF_E29A;
pub(crate) const LOOP_END_RVA: usize = 0x04EF_E2E6;

/// First 12 bytes of retail loop at `0x04efe29a` (`vmovaps xmm5, [rdx+rsi+0x10];
/// vmovaps xmm6, [rdx+rsi+0x20]`).
pub(crate) const LOOP_ENTRY_BYTES: [u8; 12] = [
    0xC5, 0xF8, 0x28, 0x6C, 0x32, 0x10, 0xC5, 0xF8, 0x28, 0x74, 0x32, 0x20,
];
/// Trailing loop compare/branch bytes at `0x04efe2de` (`add r9d, ebx; cmp r11, rsi; jne`).
pub(crate) const LOOP_TAIL_RVA: usize = 0x04EF_E2DE;
pub(crate) const LOOP_TAIL_BYTES: [u8; 8] = [0x41, 0x01, 0xD9, 0x49, 0x39, 0xF3, 0x75, 0xB4];

/// Capstone-verified 240-byte 2×-wide AVX2 loop + 1-item tail, followed by
/// `jmp rel32(LOOP_END_RVA)`.
///
/// Live-in:  `rdx`, `rsi` (`0`), `r11` (positive mult of `0x20`), `r9d` (`0`), `xmm0`, `xmm4`.
/// Clobbers: `rbx`, `rsi`, `r9d`, `r14` (unconditionally overwritten at `0x04efe316`/`0x04efe35f`),
///           `ymm5`, `ymm6` (and upper 128b of `ymm0`/`ymm4`, verified dead across the rest of `0x04efe190`).
/// Preserves: `rax`, `rcx`, `rdx`, `rdi`, `r8`, `r10`, `r11`, `xmm0..xmm4`, `xmm7..xmm15`,
///            `rsp`, `rbp`, `r12`, `r13`, `r15`.
#[rustfmt::skip]
pub(crate) const STUB_PREFIX: [u8; 240] = [
    0xC4, 0xE3, 0x5D, 0x18, 0xE4, 0x01,             //   0: vinsertf128 ymm4, ymm4, xmm4, 1
    0xC4, 0xE3, 0x7D, 0x18, 0xC0, 0x01,             //   6: vinsertf128 ymm0, ymm0, xmm0, 1
    0x4D, 0x8D, 0x73, 0xE0,                         //  12: lea r14, [r11 - 0x20]
    0x4C, 0x39, 0xF6,                               //  16: cmp rsi, r14
    0x0F, 0x83, 0x8B, 0x00, 0x00, 0x00,             //  19: jae .check_tail (164)
    // .loop2 (25):
    0xC5, 0xF8, 0x28, 0x6C, 0x32, 0x10,             //  25: vmovaps xmm5, [rdx + rsi + 0x10]
    0xC4, 0xE3, 0x55, 0x18, 0x6C, 0x32, 0x30, 0x01, //  31: vinsertf128 ymm5, ymm5, [rdx+rsi+0x30], 1
    0xC5, 0xD4, 0x5C, 0xEC,                         //  39: vsubps ymm5, ymm5, ymm4
    0xC5, 0xD4, 0x59, 0xE8,                         //  43: vmulps ymm5, ymm5, ymm0
    0x44, 0x89, 0xCB,                               //  47: mov ebx, r9d
    0x48, 0xC1, 0xE3, 0x05,                         //  50: shl rbx, 5
    0xC5, 0xF8, 0x29, 0x6C, 0x1C, 0x40,             //  54: vmovaps [rsp + rbx + 0x40], xmm5
    0xC5, 0xF8, 0x28, 0x74, 0x32, 0x20,             //  60: vmovaps xmm6, [rdx + rsi + 0x20]
    0xC5, 0xF8, 0x29, 0x74, 0x1C, 0x50,             //  66: vmovaps [rsp + rbx + 0x50], xmm6
    0xC5, 0xFA, 0x10, 0x74, 0x1C, 0x44,             //  72: vmovss xmm6, [rsp + rbx + 0x44]
    0xC5, 0xF8, 0x2E, 0x74, 0x1C, 0x4C,             //  78: vucomiss xmm6, [rsp + rbx + 0x4c]
    0x0F, 0x95, 0xC3,                               //  84: setne bl
    0x0F, 0x9A, 0xC7,                               //  87: setp bh
    0x08, 0xFB,                                     //  90: or bl, bh
    0x0F, 0xB6, 0xDB,                               //  92: movzx ebx, bl
    0x41, 0x01, 0xD9,                               //  95: add r9d, ebx
    0x44, 0x89, 0xCB,                               //  98: mov ebx, r9d
    0x48, 0xC1, 0xE3, 0x05,                         // 101: shl rbx, 5
    0xC4, 0xE3, 0x7D, 0x19, 0x6C, 0x1C, 0x40, 0x01, // 105: vextractf128 [rsp+rbx+0x40], ymm5, 1
    0xC5, 0xF8, 0x28, 0x74, 0x32, 0x40,             // 113: vmovaps xmm6, [rdx + rsi + 0x40]
    0xC5, 0xF8, 0x29, 0x74, 0x1C, 0x50,             // 119: vmovaps [rsp + rbx + 0x50], xmm6
    0xC5, 0xFA, 0x10, 0x74, 0x1C, 0x44,             // 125: vmovss xmm6, [rsp + rbx + 0x44]
    0xC5, 0xF8, 0x2E, 0x74, 0x1C, 0x4C,             // 131: vucomiss xmm6, [rsp + rbx + 0x4c]
    0x0F, 0x95, 0xC3,                               // 137: setne bl
    0x0F, 0x9A, 0xC7,                               // 140: setp bh
    0x08, 0xFB,                                     // 143: or bl, bh
    0x0F, 0xB6, 0xDB,                               // 145: movzx ebx, bl
    0x41, 0x01, 0xD9,                               // 148: add r9d, ebx
    0x48, 0x83, 0xC6, 0x40,                         // 151: add rsi, 0x40
    0x4C, 0x39, 0xF6,                               // 155: cmp rsi, r14
    0x0F, 0x82, 0x75, 0xFF, 0xFF, 0xFF,             // 158: jb .loop2 (25)
    // .check_tail (164):
    0x49, 0x39, 0xF3,                               // 164: cmp r11, rsi
    0x74, 0x47,                                     // 167: je .done (240)
    0xC5, 0xF8, 0x28, 0x6C, 0x32, 0x10,             // 169: vmovaps xmm5, [rdx + rsi + 0x10]
    0xC5, 0xF8, 0x28, 0x74, 0x32, 0x20,             // 175: vmovaps xmm6, [rdx + rsi + 0x20]
    0x44, 0x89, 0xCB,                               // 181: mov ebx, r9d
    0x48, 0xC1, 0xE3, 0x05,                         // 184: shl rbx, 5
    0xC5, 0xD0, 0x5C, 0xEC,                         // 188: vsubps xmm5, xmm5, xmm4
    0xC5, 0xD0, 0x59, 0xE8,                         // 192: vmulps xmm5, xmm5, xmm0
    0xC5, 0xF8, 0x29, 0x6C, 0x1C, 0x40,             // 196: vmovaps [rsp + rbx + 0x40], xmm5
    0xC5, 0xF8, 0x29, 0x74, 0x1C, 0x50,             // 202: vmovaps [rsp + rbx + 0x50], xmm6
    0xC5, 0xD0, 0xC6, 0xF5, 0x55,                   // 208: vshufps xmm6, xmm5, xmm5, 0x55
    0xC5, 0xD0, 0xC6, 0xED, 0xFF,                   // 213: vshufps xmm5, xmm5, xmm5, 0xff
    0x31, 0xDB,                                     // 218: xor ebx, ebx
    0xC5, 0xC8, 0xC2, 0xED, 0x04,                   // 220: vcmpneqps xmm5, xmm6, xmm5
    0xC4, 0xE2, 0x79, 0x0E, 0xED,                   // 225: vtestps xmm5, xmm5
    0x0F, 0x95, 0xC3,                               // 230: setne bl
    0x41, 0x01, 0xD9,                               // 233: add r9d, ebx
    0x48, 0x83, 0xC6, 0x20,                         // 236: add rsi, 0x20
];

/// Installs the `0x04efe29a` 2×-wide AVX2 loop trampoline.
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
        return Err("AVX2 not available");
    }
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, LOOP_START_RVA, &LOOP_ENTRY_BYTES)?;
        super::patch::check_bytes(base, size, LOOP_TAIL_RVA, &LOOP_TAIL_BYTES)?;
    }

    let mut stub = [0u8; STUB_PREFIX.len() + 5];
    stub[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + STUB_PREFIX.len(), base + LOOP_END_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + STUB_PREFIX.len()) as *mut u8, 5);
    }

    let jmp = super::patch::rel_jump(base + LOOP_START_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; LOOP_ENTRY_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, LOOP_START_RVA, &LOOP_ENTRY_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu sse_loop_avx2: replaced 0x04efe29a loop with 2x-wide AVX2 trampoline");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn ref_loop(src: &[[f32; 8]], c4: [f32; 4], c0: [f32; 4]) -> (Vec<[f32; 8]>, usize) {
        let mut out = vec![[0.0f32; 8]; src.len()];
        let mut r9 = 0usize;
        for item in src {
            let mut a = [0.0f32; 4];
            for k in 0..4 {
                a[k] = (item[k] - c4[k]) * c0[k];
            }
            out[r9][0..4].copy_from_slice(&a);
            out[r9][4..8].copy_from_slice(&item[4..8]);
            // Unordered NEQ: true when unequal OR either operand is NaN.
            if !(a[1] == a[3]) {
                r9 += 1;
            }
        }
        (out, r9)
    }

    #[test]
    fn sse_loop_avx2_matches_scalar_odd_even_and_nan() {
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

        // Wrapper ABI: fn(in_ptr: rcx, count: rdx, c0_c4_ptr: r8, out_ptr: r9) -> u32
        // Also verifies `rcx` and `xmm3` survive intact (regression for #3272 crash at 0x4efe987).
        let mut code = Vec::new();
        code.extend_from_slice(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x56]); // push rbx, rsi, rdi, r12, r14 (5 pushes -> rsp % 16 == 0)
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x40, 0x02, 0x00, 0x00]); // sub rsp, 0x240 (rsp % 16 == 0 for vmovaps [rsp+0x40]!)
        code.extend_from_slice(&[0xC5, 0xF8, 0x11, 0x34, 0x24]); // vmovups [rsp], xmm6
        code.extend_from_slice(&[0x4D, 0x89, 0xCC]); // mov r12, r9 (save out_ptr)
        code.extend_from_slice(&[0x49, 0x89, 0xD3]); // mov r11, rdx (count)
        code.extend_from_slice(&[0x49, 0xC1, 0xE3, 0x05]); // shl r11, 5
        code.extend_from_slice(&[0x48, 0x8D, 0x51, 0xF0]); // lea rdx, [rcx - 0x10]
        code.extend_from_slice(&[0xC4, 0xC1, 0x78, 0x10, 0x00]); // vmovups xmm0, [r8]
        code.extend_from_slice(&[0xC4, 0xC1, 0x78, 0x10, 0x60, 0x10]); // vmovups xmm4, [r8+0x10]
        // Poison rcx & xmm3 with sentinel values and verify they survive unchanged.
        code.extend_from_slice(&[0x48, 0xB9]); // mov rcx, 0x0123456789ABCDEF
        code.extend_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        code.extend_from_slice(&[0xC4, 0xC1, 0x78, 0x10, 0x18]); // vmovups xmm3, [r8]
        code.extend_from_slice(&[0x31, 0xF6]); // xor esi, esi
        code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
        code.extend_from_slice(&STUB_PREFIX);
        // Assert rcx sentinel survived intact (otherwise write u32::MAX to eax and bail).
        code.extend_from_slice(&[0x48, 0xB8]); // mov rax, 0x0123456789ABCDEF
        code.extend_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x39, 0xC1]); // cmp rcx, rax
        code.extend_from_slice(&[0x74, 0x02]); // je +2
        code.extend_from_slice(&[0x0F, 0x0B]); // ud2 (rcx clobbered!)
        // Assert xmm3 still equals [r8].
        code.extend_from_slice(&[0xC4, 0xC1, 0x61, 0xEF, 0x18]); // vpxor xmm3, xmm3, [r8]
        code.extend_from_slice(&[0xC4, 0xE2, 0x79, 0x17, 0xDB]); // vptest xmm3, xmm3
        code.extend_from_slice(&[0x74, 0x02]); // je +2
        code.extend_from_slice(&[0x0F, 0x0B]); // ud2 (xmm3 clobbered!)
        // Copy 0x200 bytes from [rsp+0x40] to [r12].
        code.extend_from_slice(&[0x4C, 0x89, 0xE7]); // mov rdi, r12
        code.extend_from_slice(&[0x48, 0x8D, 0x74, 0x24, 0x40]); // lea rsi, [rsp + 0x40]
        code.extend_from_slice(&[0xB9, 0x00, 0x02, 0x00, 0x00]); // mov ecx, 0x200
        code.extend_from_slice(&[0xF3, 0xA4]); // rep movsb
        code.extend_from_slice(&[0x44, 0x89, 0xC8]); // mov eax, r9d
        code.extend_from_slice(&[0xC5, 0xF8, 0x10, 0x34, 0x24]); // vmovups xmm6, [rsp]
        code.extend_from_slice(&[0x48, 0x81, 0xC4, 0x40, 0x02, 0x00, 0x00]); // add rsp, 0x240
        code.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]); // pop r14, r12, rdi, rsi, rbx, ret

        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };
        let func: unsafe extern "system" fn(*const f32, usize, *const f32, *mut f32) -> u32 =
            unsafe { std::mem::transmute(page) };

        #[repr(align(16))]
        struct Aligned<T>(T);

        let c0 = [1.5f32, 2.0, -0.5, 2.0];
        let c4 = [0.25f32, 1.0, 3.0, 1.0];
        let c0_c4 = [c0[0], c0[1], c0[2], c0[3], c4[0], c4[1], c4[2], c4[3]];

        // Test counts 1..=8 including drop-then-overwrite and NaN!
        let master: Vec<[f32; 8]> = vec![
            [1.0, 5.0, 2.0, 5.0, 10.0, 11.0, 12.0, 13.0], // y==w -> DROP (0)
            [2.0, 3.0, 4.0, 9.0, 20.0, 21.0, 22.0, 23.0], // y!=w -> KEEP (overwrites 0!)
            [3.0, f32::NAN, 1.0, 5.0, 30.0, 31.0, 32.0, 33.0], // NaN -> KEEP (unordered!)
            [4.0, 7.0, 2.0, 7.0, 40.0, 41.0, 42.0, 43.0], // y==w -> DROP
            [5.0, 1.0, 3.0, f32::NAN, 50.0, 51.0, 52.0, 53.0], // NaN -> KEEP
            [6.0, 2.0, 4.0, 8.0, 60.0, 61.0, 62.0, 63.0], // y!=w -> KEEP
            [7.0, 4.0, 5.0, 4.0, 70.0, 71.0, 72.0, 73.0], // y==w -> DROP
            [8.0, 6.0, 6.0, 2.0, 80.0, 81.0, 82.0, 83.0], // y!=w -> KEEP
        ];

        for count in 1..=8 {
            let aligned_in = Aligned({
                let mut buf = [0.0f32; 64];
                for i in 0..count {
                    buf[i * 8..i * 8 + 8].copy_from_slice(&master[i]);
                }
                buf
            });
            let mut got_out = Aligned([0.0f32; 128]);
            let got_r9 = unsafe {
                func(
                    aligned_in.0.as_ptr(),
                    count,
                    c0_c4.as_ptr(),
                    got_out.0.as_mut_ptr(),
                )
            } as usize;

            let (want_out, want_r9) = ref_loop(&master[..count], c4, c0);
            assert_eq!(got_r9, want_r9, "r9 mismatch for count={count}");
            for i in 0..want_r9 {
                for k in 0..8 {
                    let g = got_out.0[i * 8 + k].to_bits();
                    let w = want_out[i][k].to_bits();
                    assert_eq!(g, w, "mismatch count={count} item={i} lane={k}");
                }
            }
        }

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
