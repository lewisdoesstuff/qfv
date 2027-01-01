//! uProf-guided power-of-2 fast path for the 64-bit `div r9` inside GTA 6 5RT
//! function `0x04d9dce0` (`936` 5RT ops in Wave M `#3332`).
//!
//! Replaces `xor edx, edx; div r9` at `0x04d9dd96` with a trampoline that checks
//! `r9 != 0 && (r9 & (r9 - 1)) == 0`. For `r9 == 1` and all powers of two it
//! computes exact `rdx = rax & (r9 - 1)` remainder and `rax >>= tzcnt(r9)`
//! quotient via BMI2 `shrx` (already used at `0x04d9de0f` in the same function),
//! preserving live `cl` and falling back to hardware `div r9` otherwise.

pub(crate) const CTX_RVA: usize = 0x04D9_DD93;
pub(crate) const CTX_BYTES: [u8; 11] = [
    0x4D, 0x89, 0xF9, // mov r9, r15
    0x31, 0xD2, // xor edx, edx
    0x49, 0xF7, 0xF1, // div r9
    0x4D, 0x85, 0xFF, // test r15, r15
];

pub(crate) const SITE_RVA: usize = 0x04D9_DD96;
pub(crate) const SITE_BYTES: [u8; 5] = [
    0x31, 0xD2, // xor edx, edx
    0x49, 0xF7, 0xF1, // div r9
];

/// 34-byte power-of-2 fast path + slow `div r9` fallback (followed by `jmp rel32` to `SITE_RVA + 5`).
pub(crate) const STUB_PREFIX: [u8; 34] = [
    0x4D, 0x85, 0xC9, //  0: test r9, r9
    0x74, 0x18, //  3: je .slow (29)
    0x49, 0x8D, 0x51, 0xFF, //  5: lea rdx, [r9 - 1]
    0x4C, 0x85, 0xCA, //  9: test rdx, r9
    0x75, 0x0F, // 12: jne .slow (29)
    0x48, 0x21, 0xC2, // 14: and rdx, rax
    0xF3, 0x4D, 0x0F, 0xBC, 0xC9, // 17: tzcnt r9, r9
    0xC4, 0xE2, 0xB3, 0xF7, 0xC0, // 22: shrx rax, rax, r9
    0xEB, 0x05, // 27: jmp .done (34)
    // .slow (29):
    0x31, 0xD2, // 29: xor edx, edx
    0x49, 0xF7, 0xF1, // 31: div r9
];

/// Installs the `0x04d9dd96` power-of-2 fast path for `div r9`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    unsafe {
        super::patch::check_bytes(base, size, CTX_RVA, &CTX_BYTES)?;
        super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)?;
    }

    let mut stub = [0u8; STUB_PREFIX.len() + 5];
    stub[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(
        stub_addr + STUB_PREFIX.len(),
        base + SITE_RVA + SITE_BYTES.len(),
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + STUB_PREFIX.len()) as *mut u8, 5);
    }

    let jmp = super::patch::rel_jump(base + SITE_RVA, stub_addr)?;
    unsafe { super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &jmp)? };

    tracing::info!("peng_cpu div_pow2_fast: fast-pathed power-of-2 div r9 at 0x04d9dd96");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn div_pow2_fast_exact_quotient_remainder_and_cl_preservation() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Wrapper: fn(dividend: u64, divisor: u64, out_rem: *mut u64, cl_in: u8) -> u64 (quotient)
        // Verifies cl is preserved (returns u64::MAX if cl changed).
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx (dividend)
        code.extend_from_slice(&[0x4D, 0x89, 0xC3]); // mov r11, r8 (out_rem)
        code.extend_from_slice(&[0x44, 0x89, 0xC9]); // mov ecx, r9d (cl_in)
        code.extend_from_slice(&[0x49, 0x89, 0xD1]); // mov r9, rdx (divisor)
        code.extend_from_slice(&[0x41, 0x89, 0xCA]); // mov r10d, ecx (save expected cl)
        code.extend_from_slice(&STUB_PREFIX);
        code.extend_from_slice(&[0x49, 0x89, 0x13]); // mov [r11], rdx (store remainder)
        code.extend_from_slice(&[0x44, 0x38, 0xD1]); // cmp cl, r10b
        code.extend_from_slice(&[0x74, 0x04]); // je +4 (skip 4-byte `or rax, -1`)
        code.extend_from_slice(&[0x48, 0x83, 0xC8, 0xFF]); // or rax, -1 (fail sentinel)
        code.push(0xC3); // ret

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let f: unsafe extern "system" fn(u64, u64, *mut u64, u8) -> u64 =
                std::mem::transmute(page);

            for d in [
                1u64,
                2,
                3,
                4,
                7,
                8,
                16,
                64,
                255,
                256,
                1024,
                1 << 31,
                1 << 63,
                u64::MAX,
            ] {
                for n in [
                    0u64,
                    1,
                    7,
                    8,
                    13,
                    1023,
                    1024,
                    0xDEAD_BEEF_CAFE_BABEu64,
                    u64::MAX,
                ] {
                    let mut rem = 0u64;
                    let q = f(n, d, &mut rem, 0x27);
                    assert_eq!(q, n / d, "quotient mismatch for {n}/{d}");
                    assert_eq!(rem, n % d, "remainder mismatch for {n}%{d}");
                }
            }

            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
