//! uProf-guided `tzcnt`/`blsr` bit-scan replacement for GTA 6 5RT function
//! `0x04e93bd0` (`1,082` 5RT ops in Wave M `#3332`).
//!
//! Retail loops linearly `r11 = 0..r9d` testing `bt rbx, r11; jb` at
//! `0x04e93df0..0x04e93e41` (81 bytes, `172` sampled ops = 16% of the function).
//! This patch replaces the linear scan with a `tzcnt` + `blsr` loop that visits
//! only set bits in `rbx`, preserving:
//! - exact `do { ... } while (++r11 < r9d)` semantics when `r9d == 0`
//! - dynamic reload of `r9d = [rcx + 0x10c]` after each increment
//! - clearing bit `r11` in `rbx` whenever `[rax + r11*4] >= [r10 + r11*4]`
//! - exact live-out registers (`r10 = [rcx + 0x88]`, `r12 = 1`, `rbx`).

pub(crate) const SITE_RVA: usize = 0x04E9_3DF0;
pub(crate) const SITE_BYTES: [u8; 81] = [
    0x4C, 0x8B, 0x91, 0x88, 0x00, 0x00, 0x00, 0x45, 0x31, 0xDB, 0x41, 0xBC, 0x01, 0x00, 0x00, 0x00,
    0x4C, 0x0F, 0xA3, 0xDB, 0x72, 0x1A, 0x49, 0xFF, 0xC3, 0x45, 0x89, 0xCD, 0x4D, 0x39, 0xEB, 0x72,
    0xEF, 0xEB, 0x2E, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x42, 0x8B, 0x2C, 0x98, 0x43, 0x3B, 0x2C, 0x9A, 0x0F, 0x83, 0xAC, 0x01, 0x00, 0x00, 0xFF, 0xC5,
    0x42, 0x89, 0x2C, 0x98, 0x43, 0xFF, 0x04, 0x98, 0x44, 0x8B, 0x89, 0x0C, 0x01, 0x00, 0x00, 0xEB,
    0xC5,
];

/// 90-byte `tzcnt`/`blsr` replacement (followed by `jmp rel32` to `SITE_RVA + 81`).
pub(crate) const STUB_PREFIX: [u8; 90] = [
    0x4C, 0x8B, 0x91, 0x88, 0x00, 0x00, 0x00, //  0: mov r10, [rcx + 0x88]
    0x41, 0xBC, 0x01, 0x00, 0x00, 0x00, //  7: mov r12d, 1
    0x49, 0x89, 0xDD, // 13: mov r13, rbx
    0x45, 0x85, 0xC9, // 16: test r9d, r9d
    0x74, 0x37, // 19: je .zero (76)
    // .loop (21):
    0x4D, 0x85, 0xED, // 21: test r13, r13
    0x74, 0x40, // 24: je .done (90)
    0xF3, 0x4D, 0x0F, 0xBC, 0xDD, // 26: tzcnt r11, r13
    0x45, 0x39, 0xCB, // 31: cmp r11d, r9d
    0x73, 0x36, // 34: jae .done (90)
    0xC4, 0xC2, 0x90, 0xF3, 0xCD, // 36: blsr r13, r13
    // .body (41):
    0x42, 0x8B, 0x2C, 0x98, // 41: mov ebp, [rax + r11*4]
    0x43, 0x3B, 0x2C, 0x9A, // 45: cmp ebp, [r10 + r11*4]
    0x73, 0x13, // 49: jae .clear (70)
    0xFF, 0xC5, // 51: inc ebp
    0x42, 0x89, 0x2C, 0x98, // 53: mov [rax + r11*4], ebp
    0x43, 0xFF, 0x04, 0x98, // 57: inc dword [r8 + r11*4]
    0x44, 0x8B, 0x89, 0x0C, 0x01, 0x00, 0x00, // 61: mov r9d, [rcx + 0x10c]
    0xEB, 0xCF, // 68: jmp .loop (21)
    // .clear (70):
    0x4C, 0x0F, 0xB3, 0xDB, // 70: btr rbx, r11
    0xEB, 0xC9, // 74: jmp .loop (21)
    // .zero (76):
    0x45, 0x31, 0xDB, // 76: xor r11d, r11d
    0xF6, 0xC3, 0x01, // 79: test bl, 1
    0x74, 0x06, // 82: je .done (90)
    0x4D, 0x0F, 0xB3, 0xDD, // 84: btr r13, r11
    0xEB, 0xCF, // 88: jmp .body (41)
];

/// Installs the `0x04e93df0` `tzcnt`/`blsr` bit-scan replacement.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    unsafe { super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)? };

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
    let mut patch = [0x90u8; SITE_BYTES.len()];
    patch[..5].copy_from_slice(&jmp);
    unsafe { super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &patch)? };

    tracing::info!(
        "peng_cpu bit_scan_tzcnt: replaced linear bt loop at 0x04e93df0 with tzcnt/blsr"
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
    fn bit_scan_tzcnt_parity_including_r9_zero_and_caps() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Wrapper: fn(ctx: *mut u8, a: *mut u32, b: *mut u32, mask: u64) -> u64
        // Sets rcx=ctx, rax=a, r8=b, r9d=[ctx+0x10c], rbx=mask, runs STUB_PREFIX, returns rbx.
        let mut code = Vec::new();
        code.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55]); // push rbx, rbp, r12, r13
        code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
        code.extend_from_slice(&[0x4C, 0x89, 0xCB]); // mov rbx, r9
        code.extend_from_slice(&[0x44, 0x8B, 0x89, 0x0C, 0x01, 0x00, 0x00]); // mov r9d, [rcx+0x10c]
        code.extend_from_slice(&STUB_PREFIX);
        code.extend_from_slice(&[0x48, 0x89, 0xD8]); // mov rax, rbx
        code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B]); // pop r13, r12, rbp, rbx
        code.push(0xC3); // ret

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let f: unsafe extern "system" fn(*mut u8, *mut u32, *mut u32, u64) -> u64 =
                std::mem::transmute(page);

            let ref_run = |limits: &[u32; 64],
                           count: u32,
                           mut a: [u32; 64],
                           mut b: [u32; 64],
                           mut mask: u64| {
                let mut i = 0usize;
                let mut n = count;
                loop {
                    if (mask & (1u64 << i)) != 0 {
                        if a[i] >= limits[i] {
                            mask &= !(1u64 << i);
                        } else {
                            a[i] += 1;
                            b[i] += 1;
                            n = count;
                        }
                    }
                    i += 1;
                    if i >= n as usize {
                        break;
                    }
                }
                (a, b, mask)
            };

            let mut limits = [5u32; 64];
            limits[0] = 2;
            limits[7] = 1;
            limits[63] = 0;

            for (count, mask) in [
                (0u32, 0u64),
                (0, 1),
                (0, 0x8000_0000_0000_0001),
                (1, 0xFFFF),
                (8, 0xFF),
                (32, 0xDEAD_BEEF),
                (64, 0xFFFF_FFFF_FFFF_FFFF),
                (64, (1u64 << 0) | (1u64 << 7) | (1u64 << 31) | (1u64 << 63)),
            ] {
                let mut a_init = [0u32; 64];
                a_init[0] = 2; // at limit -> clears bit 0
                a_init[7] = 0; // below limit -> increments
                let b_init = [10u32; 64];

                let (exp_a, exp_b, exp_mask) = ref_run(&limits, count, a_init, b_init, mask);

                let mut ctx = vec![0u8; 0x200];
                ctx[0x88..0x90].copy_from_slice(&(limits.as_ptr() as u64).to_le_bytes());
                ctx[0x10C..0x110].copy_from_slice(&count.to_le_bytes());
                let mut got_a = a_init;
                let mut got_b = b_init;
                let got_mask = f(
                    ctx.as_mut_ptr(),
                    got_a.as_mut_ptr(),
                    got_b.as_mut_ptr(),
                    mask,
                );

                assert_eq!(got_a, exp_a, "a mismatch for count={count} mask={mask:#x}");
                assert_eq!(got_b, exp_b, "b mismatch for count={count} mask={mask:#x}");
                assert_eq!(
                    got_mask, exp_mask,
                    "mask mismatch for count={count} mask={mask:#x}"
                );
            }

            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
