//! uProf-guided shrink-wrapped fast path for GTA 6 5RT leaf `0x00004430`
//! (`145 B`, `772` 5RT ops in Wave M `#3332`).
//!
//! Retail unconditionally pushes 5 callee-saved GPRs and reserves `0x20` bytes
//! of stack space (~48% of its sampled ops!) before checking
//! `[rcx + rdx*8 + 0xe800] == 0`. When that slot is null, the function simply
//! stores `r8` into the slot and returns.
//!
//! We redirect `0x00004430` to a tiny trampoline that performs the null check,
//! writes `r8`, and returns with zero pushes and zero stack traffic on the fast
//! path; non-null slots execute the displaced prologue and jump back to
//! `0x0000443a`.

pub(crate) const FN_RVA: usize = 0x0000_4430;
pub(crate) const FN_ENTRY_BYTES: [u8; 10] = [
    0x41, 0x56, // push r14
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
];

/// Fast path + displaced prologue (followed by `jmp rel32` to `FN_RVA + 10`).
pub(crate) const STUB_PREFIX: [u8; 30] = [
    0x48, 0x83, 0xBC, 0xD1, 0x00, 0xE8, 0x00, 0x00,
    0x00, //  0: cmp qword [rcx + rdx*8 + 0xe800], 0
    0x75, 0x09, //  9: jne .cold (20)
    0x4C, 0x89, 0x84, 0xD1, 0x00, 0xE8, 0x00, 0x00, // 11: mov [rcx + rdx*8 + 0xe800], r8
    0xC3, // 19: ret
    // .cold (20):
    0x41, 0x56, // 20: push r14
    0x56, // 22: push rsi
    0x57, // 23: push rdi
    0x55, // 24: push rbp
    0x53, // 25: push rbx
    0x48, 0x83, 0xEC, 0x20, // 26: sub rsp, 0x20
];

/// Installs the `0x00004430` shrink-wrapped slot-assignment fast path.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    unsafe { super::patch::check_bytes(base, size, FN_RVA, &FN_ENTRY_BYTES)? };

    let mut stub = [0u8; STUB_PREFIX.len() + 5];
    stub[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(
        stub_addr + STUB_PREFIX.len(),
        base + FN_RVA + FN_ENTRY_BYTES.len(),
    )?;
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + STUB_PREFIX.len()) as *mut u8, 5);
    }

    let jmp = super::patch::rel_jump(base + FN_RVA, stub_addr)?;
    let mut patch = [0x90u8; FN_ENTRY_BYTES.len()];
    patch[..5].copy_from_slice(&jmp);
    unsafe { super::patch::write_in_place(base, size, FN_RVA, &FN_ENTRY_BYTES, &patch)? };

    tracing::info!("peng_cpu shrink_wrap_slot: shrink-wrapped null fast path at 0x00004430");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn shrink_wrap_slot_fast_and_cold_paths() {
        assert_eq!(11 + STUB_PREFIX[10] as usize, 20);
        assert_eq!(STUB_PREFIX[19], 0xC3);

        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Place STUB_PREFIX followed by a cold epilogue that writes sentinel 0xCAFE to [rcx + rdx*8 + 0xe800] and pops.
        let mut code = Vec::from(STUB_PREFIX);
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 0x20
        code.extend_from_slice(&[0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E]); // pop rbx..r14
        code.extend_from_slice(&[
            0x48, 0xC7, 0x84, 0xD1, 0x00, 0xE8, 0x00, 0x00, 0xFE, 0xCA, 0x00, 0x00,
        ]); // mov qword [rcx+rdx*8+0xe800], 0xCAFE
        code.push(0xC3); // ret

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
            let f: unsafe extern "system" fn(*mut u64, usize, u64) = std::mem::transmute(page);

            let mut buf = vec![0u64; (0xE800 / 8) + 8];
            let idx = 3usize;
            let slot = (0xE800 / 8) + idx;
            // Fast path: slot is 0 -> writes r8 directly.
            f(buf.as_mut_ptr(), idx, 0x1122_3344_5566_7788);
            assert_eq!(buf[slot], 0x1122_3344_5566_7788);
            // Cold path: slot is non-zero -> executes displaced prologue & cold tail.
            f(buf.as_mut_ptr(), idx, 0x9999);
            assert_eq!(buf[slot], 0xCAFE);

            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
