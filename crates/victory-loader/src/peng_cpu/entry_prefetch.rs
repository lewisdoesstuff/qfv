//! uProf-guided entry `prefetcht0` patch for GTA 6 `0x0248c2a0`
//! (`1,027 B`, `1,009` ops on 5RT `L` = **99.6% 5RT**, `L2M=6.3%, T2R=545.3`).
//!
//! 76% of samples stall at `0x0248c2d9` (`[r13 + 0x120]`), `0x0248c2f3`
//! (`[r13 + 0x50]`), and `0x0248c30d` (`[rdx + 0x10]`), where `r13 = [rcx + 0x10]`.
//! We hook at `0x0248c2b0` (immediately after prologue), prefetching those
//! three cachelines via volatile `rax`/`rdx` (both dead at entry and unused by
//! the `0x188430` cold helper).

pub(crate) const SITE_RVA: usize = 0x0248_C2B0;
pub(crate) const SITE_BYTES: [u8; 7] = [
    0x48, 0x8B, 0xB9, 0xC8, 0x27, 0x01, 0x00, // mov rdi, [rcx + 0x127c8]
];
pub(crate) const NEXT_RVA: usize = 0x0248_C2B7;
pub(crate) const NEXT_BYTES: [u8; 10] = [
    0x48, 0x89, 0xCE, // mov rsi, rcx
    0x48, 0x8D, 0x99, 0x80, 0x27, 0x01, 0x00, // lea rbx, [rcx + 0x12780]
];

/// Trampoline stub prefix (43 B) followed by `jmp rel32(NEXT_RVA)`.
/// Clobbers volatile `rax`, `rdx`, and flags only.
pub(crate) const STUB_PREFIX: [u8; 43] = [
    0x48, 0x8B, 0x41, 0x10, //  0: mov rax, [rcx + 0x10]
    0x48, 0x85, 0xC0, //  4: test rax, rax
    0x74, 0x1B, //  7: je .skip (36)
    0x0F, 0x18, 0x48, 0x50, //  9: prefetcht0 [rax + 0x50]
    0x0F, 0x18, 0x88, 0x20, 0x01, 0x00, 0x00, // 13: prefetcht0 [rax + 0x120]
    0x48, 0x8B, 0x90, 0x20, 0x01, 0x00, 0x00, // 20: mov rdx, [rax + 0x120]
    0x48, 0x85, 0xD2, // 27: test rdx, rdx
    0x74, 0x04, // 30: je .skip (36)
    0x0F, 0x18, 0x4A, 0x10, // 32: prefetcht0 [rdx + 0x10]
    // .skip (36):
    0x48, 0x8B, 0xB9, 0xC8, 0x27, 0x01, 0x00, // 36: mov rdi, [rcx + 0x127c8]
];

/// Installs the `0x0248c2b0` entry prefetch trampoline.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise.
    unsafe {
        super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)?;
        super::patch::check_bytes(base, size, NEXT_RVA, &NEXT_BYTES)?;
    }

    let mut stub = [0u8; STUB_PREFIX.len() + 5];
    stub[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + STUB_PREFIX.len(), base + NEXT_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + STUB_PREFIX.len()) as *mut u8, 5);
    }

    let jmp = super::patch::rel_jump(base + SITE_RVA, stub_addr)?;
    let mut patch_bytes = [0x90u8; SITE_BYTES.len()];
    patch_bytes[..5].copy_from_slice(&jmp);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, SITE_RVA, &SITE_BYTES, &patch_bytes)?;
    }
    tracing::info!("peng_cpu entry_prefetch: placed prefetcht0 at 0x0248c2b0");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn entry_prefetch_stub_handles_null_and_valid_ptrs() {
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

        // Append `mov rax, rdi; ret` after STUB_PREFIX to return loaded rdi.
        let mut code = [0u8; STUB_PREFIX.len() + 4];
        code[..STUB_PREFIX.len()].copy_from_slice(&STUB_PREFIX);
        code[STUB_PREFIX.len()..].copy_from_slice(&[0x48, 0x89, 0xF8, 0xC3]);
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };

        let func: unsafe extern "system" fn(*const u8) -> u64 =
            unsafe { std::mem::transmute(page) };

        let mut ctx = vec![0u8; 0x12800];
        ctx[0x127C8..0x127D0].copy_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());

        // Null [rcx + 0x10].
        assert_eq!(unsafe { func(ctx.as_ptr()) }, 0x1234_5678_9ABC_DEF0);

        // Valid [rcx + 0x10] with null [rax + 0x120].
        let mut obj = vec![0u8; 0x200];
        let obj_ptr = obj.as_ptr() as u64;
        ctx[0x10..0x18].copy_from_slice(&obj_ptr.to_le_bytes());
        assert_eq!(unsafe { func(ctx.as_ptr()) }, 0x1234_5678_9ABC_DEF0);

        // Valid [rcx + 0x10] and valid [rax + 0x120].
        let sub = [0u8; 0x40];
        let sub_ptr = sub.as_ptr() as u64;
        obj[0x120..0x128].copy_from_slice(&sub_ptr.to_le_bytes());
        assert_eq!(unsafe { func(ctx.as_ptr()) }, 0x1234_5678_9ABC_DEF0);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
