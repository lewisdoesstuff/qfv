//! uProf-guided test-before-`lock or` patch for GTA 6 visibility bitset update
//! inside `0x04f2ab60` (`0.77 thread-ms/f`, same hot loop as
//! `hot_entity_prefetch` in the untouched `0x04f2aa50` subsystem in IBS #3265).
//!
//! At `0x04f2ad6c..0x04f2ad79`:
//! ```asm
//! shlx    edx, r11d, edx          ; single-bit mask (r11d == 8)
//! mov     rcx, qword ptr [rcx+r9]
//! lock or dword ptr [rcx+rax*4], edx
//! ```
//! Unconditionally executing `lock or` generates an RFO cache-line invalidation
//! across all 14 GTA 6 job workers even when the bit is already set. Checking
//! `test dword ptr [rcx + rax*4], edx; jnz .done` first avoids the locked
//! read-modify-write whenever the bit is already set (same proven win as
//! `peng_cpu::stream::vic_MarkStreamingBitRaw`).
//!
//! Verified 0 internal branch targets into `0x04f2ad6c..0x04f2ad7e`.

pub(crate) const R11_INIT_RVA: usize = 0x04F2_AC43;
pub(crate) const SITE_RVA: usize = 0x04F2_AD71; // `mov rcx,[rcx+r9]; lock or [rcx+rax*4],edx` (8 B)
pub(crate) const RESUME_RVA: usize = 0x04F2_AD79;

/// Exact retail bytes at `0x04f2ac43` (`mov r11d, 8`).
pub(crate) const R11_INIT_BYTES: [u8; 6] = [0x41, 0xBB, 0x08, 0x00, 0x00, 0x00];

/// Exact retail bytes at `0x04f2ad71..0x04f2ad79` (`8 B`).
pub(crate) const SITE_BYTES: [u8; 8] = [
    0x4A, 0x8B, 0x0C, 0x09, // mov rcx, [rcx + r9]
    0xF0, 0x09, 0x14, 0x81, // lock or dword ptr [rcx + rax*4], edx
];

/// Builds the 18-byte test-before-`lock or` trampoline.
pub(crate) fn build_stub(stub_addr: usize, resume_addr: usize) -> Result<Vec<u8>, &'static str> {
    let mut b = Vec::with_capacity(18);
    // mov rcx, qword ptr [rcx + r9]
    b.extend_from_slice(&[0x4A, 0x8B, 0x0C, 0x09]);
    // test dword ptr [rcx + rax*4], edx  (shared read, no RFO!)
    b.extend_from_slice(&[0x85, 0x14, 0x81]);
    // jnz .done (skip lock or when bit already set)
    b.extend_from_slice(&[0x75, 0x04]);
    // lock or dword ptr [rcx + rax*4], edx
    b.extend_from_slice(&[0xF0, 0x09, 0x14, 0x81]);
    // .done: jmp resume_addr
    let jmp = super::patch::rel_jump(stub_addr + b.len(), resume_addr)?;
    b.extend_from_slice(&jmp);
    Ok(b)
}

/// Installs the test-before-`lock or` patch at `0x04f2ad71`.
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
        super::patch::check_bytes(base, size, R11_INIT_RVA, &R11_INIT_BYTES)?;
        super::patch::check_bytes(base, size, SITE_RVA, &SITE_BYTES)?;
    }
    let dummy = build_stub(base + SITE_RVA, base + RESUME_RVA)?;
    let stub_addr = arena.emit_bytes(&dummy)?;
    let real = build_stub(stub_addr, base + RESUME_RVA)?;
    debug_assert_eq!(real.len(), dummy.len());
    unsafe {
        std::ptr::copy_nonoverlapping(real.as_ptr(), stub_addr as *mut u8, real.len());
    }
    let jmp = super::patch::rel_jump(base + SITE_RVA, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &[(SITE_RVA, &jmp)])?;
    }
    tracing::info!(
        "peng_cpu vis_lock_or: installed test-before-lock-or at 0x04f2ad71 in 0x04f2ab60"
    );
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn vis_lock_or_sets_missing_bit_and_preserves_existing_bits() {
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

        let entry_addr = page;
        let stub_addr = page + 0x100;
        let resume_addr = page + 0x200;

        let stub = build_stub(stub_addr, resume_addr).unwrap();
        // Wrapper: fn(table_base: *const *mut u32, slot_off: usize, word_idx: usize, mask: u32)
        let mut entry = vec![
            0x49, 0x89, 0xCA, // mov r10, rcx (table_base)
            0x48, 0x89, 0xD1, // mov rcx, rdx (slot_off)
            0x4C, 0x89, 0xC0, // mov rax, r8  (word_idx)
            0x44, 0x89, 0xCA, // mov edx, r9d (mask)
            0x4D, 0x89, 0xD1, // mov r9, r10  (table_base)
        ];
        entry.extend_from_slice(
            &super::super::patch::rel_jump(entry_addr + entry.len(), stub_addr).unwrap(),
        );
        let resume: [u8; 1] = [0xC3]; // ret

        unsafe {
            std::ptr::copy_nonoverlapping(entry.as_ptr(), entry_addr as *mut u8, entry.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_addr as *mut u8, stub.len());
            std::ptr::copy_nonoverlapping(resume.as_ptr(), resume_addr as *mut u8, 1);
        }

        let func: unsafe extern "system" fn(*const *mut u32, usize, usize, u32) =
            unsafe { std::mem::transmute(entry_addr) };

        let mut words = [0x0000_0001u32, 0x0000_0008u32, 0u32, 0u32];
        let ptrs: [*mut u32; 2] = [std::ptr::null_mut(), words.as_mut_ptr()];

        // Bit not set -> sets bit 3.
        unsafe { func(ptrs.as_ptr(), 8, 0, 1 << 3) };
        assert_eq!(words[0], 0x0000_0009);

        // Bit already set -> skips lock or, value unchanged.
        unsafe { func(ptrs.as_ptr(), 8, 1, 1 << 3) };
        assert_eq!(words[1], 0x0000_0008);

        // Mask 0 -> no-op.
        unsafe { func(ptrs.as_ptr(), 8, 2, 0) };
        assert_eq!(words[2], 0);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
