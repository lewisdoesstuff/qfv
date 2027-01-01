//! uProf-guided shrink-wrapped early-out for GTA 6 5RT leaf `0x04e4af00`
//! (`1,187` 5RT ops in IBS #3265, critical path `L`).
//!
//! Retail unconditionally pushes all 8 callee-saved GPRs (`r15..rbx`), reserves
//! `sub rsp, 0x58`, and saves `xmm6` before immediately checking
//! `test r9, r9; je 0x04e4b443` (void early-out returning immediately).
//!
//! We replace the first 10 bytes of `0x04e4af00..0x04e4af1f` (`31 B`) with:
//! `test r9, r9; jne rel32(cold_stub); ret` (+ NOP padding).
//! On `r9 == 0`, it returns immediately with ZERO stack allocation, ZERO GPR
//! pushes/pops, and ZERO XMM save/restore. When `r9 != 0`, `cold_stub` runs the
//! exact original 22-byte prologue and jumps straight to `0x04e4af1f`.
//!
//! Verified 0 internal branch targets into `0x04e4af00..0x04e4af1f` across the
//! function (`0x04e4af00..0x04e4b69e`).

pub(crate) const FN_START: usize = 0x04E4_AF00;
pub(crate) const RESUME_RVA: usize = 0x04E4_AF1F;

/// Exact original bytes of `0x04e4af00..0x04e4af1f` (`31 B`).
pub(crate) const ENTRY_ORIGINAL: [u8; 31] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58,
    0xC5, 0xF9, 0x7F, 0x74, 0x24, 0x40, 0x4D, 0x85, 0xC9, 0x0F, 0x84, 0x24, 0x05, 0x00, 0x00,
];

/// Exact original prologue bytes before `test r9, r9` (`22 B`).
pub(crate) const PROLOGUE_ONLY: [u8; 22] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58,
    0xC5, 0xF9, 0x7F, 0x74, 0x24, 0x40,
];

/// Builds the 10-byte shrink-wrapped entry (`test r9, r9; jne cold_stub; ret`).
pub(crate) fn build_entry(entry_addr: usize, cold_stub: usize) -> Result<[u8; 10], &'static str> {
    let mut out = [0u8; 10];
    // test r9, r9 (3 B)
    out[0..3].copy_from_slice(&[0x4D, 0x85, 0xC9]);
    // jne rel32 (6 B at offset 3..9, next IP = entry_addr + 9)
    let disp = i32::try_from(cold_stub as i64 - (entry_addr as i64 + 9))
        .map_err(|_| "cold stub rel32 out of range")?;
    out[3..5].copy_from_slice(&[0x0F, 0x85]);
    out[5..9].copy_from_slice(&disp.to_le_bytes());
    // ret (1 B)
    out[9] = 0xC3;
    Ok(out)
}

/// Installs the shrink-wrapped `r9 == 0` early-out at `0x04e4af00`.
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
        super::patch::check_bytes(base, size, FN_START, &ENTRY_ORIGINAL)?;
    }

    let mut stub = [0u8; PROLOGUE_ONLY.len() + 5];
    stub[..PROLOGUE_ONLY.len()].copy_from_slice(&PROLOGUE_ONLY);
    let stub_addr = arena.emit_bytes(&stub)?;
    let jmp_off = PROLOGUE_ONLY.len();
    let jmp_bytes = super::patch::rel_jump(stub_addr + jmp_off, base + RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(jmp_bytes.as_ptr(), (stub_addr + jmp_off) as *mut u8, 5);
    }

    let new_entry = build_entry(base + FN_START, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(base, size, &[(FN_START, &new_entry)])?;
    }
    tracing::info!("peng_cpu early_out_r9: shrink-wrapped 0x04e4af00 r9==0 early-out");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn early_out_r9_skips_prologue_on_null_and_preserves_abi_on_non_null() {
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
        let resume_addr = page + 0x200;

        // Synthetic resume tail: writes r9 to [rcx], then restores xmm6 + rsp + rbx..r15.
        let resume_tail: [u8; 25] = [
            0x4C, 0x89, 0x09, // mov [rcx], r9
            0xC5, 0xF8, 0x28, 0x74, 0x24, 0x40, // vmovaps xmm6, [rsp + 0x40]
            0x48, 0x83, 0xC4, 0x58, // add rsp, 0x58
            0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, // pops
        ];
        let mut tail_with_ret = [0u8; 26];
        tail_with_ret[..25].copy_from_slice(&resume_tail);
        tail_with_ret[25] = 0xC3; // ret

        let mut cold = [0u8; PROLOGUE_ONLY.len() + 5];
        cold[..PROLOGUE_ONLY.len()].copy_from_slice(&PROLOGUE_ONLY);
        let jmp =
            super::super::patch::rel_jump(cold_addr + PROLOGUE_ONLY.len(), resume_addr).unwrap();
        cold[PROLOGUE_ONLY.len()..].copy_from_slice(&jmp);

        let entry = build_entry(fn_addr, cold_addr).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(entry.as_ptr(), fn_addr as *mut u8, entry.len());
            std::ptr::copy_nonoverlapping(cold.as_ptr(), cold_addr as *mut u8, cold.len());
            std::ptr::copy_nonoverlapping(
                tail_with_ret.as_ptr(),
                resume_addr as *mut u8,
                tail_with_ret.len(),
            );
        }

        let func: unsafe extern "system" fn(*mut u64, u64, u64, u64) =
            unsafe { std::mem::transmute(fn_addr) };

        let mut slot = 0xCAFE_BABEu64;
        // r9 == 0 -> immediate return, [rcx] untouched.
        unsafe { func(&mut slot, 1, 2, 0) };
        assert_eq!(slot, 0xCAFE_BABE);

        // r9 != 0 -> cold stub runs original prologue and writes r9 to [rcx].
        unsafe { func(&mut slot, 1, 2, 0x1122_3344_5566_7788) };
        assert_eq!(slot, 0x1122_3344_5566_7788);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
