//! uProf-guided shrink-wrapped leaf fast path for GTA 6 `0x04f80240..0x04f802bc`
//! (`124 B`, `764` ops in IBS #3265, **100% on 5RT `L`**).
//!
//! Retail unconditionally pushes `rsi, rdi, rbx` and reserves `sub rsp, 0x20`
//! on entry even though the `[rcx + 0x47a00] == 0` fast path (taken 99.9%+)
//! is a pure leaf that never calls anything or touches `rsi/rdi/rbx`.
//!
//! We move the prologue/epilogue into a cold trampoline stub for the rare
//! `rax != 0` call to `0x04da9f50`, keeping `0x04f8025e..0x04f80298` (including
//! all 3 RIP-relative globals) completely untouched!

pub(crate) const FN_START: usize = 0x04F8_0240;
pub(crate) const COLD_CALL_RVA: usize = 0x04DA_9F50;
pub(crate) const TAIL_RESUME_RVA: usize = 0x04F8_025E;

/// Exact original bytes of `0x04f80240..0x04f8025e` (`30 B`).
pub(crate) const PROLOGUE_ORIGINAL: [u8; 30] = [
    0x56, // push rsi
    0x57, // push rdi
    0x53, // push rbx
    0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
    0x48, 0x8B, 0x81, 0x00, 0x7A, 0x04, 0x00, // mov rax, [rcx + 0x47a00]
    0x48, 0xC7, 0x81, 0x00, 0x7A, 0x04, 0x00, 0x00, 0x00, 0x00,
    0x00, // mov qword [rcx + 0x47a00], 0
    0x48, 0x85, 0xC0, // test rax, rax
    0x75, 0x42, // jne 0x04f802a0
];

/// Exact original bytes of `0x04f80298..0x04f802a0` (`8 B`).
pub(crate) const EPILOGUE_RVA: usize = 0x04F8_0298;
pub(crate) const EPILOGUE_ORIGINAL: [u8; 8] = [
    0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
    0x5B, // pop rbx
    0x5F, // pop rdi
    0x5E, // pop rsi
    0xC3, // ret
];

/// Fast-path replacement epilogue: single `ret` + 7× NOP (`8 B`).
pub(crate) const EPILOGUE_LEAF: [u8; 8] = [0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];

/// Cold-path stub prefix before `call rel32(0x04da9f50)`.
pub(crate) const COLD_STUB_PREFIX: [u8; 19] = [
    0x56, // push rsi
    0x57, // push rdi
    0x53, // push rbx
    0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
    0x48, 0x89, 0xD7, // mov rdi, rdx
    0x48, 0x89, 0xC2, // mov rdx, rax
    0x48, 0x89, 0xCE, // mov rsi, rcx
    0x44, 0x89, 0xC3, // mov ebx, r8d
];

/// Cold-path stub middle between `call rel32` and `jmp rel32(TAIL_RESUME_RVA)`.
pub(crate) const COLD_STUB_MID: [u8; 16] = [
    0x48, 0x89, 0xFA, // mov rdx, rdi
    0x41, 0x89, 0xD8, // mov r8d, ebx
    0x48, 0x89, 0xF1, // mov rcx, rsi
    0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
    0x5B, // pop rbx
    0x5F, // pop rdi
    0x5E, // pop rsi
];

/// Builds the 30-byte shrink-wrapped prologue jumping to `cold_stub` on `rax != 0`.
pub(crate) fn build_prologue(
    entry_addr: usize,
    cold_stub: usize,
) -> Result<[u8; 30], &'static str> {
    let mut out = [0x90u8; 30];
    // mov rax, [rcx + 0x47a00] (7 B)
    out[0..7].copy_from_slice(&[0x48, 0x8B, 0x81, 0x00, 0x7A, 0x04, 0x00]);
    // mov qword [rcx + 0x47a00], 0 (11 B)
    out[7..18].copy_from_slice(&[
        0x48, 0xC7, 0x81, 0x00, 0x7A, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    // test rax, rax (3 B)
    out[18..21].copy_from_slice(&[0x48, 0x85, 0xC0]);
    // jne rel32 (6 B at offset 21..27, next IP = entry_addr + 27)
    let disp = i32::try_from(cold_stub as i64 - (entry_addr as i64 + 27))
        .map_err(|_| "cold stub rel32 out of range")?;
    out[21..23].copy_from_slice(&[0x0F, 0x85]);
    out[23..27].copy_from_slice(&disp.to_le_bytes());
    // 3-byte NOP (0x04f8025b..0x04f8025e)
    out[27..30].copy_from_slice(&[0x0F, 0x1F, 0x00]);
    Ok(out)
}

/// Installs the shrink-wrapped leaf fast path at `0x04f80240`.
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
        super::patch::check_bytes(base, size, FN_START, &PROLOGUE_ORIGINAL)?;
        super::patch::check_bytes(base, size, EPILOGUE_RVA, &EPILOGUE_ORIGINAL)?;
    }

    let mut stub = [0u8; COLD_STUB_PREFIX.len() + 5 + COLD_STUB_MID.len() + 5];
    stub[..COLD_STUB_PREFIX.len()].copy_from_slice(&COLD_STUB_PREFIX);
    let call_off = COLD_STUB_PREFIX.len();
    let mid_off = call_off + 5;
    let jmp_off = mid_off + COLD_STUB_MID.len();
    stub[mid_off..jmp_off].copy_from_slice(&COLD_STUB_MID);

    let stub_addr = arena.emit_bytes(&stub)?;
    let call_bytes = super::patch::rel_call(stub_addr + call_off, base + COLD_CALL_RVA)?;
    let jmp_bytes = super::patch::rel_jump(stub_addr + jmp_off, base + TAIL_RESUME_RVA)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(call_bytes.as_ptr(), (stub_addr + call_off) as *mut u8, 5);
        std::ptr::copy_nonoverlapping(jmp_bytes.as_ptr(), (stub_addr + jmp_off) as *mut u8, 5);
    }

    let new_prologue = build_prologue(base + FN_START, stub_addr)?;
    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_group(
            base,
            size,
            &[(FN_START, &new_prologue), (EPILOGUE_RVA, &EPILOGUE_LEAF)],
        )?;
    }
    tracing::info!("peng_cpu shrink_wrap_leaf: shrink-wrapped 0x04f80240 fast path");
    Ok(())
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COLD_CTX: AtomicU64 = AtomicU64::new(0);
    static COLD_VAL: AtomicU64 = AtomicU64::new(0);

    unsafe extern "system" fn mock_cold_call(ctx: *mut u8, val: u64) {
        COLD_CTX.store(ctx as u64, Ordering::Relaxed);
        COLD_VAL.store(val, Ordering::Relaxed);
    }

    #[test]
    fn shrink_wrap_leaf_executes_fast_and_cold_paths_with_abi_intact() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // Allocate a tiny RWX page for our synthetic function + cold stub.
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
        let tail_addr = fn_addr + 30;

        // Build fast-path tail: write rdx to [rcx+0xda40], r8d to [rcx+0xda60], or [rcx+0x24], 0x10, then leaf ret.
        let tail: [u8; 29] = [
            0x44, 0x89, 0xC0, // mov eax, r8d
            0x48, 0x89, 0x91, 0x40, 0xDA, 0x00, 0x00, // mov [rcx + 0xda40], rdx
            0x48, 0x89, 0x81, 0x60, 0xDA, 0x00, 0x00, // mov [rcx + 0xda60], rax
            0x80, 0x49, 0x24, 0x10, // or byte [rcx + 0x24], 0x10
            0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        let prologue = build_prologue(fn_addr, cold_addr).unwrap();

        let mut cold = [0u8; COLD_STUB_PREFIX.len() + 14 + COLD_STUB_MID.len() + 5];
        // Use indirect call via mov rax, imm64; call rax inside test since mock may be >2GB away.
        cold[..COLD_STUB_PREFIX.len()].copy_from_slice(&COLD_STUB_PREFIX);
        let call_off = COLD_STUB_PREFIX.len();
        let target = mock_cold_call as *const () as u64;
        cold[call_off..call_off + 2].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        cold[call_off + 2..call_off + 10].copy_from_slice(&target.to_le_bytes());
        cold[call_off + 10..call_off + 12].copy_from_slice(&[0xFF, 0xD0]); // call rax
        cold[call_off + 12..call_off + 14].copy_from_slice(&[0x90, 0x90]);
        let mid_off = call_off + 14;
        let jmp_off = mid_off + COLD_STUB_MID.len();
        cold[mid_off..jmp_off].copy_from_slice(&COLD_STUB_MID);
        let jmp = super::super::patch::rel_jump(cold_addr + jmp_off, tail_addr).unwrap();
        cold[jmp_off..jmp_off + 5].copy_from_slice(&jmp);

        unsafe {
            std::ptr::copy_nonoverlapping(prologue.as_ptr(), fn_addr as *mut u8, prologue.len());
            std::ptr::copy_nonoverlapping(tail.as_ptr(), tail_addr as *mut u8, tail.len());
            std::ptr::copy_nonoverlapping(cold.as_ptr(), cold_addr as *mut u8, cold.len());
        }

        let func: unsafe extern "system" fn(*mut u8, u64, u32) =
            unsafe { std::mem::transmute(fn_addr) };
        let mut ctx = vec![0u8; 0x48000];

        // Fast path: [ctx + 0x47a00] == 0.
        COLD_VAL.store(0, Ordering::Relaxed);
        unsafe { func(ctx.as_mut_ptr(), 0x1122_3344_5566_7788, 0x99AA_BBCC) };
        assert_eq!(COLD_VAL.load(Ordering::Relaxed), 0);
        assert_eq!(
            u64::from_le_bytes(ctx[0xDA40..0xDA48].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(
            u64::from_le_bytes(ctx[0xDA60..0xDA68].try_into().unwrap()),
            0x99AA_BBCC
        );
        assert_eq!(ctx[0x24], 0x10);

        // Cold path: [ctx + 0x47a00] != 0.
        ctx[0x47A00..0x47A08].copy_from_slice(&0xDEAD_BEEF_CAFE_0001u64.to_le_bytes());
        ctx[0x24] = 0;
        unsafe { func(ctx.as_mut_ptr(), 0x0102_0304_0506_0708, 0x0F0E_0D0C) };
        assert_eq!(COLD_CTX.load(Ordering::Relaxed), ctx.as_ptr() as u64);
        assert_eq!(COLD_VAL.load(Ordering::Relaxed), 0xDEAD_BEEF_CAFE_0001);
        assert_eq!(
            u64::from_le_bytes(ctx[0x47A00..0x47A08].try_into().unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(ctx[0xDA40..0xDA48].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
        assert_eq!(
            u64::from_le_bytes(ctx[0xDA60..0xDA68].try_into().unwrap()),
            0x0F0E_0D0C
        );
        assert_eq!(ctx[0x24], 0x10);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
