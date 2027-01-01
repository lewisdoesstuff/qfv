//! uProf-guided 5RT (`L` critical path) software `prefetcht0` patch for
//! GTA 6 `0x00040120..0x000402b7` (`928` ops, 100% 5RT) and its immediate
//! callee `0x04ebd630` (`204` ops at entry `0x04ebd651`, 100% 5RT).
//!
//! In `0x00040120`, **79.5% (`738/928` ops)** stalls on three sequential
//! pointer loads separated by helper calls:
//! 1. `0x000401b8: mov r12, [r15 + rax*8 + 0x50]` -> `0x000401bd: test r12, r12` (`394` ops)
//! 2. `0x00040206: movzx r15d, word [r12 + 8]` -> `0x0004020c: test r15, r15` (`209` ops)
//! 3. `0x0004021e: mov r13, [rax + rbp*8]` -> `0x00040222: test r13, r13` (`135` ops),
//!    then `0x0004028d: call 0x04ebd630` immediately reads `[r13 + 0x34]` (`204` ops at `0x04ebd651`)!
//!
//! Three minimal trampolines prefetch each cacheline before the preceding call
//! (zero branch targets into any overwritten range, verified via Capstone):
//! - Site 1 (`0x00040140`, 7 B): bounds-checked `prefetcht0 [r15 + r10*8 + 0x50]`
//!   using dead volatile `r10` before `0x5567a10`/`0x4efbd20`.
//! - Site 2 (`0x000401c6`, 11 B): `prefetcht0 [r12]` (non-null checked) before
//!   `call 0x4e65310` — brings both `[r12]` and `[r12 + 8]` into L1.
//! - Site 3 (`0x00040227`, 7 B): `prefetcht0 [r13]` (non-null checked, same
//!   64 B cacheline as `[r13 + 0x34]` and `[r13 + 0x36]`) before `call 0x13ef90`.

// Site 1: 0x00040140..0x00040147 (7 B)
pub(crate) const S1_RVA: usize = 0x0004_0140;
pub(crate) const S1_BYTES: [u8; 7] = [
    0x49, 0x89, 0xCF, // mov r15, rcx
    0x48, 0x8B, 0x48, 0x68, // mov rcx, [rax + 0x68]
];
pub(crate) const S1_NEXT_RVA: usize = S1_RVA + S1_BYTES.len();
pub(crate) const S1_STUB_PREFIX: [u8; 27] = [
    0x49, 0x89, 0xCF, //  0: mov r15, rcx
    0x44, 0x8B, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, //  3: mov r10d, [rsp + 0xe0]
    0x41, 0x83, 0xFA, 0x03, // 11: cmp r10d, 3
    0x77, 0x06, // 15: ja +6 -> 23
    0x43, 0x0F, 0x18, 0x4C, 0xD7, 0x50, // 17: prefetcht0 [r15 + r10*8 + 0x50]
    0x48, 0x8B, 0x48, 0x68, // 23: mov rcx, [rax + 0x68]
];

// Site 2: 0x000401c6..0x000401d1 (11 B)
pub(crate) const S2_RVA: usize = 0x0004_01C6;
pub(crate) const S2_BYTES: [u8; 11] = [
    0x49, 0x8B, 0x47, 0x10, // mov rax, [r15 + 0x10]
    0x8B, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, // mov edx, [rsp + 0xe0]
];
pub(crate) const S2_NEXT_RVA: usize = S2_RVA + S2_BYTES.len();
pub(crate) const S2_STUB_PREFIX: [u8; 16] = [
    0x41, 0x0F, 0x18, 0x0C, 0x24, //  0: prefetcht0 [r12]
    0x49, 0x8B, 0x47, 0x10, //  5: mov rax, [r15 + 0x10]
    0x8B, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00, //  9: mov edx, [rsp + 0xe0]
];

// Site 3: 0x00040227..0x0004022e (7 B)
pub(crate) const S3_RVA: usize = 0x0004_0227;
pub(crate) const S3_BYTES: [u8; 7] = [
    0x8B, 0x84, 0x24, 0xE0, 0x00, 0x00, 0x00, // mov eax, [rsp + 0xe0]
];
pub(crate) const S3_NEXT_RVA: usize = S3_RVA + S3_BYTES.len();
pub(crate) const S3_STUB_PREFIX: [u8; 12] = [
    0x41, 0x0F, 0x18, 0x45, 0x00, //  0: prefetcht0 [r13]
    0x8B, 0x84, 0x24, 0xE0, 0x00, 0x00, 0x00, //  5: mov eax, [rsp + 0xe0]
];

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn emit_trampoline(
    base: usize,
    arena: &mut super::patch::Arena,
    prefix: &[u8],
    next_rva: usize,
) -> Result<usize, &'static str> {
    let mut stub = Vec::with_capacity(prefix.len() + 5);
    stub.extend_from_slice(prefix);
    stub.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    let stub_addr = arena.emit_bytes(&stub)?;
    let back = super::patch::rel_jump(stub_addr + prefix.len(), base + next_rva)?;
    // SAFETY: `arena` is writable before `seal()`.
    unsafe {
        std::ptr::copy_nonoverlapping(back.as_ptr(), (stub_addr + prefix.len()) as *mut u8, 5);
    }
    Ok(stub_addr)
}

/// Verifies local-site bytes and installs all three `prefetcht0` trampolines
/// inside `0x00040120`.
///
/// # Safety
/// The retail image is mapped at `base` for `size` bytes and no title thread runs yet.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(
    base: usize,
    size: usize,
    arena: &mut super::patch::Arena,
) -> Result<(), &'static str> {
    // SAFETY: caller's promise; verify all three sites before modifying any.
    unsafe {
        super::patch::check_bytes(base, size, S1_RVA, &S1_BYTES)?;
        super::patch::check_bytes(base, size, S2_RVA, &S2_BYTES)?;
        super::patch::check_bytes(base, size, S3_RVA, &S3_BYTES)?;
    }

    let s1_addr = unsafe { emit_trampoline(base, arena, &S1_STUB_PREFIX, S1_NEXT_RVA)? };
    let s2_addr = unsafe { emit_trampoline(base, arena, &S2_STUB_PREFIX, S2_NEXT_RVA)? };
    let s3_addr = unsafe { emit_trampoline(base, arena, &S3_STUB_PREFIX, S3_NEXT_RVA)? };

    let mut p1 = [0x90u8; S1_BYTES.len()];
    p1[..5].copy_from_slice(&super::patch::rel_jump(base + S1_RVA, s1_addr)?);
    let mut p2 = [0x90u8; S2_BYTES.len()];
    p2[..5].copy_from_slice(&super::patch::rel_jump(base + S2_RVA, s2_addr)?);
    let mut p3 = [0x90u8; S3_BYTES.len()];
    p3[..5].copy_from_slice(&super::patch::rel_jump(base + S3_RVA, s3_addr)?);

    // SAFETY: verified above; no title thread runs yet.
    unsafe {
        super::patch::write_in_place(base, size, S1_RVA, &S1_BYTES, &p1)?;
        super::patch::write_in_place(base, size, S2_RVA, &S2_BYTES, &p2)?;
        super::patch::write_in_place(base, size, S3_RVA, &S3_BYTES, &p3)?;
    }
    tracing::info!(
        "peng_cpu draw_slot_prefetch: placed 3 prefetcht0 trampolines in 0x00040120 (0x40140, 0x401c6, 0x40227)"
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
    fn draw_slot_prefetch_s1_bounds_check_and_loads() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // Wrapper: rcx = ctx (for rcx), rdx = rax_ptr, r8d = slot_idx, r9 = out_r15_ptr.
        // Allocates 0x100 stack, stores r8d at [rsp+0xe0], sets rax=rdx, runs S1_STUB_PREFIX,
        // stores r15 to [r9], returns rcx in rax.
        let mut code = Vec::with_capacity(128);
        code.extend_from_slice(&[0x41, 0x57]); // push r15
        code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00]); // sub rsp, 0x100
        code.extend_from_slice(&[0x44, 0x89, 0x84, 0x24, 0xE0, 0x00, 0x00, 0x00]); // mov [rsp+0xe0], r8d
        code.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
        code.extend_from_slice(&S1_STUB_PREFIX);
        code.extend_from_slice(&[0x4D, 0x89, 0x39]); // mov [r9], r15
        code.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx
        code.extend_from_slice(&[0x48, 0x81, 0xC4, 0x00, 0x01, 0x00, 0x00]); // add rsp, 0x100
        code.extend_from_slice(&[0x41, 0x5F, 0xC3]); // pop r15; ret

        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };
        let f: unsafe extern "system" fn(*const u8, *const u8, u32, *mut usize) -> u64 =
            unsafe { std::mem::transmute(page) };

        let ctx = [0u8; 0x100];
        let mut obj = [0u8; 0x100];
        obj[0x68..0x70].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());

        for idx in [0u32, 1, 2, 3, 4, u32::MAX] {
            let mut out_r15 = 0usize;
            let got_rcx = unsafe { f(ctx.as_ptr(), obj.as_ptr(), idx, &mut out_r15) };
            assert_eq!(got_rcx, 0xDEAD_BEEF_CAFE_BABE, "idx={idx}");
            assert_eq!(out_r15, ctx.as_ptr() as usize, "idx={idx}");
        }

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn draw_slot_prefetch_s2_and_s3_execute_cleanly() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(page, 0);

        // S2 wrapper: rcx = r12, rdx = r15, r8d = slot_idx, r9 = out_edx_ptr -> returns rax.
        let mut code2 = Vec::with_capacity(96);
        code2.extend_from_slice(&[0x41, 0x54, 0x41, 0x57]); // push r12; push r15
        code2.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00]); // sub rsp, 0x100
        code2.extend_from_slice(&[0x49, 0x89, 0xCC]); // mov r12, rcx
        code2.extend_from_slice(&[0x49, 0x89, 0xD7]); // mov r15, rdx
        code2.extend_from_slice(&[0x44, 0x89, 0x84, 0x24, 0xE0, 0x00, 0x00, 0x00]); // mov [rsp+0xe0], r8d
        code2.extend_from_slice(&S2_STUB_PREFIX);
        code2.extend_from_slice(&[0x41, 0x89, 0x11]); // mov [r9], edx
        code2.extend_from_slice(&[0x48, 0x81, 0xC4, 0x00, 0x01, 0x00, 0x00]); // add rsp, 0x100
        code2.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5C, 0xC3]); // pop r15; pop r12; ret

        // S3 wrapper: rcx = r13, edx = slot_idx -> returns eax.
        let mut code3 = Vec::with_capacity(64);
        code3.extend_from_slice(&[0x41, 0x55]); // push r13
        code3.extend_from_slice(&[0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00]); // sub rsp, 0x100
        code3.extend_from_slice(&[0x49, 0x89, 0xCD]); // mov r13, rcx
        code3.extend_from_slice(&[0x89, 0x94, 0x24, 0xE0, 0x00, 0x00, 0x00]); // mov [rsp+0xe0], edx
        code3.extend_from_slice(&S3_STUB_PREFIX);
        code3.extend_from_slice(&[0x48, 0x81, 0xC4, 0x00, 0x01, 0x00, 0x00]); // add rsp, 0x100
        code3.extend_from_slice(&[0x41, 0x5D, 0xC3]); // pop r13; ret

        let off3 = 256;
        unsafe {
            std::ptr::copy_nonoverlapping(code2.as_ptr(), page as *mut u8, code2.len());
            std::ptr::copy_nonoverlapping(code3.as_ptr(), (page + off3) as *mut u8, code3.len());
        }
        let f2: unsafe extern "system" fn(*const u8, *const u8, u32, *mut u32) -> u64 =
            unsafe { std::mem::transmute(page) };
        let f3: unsafe extern "system" fn(*const u8, u32) -> u32 =
            unsafe { std::mem::transmute(page + off3) };

        let buf = [0u8; 0x80];
        let mut r15_buf = [0u8; 0x40];
        r15_buf[0x10..0x18].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

        let mut got_edx = 0u32;
        let got_rax = unsafe { f2(buf.as_ptr(), r15_buf.as_ptr(), 2, &mut got_edx) };
        assert_eq!(got_rax, 0x1122_3344_5566_7788);
        assert_eq!(got_edx, 2);

        let got_eax = unsafe { f3(buf.as_ptr(), 3) };
        assert_eq!(got_eax, 3);

        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }
}
