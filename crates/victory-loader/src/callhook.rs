//! Minimal, exact-prologue-verified x86-64 entry hooks and detours in the
//! title's code.
//!
//! Ported from `proneon/Vertex` (`engine/crates/larp-loader/src/callhook.rs`,
//! GPL-3.0-or-later) and trimmed to exact, position-independent prologues so
//! no disassembler dependency is needed. Every hook verifies the target bytes
//! verbatim before writing anything and refuses cleanly on mismatch.

#[cfg(windows)]
use anyhow::{Result, bail};

/// Saved volatile registers and return slot passed to a [`Before`] hook.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub rflags: u64,
    pub ret: u64,
}

/// Called on entry to a hooked function before its prologue runs.
pub type Before = unsafe extern "C" fn(*mut Regs);

/// Called when a function whose return an [`after_stub`] took returns:
/// its `rax`, and the slot to write the real return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Whether `code` (5 bytes at address `site`) is `call target`.
#[must_use]
pub fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]])))
            as usize
            == target
}

/// Encodes a 32-bit PC-relative displacement from `from_end` to `to`.
#[must_use]
pub fn rel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
    let rel = to as i128 - from_end as i128;
    i32::try_from(rel).ok().map(i32::to_le_bytes)
}

/// Builds the position-independent entry thunk: saves volatile GPRs, flags,
/// and `xmm0..=xmm5`; calls `before(&Regs)`; restores everything; executes the
/// replaced prologue bytes; and jumps to `resume`.
#[must_use]
pub fn before_thunk(before: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut c = vec![
        0x9C, // pushfq
        0x50, // push rax
        0x51, // push rcx
        0x52, // push rdx
        0x41, 0x50, // push r8
        0x41, 0x51, // push r9
        0x41, 0x52, // push r10
        0x41, 0x53, // push r11
    ];
    // At entry rsp%16==8; after 8 pushes rsp%16==8; sub 0x88 -> rsp%16==0.
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]);
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x7F, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]);
    }
    c.extend([0x48, 0x8D, 0x8C, 0x24, 0x88, 0, 0, 0]); // lea rcx, [rsp+0x88]
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x6F, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]);
    }
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([
        0x41, 0x5B, // pop r11
        0x41, 0x5A, // pop r10
        0x41, 0x59, // pop r9
        0x41, 0x58, // pop r8
        0x5A, // pop rdx
        0x59, // pop rcx
        0x58, // pop rax
        0x9D, // popfq
    ]);
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip+0]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// Builds the return stub that receives control when a [`Before`] hook
/// replaces [`Regs::ret`]. Calls `after(rax, &real_ret_slot)`, preserves
/// `rax` and `xmm0`, and returns to `*real_ret_slot`.
#[must_use]
pub fn after_code(after: usize) -> Vec<u8> {
    // On entry via `ret`, rsp%16==0 -> sub 8 (8) -> push rax (0) -> sub 0x30 (0).
    let mut c = vec![0x48, 0x83, 0xEC, 0x08, 0x50, 0x48, 0x83, 0xEC, 0x30];
    c.extend([0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x20]); // movdqu [rsp+0x20], xmm0
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x54, 0x24, 0x38]); // mov rcx, rax; lea rdx, [rsp+0x38]
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20]); // movdqu xmm0, [rsp+0x20]
    c.extend([0x48, 0x83, 0xC4, 0x30, 0x58, 0xC3]); // add rsp,0x30; pop rax; ret
    c
}

#[cfg(windows)]
mod win {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::*;

    fn place_at(page: usize, code: &[u8]) -> Result<usize> {
        if code.len() > 4096 {
            bail!("callhook: thunk too large ({} bytes)", code.len());
        }
        let ptr = page as *mut u8;
        // SAFETY: `page` is a fresh writable 4 KiB page allocated by `crate::tls::near`.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        let mut old = 0u32;
        // SAFETY: marks our newly populated code page execute-read.
        if unsafe { VirtualProtect(ptr.cast(), 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
            bail!(
                "callhook: VirtualProtect(thunk) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: flushes instruction cache for our newly generated code.
        unsafe { FlushInstructionCache(GetCurrentProcess(), ptr.cast(), code.len()) };
        Ok(page)
    }

    unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<()> {
        let mut old = 0u32;
        // SAFETY: caller guarantees `at..at+bytes.len()` is mapped code with no thread executing it.
        if unsafe { VirtualProtect(at as *mut _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) }
            == 0
        {
            bail!(
                "callhook: VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now; restore previous protection and flush I-cache.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            VirtualProtect(at as *mut _, bytes.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
        }
        Ok(())
    }

    /// Writes a pointer-sized slot (e.g. a `.rdata` function pointer table
    /// entry) by temporarily marking its page writable and restoring the old
    /// protection afterwards.
    ///
    /// # Safety
    /// `slot` must be an aligned, mapped pointer-sized address in the title
    /// image with no title thread running yet.
    pub unsafe fn write_slot(slot: usize, value: usize) -> Result<()> {
        let mut old = 0u32;
        // SAFETY: caller guarantees `slot` is mapped in the title image.
        if unsafe {
            VirtualProtect(
                slot as *mut _,
                size_of::<usize>(),
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
                &mut old,
            )
        } == 0
        {
            bail!(
                "callhook: VirtualProtect(slot {slot:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: page is writable now; restore original protection.
        unsafe {
            (slot as *mut usize).write(value);
            VirtualProtect(slot as *mut _, size_of::<usize>(), old, &mut old);
        }
        Ok(())
    }

    /// Allocates an executable return stub calling `after`.
    pub fn after_stub(after: After) -> Result<usize> {
        let code = after_code(after as usize);
        let page = unsafe {
            windows_sys::Win32::System::Memory::VirtualAlloc(
                std::ptr::null(),
                4096,
                windows_sys::Win32::System::Memory::MEM_COMMIT
                    | windows_sys::Win32::System::Memory::MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            )
        };
        if page.is_null() {
            bail!("callhook: VirtualAlloc(after_stub) failed");
        }
        place_at(page as usize, &code)
    }

    /// Hooks a function entry whose first bytes match `prologue` (must be
    /// position-independent and at least 5 bytes long). Runs `before(&Regs)`
    /// before executing `prologue` and resuming at `entry + prologue.len()`.
    ///
    /// # Safety
    /// `entry` is mapped title code that no thread is executing yet, and no
    /// code jumps into the middle of `prologue`.
    pub unsafe fn hook_entry(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
        if prologue.len() < 5 {
            bail!(
                "callhook: prologue for {entry:#x} is {} bytes (< 5)",
                prologue.len()
            );
        }
        // SAFETY: caller guarantees `entry` is mapped readable title code.
        let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
        if found != prologue {
            bail!("callhook: bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
        }
        let resume = entry + prologue.len();
        let page = crate::tls::near(entry, 0, 4096)? as usize;
        let thunk = place_at(page, &before_thunk(before as usize, prologue, resume))?;
        let disp = rel32(entry + 5, thunk)
            .ok_or_else(|| anyhow::anyhow!("callhook: thunk out of rel32 reach of {entry:#x}"))?;
        let mut jump = Vec::with_capacity(prologue.len());
        jump.push(0xE9);
        jump.extend(disp);
        jump.resize(prologue.len(), 0x90);
        // SAFETY: caller's contract.
        unsafe { write_code(entry, &jump) }
    }

    /// Detours a function entry whose first bytes match `prologue` (must be
    /// position-independent and at least 5 bytes long) to `hook_fn`. Writes
    /// the callable trampoline address into `original_out` before patching.
    ///
    /// # Safety
    /// `entry` is mapped title code that no thread is executing yet, and no
    /// code jumps into the middle of `prologue`.
    pub unsafe fn detour(
        entry: usize,
        prologue: &[u8],
        hook_fn: usize,
        original_out: &AtomicUsize,
    ) -> Result<()> {
        if prologue.len() < 5 {
            bail!(
                "callhook: prologue for {entry:#x} is {} bytes (< 5)",
                prologue.len()
            );
        }
        // SAFETY: caller guarantees `entry` is mapped readable title code.
        let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
        if found != prologue {
            bail!("callhook: bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
        }
        let resume = entry + prologue.len();
        let page = crate::tls::near(entry, 0, 4096)? as usize;
        // Layout on `page`:
        //   +0x00: relay stub `jmp [rip+0]; dq hook_fn` (14 bytes)
        //   +0x20: trampoline `<prologue>; jmp [rip+0]; dq resume`
        let mut buf = vec![0u8; 0x20 + prologue.len() + 14];
        buf[0..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        buf[6..14].copy_from_slice(&(hook_fn as u64).to_le_bytes());
        let tramp_off = 0x20;
        buf[tramp_off..tramp_off + prologue.len()].copy_from_slice(prologue);
        let jmp_off = tramp_off + prologue.len();
        buf[jmp_off..jmp_off + 6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        buf[jmp_off + 6..jmp_off + 14].copy_from_slice(&(resume as u64).to_le_bytes());
        let base = place_at(page, &buf)?;
        original_out.store(base + tramp_off, Ordering::Release);
        let disp = rel32(entry + 5, base)
            .ok_or_else(|| anyhow::anyhow!("callhook: relay out of rel32 reach of {entry:#x}"))?;
        let mut jump = Vec::with_capacity(prologue.len());
        jump.push(0xE9);
        jump.extend(disp);
        jump.resize(prologue.len(), 0x90);
        // SAFETY: caller's contract.
        unsafe { write_code(entry, &jump) }
    }
}

#[cfg(windows)]
pub use win::{after_stub, detour, hook_entry, write_slot};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_and_rel32_checks() {
        let site = 0x1000_0000usize;
        let target = 0x1000_1234usize;
        let disp = rel32(site + 5, target).unwrap();
        let mut bytes = [0u8; 5];
        bytes[0] = 0xE8;
        bytes[1..5].copy_from_slice(&disp);
        assert!(is_call_to(&bytes, site, target));
        assert!(!is_call_to(&bytes, site, target + 1));
        assert!(!is_call_to(&[0xE9, 0, 0, 0, 0], site, target));
        assert!(rel32(0, usize::MAX).is_none());
    }

    #[test]
    fn thunk_and_after_code_layout() {
        let prologue = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
        let resume = 0x1400_0008usize;
        let thunk = before_thunk(0x1401_0000, &prologue, resume);
        assert!(thunk.ends_with(&resume.to_le_bytes()));
        let tail = thunk.len() - 14 - prologue.len();
        assert_eq!(&thunk[tail..tail + prologue.len()], &prologue);
        assert_eq!(
            &thunk[thunk.len() - 14..thunk.len() - 8],
            &[0xFF, 0x25, 0, 0, 0, 0]
        );

        let after = after_code(0x1402_0000);
        assert_eq!(after.last(), Some(&0xC3));
    }
}
