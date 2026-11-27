//! Copies of title memory without a kernel call (`VICTORY_USER_COPY`, on by
//! default; `=0` reads through the kernel, as before).
//!
//! Title memory may lose a page at any time (the title unmaps tiled memory
//! and views, and decommits pages), so copies out of it went through
//! `ReadProcessMemory`, which reports a missing page instead of faulting.
//! That is ~0.5 µs of kernel entry a call against ~0.05 µs for the copy
//! itself, and the submitting thread makes ~14,200 such copies a frame
//! (~480 bytes each: the title's buffer copies and fills) besides the
//! refreshes' copies and the compare at refresh's reads.
//!
//! Here the copy is a plain loop of loads and stores in a routine whose code addresses
//! are known ([`copy`]). A vectored handler ([`install`]) takes an access
//! fault whose instruction pointer lies in that routine and resumes it at a
//! fixup that returns how many bytes were left, as an operating system's
//! `copy_from_user` does. The caller then falls back to the kernel's copy,
//! which reads around what is missing exactly as before, so a page that goes
//! away under a copy costs the old price and changes nothing else.
//!
//! What differs from the kernel's copy, and why it is safe:
//! - A write into one of our guarded blocks (`crate::watch`) faults into
//!   the guard handler, which opens the block and notes it written, as for
//!   any title write; our handler hands such a fault to it first. The
//!   kernel's copy failed there instead (callers open the destination's
//!   guards first, so neither path meets one in practice).
//! - Writes into write-watched memory set the kernel's written bits. The
//!   kernel's own copy into the same memory sets them too (tested below:
//!   `the_kernel_copy_sets_write_watch_bits_too`), so the journal sees the
//!   same thing either way.
//! - A `PAGE_GUARD` page read by the routine loses its guard flag (one-shot,
//!   as for any access) and the copy falls back to the kernel. The title's
//!   GPU memory has none.

use std::sync::OnceLock;

// The routine: `victory_safe_copy(dst, src, len) -> bytes not copied`. A
// leaf that uses no stack and only registers the Windows ABI lets a callee
// change (rcx = dst, rdx = src, r8 = bytes left, rax, xmm0-xmm3), so the
// handler can resume at the fixup with the faulting context as it is: r8
// still counts the step that faulted, so it is never 0 there. 64 bytes a
// step with SSE2 (unaligned), then 8, then 1. `rep movsb` was 0.013 µs for
// 480 bytes but 35 µs for 64 KiB on the 5600X (2 GB/s; the kernel's copy
// takes 5.6), so it is not used.
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl victory_safe_copy",
    "victory_safe_copy:",
    ".globl victory_safe_copy_body",
    "victory_safe_copy_body:",
    "2:",
    "cmp r8, 64",
    "jb 3f",
    "movdqu xmm0, [rdx]",
    "movdqu xmm1, [rdx + 16]",
    "movdqu xmm2, [rdx + 32]",
    "movdqu xmm3, [rdx + 48]",
    "movdqu [rcx], xmm0",
    "movdqu [rcx + 16], xmm1",
    "movdqu [rcx + 32], xmm2",
    "movdqu [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jmp 2b",
    "3:",
    "cmp r8, 8",
    "jb 4f",
    "mov rax, [rdx]",
    "mov [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "jmp 3b",
    "4:",
    "test r8, r8",
    "jz 5f",
    "mov al, [rdx]",
    "mov [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "jmp 4b",
    ".globl victory_safe_copy_body_end",
    "victory_safe_copy_body_end:",
    "5:",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_copy_fixup",
    "victory_safe_copy_fixup:",
    "mov rax, r8",
    "ret",
);

// `victory_safe_merge(dst, src, len, flags) -> bytes not done`: for each
// whole 256-byte chunk of `len` (the caller passes a multiple of 256), the
// chunk of `src` is compared with `dst` 16 bytes at a time (SSE2); a chunk
// that differs is copied over whole, with ordinary stores, and its byte in
// `flags` (one a chunk) set to 1, else 0. Same rules as the copy above: a
// leaf with no stack, only volatile registers (rcx, rdx, r8, r9, r10, rax,
// xmm0, xmm1); a fault in the body resumes at the fixup with r8 the bytes
// not done (never 0 there: the loop runs while r8 >= 256).
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl victory_safe_merge",
    "victory_safe_merge:",
    ".globl victory_safe_merge_body",
    "victory_safe_merge_body:",
    "2:",
    "cmp r8, 256",
    "jb 6f",
    "xor eax, eax",
    "3:",
    "movdqu xmm0, [rdx + rax]",
    "movdqu xmm1, [rcx + rax]",
    "pcmpeqb xmm0, xmm1",
    "pmovmskb r10d, xmm0",
    "cmp r10d, 0xffff",
    "jne 4f",
    "add rax, 16",
    "cmp rax, 256",
    "jb 3b",
    "mov byte ptr [r9], 0",
    "jmp 5f",
    "4:",
    "xor eax, eax",
    "7:",
    "movdqu xmm0, [rdx + rax]",
    "movdqu [rcx + rax], xmm0",
    "add rax, 16",
    "cmp rax, 256",
    "jb 7b",
    "mov byte ptr [r9], 1",
    "5:",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "inc r9",
    "jmp 2b",
    ".globl victory_safe_merge_body_end",
    "victory_safe_merge_body_end:",
    "6:",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_merge_fixup",
    "victory_safe_merge_fixup:",
    "mov rax, r8",
    "ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn victory_safe_merge(dst: *mut u8, src: *const u8, len: usize, flags: *mut u8) -> usize;
    static victory_safe_merge_body: u8;
    static victory_safe_merge_body_end: u8;
    static victory_safe_merge_fixup: u8;
}

/// The merge routine's chunk: what it compares and copies whole.
pub(crate) const MERGE_CHUNK: usize = 256;

/// For each whole [`MERGE_CHUNK`] of `len` (a multiple of it): stores
/// `src`'s chunk into `dst` only if it differs, and says so in `flags[i]`
/// (1 stored, 0 equal and left as it was). False if a page of either
/// faulted (then a prefix of the chunks was done, as `flags` says up to
/// there; the caller copies the range again its usual way).
///
/// # Safety
/// As [`copy`]; `flags` holds `len / MERGE_CHUNK` bytes.
pub(crate) unsafe fn merge(dst: *mut u8, src: *const u8, len: usize, flags: &mut [u8]) -> bool {
    debug_assert!(len.is_multiple_of(MERGE_CHUNK) && flags.len() >= len / MERGE_CHUNK);
    if len == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the caller vouches for the ranges and `flags`; a fault in
        // the routine comes back as bytes left (the handler is installed by `on`).
        unsafe { victory_safe_merge(dst, src, len, flags.as_mut_ptr()) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, src, flags);
        false
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> usize;
    static victory_safe_copy_body: u8;
    static victory_safe_copy_body_end: u8;
    static victory_safe_copy_fixup: u8;
}

/// The routine's faulting instructions `[start, end)` and its fixup.
#[cfg(target_arch = "x86_64")]
fn addresses() -> (usize, usize, usize) {
    (
        (&raw const victory_safe_copy_body) as usize,
        (&raw const victory_safe_copy_body_end) as usize,
        (&raw const victory_safe_copy_fixup) as usize,
    )
}

/// Whether title memory is copied in user mode (`VICTORY_USER_COPY`, not
/// `0`). On by default.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(target_arch = "x86_64")
            && std::env::var_os("VICTORY_USER_COPY").is_none_or(|v| v != "0");
        if on {
            install();
        }
        on
    })
}

/// The longest copy made in user mode (`VICTORY_USER_COPY_MAX_KB`, 256 by
/// default); longer ones go through the kernel. The saving is per call
/// (0.84 against 0.015 µs at the title copies' 480 bytes, 6.3 against 2.2 at
/// 64 KiB), while the long reads (textures by index, partly mapped) are
/// the ones that meet unmapped pages, and a fault costs an exception
/// dispatch.
pub(crate) fn most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_USER_COPY_MAX_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256)
            << 10
    })
}

/// Copies `len` bytes from `src` to `dst` in user mode; false if a page of
/// either faulted (then a prefix of `dst` may have been written, as with
/// the kernel's copy). Faults other than access faults are not ours.
///
/// # Safety
/// The ranges do not overlap, and whatever `dst` points into may be
/// written by us (title memory or our own); missing pages are fine.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the caller vouches for the ranges; a fault in the routine
        // comes back as bytes left (the handler is installed by `on`).
        unsafe { victory_safe_copy(dst, src, len) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, src);
        false
    }
}

/// Faults taken by the handler since the last [`faults`] (diagnostics).
static FAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`FAULTS`], taken.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn faults() -> u64 {
    FAULTS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Registers the handler, once. It goes ahead of the crash reporter's (which
/// reports every access fault it sees) and of the guard handler: a write
/// fault in the routine is offered to the guard handler first.
pub(crate) fn install() {
    #[cfg(target_arch = "x86_64")]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
        static ONCE: std::sync::Once = std::sync::Once::new();
        // The guard handler first, so that ours (added later, also first in
        // line) runs ahead of it and can hand it its faults.
        crate::watch::install();
        // SAFETY: the handler touches only the faulting context, and the
        // guard state through the guard handler.
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(on_fault));
        });
    }
}

#[cfg(target_arch = "x86_64")]
unsafe extern "system" fn on_fault(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, STATUS_GUARD_PAGE_VIOLATION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    // SAFETY: the system passes the exception being dispatched.
    let (r, c) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let (start, end, fixup) = addresses();
    let rip = c.Rip as usize;
    let merge = (
        (&raw const victory_safe_merge_body) as usize,
        (&raw const victory_safe_merge_body_end) as usize,
        (&raw const victory_safe_merge_fixup) as usize,
    );
    let fixup = if rip >= start && rip < end {
        fixup
    } else if rip >= merge.0 && rip < merge.1 {
        merge.2
    } else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let code = r.ExceptionCode;
    if code != EXCEPTION_ACCESS_VIOLATION
        && code != STATUS_GUARD_PAGE_VIOLATION
        && code != EXCEPTION_IN_PAGE_ERROR
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // A write into a block we guard: the guard handler opens it and the
    // copy goes on, as a title write would.
    // SAFETY: the exception being dispatched.
    if code == EXCEPTION_ACCESS_VIOLATION
        && unsafe { crate::watch::on_write(info) } == EXCEPTION_CONTINUE_EXECUTION
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    FAULTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    c.Rip = fixup as u64;
    EXCEPTION_CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests;
