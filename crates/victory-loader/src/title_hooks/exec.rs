//! Tests only: code in executable memory, on any host.

/// `code` in read-execute memory of its own, never freed.
pub(super) fn leak(code: &[u8]) -> usize {
    let at = map(code.len());
    // SAFETY: fresh writable memory of that size.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    at
}

#[cfg(windows)]
fn map(len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    // SAFETY: a fresh allocation.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_EXECUTE_READWRITE,
        )
    };
    assert!(!at.is_null());
    at as usize
}

#[cfg(target_os = "linux")]
fn map(len: usize) -> usize {
    let at: isize;
    // SAFETY: mmap(0, len, RWX, PRIVATE | ANONYMOUS, -1, 0): fresh memory.
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") 9isize => at,
            in("rdi") 0, in("rsi") len, in("rdx") 7, in("r10") 0x22,
            in("r8") -1isize, in("r9") 0, out("rcx") _, out("r11") _);
    }
    assert!(at > 0, "mmap: {at}");
    at as usize
}
