//! Reads and writes of title memory by this process: copies that survive the
//! title unmapping pages under us (read through the kernel or in place with a
//! way back), and the millisecond clocks the frame-time code shares.
//!
//! Moved out of the D3D12 host (`host.rs`) when that backend was dropped; the
//! code is unchanged.

use std::sync::OnceLock;

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In place first, if asked for (`crate::plaincopy`): the destination is
    // memory of ours, as in `copy_mapped`.
    crate::plaincopy::copy(dst.as_mut_ptr(), src, dst.len())
        || read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // In user mode (`crate::safe_copy`) up to its size: a page that faults
    // comes back as a failure, and the caller's fallback reads around what
    // is missing through the kernel, as after a failed kernel copy. The
    // kernel is not asked for the same bytes again first: for a big read
    // into a hole that copied everything before the hole twice (runs 86
    // and 87: the texture uploads by index).
    if crate::safe_copy::on() && len <= crate::safe_copy::most() {
        // SAFETY: the destination is mapped writable memory of `len`
        // bytes; a fault in either range is caught.
        return unsafe { crate::safe_copy::copy(dst, src, len) };
    }
    read_kernel(src, dst, len)
}

/// [`read`] through the kernel alone: for the reads around a copy that
/// failed (`read_sparse`, `read_pieces`), whose pieces are likely to fault
/// again. A fault costs an exception dispatch, several microseconds; run 86
/// took 6,126 a frame in such retries, for 312 copies that failed.
fn read_kernel(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    let read = unsafe {
        ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0
    };
    #[cfg(feature = "diagnostics")]
    crate::watch::lockmeter::kernel(2, began);
    read
}

/// The runtime mapped `[at, at + len)` as a view of `section` from `offset`
/// on. Call after [`crate::title_memory_remapped`] of the range. The guards
/// learn which addresses show the same pages.
#[cfg(windows)]
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    crate::watch::view_mapped(at, len, section, offset);
}
