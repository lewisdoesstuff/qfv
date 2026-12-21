//! Kernel writes into title memory under the Vulkan backend (WP-M20e).
//!
//! The kernel's write into a read-only page fails (ERROR_NOACCESS) instead of
//! faulting into our handler, and the title's synchronous reads retry a failed
//! `ReadFile` forever. Under vk the guards are the engine's (texture sources,
//! CPU watches, a backed page's write guard), not the D3D12 `watch.rs`'s, so
//! `watch::writing` (which `ReadFile` calls first) tells the engine too:
//! [`begin`] is `Engine::kernel_will_write`, [`VkWrite::end`] is
//! `Engine::kernel_wrote` (units opened and held, then the bytes are
//! announced; the order and what a pin holds are in victory-mem's
//! `guard/watch.rs`).
//!
//! **Asynchronous reads.** An overlapped `ReadFile` (or `ReadFileEx`,
//! `ReadFileScatter`) returns before the kernel writes. Ending the write at
//! the return would announce bytes that are not there and let the guards close
//! on the units the kernel is about to write, failing the read in the
//! completion. So the write is **kept** ([`Pending`]) until its `OVERLAPPED`
//! has completed: `Internal` (its status) is no longer `STATUS_PENDING`.
//! [`reap`] looks, at every title entry point (`vk_tex::title_entry`: each
//! `ExecuteCommandLists` and `Create*`) and at every new kernel write. The
//! status is read with `ReadProcessMemory` on this process, so an
//! `OVERLAPPED` the title has already freed answers "unreadable" (the write
//! is ended) instead of faulting.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What the kernel's `OVERLAPPED.Internal` holds while the I/O is pending.
const STATUS_PENDING: usize = 0x103;

/// Writes kept until their `OVERLAPPED` completes, by its address.
pub(crate) struct Pending<T> {
    items: Mutex<Vec<(usize, T)>>,
    /// Wave H11d: lock-free count so `reap()` skips acquiring `items` on the
    /// 99.9% empty path (~100k calls/10s across dstorage + render threads).
    count: AtomicUsize,
}

impl<T> Pending<T> {
    pub(crate) const fn new() -> Pending<T> {
        Pending {
            items: Mutex::new(Vec::new()),
            count: AtomicUsize::new(0),
        }
    }

    /// Keeps `t` until [`reap`](Pending::reap) finds `overlapped` done.
    pub(crate) fn keep(&self, overlapped: usize, t: T) {
        let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        items.push((overlapped, t));
        self.count.store(items.len(), Ordering::Release);
    }

    /// Ends (drops, outside the lock) every kept write whose `pending(addr)`
    /// answer is false. Returns how many ended.
    pub(crate) fn reap(&self, pending: impl Fn(usize) -> bool) -> usize {
        if self.count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let done: Vec<T> = {
            let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
            if items.is_empty() {
                self.count.store(0, Ordering::Release);
                return 0;
            }
            let mut done = Vec::new();
            let mut i = 0;
            while i < items.len() {
                if pending(items[i].0) {
                    i += 1;
                } else {
                    done.push(items.swap_remove(i).1);
                }
            }
            self.count.store(items.len(), Ordering::Release);
            done
        };
        done.len()
    }

    /// Kept writes now.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }
}

/// Whether the I/O on the `OVERLAPPED` at `at` is still pending. An address
/// that cannot be read (freed, unmapped) is done.
pub(crate) fn overlapped_pending(at: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut status = 0usize;
    let mut got = 0usize;
    // SAFETY: reads this process's memory into a local; fails (returns 0)
    // instead of faulting on an unreadable address.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            (&raw mut status).cast(),
            std::mem::size_of::<usize>(),
            &mut got,
        )
    };
    ok != 0 && got == std::mem::size_of::<usize>() && status == STATUS_PENDING
}

/// The writes of overlapped reads under way.
#[cfg(feature = "vk")]
static PENDING: Pending<VkWrite> = Pending::new();

/// The engine's part of a kernel write under way: its tokens (one for a
/// `ReadFile`, one for each segment of a `ReadFileScatter`).
#[cfg(feature = "vk")]
pub(crate) struct VkWrite {
    engine: std::sync::Arc<victory_mem::Engine>,
    writes: Vec<victory_mem::engine::KernelWrite>,
}

#[cfg(not(feature = "vk"))]
pub(crate) struct VkWrite;

/// Dropping a write ends it: the bytes are there (or the write failed), and
/// the engine hears of it.
#[cfg(feature = "vk")]
impl Drop for VkWrite {
    fn drop(&mut self) {
        for w in self.writes.drain(..) {
            self.engine.kernel_wrote(w);
        }
    }
}

#[cfg(feature = "vk")]
impl VkWrite {
    /// Keeps this write until the `OVERLAPPED` at `overlapped` completes. Its
    /// end is inferred from the `OVERLAPPED` (`reap_done`), not seen: the
    /// final class keeps its units out unless `VICTORY_VK_FINAL_SOURCES`
    /// names `async`.
    pub(crate) fn keep(mut self, overlapped: usize) {
        for w in &mut self.writes {
            w.set_source(victory_mem::final_class::Source::ReadAsync);
        }
        PENDING.keep(overlapped, self);
    }
}

#[cfg(not(feature = "vk"))]
impl VkWrite {
    pub(crate) fn keep(self, _overlapped: usize) {}
}

/// Announces the kernel write of each `(address, length)` to the vk engine,
/// if there is one (never makes the backend). `None` under D3D12.
#[cfg(feature = "vk")]
pub(crate) fn begin(spans: &[(usize, usize)]) -> Option<VkWrite> {
    reap_done();
    let backend = crate::backend::vk_if_made()?;
    let writes = spans
        .iter()
        .filter(|s| s.1 > 0)
        .map(|&(at, len)| {
            backend
                .engine
                .kernel_will_write(victory_mem::Range::new(at as u64, len as u64))
        })
        .collect();
    Some(VkWrite {
        engine: backend.engine.clone(),
        writes,
    })
}

#[cfg(not(feature = "vk"))]
pub(crate) fn begin(_spans: &[(usize, usize)]) -> Option<VkWrite> {
    None
}

/// Ends the kept writes whose reads have completed.
#[cfg(feature = "vk")]
pub(crate) fn reap_done() -> usize {
    PENDING.reap(overlapped_pending)
}

#[cfg(not(feature = "vk"))]
pub(crate) fn reap_done() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    /// A token that counts its end.
    struct Token(Arc<AtomicU32>);
    impl Drop for Token {
        fn drop(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }

    /// A write kept for an overlapped read stays until that read completes,
    /// and ends once, whatever else is reaped meanwhile.
    #[test]
    fn a_kept_write_ends_when_its_overlapped_completes() {
        let ended = Arc::new(AtomicU32::new(0));
        let p: Pending<Token> = Pending::new();
        p.keep(0x1000, Token(ended.clone()));
        p.keep(0x2000, Token(ended.clone()));
        assert_eq!(p.reap(|_| true), 0, "both still pending");
        assert_eq!((p.len(), ended.load(Relaxed)), (2, 0));
        assert_eq!(p.reap(|at| at == 0x2000), 1, "0x1000 completed");
        assert_eq!((p.len(), ended.load(Relaxed)), (1, 1));
        assert_eq!(p.reap(|_| false), 1);
        assert_eq!((p.len(), ended.load(Relaxed)), (0, 2));
        assert_eq!(p.reap(|_| false), 0);
    }

    /// A real overlapped `ReadFile`: whatever the kernel's status of it (a
    /// cached small file may complete at once), the kept write is ended
    /// exactly when `overlapped_pending` says its read is no longer pending,
    /// and the bytes are there by then.
    #[test]
    fn a_real_overlapped_read_ends_its_kept_write_when_it_completes() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError};
        use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, ReadFile};
        use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
        let dir = std::env::temp_dir().join(format!("m20e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.bin");
        std::fs::write(&path, vec![0x5Au8; 8 << 20]).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OVERLAPPED)
            .open(&path)
            .unwrap();
        let mut buf = vec![0u8; 8 << 20];
        let mut o: Box<OVERLAPPED> = Box::new(unsafe { std::mem::zeroed() });
        let at = (&raw mut *o) as usize;
        // SAFETY: an open overlapped handle, a buffer and an OVERLAPPED that
        // outlive the read (waited for below).
        let ok = unsafe {
            ReadFile(
                file.as_raw_handle(),
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                std::ptr::null_mut(),
                &raw mut *o,
            )
        };
        let pending = ok == 0 && unsafe { GetLastError() } == ERROR_IO_PENDING;
        let ended = Arc::new(AtomicU32::new(0));
        let p: Pending<Token> = Pending::new();
        p.keep(at, Token(ended.clone()));
        if pending {
            // Reaped while the read may still be under way: ended only once
            // the status says done (never before: it is the same status).
            for _ in 0..1000 {
                if p.reap(overlapped_pending) == 1 {
                    break;
                }
                std::thread::yield_now();
            }
        }
        let mut n = 0u32;
        // SAFETY: the read started above, waited for.
        assert_ne!(
            unsafe { GetOverlappedResult(file.as_raw_handle(), &*o, &mut n, 1) },
            0
        );
        assert_eq!(n as usize, buf.len());
        assert_eq!(buf[buf.len() - 1], 0x5A, "the bytes are there");
        // Completed now: one reap ends it (if the loop above has not).
        p.reap(overlapped_pending);
        assert_eq!((p.len(), ended.load(Relaxed)), (0, 1));
        drop(file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The status of a real `OVERLAPPED`: pending while it says so, done when
    /// it does not, and an unreadable address is done.
    #[test]
    fn the_status_of_an_overlapped_is_read_without_faulting() {
        let mut o = [STATUS_PENDING, 0usize, 0, 0];
        let at = o.as_ptr() as usize;
        assert!(overlapped_pending(at));
        // SAFETY: `o` is a live stack array.
        unsafe { std::ptr::write_volatile(&mut o[0], 0) };
        assert!(!overlapped_pending(at));
        assert!(!overlapped_pending(8), "unreadable: done");
    }
}
