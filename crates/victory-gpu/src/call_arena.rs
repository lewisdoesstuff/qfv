//! A list's recorded calls (`crate::list_defer`), kept in one buffer.
//!
//! Before, each recorded call was a `Box<dyn FnOnce>` of its own and each
//! array argument a `Box<[T]>`: two allocations a call on the title's
//! threads, freed on a pool thread (mimalloc's cross-thread collect). Run
//! 861's ETW: ~3 thread-ms a frame on the title's workers in those
//! allocations (graphics_constants, graphics_table, compute_constants,
//! execute_indirect's and set_pipeline's boxes), cpath/frame-chain-861.
//!
//! With `VICTORY_FRONT_CACHE` (P3) the calls are written into the
//! recording's buffer itself, each with the function that runs it, and
//! array arguments of up to [`INLINE`] values are held inside the call. A
//! run buffer goes back to a shared free list, so a recording in the world
//! allocates nothing. Without the switch each call is boxed as before.

use std::mem::MaybeUninit;
use std::sync::Mutex;

/// 16 bytes, aligned to 16: a call takes whole chunks.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Chunk([u8; 16]);

/// Where a call is, and how to run or drop it.
#[derive(Clone, Copy)]
struct Call {
    at: usize,
    run: unsafe fn(*mut u8),
    drop: unsafe fn(*mut u8),
}

/// Recorded calls, run once in order.
pub(crate) struct Recs {
    buf: Vec<Chunk>,
    calls: Vec<Call>,
    /// Calls run (or being run) so far.
    next: usize,
}

// SAFETY: every call pushed is `Send`; the buffer holds nothing else.
unsafe impl Send for Recs {}

/// Run buffers kept for the next recordings.
static FREE: Mutex<Vec<Recs>> = Mutex::new(Vec::new());

/// Run buffers kept at most, and the most a kept one may hold.
const FREE_MOST: usize = 64;
const KEEP_BYTES: usize = 1 << 20;

/// # Safety
/// `p` holds an `F` written by [`Recs::push`], not run or dropped yet.
unsafe fn run_one<F: FnOnce()>(p: *mut u8) {
    // SAFETY: as above; read once, then the slot is spent.
    let f = unsafe { p.cast::<F>().read() };
    f();
}

/// # Safety
/// As [`run_one`].
unsafe fn drop_one<F>(p: *mut u8) {
    // SAFETY: as above.
    unsafe { p.cast::<F>().drop_in_place() };
}

impl Recs {
    /// An empty recording: a kept buffer with the switch on, else a new
    /// one as before.
    pub(crate) fn fresh() -> Recs {
        if crate::front_cache::on()
            && let Some(recs) = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            crate::front_cache::count(crate::front_cache::SCRATCH_REUSED);
            return recs;
        }
        Recs {
            buf: Vec::new(),
            calls: Vec::with_capacity(256),
            next: 0,
        }
    }

    /// Records `f`: in the buffer with the switch on, boxed without.
    pub(crate) fn push<F: FnOnce() + Send + 'static>(&mut self, f: F) {
        if !crate::front_cache::on() || std::mem::align_of::<F>() > 16 {
            let boxed: Box<dyn FnOnce() + Send> = Box::new(f);
            return self.put(boxed);
        }
        self.put(f);
    }

    fn put<F: FnOnce() + Send + 'static>(&mut self, f: F) {
        debug_assert!(std::mem::align_of::<F>() <= 16);
        let chunks = std::mem::size_of::<F>().div_ceil(16);
        let at = self.buf.len();
        self.buf.resize(at + chunks, Chunk([0; 16]));
        // SAFETY: `at..at + chunks` is in the buffer (one past its end for a
        // call of no size), aligned to 16, and holds nothing yet.
        unsafe { self.buf.as_mut_ptr().add(at).cast::<F>().write(f) };
        self.calls.push(Call {
            at,
            run: run_one::<F>,
            drop: drop_one::<F>,
        });
    }

    /// Calls recorded and not run yet.
    pub(crate) fn len(&self) -> usize {
        self.calls.len() - self.next
    }

    /// Runs the calls in order, each through `each` (which calls it once,
    /// catching a panic if it likes); nothing may push meanwhile (the
    /// caller owns the recording).
    pub(crate) fn run_all(&mut self, mut each: impl FnMut(&mut dyn FnMut())) {
        while self.next < self.calls.len() {
            let call = self.calls[self.next];
            self.next += 1;
            // SAFETY: the call's slot, written by `put`.
            let p = unsafe { self.buf.as_mut_ptr().add(call.at) }.cast::<u8>();
            let mut once = Some(call.run);
            each(&mut || {
                if let Some(run) = once.take() {
                    // SAFETY: the slot holds its call, run once here.
                    unsafe { run(p) };
                }
            });
            if once.is_some() {
                // Not called by `each`: dropped unrun.
                // SAFETY: as above, not run.
                unsafe { (call.drop)(p) };
            }
        }
        self.buf.clear();
        self.calls.clear();
        self.next = 0;
    }

    /// After [`Recs::run_all`]: the buffer kept for a later recording
    /// (with the switch on, and if not too large).
    pub(crate) fn recycle(self) {
        if !crate::front_cache::on()
            || self.len() != 0
            || self.buf.capacity() * 16 + self.calls.capacity() * 24 > KEEP_BYTES
        {
            return;
        }
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < FREE_MOST {
            free.push(self);
        }
    }
}

impl Drop for Recs {
    fn drop(&mut self) {
        for call in &self.calls[self.next..] {
            // SAFETY: calls not run yet hold their values.
            unsafe { (call.drop)(self.buf.as_mut_ptr().add(call.at).cast::<u8>()) };
        }
    }
}

/// Array values a call holds up to, inside the call.
pub(crate) const INLINE: usize = 16;

/// A recorded call's copy of an array argument.
pub(crate) enum Args<T: Copy> {
    None,
    Inline([MaybeUninit<T>; INLINE]),
    Heap(Box<[T]>),
}

/// `count` values at `ptr` as a copy the call holds; `None` for a null
/// pointer. Inside the call with the switch on and few values.
pub(crate) fn copy<T: Copy>(ptr: *const T, count: usize) -> Args<T> {
    if ptr.is_null() {
        return Args::None;
    }
    // SAFETY: the title passes `count` values at `ptr`.
    let values = unsafe { std::slice::from_raw_parts(ptr, count) };
    if count <= INLINE && crate::front_cache::on() {
        let mut inline = [MaybeUninit::uninit(); INLINE];
        for (to, &v) in inline.iter_mut().zip(values) {
            to.write(v);
        }
        return Args::Inline(inline);
    }
    Args::Heap(values.into())
}

/// The pointer a recorded call passes for its copy.
pub(crate) fn ptr<T: Copy>(copied: &Args<T>) -> *const T {
    match copied {
        Args::None => std::ptr::null(),
        Args::Inline(values) => values.as_ptr().cast::<T>(),
        Args::Heap(values) => values.as_ptr(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    fn record(recs: &mut Recs, inline: bool, order: &Arc<Mutex<Vec<usize>>>) {
        for i in 0..40 {
            let order = order.clone();
            let big = [i as u64; 9];
            if inline {
                recs.put(move || order.lock().unwrap().push(big[8] as usize));
            } else {
                recs.put(
                    Box::new(move || order.lock().unwrap().push(i)) as Box<dyn FnOnce() + Send>
                );
            }
        }
    }

    #[test]
    fn calls_run_once_in_order() {
        for inline in [false, true] {
            let order = Arc::new(Mutex::new(Vec::new()));
            let mut recs = Recs {
                buf: Vec::new(),
                calls: Vec::new(),
                next: 0,
            };
            record(&mut recs, inline, &order);
            assert_eq!(recs.len(), 40);
            recs.run_all(|f| f());
            assert_eq!(recs.len(), 0);
            assert_eq!(*order.lock().unwrap(), (0..40).collect::<Vec<_>>());
            // Reused: runs again.
            order.lock().unwrap().clear();
            record(&mut recs, inline, &order);
            recs.run_all(|f| f());
            assert_eq!(order.lock().unwrap().len(), 40);
        }
    }

    #[test]
    fn calls_not_run_are_dropped() {
        let held = Arc::new(AtomicUsize::new(0));
        struct Count(Arc<AtomicUsize>);
        impl Drop for Count {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let mut recs = Recs {
            buf: Vec::new(),
            calls: Vec::new(),
            next: 0,
        };
        for _ in 0..5 {
            let c = Count(held.clone());
            recs.put(move || drop(c));
        }
        drop(recs);
        assert_eq!(held.load(Relaxed), 5);
    }

    #[test]
    fn a_panicking_call_leaves_the_rest_to_run() {
        let ran = Arc::new(AtomicUsize::new(0));
        let mut recs = Recs {
            buf: Vec::new(),
            calls: Vec::new(),
            next: 0,
        };
        let r = ran.clone();
        recs.put(move || {
            r.fetch_add(1, Relaxed);
        });
        recs.put(|| panic!("a call that fails"));
        let r = ran.clone();
        recs.put(move || {
            r.fetch_add(1, Relaxed);
        });
        recs.run_all(|f| {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        });
        assert_eq!(ran.load(Relaxed), 2);
    }

    #[test]
    fn array_copies_point_at_their_values() {
        let values = [7u32, 8, 9];
        let none = copy::<u32>(std::ptr::null(), 3);
        assert!(ptr(&none).is_null());
        let heap = Args::Heap(values.as_slice().into());
        // SAFETY: three values.
        assert_eq!(unsafe { std::slice::from_raw_parts(ptr(&heap), 3) }, values);
        let mut inline = [MaybeUninit::uninit(); INLINE];
        for (to, &v) in inline.iter_mut().zip(&values) {
            to.write(v);
        }
        let inline = Args::Inline(inline);
        // SAFETY: three values written.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(ptr(&inline), 3) },
            values
        );
    }
}
