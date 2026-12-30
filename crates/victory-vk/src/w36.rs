//! Wave 36 (`VICTORY_VK_W36_OPT`, default on; `=0`: 24341385d's behaviour;
//! victory-gpu sets it per lap with `VICTORY_BENCH_AB=VICTORY_VK_W36_OPT`
//! through [`set_on`]). Its parts:
//!
//! - W36-1 (victory-gpu `vkrt`): a structure build op's TLAS run records
//!   its remap dispatches right after the op's BLAS builds, and one barrier
//!   (`rt::w36_merged_barrier`) orders both before the TLAS builds, in
//!   place of the BLAS barrier, the `ALL_COMMANDS` pre-barrier and the remap
//!   barrier. The pre-barrier only repeated what `Recorder::external`'s
//!   entry barrier already ordered: nothing the op records before its TLAS
//!   runs writes title memory, and its scratch blocks are never reused
//!   inside a recording.
//! - W36-2 (`rt::tlas_sizes`): the driver's TLAS sizes kept by
//!   (device, flags, instance count) ([`SizesCache`]): exact answers, no
//!   rounding.
//! - W36-4 (victory-gpu `vkrt::RtKeep`): the structure sets a retired
//!   recording held are dropped on a background thread ([`drop_later`]),
//!   not on the thread that retires the list.
//!
//! Shader keys, `options_key()` and `vkpipe::revision()` are unchanged.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Mutex, OnceLock};

/// Unread, on, off.
const UNREAD: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNREAD);

fn env_on() -> bool {
    std::env::var("VICTORY_VK_W36_OPT").map_or(true, |v| v.trim() != "0")
}

/// Whether Wave 36 is on now.
#[inline]
pub fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let s = if env_on() { ON } else { OFF };
            let _ = STATE.compare_exchange(UNREAD, s, Ordering::Relaxed, Ordering::Relaxed);
            STATE.load(Ordering::Relaxed) == ON
        }
    }
}

/// The bench A/B sets it for the next lap (victory-gpu's `ab::sync_switches`).
pub fn set_on(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// W36-1: driver barriers a structure build op left out.
pub const RT_BARRIERS_SAVED: usize = 0;
/// W36-1: TLAS runs whose remap dispatches shared the BLAS barrier.
pub const RT_MERGED_RUNS: usize = 1;
/// W36-2: TLAS sizes answered from [`SizesCache`].
pub const TLAS_SIZE_HITS: usize = 2;
/// W36-2: TLAS sizes asked of the driver.
pub const TLAS_SIZE_MISSES: usize = 3;
/// W36-4: retired structure sets handed to the drop thread.
pub const KEEP_DROP_OFFLOADED: usize = 4;
/// W36-4: ... dropped where they were retired (switch off, queue full).
pub const KEEP_DROP_INLINE: usize = 5;
/// Every counter.
pub const N: usize = 6;
/// The counters' names for the 10 s line.
pub const NAMES: [&str; N] = [
    "rt_barriers_saved",
    "rt_merged_runs",
    "tlas_size_hits",
    "tlas_size_misses",
    "keep_drop_offloaded",
    "keep_drop_inline",
];

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// Adds `n` to counter `i`.
#[inline]
pub fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

/// The counters since the last call (zeroed).
pub fn take_counts() -> [u64; N] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// The `vk w36 (10 s)` line's body from `c` ([`take_counts`]).
pub fn line(c: &[u64; N]) -> String {
    let mut s = format!("on={}", u8::from(on()));
    for (n, v) in NAMES.iter().zip(c) {
        s.push_str(&format!(" {n}={v}"));
    }
    s
}

// ---------------------------------------------------------------------------
// W36-2: TLAS sizes

/// What a TLAS size query depends on here: the device, the build flags and
/// the instance count (the geometry is always one `INSTANCES` geometry of
/// device addresses, `arrayOfPointers` false; the type is top level).
pub type SizesKey = (u64, u32, u32);

/// The driver's answers by [`SizesKey`]: `(structure, build scratch,
/// update scratch)` bytes. Bounded: past `cap` keys it starts again.
pub struct SizesCache {
    map: Mutex<HashMap<SizesKey, [u64; 3]>>,
    cap: usize,
}

impl SizesCache {
    pub fn new(cap: usize) -> SizesCache {
        SizesCache {
            map: Mutex::new(HashMap::new()),
            cap,
        }
    }

    /// The kept answer for `key`, else `ask`'s (then kept; an error is not
    /// kept). Hits and misses are counted.
    pub fn get_or<E>(
        &self,
        key: SizesKey,
        ask: impl FnOnce() -> Result<[u64; 3], E>,
    ) -> Result<[u64; 3], E> {
        if let Some(v) = self
            .map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .copied()
        {
            count(TLAS_SIZE_HITS, 1);
            return Ok(v);
        }
        count(TLAS_SIZE_MISSES, 1);
        let v = ask()?;
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if m.len() >= self.cap {
            m.clear();
        }
        m.insert(key, v);
        Ok(v)
    }

    /// Keys held.
    pub fn len(&self) -> usize {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// W36-4: background drops

/// A drop thread: what is sent to it is dropped there, in order.
pub struct Dropper {
    tx: SyncSender<Box<dyn Send>>,
}

impl Dropper {
    /// A thread named `name` that drops what it is sent; at most `depth`
    /// wait at once. `None` if no thread can be made.
    pub fn spawn(name: &str, depth: usize) -> Option<Dropper> {
        let (tx, rx) = sync_channel::<Box<dyn Send>>(depth);
        std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                // Ends when every sender is gone; what is still queued then
                // is dropped as the receiver goes. Raise to lock ceiling while
                // destroying Vulkan objects so we never hold the driver's
                // device lock at normal priority while `vk-pipe-submit` or
                // `vk-heap-sync` waits on it.
                for b in rx {
                    victory_mem::ceiling::helper(0);
                    drop(b);
                }
            })
            .ok()?;
        Some(Dropper { tx })
    }

    /// Hands `t` to the thread without waiting; when its queue is full or
    /// the thread is gone, `t` is dropped here. Whether it was handed over.
    pub fn drop_later<T: Send + 'static>(&self, t: T) -> bool {
        match self.tx.try_send(Box::new(t)) {
            Ok(()) => true,
            Err(TrySendError::Full(b) | TrySendError::Disconnected(b)) => {
                drop(b);
                false
            }
        }
    }
}

/// The process's drop thread for retired structure sets (made at first use).
fn dropper() -> Option<&'static Dropper> {
    static D: OnceLock<Option<Dropper>> = OnceLock::new();
    D.get_or_init(|| Dropper::spawn("vk-w36-drop", 256))
        .as_ref()
}

/// Drops `t` on the drop thread when Wave 36 is on (else, or when the
/// thread cannot take it, here), counted.
pub fn drop_later<T: Send + 'static>(t: T) {
    // Not handed over: `t` goes with the closure, here.
    let handed = on() && dropper().is_some_and(|d| d.drop_later(t));
    count(
        if handed {
            KEEP_DROP_OFFLOADED
        } else {
            KEEP_DROP_INLINE
        },
        1,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn vk_cpu_w36_switch_defaults_on_and_flips() {
        if std::env::var_os("VICTORY_VK_W36_OPT").is_none() {
            assert!(env_on());
        }
        let was = on();
        set_on(false);
        assert!(!on());
        set_on(true);
        assert!(on());
        set_on(was);
    }

    #[test]
    fn vk_cpu_w36_tlas_sizes_cache_hits_are_the_answer_and_keys_do_not_collide() {
        let c = SizesCache::new(4);
        let asked = AtomicUsize::new(0);
        let ask = |v: u64| {
            asked.fetch_add(1, Ordering::Relaxed);
            Ok::<_, ()>([v, v + 1, v + 2])
        };
        let a = c.get_or((1, 0x10, 64), || ask(100)).unwrap();
        assert_eq!(a, [100, 101, 102]);
        // A hit: the same answer, no query.
        let b = c.get_or((1, 0x10, 64), || ask(999)).unwrap();
        assert_eq!(b, a);
        assert_eq!(asked.load(Ordering::Relaxed), 1);
        // Another count, other flags, another device: each asks.
        assert_eq!(c.get_or((1, 0x10, 65), || ask(200)).unwrap()[0], 200);
        assert_eq!(c.get_or((1, 0x20, 64), || ask(300)).unwrap()[0], 300);
        assert_eq!(c.get_or((2, 0x10, 64), || ask(400)).unwrap()[0], 400);
        assert_eq!(asked.load(Ordering::Relaxed), 4);
        assert_eq!(c.get_or((1, 0x10, 64), || ask(0)).unwrap(), a);
        assert_eq!(c.get_or((1, 0x20, 64), || ask(0)).unwrap()[0], 300);
        assert_eq!(asked.load(Ordering::Relaxed), 4);
        // An error is not kept.
        assert!(c.get_or((3, 0, 1), || Err::<[u64; 3], ()>(())).is_err());
        assert_eq!(c.get_or((3, 0, 1), || ask(500)).unwrap()[0], 500);
        // Bounded: past the cap it starts again (and still answers right).
        assert!(c.len() <= 4);
        assert_eq!(c.get_or((9, 9, 9), || ask(600)).unwrap()[0], 600);
        assert!(c.len() <= 4);
    }

    struct Noted(Arc<Mutex<Vec<std::thread::ThreadId>>>);
    impl Drop for Noted {
        fn drop(&mut self) {
            self.0.lock().unwrap().push(std::thread::current().id());
        }
    }

    #[test]
    fn vk_cpu_w36_dropper_drops_everything_on_its_thread() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let d = Dropper::spawn("w36-test-drop", 1024).unwrap();
        for _ in 0..100 {
            assert!(d.drop_later(Noted(seen.clone())));
        }
        // Every one is dropped (none leaks), none on this thread.
        let t0 = std::time::Instant::now();
        while seen.lock().unwrap().len() < 100 {
            assert!(t0.elapsed().as_secs() < 10, "the drop thread is stuck");
            std::thread::yield_now();
        }
        let me = std::thread::current().id();
        assert!(seen.lock().unwrap().iter().all(|t| *t != me));
        drop(d);
        assert_eq!(Arc::strong_count(&seen), 1, "nothing left held");
    }

    #[test]
    fn vk_cpu_w36_dropper_drops_here_when_the_thread_is_gone() {
        let (tx, rx) = sync_channel::<Box<dyn Send>>(4);
        drop(rx);
        let d = Dropper { tx };
        let seen = Arc::new(Mutex::new(Vec::new()));
        assert!(!d.drop_later(Noted(seen.clone())));
        assert_eq!(*seen.lock().unwrap(), vec![std::thread::current().id()]);
        assert_eq!(Arc::strong_count(&seen), 1);
    }

    #[test]
    fn vk_cpu_w36_dropper_drops_here_when_its_queue_is_full() {
        // No thread: a queue of one, filled.
        let (tx, rx) = sync_channel::<Box<dyn Send>>(1);
        let d = Dropper { tx };
        let seen = Arc::new(Mutex::new(Vec::new()));
        assert!(d.drop_later(Noted(seen.clone())));
        assert!(!d.drop_later(Noted(seen.clone())));
        assert_eq!(seen.lock().unwrap().len(), 1, "the second, here");
        drop(rx);
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "the queued one goes with the queue"
        );
        assert_eq!(Arc::strong_count(&seen), 1);
    }

    #[test]
    fn vk_cpu_w36_line_names_every_counter() {
        let mut c = [0u64; N];
        c[TLAS_SIZE_HITS] = 7;
        c[KEEP_DROP_INLINE] = 3;
        let l = line(&c);
        assert!(l.contains("tlas_size_hits=7"), "{l}");
        assert!(l.contains("keep_drop_inline=3"), "{l}");
        assert!(l.contains("rt_barriers_saved=0"), "{l}");
        assert!(l.contains("keep_drop_offloaded=0"), "{l}");
    }
}
