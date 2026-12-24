//! Final ranges the title states through its own calls
//! (`VICTORY_VK_STREAMED_FINALS`, `VICTORY_VK_WCHEAP_FINALS`; verifier
//! `VICTORY_VK_FINAL_CHECK=1`).
//!
//! Ported from LARP (`crates/larp-gpu/src/finals.rs`, `streamed.rs`,
//! `wcheap.rs`, GPL-3.0) for game_scarlett_master.exe 1.0.2.1 (BLAKE3
//! b99f876b74d4a77f…); the title hooks are victory-loader's
//! `streamed_wcheap_hooks`, the events reach the engine through victory-hle
//! (`xmem/finals.rs`).
//!
//! **What the title says.**
//! - [`Class::Streamed`]: every streamed resource is placed by its store's
//!   place function, which ends with
//!   `xmem_pager_writeback_ranges_if_unaliased_q(map)`: from then on the
//!   map's physical chunks are not written until the pager takes them back
//!   (`xmem_stream_free_single_chunk_q`, `xmem_resource_map_release_q`).
//! - [`Class::WcHeap`]: a buffer of the write-combined heap is written by the
//!   CPU only between a write lock (`tex_lock`, also through
//!   `gbuf_ring_lock_write`) and its `tex_unlock`, or inside its creation
//!   with initial data (`gbuf_create_resource`); `gbuf_release_parts` gives
//!   its memory back.
//!
//! **What it does here.** Class B memory is guarded by 4 KiB units of
//! physical pages (`guard.rs`): an event's title range is resolved to its
//! physical units, so a range told at its window-A address (the pager's CPU
//! window) covers its window-B alias too, and our own writes, which are told
//! as physical runs, meet it whatever window they went through. A unit a
//! title event makes final is never re-armed (`VirtualProtect`), never hot,
//! never pushed or hashed again ([`crate::final_class::FinalUnits`] with its
//! `hooked` bit): a unit whose card bytes are current is final at once, an
//! open one (written since its last push) once that push has run. Its
//! generation ends at the class's own end event (a release, a write lock),
//! at a write of ours over it (`Engine::record`, `will_write_phys`, a kernel
//! write, a claim, a fetch: the guard table's ends), or when a store faults
//! on it while it is still armed. A unit that was open while final is armed
//! again when a title end event ends it, before the title's next write can
//! land. Class A and C parts of an event's range have no guard and no hash
//! to spare: they are counted only (in this build the write-combined heap
//! is class C, card memory at the title's address).
//!
//! The registry keeps each event's range (title addresses), class,
//! generation and the units it marked, for the end events and for other
//! consumers ([`Registry::class_at`], [`on_release`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::PhysPage;

/// The classes of title-stated final ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Class {
    /// A streamed resource's physical chunk, from its placement to its
    /// release.
    Streamed = 0,
    /// A buffer of the write-combined heap, from the end of a write window
    /// to the next write lock, its release or a fresh allocation over it.
    WcHeap = 1,
}

impl Class {
    pub const ALL: [Class; 2] = [Class::Streamed, Class::WcHeap];

    pub const fn name(self) -> &'static str {
        match self {
            Class::Streamed => "streamed",
            Class::WcHeap => "wcheap",
        }
    }

    /// The verifier's source for the class's units.
    pub const fn source(self) -> crate::final_class::Source {
        match self {
            Class::Streamed => crate::final_class::Source::Streamed,
            Class::WcHeap => crate::final_class::Source::WcHeap,
        }
    }
}

fn switch(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |v| {
        let v = v.trim();
        if v.is_empty() { default } else { v != "0" }
    })
}

/// `VICTORY_VK_STREAMED_FINALS` (default on; `0`: the generic guards).
pub fn streamed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_VK_STREAMED_FINALS", true))
}

/// `VICTORY_VK_WCHEAP_FINALS` (default on; `0`: the generic guards).
pub fn wcheap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_VK_WCHEAP_FINALS", true))
}

/// Whether the class's events are acted on.
pub fn class_on(class: Class) -> bool {
    match class {
        Class::Streamed => streamed_on(),
        Class::WcHeap => wcheap_on(),
    }
}

/// Set once the title hooks are in ([`set_hooked`]): our own writes end
/// final generations then even without `VICTORY_VK_FINAL_CHUNKS`.
static HOOKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The title hooks of at least one class are placed (victory-hle calls it
/// after a successful install).
pub fn set_hooked() {
    HOOKED.store(true, Relaxed);
}

/// Whether title-stated final ranges can exist ([`set_hooked`]), or a test.
pub fn hooked_on_or_test() -> bool {
    cfg!(test) || HOOKED.load(Relaxed)
}

/// Whether title-stated final ranges can exist in this process.
pub fn hooked_on() -> bool {
    HOOKED.load(Relaxed)
}

/// `VICTORY_VK_FINAL_OPEN=1`: a unit that becomes final at a push stays
/// open (the `VICTORY_VK_FINAL_CHUNKS` class's first rule), even with the
/// title hooks in.
pub fn final_open_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_VK_FINAL_OPEN", false))
}

/// Whether a unit that becomes final at a push is armed (write-guarded)
/// there, once, instead of left open: with the title hooks in, unless
/// [`final_open_forced`]. An armed final unit is never hot, resting,
/// probed, pushed or hashed again, and a release has nothing to re-arm;
/// a title store into it faults and ends its generation **before** the
/// bytes land, so no store goes unseen. Run 1992 (house-pan, finals left
/// open): 4,668 verifier violations, every one a store into an open final
/// unit (62 of the 64 logged were units a DirectStorage write made final
/// whose page had no fault in the hot window: open units cannot fault, so
/// the "faulted lately" refusal never saw the title writing there; 2 were
/// units of a 21 KiB streamed chunk the title wrote 3 submissions after
/// placing it, its armed neighbour faulting at the same time).
pub fn finals_armed() -> bool {
    hooked_on() && !final_open_forced()
}

/// Why title-stated final ranges stopped being final.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Ended {
    /// A new event of the title's over them (a placement over a placed
    /// range: the tiny slab handing it to another resource).
    Replaced = 0,
    /// `xmem_stream_free_single_chunk_q`.
    Released = 1,
    /// `xmem_resource_map_release_q`: a tiny chunk, or a map going back
    /// whole.
    ReleasedInMap = 2,
    /// A write lock of the title's opened over them (`tex_lock`).
    LockOpened = 3,
    /// The buffer's memory went back to the heap (`gbuf_release_parts`).
    BufferReleased = 4,
    /// A buffer's fresh allocation over them (`gbuf_create_resource`
    /// without initial data).
    Allocated = 5,
    /// A write of ours into them (told by title address).
    Written = 6,
}

const ENDS: usize = 7;
const END_NAMES: [&str; ENDS] = [
    "replaced",
    "released",
    "in_map",
    "lock",
    "buf_released",
    "allocated",
    "written",
];

/// The pager's windows, as the title's globals hold them at an event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Windows {
    /// Window A's base (`xmem_pager_cpu_window_A`, the CPU's).
    pub cpu: u64,
    /// The bytes of each window (`xmem_pager_window_size`).
    pub size: u64,
    /// Window B's base (`xmem_pager_gpu_window_B`, the GPU's).
    pub gpu: u64,
}

impl Windows {
    /// The window-B address the GPU is given for title address `at` (moved
    /// from window A as the title's root view setters move it), else `at`.
    pub fn bound(&self, at: u64) -> u64 {
        if self.size != 0 && at >= self.cpu && at - self.cpu < self.size {
            at - self.cpu + self.gpu
        } else {
            at
        }
    }

    /// The window-A address of `at` if it lies in window B, else `at`.
    pub fn cpu_of(&self, at: u64) -> u64 {
        if self.size != 0 && at >= self.gpu && at - self.gpu < self.size {
            at - self.gpu + self.cpu
        } else {
            at
        }
    }

    /// The other window's address of `at`, if it lies in either window.
    pub fn alias(&self, at: u64) -> Option<u64> {
        let b = self.bound(at);
        if b != at {
            return Some(b);
        }
        let a = self.cpu_of(at);
        (a != at).then_some(a)
    }
}

/// A buffer of the title's as its object says (`rage_gpu_buffer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buffer {
    /// Its memory and its bytes (count x stride).
    pub memory: u64,
    pub len: u64,
    /// mem_flags: cpu_kind in bits 0-1, bit 2 the buffer owns its memory,
    /// `& 0x1F80 == 0x980` a texture.
    pub mem_flags: u16,
    pub bind: u16,
}

impl Buffer {
    /// The heap's cpu kinds (0, 1: the write-combined heap).
    pub fn cpu_kind(&self) -> u8 {
        (self.mem_flags & 3) as u8
    }

    /// The creation allocated the memory (it is the buffer's own).
    pub fn owned_here(&self) -> bool {
        self.mem_flags & 4 != 0 && self.cpu_kind() <= 1
    }

    pub fn texture(&self) -> bool {
        self.mem_flags & 0x1F80 == 0x980
    }

    pub fn end(&self) -> Option<u64> {
        self.memory.checked_add(self.len)
    }
}

/// A title lock as its record says (`rage_tex_lock`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lock {
    /// The pointer handed to the title, and the bytes locked.
    pub ptr: u64,
    pub size: u64,
    /// 1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite.
    pub mode: u8,
    pub resource: Option<Buffer>,
}

thread_local! {
    /// The pointer of the texture lock this thread is giving back, if the
    /// lock was to read only.
    static READ_UNLOCK: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// `tex_unlock` of a texture is about to run on this thread, and its Unmap
/// with it; `read`: the locked pointer, if the lock was to read only.
pub fn note_unlock(read: Option<u64>) {
    READ_UNLOCK.set(read);
}

/// The pointer [`note_unlock`] left for this thread's next Unmap, once.
pub fn take_read_unlock() -> Option<u64> {
    READ_UNLOCK.take()
}

/// A title-stated final range: title addresses `[start, end)` (a streamed
/// chunk at its window-A address, as the pager names it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Final {
    pub start: u64,
    pub end: u64,
    /// No other range has had it.
    pub generation: u64,
    pub class: Class,
    /// Where the class's end events name it: a chunk's address; a buffer's
    /// memory (its allocation, which its release names).
    pub origin: u64,
    /// The class B units the event marked: `(page, units)`, sorted by page.
    pub units: Vec<(PhysPage, u16)>,
}

/// The counters of one class (since the start).
#[derive(Default)]
struct ClassCounts {
    /// Events that made ranges final, and their bytes.
    made: AtomicU64,
    made_bytes: AtomicU64,
    /// Of those bytes, class B (guarded) and not (class A/C or no home).
    class_b_bytes: AtomicU64,
    other_bytes: AtomicU64,
    /// Units made final at once, made pending (final at their push), and
    /// left out (watched by a texture or CPU guard, a kernel write under
    /// way, the page not backed or not guarded).
    units_now: AtomicU64,
    units_pending: AtomicU64,
    units_watched: AtomicU64,
    units_unguarded: AtomicU64,
    units_pinned: AtomicU64,
    /// Ranges ended by reason, units whose generation those ends ended, and
    /// units armed again at those ends (they were open while final).
    ended: [AtomicU64; ENDS],
    units_ended: AtomicU64,
    units_rearmed: AtomicU64,
    /// End events that met no final range.
    ends_idle: AtomicU64,
    /// Events on buffers wholly outside the class B window (class A or C:
    /// nothing guarded or hashed there), and their bytes.
    outside: AtomicU64,
    outside_bytes: AtomicU64,
}

/// Write-lock openers by buffer memory ([`Class::WcHeap`]): only the last
/// unlock of a seen write lock makes the buffer final.
#[derive(Default)]
struct Locks {
    open: std::collections::HashMap<u64, u32>,
}

/// The title-stated final ranges of one engine.
#[derive(Default)]
pub struct Registry {
    map: Mutex<BTreeMap<u64, Final>>,
    /// Ranges in `map` (a lock-free "none" for the hot paths).
    live: AtomicUsize,
    generation: AtomicU64,
    windows: [AtomicU64; 3],
    counts: [ClassCounts; 2],
    locks: Mutex<Locks>,
    /// WcHeap: unlocks that made nothing final (no lock seen open, another
    /// opener left, a read or other mode, a texture, borrowed memory).
    unlock_skipped: [AtomicU64; 5],
    /// WcHeap: write locks seen, unlocks seen.
    lock_events: [AtomicU64; 2],
}

fn lock_map<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why an unlock made nothing final (counted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NotFinal {
    /// No write lock was seen open on the buffer (one that failed).
    NoLock = 0,
    /// Another write lock on the buffer is still open.
    StillOpen = 1,
    /// Not a write lock (mode other than 2).
    NotWrite = 2,
    /// A texture.
    Texture = 3,
    /// Memory the buffer does not own from the heap, or an empty range.
    NotOwned = 4,
}

impl Registry {
    /// Ranges registered now.
    pub fn live(&self) -> usize {
        self.live.load(Relaxed)
    }

    /// Notes the pager's windows an event read.
    pub fn note_windows(&self, w: Windows) {
        if w.size == 0 {
            return;
        }
        self.windows[0].store(w.cpu, Relaxed);
        self.windows[1].store(w.size, Relaxed);
        self.windows[2].store(w.gpu, Relaxed);
    }

    /// The pager's windows last told.
    pub fn windows(&self) -> Windows {
        Windows {
            cpu: self.windows[0].load(Relaxed),
            size: self.windows[1].load(Relaxed),
            gpu: self.windows[2].load(Relaxed),
        }
    }

    /// The final range holding title address `at` (either pager window):
    /// its class and generation.
    pub fn class_at(&self, at: u64) -> Option<(Class, u64)> {
        if self.live() == 0 {
            return None;
        }
        let at = self.windows().cpu_of(at);
        let map = lock_map(&self.map);
        map.range(..=at)
            .next_back()
            .filter(|(_, f)| f.end > at)
            .map(|(_, f)| (f.class, f.generation))
    }

    /// The final ranges sharing a byte with `[from, to)` (window-A or plain
    /// title addresses), in address order.
    pub fn meeting(&self, from: u64, to: u64) -> Vec<Final> {
        if self.live() == 0 || from >= to {
            return Vec::new();
        }
        let map = lock_map(&self.map);
        let mut v: Vec<Final> = map
            .range(..to)
            .rev()
            .take_while(|(_, f)| f.end > from)
            .map(|(_, f)| f.clone())
            .collect();
        v.reverse();
        v
    }

    /// A new generation number.
    pub(crate) fn next_generation(&self) -> u64 {
        self.generation.fetch_add(1, Relaxed) + 1
    }

    /// `f` is final from now on, in place of any range it overlaps; returns
    /// those (ended: [`Ended::Replaced`]).
    pub(crate) fn insert_replacing(&self, f: Final) -> Vec<Final> {
        let mut map = lock_map(&self.map);
        let gone = Self::take_overlapping(&mut map, f.start, f.end);
        map.insert(f.start, f);
        self.live.store(map.len(), Relaxed);
        gone
    }

    /// Takes the ranges sharing a byte with `[from, to)` out.
    pub(crate) fn remove_overlapping(&self, from: u64, to: u64) -> Vec<Final> {
        if self.live() == 0 || from >= to {
            return Vec::new();
        }
        let mut map = lock_map(&self.map);
        let gone = Self::take_overlapping(&mut map, from, to);
        self.live.store(map.len(), Relaxed);
        gone
    }

    /// Takes the ranges of `class` whose origin is `origin` out (a buffer's:
    /// they lie in its allocation, from its start on).
    pub(crate) fn remove_origin(&self, class: Class, origin: u64) -> Vec<Final> {
        if self.live() == 0 {
            return Vec::new();
        }
        let mut map = lock_map(&self.map);
        let keys: Vec<u64> = map
            .range(origin..)
            .take_while(|(_, f)| f.origin == origin || f.start == origin)
            .filter(|(_, f)| f.class == class && f.origin == origin)
            .map(|(&k, _)| k)
            .collect();
        let gone = keys.iter().filter_map(|k| map.remove(k)).collect();
        self.live.store(map.len(), Relaxed);
        gone
    }

    fn take_overlapping(map: &mut BTreeMap<u64, Final>, from: u64, to: u64) -> Vec<Final> {
        let keys: Vec<u64> = map
            .range(..to)
            .rev()
            .take_while(|(_, f)| f.end > from)
            .map(|(&k, _)| k)
            .collect();
        let mut gone: Vec<Final> = keys.iter().filter_map(|k| map.remove(k)).collect();
        gone.reverse();
        gone
    }

    // ---- write locks (WcHeap) ----------------------------------------------

    /// A write lock (any mode but read) opens on the buffer at `memory`.
    pub(crate) fn lock_opened(&self, memory: u64) {
        self.lock_events[0].fetch_add(1, Relaxed);
        *lock_map(&self.locks).open.entry(memory).or_insert(0) += 1;
    }

    /// A lock on the buffer at `memory` closes: `Some(true)` if it was the
    /// last opener of a lock seen open, `Some(false)` if another is still
    /// open, `None` if none was seen.
    pub(crate) fn lock_closed(&self, memory: u64) -> Option<bool> {
        self.lock_events[1].fetch_add(1, Relaxed);
        let mut l = lock_map(&self.locks);
        let n = l.open.get_mut(&memory)?;
        *n -= 1;
        if *n == 0 {
            l.open.remove(&memory);
            Some(true)
        } else {
            Some(false)
        }
    }

    /// The buffer at `memory` is gone: no lock on it is open any more.
    pub(crate) fn lock_forget(&self, memory: u64) {
        lock_map(&self.locks).open.remove(&memory);
    }

    pub(crate) fn unlock_skipped(&self, why: NotFinal) {
        self.unlock_skipped[why as usize].fetch_add(1, Relaxed);
    }

    // ---- counters --------------------------------------------------------------

    fn c(&self, class: Class) -> &ClassCounts {
        &self.counts[class as usize]
    }

    pub(crate) fn count_made(&self, class: Class, bytes: u64, class_b: u64) {
        let c = self.c(class);
        c.made.fetch_add(1, Relaxed);
        c.made_bytes.fetch_add(bytes, Relaxed);
        c.class_b_bytes.fetch_add(class_b, Relaxed);
        c.other_bytes
            .fetch_add(bytes.saturating_sub(class_b), Relaxed);
    }

    pub(crate) fn count_marks(&self, class: Class, m: &crate::guard::HookMark) {
        let c = self.c(class);
        c.units_now.fetch_add(m.now, Relaxed);
        c.units_pending.fetch_add(m.pending, Relaxed);
        c.units_watched.fetch_add(m.watched, Relaxed);
        c.units_unguarded.fetch_add(m.unguarded, Relaxed);
        c.units_pinned.fetch_add(m.pinned, Relaxed);
    }

    pub(crate) fn count_ended(&self, class: Class, why: Ended, units: u64, rearmed: u64) {
        let c = self.c(class);
        c.ended[why as usize].fetch_add(1, Relaxed);
        c.units_ended.fetch_add(units, Relaxed);
        c.units_rearmed.fetch_add(rearmed, Relaxed);
    }

    pub(crate) fn count_outside(&self, class: Class, bytes: u64) {
        let c = self.c(class);
        c.outside.fetch_add(1, Relaxed);
        c.outside_bytes.fetch_add(bytes, Relaxed);
    }

    /// Events outside the class B window and their bytes, for a class.
    pub fn outside(&self, class: Class) -> (u64, u64) {
        let c = self.c(class);
        (c.outside.load(Relaxed), c.outside_bytes.load(Relaxed))
    }

    pub(crate) fn count_idle_end(&self, class: Class) {
        self.c(class).ends_idle.fetch_add(1, Relaxed);
    }

    /// The counters as one line part (the backend's 10 s line).
    pub fn report(&self) -> String {
        let mut out = String::new();
        for class in Class::ALL {
            let c = self.c(class);
            let l = |a: &AtomicU64| a.load(Relaxed);
            if !out.is_empty() {
                out.push(' ');
            }
            let ended: Vec<String> = END_NAMES
                .iter()
                .zip(&c.ended)
                .filter(|(_, n)| n.load(Relaxed) != 0)
                .map(|(name, n)| format!("{name}={}", n.load(Relaxed)))
                .collect();
            out.push_str(&format!(
                "{}[on={} made={} mb={} class_b_mb={} other_mb={} units_now={} pending={} watched={} unguarded={} pinned={} ended({}) units_ended={} rearmed={} idle_ends={} outside={}/{}mb]",
                class.name(),
                u8::from(class_on(class)),
                l(&c.made),
                l(&c.made_bytes) >> 20,
                l(&c.class_b_bytes) >> 20,
                l(&c.other_bytes) >> 20,
                l(&c.units_now),
                l(&c.units_pending),
                l(&c.units_watched),
                l(&c.units_unguarded),
                l(&c.units_pinned),
                ended.join(" "),
                l(&c.units_ended),
                l(&c.units_rearmed),
                l(&c.ends_idle),
                l(&c.outside),
                l(&c.outside_bytes) >> 20,
            ));
        }
        let s: Vec<u64> = self
            .unlock_skipped
            .iter()
            .map(|a| a.load(Relaxed))
            .collect();
        out.push_str(&format!(
            " live={} locks={}/{} unlock_skipped[nolock={} open={} mode={} tex={} owned={}]",
            self.live(),
            self.lock_events[0].load(Relaxed),
            self.lock_events[1].load(Relaxed),
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
        ));
        out
    }

    /// Ended counts by reason, for a class (tests).
    pub fn ended_count(&self, class: Class, why: Ended) -> u64 {
        self.c(class).ended[why as usize].load(Relaxed)
    }

    /// Units made final at once and pending, for a class (tests).
    pub fn marked(&self, class: Class) -> (u64, u64) {
        let c = self.c(class);
        (c.units_now.load(Relaxed), c.units_pending.load(Relaxed))
    }

    /// Bytes made final in class B and in other classes, for a class.
    pub fn made_bytes(&self, class: Class) -> (u64, u64) {
        let c = self.c(class);
        (c.class_b_bytes.load(Relaxed), c.other_bytes.load(Relaxed))
    }
}

// ---- other consumers ---------------------------------------------------------

/// What is told when final ranges of a class end at the title's own end
/// event (a chunk released, a buffer's memory given back, a write lock
/// opened): the class, the reason and the title range `[start, end)`.
pub type ReleaseListener = fn(Class, Ended, u64, u64);

static LISTENERS: std::sync::RwLock<Vec<ReleaseListener>> = std::sync::RwLock::new(Vec::new());

/// Registers `f` to hear every end of title-stated final ranges (e.g. the
/// texture side dropping what it keeps of a released streamed chunk). It
/// runs on the title thread of the event, before the title's function
/// gives the range back: it must not block on the submitting thread.
pub fn on_release(f: ReleaseListener) {
    LISTENERS.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

pub(crate) fn notify(class: Class, why: Ended, start: u64, end: u64) {
    let l = LISTENERS.read().unwrap_or_else(|e| e.into_inner());
    for f in l.iter() {
        f(class, why, start, end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_map_a_to_b_and_back() {
        let w = Windows {
            cpu: 0x4_0000_0000,
            size: 0x6_0000_0000,
            gpu: 0xa_0000_0000,
        };
        assert_eq!(w.bound(0x4_0001_0000), 0xa_0001_0000);
        assert_eq!(w.bound(0x3_ffff_ffff), 0x3_ffff_ffff, "below A: itself");
        assert_eq!(w.bound(0xa_0000_0000), 0xa_0000_0000, "past A: itself");
        assert_eq!(w.cpu_of(0xa_0001_0000), 0x4_0001_0000);
        assert_eq!(w.alias(0x4_0000_0010), Some(0xa_0000_0010));
        assert_eq!(w.alias(0xa_0000_0010), Some(0x4_0000_0010));
        assert_eq!(w.alias(0x1_0000_0000), None);
        assert_eq!(Windows::default().bound(5), 5, "no windows told");
    }

    fn fin(start: u64, end: u64, class: Class, generation: u64) -> Final {
        Final {
            start,
            end,
            generation,
            class,
            origin: start,
            units: Vec::new(),
        }
    }

    #[test]
    fn registry_replaces_overlaps_and_finds_by_address() {
        let r = Registry::default();
        assert!(
            r.insert_replacing(fin(0x1000, 0x3000, Class::Streamed, 1))
                .is_empty()
        );
        assert!(
            r.insert_replacing(fin(0x5000, 0x6000, Class::WcHeap, 2))
                .is_empty()
        );
        assert_eq!(r.class_at(0x2fff), Some((Class::Streamed, 1)));
        assert_eq!(r.class_at(0x3000), None);
        assert_eq!(r.class_at(0x5000), Some((Class::WcHeap, 2)));
        // A placement over part of the first replaces it whole.
        let gone = r.insert_replacing(fin(0x2000, 0x4000, Class::Streamed, 3));
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].generation, 1);
        assert_eq!(r.live(), 2);
        assert_eq!(r.meeting(0, 0x10000).len(), 2);
        assert_eq!(r.remove_overlapping(0x3fff, 0x5001).len(), 2);
        assert_eq!(r.live(), 0);
        assert_eq!(r.class_at(0x2000), None);
    }

    #[test]
    fn registry_ends_a_buffer_by_its_origin() {
        let r = Registry::default();
        let mut a = fin(0x1000, 0x2000, Class::WcHeap, 1);
        a.origin = 0x1000;
        let mut b = fin(0x2000, 0x3000, Class::WcHeap, 2);
        b.origin = 0x1000;
        let mut c = fin(0x3000, 0x4000, Class::WcHeap, 3);
        c.origin = 0x3000;
        r.insert_replacing(a);
        r.insert_replacing(b);
        r.insert_replacing(c);
        let gone = r.remove_origin(Class::WcHeap, 0x1000);
        assert_eq!(
            gone.iter().map(|f| f.generation).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(r.live(), 1);
        assert!(r.remove_origin(Class::Streamed, 0x3000).is_empty());
    }

    #[test]
    fn class_at_finds_a_window_b_address() {
        let r = Registry::default();
        r.note_windows(Windows {
            cpu: 0x10_0000,
            size: 0x10_0000,
            gpu: 0x80_0000,
        });
        r.insert_replacing(fin(0x10_1000, 0x10_2000, Class::Streamed, 7));
        assert_eq!(r.class_at(0x80_1800), Some((Class::Streamed, 7)));
    }

    #[test]
    fn write_locks_count_their_openers() {
        let r = Registry::default();
        assert_eq!(r.lock_closed(0x10), None, "never seen open");
        r.lock_opened(0x10);
        r.lock_opened(0x10);
        assert_eq!(r.lock_closed(0x10), Some(false), "one still open");
        assert_eq!(r.lock_closed(0x10), Some(true), "the last opener");
        assert_eq!(r.lock_closed(0x10), None);
        r.lock_opened(0x20);
        r.lock_forget(0x20);
        assert_eq!(r.lock_closed(0x20), None);
    }

    #[test]
    fn switches_default_on() {
        // Only checks the parser (the OnceLocks read the process's env).
        assert!(switch("VICTORY_VK_FINALS_TEST_UNSET_SWITCH", true));
        assert!(!switch("VICTORY_VK_FINALS_TEST_UNSET_SWITCH", false));
    }
}
