//! The title's buffers by address: where each lives in title memory, and
//! [`extent`], the buffer that holds an address.
//!
//! Resource creation registers every buffer the title makes ([`register`])
//! and its release removes it ([`unregister`]). The Vulkan recorder asks
//! which buffer a root view's address is in (`vklist`), and the memory path
//! names the buffer's range for its directory (`vk_mempath`): a root view has
//! no size, and what is left of its buffer is the bound.
//!
//! Re-homed out of `shadow.rs` (Cleanup Stage 2); the table, the snapshot and
//! the answers are unchanged.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod cow;
mod extent_snap;

/// Where a title buffer ends (its start is the table key).
struct Entry {
    end: u64,
}

/// Title buffers by (start address, resource).
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> =
    std::sync::RwLock::new(BTreeMap::new());

/// Moves (under [`BUFFERS`]' write lock) each time a title buffer's (start,
/// end) enters or leaves it: what [`extent`]'s snapshot is keyed by.
static BUFFERS_GEN: AtomicU64 = AtomicU64::new(0);

/// Current title-buffer table generation (changes whenever a buffer is
/// registered or unregistered).
#[inline]
pub(crate) fn generation() -> u64 {
    BUFFERS_GEN.load(Ordering::Acquire)
}

/// [`extent`]'s shared snapshot of [`BUFFERS`] (`extent_snap::Snap`), the
/// count it is of ([`BUFFERS_GEN`]; `u64::MAX` before the first), how many
/// buffers it holds, and the asks answered by the walk since it went stale.
static EXTENT_SNAP: Mutex<Option<Arc<extent_snap::Snap>>> = Mutex::new(None);
static EXTENT_SNAP_GEN: AtomicU64 = AtomicU64::new(u64::MAX);
static EXTENT_SNAP_LEN: AtomicU64 = AtomicU64::new(0);
static EXTENT_STALE_ASKS: AtomicU64 = AtomicU64::new(0);

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    map.insert((start, resource), Entry { end: start + len });
    if cow::on() {
        // Before the count: who reads the count finds this table or a newer.
        let count = BUFFERS_GEN.load(Ordering::SeqCst) + 1;
        cow::added(count, (start, resource), start + len);
    }
    // With the lock held: a count read under the lock is of this table.
    BUFFERS_GEN.fetch_add(1, Ordering::SeqCst);
}

/// The title released it.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    if map.remove(&(start, resource)).is_some() {
        if cow::on() {
            let count = BUFFERS_GEN.load(Ordering::SeqCst) + 1;
            cow::removed(count, (start, resource));
        }
        BUFFERS_GEN.fetch_add(1, Ordering::SeqCst);
    }
}

/// `extent` from a snapshot (on unless `VICTORY_EXTENT_SNAP=0`: the walk of
/// [`BUFFERS`] under its lock on every ask).
fn extent_snap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXTENT_SNAP").is_none_or(|v| v != "0"))
}

/// The snapshot of the table at count `count` or later, if there is one or
/// it is time to make one; `None`: ask the table itself. A stale snapshot is
/// rebuilt (a pass over every buffer) only once the asks answered by the walk
/// since it went stale would have paid for it (~64 buffers a walk), so a run
/// of registrations costs at most about twice the walks it replaces.
fn extent_snapshot(count: u64) -> Option<Arc<extent_snap::Snap>> {
    if EXTENT_SNAP_GEN.load(Ordering::Acquire) != count {
        let len = EXTENT_SNAP_LEN.load(Ordering::Relaxed);
        let asked = EXTENT_STALE_ASKS.fetch_add(1, Ordering::Relaxed) + 1;
        if asked < (len / extent_snap::LOOK as u64).max(4) {
            return None;
        }
    }
    let mut slot = EXTENT_SNAP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = slot.as_ref()
        && s.count >= count
    {
        return Some(s.clone());
    }
    let snap = {
        let map = BUFFERS.read().unwrap_or_else(|e| e.into_inner());
        // Under the lock, the count is this table's (it moves only under
        // the write lock): at least `count`.
        let now = BUFFERS_GEN.load(Ordering::SeqCst);
        Arc::new(extent_snap::Snap::build(
            now,
            map.iter().map(|(key, entry)| (key.0, entry.end)),
        ))
    };
    EXTENT_SNAP_LEN.store(snap.len() as u64, Ordering::Relaxed);
    EXTENT_STALE_ASKS.store(0, Ordering::Relaxed);
    EXTENT_SNAP_GEN.store(snap.count, Ordering::Release);
    *slot = Some(snap.clone());
    Some(snap)
}

/// The title buffer holding `address`, as (start, length), without making
/// a copy of it (vk: a root view's bound, as D3D12's "all that is left of its
/// buffer").
///
/// The answer: among the 64 buffers whose (start, resource) key is highest at
/// or below `address`, the first going down that holds it.
///
/// From a snapshot of the table (`extent_snap`; WPR 1736 / uProf 1737: the
/// walk below was the top hotspot of the render workers): a thread keeps the
/// snapshot while [`BUFFERS_GEN`] stays, and its last 8 answers with the
/// address ranges each holds for (misses too). No lock, no B-tree.
///
/// The snapshot is [`cow::Table`], which each change of the buffers publishes;
/// with `VICTORY_EXTENT_COW=0` a flat one that the asks rebuild.
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    if !extent_snap_on() {
        return extent_tree(address);
    }
    extent_by(address, cow::on())
}

/// [`extent`] from [`cow::Table`] or from [`extent_snap::Snap`].
fn extent_by(address: u64, from_cow: bool) -> Option<(u64, u64)> {
    if from_cow {
        extent_cow(address)
    } else {
        extent_flat(address)
    }
}

fn extent_cow(address: u64) -> Option<(u64, u64)> {
    thread_local! {
        static LOCAL: std::cell::RefCell<extent_snap::Local<cow::Table>> =
            const { std::cell::RefCell::new(extent_snap::Local::new()) };
    }
    let count = BUFFERS_GEN.load(Ordering::Acquire);
    LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.snap.as_ref().is_none_or(|s| s.count != count) {
            // (None: no buffer was ever registered.)
            local.take(cow::current()?);
        } else if let Some(kept) = local.kept(address) {
            return kept;
        }
        let found = local.snap.as_ref()?.find(address);
        local.keep(found);
        found.extent
    })
}

fn extent_flat(address: u64) -> Option<(u64, u64)> {
    thread_local! {
        static LOCAL: std::cell::RefCell<extent_snap::Local<extent_snap::Snap>> =
            const { std::cell::RefCell::new(extent_snap::Local::new()) };
    }
    let count = BUFFERS_GEN.load(Ordering::Acquire);
    LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.snap.as_ref().is_none_or(|s| s.count != count) {
            match extent_snapshot(count) {
                Some(snap) => local.take(snap),
                None => {
                    drop(local);
                    return extent_tree(address);
                }
            }
        } else if let Some(kept) = local.kept(address) {
            return kept;
        }
        let found = local.snap.as_ref().map(|s| s.find(address));
        match found {
            Some(found) => {
                local.keep(found);
                found.extent
            }
            None => {
                drop(local);
                extent_tree(address)
            }
        }
    })
}

/// [`extent`] by a walk of [`BUFFERS`] under its lock.
fn extent_tree(address: u64) -> Option<(u64, u64)> {
    BUFFERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=(address, usize::MAX))
        .rev()
        .take(extent_snap::LOOK)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}
