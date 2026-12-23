//! The sharded reverse map and its locks: 64 shards by page of slots, taken in
//! ascending order whenever more than one is held.

use super::*;

/// Wave 11 + Wave 26 + Wave 52: 64-way page-aligned sharded reverse map
/// (`(slot >> 7) & 63`, 128 slots = 1 full 4 KiB OS page per shard) with
/// 64-byte cache-line alignment so parallel `sync_pages` threads stay on one
/// uncontended shard per page with contiguous L1 locality.
pub(super) const REV_SHARDS: usize = 64;
pub(super) const REV_PAGE_SHIFT: u32 = 7;

#[inline]
pub(super) fn rev_shard_of(slot: u32) -> usize {
    ((slot as usize) >> REV_PAGE_SHIFT) & (REV_SHARDS - 1)
}

/// Tests: the sharded reverse map seen whole (Wave 11 sharded it; the tests
/// were written against one map). Reads are a snapshot taken at [`rev`];
/// `set` goes to the slot's shard.
#[cfg(test)]
pub(super) struct RevAll {
    pub(super) by_slot: HashMap<u32, Named>,
    pub(super) by_key: HashMap<TexKey, Vec<u32>>,
}

#[cfg(test)]
impl RevAll {
    pub(super) fn slots_of(&self, key: &TexKey) -> Vec<u32> {
        let mut v = self.by_key.get(key).cloned().unwrap_or_default();
        v.sort_unstable();
        v
    }

    pub(super) fn set(&mut self, slot: u32, n: Named) -> bool {
        rev_slot(slot).set(slot, n)
    }
}

#[cfg(test)]
pub(super) fn rev() -> RevAll {
    let mut all = RevAll {
        by_slot: HashMap::new(),
        by_key: HashMap::new(),
    };
    for s in rev_shards() {
        let g = s.read().unwrap_or_else(|e| e.into_inner());
        for k in g.by_key.keys() {
            all.by_key.entry(*k).or_default().extend(g.slots_of(k));
        }
        for (slot, n) in g.by_slot.iter() {
            all.by_slot.insert(slot, n);
        }
    }
    all
}

/// vk-record-wave3: each shard is a reader-writer lock. Every taker that
/// changes a shard (or must keep it from changing while it writes slots it
/// covers) takes it for writing, as it took the mutex before; only a copy's
/// shards that hold source slots and no destination slot are taken for
/// reading ([`copy_views`], `VICTORY_VK_REV_RW`), so copies out of the same
/// title table run beside each other instead of in turn.
#[repr(align(64))]
pub(super) struct PaddedRev(pub(super) RwLock<Rev>);

impl std::ops::Deref for PaddedRev {
    type Target = RwLock<Rev>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A held reverse-map shard: written ([`RevGuard::W`], every taker but a
/// copy's source-only shards) or read ([`RevGuard::R`]). A read shard is only
/// read: [`std::ops::DerefMut`] on one is a bug (it panics).
pub(super) enum RevGuard {
    R(RwLockReadGuard<'static, Rev>),
    W(RwLockWriteGuard<'static, Rev>),
}

impl std::ops::Deref for RevGuard {
    type Target = Rev;
    #[inline]
    fn deref(&self) -> &Rev {
        match self {
            RevGuard::R(g) => g,
            RevGuard::W(g) => g,
        }
    }
}

impl std::ops::DerefMut for RevGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Rev {
        match self {
            RevGuard::W(g) => g,
            RevGuard::R(_) => unreachable!("a reverse-map shard held for reading is written"),
        }
    }
}

pub(super) fn rev_shards() -> &'static [PaddedRev; REV_SHARDS] {
    static REV: OnceLock<[PaddedRev; REV_SHARDS]> = OnceLock::new();
    REV.get_or_init(|| std::array::from_fn(|i| PaddedRev(RwLock::new(Rev::of_shard(i)))))
}

/// Shard `i` held for writing.
#[inline]
fn rev_write(i: usize) -> RwLockWriteGuard<'static, Rev> {
    rev_shards()[i].write().unwrap_or_else(|e| e.into_inner())
}

/// Shard `i` held for reading (only to read it; tests).
#[cfg(test)]
pub(super) fn rev_read(i: usize) -> RwLockReadGuard<'static, Rev> {
    rev_shards()[i].read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(super) fn rev_slot(slot: u32) -> RwLockWriteGuard<'static, Rev> {
    let m = &rev_shards()[rev_shard_of(slot)];
    // vk-xlat2-1200cyc: with the path meter, the takes that waited and how
    // long (a `try_write` first: the same one RMW when the lock is free).
    if sync_cyc_on() && IN_SYNC.try_with(std::cell::Cell::get).unwrap_or(false) {
        st_add(S_REV_LOCKS, 0);
        match m.try_write() {
            Ok(g) => return g,
            Err(std::sync::TryLockError::Poisoned(e)) => return e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let t = tsc();
                let g = m.write().unwrap_or_else(|e| e.into_inner());
                st(S_REV_WAIT, t);
                return g;
            }
        }
    }
    m.write().unwrap_or_else(|e| e.into_inner())
}

/// Wave 26: lock only the shards whose bit is set in `mask` (each for
/// writing), in ascending shard order (deadlock-free with `rev_slot` and
/// other `rev_masked` / [`rev_masked_rw`] calls).
pub(super) fn rev_masked(mask: u64) -> [Option<RevGuard>; REV_SHARDS] {
    std::array::from_fn(|i| ((mask >> i) & 1 != 0).then(|| RevGuard::W(rev_write(i))))
}

/// vk-record-wave3 (`VICTORY_VK_REV_RW`): the shards of `write` for writing
/// and those of `read` that are not in `write` for reading, in ascending
/// shard order like [`rev_masked`]. Each take tries first and counts in
/// [`COPY_LOCKS`] when it had to wait, how long, and whether the shard held
/// a destination slot (`dst`) or only source slots.
pub(super) fn rev_masked_rw(write: u64, read: u64, dst: u64) -> [Option<RevGuard>; REV_SHARDS] {
    let shards = rev_shards();
    let read = read & !write;
    let mut st = [0u64; COPY_LOCK_STATS];
    let out = std::array::from_fn(|i| {
        let m = &shards[i];
        let waited = |st: &mut [u64; COPY_LOCK_STATS], which: usize, t: std::time::Instant| {
            st[which] += 1;
            st[if (dst >> i) & 1 != 0 {
                CL_DST_WAITED
            } else {
                CL_SRC_WAITED
            }] += 1;
            st[CL_WAIT_NS] += t.elapsed().as_nanos() as u64;
        };
        if (write >> i) & 1 != 0 {
            st[CL_W] += 1;
            Some(RevGuard::W(match m.try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let t = std::time::Instant::now();
                    let g = m.write().unwrap_or_else(|e| e.into_inner());
                    waited(&mut st, CL_W_WAITED, t);
                    g
                }
            }))
        } else if (read >> i) & 1 != 0 {
            st[CL_R] += 1;
            Some(RevGuard::R(match m.try_read() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let t = std::time::Instant::now();
                    let g = m.read().unwrap_or_else(|e| e.into_inner());
                    waited(&mut st, CL_R_WAITED, t);
                    g
                }
            }))
        } else {
            None
        }
    });
    st[CL_CALLS] = 1;
    copy_lock_count(&st);
    out
}

/// [`copy_views`]' shard takes (vk-record-wave3), summed per thread and
/// handed on every [`COPY_LOCK_FLUSH`] copies: copies, shards written,
/// shards read, written takes that waited, read takes that waited, and the
/// waits' ns; then, with the switch's role split whatever it is set to, the
/// waited takes of shards that held only source slots and of shards that
/// held a destination slot.
const COPY_LOCK_STATS: usize = 8;
pub(super) const CL_CALLS: usize = 0;
const CL_W: usize = 1;
const CL_R: usize = 2;
pub(super) const CL_W_WAITED: usize = 3;
const CL_R_WAITED: usize = 4;
pub(super) const CL_WAIT_NS: usize = 5;
const CL_SRC_WAITED: usize = 6;
pub(super) const CL_DST_WAITED: usize = 7;
pub(super) const COPY_LOCK_FLUSH: u32 = 64;
static COPY_LOCKS: [AtomicU64; COPY_LOCK_STATS] = [const { AtomicU64::new(0) }; COPY_LOCK_STATS];

fn copy_lock_count(st: &[u64; COPY_LOCK_STATS]) {
    thread_local! {
        static LOCAL: std::cell::Cell<([u64; COPY_LOCK_STATS], u32)> =
            const { std::cell::Cell::new(([0; COPY_LOCK_STATS], 0)) };
    }
    let _ = LOCAL.try_with(|c| {
        let (mut acc, mut n) = c.get();
        for (a, v) in acc.iter_mut().zip(st) {
            *a += v;
        }
        n += 1;
        if n >= COPY_LOCK_FLUSH {
            for (g, a) in COPY_LOCKS.iter().zip(acc.iter_mut()) {
                if *a != 0 {
                    g.fetch_add(std::mem::take(a), Relaxed);
                }
            }
            n = 0;
        }
        c.set((acc, n));
    });
}

/// [`COPY_LOCKS`] taken (and zeroed), for the 10 s line.
pub(crate) fn take_copy_locks() -> [u64; COPY_LOCK_STATS] {
    std::array::from_fn(|i| COPY_LOCKS[i].swap(0, Relaxed))
}

/// `VICTORY_VK_REV_RW` (vk-record-wave3, on; `=0` off; flips in-run by A/B
/// lap): a copy takes its source-only shards for reading.
pub(crate) fn rev_rw_on() -> bool {
    crate::toggled!("VICTORY_VK_REV_RW", on)
}

/// The shards (bits) that hold slots `start..start + n` (every shard when
/// the run spans them all).
#[inline]
pub(super) fn rev_range_mask(start: usize, n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    if n >= (REV_SHARDS << REV_PAGE_SHIFT) {
        return u64::MAX;
    }
    let mut m = 0u64;
    let p0 = start >> REV_PAGE_SHIFT;
    let p1 = (start + n - 1) >> REV_PAGE_SHIFT;
    for p in p0..=p1 {
        m |= 1u64 << (p & (REV_SHARDS - 1));
    }
    m
}

/// Copies `count` slots from `from` to `to` across the sharded reverse map
/// (caller must have locked every shard touched by `from..from+count` and
/// `to..to+count` via `rev_masked`).
#[cfg(test)]
pub(super) fn copy_sharded(
    shards: &mut [Option<RevGuard>; REV_SHARDS],
    to: u32,
    from: u32,
    count: u32,
) -> (Vec<IndexOp>, Vec<(TexKey, u64)>) {
    let mut s = CopyScratch::new();
    copy_sharded_into(shards, to, from, count, &mut s);
    (s.effects, s.named)
}
