//! Host-memory counters of the vk memory side (WP-M21, run 1133's host RAM
//! exhaustion). Lock-free statics, read once a minute by victory-gpu's
//! `vk_hostmem::tick`; the writers are one `fetch_add` or `fetch_max` each,
//! so they may sit on the submitter's path.
//!
//! What they say:
//! - **staging slabs**: bytes of mapped host-visible slabs the ring made, per
//!   direction ([`staging_slab`]), and the bytes of its pieces taken and not
//!   yet recycled with their high-water ([`staging_in_use`]);
//! - **scratch**: capacity of the per-thread class B scratch buffers
//!   (`tex::with_scratch`) kept between calls, with its high-water;
//! - **host buffers**: bytes of mapped `Buf`s (live, made in total, and the
//!   high-water of live). A mapped `Buf` is made in exactly two places,
//!   `Device::buffer` and the staging ring's `make_slab`, and each adds once;
//!   `Device::free` takes it off once. The one path that frees a mapped `Buf`
//!   without `Device::free` is the release's overflow retire closure, which
//!   takes it off itself (audited 12-03: every other `free_memory` call in
//!   the crate is on an image, a title import, a BAR arena or the sparse
//!   pool, none of them a `Buf`). `Backend::read_back` frees through
//!   `Device::free` on every path, a timed-out wait included (deferred to
//!   `Retire`);
//! - **overflow**: one-off buffers the release made because the up ring was
//!   full (count, total bytes, the largest one).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Slab bytes made and not destroyed, `[Up, Down]`.
static SLAB_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Piece bytes taken and not yet free, as of the last ring call, `[Up, Down]`.
static IN_USE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_USE_PEAK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// `Exhausted` refusals, `[Up, Down]`.
static REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Scratch capacity kept by threads now, and its high-water.
static SCRATCH_HELD: AtomicU64 = AtomicU64::new(0);
static SCRATCH_PEAK: AtomicU64 = AtomicU64::new(0);

/// Mapped host-visible `Device::buffer` bytes: live, high-water, made in total.
static HOST_BUF_LIVE: AtomicU64 = AtomicU64::new(0);
static HOST_BUF_PEAK: AtomicU64 = AtomicU64::new(0);
static HOST_BUF_TOTAL: AtomicU64 = AtomicU64::new(0);

/// The release's one-off overflow buffers: made, bytes in total, the largest.
static OVERFLOW_MADE: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_BYTES: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_LARGEST: AtomicU64 = AtomicU64::new(0);

/// The ring made (`+`) or destroyed (`-`) a slab of `bytes` in direction `d`
/// (0 up, 1 down).
pub(crate) fn staging_slab(d: usize, bytes: u64, made: bool) {
    if made {
        SLAB_BYTES[d].fetch_add(bytes, Relaxed);
    } else {
        sub(&SLAB_BYTES[d], bytes);
    }
}

/// The ring's pieces taken and not yet free, per direction, after a call.
pub(crate) fn staging_in_use(now: [u64; 2]) {
    for d in 0..2 {
        IN_USE[d].store(now[d], Relaxed);
        IN_USE_PEAK[d].fetch_max(now[d], Relaxed);
    }
}

/// An `Exhausted` refusal in direction `d`.
pub(crate) fn staging_refused(d: usize) {
    REFUSED[d].fetch_add(1, Relaxed);
}

/// A thread took its scratch (capacity `cap`) out of its slot.
pub(crate) fn scratch_taken(cap: usize) {
    sub(&SCRATCH_HELD, cap as u64);
}

/// A thread put its scratch (capacity `cap`) back.
pub(crate) fn scratch_kept(cap: usize) {
    let now = SCRATCH_HELD.fetch_add(cap as u64, Relaxed) + cap as u64;
    SCRATCH_PEAK.fetch_max(now, Relaxed);
}

/// `Device::buffer` made (`made`) or `Device::free` freed a mapped buffer.
pub fn host_buf(bytes: u64, made: bool) {
    if made {
        let now = HOST_BUF_LIVE.fetch_add(bytes, Relaxed) + bytes;
        HOST_BUF_PEAK.fetch_max(now, Relaxed);
        HOST_BUF_TOTAL.fetch_add(bytes, Relaxed);
    } else {
        sub(&HOST_BUF_LIVE, bytes);
    }
}

type Sites = std::collections::HashMap<u64, (&'static std::panic::Location<'static>, u64)>;
static SITES: std::sync::Mutex<Option<Sites>> = std::sync::Mutex::new(None);

/// Which call site made each live mapped buffer (main 12-04: "other mapped
/// host buffers" grew ~650 MB every 15 s in runs 1300-1304). `at` is
/// `Some` when made, `None` when freed.
pub(crate) fn host_buf_site(
    buffer: ash::vk::Buffer,
    _bytes: u64,
    at: Option<&'static std::panic::Location<'static>>,
) {
    use ash::vk::Handle;
    let mut m = SITES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = m.get_or_insert_with(Default::default);
    match at {
        Some(at) => {
            m.insert(buffer.as_raw(), (at, _bytes));
        }
        None => {
            m.remove(&buffer.as_raw());
        }
    }
}

/// The live mapped buffers by call site, largest first: `file:line=MB/count`.
pub fn host_buf_sites() -> String {
    let m = SITES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(m) = m.as_ref() else {
        return String::new();
    };
    let mut by: std::collections::HashMap<String, (u64, u64)> = Default::default();
    for (at, bytes) in m.values() {
        let e = by
            .entry(format!("{}:{}", at.file(), at.line()))
            .or_default();
        e.0 += bytes;
        e.1 += 1;
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by_key(|b| std::cmp::Reverse(b.1.0));
    v.iter()
        .take(6)
        .map(|(k, (b, n))| format!("{k}={}MB/{n}", b >> 20))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The release made a one-off overflow buffer of `bytes`. Returns its
/// ordinal (1 for the first), exact even when two threads make one at once.
pub(crate) fn overflow(bytes: u64) -> u64 {
    let ordinal = OVERFLOW_MADE.fetch_add(1, Relaxed) + 1;
    OVERFLOW_BYTES.fetch_add(bytes, Relaxed);
    OVERFLOW_LARGEST.fetch_max(bytes, Relaxed);
    ordinal
}

/// Subtracts without wrapping (a counter that missed an add stops at 0).
fn sub(a: &AtomicU64, n: u64) {
    let _ = a.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(n)));
}

/// Every counter, read now (each on its own: not one instant).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Slab bytes the ring holds, `[Up, Down]`.
    pub slab_bytes: [u64; 2],
    /// Piece bytes taken and not free, and the high-water, `[Up, Down]`.
    pub in_use: [u64; 2],
    pub in_use_peak: [u64; 2],
    /// `Exhausted` refusals, `[Up, Down]`.
    pub refused: [u64; 2],
    /// Scratch capacity kept, and its high-water.
    pub scratch_held: u64,
    pub scratch_peak: u64,
    /// Mapped host-visible `Device::buffer` bytes: live, high-water, in total.
    pub host_buf_live: u64,
    pub host_buf_peak: u64,
    pub host_buf_total: u64,
    /// Overflow buffers made, their bytes, the largest.
    pub overflow_made: u64,
    pub overflow_bytes: u64,
    pub overflow_largest: u64,
}

/// The counters now. Lock-free.
pub fn snapshot() -> Snapshot {
    let two = |a: &[AtomicU64; 2]| [a[0].load(Relaxed), a[1].load(Relaxed)];
    Snapshot {
        slab_bytes: two(&SLAB_BYTES),
        in_use: two(&IN_USE),
        in_use_peak: two(&IN_USE_PEAK),
        refused: two(&REFUSED),
        scratch_held: SCRATCH_HELD.load(Relaxed),
        scratch_peak: SCRATCH_PEAK.load(Relaxed),
        host_buf_live: HOST_BUF_LIVE.load(Relaxed),
        host_buf_peak: HOST_BUF_PEAK.load(Relaxed),
        host_buf_total: HOST_BUF_TOTAL.load(Relaxed),
        overflow_made: OVERFLOW_MADE.load(Relaxed),
        overflow_bytes: OVERFLOW_BYTES.load(Relaxed),
        overflow_largest: OVERFLOW_LARGEST.load(Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The counters are process-global and other tests move them (a ring, a
    // scratch use), so every check is a difference. Named `serial_`: it shares
    // global state with the rest of the test binary.

    #[test]
    fn serial_slabs_and_buffers_net_to_zero() {
        let a = snapshot();
        staging_slab(0, 64 << 20, true);
        staging_slab(1, 32 << 20, true);
        let b = snapshot();
        // Other tests' rings add and take back their own slabs: ours is in.
        assert!(b.slab_bytes[0] >= 64 << 20);
        assert!(b.slab_bytes[1] >= 32 << 20);
        staging_slab(0, 64 << 20, false);
        staging_slab(1, 32 << 20, false);
        host_buf(5 << 20, true);
        let c = snapshot();
        assert!(c.host_buf_total >= a.host_buf_total + (5 << 20));
        assert!(c.host_buf_peak >= c.host_buf_live);
        host_buf(5 << 20, false);
    }

    /// Every kind of mapped buffer, made and freed, leaves the live figure
    /// where it started (card test: run single-threaded, as the gpu suite is).
    #[test]
    fn vk_gpu_host_buf_live_returns_to_start_for_every_kind() {
        use ash::vk;

        use crate::mem::staging::{Direction, StagingRing};
        use crate::testkit::Kit;

        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let start = snapshot();

        // A plain mapped buffer: counted, then freed once.
        let a = d
            .buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        assert_eq!(snapshot().host_buf_live, start.host_buf_live + (1 << 20));
        d.free(&a);
        assert_eq!(snapshot().host_buf_live, start.host_buf_live);

        // A device-local buffer has no mapping: never counted.
        let local = d
            .buffer(
                1 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        if local.mapped.is_null() {
            assert_eq!(snapshot().host_buf_live, start.host_buf_live);
        }
        d.free(&local);
        assert_eq!(snapshot().host_buf_live, start.host_buf_live);

        // Staging slabs, both directions: made on demand, freed by `destroy`.
        let ring = StagingRing::new(d, 1 << 20, 2).unwrap();
        let up = ring.take(Direction::Up, 4096, 256).unwrap();
        let down = ring.take(Direction::Down, 4096, 256).unwrap();
        let mid = snapshot();
        assert_eq!(mid.host_buf_live, start.host_buf_live + (2 << 20));
        assert_eq!(mid.slab_bytes[0], start.slab_bytes[0] + (1 << 20));
        assert_eq!(mid.slab_bytes[1], start.slab_bytes[1] + (1 << 20));
        ring.cancel(&[up.ticket, down.ticket]);
        ring.destroy(d);
        let end = snapshot();
        assert_eq!(end.host_buf_live, start.host_buf_live);
        assert_eq!(end.slab_bytes, start.slab_bytes);

        // The read-back timeout shape: the buffer is freed later, from a
        // retire closure, through `Device::free`: once.
        let late = d
            .buffer(1 << 20, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        assert_eq!(snapshot().host_buf_live, start.host_buf_live + (1 << 20));
        let dev: &'static crate::device::Device = &k.dev;
        let closure: Box<dyn FnOnce() + Send> = Box::new(move || dev.free(&late));
        assert_eq!(snapshot().host_buf_live, start.host_buf_live + (1 << 20));
        closure();
        assert_eq!(snapshot().host_buf_live, start.host_buf_live);

        // The high-water kept the biggest moment; the total only grew.
        let last = snapshot();
        assert!(last.host_buf_peak >= start.host_buf_live + (2 << 20));
        // 1 MiB + two 1 MiB slabs + 1 MiB (the device-local one has no mapping).
        assert!(last.host_buf_total >= start.host_buf_total + (4 << 20));
        k.vvl_check().unwrap();
    }

    #[test]
    fn serial_scratch_peak_follows_what_threads_hold() {
        scratch_kept(100 << 20);
        let up = snapshot();
        assert!(up.scratch_peak >= 100 << 20);
        assert!(up.scratch_held >= 100 << 20);
        scratch_taken(100 << 20);
        // Taking more than is held stops at zero, never wraps.
        scratch_taken(usize::MAX / 2);
        assert!(snapshot().scratch_held < 1 << 60);
        scratch_kept(0);
    }

    #[test]
    fn serial_overflow_keeps_the_largest() {
        let before = snapshot();
        overflow(3 << 20);
        overflow(9 << 20);
        overflow(1 << 20);
        let after = snapshot();
        assert_eq!(after.overflow_made, before.overflow_made + 3);
        assert_eq!(after.overflow_bytes, before.overflow_bytes + (13 << 20));
        assert!(after.overflow_largest >= 9 << 20);
    }

    #[test]
    fn serial_overflow_returns_its_ordinal() {
        let before = snapshot().overflow_made;
        let a = overflow(1 << 20);
        let b = overflow(2 << 20);
        assert!(a > before, "{a} after {before}");
        assert!(b > a, "{b} after {a}");
    }

    #[test]
    fn serial_in_use_peak_never_falls() {
        staging_in_use([10 << 20, 4 << 20]);
        let hi = snapshot();
        assert_eq!(hi.in_use, [10 << 20, 4 << 20]);
        staging_in_use([1 << 20, 0]);
        let lo = snapshot();
        assert_eq!(lo.in_use, [1 << 20, 0]);
        assert!(lo.in_use_peak[0] >= 10 << 20);
        assert!(lo.in_use_peak[1] >= 4 << 20);
        staging_refused(0);
        assert!(snapshot().refused[0] >= 1);
    }
}
