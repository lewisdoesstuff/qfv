//! `VICTORY_POOL_BUFFERS` (reaudit 12-01, victory-notes/reaudit/
//! our-kernel-time-2026-12-01.md, B): a host list's own upload buffers
//! ([`crate::host::HostList::upload`], scratch too big for a chunk) and the
//! read-back buffers of texture-to-buffer copies are taken from a pool by
//! size class and go back to it when the list is reset, instead of being
//! made (a committed resource: a graphics-kernel call) for every copy and
//! destroyed at every reset (4.5 ms a frame of kernel time, run 961).
//!
//! A list is reset only after its last submission finished, so a buffer
//! back in the pool is one the card is done with (the same fence gate the
//! plain drop relied on). Classes are powers of two from 64 KiB to 16 MiB;
//! a bigger buffer is made and dropped as before. At most [`MOST_BYTES`]
//! of each kind are kept; a buffer that would pass it is dropped.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The smallest class.
const LEAST: u64 = 64 << 10;
/// The biggest class: bigger buffers are not pooled.
const MOST_ONE: u64 = 16 << 20;
/// The bytes kept of each kind.
const MOST_BYTES: u64 = 128 << 20;

/// Whether the pool is used (on by default since run 990, -0.7 ms wall;
/// `VICTORY_POOL_BUFFERS=0` turns it off; an A/B bit).
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_POOL_BUFFERS", on)
}

/// What a pooled buffer is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// In the upload heap, mapped for good (its address kept).
    Upload = 0,
    /// In the read-back heap, in the copy-destination state, not mapped.
    ReadBack = 1,
}

/// A pooled buffer a list holds until its reset, then gives back
/// ([`give_all`]).
pub(crate) struct Held {
    kind: Kind,
    class: u64,
    buffer: ID3D12Resource,
    /// The mapped address of an upload buffer (0: none).
    data: usize,
}

struct Pool {
    /// (class, buffer, mapped address).
    free: Vec<(u64, ID3D12Resource, usize)>,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapped address is plain
// data, used only by whoever takes the buffer.
unsafe impl Send for Pool {}

static POOLS: [Mutex<Pool>; 2] = [
    Mutex::new(Pool {
        free: Vec::new(),
        bytes: 0,
    }),
    Mutex::new(Pool {
        free: Vec::new(),
        bytes: 0,
    }),
];

/// Since the start: upload buffers taken from the pool, made for it,
/// read-back buffers taken, made; buffers dropped for the cap.
pub(crate) static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The class for `size` bytes, or none (too big to pool).
pub(crate) fn class(size: u64) -> Option<u64> {
    (size <= MOST_ONE).then(|| size.max(LEAST).next_power_of_two())
}

fn take(kind: Kind, class: u64) -> Option<(ID3D12Resource, usize)> {
    let mut pool = POOLS[kind as usize]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let at = pool.free.iter().rposition(|(c, _, _)| *c == class)?;
    let (_, buffer, data) = pool.free.swap_remove(at);
    pool.bytes -= class;
    Some((buffer, data))
}

/// An upload buffer of at least `size` bytes, mapped: from the pool or
/// made at its class's size, with the [`Held`] the list keeps. None: too
/// big to pool, or none could be made.
pub(crate) fn upload(host: &crate::host::Host, size: u64) -> Option<(Held, *mut u8)> {
    let class = class(size)?;
    let (buffer, data) = match take(Kind::Upload, class) {
        Some(found) => {
            COUNTS[0].fetch_add(1, Relaxed);
            found
        }
        None => {
            COUNTS[1].fetch_add(1, Relaxed);
            let (buffer, data) = host.upload_buffer(class)?;
            (buffer, data as usize)
        }
    };
    let held = Held {
        kind: Kind::Upload,
        class,
        buffer,
        data,
    };
    Some((held, data as *mut u8))
}

/// A read-back buffer of at least `size` bytes, in the copy-destination
/// state, as [`upload`].
pub(crate) fn read_back(host: &crate::host::Host, size: u64) -> Option<Held> {
    let class = class(size)?;
    let buffer = match take(Kind::ReadBack, class) {
        Some((buffer, _)) => {
            COUNTS[2].fetch_add(1, Relaxed);
            buffer
        }
        None => {
            COUNTS[3].fetch_add(1, Relaxed);
            host.read_back_buffer(class)?
        }
    };
    Some(Held {
        kind: Kind::ReadBack,
        class,
        buffer,
        data: 0,
    })
}

impl Held {
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }
}

/// Gives back what a reset list held (its last submission finished).
pub(crate) fn give_all(held: &mut Vec<Held>) {
    for h in held.drain(..) {
        let mut pool = POOLS[h.kind as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pool.bytes + h.class > MOST_BYTES {
            drop(pool);
            COUNTS[4].fetch_add(1, Relaxed);
            continue;
        }
        pool.bytes += h.class;
        pool.free.push((h.class, h.buffer, h.data));
    }
}

/// The bytes kept now: upload, read-back.
pub(crate) fn kept() -> [u64; 2] {
    [0, 1].map(|k| POOLS[k].lock().unwrap_or_else(|e| e.into_inner()).bytes)
}

/// With the video memory line: what the pool did since the start.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let c = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let [up, back] = kept();
    tracing::info!(
        "pooled list buffers since the start (VICTORY_POOL_BUFFERS): upload {} reused, {} made; read-back {} reused, {} made; \
         {} dropped at the cap; kept {} MB upload, {} MB read-back",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        up >> 20,
        back >> 20
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::Interface;

    #[test]
    fn classes_are_powers_of_two_from_64_kib_to_16_mib() {
        assert_eq!(class(1), Some(64 << 10));
        assert_eq!(class(64 << 10), Some(64 << 10));
        assert_eq!(class((64 << 10) + 1), Some(128 << 10));
        assert_eq!(class(16 << 20), Some(16 << 20));
        assert_eq!(class((16 << 20) + 1), None);
    }

    /// A buffer given back is taken again for its class, and only for it;
    /// the cap drops what would pass it.
    #[test]
    fn gpu_pooled_buffers_come_back_by_class() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let (a, data) = upload(host, 100 << 10).unwrap();
        assert!(!data.is_null());
        let raw = a.buffer().as_raw() as usize;
        give_all(&mut vec![a]);
        let (b, again) = upload(host, 70 << 10).unwrap();
        assert_eq!(
            b.buffer().as_raw() as usize,
            raw,
            "the same class: the same buffer"
        );
        assert_eq!(again, data, "still mapped where it was");
        let (c, _) = upload(host, 300 << 10).unwrap();
        assert_ne!(c.buffer().as_raw() as usize, raw, "another class");
        let r = read_back(host, 1000).unwrap();
        let back = r.buffer().as_raw() as usize;
        give_all(&mut vec![b, c, r]);
        assert_eq!(
            read_back(host, 4096).unwrap().buffer().as_raw() as usize,
            back
        );
        // The cap: 16 MiB buffers past 128 MiB are dropped.
        let before = COUNTS[4].load(Relaxed);
        let many: Vec<Held> = (0..9)
            .filter_map(|_| upload(host, 16 << 20).map(|u| u.0))
            .collect();
        give_all(&mut { many });
        assert!(COUNTS[4].load(Relaxed) > before);
        assert!(kept()[0] <= MOST_BYTES);
    }
}
