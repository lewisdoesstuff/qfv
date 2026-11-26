//! What host memory was made and let go in the last seconds, said when the
//! host device is removed (`VICTORY_HANG_RING`; on in diagnostics builds,
//! `=0` off; off in release builds unless `=1`).
//!
//! Runs 273, 282, 334 and 343 lost the device to shader page faults
//! (`nvlddmkm` event 13, "MMU Fault", the same ESR words in all four): a
//! shader touched an address the card has no mapping for. Device-removed
//! data names the faulting address, but with it on (`light`) none of seven
//! runs faulted (hangs-2026-11-26.md §7). This ring costs the card nothing:
//! each host copy, card buffer and host texture made or let go is one entry
//! (time, kind, GPU address range or object, bytes), kept ~3 s. On removal
//! it says what went in that time, what was made over a range that went
//! (a reuse), and the newest entries, beside the breadcrumbs of
//! `VICTORY_D3D12_DRED=crumbs` when that is on.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether entries are kept.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_HANG_RING") {
        Some(v) => v != "0",
        None => cfg!(feature = "diagnostics"),
    })
}

/// How long an entry is kept, in microseconds.
const KEEP_US: u64 = 3_000_000;
/// At most this many entries (a sweep can let go of ~2,000 textures at once).
const MOST: usize = 65_536;

/// What an entry is of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A host copy's buffer (title memory copied, or in place).
    Copy,
    /// A host copy's CPU-side staging buffer, with a card side.
    Staging,
    /// A host texture.
    Texture,
    /// Tiles of a pool heap of levels on demand (`crate::tiles`): mapped to
    /// a texture's level at its upload, or given back to the pool. The
    /// address is the heap's place in the pool `<< 40` plus the offset.
    Tiles,
    /// A pool heap of levels on demand dropped (all its tiles free).
    TileHeap,
    /// A host texture made level by level dropped while its reserved
    /// resource still has other references (a host slot keeps it): its
    /// tiles went back to the pool, but the resource still maps them. The
    /// title field holds the reference count.
    TiledOutlived,
}

impl Kind {
    fn text(self) -> &'static str {
        match self {
            Kind::Copy => "host copy",
            Kind::Staging => "staging side",
            Kind::Texture => "host texture",
            Kind::Tiles => "level tiles",
            Kind::TileHeap => "level tile heap",
            Kind::TiledOutlived => "tiled texture outlived by its resource",
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    us: u64,
    made: bool,
    kind: Kind,
    /// The host GPU address (0 for a texture: it has none).
    gpu: u64,
    /// The host object (textures, and to tell objects apart).
    object: usize,
    bytes: u64,
    /// The title address a copy is of (0 for others).
    title: u64,
}

static RING: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());

/// Since the last frame-rate line: entries noted, and nanoseconds spent
/// noting them (what the ring costs the threads that make and let go).
pub(crate) static COST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame-rate line: host textures made level by level that
/// went while their reserved resource still had other references
/// ([`Kind::TiledOutlived`], references the CPU-side view cache holds not
/// counted); counted while the ring is on.
pub(crate) static TILED_OUTLIVED: AtomicU64 = AtomicU64::new(0);

/// Notes that `object` (`bytes` at host GPU address `gpu`, of title memory
/// at `title`) was made (`made`) or let go.
pub(crate) fn note(made: bool, kind: Kind, gpu: u64, object: usize, bytes: u64, title: u64) {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let us = crate::host::now_us();
    {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        while ring
            .front()
            .is_some_and(|e| e.us + KEEP_US < us || ring.len() >= MOST)
        {
            ring.pop_front();
        }
        ring.push_back(Entry {
            us,
            made,
            kind,
            gpu,
            object,
            bytes,
            title,
        });
    }
    COST[0].fetch_add(1, Ordering::Relaxed);
    COST[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// What the ring holds, for the removal report: the totals by kind of
/// what was made and let go in the last ~3 s, every range made over one
/// let go before it in that time (at most 32), and the newest `newest`
/// entries. Waits for no lock: an empty answer if the ring is busy.
pub(crate) fn report(newest: usize) -> String {
    if !on() {
        return "off (VICTORY_HANG_RING=0)".to_owned();
    }
    let Ok(ring) = RING.try_lock() else {
        return "busy (its lock is held where the removal was found)".to_owned();
    };
    report_of(&ring, crate::host::now_us(), newest)
}

/// [`report`] of the entries `ring`, at `now`.
fn report_of(ring: &VecDeque<Entry>, now: u64, newest: usize) -> String {
    let mut text = format!(
        "{} entries over the last {:.1} s",
        ring.len(),
        ring.front()
            .map_or(0.0, |e| now.saturating_sub(e.us) as f64 / 1e6)
    );
    for kind in [
        Kind::Copy,
        Kind::Staging,
        Kind::Texture,
        Kind::Tiles,
        Kind::TileHeap,
        Kind::TiledOutlived,
    ] {
        for made in [false, true] {
            let (n, bytes) = ring
                .iter()
                .filter(|e| e.kind == kind && e.made == made)
                .fold((0, 0), |(n, b), e| (n + 1, b + e.bytes));
            if n > 0 {
                text.push_str(&format!(
                    "; {} {} {n} ({} KiB)",
                    kind.text(),
                    if made { "made" } else { "let go" },
                    bytes >> 10
                ));
            }
        }
    }
    // A range made over one let go earlier in the window: the card may
    // still have work naming the old one (a use after free reads the new).
    let gone: Vec<&Entry> = ring.iter().filter(|e| !e.made && e.gpu != 0).collect();
    let mut reused = Vec::new();
    for e in ring.iter().filter(|e| e.made && e.gpu != 0) {
        if let Some(g) = gone.iter().find(|g| {
            g.us <= e.us && g.gpu < e.gpu + e.bytes.max(1) && e.gpu < g.gpu + g.bytes.max(1)
        }) {
            reused.push((g, e));
            if reused.len() == 32 {
                break;
            }
        }
    }
    text.push_str(&format!(
        "; {} made over a range let go first",
        reused.len()
    ));
    for (g, e) in &reused {
        text.push_str(&format!(
            "\n  {} {:#x}+{:#x} (title {:#x}) let go {:.1} ms before the removal, {} {:#x}+{:#x} (title {:#x}) made there {:.1} ms after",
            g.kind.text(),
            g.gpu,
            g.bytes,
            g.title,
            now.saturating_sub(g.us) as f64 / 1e3,
            e.kind.text(),
            e.gpu,
            e.bytes,
            e.title,
            e.us.saturating_sub(g.us) as f64 / 1e3,
        ));
    }
    text.push_str(&format!("\n  the newest {newest}, newest last:"));
    let skip = ring.len().saturating_sub(newest);
    for e in ring.iter().skip(skip) {
        text.push_str(&format!(
            "\n  {:.1} ms before: {} {} {:#x}+{:#x} object {:#x} title {:#x}",
            now.saturating_sub(e.us) as f64 / 1e3,
            e.kind.text(),
            if e.made { "made" } else { "let go" },
            e.gpu,
            e.bytes,
            e.object,
            e.title,
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range made over one let go shows as a reuse; others don't; the
    /// totals count each kind.
    #[test]
    fn a_range_made_over_one_let_go_is_named() {
        // A ring of the test's own: other tests' threads let real copies go
        // into the shared one meanwhile.
        let entry = |us, made, kind, gpu, object, bytes, title| Entry {
            us,
            made,
            kind,
            gpu,
            object,
            bytes,
            title,
        };
        let ring: VecDeque<Entry> = [
            entry(1, true, Kind::Copy, 0x1_0000, 1, 0x1000, 0x7000),
            entry(2, false, Kind::Copy, 0x1_0000, 1, 0x1000, 0x7000),
            entry(3, true, Kind::Copy, 0x1_0800, 2, 0x1000, 0x9000),
            entry(4, true, Kind::Copy, 0x2_0000, 3, 0x1000, 0xa000),
            entry(5, false, Kind::Texture, 0, 4, 0x4000, 0),
        ]
        .into();
        let text = report_of(&ring, 10, 8);
        assert!(text.contains("1 made over a range let go first"), "{text}");
        assert!(text.contains("host copy let go 1 (4 KiB)"), "{text}");
        assert!(text.contains("host copy made 3 (12 KiB)"), "{text}");
        assert!(text.contains("host texture let go 1 (16 KiB)"), "{text}");
        assert!(text.contains("title 0x9000) made there"), "{text}");
    }
}
