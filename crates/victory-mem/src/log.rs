//! The producer write log: the only way the card learns title bytes
//! changed. Producers name what they wrote, exactly. The submission drains
//! the log once and moves those bytes, nothing else: no write-watch, no
//! guard faults, no "is it current?" questions. Owner: vk-mem + Sonnet
//! (WP-M2).
//!
//! Class B writes are resolved to **physical pages at record time**
//! ([`WriteLog::record`] does the page-table lookup on the producer's
//! thread), because the title maps pages into the 0x801 range for a moment
//! and unmaps them (274 maps, 289 unmaps a second): resolving at drain time
//! would lose those writes (review A2). Aliases are one physical page, so
//! a write through any of them is pushed once.
//!
//! Class A and C writes need no move (their home is the title's bytes);
//! they are logged only so textures over them are re-uploaded (review A4).

use crate::page::PageTable;
use crate::{PhysRange, Range, TextureId};

/// Who wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Producer {
    /// A DirectStorage request completed into title memory.
    DirectStorage,
    /// xmem mapped physical pages at an address (their current bytes show there).
    XmemMap,
    /// xmem unmapped a momentary view: the page may have been written through it.
    XmemUnmap,
    /// `CopyPageMappings`-style remap, in queue order.
    XmemRemap,
    /// A write hook at a title write site (exact range).
    TitleHook(u16),
    /// Our own HLE code wrote title memory (exact range).
    Hle,
}

impl Producer {
    /// Whether the producer gives exact byte ranges (a write of an inexact
    /// producer never overwrites card-owned bytes; see `own`).
    pub const fn exact(self) -> bool {
        matches!(
            self,
            Producer::DirectStorage | Producer::TitleHook(_) | Producer::Hle
        )
    }
}

/// A drained batch, current up to `upto`.
#[derive(Debug, Default)]
pub struct Drained {
    /// Class B runs to push to card backing (backed pages only; unbacked
    /// pages need nothing until named), coalesced, with exactness.
    pub pushes: Vec<(PhysRange, bool)>,
    /// Textures whose subresources a write touched (any class).
    pub dirty_textures: Vec<(TextureId, u64)>,
    /// Writes with no home (reported, never guessed at).
    pub homeless: Vec<(Range, Producer)>,
    /// Every write with sequence number `<= upto` is in this batch.
    pub upto: u64,
}

/// A multi-producer log. `record` runs on title, HLE and DirectStorage
/// threads and must stay cheap: a page-table lookup and a push into a
/// per-thread buffer (no global lock); `drain` runs on the submitting thread.
pub struct WriteLog {
    // (implementation: WP-M2)
}

impl WriteLog {
    pub fn new() -> WriteLog {
        todo!("WP-M2")
    }

    /// Notes one write of title virtual `range`. Class B parts are resolved
    /// to physical pages now, through `pages`.
    pub fn record(&self, pages: &PageTable, range: Range, producer: Producer) -> u64 {
        todo!("WP-M2")
    }

    /// Notes a write already known by physical page (xmem knows the
    /// section page it is mapping or unmapping).
    pub fn record_phys(&self, runs: &[PhysRange], producer: Producer) -> u64 {
        todo!("WP-M2")
    }

    /// Takes every write so far: class B runs on backed pages (deduped by
    /// physical page, coalesced), textures touched, homeless writes.
    pub fn drain(&self, pages: &PageTable) -> Drained {
        todo!("WP-M2")
    }

    /// The last sequence number handed out.
    pub fn seq(&self) -> u64 {
        todo!("WP-M2")
    }
}

impl Default for WriteLog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Backing;
    use crate::{GpuEpoch, PhysPage, SectionId};

    fn backed() -> PageTable {
        let mut t = PageTable::new();
        let p = PhysPage {
            section: SectionId(1),
            page: 0,
        };
        t.map(0x4000_0000, p);
        t.map(0x5000_0000, p); // an alias
        t.set_backing(p, Backing { block: 0, page: 0 }, GpuEpoch::default());
        t
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn writes_through_two_aliases_push_one_page() {
        let log = WriteLog::new();
        let t = backed();
        log.record(&t, Range::new(0x4000_0000, 0x100), Producer::Hle);
        log.record(&t, Range::new(0x5000_0100, 0x100), Producer::Hle);
        let d = log.drain(&t);
        assert_eq!(d.pushes.len(), 1);
        assert_eq!(d.pushes[0].0.len, 0x200);
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn a_write_through_a_momentary_view_survives_its_unmap() {
        let log = WriteLog::new();
        let mut t = backed();
        let p = PhysPage {
            section: SectionId(1),
            page: 0,
        };
        t.map(0x8010_0000, p);
        log.record(&t, Range::new(0x8010_0000, 0x40), Producer::TitleHook(3));
        t.unmap(0x8010_0000);
        let d = log.drain(&t);
        assert_eq!(d.pushes.len(), 1);
        assert!(d.homeless.is_empty());
    }

    #[test]
    #[ignore = "WP-M2: not built yet"]
    fn record_from_many_threads_loses_nothing() {
        let log = std::sync::Arc::new(WriteLog::new());
        let t = std::sync::Arc::new(backed());
        let hs: Vec<_> = (0..8u64)
            .map(|i| {
                let (log, t) = (log.clone(), t.clone());
                std::thread::spawn(move || {
                    for j in 0..100u64 {
                        log.record(
                            &t,
                            Range::new(0x4000_0000 + (i * 100 + j) * 0x40, 0x40),
                            Producer::Hle,
                        );
                    }
                })
            })
            .collect();
        hs.into_iter().for_each(|h| h.join().unwrap());
        let d = log.drain(&t);
        assert_eq!(
            d.pushes.iter().map(|(r, _)| u64::from(r.len)).sum::<u64>(),
            800 * 0x40
        );
    }
}
