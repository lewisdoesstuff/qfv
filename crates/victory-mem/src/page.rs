//! The physical page table (class B): which physical section page shows at
//! each 64 KiB virtual page, its aliases, its card backing, and the
//! textures that lie over it. Owner: vk-mem (WP-M1 interface, Haiku body).
//!
//! **Naming-by-bound** (Mythos, `stage3-section-views-2026-11-30.md`
//! ~l.303): a page gets card backing when it is first *named* to the card:
//! by a view record at its create call, or by a root, vertex, index, copy
//! or indirect address at a list call. Naming sets a bit (no lock, no
//! lookup). The submission backs and fills the pages named for the first
//! time, before the lists that named them run. A page never named is CPU
//! memory: no backing, no push. (The pool is 6.3 GB mapped; the card can't
//! hold it all and never reads most of it.)

use crate::{GpuEpoch, PAGE, PhysPage, PhysRange, Range, SectionId, TextureId};

/// The card backing of a physical page (backend-defined: block + page).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Backing {
    pub block: u32,
    pub page: u32,
}

/// What the submission must do for pages named since the last one.
#[derive(Debug, Default)]
pub struct NewlyNamed {
    /// Physical pages that need backing (allocate, zero or fill from their
    /// current bytes, then bind at every alias).
    pub back: Vec<PhysPage>,
    /// Virtual pages to bind to an existing backing (a new alias of a
    /// backed page).
    pub alias: Vec<(u64, Backing)>,
}

pub struct PageTable {
    // (implementation: WP-M1)
}

impl PageTable {
    pub fn new() -> PageTable {
        todo!("WP-M1")
    }

    /// xmem mapped physical page `phys` at the 64 KiB virtual page `va`
    /// (inside a class B placeholder). Returns the backing to bind there,
    /// if the page is already backed.
    pub fn map(&mut self, va: u64, phys: PhysPage) -> Option<Backing> {
        todo!("WP-M1")
    }

    /// xmem unmapped the virtual page `va`; returns what showed there.
    pub fn unmap(&mut self, va: u64) -> Option<PhysPage> {
        todo!("WP-M1")
    }

    /// The physical page at `va`, if mapped (record-time resolution of writes).
    pub fn phys_at(&self, va: u64) -> Option<PhysPage> {
        todo!("WP-M1")
    }

    /// `range` of title virtual memory as physical runs (one per page touched).
    pub fn resolve(&self, range: Range) -> Vec<PhysRange> {
        todo!("WP-M1")
    }

    /// Every virtual page `phys` shows at.
    pub fn aliases(&self, phys: PhysPage) -> Vec<u64> {
        todo!("WP-M1")
    }

    /// The card names `range` (any thread; sets bits only).
    pub fn name(&self, range: Range) {
        todo!("WP-M1")
    }

    /// Takes the pages named for the first time since the last call.
    pub fn take_newly_named(&mut self) -> NewlyNamed {
        todo!("WP-M1")
    }

    /// Records the backing made for `phys`.
    pub fn set_backing(&mut self, phys: PhysPage, b: Backing, epoch: GpuEpoch) {
        todo!("WP-M1")
    }

    pub fn backing(&self, phys: PhysPage) -> Option<Backing> {
        todo!("WP-M1")
    }

    /// Backed pages not named since `frames` frames, oldest first, for the
    /// budget to reclaim (their backing goes; they become CPU memory again
    /// until named).
    pub fn cold(&self, frames: u32, limit: usize) -> Vec<PhysPage> {
        todo!("WP-M1")
    }

    /// Drops a section (xmem freed it); returns its backed pages.
    pub fn drop_section(&mut self, s: SectionId) -> Vec<(PhysPage, Backing)> {
        todo!("WP-M1")
    }

    /// Texture `t`'s subresources over pages: `pages[i]` holds bytes of
    /// subresources `masks[i]` (bit per subresource, first 64).
    pub fn watch_texture(&mut self, t: TextureId, pages: &[(u64, u64)]) {
        todo!("WP-M1")
    }

    pub fn forget_texture(&mut self, t: TextureId) {
        todo!("WP-M1")
    }

    /// The textures (and subresource masks) over `phys`.
    pub fn textures_over(&self, phys: PhysPage) -> Vec<(TextureId, u64)> {
        todo!("WP-M1")
    }
}

/// The virtual page holding `addr`.
pub const fn page_of(addr: u64) -> u64 {
    addr & !(PAGE - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(s),
            page,
        }
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn aliases_share_one_backing() {
        let mut t = PageTable::new();
        assert_eq!(t.map(0x4000_0000, p(1, 7)), None);
        t.set_backing(p(1, 7), Backing { block: 0, page: 3 }, GpuEpoch::default());
        assert_eq!(
            t.map(0x5000_0000, p(1, 7)),
            Some(Backing { block: 0, page: 3 })
        );
        let mut a = t.aliases(p(1, 7));
        a.sort();
        assert_eq!(a, vec![0x4000_0000, 0x5000_0000]);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn a_momentary_map_resolves_at_record_time() {
        let mut t = PageTable::new();
        t.map(0x8010_0000, p(2, 1));
        let r = t.resolve(Range::new(0x8010_0100, 0x40));
        t.unmap(0x8010_0000);
        assert_eq!(
            r,
            vec![PhysRange {
                page: p(2, 1),
                offset: 0x100,
                len: 0x40
            }]
        );
        assert_eq!(t.phys_at(0x8010_0000), None);
    }

    #[test]
    #[ignore = "WP-M1: not built yet"]
    fn only_named_pages_ask_for_backing() {
        let mut t = PageTable::new();
        t.map(0x4000_0000, p(1, 0));
        t.map(0x4001_0000, p(1, 1));
        t.name(Range::new(0x4001_0000, 0x100));
        let n = t.take_newly_named();
        assert_eq!(n.back, vec![p(1, 1)]);
        assert!(t.take_newly_named().back.is_empty());
    }
}
