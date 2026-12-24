//! The scan of a pool that must get smaller: cold pages by the block of card
//! memory they keep.
//!
//! [`PageTable::cold`](super::PageTable::cold) finds pages whose backing can
//! serve others. A block of 64 backings goes back to the driver only when all
//! of them are free, so what makes the pool smaller is chosen by block.

use super::PageTable;
use crate::PhysPage;

/// What [`PageTable::shrink_scan`] may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShrinkRule {
    /// A page not named for more than this many frames is cold.
    pub frames: u32,
    /// Most pages to take.
    pub limit: usize,
    /// Blocks with at most this many pages in use are thinned: their cold
    /// pages go too. A page that comes back goes to a fuller block, so the
    /// block is empty once its last pages go cold (0: only whole blocks).
    pub thin: u32,
    /// Most pages to take of such blocks (they free nothing at once).
    pub thin_limit: usize,
    /// Whether pages the last reclaims took and that came back soon count as
    /// in use.
    pub spare_recalled: bool,
}

/// The pool's blocks as a scan found them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShrinkBlocks {
    /// Blocks with a page in them, and their pages.
    pub blocks: u32,
    pub pages: u32,
    /// Blocks whose every page is cold.
    pub cold: u32,
    /// Of the others, the blocks at most a quarter in use, by what holds
    /// them: a page a descriptor pins, else one the card owns, else one
    /// named lately.
    pub by_pin: u32,
    pub by_card: u32,
    pub by_name: u32,
}

impl PageTable {
    /// The cold pages to take, by `rule`, so that the pool gives back the
    /// most blocks: whole cold blocks first, the least full first, then the
    /// cold pages of thin ones, the thinnest first. `card` says a page is the
    /// card's (it cannot be taken); it runs under the table's lock and must
    /// take none. [`still_cold`](PageTable::still_cold) and
    /// [`clear_backing`](PageTable::clear_backing) check each page again.
    pub fn shrink_scan(
        &self,
        now: u32,
        rule: ShrinkRule,
        card: impl Fn(&PhysPage) -> bool,
    ) -> (Vec<PhysPage>, ShrinkBlocks) {
        #[derive(Clone, Copy, Default)]
        struct Block {
            pages: u32,
            cold: u32,
            pinned: bool,
            card: bool,
        }
        impl Block {
            fn used(&self) -> u32 {
                self.pages - self.cold
            }
        }
        let mut blocks: Vec<Block> = Vec::new();
        let mut cold: Vec<(u32, PhysPage)> = Vec::new();
        {
            let inner = self.lock();
            let recalled = |phys: &PhysPage| {
                rule.spare_recalled
                    && inner
                        .recall
                        .get(phys)
                        .is_some_and(|&at| now.wrapping_sub(at) < inner.recall_frames)
            };
            for (phys, info) in &inner.backed {
                let at = info.backing.block as usize;
                if at >= blocks.len() {
                    blocks.resize(at + 1, Block::default());
                }
                let b = &mut blocks[at];
                b.pages += 1;
                let pinned = inner
                    .aliases
                    .get(phys)
                    .is_some_and(|vas| vas.as_slice().iter().any(|&va| self.pinned(va)));
                let age = now.wrapping_sub(info.stamp);
                if pinned {
                    b.pinned = true;
                } else if card(phys) {
                    b.card = true;
                } else if age > rule.frames && age < 0x8000_0000 && !recalled(phys) {
                    b.cold += 1;
                    cold.push((at as u32, *phys));
                }
            }
        }
        let quarter = blocks.iter().map(|b| b.pages).max().unwrap_or(0) / 4;
        let mut seen = ShrinkBlocks::default();
        for b in blocks.iter().filter(|b| b.pages > 0) {
            seen.blocks += 1;
            seen.pages += b.pages;
            if b.used() == 0 {
                seen.cold += 1;
            } else if b.used() <= quarter {
                *if b.pinned {
                    &mut seen.by_pin
                } else if b.card {
                    &mut seen.by_card
                } else {
                    &mut seen.by_name
                } += 1;
            }
        }
        // (pages in use, pages, block): whole cold blocks first.
        let key = |at: u32| {
            let b = blocks[at as usize];
            (b.used(), b.pages, at)
        };
        cold.retain(|&(at, _)| key(at).0 <= rule.thin);
        cold.sort_unstable_by_key(|&(at, phys)| (key(at), phys));
        let whole = cold.partition_point(|&(at, _)| key(at).0 == 0);
        // The last block taken is taken whole.
        let mut end = rule.limit.min(whole);
        while end > 0 && end < whole && cold[end].0 == cold[end - 1].0 {
            end += 1;
        }
        if end == whole {
            end += rule
                .thin_limit
                .min(rule.limit.saturating_sub(whole))
                .min(cold.len() - whole);
        }
        cold.truncate(end);
        (cold.into_iter().map(|(_, phys)| phys).collect(), seen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Backing;
    use crate::{PAGE, Range, SectionId};

    const A: u64 = 1 << 34;

    fn p(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// Pages `0..n`, four to a block, named at frame 10.
    fn table(n: u32) -> PageTable {
        let t = PageTable::new(Range::new(A, 1 << 30));
        for i in 0..n {
            t.map(A + u64::from(i) * PAGE, p(i));
        }
        t.name(Range::new(A, u64::from(n) * PAGE));
        for ph in t.take_newly_named(10).back {
            t.set_backing(
                ph,
                Backing {
                    block: ph.page / 4,
                    page: ph.page % 4,
                },
            );
        }
        t
    }

    fn name(t: &PageTable, i: u32, frame: u32) {
        t.name(Range::new(A + u64::from(i) * PAGE, 4));
        t.take_newly_named(frame);
    }

    const RULE: ShrinkRule = ShrinkRule {
        frames: 30,
        limit: 100,
        thin: 0,
        thin_limit: 0,
        spare_recalled: true,
    };

    #[test]
    fn a_shrink_takes_whole_cold_blocks_and_says_what_holds_the_others() {
        let t = table(20);
        // Block 0: named again; 1: pinned; 2: the card's; 3 and 4 are cold.
        name(&t, 1, 95);
        t.pin(Range::new(A + 5 * PAGE, 4));
        let card = |ph: &PhysPage| *ph == p(9);
        let (got, seen) = t.shrink_scan(100, RULE, card);
        assert_eq!(got, (12..20).map(p).collect::<Vec<_>>());
        assert_eq!(
            seen,
            ShrinkBlocks {
                blocks: 5,
                pages: 20,
                cold: 2,
                by_pin: 1,
                by_card: 1,
                by_name: 1
            }
        );
        // A limit inside a block takes the block, and no more.
        let rule = ShrinkRule { limit: 2, ..RULE };
        assert_eq!(t.shrink_scan(100, rule, card).0.len(), 4);
        // The least full one first.
        t.clear_backing(&[p(16), p(17), p(18)]);
        let rule = ShrinkRule { limit: 1, ..RULE };
        assert_eq!(t.shrink_scan(100, rule, card).0, [p(19)]);
        // Nothing is cold yet.
        assert!(t.shrink_scan(35, RULE, card).0.is_empty());
        let rule = ShrinkRule { limit: 0, ..RULE };
        assert!(t.shrink_scan(100, rule, card).0.is_empty());
    }

    #[test]
    fn a_shrink_thins_nearly_cold_blocks_after_the_whole_ones() {
        let t = table(12);
        // Block 0 has two pages in use, block 1 one, block 2 none.
        name(&t, 0, 95);
        name(&t, 1, 95);
        name(&t, 4, 95);
        let rule = ShrinkRule {
            thin: 2,
            thin_limit: 100,
            ..RULE
        };
        let got = t.shrink_scan(100, rule, |_| false).0;
        let want: Vec<PhysPage> = [8, 9, 10, 11, 5, 6, 7, 2, 3].map(p).into();
        assert_eq!(got, want);
        let some = ShrinkRule {
            thin_limit: 2,
            ..rule
        };
        assert_eq!(t.shrink_scan(100, some, |_| false).0, want[..6]);
        let one = ShrinkRule { thin: 1, ..rule };
        assert_eq!(t.shrink_scan(100, one, |_| false).0, want[..7]);
    }

    #[test]
    fn a_page_that_came_back_soon_keeps_its_block_unless_told_otherwise() {
        let t = table(4);
        t.set_recall_frames(600);
        t.note_recalled(&[p(2)], 50);
        assert!(t.shrink_scan(100, RULE, |_| false).0.is_empty());
        let rule = ShrinkRule {
            spare_recalled: false,
            ..RULE
        };
        assert_eq!(t.shrink_scan(100, rule, |_| false).0.len(), 4);
        // Long ago: an ordinary page.
        assert_eq!(t.shrink_scan(700, RULE, |_| false).0.len(), 4);
    }
}
