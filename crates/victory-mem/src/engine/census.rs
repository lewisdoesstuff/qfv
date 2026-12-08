//! VRAM census of the sparse pool's backed pages (vk-cut-vram, 12-08): what
//! the class B backings on the card are held for. Read-only; the backend logs
//! it beside the texture audit (`vk vram census`).
//!
//! A backed page is one 64 KiB backing in the pool. It is held because a
//! heap buffer descriptor pins one of its aliases (`pinned`), a list named it
//! lately (`age`), or the card owns it (a copy-back first). A page whose
//! every byte (through some alias) also lies under live textures' sources is
//! **double-backed**: the textures hold their own detiled copy in the image
//! arena, and this page is title memory read as a buffer, or read by nobody
//! since it was named.

use super::Engine;
use super::tex_bypass::covered;
use crate::{PAGE, Range};

/// Pages per bucket of [`BackedCensus`], all in 64 KiB pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackedCensus {
    /// Every backed page.
    pub pages: u64,
    /// Of them: some alias pinned by a heap buffer descriptor.
    pub pinned: u64,
    /// Not pinned, by frames since last named: `<= 30`, `31..=600`, `> 600`.
    pub age_30: u64,
    pub age_600: u64,
    pub age_old: u64,
    /// Not CPU-owned (the card claimed it: a reclaim needs a copy-back).
    pub card_owned: u64,
    /// Some alias wholly under live texture sources (double-backed), and of
    /// those the ones neither pinned nor named for 30 frames.
    pub under_textures: u64,
    pub under_textures_cold: u64,
    /// Pages with no alias (parked backings still bound).
    pub no_alias: u64,
}

impl Engine {
    /// The census above. The page table's lock is held only to copy the
    /// backed pages out; pins, textures and owners are read after.
    pub fn backed_census(&self) -> BackedCensus {
        let (pages, vas) = self.pages.backed_snapshot();
        let mut c = BackedCensus {
            pages: pages.len() as u64,
            ..BackedCensus::default()
        };
        let mut cpu_check = Vec::with_capacity(pages.len());
        for &(page, age, first, n) in &pages {
            cpu_check.push(page);
            let aliases = &vas[first as usize..(first + n) as usize];
            if aliases.is_empty() {
                c.no_alias += 1;
            }
            let pinned = aliases.iter().any(|&va| self.pages.pinned(va));
            if pinned {
                c.pinned += 1;
            } else if age <= 30 || age >= 0x8000_0000 {
                c.age_30 += 1;
            } else if age <= 600 {
                c.age_600 += 1;
            } else {
                c.age_old += 1;
            }
            let under = !self.textures.is_empty()
                && aliases.iter().any(|&va| {
                    let r = Range::new(va, PAGE);
                    covered(r, self.textures.over(r).into_iter().map(|t| t.1).collect())
                });
            if under {
                c.under_textures += 1;
                if !pinned && age > 30 && age < 0x8000_0000 {
                    c.under_textures_cold += 1;
                }
            }
        }
        c.card_owned = self.owners.split_reclaim(&cpu_check).copy_back_first.len() as u64;
        c
    }

    /// The double-backed pages of [`backed_census`](Engine::backed_census):
    /// per backed page with an alias wholly under live texture sources,
    /// that alias's virtual page start, the page's age in frames since it
    /// was last named, and the first pinned alias of it (if any).
    pub fn backed_under_textures(&self) -> Vec<(u64, u32, Option<u64>)> {
        let (pages, vas) = self.pages.backed_snapshot();
        let mut out = Vec::new();
        if self.textures.is_empty() {
            return out;
        }
        for &(_, age, first, n) in &pages {
            let aliases = &vas[first as usize..(first + n) as usize];
            let under = aliases.iter().copied().find(|&va| {
                let r = Range::new(va, PAGE);
                covered(r, self.textures.over(r).into_iter().map(|t| t.1).collect())
            });
            if let Some(va) = under {
                let pinned = aliases.iter().copied().find(|&va| self.pages.pinned(va));
                out.push((va, age, pinned));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::Engine;
    use crate::page::Backing;
    use crate::{ArenaId, Class, Home, Kind, PAGE, PhysPage, Range, SectionId, TextureId};

    const POOL: Range = Range::new(1 << 34, 1 << 30);
    const A: u64 = 1 << 34;

    fn engine() -> Engine {
        let e = Engine::new(POOL);
        e.edit_ranges(|t| {
            t.insert(
                POOL,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        e
    }

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// vk-cut-sparse-dup: a weak name backs the pages of its range that no
    /// texture covers whole, and leaves out the rest; a strong name of a
    /// left-out page still backs it.
    #[test]
    fn a_weak_name_leaves_out_pages_wholly_under_textures() {
        let e = engine();
        for i in 0..4u32 {
            e.map(A + u64::from(i) * PAGE, pg(i));
        }
        // A texture over all of page 1 and half of page 2.
        e.textures
            .watch(TextureId(9), Range::new(A + PAGE, PAGE + PAGE / 2));
        e.name_weak(&[Range::new(A, 4 * PAGE)]);
        let plan = e.begin_submission(1, &[]);
        let mut back: Vec<u32> = plan.back.iter().map(|p| p.page).collect();
        back.sort_unstable();
        assert_eq!(back, vec![0, 2, 3], "page 1 is wholly under the texture");
        // The same page named strongly is backed.
        let plan = e.begin_submission(2, &[Range::new(A + PAGE, 16)]);
        assert_eq!(plan.back, vec![pg(1)]);
    }

    #[test]
    fn the_census_splits_backed_pages_by_age_and_textures() {
        let e = engine();
        // Two pages, both named and backed at frame 1.
        e.map(A, pg(0));
        e.map(A + PAGE, pg(1));
        let plan = e.begin_submission(1, &[Range::new(A, 2 * PAGE)]);
        assert_eq!(plan.back.len(), 2);
        for (i, &p) in plan.back.iter().enumerate() {
            e.backed(
                p,
                Backing {
                    block: 0,
                    page: i as u32,
                },
            );
        }
        // A live texture over the whole of the first page only.
        e.textures.watch(TextureId(7), Range::new(A, PAGE));
        let c = e.backed_census();
        assert_eq!(c.pages, 2);
        assert_eq!(c.pinned, 0);
        assert_eq!(c.age_30, 2, "named this frame");
        assert_eq!(c.under_textures, 1);
        assert_eq!(c.under_textures_cold, 0, "named lately is not cold");
        assert_eq!(c.no_alias, 0);
        // Much later, with the second page named again: the first is old
        // and double-backed.
        let _ = e.begin_submission(1000, &[Range::new(A + PAGE, PAGE)]);
        let c = e.backed_census();
        assert_eq!(c.age_old, 1);
        assert_eq!(c.age_30, 1);
        assert_eq!(c.under_textures_cold, 1);
    }
}
