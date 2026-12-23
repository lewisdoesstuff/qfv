//! Slot to reverse-map entry: what a texture slot was written with, and the
//! presence bits that let a writer skip a shard that holds nothing for it.
//!
//! Invariant: a slot's presence bit is set while (and only while) one of the
//! tracked maps holds an entry for it; both change under the shard's lock.

use super::*;

// ---- the reverse map ----------------------------------------------------

/// What a texture slot was written with: the record (so [`repoint()`] can
/// decode it again), the texture it names and the image it shows now. Its
/// [`Hot`] part is what the sync reads and writes; `view` is read only to
/// decode the record again ([`repoint()`], [`prepare_views`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Named {
    pub(super) hot: Hot,
    pub(super) view: View,
}

/// Wave 27A: the part of a [`Named`] the sync's hot paths use (~104 bytes
/// of the ~232): the key, the texture, the image, the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hot {
    pub(super) key: TexKey,
    pub(super) unordered: bool,
    /// The `VkTexture` it was made against (0: none was, a null).
    pub(super) texture_id: u64,
    /// The image the heap slot names (`None`: a null of its kind).
    pub(super) image: Option<vk::Image>,
}

impl std::ops::Deref for Named {
    type Target = Hot;
    #[inline]
    fn deref(&self) -> &Hot {
        &self.hot
    }
}

impl Named {
    #[inline]
    pub(super) fn new(
        key: TexKey,
        view: View,
        unordered: bool,
        texture_id: u64,
        image: Option<vk::Image>,
    ) -> Named {
        Named {
            hot: Hot {
                key,
                unordered,
                texture_id,
                image,
            },
            view,
        }
    }

    /// The same record showing `image` (against `texture_id`).
    #[inline]
    pub(super) fn showing(mut self, texture_id: u64, image: Option<vk::Image>) -> Named {
        self.hot.texture_id = texture_id;
        self.hot.image = image;
        self
    }
}

/// `VICTORY_VK_W27A_OPT` and `VICTORY_VK_W27A_HOT_REV` (both default on;
/// either `=0`: one array of whole entries, as before). Read once: each map
/// keeps the layout it was made with.
fn hot_rev_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "0");
        !off("VICTORY_VK_W27A_OPT") && !off("VICTORY_VK_W27A_HOT_REV")
    })
}

/// [`hot_rev_on`], for the 10 s line.
pub(crate) fn hot_rev_enabled() -> bool {
    hot_rev_on()
}

/// Wave 49: direct-indexed `slot -> Named` map backed by a `Vec` of entries
/// and a `slot >> shift -> u32` index table (`u32::MAX` = absent).
/// Eliminates `FxHashMap<u32, Named>` hashing & 152-byte bucket probing in
/// `Rev::remove` (2.44% of exe, CPI 2.04) and `Rev::set` (2.07%, CPI 2.15)
/// while keeping RAM overhead tiny (~4.8 MB across all 64 shards).
///
/// vk-desc-micro-opt (uProf 1884: `SlotMap::remove` 5.3k samples at IPC
/// 0.73): a removed entry leaves a hole on a free list instead of the last
/// entry moving into it (a second random entry read and write, and its
/// slot's index rewritten); an insert fills a hole first.
///
/// Wave 27A (`VICTORY_VK_W27A_HOT_REV`): the entries are split in two
/// arrays by position, the [`Hot`] parts (~104 bytes) and their views
/// (128), so the sync's lookups, compares and removes touch the hot part
/// only; a rewrite of the same view leaves its line clean. Off: one array
/// of whole entries, as before.
pub(super) struct SlotMap {
    pub(super) idx: Vec<u32>,
    /// Whole entries, without the split (`None`: a hole, its position on
    /// `free`).
    pub(super) entries: Vec<Option<Named>>,
    /// With the split: the hot parts (`None`: a hole) ...
    pub(super) hot: Vec<Option<Hot>>,
    /// ... and each one's view at the same position (a hole's is stale).
    pub(super) views: Vec<View>,
    pub(super) split: bool,
    /// Each entry's slot (`u32::MAX` for a hole).
    pub(super) slots: Vec<u32>,
    /// Holes of `entries` / `hot`.
    pub(super) free: Vec<u32>,
    pub(super) shift: u8,
    /// Whether this map is one of the process's reverse-map shards, whose
    /// entries [`REV_PRESENT`] mirrors (the tests' own maps are not).
    pub(super) tracked: bool,
    /// Wave 27A counts (under the shard's lock), taken by the 10 s line:
    /// [`W27A_REV_STAT_NAMES`].
    pub(super) stats: [u64; W27A_REV_STATS],
}

/// [`SlotMap::stats`]: rewrites of an entry in place (`Rev::set`'s fast
/// path), other inserts, removes, in-place rewrites whose view was the same
/// (its line left clean; split only).
pub(super) const W27A_REV_STATS: usize = 4;
pub(crate) const W27A_REV_STAT_NAMES: [&str; W27A_REV_STATS] =
    ["same_key_sets", "inserts", "removes", "views_kept"];

impl Default for SlotMap {
    fn default() -> Self {
        Self::with_shift(0)
    }
}

/// One bit per title slot (`TITLE_SLOTS / 64` words, ~152 KB): set while the
/// slot has an entry in its reverse-map shard's [`SlotMap`]. Written only
/// under that shard's lock (a word's 64 slots share one 128-slot shard page,
/// [`REV_PAGE_SHIFT`]), read without it: [`leave_image`] skips the shard
/// lock and the map's probe for a slot whose bit is clear.
static REV_PRESENT: [AtomicU64; REV_PRESENT_WORDS] =
    [const { AtomicU64::new(0) }; REV_PRESENT_WORDS];
const REV_PRESENT_WORDS: usize = (TITLE_SLOTS as usize).div_ceil(64);
const _: () = assert!(
    1 << REV_PAGE_SHIFT >= 64,
    "a presence word spans one shard page"
);

/// Whether `slot` may have a reverse-map entry (`false`: it has none). A
/// slot past [`REV_PRESENT`] always may. `Acquire`, pairing with the
/// `Release` RMWs of [`SlotMap::insert`] / [`SlotMap::remove`]: whoever saw
/// a store made after an insert (such as the slot's kind, published under
/// the shard lock after `Rev::set`) sees its bit.
#[inline]
pub(super) fn rev_maybe_present(slot: u32) -> bool {
    REV_PRESENT
        .get(slot as usize / 64)
        .is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1 << (slot % 64)) != 0)
}

#[inline]
fn rev_mark_present(slot: u32, present: bool) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    // Single writer per 64-slot word under that 128-slot shard's lock
    // (asserted above: `1 << REV_PAGE_SHIFT >= 64`), so load + store avoids
    // locked bus RMWs on every `SlotMap::put_at` / `SlotMap::remove`.
    if let Some(w) = REV_PRESENT.get(slot as usize / 64) {
        let bit = 1u64 << (slot % 64);
        let cur = w.load(Relaxed);
        let next = if present { cur | bit } else { cur & !bit };
        if next != cur {
            w.store(next, Release);
        }
    }
}

impl SlotMap {
    pub(super) const EMPTY: u32 = u32::MAX;

    fn with_shift(shift: u8) -> Self {
        Self::with_mode(shift, hot_rev_on())
    }

    /// A map with the Wave 27A split on or off (tests compare the two).
    pub(super) fn with_mode(shift: u8, split: bool) -> Self {
        Self {
            idx: Vec::new(),
            entries: Vec::new(),
            hot: Vec::new(),
            views: Vec::new(),
            split,
            slots: Vec::new(),
            free: Vec::new(),
            shift,
            tracked: false,
            stats: [0; W27A_REV_STATS],
        }
    }

    /// A shard's map: its entries are mirrored into [`REV_PRESENT`].
    pub(super) fn tracked(shift: u8) -> Self {
        Self {
            tracked: true,
            ..Self::with_shift(shift)
        }
    }

    /// The map is let go whole (under its shard's lock): its slots' bits
    /// are cleared.
    pub(super) fn untrack_all(&self) {
        if self.tracked {
            for &s in &self.slots {
                if s != Self::EMPTY {
                    rev_mark_present(s, false);
                }
            }
        }
    }

    #[inline]
    pub(super) fn key(&self, slot: u32) -> usize {
        if self.shift == 0 {
            slot as usize
        } else {
            // Wave 52: page-aligned sharding strips bits `7..13` (`(slot >> 7) & 63`)
            // so consecutive slots on a 4 KiB page map to contiguous indices.
            let s = slot as usize;
            ((s >> (REV_PAGE_SHIFT + 6)) << REV_PAGE_SHIFT) | (s & ((1 << REV_PAGE_SHIFT) - 1))
        }
    }

    /// The entries held (holes not counted).
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// The position of `slot`'s entry.
    #[inline]
    pub(super) fn find(&self, slot: u32) -> Option<usize> {
        let i = *self.idx.get(self.key(slot))?;
        (i != Self::EMPTY).then_some(i as usize)
    }

    /// The hot part of the entry at position `i` (one that [`Self::find`]
    /// gave).
    #[inline]
    pub(super) fn hot_at(&self, i: usize) -> &Hot {
        if self.split {
            self.hot[i].as_ref()
        } else {
            self.entries[i].as_ref().map(|n| &n.hot)
        }
        .expect("a found position holds an entry")
    }

    #[inline]
    pub(super) fn get(&self, slot: &u32) -> Option<&Hot> {
        self.find(*slot).map(|i| self.hot_at(i))
    }

    #[allow(dead_code)]
    pub(super) fn contains_key(&self, slot: &u32) -> bool {
        self.find(*slot).is_some()
    }

    /// The whole entry of `slot` (its view copied): for [`repoint()`] and the
    /// copies, which write it on.
    #[inline]
    pub(super) fn named(&self, slot: &u32) -> Option<Named> {
        let i = self.find(*slot)?;
        if self.split {
            Some(Named {
                hot: *self.hot[i].as_ref()?,
                view: self.views[i].clone(),
            })
        } else {
            self.entries[i].clone()
        }
    }

    /// Writes `n` over the entry at position `i`.
    #[inline]
    pub(super) fn put_at(&mut self, i: usize, n: Named) {
        if self.split {
            self.hot[i] = Some(n.hot);
            if self.views[i] == n.view {
                self.stats[3] += 1;
            } else {
                self.views[i] = n.view;
            }
        } else {
            self.entries[i] = Some(n);
        }
    }

    /// `slot` holds `n` now (a new entry, or `n` written over its entry).
    #[inline]
    pub(super) fn insert(&mut self, slot: u32, n: Named) {
        let k = self.key(slot);
        if k >= self.idx.len() {
            self.idx.resize(k + 1, Self::EMPTY);
        }
        let i = self.idx[k];
        if i != Self::EMPTY {
            self.put_at(i as usize, n);
            return;
        }
        self.stats[1] += 1;
        let new_i = match self.free.pop() {
            Some(h) => {
                let hi = h as usize;
                // Wave H4b: hole holds a stale view; overwrite directly without
                // reading cold `self.views[hi]` for an equality check.
                if self.split {
                    self.hot[hi] = Some(n.hot);
                    self.views[hi] = n.view;
                } else {
                    self.entries[hi] = Some(n);
                }
                self.slots[hi] = slot;
                h
            }
            None => {
                if self.split {
                    self.hot.push(Some(n.hot));
                    self.views.push(n.view);
                } else {
                    self.entries.push(Some(n));
                }
                self.slots.push(slot);
                (self.slots.len() - 1) as u32
            }
        };
        self.idx[k] = new_i;
        if self.tracked {
            rev_mark_present(slot, true);
        }
    }

    /// Takes `slot`'s entry out; returns its hot part (the view is left
    /// where it is, unread).
    #[inline]
    pub(super) fn remove(&mut self, slot: &u32) -> Option<Hot> {
        let k = self.key(*slot);
        let i = *self.idx.get(k)?;
        if i == Self::EMPTY {
            return None;
        }
        self.stats[2] += 1;
        self.idx[k] = Self::EMPTY;
        if self.tracked {
            rev_mark_present(*slot, false);
        }
        self.slots[i as usize] = Self::EMPTY;
        self.free.push(i);
        if self.split {
            self.hot[i as usize].take()
        } else {
            self.entries[i as usize].take().map(|n| n.hot)
        }
    }

    /// The entries, with their slots (in no order).
    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = (u32, Named)> + '_ {
        self.slots
            .iter()
            .filter(|&&s| s != Self::EMPTY)
            .filter_map(|&s| Some((s, self.named(&s)?)))
    }
}

impl std::ops::Index<&u32> for SlotMap {
    type Output = Hot;
    fn index(&self, slot: &u32) -> &Hot {
        self.get(slot).expect("slot present in SlotMap")
    }
}

impl IntoIterator for SlotMap {
    type Item = (u32, Hot);
    type IntoIter = std::vec::IntoIter<(u32, Hot)>;
    fn into_iter(self) -> Self::IntoIter {
        let out: Vec<(u32, Hot)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s != Self::EMPTY)
            .map(|(i, &s)| (s, *self.hot_at(i)))
            .collect();
        out.into_iter()
    }
}
