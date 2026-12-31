//! Main 12-07 (runs 1616/1619/1622): per-tile ownership of the vk alias
//! pool's targets, and the takeover discard. The vk side of D3D12's
//! `alias_targets.rs` `claim` / `InList` / `leave_owners`.
//!
//! `VICTORY_VK_ALIAS_TARGETS` puts the title's transient 2D targets on one
//! pool of 64 KiB tiles (`victory_vk::mem::image_arena::AliasPool`): host
//! tile `i` of a target is the pool tile of the title's physical page `i`,
//! so two targets share card memory exactly where the title's do, and the
//! title's own pass order keeps them apart. Bytes alone are not the whole
//! state of a target, though: an `OPTIMAL` image carries the card's
//! compression state per image, and a target that takes tiles over from
//! another blends, reads or partly writes over the other's bytes through
//! its own stale state. That was the 16x8 / 32x16 magenta checkerboard on
//! the roof and water with the pool on (1616, 1619; still with
//! `SPARSE_ALIASED` and the twin exclusion, 1622), as D3D12's run 984 had
//! blocks of garbage in the water before its claims. Direct3D asks a target
//! that takes over memory to be initialised (clear, copy or discard) before
//! use; the title does not (the console needs none), so we discard:
//! `UNDEFINED -> GENERAL` on the taking image, its contents being another's
//! anyway.
//!
//! - **Uses.** A recording notes each use of a pooled image that writes it
//!   or binds it as a target: `OMSetRenderTargets` (colour and depth), clears,
//!   copy and resolve destinations, and table UAVs of dispatches and draws.
//!   (Reads through SRVs are not looked at: a read takes nothing over.)
//! - **Inside a list** ([`InList`]): which pooled image last used each tile
//!   in this recording. A use of an image whose tiles another image of the
//!   same recording used since its own last use is a handover inside the
//!   list: the discard is recorded right there, ahead of the use.
//! - **Across lists** ([`Owners`], in submission order: `vklist::
//!   execute_taken`, under one lock for every queue): each image the list
//!   used whose first use in it was not a handover claims its tiles. If any
//!   was another image's since it last claimed them, or this is its first
//!   claim ever (its creation's transition ran long before, with others on
//!   its tiles since), the image is discarded in a small recording of ours
//!   submitted just ahead of the list on the same queue. Then each tile the
//!   list used is its last user's. A list executed again claims again.
//! - Cross-queue: claims follow the order the title's Executes reach the
//!   submitter on any queue; a discard runs on the list's own queue right
//!   before it, so it is ordered against that list by the queue, and against
//!   the other queue's previous owner by the title's own fences (as the
//!   handover itself is on the console).
//! - `VICTORY_VK_ALIAS_TAKEOVER=0` (launch time): no discards (the pool as
//!   before, to bisect).
//! - shortcut: a draw whose bound state did not change since the last draw
//!   re-notes the table UAVs found then (no new scan).
//! - **No creation transition** (alias fix, 12-08): with takeovers on, a
//!   pooled image gets no `UNDEFINED -> GENERAL` at creation
//!   (`victory_vk::tex::create_present_aliased`'s `claim_discards`). That
//!   transition was recorded at the next submission with no source scope,
//!   on whichever queue submitted next: a write of every tile of the new
//!   image at an arbitrary point, concurrent with work still writing or
//!   reading other targets' live data there. Its first claim (always a
//!   discard) is the transition now, right ahead of its first use.
//! - **Discards stay with their list** (alias fix, 12-08): [`batch_on`] is
//!   off by default; see there.
//! - **Compression** (alias fix, 12-08): where the card has
//!   `VK_EXT_image_compression_control`, pooled targets are made without
//!   compression (`victory_vk::device::Device::alias_no_dcc`); the 5070 Ti
//!   has no way to do that for sparse images, so there the discards remain
//!   what resets a taker's compression state.
//! - **The title's discard is the claim** (Wave 10B, [`title_claim_on`]): an
//!   image the title itself discards before any other use in a list
//!   (`UNDEFINED` / `DISCARD` / aliasing barriers, recorded inline) is
//!   claimed without a discard of ours ahead of the list; a list whose
//!   claims are all such has no prelude (one `ALL_COMMANDS` drain and one
//!   recording fewer). Counted every 10 s ([`log_opt_now`]), with the kinds
//!   of the first uses whose discards are kept.

//! - **Bitsets, not tiles** (main 12-08, runs 1633/1636: ~4-6 ms a frame
//!   walking ~1,000 tiles per target at each use and each claim). An
//!   image's tiles never change while it lives, so what the ownership
//!   needs of them is which other live images share at least one
//!   ([`Reg`]: a slot per live pooled image and its overlap bitset, kept
//!   as images come and go). Per-tile ownership is then exactly "image X
//!   still owns all its tiles" = no image overlapping X claimed or used
//!   them since X did: one bit per image ([`Owners`]), cleared for every
//!   peer in X's overlap set when X takes its tiles. Inside a recording the
//!   same holds with the recording's own bits ([`InList`]). The per-tile
//!   model stays in the tests as the reference the bitsets are checked
//!   against, list by list and decision by decision.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, RwLock};

use ash::vk;

/// Takeover discards (always on).
pub(crate) fn on() -> bool {
    true
}

/// A growable bitset over image slots.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub(crate) struct Bits(Vec<u64>);

impl Bits {
    pub(crate) fn get(&self, i: u32) -> bool {
        self.0
            .get(i as usize / 64)
            .is_some_and(|w| w >> (i % 64) & 1 != 0)
    }

    pub(crate) fn set(&mut self, i: u32) {
        let w = i as usize / 64;
        if w >= self.0.len() {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1 << (i % 64);
    }

    pub(crate) fn clear(&mut self, i: u32) {
        if let Some(w) = self.0.get_mut(i as usize / 64) {
            *w &= !(1 << (i % 64));
        }
    }

    /// `self |= o`.
    pub(crate) fn or(&mut self, o: &Bits) {
        if o.0.len() > self.0.len() {
            self.0.resize(o.0.len(), 0);
        }
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= b;
        }
    }

    /// `self &= !o`.
    pub(crate) fn and_not(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= !b;
        }
    }

    pub(crate) fn intersects(&self, o: &Bits) -> bool {
        self.0.iter().zip(&o.0).any(|(a, b)| a & b != 0)
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    /// The set bits, ascending.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros();
                w &= w - 1;
                Some(wi as u32 * 64 + b)
            })
        })
    }
}

/// The live pooled images: a slot each, the slots on each pool tile, and
/// for each slot the other slots that share at least one tile with it.
/// Changed only when an image is made or dropped; read at every use whose
/// answer is not already known, and at every claim.
#[derive(Default)]
pub(crate) struct Reg {
    overlap: Vec<Bits>,
    tiles_of: Vec<Option<std::sync::Arc<[u32]>>>,
    on_tile: Vec<Vec<u32>>,
    free: Vec<u32>,
}

impl Reg {
    pub(crate) const fn new() -> Reg {
        Reg {
            overlap: Vec::new(),
            tiles_of: Vec::new(),
            on_tile: Vec::new(),
            free: Vec::new(),
        }
    }

    /// A new image on `tiles`: its slot (its overlap set and every peer's
    /// are brought up to date).
    pub(crate) fn add(&mut self, tiles: std::sync::Arc<[u32]>) -> u32 {
        let s = self.free.pop().unwrap_or_else(|| {
            self.overlap.push(Bits::default());
            self.tiles_of.push(None);
            (self.overlap.len() - 1) as u32
        });
        let mut mine = Bits::default();
        for &t in tiles.iter() {
            let t = t as usize;
            if t >= self.on_tile.len() {
                self.on_tile.resize(t + 1, Vec::new());
            }
            for &p in &self.on_tile[t] {
                if p != s && !mine.get(p) {
                    mine.set(p);
                    self.overlap[p as usize].set(s);
                }
            }
            if !self.on_tile[t].contains(&s) {
                self.on_tile[t].push(s);
            }
        }
        self.overlap[s as usize] = mine;
        self.tiles_of[s as usize] = Some(tiles);
        s
    }

    /// Image `s` is gone: its slot is free for the next one.
    pub(crate) fn remove(&mut self, s: u32) {
        let Some(tiles) = self.tiles_of.get_mut(s as usize).and_then(Option::take) else {
            return;
        };
        for &t in tiles.iter() {
            if let Some(v) = self.on_tile.get_mut(t as usize) {
                v.retain(|&x| x != s);
            }
        }
        let mine = std::mem::take(&mut self.overlap[s as usize]);
        for p in mine.iter() {
            self.overlap[p as usize].clear(s);
        }
        self.free.push(s);
    }

    /// The slots that share a tile with `s`.
    pub(crate) fn overlap(&self, s: u32) -> &Bits {
        static EMPTY: Bits = Bits(Vec::new());
        self.overlap.get(s as usize).unwrap_or(&EMPTY)
    }
}

/// The live pooled images (lock order: `REG`, then `OWNERS`; both leaves).
static REG: RwLock<Reg> = RwLock::new(Reg::new());

fn reg() -> std::sync::RwLockReadGuard<'static, Reg> {
    REG.read().unwrap_or_else(|e| e.into_inner())
}

/// A pooled image's place on the pool: its slot in [`Reg`] (while it lives;
/// its tiles are there), the aspects a discard names, and whether it has not
/// been discarded ahead of a list yet (counted).
pub(crate) struct Alias {
    pub(crate) slot: u32,
    pub(crate) aspect: vk::ImageAspectFlags,
    unclaimed: AtomicBool,
}

impl Alias {
    pub(crate) fn new(tiles: std::sync::Arc<[u32]>, aspect: vk::ImageAspectFlags) -> Alias {
        let slot = REG.write().unwrap_or_else(|e| e.into_inner()).add(tiles);
        // A slot used before starts owning nothing.
        owners().valid.clear(slot);
        Alias {
            slot,
            aspect,
            unclaimed: AtomicBool::new(true),
        }
    }

    /// Whether this is its first claim (and from here on it is not).
    fn first_claim(&self) -> bool {
        self.unclaimed.load(Relaxed) && self.unclaimed.swap(false, Relaxed)
    }
}

impl Drop for Alias {
    fn drop(&mut self) {
        // (Leaf locks: an image drops under the submitter's lock at times.)
        REG.write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(self.slot);
        owners().valid.clear(self.slot);
    }
}

/// Wave 10B (`VICTORY_VK_ALIAS_TITLE_CLAIM`, on; `=0` the 18f90c2d5 path;
/// flippable by lap with `VICTORY_BENCH_AB`): a pooled image whose first
/// mention in a recording is the title's own discard (an enhanced texture
/// barrier with `LayoutBefore = UNDEFINED` or the `DISCARD` flag, or a
/// legacy aliasing barrier naming it after) needs no discard of ours
/// ahead of the list: `vklist::copies` records that discard inline (the
/// same `UNDEFINED -> GENERAL` of every subresource behind an
/// `ALL_COMMANDS` source scope) right there, before any use of the image in
/// the list. So the claim at submission is made (ownership moves as
/// before) but discards nothing, and a list whose claims are all of this
/// kind gets no prelude recording at all.
///
/// Why it is the same: the prelude's discard and the inline one are the
/// same barrier on the same queue; the inline one only runs later, after
/// the list's commands ahead of it. Those commands use no tile of the image
/// (a noted use of an image sharing one is a handover: discarded inline at
/// its use, as before) or read the tiles' current owner, which the
/// prelude's discard would have destroyed *before* that read: the title's
/// placement is the one the console ran. Run 2021 (house-pan, 18f90c2d5):
/// ~1,200 title discards a second inside lists, each also discarded a
/// second time ahead of its list.
pub(crate) fn title_claim_on() -> bool {
    crate::toggled!("VICTORY_VK_ALIAS_TITLE_CLAIM", on)
}

/// What an image's first noted use in a recording was (the kinds of the
/// discards kept, for the 10 s line).
pub(crate) mod kind {
    /// Bound as a colour or depth target (`OMSetRenderTargets`).
    pub(crate) const TARGET: u8 = 0;
    /// A table UAV of a draw or dispatch.
    pub(crate) const UAV: u8 = 1;
    /// A clear of every texel of the whole image (one mip, every layer,
    /// both aspects of a depth-stencil image).
    pub(crate) const CLEAR_FULL: u8 = 2;
    /// Any other clear.
    pub(crate) const CLEAR_PART: u8 = 3;
    /// A copy destination.
    pub(crate) const COPY: u8 = 4;
    /// A resolve destination.
    pub(crate) const RESOLVE: u8 = 5;
    /// An upload of title bytes.
    pub(crate) const UPLOAD: u8 = 6;
    /// Named by a title barrier into a write state (`vklist::alias_barrier_note`).
    pub(crate) const BARRIER: u8 = 7;
    /// The title's own discard ([`super::title_claim_on`]).
    pub(crate) const TITLE: u8 = 8;
    pub(crate) const N: usize = 9;
    pub(crate) const NAMES: [&str; N] = [
        "target",
        "uav",
        "clear_full",
        "clear_part",
        "copy",
        "resolve",
        "upload",
        "barrier",
        "title_discard",
    ];
}

/// One image's first use in a recording.
pub(crate) struct Use<T> {
    pub(crate) item: T,
    slot: u32,
    /// That first use took tiles over from another image of the recording
    /// (discarded inline then; no claim at submission).
    handed: bool,
    /// That first use was the title's own discard, recorded inline
    /// ([`title_claim_on`]): claimed at submission, never discarded again.
    title: bool,
    /// [`kind`] of that first use.
    kind: u8,
}

/// A recording's uses of pooled images (D3D12's `InList`): the images it
/// used, those that still own all their tiles within it (no image sharing
/// one used since their own last use), and the images in the order of
/// their first use.
pub(crate) struct InList<T> {
    used: Bits,
    valid: Bits,
    order: Vec<Use<T>>,
    /// Images whose first mention in the recording was a barrier out of a
    /// read state (the list starts them as something to read: [`readers_on`]),
    /// with no noted use before it, whether an image sharing a tile was used
    /// earlier in the recording (taken over inside it), and their items.
    readers: Bits,
    read_order: Vec<(u32, bool, T)>,
    /// Bumped whenever `valid` is modified (`used_kind`), so callers with
    /// unchanging bound targets can skip redundant per-draw `alias_use` loops.
    change_gen: u32,
}

impl<T> Default for InList<T> {
    fn default() -> Self {
        InList {
            used: Bits::default(),
            valid: Bits::default(),
            order: Vec::new(),
            readers: Bits::default(),
            read_order: Vec::new(),
            change_gen: 0,
        }
    }
}

impl<T> InList<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.order.is_empty() && self.read_order.is_empty()
    }

    /// Monotonic counter incremented whenever tile ownership (`valid`) changes
    /// within this recording.
    #[inline]
    pub(crate) fn change_gen(&self) -> u32 {
        self.change_gen
    }

    /// A barrier of the title names the image in `slot` with a read state
    /// before it (it was left to be read, and this list finds it so). Only a
    /// first mention counts: after a noted use in the recording, the list
    /// reads what it wrote itself. Changes no ownership (a read takes
    /// nothing over); [`Owners::submit_claims`] checks it.
    pub(crate) fn read_before(&mut self, slot: u32, item: impl FnOnce() -> T) {
        if self.used.get(slot) || self.readers.get(slot) {
            return;
        }
        let r = reg();
        self.read_before_with(slot, r.overlap(slot), item);
    }

    /// [`InList::read_before`] with the image's overlap set given.
    pub(crate) fn read_before_with(&mut self, slot: u32, overlap: &Bits, item: impl FnOnce() -> T) {
        if self.used.get(slot) || self.readers.get(slot) {
            return;
        }
        self.readers.set(slot);
        let taken = overlap.intersects(&self.used);
        self.read_order.push((slot, taken, item()));
    }

    /// A use of the image in `slot` recorded now: whether it takes tiles
    /// over from another image the recording used since this one's last
    /// use (then the caller records the discard ahead of the use). `item`
    /// is kept with the first use (what the submission-time claim
    /// discards).
    pub(crate) fn used(&mut self, slot: u32, kind: u8, item: impl FnOnce() -> T) -> bool {
        if self.valid.get(slot) {
            return false;
        }
        let r = reg();
        self.used_kind(slot, r.overlap(slot), kind, false, item)
    }

    /// [`InList::used`] with the image's overlap set given.
    #[cfg(test)]
    pub(crate) fn used_with(
        &mut self,
        slot: u32,
        overlap: &Bits,
        item: impl FnOnce() -> T,
    ) -> bool {
        self.used_kind(slot, overlap, kind::TARGET, false, item)
    }

    /// The title discarded the image in `slot` inline, here
    /// ([`title_claim_on`]): a use whose discard is already recorded. It
    /// takes the image's tiles like any use (the images sharing one stop
    /// owning theirs; it owns its own); if it is the image's first use in
    /// the recording, the claim at submission discards nothing.
    pub(crate) fn title_discarded(&mut self, slot: u32, item: impl FnOnce() -> T) {
        let r = reg();
        self.title_discarded_with(slot, r.overlap(slot), item);
    }

    /// [`InList::title_discarded`] with the image's overlap set given.
    pub(crate) fn title_discarded_with(
        &mut self,
        slot: u32,
        overlap: &Bits,
        item: impl FnOnce() -> T,
    ) {
        if self.valid.get(slot) {
            // Its own since its last use here: nothing changes.
            return;
        }
        self.used_kind(slot, overlap, kind::TITLE, true, item);
    }

    /// The use itself: `title` when its discard is already recorded inline.
    fn used_kind(
        &mut self,
        slot: u32,
        overlap: &Bits,
        kind: u8,
        title: bool,
        item: impl FnOnce() -> T,
    ) -> bool {
        if self.valid.get(slot) {
            return false;
        }
        let first = !self.used.get(slot);
        // Not valid: a first use, or another image on its tiles was used
        // since its last. A handover iff some image sharing a tile was used
        // in this recording (since: for a later use, that is why it is not
        // valid; for a first use, ever).
        let from = overlap.intersects(&self.used);
        self.valid.and_not(overlap);
        self.valid.set(slot);
        self.used.set(slot);
        self.change_gen = self.change_gen.wrapping_add(1);
        if first {
            self.order.push(Use {
                item: item(),
                slot,
                handed: from,
                title,
                kind,
            });
        }
        from
    }

    /// The uses in first-use order (for holding their images).
    pub(crate) fn items(&self) -> impl Iterator<Item = &T> {
        self.order.iter().map(|u| &u.item)
    }

    /// The slots of the images it used.
    pub(crate) fn used_bits(&self) -> &Bits {
        &self.used
    }
}

/// Which images still own all their tiles: no image sharing one claimed or
/// used it in a submitted list since they did (none, at first: an image's
/// first claim discards it, whoever had its tiles).
#[derive(Default)]
pub(crate) struct Owners {
    valid: Bits,
}

impl Owners {
    /// A submitted list: its claims (the uses that were not handovers inside
    /// it; they share no tile with one another, or the later would have been
    /// one), then each image it used owns its tiles iff no image sharing one
    /// was used after it in the list. Returns the items to discard ahead of
    /// the list, and the list's readers after a takeover: images the list
    /// finds in a read state ([`InList::read_before`]) whose tiles another
    /// image claimed or used since they last did (in an earlier list, or
    /// earlier in this one). What they read is another target's bytes
    /// through their own layout and compression (D3D12's "readers go
    /// private", alias5 / run 992); the caller moves them off the pool. (An
    /// image that never owned its tiles is among them too; the caller leaves
    /// out those never claimed.) With the counts of the 10 s line.
    pub(crate) fn submit_claims<'a, T>(&mut self, list: &'a InList<T>, reg: &Reg) -> Claims<'a, T> {
        let readers: Vec<&T> = list
            .read_order
            .iter()
            .filter(|(s, taken, _)| *taken || !self.valid.get(*s))
            .map(|(_, _, item)| item)
            .collect();
        let mut c = Claims {
            discard: Vec::new(),
            readers,
            claims: 0,
            title_saved: 0,
            kinds: [0; kind::N],
        };
        for u in list.order.iter().filter(|u| !u.handed) {
            c.claims += 1;
            if self.valid.get(u.slot) {
                continue;
            }
            if u.title {
                // Discarded inline by the title, ahead of any use here.
                c.title_saved += 1;
            } else {
                c.kinds[usize::from(u.kind).min(kind::N - 1)] += 1;
                c.discard.push(&u.item);
            }
        }
        for u in &list.order {
            self.valid.and_not(reg.overlap(u.slot));
        }
        self.valid.or(&list.valid);
        c
    }

    /// [`Owners::submit_claims`]: what to discard.
    #[cfg(test)]
    pub(crate) fn submit<'a, T>(&mut self, list: &'a InList<T>, reg: &Reg) -> Vec<&'a T> {
        self.submit_readers(list, reg).0
    }

    /// [`Owners::submit_claims`]: what to discard, and the readers.
    #[cfg(test)]
    pub(crate) fn submit_readers<'a, T>(
        &mut self,
        list: &'a InList<T>,
        reg: &Reg,
    ) -> (Vec<&'a T>, Vec<&'a T>) {
        let c = self.submit_claims(list, reg);
        (c.discard, c.readers)
    }
}

/// One submitted list's claims ([`Owners::submit_claims`]).
pub(crate) struct Claims<'a, T> {
    /// The images to discard ahead of the list.
    pub(crate) discard: Vec<&'a T>,
    /// Readers after a takeover ([`Owners::submit_claims`]).
    pub(crate) readers: Vec<&'a T>,
    /// Images claimed (first uses that were not handovers inside the list).
    pub(crate) claims: u64,
    /// Claims that took tiles over but were discarded inline by the title
    /// ([`title_claim_on`]): no discard of ours.
    pub(crate) title_saved: u64,
    /// The discards kept, by [`kind`] of their first use.
    pub(crate) kinds: [u64; kind::N],
}

/// The owners, one for every queue (claims follow submission order).
static OWNERS: Mutex<Owners> = Mutex::new(Owners {
    valid: Bits(Vec::new()),
});

fn owners() -> std::sync::MutexGuard<'static, Owners> {
    OWNERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Owners::submit_claims`] on the shared owners (counted for the 10 s line).
pub(crate) fn submit_claims<T>(list: &InList<T>) -> Claims<'_, T> {
    let r = reg();
    let c = owners().submit_claims(list, &r);
    OPT[OPT_LISTS].fetch_add(1, Relaxed);
    OPT[OPT_CLAIMS].fetch_add(c.claims, Relaxed);
    OPT[OPT_KEPT].fetch_add(c.discard.len() as u64, Relaxed);
    OPT[OPT_TITLE_SAVED].fetch_add(c.title_saved, Relaxed);
    if c.discard.is_empty() && c.title_saved > 0 {
        // Without the title's claim this list had a prelude of its own (one
        // `ALL_COMMANDS -> ALL_COMMANDS` drain and one recording).
        OPT[OPT_PRELUDES_SAVED].fetch_add(1, Relaxed);
    }
    for (k, n) in c.kinds.iter().enumerate() {
        if *n > 0 {
            KEPT_KIND[k].fetch_add(*n, Relaxed);
        }
    }
    c
}

/// The 10 s line's counters (`vk alias discard-opt`), since the last line.
pub(crate) static OPT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Lists claimed (with any pooled image use).
pub(crate) const OPT_LISTS: usize = 0;
/// Images claimed at submission.
pub(crate) const OPT_CLAIMS: usize = 1;
/// Discards kept (ahead of their list).
pub(crate) const OPT_KEPT: usize = 2;
/// Takeover discards the title's own discard made (none of ours).
pub(crate) const OPT_TITLE_SAVED: usize = 3;
/// Lists left with no prelude thanks to it.
pub(crate) const OPT_PRELUDES_SAVED: usize = 4;
/// Title discards of pooled images noted inline, and of them first uses.
pub(crate) const OPT_TITLE_NOTED: usize = 5;
pub(crate) const OPT_TITLE_FIRST: usize = 6;
/// Executes with preludes, and those with two or more (preludes past the
/// first: what any batching of one Execute could save at most).
pub(crate) const OPT_EXEC_WITH: usize = 7;
pub(crate) const OPT_EXEC_MULTI: usize = 8;
pub(crate) const OPT_EXTRA_PRELUDES: usize = 9;

/// The discards kept, by [`kind`] of the image's first use in its list.
pub(crate) static KEPT_KIND: [AtomicU64; kind::N] = [const { AtomicU64::new(0) }; kind::N];

/// One Execute's preludes ([`OPT_EXEC_WITH`]).
pub(crate) fn note_execute_preludes(n: usize) {
    if n == 0 {
        return;
    }
    OPT[OPT_EXEC_WITH].fetch_add(1, Relaxed);
    if n > 1 {
        OPT[OPT_EXEC_MULTI].fetch_add(1, Relaxed);
        OPT[OPT_EXTRA_PRELUDES].fetch_add(n as u64 - 1, Relaxed);
    }
}

/// A title discard of a pooled image noted inline (`first`: its first use
/// in the recording).
pub(crate) fn note_title_discard(first: bool) {
    OPT[OPT_TITLE_NOTED].fetch_add(1, Relaxed);
    if first {
        OPT[OPT_TITLE_FIRST].fetch_add(1, Relaxed);
    }
}

/// The `vk alias discard-opt` line, every ~10 s: per second, with the
/// switch's state now (a lap A/B flips it; the line straddles a flip at
/// most once a lap).
pub(crate) fn log_opt_now() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(at) = *g else {
        *g = Some(now);
        return;
    };
    let secs = now.duration_since(at).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    *g = Some(now);
    drop(g);
    let c: [u64; 10] = std::array::from_fn(|i| OPT[i].swap(0, Relaxed));
    let ps = |n: u64| n as f64 / secs;
    let kinds = KEPT_KIND
        .iter()
        .enumerate()
        .map(|(k, n)| format!("{}={:.1}", kind::NAMES[k], ps(n.swap(0, Relaxed))))
        .collect::<Vec<_>>()
        .join(",");
    tracing::info!(
        "vk alias discard-opt (10 s, per second; VICTORY_VK_ALIAS_TITLE_CLAIM={}): lists_claimed={:.1} claims={:.1} discards_kept={:.1} discards_skipped_title={:.1} preludes_saved={:.1} (= ALL_COMMANDS drains and recordings saved) title_discards_noted={:.1} title_first_use={:.1} executes_with_preludes={:.1} executes_multi={:.1} extra_preludes={:.1} kept_by_first_use=[{}]",
        u8::from(title_claim_on()),
        ps(c[OPT_LISTS]),
        ps(c[OPT_CLAIMS]),
        ps(c[OPT_KEPT]),
        ps(c[OPT_TITLE_SAVED]),
        ps(c[OPT_PRELUDES_SAVED]),
        ps(c[OPT_TITLE_NOTED]),
        ps(c[OPT_TITLE_FIRST]),
        ps(c[OPT_EXEC_WITH]),
        ps(c[OPT_EXEC_MULTI]),
        ps(c[OPT_EXTRA_PRELUDES]),
        kinds,
    );
}

/// [`Alias::first_claim`], for `submit`'s callers (a count).
pub(crate) fn first_claim(a: &Alias) -> bool {
    a.first_claim()
}

/// Whether the image has been claimed at least once (it has owned its
/// tiles; a reader never claimed read nothing of its own).
pub(crate) fn ever_claimed(a: &Alias) -> bool {
    !a.unclaimed.load(Relaxed)
}

/// Readers go private (magenta fix, 12-08; `VICTORY_VK_ALIAS_READERS_PRIVATE`,
/// launch time, on with takeovers; `=0` off).
///
/// Runs 1649 (pool on, `c79ed6be9`): 16x8 magenta blocks on the roof in
/// `house` only; 1644 (pool off) clean. Uses of pooled images were noted only
/// when they write, so a target the title reads after another took some of
/// its tiles kept them: it read the other's bytes (or its bytes through the
/// other's compression state) through its own layout. The host's layout is
/// not the console's: where the console's pages of the two only meet in a
/// part the title no longer reads (a partial overlap, the rows under a
/// dynamic-resolution viewport), the host's tiles of that part hold other
/// pixels, scattered in GOB-sized blocks (16x8 at 4 bytes a texel). D3D12
/// found the same (alias5, run 992: 9.5 takeovers a frame began with a read)
/// and moves such a copy off the shared tiles for good (`alias_targets::
/// go_private`; run 1294: 45 copies, 384 MB). Here the barrier that finds an
/// image in a read state is noted ([`InList::read_before`]); at submission a
/// reader whose tiles were taken since it last claimed them, and which was
/// claimed before, is queued ([`queue_private`]); the next title entry gives
/// its texture an image of its own off the pool (`vk_tex`'s
/// `alias_private_step`, the residency swap's re-point). The list already
/// recorded reads the old image once more.
///
/// A barrier out of `COMMON` is not taken as a read (the title may park
/// targets there between writes; each false reader costs its bytes of VRAM):
/// `VICTORY_VK_ALIAS_READERS_PRIVATE=common` counts it too, as D3D12's
/// `alias_targets::reads` does.
pub(crate) fn readers_on() -> bool {
    readers_mode() > 0
}

/// 0 off, 1 on, 2 on with `COMMON` as a read ([`readers_on`]).
fn readers_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !on() {
            return 0;
        }
        match std::env::var("VICTORY_VK_ALIAS_READERS_PRIVATE").as_deref() {
            Ok("1") => 1,
            Ok("common") => 2,
            _ => 0,
        }
    })
}

/// Whether a barrier out of `COMMON` counts as a read ([`readers_on`]).
pub(crate) fn readers_common() -> bool {
    readers_mode() == 2
}

/// The most bytes of pooled images moved off the pool this way
/// (`VICTORY_VK_ALIAS_PRIVATE_MB`, default 400): past it, readers stay
/// (counted). The pool saves ~1.5 GB (1644 vs 1649); D3D12 moved 384 MB.
pub(crate) fn private_cap_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_VK_ALIAS_PRIVATE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(400)
    }) << 20
}

/// Textures (engine ids) waiting to go private, deduped.
static PRIVATE_QUEUE: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Queues texture `id` to go private at the next title entry (a leaf lock;
/// callable under the submitter's lock).
pub(crate) fn queue_private(id: u32) {
    let mut q = PRIVATE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if !q.contains(&id) {
        q.push(id);
        STATS[READERS].fetch_add(1, Relaxed);
    }
}

/// The queued textures (and the queue emptied).
pub(crate) fn take_private() -> Vec<u32> {
    let mut q = PRIVATE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if q.is_empty() {
        return Vec::new();
    }
    std::mem::take(&mut *q)
}

/// Since the start: textures moved off the pool, their bytes, and readers
/// left on it because the cap was reached.
pub(crate) static PRIVATE_NOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) const PRIV_MOVED: usize = 0;
pub(crate) const PRIV_BYTES: usize = 1;
pub(crate) const PRIV_CAPPED: usize = 2;

/// Float HDR colour targets off the pool ([`exclude_hdr_format`],
/// `VICTORY_VK_ALIAS_EXCLUDE_HDR` at launch): unset = R16G16B16A16_FLOAT (10)
/// and R11G11B10_FLOAT (26) ([`HDR_DEFAULT`]: run 1664 excluded 10 for roof
/// magenta blocks, and runs 2363/2364 excluded 26 because pooled half-res RT
/// reflection targets carried stale non-zero bytes from aliased transient
/// targets, causing neon red/green/magenta water-edge fringes in
/// `CS_TemporalResolve2_Water`'s 3x3 variance clamp and cyan bands in opaque
/// RT reflections), `=1` all the formats of [`hdr_float`] (the default from
/// run 1653), `=0` none, or a comma-separated list of DXGI numbers or names
/// (`=26`, `=r11g11b10`, `=26,10`; names in [`HDR_FORMATS`]) for only those.
/// Since the start, their title footprints made on the pool and left off it
/// are counted either way, in total ([`HDR_BYTES`]) and per format
/// ([`HDR_FORMAT_BYTES`]), so a run says what each format costs.
///
/// The reads of texels no ray wrote look to be the title's own: some of its
/// programs filter such a target without the test for them that others make.
/// The translator can't put the test in, since a program that leaves it out
/// looks the same as one that has no need of it, and only a list of the
/// title's programs would tell them apart. So the stale bytes are kept away
/// here.
///
/// Whether `VICTORY_VK_ALIAS_EXCLUDE_HDR` leaves float HDR format `dxgi` off the pool.
pub(crate) fn exclude_hdr_format(dxgi: u32) -> bool {
    hdr_index(dxgi).is_some_and(|i| exclude_hdr_mask() & (1 << i) != 0)
}

/// Whether float HDR formats (`dxgi=10`, `dxgi=26`) are pooled, with a
/// zero-clear on every takeover (`VICTORY_VK_ALIAS_HDR_ZERO_CLEAR`; unset: on
/// cards of up to 17 GiB; `=0` off; `=1` on). `VICTORY_VK_ALIAS_EXCLUDE_HDR`
/// still says which formats stay off the pool, where it is set; unset,
/// `dxgi=10` stays off it all the same ([`HDR_KEPT_OFF_CLEARED`]).
///
/// They are kept off it for what their old bytes did to the picture
/// ([`exclude_hdr_format`]). The clear takes those away. What is left of the
/// difference: a texel that a pass reads and nothing wrote since the takeover
/// is black here, and what the image held last off the pool. Look at water,
/// opaque ray-traced reflections and roofs. Each takeover costs a clear, and
/// the title's own discard is no claim for these ([`title_claim_on`]).
///
/// 16 GB cards since 12-25. The saving is less than the figure on the pool's
/// log line (910 MB for 123 targets): that one adds up every target made since
/// the start, and a pooled one still needs the tiles no other target has.
pub(crate) fn hdr_zero_clear_on() -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_HDR_ZERO_CLEAR").ok());
    let small = victory_vk::mem::tight_vram() || victory_vk::mem::mid_vram();
    hdr_zero_clear_for(env.as_deref(), small)
}

fn hdr_zero_clear_for(env: Option<&str>, small_card: bool) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on") => true,
        Some("0" | "off") => false,
        _ => small_card,
    }
}

/// Whether pooled float HDR format `dxgi` (`10` = R16G16B16A16_FLOAT, `26` =
/// R11G11B10_FLOAT) should be zero-cleared on takeover discard so unwritten
/// pixels never expose stale float garbage from previous aliased targets.
pub(crate) fn hdr_zero_clear_format(dxgi: u32) -> bool {
    hdr_zero_clear_on() && matches!(dxgi, 10 | 26)
}

/// The [`HDR_FORMATS`] bits `VICTORY_VK_ALIAS_EXCLUDE_HDR` leaves off.
fn exclude_hdr_mask() -> u8 {
    static ENV: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    let explicit = *ENV.get_or_init(|| {
        let v = std::env::var("VICTORY_VK_ALIAS_EXCLUDE_HDR").ok()?;
        let (mask, bad) = parse_exclude_hdr(Some(&v));
        if !bad.is_empty() {
            tracing::warn!(
                value = %v,
                unknown = %bad.join(","),
                "vk VICTORY_VK_ALIAS_EXCLUDE_HDR: unknown formats ignored (an empty list excludes all)"
            );
        }
        Some(mask)
    });
    explicit.unwrap_or_else(|| unset_exclude_hdr(hdr_zero_clear_on()))
}

/// What stays off the pool with `VICTORY_VK_ALIAS_EXCLUDE_HDR` unset:
/// [`HDR_DEFAULT`], or with the zero-clear ([`hdr_zero_clear_on`]) only
/// [`HDR_KEPT_OFF_CLEARED`].
fn unset_exclude_hdr(zero_clear: bool) -> u8 {
    if zero_clear {
        HDR_KEPT_OFF_CLEARED
    } else {
        HDR_DEFAULT
    }
}

/// R16G16B16A16_FLOAT (DXGI 10) stays off the pool where the others are
/// pooled with a zero-clear. The title reads such a target in frames in
/// which it has not written it since another target was bound over the same
/// pages: on the console the picture is still there, and here the
/// takeover's clear had made it black. The scene of the pause menu's
/// character page was black seven frames in eight (Series S profile,
/// 1920x1080, a 12 GB card). `VICTORY_VK_ALIAS_EXCLUDE_HDR=0` pools it
/// again.
const HDR_KEPT_OFF_CLEARED: u8 = 1 << 2;

/// All [`HDR_FORMATS`].
const HDR_ALL: u8 = (1 << HDR_FORMATS.len()) - 1;

/// The unset default: R16G16B16A16_FLOAT (DXGI 10, run 1664) and
/// R11G11B10_FLOAT (DXGI 26, runs 2363/2364).
const HDR_DEFAULT: u8 = (1 << 2) | (1 << 4);
const _: () = assert!(HDR_FORMATS[2].0 == 10);
const _: () = assert!(HDR_FORMATS[4].0 == 26);

/// `VICTORY_VK_ALIAS_EXCLUDE_HDR` as a mask of [`HDR_FORMATS`], and the
/// tokens it did not know. Unset: [`HDR_DEFAULT`]; `1` or nothing known: all.
fn parse_exclude_hdr(v: Option<&str>) -> (u8, Vec<String>) {
    let Some(v) = v.map(str::trim) else {
        return (HDR_DEFAULT, Vec::new());
    };
    match v {
        "" | "1" | "all" => return (HDR_ALL, Vec::new()),
        "0" | "none" => return (0, Vec::new()),
        _ => {}
    }
    let mut mask = 0u8;
    let mut bad = Vec::new();
    for t in v.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let lower = t.to_ascii_lowercase();
        let found = HDR_FORMATS.iter().position(|&(dxgi, name)| {
            lower == name || lower.parse::<u32>().is_ok_and(|n| n == dxgi)
        });
        match found {
            Some(i) => mask |= 1 << i,
            None => bad.push(t.to_string()),
        }
    }
    if mask == 0 {
        // Nothing known: the safe default (no magenta) rather than none.
        mask = HDR_ALL;
    }
    (mask, bad)
}

/// The `VICTORY_VK_ALIAS_EXCLUDE_HDR` setting for the log line: `1` (all), `0`, or the
/// DXGI numbers left off.
fn exclude_hdr_text() -> String {
    match exclude_hdr_mask() {
        HDR_ALL => "1".into(),
        0 => "0".into(),
        m => HDR_FORMATS
            .iter()
            .enumerate()
            .filter(|(i, _)| m & (1 << i) != 0)
            .map(|(_, (d, _))| d.to_string())
            .collect::<Vec<_>>()
            .join(","),
    }
}

/// The multi-channel float colour formats (host DXGI) and their knob names:
/// R32G32B32A32_FLOAT (2), R32G32B32_FLOAT (6), R16G16B16A16_FLOAT (10),
/// R32G32_FLOAT (16), R11G11B10_FLOAT (26), R16G16_FLOAT (34),
/// R9G9B9E5_SHAREDEXP (67).
pub(crate) const HDR_FORMATS: [(u32, &str); 7] = [
    (2, "rgba32f"),
    (6, "rgb32f"),
    (10, "rgba16f"),
    (16, "rg32f"),
    (26, "r11g11b10"),
    (34, "rg16f"),
    (67, "rgb9e5"),
];

fn hdr_index(dxgi: u32) -> Option<usize> {
    HDR_FORMATS.iter().position(|&(d, _)| d == dxgi)
}

/// A multi-channel float colour format ([`HDR_FORMATS`]).
pub(crate) fn hdr_float(dxgi: u32) -> bool {
    hdr_index(dxgi).is_some()
}

/// Since the start, per [`HDR_FORMATS`] entry: title footprint bytes left
/// off the pool, bytes made on it, and the counts of each
/// (`[excluded, pooled, excluded_n, pooled_n]`).
pub(crate) static HDR_FORMAT_BYTES: [[AtomicU64; 4]; 7] =
    [const { [const { AtomicU64::new(0) }; 4] }; 7];

/// Counts one float HDR target of `dxgi` with `bytes` of footprint, left
/// off the pool (`excluded`) or made on it; in total and per format.
pub(crate) fn note_hdr(dxgi: u32, bytes: u64, excluded: bool) {
    let (b, n) = if excluded {
        (HDR_EXCLUDED, HDR_EXCLUDED_N)
    } else {
        (HDR_POOLED, HDR_POOLED_N)
    };
    HDR_BYTES[b].fetch_add(bytes, Relaxed);
    HDR_BYTES[n].fetch_add(1, Relaxed);
    if let Some(i) = hdr_index(dxgi) {
        let k = usize::from(!excluded);
        HDR_FORMAT_BYTES[i][k].fetch_add(bytes, Relaxed);
        HDR_FORMAT_BYTES[i][k + 2].fetch_add(1, Relaxed);
    }
}

/// `dxgi=26:412.0MB/120 off, 0.0MB/0 on; ...` for the formats seen.
fn hdr_format_text() -> String {
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    let mut out = Vec::new();
    for (i, (dxgi, _)) in HDR_FORMATS.iter().enumerate() {
        let [off, on, off_n, on_n] = std::array::from_fn(|k| HDR_FORMAT_BYTES[i][k].load(Relaxed));
        if off_n + on_n == 0 {
            continue;
        }
        out.push(format!(
            "dxgi={dxgi}:{:.1}MB/{off_n} off,{:.1}MB/{on_n} on",
            mb(off),
            mb(on)
        ));
    }
    if out.is_empty() {
        "none seen".into()
    } else {
        out.join(" ")
    }
}

/// Since the start: title footprint bytes of float HDR targets made on the
/// pool, and of those left off it by [`exclude_hdr_format`]; and the counts.
pub(crate) static HDR_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const HDR_POOLED: usize = 0;
pub(crate) const HDR_EXCLUDED: usize = 1;
pub(crate) const HDR_POOLED_N: usize = 2;
pub(crate) const HDR_EXCLUDED_N: usize = 3;

/// One prelude for the takeover discards of a whole Execute
/// (`VICTORY_VK_ALIAS_PRELUDE_BATCH=1`; off by default since the alias fix,
/// 12-08: one prelude right ahead of each list that has discards).
///
/// Why off: [`place`] moves a discard ahead of earlier lists of the Execute
/// when none of them *touched* its tiles, but what a list touches is known
/// only for its noted writes and the textures it holds (render and depth
/// targets, copy operands, resources its barriers name). Sampled reads,
/// through descriptor tables or the resource heap (SM 6.6), are never held,
/// so a discard (a write of every tile of the image) could move ahead of a
/// list that still reads another target's live data on those tiles. Run
/// 1643 moved ~2,400 of ~5,000 discards a second that way (`moved`), and had
/// one-frame dropouts (sunlight, water, leaves) and exposure blowouts.
pub(crate) fn batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_PRELUDE_BATCH").is_ok_and(|v| v == "1"))
}

/// Where the takeover discards of one Execute go (vk-submit-opt 12-07, run
/// 1624: ~480 recordings of ours a second, one per list that took tiles
/// over). `takes[i]` holds the slots of the images discarded ahead of list
/// `i`; `touched(i, b)` adds to `b` the slots of every pooled image list `i`
/// uses (writes, targets, and reads of the pool images it holds). Returns,
/// for each list with discards, the list whose prelude carries them
/// (`usize::MAX` for the others).
///
/// A discard moves ahead of earlier lists of the same Execute only when none
/// of them touched any of its tiles (no image they touched is it or shares
/// a tile with it): nothing between its new place and its old one reads,
/// writes or holds those tiles, so it changes nothing those lists see, and
/// the list it was for still finds it done. A later list whose discards
/// meet a tile touched since the open prelude starts a new prelude right
/// ahead of itself. The claims themselves are made list by list in
/// submission order as before (`submit`); only the recording that carries
/// the barriers changes. An Execute has no waits between its lists, so the
/// other queues see the same order.
pub(crate) fn place(
    takes: &[Vec<u32>],
    reg: &Reg,
    mut touched: impl FnMut(usize, &mut Bits),
) -> Vec<usize> {
    let mut at = vec![usize::MAX; takes.len()];
    let mut set = Bits::default();
    // The open prelude (ahead of list `start`), and the lists from `start`
    // up to `added` whose images are in `set`.
    let mut start: Option<usize> = None;
    let mut added = 0;
    for (i, take) in takes.iter().enumerate() {
        if take.is_empty() {
            continue;
        }
        if let Some(s) = start {
            while added < i {
                touched(added, &mut set);
                added += 1;
            }
            if !take
                .iter()
                .any(|&x| set.get(x) || reg.overlap(x).intersects(&set))
            {
                at[i] = s;
                continue;
            }
        }
        start = Some(i);
        set = Bits::default();
        added = i;
        at[i] = i;
    }
    at
}

/// [`place`] on the live images.
pub(crate) fn place_live(takes: &[Vec<u32>], touched: impl FnMut(usize, &mut Bits)) -> Vec<usize> {
    let r = reg();
    place(takes, &r, touched)
}

/// Since the last line: handovers inside recordings (discarded inline),
/// images discarded ahead of their list, recordings of ours made for
/// them, first claims among those, and those of them carried by the prelude
/// of an earlier list of the same Execute ([`place`]); uses noted from the
/// title's barriers (`vklist::alias_barrier_note`), and handovers found
/// after the write (a UAV barrier: not discarded); readers after a
/// takeover queued to go private ([`readers_on`]).
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const IN_LIST: usize = 0;
pub(crate) const AHEAD: usize = 1;
pub(crate) const PRELUDES: usize = 2;
pub(crate) const FIRST: usize = 3;
pub(crate) const MOVED: usize = 4;
pub(crate) const BARRIER: usize = 5;
pub(crate) const LATE: usize = 6;
pub(crate) const READERS: usize = 7;

/// A line every ~5 s with the counts since the last.
pub(crate) fn log_now() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(at) = *g else {
        *g = Some(now);
        return;
    };
    let secs = now.duration_since(at).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *g = Some(now);
    drop(g);
    let [a, b, c, d, e, f, g, r] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let [made_bare, made_ordered] = victory_vk::tex::take_alias_creations();
    tracing::info!(
        "vk alias takeovers (VICTORY_VK_ALIAS_TAKEOVER) per second: {:.1} handovers inside lists (discarded there), {:.1} images discarded ahead of their list ({:.1} of them first claims) in {:.1} recordings of ours ({:.1} of the images carried by an earlier list's, VICTORY_VK_ALIAS_PRELUDE_BATCH={}); {:.1} uses noted from the title's barriers, {:.1} handovers found after the write (UAV barriers, not discarded); pooled images made: {} with no creation transition (the first claim's discard), {} with an ordered one; alias_no_dcc={}",
        a as f64 / secs,
        b as f64 / secs,
        d as f64 / secs,
        c as f64 / secs,
        e as f64 / secs,
        u8::from(batch_on()),
        f as f64 / secs,
        g as f64 / secs,
        made_bare,
        made_ordered,
        alias_no_dcc_text(victory_vk::tex::alias_no_dcc()),
    );
    let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
    tracing::info!(
        "vk alias readers (VICTORY_VK_ALIAS_READERS_PRIVATE={}): {:.1} per second queued to go private (read after a takeover); since the start {} textures moved off the pool ({:.1} MB, cap VICTORY_VK_ALIAS_PRIVATE_MB={:.0}), {} left on it at the cap; float HDR targets (VICTORY_VK_ALIAS_EXCLUDE_HDR={}) since the start: {} on the pool ({:.1} MB title footprint), {} left off it ({:.1} MB); per format: {}",
        u8::from(readers_on()),
        r as f64 / secs,
        PRIVATE_NOW[PRIV_MOVED].load(Relaxed),
        mb(PRIVATE_NOW[PRIV_BYTES].load(Relaxed)),
        mb(private_cap_bytes()),
        PRIVATE_NOW[PRIV_CAPPED].load(Relaxed),
        exclude_hdr_text(),
        HDR_BYTES[HDR_POOLED_N].load(Relaxed),
        mb(HDR_BYTES[HDR_POOLED].load(Relaxed)),
        HDR_BYTES[HDR_EXCLUDED_N].load(Relaxed),
        mb(HDR_BYTES[HDR_EXCLUDED].load(Relaxed)),
        hdr_format_text(),
    );
}

/// `alias_no_dcc` for the line: `true`, `false`, or `unknown` before the
/// first pooled image.
fn alias_no_dcc_text(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    use super::*;

    /// The per-tile model the bitsets replace (main 12-07..08), as it was:
    /// the reference every decision of the bitsets is checked against.
    mod tiles {
        use std::collections::HashMap;

        #[derive(Default)]
        pub(super) struct InList {
            handovers: u64,
            tiles: HashMap<u32, u64>,
            seen: HashMap<u64, u64>,
            /// (image, its tiles, handed) in first-use order.
            pub(super) order: Vec<(u64, Vec<u32>, bool)>,
        }

        impl InList {
            pub(super) fn used(&mut self, id: u64, tiles: &[u32]) -> bool {
                let first = match self.seen.get(&id) {
                    Some(&at) if at == self.handovers => return false,
                    Some(_) => false,
                    None => true,
                };
                let mut from = false;
                for &t in tiles {
                    if let Some(o) = self.tiles.insert(t, id)
                        && o != id
                    {
                        from = true;
                    }
                }
                if from {
                    self.handovers += 1;
                }
                self.seen.insert(id, self.handovers);
                if first {
                    self.order.push((id, tiles.to_vec(), from));
                }
                from
            }

            /// Wave 10B: the title's own discard, recorded inline: a use
            /// whose discard is done (never claimed with one).
            pub(super) fn title_discarded(&mut self, id: u64, tiles: &[u32]) {
                let first = match self.seen.get(&id) {
                    Some(&at) if at == self.handovers => return,
                    Some(_) => false,
                    None => true,
                };
                let mut from = false;
                for &t in tiles {
                    if let Some(o) = self.tiles.insert(t, id)
                        && o != id
                    {
                        from = true;
                    }
                }
                if from {
                    self.handovers += 1;
                }
                self.seen.insert(id, self.handovers);
                if first {
                    self.order.push((id, tiles.to_vec(), true));
                }
            }
        }

        /// Tile owners, and the images that have owned tiles (an image
        /// that never has is discarded at its first claim).
        #[derive(Default)]
        pub(super) struct Owners {
            owner: HashMap<u32, u64>,
            owned: std::collections::HashSet<u64>,
        }

        impl Owners {
            pub(super) fn submit(&mut self, list: &InList) -> Vec<u64> {
                let mut out = Vec::new();
                for (id, tiles, handed) in &list.order {
                    if *handed {
                        continue;
                    }
                    let mut other = false;
                    for &t in tiles {
                        let o = self.owner.entry(t).or_insert(0);
                        if *o != *id {
                            other |= *o != 0;
                            *o = *id;
                        }
                    }
                    if other || !self.owned.contains(id) {
                        out.push(*id);
                    }
                }
                for (&t, &id) in &list.tiles {
                    self.owner.insert(t, id);
                }
                // Owning: every tile its own after the list.
                for (id, tiles, _) in &list.order {
                    if tiles.iter().all(|t| self.owner.get(t) == Some(id)) {
                        self.owned.insert(*id);
                    }
                }
                out
            }

            /// A dropped image's tiles keep its id as their owner (as the
            /// pool's did), so a later image on them sees another's.
            pub(super) fn forget(&mut self, id: u64) {
                self.owned.remove(&id);
            }
        }
    }

    /// A small xorshift for the randomised runs.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Both models side by side: images by id, with their tiles and slots.
    struct Both {
        reg: Reg,
        owners: Owners,
        ref_owners: tiles::Owners,
        live: HashMap<u64, (Arc<[u32]>, u32)>,
        next_id: u64,
        /// Handovers and discards seen (the runs must have some).
        handovers: usize,
        discards: usize,
    }

    impl Both {
        fn new() -> Both {
            Both {
                reg: Reg::new(),
                owners: Owners::default(),
                ref_owners: tiles::Owners::default(),
                live: HashMap::new(),
                next_id: 1,
                handovers: 0,
                discards: 0,
            }
        }

        fn add(&mut self, tiles: &[u32]) -> u64 {
            let t: Arc<[u32]> = tiles.into();
            let slot = self.reg.add(t.clone());
            self.owners.valid.clear(slot);
            let id = self.next_id;
            self.next_id += 1;
            self.live.insert(id, (t, slot));
            id
        }

        fn remove(&mut self, id: u64) {
            let (_, slot) = self.live.remove(&id).unwrap();
            self.reg.remove(slot);
            self.owners.valid.clear(slot);
            self.ref_owners.forget(id);
        }

        /// A list using `uses` in order: the handover answers of both models
        /// per use, then what each discards ahead of it, compared; executed
        /// `times` times.
        fn list(&mut self, uses: &[u64], times: usize) {
            let mut l = InList::<u64>::default();
            let mut r = tiles::InList::default();
            for &id in uses {
                let (t, slot) = self.live[&id].clone();
                let a = l.used_with(slot, self.reg.overlap(slot), || id);
                let b = r.used(id, &t);
                assert_eq!(a, b, "handover of {id} in {uses:?}");
                self.handovers += usize::from(a);
            }
            for _ in 0..times {
                let mut a: Vec<u64> = self
                    .owners
                    .submit(&l, &self.reg)
                    .into_iter()
                    .copied()
                    .collect();
                let mut b = self.ref_owners.submit(&r);
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "discards ahead of {uses:?}");
                self.discards += a.len();
            }
        }
    }

    #[test]
    fn vk_cpu_alias_bitsets_match_per_tile_ownership_on_partial_overlaps() {
        // A shares tile 1 with B and tile 2 with C; B and C share nothing.
        let mut m = Both::new();
        let a = m.add(&[0, 1, 2]);
        let b = m.add(&[1, 5]);
        let c = m.add(&[2, 6]);
        assert!(m.reg.overlap(m.live[&b].1).get(m.live[&a].1));
        assert!(!m.reg.overlap(m.live[&b].1).get(m.live[&c].1));
        m.list(&[a], 1); // A's first claim
        m.list(&[a], 2); // its own: nothing
        m.list(&[b], 1); // B takes tile 1 (and first)
        m.list(&[c], 1); // C takes tile 2: B keeps its own
        m.list(&[b], 1); // B: nothing
        m.list(&[a], 1); // A: discarded (B and C took tiles)
        m.list(&[b, c], 1); // both discarded (A took them back)
        m.list(&[a, b], 1); // A claims; B is a handover inside
        m.list(&[c], 1); // C: A took tile 2
        m.list(&[b, a, b], 1); // handovers both ways inside
    }

    #[test]
    fn vk_cpu_alias_bitsets_match_per_tile_ownership_on_random_runs() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut handovers, mut discards) = (0, 0);
        for run in 0..200 {
            let mut m = Both::new();
            let pool = 24 + rng.below(40) as u32;
            let mut ids: Vec<u64> = Vec::new();
            for _ in 0..(4 + rng.below(12)) {
                let n = 1 + rng.below(6) as usize;
                let start = rng.below(u64::from(pool)) as u32;
                let tiles: Vec<u32> = (0..n)
                    .map(|k| (start + k as u32 * (1 + rng.below(3) as u32)) % pool)
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                ids.push(m.add(&tiles));
            }
            for step in 0..120 {
                match rng.below(10) {
                    // An image goes, another comes (slots are reused).
                    0 if ids.len() > 2 => {
                        let i = rng.below(ids.len() as u64) as usize;
                        m.remove(ids.swap_remove(i));
                        let n = 1 + rng.below(6) as u32;
                        let start = rng.below(u64::from(pool)) as u32;
                        let tiles: Vec<u32> = (0..n).map(|k| (start + k) % pool).collect();
                        ids.push(m.add(&tiles));
                    }
                    _ => {
                        let n = 1 + rng.below(6) as usize;
                        let uses: Vec<u64> = (0..n)
                            .map(|_| ids[rng.below(ids.len() as u64) as usize])
                            .collect();
                        let times = 1 + rng.below(2) as usize;
                        let _ = (run, step);
                        m.list(&uses, times);
                    }
                }
            }
            handovers += m.handovers;
            discards += m.discards;
        }
        assert!(
            handovers > 1000 && discards > 1000,
            "{handovers} {discards}"
        );
    }

    #[test]
    fn vk_cpu_alias_a_takeover_discards_the_taker_once_and_a_rewrite_does_not() {
        let mut m = Both::new();
        let a = m.add(&[0, 1, 2, 3]);
        let b = m.add(&[2, 3, 4]);
        let run = |m: &mut Both, uses: &[u64]| -> Vec<u64> {
            let mut l = InList::<u64>::default();
            for &id in uses {
                let s = m.live[&id].1;
                l.used_with(s, m.reg.overlap(s), || id);
            }
            m.owners.submit(&l, &m.reg).into_iter().copied().collect()
        };
        assert_eq!(run(&mut m, &[a]), vec![a], "A's first claim");
        assert!(run(&mut m, &[a]).is_empty(), "A again: its own");
        assert_eq!(run(&mut m, &[b]), vec![b], "B takes 2 and 3");
        assert!(run(&mut m, &[b]).is_empty());
        assert_eq!(run(&mut m, &[a]), vec![a], "A takes them back");
        assert_eq!(run(&mut m, &[b]), vec![b]);
    }

    #[test]
    fn vk_cpu_alias_a_handover_inside_a_list_is_found_there_and_not_claimed_again() {
        let mut reg = Reg::new();
        let a = reg.add(Arc::from(&[0u32, 1][..]));
        let b = reg.add(Arc::from(&[1u32, 2][..]));
        let c = reg.add(Arc::from(&[7u32][..]));
        let mut owners = Owners::default();
        let mut p = InList::<u32>::default();
        p.used_with(a, reg.overlap(a), || a);
        owners.submit(&p, &reg);

        let mut l = InList::<u32>::default();
        assert!(!l.used_with(a, reg.overlap(a), || a), "A's first use");
        assert!(
            !l.used_with(a, reg.overlap(a), || a),
            "A again, nothing since"
        );
        assert!(
            l.used_with(b, reg.overlap(b), || b),
            "B takes tile 1 from A"
        );
        assert!(
            !l.used_with(b, reg.overlap(b), || b),
            "B again: its own now"
        );
        assert!(l.used_with(a, reg.overlap(a), || a), "A takes tile 1 back");
        assert!(!l.used_with(c, reg.overlap(c), || c), "C shares nothing");
        // A claims its own; B was handed over inside (no claim); C's first
        // claim discards it.
        assert_eq!(owners.submit(&l, &reg), vec![&c]);
        // After it A owns its tiles (its last user), B does not.
        let mut l2 = InList::<u32>::default();
        l2.used_with(b, reg.overlap(b), || b);
        assert_eq!(owners.submit(&l2, &reg), vec![&b]);
    }

    #[test]
    fn vk_cpu_alias_a_dropped_image_leaves_its_peers_and_its_slot_starts_fresh() {
        let mut m = Both::new();
        let a = m.add(&[0, 1]);
        let b = m.add(&[1, 2]);
        let sb = m.live[&b].1;
        m.list(&[a], 1);
        m.list(&[b], 1);
        m.remove(b);
        assert!(m.reg.overlap(m.live[&a].1).is_empty(), "A has no peer left");
        // The next image takes B's slot: not owning anything yet.
        let c = m.add(&[5]);
        assert_eq!(m.live[&c].1, sb);
        m.list(&[c], 1);
        m.list(&[a], 1);
        m.list(&[c, a], 1);
    }

    /// `place` with images `0..` on the tiles given, and list `i` touching
    /// the images in `used[i]`.
    fn placed(images: &[&[u32]], takes: &[&[u32]], used: &[&[u32]]) -> Vec<usize> {
        let mut reg = Reg::new();
        for t in images {
            reg.add(Arc::from(*t));
        }
        let takes: Vec<Vec<u32>> = takes.iter().map(|t| t.to_vec()).collect();
        place(&takes, &reg, |i, b| {
            for &s in used[i] {
                b.set(s);
            }
        })
    }

    const NONE: usize = usize::MAX;

    #[test]
    fn vk_cpu_alias_discards_of_one_execute_share_a_prelude_when_nothing_between_touches_them() {
        // Images 0..4 on tiles of their own; lists 0, 2 and 3 discard images
        // nothing earlier in the Execute touched: one prelude, ahead of list 0.
        let images: [&[u32]; 5] = [&[1, 2], &[3, 4], &[5, 6], &[7], &[8]];
        let at = placed(
            &images,
            &[&[0], &[], &[2], &[3, 4]],
            &[&[0], &[1], &[2], &[3, 4]],
        );
        assert_eq!(at, vec![0, NONE, 0, 0]);
        let reg = Reg::new();
        assert_eq!(
            place(&[vec![], vec![]], &reg, |_, _| panic!("nothing to place")),
            vec![NONE, NONE]
        );
    }

    #[test]
    fn vk_cpu_alias_a_discard_over_a_tile_an_earlier_list_touched_stays_with_its_list() {
        // Image 1 (tile 3) used by list 1; list 2 discards image 2, which
        // shares tile 3: a new prelude ahead of list 2; list 3 (image 3,
        // tile 9) joins that one.
        let images: [&[u32]; 4] = [&[1], &[3], &[3, 4], &[9]];
        let at = placed(&images, &[&[0], &[], &[2], &[3]], &[&[0], &[1], &[2], &[3]]);
        assert_eq!(at, vec![0, NONE, 2, 2]);
        // The same image touched earlier counts too.
        assert_eq!(placed(&[&[4]], &[&[0], &[0]], &[&[0], &[0]]), vec![0, 1]);
    }

    #[test]
    fn vk_cpu_alias_a_sampled_read_is_invisible_to_place_so_batching_is_opt_in() {
        // Alias fix (12-08): images 0 and 1 share tile 5. List 0 only samples
        // image 0 (a table or heap read: not held, so not touched); list 1
        // discards image 1. `place` moves that discard ahead of list 0, over
        // the tile list 0 still reads: why `VICTORY_VK_ALIAS_PRELUDE_BATCH`
        // is off unless asked for (each list's discards then run right
        // ahead of it, after every earlier list of the queue).
        let images: [&[u32]; 2] = [&[5], &[5, 6]];
        assert_eq!(placed(&images, &[&[], &[1]], &[&[], &[1]]), vec![NONE, 1]);
        // With a discard of its own (image 2, tile 9), list 0 opens a prelude.
        let with_read_first: [&[u32]; 3] = [&[5], &[5, 6], &[9]];
        assert_eq!(
            placed(&with_read_first, &[&[2], &[1]], &[&[2], &[1]]),
            vec![0, 0],
            "list 1's discard joins list 0's prelude, ahead of list 0's read of tile 5"
        );
        if std::env::var_os("VICTORY_VK_ALIAS_PRELUDE_BATCH").is_none() {
            assert!(!batch_on());
        }
    }

    /// Magenta fix (12-08): a list that finds an image in a read state
    /// after another image took some of its tiles names it a reader; one
    /// that finds it still owning them, or writes it first, does not.
    #[test]
    fn vk_cpu_alias_a_reader_after_a_partial_takeover_is_named_and_others_are_not() {
        let mut m = Both::new();
        // A: a big target; B takes two of its tiles (a partial overlap).
        let a = m.add(&[0, 1, 2, 3, 4, 5]);
        let b = m.add(&[4, 5, 6]);
        let (sa, sb) = (m.live[&a].1, m.live[&b].1);
        let run = |m: &mut Both, writes: &[u64], reads: &[u64]| -> (Vec<u64>, Vec<u64>) {
            let mut l = InList::<u64>::default();
            for &id in reads {
                let s = m.live[&id].1;
                l.read_before_with(s, m.reg.overlap(s), || id);
            }
            for &id in writes {
                let s = m.live[&id].1;
                l.used_with(s, m.reg.overlap(s), || id);
            }
            let (d, r) = m.owners.submit_readers(&l, &m.reg);
            (
                d.into_iter().copied().collect(),
                r.into_iter().copied().collect(),
            )
        };
        assert_eq!(
            run(&mut m, &[a], &[]),
            (vec![a], vec![]),
            "A written: first claim"
        );
        assert_eq!(
            run(&mut m, &[], &[a]),
            (vec![], vec![]),
            "A read, still its own"
        );
        assert_eq!(
            run(&mut m, &[b], &[]),
            (vec![b], vec![]),
            "B takes tiles 4 and 5"
        );
        assert_eq!(
            run(&mut m, &[], &[a]),
            (vec![], vec![a]),
            "A read after the takeover"
        );
        // A read-then-write list (SRV -> RT) is a reader and a claim both.
        assert_eq!(run(&mut m, &[a], &[a]), (vec![a], vec![a]));
        assert_eq!(
            run(&mut m, &[], &[a]),
            (vec![], vec![]),
            "A owns them again"
        );
        // B read: A took its tiles back.
        assert_eq!(run(&mut m, &[], &[b]), (vec![], vec![b]));
        // A write before the read in the list: it reads its own write.
        let mut l = InList::<u64>::default();
        l.used_with(sb, m.reg.overlap(sb), || b);
        l.read_before_with(sb, m.reg.overlap(sb), || b);
        l.read_before_with(sa, m.reg.overlap(sa), || a);
        assert!(!l.is_empty());
        let (d, r) = m.owners.submit_readers(&l, &m.reg);
        assert_eq!(d.into_iter().copied().collect::<Vec<_>>(), vec![b]);
        assert_eq!(
            r.into_iter().copied().collect::<Vec<_>>(),
            vec![a],
            "B was written first in the list; A's tiles were taken by B in it"
        );
    }

    /// A read note changes no ownership: the discards of the per-tile
    /// model are the same with reads sprinkled in.
    #[test]
    fn vk_cpu_alias_read_notes_leave_the_claims_as_they_were() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        for _ in 0..100 {
            let mut with = Both::new();
            let mut without = Both::new();
            let pool = 16 + rng.below(24) as u32;
            let mut ids = Vec::new();
            for _ in 0..(3 + rng.below(8)) {
                let n = 1 + rng.below(5) as u32;
                let start = rng.below(u64::from(pool)) as u32;
                let tiles: Vec<u32> = (0..n).map(|k| (start + k) % pool).collect();
                let id = with.add(&tiles);
                assert_eq!(without.add(&tiles), id);
                ids.push(id);
            }
            for _ in 0..80 {
                let pick = |rng: &mut Rng| ids[rng.below(ids.len() as u64) as usize];
                let writes: Vec<u64> = (0..rng.below(4)).map(|_| pick(&mut rng)).collect();
                let reads: Vec<u64> = (0..rng.below(4)).map(|_| pick(&mut rng)).collect();
                let mut l1 = InList::<u64>::default();
                let mut l2 = InList::<u64>::default();
                for &id in &reads {
                    let s = with.live[&id].1;
                    l1.read_before_with(s, with.reg.overlap(s), || id);
                }
                for &id in &writes {
                    let s = with.live[&id].1;
                    l1.used_with(s, with.reg.overlap(s), || id);
                    l2.used_with(s, without.reg.overlap(s), || id);
                }
                let d1: Vec<u64> = with
                    .owners
                    .submit_readers(&l1, &with.reg)
                    .0
                    .into_iter()
                    .copied()
                    .collect();
                let d2: Vec<u64> = without
                    .owners
                    .submit(&l2, &without.reg)
                    .into_iter()
                    .copied()
                    .collect();
                assert_eq!(d1, d2);
            }
        }
    }

    // ---- Wave 10B: the title's discard as the claim ----------------------

    /// What a list does, in the title's order: a write-use of a pooled
    /// image (a target, UAV, clear, copy or barrier into a write), the
    /// title's own discard of one (recorded inline by `vklist::copies`),
    /// or a sampled read nothing notes.
    #[derive(Clone, Copy, Debug)]
    enum Ev {
        Use(u64),
        Discard(u64),
        Read(u64),
    }

    /// One queue's tiles, run event by event against both the title's view
    /// (the console: tiles change only at the title's own writes and
    /// discards) and ours (preludes run ahead of their list). Each tile
    /// holds the image whose state (bytes and compression) is on it.
    #[derive(Default)]
    struct Tiles {
        title: HashMap<u32, u64>,
        ours: HashMap<u32, u64>,
        /// Uses that found another image's state on their tiles (a stale
        /// compression state the discards exist to prevent).
        dirty_uses: usize,
        /// Reads the title makes of its own live data that found another
        /// image's state instead (a discard of ours ran too early: the run
        /// 1643 failure).
        bad_reads: Vec<usize>,
        reads: usize,
        /// Discards of ours ahead of lists, preludes, inline discards.
        ahead: usize,
        preludes: usize,
    }

    impl Tiles {
        fn owns(map: &HashMap<u32, u64>, id: u64, tiles: &[u32]) -> bool {
            tiles.iter().all(|t| map.get(t) == Some(&id))
        }
        fn set(map: &mut HashMap<u32, u64>, id: u64, tiles: &[u32]) {
            for &t in tiles {
                map.insert(t, id);
            }
        }
    }

    /// Records `evs` as a list (`title_claim`: [`InList::title_discarded_with`]
    /// on the title's discards, as `vklist::alias_title_discard` with the
    /// switch on), then executes it `times` times: claims, the prelude, and
    /// the events with their inline discards.
    fn run_list(m: &mut Both, t: &mut Tiles, evs: &[Ev], times: usize, title_claim: bool) {
        let mut l = InList::<u64>::default();
        // Per event: an inline discard of ours recorded ahead of it.
        let mut inline = Vec::with_capacity(evs.len());
        for e in evs {
            match *e {
                Ev::Use(id) => {
                    let s = m.live[&id].1;
                    inline.push(l.used_with(s, m.reg.overlap(s), || id));
                }
                Ev::Discard(id) => {
                    if title_claim {
                        let s = m.live[&id].1;
                        l.title_discarded_with(s, m.reg.overlap(s), || id);
                    }
                    inline.push(false);
                }
                Ev::Read(_) => inline.push(false),
            }
        }
        for _ in 0..times {
            let c = m.owners.submit_claims(&l, &m.reg);
            if !c.discard.is_empty() {
                t.preludes += 1;
            }
            for &&id in &c.discard {
                let tiles = m.live[&id].0.clone();
                Tiles::set(&mut t.ours, id, &tiles);
                t.ahead += 1;
            }
            for (e, &inl) in evs.iter().zip(&inline) {
                match *e {
                    Ev::Use(id) => {
                        let tiles = m.live[&id].0.clone();
                        if inl {
                            Tiles::set(&mut t.ours, id, &tiles);
                        }
                        if !Tiles::owns(&t.ours, id, &tiles) {
                            t.dirty_uses += 1;
                        }
                        Tiles::set(&mut t.ours, id, &tiles);
                        Tiles::set(&mut t.title, id, &tiles);
                    }
                    Ev::Discard(id) => {
                        let tiles = m.live[&id].0.clone();
                        Tiles::set(&mut t.ours, id, &tiles);
                        Tiles::set(&mut t.title, id, &tiles);
                    }
                    Ev::Read(id) => {
                        let tiles = m.live[&id].0.clone();
                        // Only a read of live data counts (on the console
                        // too, a target read after another took its tiles
                        // reads the other's bytes).
                        if Tiles::owns(&t.title, id, &tiles) {
                            if !Tiles::owns(&t.ours, id, &tiles) {
                                t.bad_reads.push(t.reads);
                            }
                            t.reads += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vk_cpu_alias_title_discard_first_is_the_claim_and_moves_ownership() {
        // A and B share tiles 2 and 3; C shares nothing.
        let mut m = Both::new();
        let a = m.add(&[0, 1, 2, 3]);
        let b = m.add(&[2, 3, 4]);
        let c = m.add(&[9]);
        let (sa, sb, sc) = (m.live[&a].1, m.live[&b].1, m.live[&c].1);
        let claim = |m: &mut Both, l: &InList<u64>| -> (Vec<u64>, u64, u64) {
            let c = m.owners.submit_claims(l, &m.reg);
            (
                c.discard.into_iter().copied().collect(),
                c.title_saved,
                c.claims,
            )
        };
        // A first claimed by a plain use: discarded ahead, as before.
        let mut l = InList::<u64>::default();
        l.used_with(sa, m.reg.overlap(sa), || a);
        assert_eq!(claim(&mut m, &l), (vec![a], 0, 1));
        // B: the title discards it, then writes it: its claim takes A's
        // tiles but discards nothing of ours (counted as saved).
        let mut l = InList::<u64>::default();
        l.title_discarded_with(sb, m.reg.overlap(sb), || b);
        assert!(
            !l.used_with(sb, m.reg.overlap(sb), || b),
            "B's write after its discard: its own, no inline discard"
        );
        assert_eq!(claim(&mut m, &l), (vec![], 1, 1));
        // A lost tiles 2 and 3 to B: its next plain use is discarded.
        let mut l = InList::<u64>::default();
        l.used_with(sa, m.reg.overlap(sa), || a);
        assert_eq!(claim(&mut m, &l), (vec![a], 0, 1));
        // A title discard of an image that still owns its tiles: nothing
        // saved (there was nothing to discard), nothing discarded.
        let mut l = InList::<u64>::default();
        l.title_discarded_with(sa, m.reg.overlap(sa), || a);
        assert_eq!(claim(&mut m, &l), (vec![], 0, 1));
        // C's first claim by the title's discard: saved too.
        let mut l = InList::<u64>::default();
        l.title_discarded_with(sc, m.reg.overlap(sc), || c);
        assert_eq!(claim(&mut m, &l), (vec![], 1, 1));
    }

    #[test]
    fn vk_cpu_alias_title_discard_after_a_use_keeps_the_claims_discard() {
        // B used before the title discards it in the same list: that use
        // found A's state, so B's claim still discards it ahead.
        let mut m = Both::new();
        let a = m.add(&[0, 1]);
        let b = m.add(&[1, 2]);
        let (sa, sb) = (m.live[&a].1, m.live[&b].1);
        let mut l = InList::<u64>::default();
        l.used_with(sa, m.reg.overlap(sa), || a);
        m.owners.submit_claims(&l, &m.reg);
        let mut l = InList::<u64>::default();
        l.used_with(sb, m.reg.overlap(sb), || b);
        l.title_discarded_with(sb, m.reg.overlap(sb), || b);
        let c = m.owners.submit_claims(&l, &m.reg);
        assert_eq!(c.discard, vec![&b]);
        assert_eq!(c.title_saved, 0);
        assert_eq!(c.kinds[usize::from(kind::TARGET)], 1);
    }

    #[test]
    fn vk_cpu_alias_title_discard_inside_a_list_after_a_peer_needs_no_second_discard() {
        // A used, then the title discards B (sharing a tile) and writes it:
        // the title's discard is the handover's; B's write is its own.
        let mut m = Both::new();
        let a = m.add(&[0, 1]);
        let b = m.add(&[1, 2]);
        let (sa, sb) = (m.live[&a].1, m.live[&b].1);
        let mut l = InList::<u64>::default();
        l.used_with(sa, m.reg.overlap(sa), || a);
        l.title_discarded_with(sb, m.reg.overlap(sb), || b);
        assert!(!l.used_with(sb, m.reg.overlap(sb), || b));
        // Then A again: B took tile 1 since, so a handover discard of A.
        assert!(l.used_with(sa, m.reg.overlap(sa), || a));
        let c = m.owners.submit_claims(&l, &m.reg);
        assert_eq!(c.discard, vec![&a], "A's first claim");
        assert_eq!(c.claims, 1, "B was handed over inside the list");
    }

    /// The latent hole the title's claim closes: a title discard with no
    /// write noted after it (into a read layout) wrote B's state over the
    /// tiles it shares with A, yet A kept owning them and its next use was
    /// not discarded.
    #[test]
    fn vk_cpu_alias_a_lone_title_discard_takes_the_tiles() {
        for title_claim in [false, true] {
            let mut m = Both::new();
            let mut t = Tiles::default();
            let a = m.add(&[0, 1]);
            let b = m.add(&[1, 2]);
            run_list(&mut m, &mut t, &[Ev::Use(a)], 1, title_claim);
            run_list(&mut m, &mut t, &[Ev::Discard(b)], 1, title_claim);
            run_list(&mut m, &mut t, &[Ev::Use(a)], 1, title_claim);
            assert_eq!(
                t.dirty_uses,
                usize::from(!title_claim),
                "title_claim={title_claim}"
            );
        }
    }

    /// Regression (alias fix 12-08, run 1643): a list that samples A (a
    /// read nothing notes) ahead of a list that takes A's tiles with B.
    /// B's discard must run after the read: with the title's discard it
    /// runs at the title's place in the later list; without, ahead of the
    /// later list (never ahead of the reading one: no batching).
    #[test]
    fn vk_cpu_alias_reader_before_takeover_across_lists_keeps_its_tiles() {
        for title_claim in [false, true] {
            let mut m = Both::new();
            let mut t = Tiles::default();
            let a = m.add(&[0, 1, 2]);
            let b = m.add(&[2, 3]);
            run_list(&mut m, &mut t, &[Ev::Use(a)], 1, title_claim);
            // List 0 reads A; list 1 takes tile 2 with B (a plain target
            // bind; then the title's discard and a write).
            run_list(&mut m, &mut t, &[Ev::Read(a)], 1, title_claim);
            run_list(&mut m, &mut t, &[Ev::Use(b)], 1, title_claim);
            run_list(&mut m, &mut t, &[Ev::Use(a)], 1, title_claim);
            run_list(&mut m, &mut t, &[Ev::Read(a)], 1, title_claim);
            run_list(
                &mut m,
                &mut t,
                &[Ev::Discard(b), Ev::Use(b)],
                1,
                title_claim,
            );
            assert!(t.bad_reads.is_empty(), "title_claim={title_claim}");
            assert_eq!(t.dirty_uses, 0);
            assert_eq!(t.reads, 2);
        }
        // The batch placement stays off by default: each list's discards
        // run right ahead of it (`vklist::alias_preludes_placed`).
        if std::env::var_os("VICTORY_VK_ALIAS_PRELUDE_BATCH").is_none() {
            assert!(!batch_on());
        }
    }

    /// Reader-before-takeover inside one list: the list samples A, then the
    /// title discards and writes B over A's tile. A prelude discard of B
    /// (ahead of the whole list) wrote B's state before the read; the
    /// title's own inline discard runs after it.
    #[test]
    fn vk_cpu_alias_reader_before_takeover_inside_a_list_reads_live_data_with_the_title_claim() {
        let evs = [Ev::Read(1), Ev::Discard(2), Ev::Use(2)];
        let mut bad = [0usize; 2];
        for (k, title_claim) in [false, true].into_iter().enumerate() {
            let mut m = Both::new();
            let mut t = Tiles::default();
            let a = m.add(&[0, 1, 2]);
            let b = m.add(&[2, 3]);
            assert_eq!((a, b), (1, 2));
            run_list(&mut m, &mut t, &[Ev::Use(a)], 1, title_claim);
            run_list(&mut m, &mut t, &evs, 1, title_claim);
            assert_eq!(t.dirty_uses, 0);
            bad[k] = t.bad_reads.len();
            assert_eq!(t.preludes, if title_claim { 1 } else { 2 });
        }
        assert_eq!(
            bad,
            [1, 0],
            "the prelude read-corrupts (18f90c2d5), the title's claim does not"
        );
    }

    /// Random lists of uses, title discards (each followed by a write of
    /// the same image, as a barrier into a write layout notes both) and
    /// reads, over partly overlapping images that come and go: with the
    /// title's claim no use ever finds another image's state, no read of
    /// live data is corrupted that 18f90c2d5 left alone, and fewer images
    /// are discarded ahead of their lists.
    #[test]
    fn vk_cpu_alias_title_claim_is_clean_on_random_runs() {
        let mut rng = Rng(0xA5A5_1234_DEAD_BEEF);
        let (mut saved, mut prel_saved, mut reads) = (0usize, 0usize, 0usize);
        for _ in 0..150 {
            let pool = 16 + rng.below(32) as u32;
            let mut shapes: Vec<Vec<u32>> = Vec::new();
            for _ in 0..(3 + rng.below(10)) {
                let n = 1 + rng.below(6) as u32;
                let start = rng.below(u64::from(pool)) as u32;
                shapes.push((0..n).map(|k| (start + k) % pool).collect());
            }
            // The same events for both: lists of events by image index.
            let mut lists: Vec<(Vec<(u8, usize)>, usize)> = Vec::new();
            for _ in 0..80 {
                let mut evs = Vec::new();
                for _ in 0..(1 + rng.below(6)) {
                    let i = rng.below(shapes.len() as u64) as usize;
                    match rng.below(5) {
                        0 | 1 => evs.push((0, i)),
                        2 => {
                            evs.push((1, i));
                            evs.push((0, i));
                        }
                        _ => evs.push((2, i)),
                    }
                }
                lists.push((evs, 1 + rng.below(2) as usize));
            }
            let mut out = Vec::new();
            for title_claim in [false, true] {
                let mut m = Both::new();
                let mut t = Tiles::default();
                let ids: Vec<u64> = shapes.iter().map(|s| m.add(s)).collect();
                for (evs, times) in &lists {
                    let evs: Vec<Ev> = evs
                        .iter()
                        .map(|&(k, i)| match k {
                            0 => Ev::Use(ids[i]),
                            1 => Ev::Discard(ids[i]),
                            _ => Ev::Read(ids[i]),
                        })
                        .collect();
                    run_list(&mut m, &mut t, &evs, *times, title_claim);
                }
                assert_eq!(t.dirty_uses, 0, "title_claim={title_claim}");
                out.push(t);
            }
            let (off, on) = (&out[0], &out[1]);
            assert_eq!(off.reads, on.reads);
            for r in &on.bad_reads {
                assert!(
                    off.bad_reads.contains(r),
                    "read {r} corrupted only with the title's claim"
                );
            }
            assert!(on.ahead <= off.ahead);
            assert!(on.preludes <= off.preludes);
            saved += off.ahead - on.ahead;
            prel_saved += off.preludes - on.preludes;
            reads += on.reads;
        }
        assert!(
            saved > 100 && prel_saved > 50 && reads > 1000,
            "{saved} {prel_saved} {reads}"
        );
    }

    /// The bitsets still match the per-tile model with title discards in:
    /// a title discard is a use whose discard is done (handed over).
    #[test]
    fn vk_cpu_alias_title_discards_match_per_tile_ownership() {
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        for _ in 0..100 {
            let mut m = Both::new();
            let pool = 16 + rng.below(24) as u32;
            let mut ids = Vec::new();
            for _ in 0..(3 + rng.below(8)) {
                let n = 1 + rng.below(5) as u32;
                let start = rng.below(u64::from(pool)) as u32;
                ids.push(m.add(&(0..n).map(|k| (start + k) % pool).collect::<Vec<_>>()));
            }
            for _ in 0..60 {
                let mut l = InList::<u64>::default();
                let mut r = tiles::InList::default();
                for _ in 0..(1 + rng.below(5)) {
                    let id = ids[rng.below(ids.len() as u64) as usize];
                    let (t, s) = m.live[&id].clone();
                    if rng.below(3) == 0 {
                        l.title_discarded_with(s, m.reg.overlap(s), || id);
                        r.title_discarded(id, &t);
                    } else {
                        assert_eq!(l.used_with(s, m.reg.overlap(s), || id), r.used(id, &t));
                    }
                }
                let mut a: Vec<u64> = m.owners.submit(&l, &m.reg).into_iter().copied().collect();
                let mut b = m.ref_owners.submit(&r);
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn vk_cpu_alias_kind_names_cover_every_kind() {
        assert_eq!(kind::NAMES.len(), kind::N);
        assert_eq!(usize::from(kind::TITLE), kind::N - 1);
    }

    #[test]
    fn vk_cpu_alias_hdr_float_formats() {
        for f in [2, 6, 10, 16, 26, 34, 67] {
            assert!(hdr_float(f), "{f}");
        }
        // RGBA8, RGB10A2, R32_FLOAT, D32, R16_FLOAT: not multi-channel float colour.
        for f in [28, 24, 41, 40, 54] {
            assert!(!hdr_float(f), "{f}");
        }
    }

    #[test]
    fn vk_cpu_alias_hdr_zero_clear_follows_the_card_unless_told() {
        for small in [true, false] {
            assert_eq!(hdr_zero_clear_for(None, small), small);
            assert_eq!(hdr_zero_clear_for(Some("junk"), small), small);
            assert!(hdr_zero_clear_for(Some("1"), small));
            assert!(!hdr_zero_clear_for(Some(" off "), small));
        }
    }

    #[test]
    fn vk_cpu_alias_exclude_hdr_values() {
        let p = |v: Option<&str>| parse_exclude_hdr(v).0;
        let bit = |d: u32| 1u8 << hdr_index(d).unwrap();
        // Unset: RGBA16F (run 1664) and R11G11B10F (runs 2363/2364).
        assert_eq!(p(None), bit(10) | bit(26));
        assert_eq!(p(None), HDR_DEFAULT);
        assert_eq!(unset_exclude_hdr(false), HDR_DEFAULT);
        assert_eq!(unset_exclude_hdr(true), 1 << 2);
        assert_eq!(HDR_FORMATS[2].0, 10);
        assert_eq!(p(Some("1")), HDR_ALL);
        assert_eq!(p(Some("10")), bit(10));
        assert_eq!(p(Some("10,26")), HDR_DEFAULT);
        assert_eq!(p(Some("0")), 0);
        assert_eq!(p(Some("26")), bit(26));
        assert_eq!(p(Some("r11g11b10")), bit(26));
        assert_eq!(p(Some("R11G11B10")), bit(26));
        assert_eq!(p(Some("26,10")), bit(26) | bit(10));
        assert_eq!(p(Some(" 26 , rgba16f ")), bit(26) | bit(10));
        // Unknown tokens are reported; nothing known excludes all.
        let (m, bad) = parse_exclude_hdr(Some("26,28"));
        assert_eq!((m, bad), (bit(26), vec!["28".to_string()]));
        assert_eq!(p(Some("bogus")), HDR_ALL);
    }

    #[test]
    fn vk_cpu_alias_no_dcc_reads_as_unknown_before_the_first_pooled_image() {
        assert_eq!(alias_no_dcc_text(None), "unknown");
        assert_eq!(alias_no_dcc_text(Some(true)), "true");
        assert_eq!(alias_no_dcc_text(Some(false)), "false");
    }

    #[test]
    fn vk_cpu_inlist_change_gen_bumps_only_on_valid_mutation() {
        let mut list: InList<u32> = InList::default();
        let mut ov0 = Bits::default();
        ov0.set(1);
        let mut ov1 = Bits::default();
        ov1.set(0);
        let g0 = list.change_gen();
        // First use of slot 0 bumps change_gen.
        assert!(!list.used_with(0, &ov0, || 10));
        let g1 = list.change_gen();
        assert_ne!(g1, g0);
        // Repeated use of slot 0 while valid does NOT bump change_gen.
        assert!(!list.used_with(0, &ov0, || 10));
        assert_eq!(list.change_gen(), g1);
        // Overlapping slot 1 takes over -> bumps change_gen and invalidates slot 0.
        assert!(list.used_with(1, &ov1, || 20));
        let g2 = list.change_gen();
        assert_ne!(g2, g1);
        // Slot 0 now detects handover and bumps change_gen again.
        assert!(list.used_with(0, &ov0, || 10));
        assert_ne!(list.change_gen(), g2);
    }
}
