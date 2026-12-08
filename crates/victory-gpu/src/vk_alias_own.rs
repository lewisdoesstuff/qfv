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

/// Takeover discards on (`VICTORY_VK_ALIAS_TAKEOVER`, on; `=0` off).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_TAKEOVER").map_or(true, |v| v != "0"))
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

/// A pooled image's place on the pool: its id (unique for good), its tiles,
/// its slot in [`Reg`] (while it lives), the aspects a discard names, and
/// whether it has not been discarded ahead of a list yet (counted).
pub(crate) struct Alias {
    #[allow(dead_code)] // kept for debugging dumps
    pub(crate) id: u64,
    #[allow(dead_code)] // kept for debugging dumps
    pub(crate) tiles: std::sync::Arc<[u32]>,
    pub(crate) slot: u32,
    pub(crate) aspect: vk::ImageAspectFlags,
    unclaimed: AtomicBool,
}

impl Alias {
    pub(crate) fn new(
        id: u64,
        tiles: std::sync::Arc<[u32]>,
        aspect: vk::ImageAspectFlags,
    ) -> Alias {
        let slot = REG
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .add(tiles.clone());
        // A slot used before starts owning nothing.
        owners().valid.clear(slot);
        Alias {
            id,
            tiles,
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

/// One image's first use in a recording.
pub(crate) struct Use<T> {
    pub(crate) item: T,
    slot: u32,
    /// That first use took tiles over from another image of the recording
    /// (discarded inline then; no claim at submission).
    handed: bool,
}

/// A recording's uses of pooled images (D3D12's `InList`): the images it
/// used, those that still own all their tiles within it (no image sharing
/// one used since their own last use), and the images in the order of
/// their first use.
pub(crate) struct InList<T> {
    used: Bits,
    valid: Bits,
    order: Vec<Use<T>>,
}

impl<T> Default for InList<T> {
    fn default() -> Self {
        InList {
            used: Bits::default(),
            valid: Bits::default(),
            order: Vec::new(),
        }
    }
}

impl<T> InList<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// A use of the image in `slot` recorded now: whether it takes tiles
    /// over from another image the recording used since this one's last
    /// use (then the caller records the discard ahead of the use). `item`
    /// is kept with the first use (what the submission-time claim
    /// discards).
    pub(crate) fn used(&mut self, slot: u32, item: impl FnOnce() -> T) -> bool {
        if self.valid.get(slot) {
            return false;
        }
        let r = reg();
        self.used_with(slot, r.overlap(slot), item)
    }

    /// [`InList::used`] with the image's overlap set given.
    pub(crate) fn used_with(
        &mut self,
        slot: u32,
        overlap: &Bits,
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
        if first {
            self.order.push(Use {
                item: item(),
                slot,
                handed: from,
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
    /// the list.
    pub(crate) fn submit<'a, T>(&mut self, list: &'a InList<T>, reg: &Reg) -> Vec<&'a T> {
        let out: Vec<&T> = list
            .order
            .iter()
            .filter(|u| !u.handed && !self.valid.get(u.slot))
            .map(|u| &u.item)
            .collect();
        for u in &list.order {
            self.valid.and_not(reg.overlap(u.slot));
        }
        self.valid.or(&list.valid);
        out
    }
}

/// The owners, one for every queue (claims follow submission order).
static OWNERS: Mutex<Owners> = Mutex::new(Owners {
    valid: Bits(Vec::new()),
});

fn owners() -> std::sync::MutexGuard<'static, Owners> {
    OWNERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Owners::submit`] on the shared owners.
pub(crate) fn submit<T>(list: &InList<T>) -> Vec<&T> {
    let r = reg();
    owners().submit(list, &r)
}

/// [`Alias::first_claim`], for `submit`'s callers (a count).
pub(crate) fn first_claim(a: &Alias) -> bool {
    a.first_claim()
}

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
/// after the write (a UAV barrier: not discarded).
pub(crate) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const IN_LIST: usize = 0;
pub(crate) const AHEAD: usize = 1;
pub(crate) const PRELUDES: usize = 2;
pub(crate) const FIRST: usize = 3;
pub(crate) const MOVED: usize = 4;
pub(crate) const BARRIER: usize = 5;
pub(crate) const LATE: usize = 6;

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
    let [a, b, c, d, e, f, g] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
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

    #[test]
    fn vk_cpu_alias_no_dcc_reads_as_unknown_before_the_first_pooled_image() {
        assert_eq!(alias_no_dcc_text(None), "unknown");
        assert_eq!(alias_no_dcc_text(Some(true)), "true");
        assert_eq!(alias_no_dcc_text(Some(false)), "false");
    }
}
