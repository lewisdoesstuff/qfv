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

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use ash::vk;

/// Takeover discards on (`VICTORY_VK_ALIAS_TAKEOVER`, on; `=0` off).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ALIAS_TAKEOVER").map_or(true, |v| v != "0"))
}

/// A pooled image's place on the pool: its id (unique for good), its tiles,
/// the aspects a discard names, and whether it has not claimed yet.
pub(crate) struct Alias {
    pub(crate) id: u64,
    pub(crate) tiles: Arc<[u32]>,
    pub(crate) aspect: vk::ImageAspectFlags,
    unclaimed: AtomicBool,
}

impl Alias {
    pub(crate) fn new(id: u64, tiles: Arc<[u32]>, aspect: vk::ImageAspectFlags) -> Alias {
        Alias {
            id,
            tiles,
            aspect,
            unclaimed: AtomicBool::new(true),
        }
    }

    /// Whether this is its first claim (and from here on it is not).
    fn first_claim(&self) -> bool {
        self.unclaimed.load(Relaxed) && self.unclaimed.swap(false, Relaxed)
    }
}

/// A multiplicative hash for the small dense numbers kept here (pool tiles,
/// image ids): a recording notes every tile of each pooled image it uses
/// (a 4K target is ~1,000), so SipHash would be most of the cost.
#[derive(Default, Clone, Copy)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

/// One image's first use in a recording.
pub(crate) struct Use<T> {
    pub(crate) item: T,
    id: u64,
    tiles: Arc<[u32]>,
    /// That first use took tiles over from another image of the recording
    /// (discarded inline then; no claim at submission).
    handed: bool,
}

/// A recording's uses of pooled images (D3D12's `InList`): which image last
/// used each tile, a count of handovers (an image's tiles are looked at
/// again only after one), the count each image was last looked at under,
/// and the images in the order of their first use.
pub(crate) struct InList<T> {
    handovers: u64,
    tiles: Map<u32, u64>,
    seen: Map<u64, u64>,
    order: Vec<Use<T>>,
}

impl<T> Default for InList<T> {
    fn default() -> Self {
        InList {
            handovers: 0,
            tiles: Map::default(),
            seen: Map::default(),
            order: Vec::new(),
        }
    }
}

impl<T> InList<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// A use of the image `id` on `tiles` recorded now: whether it takes
    /// tiles over from another image the recording used since this one's
    /// last use (then the caller records the discard ahead of the use).
    /// `item` is kept with the first use (what the submission-time claim
    /// discards).
    pub(crate) fn used(&mut self, id: u64, tiles: &Arc<[u32]>, item: impl FnOnce() -> T) -> bool {
        let first = match self.seen.get(&id) {
            Some(&at) if at == self.handovers => return false,
            Some(_) => false,
            None => true,
        };
        let mut from = false;
        for &t in tiles.iter() {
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
            self.order.push(Use {
                item: item(),
                id,
                tiles: tiles.clone(),
                handed: from,
            });
        }
        from
    }

    /// The uses in first-use order (for holding their images).
    pub(crate) fn items(&self) -> impl Iterator<Item = &T> {
        self.order.iter().map(|u| &u.item)
    }
}

/// The owner of each pool tile: the id of the image that last claimed or
/// last used it in a submitted list (0: none yet).
#[derive(Default)]
pub(crate) struct Owners {
    owner: Vec<u64>,
}

impl Owners {
    fn slot(&mut self, t: u32) -> &mut u64 {
        let t = t as usize;
        if t >= self.owner.len() {
            self.owner.resize((t + 1).next_power_of_two().max(1024), 0);
        }
        &mut self.owner[t]
    }

    /// At submission: the tiles of `id` are its own from here. Whether any
    /// was another image's since `id` last claimed them, or `first` (its
    /// first claim ever): then it needs the discard.
    pub(crate) fn claim(&mut self, id: u64, tiles: &[u32], first: bool) -> bool {
        let mut other = false;
        for &t in tiles {
            let o = self.slot(t);
            if *o != id {
                other |= *o != 0;
                *o = id;
            }
        }
        other || first
    }

    /// A submitted list's claims, in order (the uses that were not
    /// handovers inside it), then each tile it used is its last user's.
    /// Returns the items to discard ahead of the list. `first` says (and
    /// clears) whether an item has never claimed.
    pub(crate) fn submit<'a, T>(
        &mut self,
        list: &'a InList<T>,
        mut first: impl FnMut(&T) -> bool,
    ) -> Vec<&'a T> {
        let mut out = Vec::new();
        for u in list.order.iter().filter(|u| !u.handed) {
            // (`first` is asked of every claim, so it is cleared by the first.)
            let f = first(&u.item);
            if self.claim(u.id, &u.tiles, f) {
                out.push(&u.item);
            }
        }
        for (&t, &id) in &list.tiles {
            *self.slot(t) = id;
        }
        out
    }
}

/// The owners, one for every queue (claims follow submission order).
static OWNERS: Mutex<Option<Owners>> = Mutex::new(None);

/// [`Owners::submit`] on the shared owners.
pub(crate) fn submit<'a, T>(list: &'a InList<T>, first: impl FnMut(&T) -> bool) -> Vec<&'a T> {
    let mut g = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Owners::default).submit(list, first)
}

/// [`Alias::first_claim`], for `submit`'s callers.
pub(crate) fn first_claim(a: &Alias) -> bool {
    a.first_claim()
}

/// Since the last line: handovers inside recordings (discarded inline),
/// images discarded ahead of their list, recordings of ours made for
/// them, first claims among those.
pub(crate) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const IN_LIST: usize = 0;
pub(crate) const AHEAD: usize = 1;
pub(crate) const PRELUDES: usize = 2;
pub(crate) const FIRST: usize = 3;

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
    let [a, b, c, d] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    tracing::info!(
        "vk alias takeovers (VICTORY_VK_ALIAS_TAKEOVER) per second: {:.1} handovers inside lists (discarded there), {:.1} images discarded ahead of their list ({:.1} of them first claims) in {:.1} recordings of ours",
        a as f64 / secs,
        b as f64 / secs,
        d as f64 / secs,
        c as f64 / secs,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiles(t: &[u32]) -> Arc<[u32]> {
        t.into()
    }

    #[test]
    fn vk_cpu_alias_a_takeover_discards_the_taker_once_and_a_rewrite_does_not() {
        let mut owners = Owners::default();
        let a = tiles(&[0, 1, 2, 3]);
        let b = tiles(&[2, 3, 4]);
        let mut firsts: std::collections::HashSet<u64> = Default::default();
        let mut first = |id: &u64| firsts.insert(*id);

        // List 1 writes A: its first claim ever, discarded.
        let mut l1 = InList::<u64>::default();
        assert!(!l1.used(1, &a, || 1));
        assert_eq!(owners.submit(&l1, &mut first), vec![&1]);
        // List 2 writes A again: its own tiles, nothing.
        let mut l2 = InList::<u64>::default();
        assert!(!l2.used(1, &a, || 1));
        assert!(owners.submit(&l2, &mut first).is_empty());
        // Executed again: still nothing.
        assert!(owners.submit(&l2, &mut first).is_empty());
        // List 3: B takes tiles 2 and 3 (and its first claim).
        let mut l3 = InList::<u64>::default();
        assert!(!l3.used(2, &b, || 2));
        assert_eq!(owners.submit(&l3, &mut first), vec![&2]);
        // List 4: B again, its own: nothing.
        assert!(owners.submit(&l3, &mut first).is_empty());
        // List 5: A takes 2 and 3 back: discarded, not a first claim.
        assert_eq!(owners.submit(&l2, &mut first), vec![&1]);
        // List 6: B on tile 4 only would be its own, but 2 and 3 went to A.
        assert_eq!(owners.submit(&l3, &mut first), vec![&2]);
    }

    #[test]
    fn vk_cpu_alias_a_handover_inside_a_list_is_found_there_and_not_claimed_again() {
        let mut owners = Owners::default();
        let a = tiles(&[0, 1]);
        let b = tiles(&[1, 2]);
        let c = tiles(&[7]);
        let mut first = |_: &u64| false;
        // Prime: A owns 0 and 1, B owns 2.
        let mut p = InList::<u64>::default();
        p.used(1, &a, || 1);
        owners.submit(&p, &mut first);

        let mut l = InList::<u64>::default();
        assert!(
            !l.used(1, &a, || 1),
            "A's first use: no other image in the list yet"
        );
        assert!(
            !l.used(1, &a, || 1),
            "A again, nothing since: not looked at again"
        );
        assert!(l.used(2, &b, || 2), "B takes tile 1 from A inside the list");
        assert!(!l.used(2, &b, || 2), "B again: its own now");
        assert!(l.used(1, &a, || 1), "A takes tile 1 back: a handover again");
        assert!(!l.used(3, &c, || 3), "C shares nothing");
        // At submission: A claims (its own tiles: nothing), B was handed over
        // inside the list (no claim), C's tile was nobody's (not a first claim
        // here): nothing ahead of the list.
        assert!(owners.submit(&l, &mut first).is_empty());
        // After it, tile 1 is A's (its last user), tile 2 B's: a list that
        // uses B alone discards it (tile 1 is A's).
        let mut l2 = InList::<u64>::default();
        l2.used(2, &b, || 2);
        assert_eq!(owners.submit(&l2, &mut first), vec![&2]);
    }

    #[test]
    fn vk_cpu_alias_owners_grow_past_the_first_tiles() {
        let mut owners = Owners::default();
        assert!(!owners.claim(5, &[100_000], false));
        assert!(owners.claim(6, &[100_000], false));
        assert!(!owners.claim(6, &[100_000], false));
    }
}
