//! The kept images of released handles, in the order they are trimmed.

use super::*;

pub(super) struct Stored {
    pub(super) image: Arc<TexImage>,
    pub(super) key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since`.
    pub(super) users: u32,
    since: u64,
    pub(super) bytes: u64,
    /// Times this name came back: found while kept, or entered again after
    /// the trim dropped it ([`KeptOrder`]).
    pub(super) back: u32,
    /// Kept in the protected segment (set at each release).
    pub(super) hot: bool,
}

/// `VICTORY_VK_KEPT_SMART` (default on; `0`: one least-recently-kept order,
/// as before): the kept side in two segments ([`KeptOrder`]).
fn kept_smart_on() -> bool {
    crate::toggled!("VICTORY_VK_KEPT_SMART", on)
}

/// Names the trim dropped that [`KeptOrder`] remembers, to know one that is
/// read again.
pub(super) const KEPT_GHOSTS: usize = 65536;
/// The protected segment's share of the cap, in 1/4: over it, the trim takes
/// from the protected segment too, so it cannot fill with names that stopped
/// coming back.
const KEPT_HOT_QUARTERS: u64 = 3;

/// Names that came back after a drop (read from the disk again), in all.
pub(super) static KEPT_BACK: AtomicU64 = AtomicU64::new(0);

/// The order the kept side is trimmed in.
///
/// One least-recently-kept order (before 12-19) drops a texture the title
/// asks for every lap as soon as one it will never ask for again: a 4K city
/// drive read 11 GB in two laps with the kept side at its cap and 132,000
/// drops. Two segments instead: a name that has come back at least once
/// (found while kept, or entered again after a drop, which cost a disk read)
/// is kept in the *protected* segment, the rest in the *plain* one. The
/// trim takes the oldest of the plain segment first, and of the protected
/// one only when the plain one is empty or the protected one is over
/// [`KEPT_HOT_QUARTERS`]/4 of the cap. Dropped names are remembered
/// ([`KEPT_GHOSTS`] of them, oldest forgotten first) with their count.
#[derive(Default)]
pub(super) struct KeptOrder {
    pub(super) plain: BTreeMap<u64, (Name, u64)>,
    pub(super) hot: BTreeMap<u64, (Name, u64)>,
    pub(super) hot_bytes: u64,
    pub(super) ghosts: HashMap<Name, u32>,
    pub(super) ghost_fifo: VecDeque<Name>,
}

impl KeptOrder {
    pub(super) fn len(&self) -> usize {
        self.plain.len() + self.hot.len()
    }

    /// `name` is kept from `tick`, in the protected segment when `hot`.
    pub(super) fn insert(&mut self, tick: u64, name: Name, bytes: u64, hot: bool) {
        if hot {
            self.hot.insert(tick, (name, bytes));
            self.hot_bytes += bytes;
        } else {
            self.plain.insert(tick, (name, bytes));
        }
    }

    /// The entry kept at `tick` is in use again.
    pub(super) fn remove(&mut self, tick: u64, hot: bool) {
        if hot {
            if let Some((_, bytes)) = self.hot.remove(&tick) {
                self.hot_bytes -= bytes;
            }
        } else {
            self.plain.remove(&tick);
        }
    }

    /// The next name to drop under `cap`: taken out of its segment.
    pub(super) fn pop(&mut self, cap: u64) -> Option<Name> {
        let hot_over = self.hot_bytes > cap / 4 * KEPT_HOT_QUARTERS;
        if (self.plain.is_empty() || hot_over)
            && let Some((_, (name, bytes))) = self.hot.pop_first()
        {
            self.hot_bytes -= bytes;
            return Some(name);
        }
        self.plain.pop_first().map(|(_, (name, _))| name)
    }

    /// `name` was dropped having come back `back` times.
    pub(super) fn dropped(&mut self, name: Name, back: u32) {
        if self.ghosts.insert(name, back).is_none() {
            self.ghost_fifo.push_back(name);
        }
        while self.ghost_fifo.len() > KEPT_GHOSTS {
            if let Some(old) = self.ghost_fifo.pop_front() {
                self.ghosts.remove(&old);
            }
        }
    }

    /// `name` enters: how often it has come back, this time included when
    /// it was dropped before.
    pub(super) fn entered(&mut self, name: Name) -> u32 {
        // Its fifo entry stays and forgets a later drop of the name early:
        // harmless, the name is then plain once.
        self.ghosts
            .remove(&name)
            .map_or(0, |back| back.saturating_add(1))
    }
}

#[derive(Default)]
pub(super) struct Store {
    pub(super) by_name: HashMap<Name, Stored>,
    /// The kept side, in its trim order.
    pub(super) kept: KeptOrder,
    pub(super) tick: u64,
    pub(super) kept_bytes: u64,
    /// Images the trim let go, dropped after the records' lock
    /// ([`with_mips`]): a last reference retires its image.
    pub(super) dropped: Vec<Arc<TexImage>>,
}

impl Store {
    /// The image of `name` for a change of description `key`, now one of its
    /// users.
    pub(super) fn find(
        &mut self,
        name: Name,
        key: &[u32; 14],
        texinfo: usize,
    ) -> Option<Arc<TexImage>> {
        let s = self.by_name.get_mut(&name)?;
        if s.key != *key {
            premise(Premise::OtherDesc, || {
                format!(
                    "texinfo {texinfo:#x}'s name {name:?} found with another description: not taken"
                )
            });
            return None;
        }
        if s.users == 0 {
            self.kept.remove(s.since, s.hot);
            self.kept_bytes -= s.bytes;
            s.back = s.back.saturating_add(1);
        }
        s.users += 1;
        Some(s.image.clone())
    }

    /// `image` enters under `name` with one user; false when the name has
    /// an image already.
    pub(super) fn enter(
        &mut self,
        name: Name,
        key: [u32; 14],
        image: &Arc<TexImage>,
        bytes: u64,
    ) -> bool {
        if self.by_name.contains_key(&name) {
            return false;
        }
        let back = self.kept.entered(name);
        if back > 0 {
            KEPT_BACK.fetch_add(1, Relaxed);
        }
        self.by_name.insert(
            name,
            Stored {
                image: image.clone(),
                key,
                users: 1,
                since: 0,
                bytes,
                back,
                hot: false,
            },
        );
        true
    }

    /// A user of `name`'s image lets it go: with none left it is kept, and
    /// the kept side trimmed to its cap.
    pub(super) fn release(&mut self, name: Name, image: &Arc<TexImage>) {
        let Some(s) = self.by_name.get_mut(&name) else {
            return;
        };
        if !Arc::ptr_eq(&s.image, image) || s.users == 0 {
            return;
        }
        s.users -= 1;
        if s.users > 0 {
            return;
        }
        self.tick += 1;
        s.since = self.tick;
        s.hot = s.back > 0 && kept_smart_on();
        self.kept.insert(self.tick, name, s.bytes, s.hot);
        self.kept_bytes += s.bytes;
        self.trim(effective_kept_cap());
    }

    pub(super) fn trim(&mut self, cap: u64) {
        while self.kept_bytes > cap {
            let Some(name) = self.kept.pop(cap) else {
                break;
            };
            if let Some(s) = self.by_name.remove(&name) {
                self.kept_bytes -= s.bytes;
                KEPT_DROPPED.fetch_add(1, Relaxed);
                self.kept.dropped(name, s.back);
                self.dropped.push(s.image);
            }
        }
    }
}
