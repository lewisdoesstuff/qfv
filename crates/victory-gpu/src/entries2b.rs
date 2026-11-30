//! Stage 2b (gpu/stage2b-design.md): host heap entries by content. A view
//! the title makes is given one host descriptor index, found again by its
//! content (the resource's identity and the view's words), and written
//! into dword 3 of the record inside the create call. Copies of the record
//! carry the index; nothing is kept per title slot.
//!
//! This is the table's logic alone, with no D3D12 in it: the caller makes
//! and nulls the host descriptors through [`Slots`]. Rules (§3.4, §6a):
//! - **by content:** the same key returns the same index;
//! - **by resource:** the title releases a resource of the host's, and
//!   its entries retire;
//! - **by start:** a newer placed view at the same start, of another
//!   texture (another resource description), retires the views of the
//!   older one there; views of the same texture with other view words
//!   (another format or mip range) stand beside each other;
//! - **by freeing:** placed entries starting in memory the title frees
//!   retire. A remap does not retire: the view names the address, and
//!   what is mapped there is the contents' business (the known-write
//!   feed), as on the console;
//! - **retiring is a null first:** the slot is made a null view of its
//!   kind at once, and its index is free for reuse only after the fence of
//!   the submission current at retirement has passed, plus [`HOLD`]
//!   frames;
//! - **the first indices are null**, never given out: [`Entries::new`]'s
//!   `first` (the caller's nulls by dimension).
//!
//! Typed views of buffers are not entries (run 784: ring typed views are
//! 300-600 new a frame, never seen again): they are one view per (buffer,
//! format), outside this table.

use std::collections::{BTreeMap, HashMap, VecDeque};

/// Frames a retired index waits past its fence before reuse.
pub(crate) const HOLD: u64 = 4;

/// What an entry is made from: the identity of the memory or resource and
/// the hash of the view's words.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub(crate) enum Key {
    /// A view of placed memory: its start address, the hash of its
    /// resource description, and the hash of the view's words but the
    /// address.
    Placed(u64, u64, u64),
    /// A view of a resource the host made: the resource and the hash of
    /// the view's words.
    Resource(usize, u64),
}

/// The caller's side: makes the host descriptor at an index, or a null
/// one of the same kind.
pub(crate) trait Slots {
    fn make(&mut self, index: u32, key: &Key) -> bool;
    fn null(&mut self, index: u32, key: &Key);
}

#[derive(Default)]
pub(crate) struct Entries {
    by_key: HashMap<Key, u32>,
    /// Live entries by placed start: (key, index).
    by_start: BTreeMap<u64, Vec<(Key, u32)>>,
    /// Live entries by resource.
    by_resource: HashMap<usize, Vec<(Key, u32)>>,
    free: Vec<u32>,
    /// Retired indices: (fence, frame) after which they are free.
    held: VecDeque<(u64, u64, u32)>,
    /// Entries to retire at a frame ([`Entries::retire_later`]).
    later: VecDeque<(u64, Key)>,
    next: u32,
    cap: u32,
    /// The submission fence and frame current now ([`Entries::advance`]):
    /// what an index retired now waits for.
    fence: u64,
    frame: u64,
    /// Since the start: made, found again, retired, refused (full).
    pub(crate) counts: [u64; 4],
}

impl Entries {
    /// A table of indices `first..cap` (those below `first` are null).
    pub(crate) fn new(first: u32, cap: u32) -> Self {
        Self {
            next: first.max(1),
            cap,
            ..Default::default()
        }
    }

    /// The index for `key`, made if new (`slots.make`); `None` if the table
    /// is full or the descriptor could not be made (the record then keeps
    /// index 0, null, and the view goes the old way, counted).
    pub(crate) fn index(&mut self, key: Key, slots: &mut impl Slots) -> Option<u32> {
        if let Some(&i) = self.by_key.get(&key) {
            self.counts[1] += 1;
            return Some(i);
        }
        // A newer placed view at the same start, of another texture,
        // retires the older texture's views there.
        if let Key::Placed(start, texture, _) = key
            && let Some(there) = self.by_start.get_mut(&start)
        {
            let (old, same): (Vec<_>, Vec<_>) = there
                .drain(..)
                .partition(|(k, _)| !matches!(k, Key::Placed(_, t, _) if *t == texture));
            *there = same;
            for (k, i) in old {
                self.retire(k, i, slots);
            }
        }
        let index = match self.free.pop() {
            Some(i) => i,
            None if self.next < self.cap => {
                self.next += 1;
                self.next - 1
            }
            None => {
                self.counts[3] += 1;
                return None;
            }
        };
        if !slots.make(index, &key) {
            self.free.push(index);
            self.counts[3] += 1;
            return None;
        }
        self.by_key.insert(key, index);
        match key {
            Key::Placed(start, ..) => self.by_start.entry(start).or_default().push((key, index)),
            Key::Resource(r, _) => self.by_resource.entry(r).or_default().push((key, index)),
        }
        self.counts[0] += 1;
        Some(index)
    }

    /// The title released `resource`: its entries retire.
    pub(crate) fn released(&mut self, resource: usize, slots: &mut impl Slots) {
        for (k, i) in self.by_resource.remove(&resource).unwrap_or_default() {
            self.retire(k, i, slots);
        }
    }

    /// The title freed `[at, at + len)`: placed entries starting there
    /// retire.
    pub(crate) fn freed(&mut self, at: u64, len: u64, slots: &mut impl Slots) {
        let starts: Vec<u64> = self
            .by_start
            .range(at..at.saturating_add(len))
            .map(|(&s, _)| s)
            .collect();
        for s in starts {
            for (k, i) in self.by_start.remove(&s).unwrap_or_default() {
                self.retire(k, i, slots);
            }
        }
    }

    fn retire(&mut self, key: Key, index: u32, slots: &mut impl Slots) {
        self.by_key.remove(&key);
        slots.null(index, &key);
        self.held.push_back((self.fence, self.frame + HOLD, index));
        self.counts[2] += 1;
    }

    /// The submission fence current now, and the frame: retired indices
    /// become free once `done` (the completed fence) passed theirs and the
    /// frame is past their hold.
    pub(crate) fn advance(&mut self, fence: u64, done: u64, frame: u64) {
        self.fence = fence;
        self.frame = frame;
        while let Some(&(f, at, i)) = self.held.front() {
            if f > done || at > frame {
                break;
            }
            self.held.pop_front();
            self.free.push(i);
        }
    }

    /// `key` retires [`HOLD`] frames from now, if it is still live then
    /// ([`Entries::retire_due`]): a view the title replaced, whose copies in
    /// tables filled this frame may still be read.
    pub(crate) fn retire_later(&mut self, key: Key) {
        self.later.push_back((self.frame + HOLD, key));
    }

    /// Retires the entries [`Entries::retire_later`] named whose frame has
    /// come (after [`Entries::advance`]).
    pub(crate) fn retire_due(&mut self, slots: &mut impl Slots) -> usize {
        let mut n = 0;
        while let Some(&(at, key)) = self.later.front() {
            if at > self.frame {
                break;
            }
            self.later.pop_front();
            let Some(&index) = self.by_key.get(&key) else {
                continue;
            };
            let list = match key {
                Key::Placed(start, ..) => self.by_start.get_mut(&start),
                Key::Resource(r, _) => self.by_resource.get_mut(&r),
            };
            if let Some(list) = list {
                list.retain(|&(k, _)| k != key);
            }
            self.retire(key, index, slots);
            n += 1;
        }
        n
    }

    /// Whether anything waits in [`Entries::retire_later`].
    pub(crate) fn any_later(&self) -> bool {
        !self.later.is_empty()
    }

    /// The live entries of placed views starting at `start`.
    pub(crate) fn at_start(&self, start: u64) -> Vec<u32> {
        self.by_start
            .get(&start)
            .map(|there| there.iter().map(|&(_, i)| i).collect())
            .unwrap_or_default()
    }

    /// The live entries of views of `resource` (oldest first).
    pub(crate) fn at_resource(&self, resource: usize) -> Vec<u32> {
        self.by_resource
            .get(&resource)
            .map(|there| there.iter().map(|&(_, i)| i).collect())
            .unwrap_or_default()
    }

    /// The live entry of `key`, if any (nothing made).
    pub(crate) fn find(&self, key: &Key) -> Option<u32> {
        self.by_key.get(key).copied()
    }

    /// Live entries.
    pub(crate) fn live(&self) -> usize {
        self.by_key.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        made: Vec<u32>,
        nulled: Vec<u32>,
        refuse: bool,
    }
    impl Slots for Fake {
        fn make(&mut self, index: u32, _: &Key) -> bool {
            self.made.push(index);
            !self.refuse
        }
        fn null(&mut self, index: u32, _: &Key) {
            self.nulled.push(index);
        }
    }

    #[test]
    fn the_same_view_is_found_again_and_zero_is_never_given() {
        let mut e = Entries::new(1, 16);
        let mut s = Fake::default();
        let a = e.index(Key::Placed(0x1000, 7, 1), &mut s).unwrap();
        assert_ne!(a, 0);
        assert_eq!(e.index(Key::Placed(0x1000, 7, 1), &mut s), Some(a));
        assert_eq!(s.made, vec![a]);
        assert_eq!(e.counts[..2], [1, 1]);
    }

    #[test]
    fn a_new_texture_at_the_same_start_retires_the_old_null_first() {
        let mut e = Entries::new(1, 16);
        let mut s = Fake::default();
        let a = e.index(Key::Placed(0x1000, 7, 1), &mut s).unwrap();
        // Another view of the same texture (another format): both stand.
        let a2 = e.index(Key::Placed(0x1000, 7, 2), &mut s).unwrap();
        let b = e.index(Key::Placed(0x1000, 8, 1), &mut s).unwrap();
        assert!(a != b && a2 != b && a != a2);
        assert_eq!(s.nulled, vec![a, a2]);
        assert_eq!(e.live(), 1);
    }

    #[test]
    fn a_replaced_view_retires_after_the_hold_unless_already_gone() {
        let mut e = Entries::new(1, 16);
        let mut s = Fake::default();
        e.advance(1, 0, 10);
        let a = e.index(Key::Placed(0x1000, 7, 1), &mut s).unwrap();
        let b = e.index(Key::Placed(0x1000, 7, 2), &mut s).unwrap();
        e.retire_later(Key::Placed(0x1000, 7, 1));
        e.advance(1, 0, 10 + HOLD - 1);
        assert_eq!(e.retire_due(&mut s), 0);
        e.advance(1, 0, 10 + HOLD);
        assert_eq!(e.retire_due(&mut s), 1);
        assert_eq!(s.nulled, vec![a]);
        assert_eq!(e.at_start(0x1000), vec![b]);
        // Named again and released before its frame: nothing to do then.
        e.retire_later(Key::Placed(0x1000, 7, 2));
        e.freed(0x1000, 1, &mut s);
        e.advance(1, 0, 10 + 3 * HOLD);
        assert_eq!(e.retire_due(&mut s), 0);
    }

    #[test]
    fn the_first_indices_are_never_given() {
        let mut e = Entries::new(16, 18);
        let mut s = Fake::default();
        assert_eq!(e.index(Key::Resource(1, 0), &mut s), Some(16));
        assert_eq!(e.index(Key::Resource(2, 0), &mut s), Some(17));
        assert_eq!(e.index(Key::Resource(3, 0), &mut s), None);
    }

    #[test]
    fn a_retired_index_waits_for_its_fence_and_hold() {
        let mut e = Entries::new(1, 3); // indices 1 and 2
        let mut s = Fake::default();
        e.advance(10, 9, 100);
        let a = e.index(Key::Resource(1, 0), &mut s).unwrap();
        let _b = e.index(Key::Resource(2, 0), &mut s).unwrap();
        e.released(1, &mut s);
        assert_eq!(s.nulled, vec![a]);
        // Full: the retired index is held.
        assert_eq!(e.index(Key::Resource(3, 0), &mut s), None);
        e.advance(11, 10, 100 + HOLD - 1);
        assert_eq!(
            e.index(Key::Resource(3, 0), &mut s),
            None,
            "hold not passed"
        );
        e.advance(11, 10, 100 + HOLD);
        assert_eq!(e.index(Key::Resource(3, 0), &mut s), Some(a));
    }

    #[test]
    fn freeing_retires_placed_entries_that_start_in_it() {
        let mut e = Entries::new(1, 16);
        let mut s = Fake::default();
        e.index(Key::Placed(0x10000, 1, 1), &mut s);
        e.index(Key::Placed(0x30000, 1, 1), &mut s);
        e.freed(0x10000, 0x10000, &mut s);
        assert_eq!(e.live(), 1);
        assert_eq!(s.nulled.len(), 1);
    }

    #[test]
    fn a_descriptor_that_cannot_be_made_gives_no_index() {
        let mut e = Entries::new(1, 16);
        let mut s = Fake {
            refuse: true,
            ..Default::default()
        };
        assert_eq!(e.index(Key::Placed(0x1000, 1, 1), &mut s), None);
        assert_eq!(e.counts[3], 1);
        s.refuse = false;
        assert!(e.index(Key::Placed(0x1000, 1, 1), &mut s).is_some());
    }
}
