//! The host's side of the record map (`victory_shader::emit::record_map`,
//! R2 option (d), cpath/R2-OPTION-D.md): keys (`i`, `g`, a view record's
//! dwords 1-2) to the entries made for them, in the upload memory the card
//! reads (`t<SLOT_RECORD_MAP>`), written so that a list in flight never
//! reads a wrong entry:
//!
//! - **insert:** the bucket's entry, then its `i`, then its `g` (the key
//!   last), each store fenced before the next (upload memory is
//!   write-combined: stores leave in any order without a fence);
//! - **remove:** `g` becomes the tomb, one dword. The caller removes an
//!   entry only once its grave is done (no submission that may read it is
//!   still running) and before the entry is made for another record;
//! - **re-use:** a tomb takes a new key only if it was made before every
//!   submission in flight began (`finished >= ` the submissions started
//!   when it was made), so no reader that saw the old key is still reading;
//! - **probe bound:** a key is in its group's [`RECORD_MAP_WAYS`] buckets
//!   or not at all. An insert that finds none free is refused and counted;
//!   the caller keeps the tables naming that record on dynamic slots.
//!
//! No compaction: tombs are re-used in place under the rule above, so the
//! map never needs a safe point to be rebuilt.
//!
//! D0: the map and its tests; D1 (`VICTORY_RECORD_VIEWS`) puts it to use.
#![cfg_attr(not(test), allow(dead_code))]

use victory_shader::emit::{RECORD_MAP_TOMB, RECORD_MAP_WAYS, record_map_group_in};

/// Since the last line: keys inserted, removed, refused (their group was
/// full), and inserts that took a tomb.
pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Dwords of a bucket.
const BUCKET_WORDS: usize = 4;

pub(crate) struct RecordMap {
    /// The mapping: groups x ways x 4 dwords, 64-byte aligned.
    words: usize,
    log2: u32,
    /// Per entry, its bucket + 1 (0: not in the map).
    at: Vec<u32>,
    /// Tombs, with the submissions started when each was made.
    tombs: std::collections::HashMap<u32, u64>,
}

// SAFETY: the mapping is upload memory that lives as long as the map; only
// the owner (under the entries' lock) writes it.
unsafe impl Send for RecordMap {}

/// One store fence: write-combined stores before it leave before those
/// after it.
#[inline]
fn fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a plain fence.
    unsafe {
        core::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

impl RecordMap {
    /// A map of `2^log2` groups over `words` (that many groups x ways x 16
    /// bytes of writable memory, 64-byte aligned, living as long as the
    /// map), for entries below `entries`. The memory is cleared.
    ///
    /// # Safety
    /// As above.
    pub(crate) unsafe fn new(words: *mut u32, log2: u32, entries: u32) -> RecordMap {
        let n = (1usize << log2) * RECORD_MAP_WAYS as usize * BUCKET_WORDS;
        // SAFETY: the caller's memory, `n` dwords.
        unsafe { std::ptr::write_bytes(words, 0, n) };
        RecordMap {
            words: words as usize,
            log2,
            at: vec![0; entries as usize],
            tombs: Default::default(),
        }
    }

    fn word(&self, bucket: u32, w: usize) -> *mut u32 {
        (self.words as *mut u32)
            .wrapping_add(victory_shader::emit::record_map_word(bucket, w as u32) as usize)
    }

    fn read(&self, bucket: u32, w: usize) -> u32 {
        // SAFETY: inside the mapping (`bucket` is of a group of the map).
        unsafe { self.word(bucket, w).read_volatile() }
    }

    fn write(&self, bucket: u32, w: usize, v: u32) {
        // SAFETY: as in `read`; only the owner writes.
        unsafe { self.word(bucket, w).write_volatile(v) }
    }

    /// The buckets of key (`i`, `g`)'s group.
    fn group(&self, i: u32, g: u32) -> std::ops::Range<u32> {
        let first = record_map_group_in(i, g, self.log2) * RECORD_MAP_WAYS;
        first..first + RECORD_MAP_WAYS
    }

    /// Key (`i`, `g`) names `entry` from now on, for submissions begun
    /// after this. False (counted) if the key's group has no bucket free:
    /// the caller keeps the record's tables on dynamic slots. `finished`:
    /// the submissions finished now (`crate::host::finished`).
    pub(crate) fn insert(&mut self, i: u32, g: u32, entry: u32, finished: u64) -> bool {
        debug_assert!(g != 0 && g != RECORD_MAP_TOMB);
        let Some(&at) = self.at.get(entry as usize) else {
            return false;
        };
        if at != 0 {
            let b = at - 1;
            if self.read(b, 0) == i && self.read(b, 1) == g {
                return true;
            }
            // The entry took another record without being let go of: its
            // old key goes first (a caller's mistake, made safe).
            self.remove(entry, u64::MAX);
        }
        let free = self.group(i, g).find(|&b| match self.read(b, 1) {
            0 => true,
            RECORD_MAP_TOMB => self.tombs.get(&b).is_none_or(|&made| finished >= made),
            _ => false,
        });
        let Some(b) = free else {
            COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        };
        if self.tombs.remove(&b).is_some() {
            COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.write(b, 2, entry);
        fence();
        self.write(b, 0, i);
        fence();
        self.write(b, 1, g);
        fence();
        self.at[entry as usize] = b + 1;
        COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// `entry`'s key names nothing from now on. Only once no submission
    /// that may read the entry is running (its grave is done). `started`:
    /// the submissions started now (`crate::host::started`); the tomb is
    /// re-used once they have all finished.
    pub(crate) fn remove(&mut self, entry: u32, started: u64) {
        let Some(at) = self.at.get_mut(entry as usize).filter(|a| **a != 0) else {
            return;
        };
        let b = *at - 1;
        *at = 0;
        self.write(b, 1, RECORD_MAP_TOMB);
        fence();
        self.tombs.insert(b, started);
        COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The entry key (`i`, `g`) names, read as the card reads it.
    pub(crate) fn find(&self, i: u32, g: u32) -> Option<u32> {
        self.group(i, g)
            .find(|&b| self.read(b, 0) == i && self.read(b, 1) == g)
            .map(|b| self.read(b, 2))
    }

    /// Whether `entry` is in the map.
    pub(crate) fn has(&self, entry: u32) -> bool {
        self.at.get(entry as usize).is_some_and(|&a| a != 0)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Memory for a map of `2^log2` groups, 64-byte aligned (leaked).
    pub(crate) fn memory(log2: u32) -> *mut u32 {
        let n = (1usize << log2) * RECORD_MAP_WAYS as usize * BUCKET_WORDS;
        let layout = std::alloc::Layout::from_size_align(n * 4, 64).unwrap();
        // SAFETY: a non-zero layout.
        unsafe { std::alloc::alloc_zeroed(layout).cast() }
    }

    /// `count` keys of one group of a map of `2^log2` groups.
    pub(crate) fn same_group(log2: u32, count: usize) -> Vec<(u32, u32)> {
        let target = record_map_group_in(1, 1, log2);
        (1..)
            .map(|i| (i, 1))
            .filter(|&(i, g)| record_map_group_in(i, g, log2) == target)
            .take(count)
            .collect()
    }

    #[test]
    fn a_key_names_its_entry_until_removed() {
        // SAFETY: memory of our own for 2^4 groups.
        let mut map = unsafe { RecordMap::new(memory(4), 4, 64) };
        assert!(map.insert(7, 3, 21, 0));
        assert_eq!(map.find(7, 3), Some(21));
        assert_eq!(map.find(7, 4), None);
        // The same key again: as it was.
        assert!(map.insert(7, 3, 21, 0));
        map.remove(21, 5);
        assert_eq!(map.find(7, 3), None);
        assert!(!map.has(21));
    }

    /// Two entries for one key (an entry in its grave while the record came
    /// back and was given another): either is right; removing one leaves
    /// the other found.
    #[test]
    fn a_key_with_two_entries_keeps_the_one_left() {
        // SAFETY: as above.
        let mut map = unsafe { RecordMap::new(memory(4), 4, 64) };
        assert!(map.insert(9, 2, 30, 0));
        assert!(map.insert(9, 2, 31, 0));
        map.remove(30, 1);
        assert_eq!(map.find(9, 2), Some(31));
    }

    /// A fifth key of a full group is refused and counted; it fits once a
    /// tomb in its group may be re-used, and not before.
    #[test]
    fn a_full_group_refuses_and_a_tomb_waits_for_the_submissions_in_flight() {
        let keys = same_group(6, 5);
        // SAFETY: as above.
        let mut map = unsafe { RecordMap::new(memory(6), 6, 64) };
        for (n, &(i, g)) in keys[..4].iter().enumerate() {
            assert!(map.insert(i, g, 10 + n as u32, 0));
        }
        let refused = COUNTS[2].load(std::sync::atomic::Ordering::Relaxed);
        let (i5, g5) = keys[4];
        assert!(!map.insert(i5, g5, 20, 0));
        assert!(COUNTS[2].load(std::sync::atomic::Ordering::Relaxed) > refused);
        // Let go of with submissions up to 12 begun: a list of submission
        // 12 may have seen the old key while 11 have finished.
        map.remove(11, 12);
        assert!(!map.insert(i5, g5, 20, 11));
        assert_eq!(map.find(keys[1].0, keys[1].1), None);
        assert!(map.insert(i5, g5, 20, 12));
        assert_eq!(map.find(i5, g5), Some(20));
        for (n, &(i, g)) in keys[..4].iter().enumerate() {
            if n != 1 {
                assert_eq!(map.find(i, g), Some(10 + n as u32));
            }
        }
    }

    /// A reader running "submissions" while a writer inserts and removes
    /// under the rules never finds a key with another key's entry, and
    /// always finds the keys never removed.
    #[test]
    fn a_reader_beside_inserts_and_removes_reads_no_wrong_entry() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
        const LOG2: u32 = 6;
        let entry_of = |k: u32| k + 1;
        let key_of = |k: u32| (k * 2 + 1, 1 + k % 3);
        let words = memory(LOG2) as usize;
        // SAFETY: memory of our own, leaked.
        let mut map = unsafe { RecordMap::new(words as *mut u32, LOG2, 512) };
        // Stable keys: inserted once, never removed.
        let mut stable = Vec::new();
        for k in 0..64 {
            let (i, g) = key_of(k);
            if map.insert(i, g, entry_of(k), 0) {
                stable.push(k);
            }
        }
        let started: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let finished: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let reader = std::thread::spawn(move || {
            let read = |b: usize, w: usize| {
                let at = victory_shader::emit::record_map_word(b as u32, w as u32) as usize;
                // SAFETY: inside the leaked mapping.
                unsafe { (words as *const u32).add(at).read_volatile() }
            };
            let (mut wrong, mut lost, mut passes) = (0u64, 0u64, 0u64);
            while !stop.load(Relaxed) {
                let n = started.fetch_add(1, SeqCst) + 1;
                for k in 0..256u32 {
                    let (i, g) = key_of(k);
                    let first = record_map_group_in(i, g, LOG2) as usize * 4;
                    // The card's order: the bucket's words as one load; here
                    // g, i, then the entry (the reverse of the writer's).
                    let found = (first..first + 4).find_map(|b| {
                        let bg = read(b, 1);
                        std::sync::atomic::fence(Acquire);
                        let bi = read(b, 0);
                        std::sync::atomic::fence(Acquire);
                        (bi == i && bg == g).then(|| read(b, 2))
                    });
                    match found {
                        Some(e) if e != entry_of(k) => wrong += 1,
                        None if k < 64 && stable.contains(&k) => lost += 1,
                        _ => {}
                    }
                }
                finished.store(n, SeqCst);
                passes += 1;
            }
            (wrong, lost, passes)
        });
        let mut rng = 0x1234_5678u32;
        let mut inside = vec![false; 256];
        let until = std::time::Instant::now() + std::time::Duration::from_millis(300);
        while std::time::Instant::now() < until {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let k = 64 + rng % 192;
            let (i, g) = key_of(k);
            if inside[k as usize] {
                // Its grave: done once a pass begun after has finished.
                let s = started.load(SeqCst);
                while finished.load(SeqCst) < s + 1 && !reader.is_finished() {
                    std::hint::spin_loop();
                }
                map.remove(entry_of(k), started.load(SeqCst));
                inside[k as usize] = false;
            } else {
                inside[k as usize] = map.insert(i, g, entry_of(k), finished.load(SeqCst));
            }
        }
        stop.store(true, Relaxed);
        let (wrong, lost, passes) = reader.join().unwrap();
        assert!(passes > 10, "{passes}");
        assert_eq!((wrong, lost), (0, 0));
    }
}
