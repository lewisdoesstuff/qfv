//! V5 (true Architecture A, `VICTORY_VK_GPU_DESC_XLAT_V5`, on unless `=0`;
//! lap-flippable): the ring's texture views V4 left to the CPU made on the
//! card too. Two kinds, about half each (run 2512, the house: ~3,100 slots a
//! frame, ~8 ms of thread time in the CPU path and ~4 ms letting the images
//! go again when the card took the slots back):
//!
//! - **Unordered views** of the view dictionary: the image table's entry
//!   holds the storage view (of the depth twin where there is one), all else
//!   as V4's sampled views ([`super::pack`]).
//! - **Placed texture views** (this file): a record that names the view whole
//!   (its shape's number and its address: the frame graph's targets), no
//!   entry of the dictionary. The pre-filter copies every record into the
//!   staging run anyway: for such a record it puts there a dictionary record
//!   of an image table entry of ours, so the card's program needs nothing new.
//!
//! **The entries.** The top [`CAP`] indices of the dictionary and the image
//! table ([`OWN_BASE`]..) are ours (a dictionary entry of the title's there
//! stays the CPU's). A record's two words are its key; its set of [`WAYS`]
//! entries is a hash of them, read without a lock. An entry gets a new
//! generation each time a key takes it. What a record names never changes
//! (`resource::texture_at` keeps its answer for the run), but for a view
//! placed as `R9G9B9E5` (`resource::rgb9e5_alias`), which stays the CPU's.
//!
//! **Leaving.** An entry whose texture goes is killed as V4's are, and its key
//! let go of ([`unlink`]): the next record makes a new entry once the CPU path
//! has made the texture and its view again. A set with no free entry kills its
//! oldest one not met for [`AGE`] frames.

use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Release;

use super::*;

/// Our entries of the image table.
pub(in super::super) const CAP: usize = 1 << 16;
/// The first of them: the title's dictionary has the ones below.
pub(in super::super) const OWN_BASE: usize = DICT_CAP - CAP;
/// Entries a key can have.
const WAYS: usize = 8;
const SETS: usize = CAP / WAYS;
const _: () = assert!(SETS.is_power_of_two());
/// Frames without a record that names it before a key's entry may be taken by
/// another key (a ring table is read only by the frames in flight after it is
/// written: far fewer).
const AGE: u32 = 600;

/// One set's keys (a cache line; 0: free).
#[repr(align(64))]
struct Set([AtomicU64; WAYS]);

fn keys() -> &'static [Set] {
    static K: OnceLock<Box<[Set]>> = OnceLock::new();
    K.get_or_init(|| {
        (0..SETS)
            .map(|_| Set([const { AtomicU64::new(0) }; WAYS]))
            .collect()
    })
}

fn generations() -> &'static [AtomicU32] {
    static G: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
    G.get_or_init(|| (0..CAP).map(|_| AtomicU32::new(0)).collect())
}

/// A record's key (never 0: its kind bits are set).
#[inline]
fn key_of(words: [u32; 3]) -> u64 {
    u64::from(words[1]) | u64::from(words[2]) << 32
}

#[inline]
fn set_of(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SETS.trailing_zeros())) as usize
}

/// The entry and generation `key` has.
#[inline]
fn find(key: u64) -> Option<(u32, u32)> {
    let s = set_of(key);
    for (k, cell) in keys()[s].0.iter().enumerate() {
        if cell.load(Acquire) == key {
            let at = s * WAYS + k;
            let generation = generations()[at].load(Acquire);
            // Still the key's: the generation read is its.
            if cell.load(Acquire) == key {
                return Some(((OWN_BASE + at) as u32, generation));
            }
        }
    }
    None
}

/// The entry and generation record `words` has (VERIFY).
pub(in super::super) fn entry_of(words: [u32; 3]) -> Option<(u32, u32)> {
    find(key_of(words))
}

/// Entry `i`'s key lets go of it (under the book): the next record makes a
/// new one.
pub(super) fn unlink(i: u32) {
    if let Some(at) = (i as usize).checked_sub(OWN_BASE)
        && at < CAP
    {
        keys()[at / WAYS].0[at % WAYS].store(0, Release);
    }
}

/// A placed texture record's class: the card's under its entry's record, or
/// the CPU's (its texture or view not made yet, or not one the card shows).
#[inline]
pub(in super::super) fn classify(
    cx: Cx<'_>,
    w: &Writer<'_>,
    xg: &XlatGpu,
    x: &XCore,
    words: [u32; 3],
) -> Class {
    let key = key_of(words);
    let found = find(key);
    if let Some((i, generation)) = found {
        let st = x.dict_state[i as usize].load(Acquire);
        if st >> 8 == u64::from(generation) {
            if st & 3 == D_CARD {
                met(i, cx.frame);
                let use_ = &x.dict_use[i as usize * 2 + (generation & 1) as usize];
                let serial = w.serial();
                if use_.load(Relaxed) != serial {
                    use_.store(serial, Relaxed);
                }
                return Class::Placed { i, generation };
            }
            if !asked_again(st, i, cx.frame) {
                return Class::Tex;
            }
        }
    }
    make(cx, w, xg, x, words, key, found)
}

/// The record's entry made (its way, the image table entry of the CPU path's
/// view); [`Class::Tex`] while it cannot be.
#[cold]
fn make(
    cx: Cx<'_>,
    w: &Writer<'_>,
    xg: &XlatGpu,
    x: &XCore,
    words: [u32; 3],
    key: u64,
    found: Option<(u32, u32)>,
) -> Class {
    let Some(View::Placed(unordered, resource, _)) = crate::descriptor::view_of_words(words) else {
        return Class::Tex;
    };
    let Some((i, generation)) = found.or_else(|| take(cx, w, x, key)) else {
        return Class::Tex;
    };
    // The way the generation takes is rewritten only once the last batch that
    // named it is done.
    let use_ = &x.dict_use[i as usize * 2 + (generation & 1) as usize];
    let last = use_.load(Relaxed);
    if last != 0 && !w.done(last) {
        return Class::Tex;
    }
    let cell = &x.dict_state[i as usize];
    let packed = if !unordered && shares_exponent(&resource) {
        Pack::Sticky
    } else {
        pack(cx, w, x, i, generation, words, unordered)
    };
    let (why, state) = match packed {
        Pack::Card(e) => {
            xg.put_dict(i, generation, &e);
            (WC_IMG, D_CARD)
        }
        Pack::Sticky => (0, D_IMG),
        Pack::Retry => (W_AGAIN, D_IMG),
    };
    cell.store(dict_word(generation, why, state), Release);
    if state != D_CARD {
        return Class::Tex;
    }
    met(i, cx.frame);
    use_.store(w.serial(), Relaxed);
    Class::Placed { i, generation }
}

/// Whether a placed texture is `R9G9B9E5_SHAREDEXP`: its shader views may
/// name another texture's image, later another's (`resource::rgb9e5_alias`).
fn shares_exponent(resource: &[u32; 14]) -> bool {
    const RGB9E5: u32 = 67;
    victory_decode::format::pc_format(crate::vk_tex::mips::plain_of(resource).format) == RGB9E5
}

/// An entry for `key`, under the book: a free one of its set, else none now
/// (the set's oldest one goes if it was not met for [`AGE`] frames: the next
/// record finds it free once the batch that killed it is done).
fn take(cx: Cx<'_>, w: &Writer<'_>, x: &XCore, key: u64) -> Option<(u32, u32)> {
    let g = cx.b.heap.gpu_desc()?;
    let mut bk = book();
    // Another thread was first.
    if let Some(f) = find(key) {
        return Some(f);
    }
    let now = stamp(cx.frame);
    let s = set_of(key);
    let mut oldest: Option<(u32, u32)> = None;
    for (k, cell) in keys()[s].0.iter().enumerate() {
        let at = s * WAYS + k;
        let i = (OWN_BASE + at) as u32;
        let ent = bk.ents.get(&i);
        let gone = ent.is_none_or(|e| !e.live);
        if cell.load(Acquire) == 0 && gone {
            if ent.is_some_and(|e| !w.done(e.dead_at)) {
                continue;
            }
            let generation = match generations()[at].load(Relaxed).wrapping_add(1) & 0x3fff_ffff {
                0 => 1,
                n => n,
            };
            // The generation first, the key last (`find`'s order).
            generations()[at].store(generation, Release);
            x.dict_state[i as usize].store(0, Release);
            hot()[i as usize].store(u64::from(now) << 32, Relaxed);
            cell.store(key, Release);
            icount(I_PLACED, 1);
            return Some((i, generation));
        }
        let age = now.wrapping_sub((hot()[i as usize].load(Relaxed) >> 32) as u32);
        if age > AGE && age < 1 << 31 && oldest.is_none_or(|(a, _)| age > a) {
            oldest = Some((age, i));
        }
    }
    if let Some((_, i)) = oldest {
        icount(I_AGED, 1);
        unlink(i);
        kill(&mut bk, g, x, i);
    }
    None
}

/// Keys that have an entry (the 10 s line).
pub(in super::super) fn held() -> usize {
    keys()
        .iter()
        .flat_map(|s| s.0.iter())
        .filter(|c| c.load(Relaxed) != 0)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two keys of one set, found apart; a key let go of is found no more,
    /// and the entry's next key gets the generation stored for it.
    #[test]
    fn serial_v5_keys_find_their_entries() {
        let a = key_of([0, 7, 3 << 30 | 0x123]);
        let b = (1..1 << 20)
            .map(|n| key_of([0, 7 + n, 3 << 30 | 0x123]))
            .find(|&k| set_of(k) == set_of(a))
            .expect("another key of the set");
        let s = set_of(a);
        assert_eq!((find(a), find(b)), (None, None));
        for (k, key, generation) in [(1usize, a, 5u32), (6, b, 9)] {
            generations()[s * WAYS + k].store(generation, Release);
            keys()[s].0[k].store(key, Release);
        }
        let at = |k: usize| (OWN_BASE + s * WAYS + k) as u32;
        assert_eq!(find(a), Some((at(1), 5)));
        assert_eq!(find(b), Some((at(6), 9)));
        unlink(at(1));
        assert_eq!(find(a), None);
        assert_eq!(find(b), Some((at(6), 9)), "the other key stays");
        generations()[s * WAYS + 1].store(6, Release);
        keys()[s].0[1].store(a, Release);
        assert_eq!(find(a), Some((at(1), 6)));
        // Entries of the title's dictionary are not ours to let go of.
        unlink(0);
        unlink(at(1));
        unlink(at(6));
        assert_eq!((find(a), find(b)), (None, None));
    }

    /// The frame graph's keys (one shape, addresses 64 KiB apart, and one
    /// address under many shapes) spread over the sets: no set gets more
    /// keys than it has entries at eight times the keys a scene names.
    #[test]
    fn vk_cpu_v5_keys_spread_over_the_sets() {
        let mut n = vec![0u32; SETS];
        for shape in 0..64u64 {
            for page in 0..128u64 {
                let payload = shape << 40 | (0x4_0000_0000 + (page << 16));
                n[set_of(payload | 3 << 62)] += 1;
            }
        }
        let most = n.iter().max().copied().unwrap_or(0);
        assert!(most <= WAYS as u32, "{most} keys in a set");
    }

    #[test]
    fn vk_cpu_v5_shared_exponent_views_stay_the_cpus() {
        let mut r = [0u32; 14];
        r[0] = 3;
        r[8] = 67;
        assert!(shares_exponent(&r));
        r[8] = 28;
        assert!(!shares_exponent(&r));
    }
}
