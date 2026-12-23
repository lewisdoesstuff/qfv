//! Copies that change nothing (`VICTORY_VK_COPY_SAME`, on unless `=0`;
//! lap-flippable).
//!
//! The title fills its tables of static descriptors one
//! `CopyDescriptorsSimple` of one slot at a time (the house: ~5,500 a frame,
//! ~1 µs of thread time each, most of it in the reverse map's shard locks,
//! where the recorders also wait for each other). A copy over a slot that
//! holds the same record already changes neither the title's bytes nor the
//! slot's descriptor: only its texture's use stamp is due.
//!
//! **Same** is all of: the slots' 32 bytes are equal; both slots last saw
//! this record (`SlotMeta::seen`), so both have been written for it, and as
//! the same kind of descriptor; neither is the card's (its descriptor is
//! written by a batch, not known here). What happened to either slot since
//! (a texture's re-point, its retirement) went to each of them on its own: the
//! reverse map lists every slot by itself.
//!
//! Nothing is marked for the next sync either: the page did not change.

use std::sync::atomic::Ordering::{Acquire, Relaxed};

use super::*;

/// The most slots of a call looked at (longer copies are whole tables: taken
/// as they are).
const MOST: u32 = 8;
/// A view descriptor's bytes.
const STEP: u64 = 32;

/// Calls looked at, calls skipped, and the others by the first slot that
/// differs: its bytes, its last seen record or kind, a slot of the card's.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ASKED: usize = 0;
const SKIPPED: usize = 1;
const BYTES: usize = 2;
const STATE: usize = 3;
const CARD: usize = 4;

fn on() -> bool {
    crate::toggled!("VICTORY_VK_COPY_SAME", on)
}

/// The counts since the last call (the 10 s line).
pub(crate) fn take_counts() -> [u64; 5] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed))
}

/// What a slot pair is.
#[derive(Debug, PartialEq, Eq)]
enum Pair {
    /// The same record, the same descriptor: this texture's use is due (0:
    /// none).
    Same(u32),
    Bytes,
    State,
}

/// Slot `d` against slot `s`, whose title bytes are `db` and `sb`.
#[inline]
fn pair(d: &SlotMeta, s: &SlotMeta, db: [u64; 4], sb: [u64; 4]) -> Pair {
    if db != sb {
        return Pair::Bytes;
    }
    let words = [db[0] as u32, (db[0] >> 32) as u32, db[1] as u32];
    let fp = fingerprint(words);
    if d.seen.load(Relaxed) != fp
        || s.seen.load(Relaxed) != fp
        || d.kind.load(Acquire) != s.kind.load(Acquire)
    {
        return Pair::State;
    }
    Pair::Same(if words[0] == crate::descriptor::VIEW_TAG {
        d.tex.load(Relaxed)
    } else {
        0
    })
}

/// Whether the copy of `count_` descriptors of `kind` from `src` to `dst`
/// changes nothing (its textures' use is stamped then): the caller is done.
/// `false`: not a copy inside the view heap, or not known to change nothing.
pub(crate) fn same(kind: u32, dst: u64, src: u64, count_: u32) -> bool {
    if kind != 0 || count_ == 0 || count_ > MOST || !on() {
        return false;
    }
    let Some((heap, to)) = crate::descriptor::shader_slot(dst) else {
        return false;
    };
    if heap.samplers() || !claimed(heap as *const Heap as usize, false) {
        return false;
    }
    let Some((other, from)) = crate::descriptor::shader_slot(src) else {
        return false;
    };
    if !std::ptr::eq(heap, other) {
        return false;
    }
    let Some(b) = active() else { return false };
    let slots = &table(false).slots;
    let (Some(ds), Some(ss)) = (
        slots.get(to as usize..to as usize + count_ as usize),
        slots.get(from as usize..from as usize + count_ as usize),
    ) else {
        return false;
    };
    COUNTS[ASKED].fetch_add(1, Relaxed);
    let mut due = [0u32; MOST as usize];
    for (i, (d, s)) in ds.iter().zip(ss).enumerate() {
        let at = i as u64 * STEP;
        // SAFETY: both ranges are descriptor slots the title owns, inside
        // the heap (`shader_slot`, and the slots' table is no longer).
        let (db, sb) = unsafe {
            (
                ((dst + at) as *const [u64; 4]).read_unaligned(),
                ((src + at) as *const [u64; 4]).read_unaligned(),
            )
        };
        match pair(d, s, db, sb) {
            Pair::Same(tex) => due[i] = tex,
            Pair::Bytes => {
                COUNTS[BYTES].fetch_add(1, Relaxed);
                return false;
            }
            Pair::State => {
                COUNTS[STATE].fetch_add(1, Relaxed);
                return false;
            }
        }
        if arch_a::gpu_owned(b, to + i as u32) || arch_a::gpu_owned(b, from + i as u32) {
            COUNTS[CARD].fetch_add(1, Relaxed);
            return false;
        }
    }
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
    if crate::vk_tex::residency_on() {
        let frame = crate::frame::current() as u32;
        let mut last = 0;
        for &id in &due[..count_ as usize] {
            if id != 0 && id != last {
                crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                last = id;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(words: [u32; 3], kind: u8, tex: u32) -> SlotMeta {
        SlotMeta {
            seen: AtomicU64::new(fingerprint(words)),
            tex: AtomicU32::new(tex),
            kind: AtomicU8::new(kind),
        }
    }

    fn bytes(words: [u32; 3], tail: u64) -> [u64; 4] {
        [
            u64::from(words[0]) | u64::from(words[1]) << 32,
            u64::from(words[2]),
            0,
            tail,
        ]
    }

    /// The same bytes over a slot written for them, as the same kind: nothing
    /// to do but the destination's texture's use.
    #[test]
    fn vk_cpu_copy_same_is_the_same_record_and_descriptor() {
        let w = [crate::descriptor::VIEW_TAG, 77, 5];
        let (d, s) = (meta(w, 1, 9), meta(w, 1, 9));
        assert_eq!(pair(&d, &s, bytes(w, 0), bytes(w, 0)), Pair::Same(9));
        // Not a record of ours (zeros): the same, and no texture.
        let z = [0; 3];
        let (d, s) = (meta(z, 0, 9), meta(z, 0, 0));
        assert_eq!(pair(&d, &s, bytes(z, 0), bytes(z, 0)), Pair::Same(0));
    }

    /// Any of the 32 bytes differs, a slot saw another record last, or the
    /// slots' descriptors are of two kinds: the copy is made.
    #[test]
    fn vk_cpu_copy_same_tells_a_change() {
        let w = [crate::descriptor::VIEW_TAG, 77, 5];
        let v = [crate::descriptor::VIEW_TAG, 77, 6];
        let (d, s) = (meta(w, 1, 9), meta(w, 1, 9));
        assert_eq!(pair(&d, &s, bytes(v, 0), bytes(w, 0)), Pair::Bytes);
        assert_eq!(pair(&d, &s, bytes(w, 1), bytes(w, 0)), Pair::Bytes);
        // The title's bytes are the same, but the destination has not been
        // written for them yet, or the source has not.
        let old = meta(v, 1, 9);
        assert_eq!(pair(&old, &s, bytes(w, 0), bytes(w, 0)), Pair::State);
        assert_eq!(pair(&d, &old, bytes(w, 0), bytes(w, 0)), Pair::State);
        let null = meta(w, 0, 0);
        assert_eq!(pair(&null, &s, bytes(w, 0), bytes(w, 0)), Pair::State);
    }
}
