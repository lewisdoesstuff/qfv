//! Bitsets of title slots, read and written without a lock.
//!
//! `VICTORY_BUFFER_BITS`: the title slots holding buffer views
//! ([`super::HostHeap::note_buffer`]) are kept in an atomic bitset, read by
//! the heap pass, instead of in 16 locked B-tree sets. The sets'
//! inserts and removes were 1.65 ms a frame of the submitting thread's
//! `sync_heaps` in run 594, and about as much on the other threads.
//!
//! `VICTORY_TEXTURE_QUICK`: an atomic bit per slot says whether the slot is
//! in the queue of textures ([`super::TextureQueue`]). A buffer view's write
//! then takes its slot out of the queue only if it is there, without
//! taking the queue's lock (contended on the recording threads in 594).
//!
//! Both bitsets are kept up to date with either switch on or off, so they
//! flip live (`crate::toggled!`). `VICTORY_TEXTURE_QUICK` is on by default
//! (`=0` off; runs 602/607: p99 -28.9 / -17.4 ms, wall within noise);
//! `VICTORY_BUFFER_BITS` is on by default since run 643 (`=0` off; with the
//! heap sync on its own thread: wall -0.9 +-0.8 ms on 8 clean cycles, on
//! beat off 7/8; the sync over both threads 31.0 -> 28.7 ms a frame, the
//! worker's catch-up -1.2; captures unchanged. Before the thread, 594-era:
//! `sync_heaps` -1.3 to -1.7 ms, wall within noise).

use std::sync::atomic::{AtomicU64, Ordering};

/// Whether buffer slots are read from the bitset.
pub(crate) fn buffer_bits() -> bool {
    crate::toggled!("VICTORY_BUFFER_BITS", on)
}

/// Whether a buffer view's write skips the queue of textures when its bit
/// says the slot is not there.
pub(crate) fn texture_quick() -> bool {
    crate::toggled!("VICTORY_TEXTURE_QUICK", on)
}

/// A bit for each of `n` slots, all clear.
pub(crate) fn bits(n: u32) -> Box<[AtomicU64]> {
    (0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
}

/// Sets (`on`) or clears slot `index`'s bit; the bit before. `None` past
/// the end.
///
/// A bit already as asked is only read: a locked or/and takes the cache
/// line (512 slots) from every other thread that has it even when it
/// changes nothing. Callers change a slot's bit one at a time (the slot's
/// lock, or the lock of what the bits follow), so the bit read is the bit
/// before.
pub(crate) fn put(bits: &[AtomicU64], index: u32, on: bool) -> Option<bool> {
    let word = bits.get(index as usize / 64)?;
    let bit = 1u64 << (index % 64);
    let now = word.load(Ordering::SeqCst) & bit != 0;
    noted(now == on);
    if now == on {
        return Some(now);
    }
    let before = if on {
        word.fetch_or(bit, Ordering::SeqCst)
    } else {
        word.fetch_and(!bit, Ordering::SeqCst)
    };
    Some(before & bit != 0)
}

/// Counts a [`put`], and whether it changed nothing, per thread; added to
/// [`COUNTS`] every 1,024 so the counting shares no cache line per put.
fn noted(unchanged: bool) {
    thread_local! {
        static HERE: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    }
    HERE.with(|here| {
        let (puts, same) = here.get();
        let (puts, same) = (puts + 1, same + u64::from(unchanged));
        if puts >= 1024 {
            COUNTS[2].fetch_add(puts, Ordering::Relaxed);
            COUNTS[3].fetch_add(same, Ordering::Relaxed);
            here.set((0, 0));
        } else {
            here.set((puts, same));
        }
    });
}

/// Slot `index`'s bit; `None` past the end.
pub(crate) fn get(bits: &[AtomicU64], index: u32) -> Option<bool> {
    let word = bits.get(index as usize / 64)?;
    Some(word.load(Ordering::SeqCst) >> (index % 64) & 1 != 0)
}

/// The slots whose bit is set, in order: all of them, or (`phase`) those
/// whose number is `phase` mod 16.
pub(crate) fn listed(bits: &[AtomicU64], phase: Option<u64>) -> Vec<u32> {
    // A word holds 64 slots, so the slots of a sixteenth are the same four
    // bits of every word.
    let mask = phase.map_or(u64::MAX, |p| 0x0001_0001_0001_0001u64 << (p % 16));
    let mut slots = Vec::new();
    for (w, word) in bits.iter().enumerate() {
        let mut v = word.load(Ordering::SeqCst) & mask;
        while v != 0 {
            slots.push(w as u32 * 64 + v.trailing_zeros());
            v &= v - 1;
        }
    }
    slots
}

/// Since the last frame line: buffer sets rebuilt from the bitset after
/// writes with `VICTORY_BUFFER_BITS` on, buffer views' writes that left
/// the queue of textures alone (`VICTORY_TEXTURE_QUICK`), and [`put`]s, of
/// them those that found the bit as asked (in steps of 1,024 a thread).
pub(crate) static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// With the frame line: [`COUNTS`] per frame over `frames`. Nothing while
/// both are zero.
pub(crate) fn line(frames: f64) {
    let [rebuilt, skipped, puts, same] = [0, 1, 2, 3].map(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if rebuilt == 0 && skipped == 0 && puts == 0 {
        return;
    }
    tracing::info!(
        "slot bits: buffer slots read from the bitset (VICTORY_BUFFER_BITS={}), {rebuilt} sets made again from it; buffer views' writes that left the queue of textures alone (VICTORY_TEXTURE_QUICK={}): {:.0} per frame; bits put {:.0} per frame, {:.0} of them already as asked (read, not written)",
        u8::from(buffer_bits()),
        u8::from(texture_quick()),
        skipped as f64 / frames,
        puts as f64 / frames,
        same as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_put_get_and_list_by_sixteenth() {
        let b = bits(200);
        assert_eq!(b.len(), 4);
        assert_eq!(put(&b, 3, true), Some(false));
        assert_eq!(put(&b, 3, true), Some(true));
        assert_eq!(put(&b, 19, true), Some(false));
        assert_eq!(put(&b, 70, true), Some(false));
        assert_eq!(put(&b, 199, true), Some(false));
        assert_eq!(put(&b, 256, true), None);
        assert_eq!(get(&b, 70), Some(true));
        assert_eq!(get(&b, 71), Some(false));
        assert_eq!(listed(&b, None), vec![3, 19, 70, 199]);
        assert_eq!(listed(&b, Some(3)), vec![3, 19]);
        assert_eq!(listed(&b, Some(6)), vec![70]);
        assert_eq!(listed(&b, Some(7)), vec![199]);
        assert_eq!(put(&b, 3, false), Some(true));
        assert_eq!(put(&b, 3, false), Some(false));
        assert_eq!(listed(&b, Some(3)), vec![19]);
    }
}
