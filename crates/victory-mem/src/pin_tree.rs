//! Wave 27A: exact descriptor pin counts with far fewer atomics.
//!
//! [`PageTable::pin`](crate::PageTable::pin) used to add 1 to one counter
//! per 64 KiB page. House-pan's descriptor sync pins ~4M ranges and unpins
//! ~4M a 10 s window, ~40 pages each (run 2114): ~310M atomic read-modify-
//! writes, ~15% of the sync's cycles.
//!
//! Here a range is tiled by aligned power-of-two **nodes** (`2^k` pages at a
//! multiple of `2^k`, `k < LEVELS`), the way a segment tree covers a range,
//! and each node has one counter. A 40-page range is ~5 nodes, not 40
//! pages. Level 0 is the table's per-page `pins` array; levels 1.. are
//! [`PinLevels`]. A page is pinned when any node that holds it counts above
//! 0, so the answer is **exact**: no page outside a pinned range ever reads
//! pinned, and no page inside one reads unpinned. (A 1 MiB counter per
//! block would be a superset: a map at an unpinned page of a pinned block
//! would get backing, and reclaim would keep it.)
//!
//! **Symmetry.** The tiling is a function of the page span alone, and every
//! unpin is of a range some pin named (the heap keeps each slot's title
//! range and returns it on overwrite; Wave 19E skips a pin and its unpin
//! only for spans of the same pages). So an unpin takes back exactly the
//! nodes its pin added.
//!
//! **Readers.** The counters of one page now sit on several levels. A writer
//! that moves a slot from range A to range B pins B *before* it unpins A
//! (`put_buffer_core`, the copy path), so with per-page counters a page in
//! both never reads 0. With nodes, B may hold the page at level `j` and A at
//! level `k`: a reader that reads level `j` before B's add and level `k`
//! after A's take could see neither. Reading the levels a second time in the
//! other order only covers one such move: with two between the reads (the
//! slot goes on to C at a level read already) both passes miss.
//!
//! So a node's word holds its count and, above it, how many unpins it has had
//! ([`GEN`]), both changed by the one add an unpin makes. A reader that finds
//! every level at 0 reads them all again. If no word changed, no pin of the
//! page came or went between the two reads of any level, so there was a moment
//! at which none of them held it: a pin seen by neither read would have been
//! ended before, by an unpin that changes the word for good, and the pin made
//! before *that* unpin likewise, back to one that is still there. If a word
//! changed, the reader starts over with what it read last. Readers are cold
//! (`map`, reclaim, the census), so the second read costs nothing that
//! matters.

use crate::page::ZeroedArray;
use crate::sync::atomic::{AtomicU32, Ordering};
use std::sync::atomic::AtomicU64 as StdU64;

/// Levels of nodes: level `k` counts aligned runs of `2^k` pages, up to
/// `2^(LEVELS - 1)` pages (32 MiB). A longer range takes one top node per
/// 32 MiB.
pub(crate) const LEVELS: usize = 10;

/// Bits of a node's word that hold its count: room for a pin by each of the
/// heap's 1.2M slots, and more.
const COUNT_BITS: u32 = 23;
const COUNT: u32 = (1 << COUNT_BITS) - 1;
/// One unpin, in the bits above the count (they wrap: what matters is that a
/// word read twice within one look is another one after an unpin).
const GEN: u32 = 1 << COUNT_BITS;
/// How often [`PinLevels::pinned`] starts over before it takes a page that
/// pins come to and leave that fast as pinned.
const LOOKS: usize = 64;

/// Calls `f(level, node)` for each node of the aligned power-of-two tiling
/// of pages `[i0, i1)`, in page order: at each position the largest node
/// that starts there (its alignment) and fits in what is left.
#[inline]
pub(crate) fn tile(i0: usize, i1: usize, mut f: impl FnMut(usize, usize)) {
    let mut i = i0;
    while i < i1 {
        let left = i1 - i;
        let fit = (usize::BITS - 1 - left.leading_zeros()) as usize;
        let k = (i.trailing_zeros() as usize).min(LEVELS - 1).min(fit);
        f(k, i >> k);
        i += 1 << k;
    }
}

/// The counters of levels `1..LEVELS` (level 0 is the caller's per-page
/// array, passed to every method).
pub(crate) struct PinLevels {
    up: Box<[ZeroedArray<AtomicU32>]>,
}

impl PinLevels {
    /// Levels for `n` pages (allocated zeroed: untouched parts cost no
    /// memory; all levels together are the size of level 0).
    pub(crate) fn new(n: usize) -> PinLevels {
        PinLevels {
            up: (1..LEVELS)
                .map(|k| ZeroedArray::new(n.div_ceil(1 << k)))
                .collect(),
        }
    }

    #[inline(always)]
    fn node<'a>(&'a self, pins: &'a [AtomicU32], k: usize, idx: usize) -> &'a AtomicU32 {
        if k == 0 {
            &pins[idx]
        } else {
            &self.up[k - 1][idx]
        }
    }

    /// +1 on each node of `[i0, i1)`. Returns the nodes counted.
    #[inline]
    pub(crate) fn pin(&self, pins: &[AtomicU32], i0: usize, i1: usize) -> u64 {
        let mut nodes = 0;
        tile(i0, i1, |k, idx| {
            let was = self.node(pins, k, idx).fetch_add(1, Ordering::AcqRel);
            debug_assert!(was & COUNT < COUNT, "a node's count is full");
            nodes += 1;
        });
        nodes
    }

    /// -1 on each node of `[i0, i1)`, and one more unpin. Returns the nodes counted and the
    /// first page of a node that was already 0 (a caller bug: that node is
    /// put back to 0 and stays there, as the per-page counters saturate).
    #[inline]
    pub(crate) fn unpin(&self, pins: &[AtomicU32], i0: usize, i1: usize) -> (u64, Option<usize>) {
        let mut nodes = 0;
        let mut under = None;
        tile(i0, i1, |k, idx| {
            let c = self.node(pins, k, idx);
            if c.fetch_add(GEN - 1, Ordering::AcqRel) & COUNT == 0 {
                c.fetch_add(1, Ordering::AcqRel);
                under.get_or_insert(idx << k);
            }
            nodes += 1;
        });
        (nodes, under)
    }

    /// Whether page `i` is pinned: some node holding it counts above 0. Never
    /// "no" for a page that some pin held all the while (see the module doc).
    #[inline]
    pub(crate) fn pinned(&self, pins: &[AtomicU32], i: usize) -> bool {
        self.pinned_with(pins, i, || {})
    }

    /// [`Self::pinned`]; `between` runs before each word is read (what other
    /// threads do then, in a test).
    #[inline]
    pub(crate) fn pinned_with(
        &self,
        pins: &[AtomicU32],
        i: usize,
        mut between: impl FnMut(),
    ) -> bool {
        // Every level's word, or `None` at the first that counts.
        let mut read = || -> Option<[u32; LEVELS]> {
            let mut words = [0; LEVELS];
            for (k, w) in words.iter_mut().enumerate() {
                between();
                *w = self.node(pins, k, i >> k).load(Ordering::Acquire);
                if *w & COUNT > 0 {
                    return None;
                }
            }
            Some(words)
        };
        let Some(mut last) = read() else { return true };
        for _ in 0..LOOKS {
            match read() {
                None => return true,
                Some(now) if now == last => return false,
                Some(now) => last = now,
            }
        }
        true
    }

    /// Pages of `0..n` that are pinned (cold: a walk of the nonzero nodes
    /// from the top, every node at worst).
    pub(crate) fn count_pinned(&self, pins: &[AtomicU32], n: usize) -> u64 {
        let top = LEVELS - 1;
        (0..n.div_ceil(1 << top))
            .map(|idx| self.count_node(pins, n, top, idx))
            .sum()
    }

    fn count_node(&self, pins: &[AtomicU32], n: usize, k: usize, idx: usize) -> u64 {
        let lo = idx << k;
        if lo >= n {
            return 0;
        }
        if self.node(pins, k, idx).load(Ordering::Relaxed) & COUNT > 0 {
            return (((idx + 1) << k).min(n) - lo) as u64;
        }
        if k == 0 {
            return 0;
        }
        self.count_node(pins, n, k - 1, 2 * idx) + self.count_node(pins, n, k - 1, 2 * idx + 1)
    }
}

/// `VICTORY_VK_W27A_OPT` and `VICTORY_VK_W27A_PIN` (both default on; either
/// `=0`: one counter per page, as before). Read once: a table keeps the
/// scheme it was made with (a pin and its unpin must count alike).
pub fn pin_tree_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let off = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "0");
        !off("VICTORY_VK_W27A_OPT") && !off("VICTORY_VK_W27A_PIN")
    })
}

// ---- 10 s counters (`vk w27a sync`) ------------------------------------

/// Pin calls, unpin calls, pages pinned, pages unpinned, counter
/// read-modify-writes (pins and unpins: nodes, or pages without the tree).
const STATS: usize = 5;
static PIN_STATS: [StdU64; STATS] = [const { StdU64::new(0) }; STATS];

#[cfg(not(loom))]
std::thread_local! {
    /// Per thread, flushed to [`PIN_STATS`] every [`FLUSH`] calls: a shared
    /// counter's RMW on every pin would bounce its line between the sync
    /// threads.
    static LOCAL: std::cell::Cell<[u64; STATS]> = const { std::cell::Cell::new([0; STATS]) };
}
#[cfg(not(loom))]
const FLUSH: u64 = 1024;

/// Counts one pin (`unpin` false) or unpin of `pages` pages that took
/// `rmws` counter read-modify-writes.
#[inline]
pub(crate) fn note(unpin: bool, pages: u64, rmws: u64) {
    #[cfg(not(loom))]
    {
        let _ = LOCAL.try_with(|c| {
            let mut s = c.get();
            s[usize::from(unpin)] += 1;
            s[2 + usize::from(unpin)] += pages;
            s[4] += rmws;
            if s[0] + s[1] >= FLUSH {
                for (g, v) in PIN_STATS.iter().zip(s) {
                    g.fetch_add(v, std::sync::atomic::Ordering::Relaxed);
                }
                s = [0; STATS];
            }
            c.set(s);
        });
    }
    #[cfg(loom)]
    let _ = (unpin, pages, rmws);
}

/// The pin counters since the last take (each thread's last < 1024 calls
/// wait for its next flush): `[pins, unpins, pin pages, unpin pages, RMWs]`.
pub fn take_pin_stats() -> [u64; STATS] {
    std::array::from_fn(|i| PIN_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}
