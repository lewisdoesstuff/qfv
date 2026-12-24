//! The formats a draw is into, as a pipeline's key, and the last ticket each
//! pipeline handed out.

use super::*;

// --- PsoState -> GraphicsKey (pure) ------------------------------------------------------------

/// What a draw is into, as the recorder binds it: the format of each render
/// target slot (a DXGI format as the host has it, 0 for none), the depth
/// format (0 for none) and the sample count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Bound {
    pub(crate) colors: Vec<u32>,
    pub(crate) depth: u32,
    pub(crate) samples: u32,
    /// r1z4: the draw's input assembler topology is the console's rectangle
    /// list, whatever topology type the pipeline declares (the pipeline then
    /// gets the rectangle geometry stage too).
    pub(crate) ia_rects: bool,
}

impl Bound {
    /// `colors` without its trailing empty slots; `samples` at least 1.
    pub(crate) fn new(colors: &[u32], depth: u32, samples: u32) -> Bound {
        let used = colors.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
        Bound {
            colors: colors[..used.min(8)].to_vec(),
            depth,
            samples: samples.max(1),
            ia_rects: false,
        }
    }

    /// H23: [`Bound::new`]`(colors, depth, samples).with_rects(rects)` as
    /// words, with no allocation ([`RecentTicket`]'s key): the kept colours
    /// (zeros after them) and their count, then the depth format, the sample
    /// count and the rectangle flag. Two inputs give the same words exactly
    /// when they give equal bounds.
    pub(crate) fn key_words(colors: &[u32], depth: u32, samples: u32, rects: bool) -> BoundKey {
        let used = colors.iter().rposition(|&f| f != 0).map_or(0, |i| i + 1);
        let n = used.min(8);
        let mut k = [0u32; BOUND_KEY_WORDS];
        k[..n].copy_from_slice(&colors[..n]);
        k[8] = n as u32;
        k[9] = depth;
        k[10] = samples.max(1);
        k[11] = u32::from(rects);
        k
    }

    /// The same, drawn with the rectangle list (`ia_rects`) or not.
    pub(crate) fn with_rects(mut self, ia_rects: bool) -> Bound {
        self.ia_rects = ia_rects;
        self
    }
}

/// Words of a [`Bound::key_words`] key.
pub(crate) const BOUND_KEY_WORDS: usize = 12;

/// A [`Bound`] as [`Bound::key_words`] gives it.
pub(crate) type BoundKey = [u32; BOUND_KEY_WORDS];

/// H23 (`VICTORY_VK_REC_OPT`, on unless `0`; through `toggled!`, so an
/// in-run A/B can flip it): the recording CPU cuts of Wave H23 (the
/// graphics PSO's [`RecentTicket`] here; in `vklist` the per-stage bind keep
/// across pipelines, the vertex and index views set again unchanged, and the
/// ready pipeline taken without the wait's clock). Off: as at `621f7e7d2`.
pub(crate) fn rec_opt_on() -> bool {
    crate::toggled!("VICTORY_VK_REC_OPT", on)
}

/// H23: the last (bound formats → ticket) a graphics PSO handed out, read
/// with no lock, no allocation and no hash (a seqlock of atomics). Every
/// draw a recording's own pipeline caches miss came to [`graphics`], which
/// made a `Bound` (a `Vec`), took the PSO's mutex (shared by every recording
/// thread drawing with it) and hashed the key; a PSO is nearly always drawn
/// into one set of formats.
///
/// Written only under the PSO's `tickets` lock (one writer at a time), and
/// only with a pair from that map, which never removes an entry: a read that
/// sees one consistent pair gives the ticket the map holds for its key.
#[derive(Default)]
pub(crate) struct RecentTicket {
    /// Even and not 0: `key` and `ticket` are one pair; odd: being written;
    /// 0: never written.
    seq: std::sync::atomic::AtomicU32,
    pub(super) key: [std::sync::atomic::AtomicU32; BOUND_KEY_WORDS],
    pub(super) ticket: AtomicU64,
}

impl RecentTicket {
    /// The ticket kept for `key`, if the pair kept is for `key`.
    pub(crate) fn get(&self, key: &BoundKey) -> Option<Ticket> {
        use std::sync::atomic::fence;
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 != 0 {
            return None;
        }
        let mut same = true;
        for (a, &k) in self.key.iter().zip(key) {
            same &= a.load(Ordering::Relaxed) == k;
        }
        let t = self.ticket.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Relaxed);
        (same && s1 == s2).then_some(Ticket(t))
    }

    /// Keeps (`key`, `t`). Callers hold the PSO's `tickets` lock.
    pub(crate) fn put(&self, key: &BoundKey, t: Ticket) {
        use std::sync::atomic::fence;
        if self.get(key) == Some(t) {
            // Already kept: no write (the line stays shared).
            return;
        }
        let s = self.seq.load(Ordering::Relaxed);
        // Odd while written (and never 0 after a write: 0 is "empty").
        let odd = s.wrapping_add(1) | 1;
        self.seq.store(odd, Ordering::Relaxed);
        fence(Ordering::Release);
        for (a, &k) in self.key.iter().zip(key) {
            a.store(k, Ordering::Relaxed);
        }
        self.ticket.store(t.0, Ordering::Relaxed);
        let even = match odd.wrapping_add(1) {
            0 => 2,
            e => e,
        };
        self.seq.store(even, Ordering::Release);
    }
}
