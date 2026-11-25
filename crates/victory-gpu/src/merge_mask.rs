//! Pages merged under flights as one masked send each, not thousands of
//! runs (on by default since run 185; `VICTORY_MERGE_MASK=0` turns it
//! off).
//!
//! A merge under flights (`Shadow::merge_under_writes`) puts only the bytes
//! the title changed into a copy in the card's memory: the card's other
//! bytes may be shaders'. Streamed and rewritten pages differ byte by byte
//! in 1,100-1,850 runs a page, some 5 bytes each (runs 162, 171: 224-252
//! pages, 278,000-414,000 runs a frame), and each run was a note on the
//! submitting thread, a piece of the scatter pass's table, a note the relay
//! looks through and a span hashed again: about 27 ms a frame of
//! `stale_under_flights` and part of `card_before`.
//!
//! Run 185 against 183 (base27, BACK_OWN_VIEW on): `card_before` 59.3 ->
//! 22.8 ms, `stale_under_flights` 28.8 -> 14.7, 1,064,198 ranges sent up a
//! frame -> 668.
//!
//! A page whose compare finds more than [`LEAST_RUNS`]
//! runs goes as one [`Masked`]: the page's offset and length in the copy
//! and a bit per byte that changed. The copy's CPU side takes the page
//! whole (its other bytes are equal to the title's already). On the card a
//! pass writes exactly the masked bytes (`crate::card_scatter`'s masked
//! pass: whole dwords as stores, partial ones with the same atomic and/or
//! pair the scatter pass uses), and the relay's merge of a fetch leaves
//! exactly the masked bytes to the title ([`Masked::set_ranges`] beside
//! `crate::shadow::left_to_title`). Copies through the copy queue's
//! landing buffer (`VICTORY_QUEUE2` uploads) keep the runs.

use std::sync::Arc;

/// A page goes masked when its compare finds more runs than this.
pub(crate) const LEAST_RUNS: usize = 64;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        switch(
            std::env::var_os("VICTORY_MERGE_MASK").as_deref(),
            crate::queue2::bits(),
        )
    })
}

/// [`on`] from `VICTORY_MERGE_MASK` (`value`) and `VICTORY_QUEUE2`'s bits:
/// on unless the switch is `0`, and off with the copy queue's uploads (bit
/// 2) asked for. Asked for, not whether the lane came up: read before the
/// host may be, and off either way is safe.
fn switch(value: Option<&std::ffi::OsStr>, queue2: u32) -> bool {
    value.is_none_or(|v| v != "0") && queue2 & 2 == 0
}

/// Bytes `[at, at + len)` of a copy (offsets in it), the ones whose bit is
/// set in `bits` (bit `i` of word `i / 64` for byte `at + i`).
#[derive(Clone, Debug)]
pub(crate) struct Masked {
    pub(crate) at: usize,
    pub(crate) len: usize,
    pub(crate) bits: Arc<Vec<u64>>,
}

impl Masked {
    /// The set bytes, as runs `(start, end)` of copy offsets, inside
    /// `[from, to)`.
    pub(crate) fn set_ranges(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (lo, hi) = (from.max(self.at), to.min(self.at + self.len));
        if lo >= hi {
            return Vec::new();
        }
        runs_in(&self.bits, lo - self.at, hi - self.at)
            .into_iter()
            .map(|(o, n)| (self.at + o, self.at + o + n))
            .collect()
    }

    /// Whether it covers `[from, to)` at all (by its extent).
    pub(crate) fn touches(&self, from: usize, to: usize) -> bool {
        self.at < to && from < self.at + self.len
    }

    /// Adds `other`'s bytes (the same page) to these.
    pub(crate) fn or(&mut self, other: &Masked) {
        debug_assert!(self.at == other.at && self.len == other.len);
        let bits = Arc::make_mut(&mut self.bits);
        for (a, b) in bits.iter_mut().zip(other.bits.iter()) {
            *a |= b;
        }
    }

    /// Set bytes.
    pub(crate) fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Of each 8 bytes of `x` (a XOR of two words), whether it is non-zero: bit
/// `k` for byte `k`.
#[inline]
fn nonzero_bytes(x: u64) -> u64 {
    let mut t = x | (x >> 4);
    t |= t >> 2;
    t |= t >> 1;
    // Bit 0 of each byte now says whether the byte was non-zero; the
    // multiply gathers them into the top byte (no two products meet).
    ((t & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

/// The bytes where `new` differs from `old` (equal lengths), as bits, and
/// how many runs they make.
pub(crate) fn diff_mask(new: &[u8], old: &[u8]) -> (Vec<u64>, usize) {
    assert_eq!(new.len(), old.len());
    let n = new.len();
    let mut bits = vec![0u64; n.div_ceil(64)];
    let whole = n / 8;
    for i in 0..whole {
        let a = u64::from_le_bytes(new[i * 8..i * 8 + 8].try_into().unwrap());
        let b = u64::from_le_bytes(old[i * 8..i * 8 + 8].try_into().unwrap());
        let x = a ^ b;
        if x != 0 {
            let byte = i * 8;
            bits[byte / 64] |= nonzero_bytes(x) << (byte % 64);
        }
    }
    for i in whole * 8..n {
        if new[i] != old[i] {
            bits[i / 64] |= 1 << (i % 64);
        }
    }
    let runs = run_count(&bits);
    (bits, runs)
}

/// How many runs of set bits `bits` holds.
pub(crate) fn run_count(bits: &[u64]) -> usize {
    let mut carry = 0u64;
    let mut runs = 0usize;
    for &w in bits {
        // Set bits whose lower neighbour is clear: run starts.
        runs += (w & !((w << 1) | carry)).count_ones() as usize;
        carry = w >> 63;
    }
    runs
}

/// The first bit at or after `i` (below `hi`) that is set (`set`) or clear;
/// `hi` if none.
fn find(bits: &[u64], mut i: usize, hi: usize, set: bool) -> usize {
    while i < hi {
        let word = if set { bits[i / 64] } else { !bits[i / 64] };
        // Shifted in from above: zeros, "not here".
        let w = word >> (i % 64);
        if w != 0 {
            return (i + w.trailing_zeros() as usize).min(hi);
        }
        i = (i / 64 + 1) * 64;
    }
    hi
}

/// The runs `(offset, bytes)` of set bits among bits `[lo, hi)`.
pub(crate) fn runs_in(bits: &[u64], lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = lo;
    loop {
        let start = find(bits, i, hi, true);
        if start >= hi {
            return out;
        }
        let end = find(bits, start, hi, false);
        out.push((start, end - start));
        i = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// The byte-by-byte model of a mask's runs.
    fn model_runs(set: &[bool], lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut i = lo;
        while i < hi {
            if set[i] {
                let s = i;
                while i < hi && set[i] {
                    i += 1;
                }
                out.push((s, i - s));
            } else {
                i += 1;
            }
        }
        out
    }

    /// On by default and with `1`, off with `0`, and off whatever the
    /// switch with the copy queue's uploads.
    #[test]
    fn the_switch_is_on_unless_0_or_uploads() {
        use std::ffi::OsStr;
        assert!(switch(None, 0));
        assert!(switch(Some(OsStr::new("1")), 0));
        assert!(!switch(Some(OsStr::new("0")), 0));
        // Fetches only (bit 1): on.
        assert!(switch(None, 1));
        for value in [None, Some(OsStr::new("1")), Some(OsStr::new("0"))] {
            assert!(!switch(value, 2), "{value:?} with uploads");
            assert!(!switch(value, 3), "{value:?} with uploads");
        }
    }

    #[test]
    fn nonzero_bytes_gathers_one_bit_a_byte() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..10_000 {
            let mut x = xorshift(&mut seed);
            // Clear some bytes, keep single bits in others.
            let keep = xorshift(&mut seed);
            for k in 0..8 {
                match keep >> (k * 2) & 3 {
                    0 => x &= !(0xff << (k * 8)),
                    1 => x = (x & !(0xff << (k * 8))) | (1 << (k * 8 + (keep >> 20 & 7))),
                    _ => {}
                }
            }
            let want = (0..8).fold(0u64, |m, k| m | u64::from((x >> (k * 8)) & 0xff != 0) << k);
            assert_eq!(nonzero_bytes(x), want, "{x:#018x}");
        }
    }

    /// Masks, run counts and the runs read back, against the byte model, at
    /// lengths and ranges that do not fall on words.
    #[test]
    fn masks_match_the_byte_model() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..300 {
            let n = 1 + (xorshift(&mut seed) as usize % 3000);
            let old: Vec<u8> = (0..n).map(|_| xorshift(&mut seed) as u8).collect();
            let mut new = old.clone();
            let density = 1 + round % 7;
            for i in 0..n {
                if xorshift(&mut seed) as usize % 8 < density {
                    new[i] = new[i].wrapping_add(1 + (xorshift(&mut seed) as u8 % 255));
                }
            }
            let set: Vec<bool> = (0..n).map(|i| new[i] != old[i]).collect();
            let (bits, runs) = diff_mask(&new, &old);
            for i in 0..n {
                assert_eq!(bits[i / 64] >> (i % 64) & 1 != 0, set[i], "byte {i} of {n}");
            }
            assert_eq!(runs, model_runs(&set, 0, n).len());
            for _ in 0..8 {
                let lo = xorshift(&mut seed) as usize % n;
                let hi = lo + xorshift(&mut seed) as usize % (n - lo + 1);
                assert_eq!(
                    runs_in(&bits, lo, hi),
                    model_runs(&set, lo, hi),
                    "{lo}..{hi} of {n}"
                );
            }
        }
    }

    #[test]
    fn set_ranges_are_copy_offsets_inside_the_asked_range() {
        let mut bits = vec![0u64; 2];
        for i in [0usize, 1, 2, 5, 63, 64, 65, 100] {
            bits[i / 64] |= 1 << (i % 64);
        }
        let m = Masked {
            at: 4096,
            len: 128,
            bits: Arc::new(bits),
        };
        assert_eq!(
            m.set_ranges(0, 1 << 20),
            [(4096, 4099), (4101, 4102), (4159, 4162), (4196, 4197)]
        );
        assert_eq!(
            m.set_ranges(4097, 4160),
            [(4097, 4099), (4101, 4102), (4159, 4160)]
        );
        assert!(m.set_ranges(0, 4096).is_empty());
        assert!(m.set_ranges(4224, 9000).is_empty());
        assert_eq!(m.count(), 8);
    }
}
