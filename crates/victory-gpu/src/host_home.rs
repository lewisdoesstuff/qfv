//! `crate::home_consts`' side of `host.rs` (H1/H1b: the title's copies into
//! class C on the card, class C constants in place, card fills), out of
//! `host.rs` for its size.

use super::*;

impl HostList {
    /// `crate::home_consts`: whether this recording does the title's copies
    /// into class C on the card and reads class C constants in place. The
    /// switch is taken once, at the recording's first question, so a list
    /// never has one half without the other.
    pub(crate) fn home_constants(&self) -> bool {
        let mut d = self.deferred();
        if d.home_constants == 0 {
            d.home_constants = 1 + u8::from(crate::home_consts::on());
        }
        d.home_constants == 2
    }

    /// `crate::home_consts::fill`: `len` bytes (at most a chunk) of a GPU
    /// upload chunk this recording fills on the card, on 256 bytes: the
    /// chunk, the offset in it, its GPU address there and its mapping.
    pub(crate) fn card_scratch(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, usize)> {
        let room = crate::home_consts::CHUNK;
        if len == 0 || len > room {
            return None;
        }
        let mut d = self.deferred();
        if d.card_scratch.is_empty() || d.card_used + len > room {
            let chunk = crate::home_consts::take_chunk()?;
            d.card_scratch.push(chunk);
            d.card_used = 0;
        }
        let at = d.card_used;
        d.card_used = (at + len).next_multiple_of(256);
        let c = d.card_scratch.last()?;
        Some((c.buffer.clone(), at, c.gpu + at, c.data + at as usize))
    }

    /// Tests: the switch for this recording.
    #[cfg(test)]
    pub(crate) fn set_home_constants(&self, on: bool) {
        self.deferred().home_constants = 1 + u8::from(on);
    }

    /// A title buffer copy of this recording done on the card
    /// (`crate::home_consts::copy`): what the CPU's copy would have made the
    /// list forget is forgotten ([`HostList::defer_copy`]), and the
    /// destination goes with the submission as the flight's write.
    pub(crate) fn card_copied(&self, dst: usize, src: usize, len: usize) {
        {
            let mut deferred = self.deferred();
            deferred.home_card_copies.push((dst, src, len));
            deferred.refreshed.clear();
            deferred.gpu_written.clear();
            deferred.readable.forget();
            deferred.filled.clear();
            deferred.filled_raw.clear();
        }
        self.readable_gen.store(next_gen(), Ordering::Release);
        self.home_written(dst, len);
    }

    /// `crate::home_consts`: a fill of `[src, src + len)` asked for while the
    /// recording takes the switch and the source is class C: counted, and
    /// counted again if it is over bytes the recording copied on the card
    /// (the fill, on the CPU at submission, reads them before the copy).
    pub(super) fn home_fill_asked(&self, src: usize, len: usize) {
        if !crate::vram_home::class_c_inside(src, len) || !self.home_constants() {
            return;
        }
        crate::home_consts::add(crate::home_consts::C_FILL_ASKED, 1);
        if self
            .deferred()
            .home_card_copies
            .iter()
            .any(|&(d, _, n)| crate::home_consts::overlaps(d, n, src, len))
        {
            crate::home_consts::add(crate::home_consts::C_FILL_OVER, 1);
        }
    }
}

/// `crate::home_consts`: CPU steps of the submission of `runs` over bytes
/// one of its recordings copied on the card, counted. Every list's CPU steps
/// run before the submission's lists do on the card, so a step of that
/// recording or a later one reads (or writes) those bytes out of order.
pub(super) fn home_card_order(runs: &[&HostList]) {
    let copies: Vec<(usize, Vec<(usize, usize, usize)>)> = runs
        .iter()
        .enumerate()
        .filter_map(|(i, list)| {
            let d = list.deferred();
            (!d.home_card_copies.is_empty()).then(|| (i, d.home_card_copies.clone()))
        })
        .collect();
    if copies.is_empty() {
        return;
    }
    use crate::home_consts::overlaps;
    let mut over = 0;
    for (j, list) in runs.iter().enumerate() {
        let mine: Vec<&(usize, usize, usize)> = copies
            .iter()
            .filter(|(i, _)| *i <= j)
            .flat_map(|(_, c)| c.iter())
            .collect();
        if mine.is_empty() {
            continue;
        }
        for step in list.deferred().copies.iter() {
            let hit = match *step {
                Step::Copy(dst, src, len) => mine.iter().any(|&&(d, s, n)| {
                    overlaps(dst, len, d, n) || overlaps(src, len, d, n) || overlaps(dst, len, s, n)
                }),
                Step::Fill(_, src, len) => mine.iter().any(|&&(d, _, n)| overlaps(src, len, d, n)),
                _ => false,
            };
            over += u64::from(hit);
        }
    }
    crate::home_consts::add(crate::home_consts::C_STEP_OVER, over);
}

/// `crate::home_consts`' timing of a CPU step over class C: when it began,
/// microseconds of its move.
pub(super) struct HomeStep(pub(super) std::time::Instant, pub(super) u64);

impl HomeStep {
    pub(super) fn done(self, is_fill: bool, len: usize) {
        use crate::home_consts::{
            C_CPU, C_CPU_MOVE_US, C_CPU_US, C_FILL_BYTES, C_FILL_US, C_FILLS, add,
        };
        let us = self.0.elapsed().as_micros() as u64;
        if is_fill {
            add(C_FILLS, 1);
            add(C_FILL_BYTES, len as u64);
            add(C_FILL_US, us);
        } else {
            add(C_CPU, 1);
            add(C_CPU_US, us);
            add(C_CPU_MOVE_US, self.1);
        }
    }
}
