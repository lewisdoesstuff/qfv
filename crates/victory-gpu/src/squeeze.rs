//! The address-space squeeze (review3 §5 X1, `review3/squeeze/`): a
//! CPU-visible heap's `Map()` pointer lands where we choose. While the heap
//! is made and mapped, every other free range of the address space that
//! could hold it is reserved (and the pieces beside the chosen hole,
//! however small), so the only place left for the mapping is the hole.
//! The reservations go once the mapping exists.
//!
//! The driver sub-allocates small heaps (under 48 MiB on the 5070 Ti) from
//! bigger blocks, which can't be placed; and a heap made right after an
//! equal one was freed can take the freed one's old address, so a heap that
//! landed elsewhere is kept aside and another made (1–3 tries in X1).

use std::ffi::c_void;
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
    VirtualFree, VirtualQuery,
};

const TOP: usize = 0x7FFF_FFFE_0000;
const GRAIN: usize = 0x1_0000;

/// Free ranges of the user address space in `[from, to)`, 64 KiB aligned.
pub(crate) fn free_ranges(from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    while at < to {
        // SAFETY: a plain query into a structure of ours.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(at, crate::vram_home::Ask::Query);
        // SAFETY: as above.
        let got = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.RegionSize == 0 {
            break;
        }
        let base = info.BaseAddress as usize;
        let end = base.saturating_add(info.RegionSize).min(to);
        if info.State == MEM_FREE {
            let b = (base + GRAIN - 1) & !(GRAIN - 1);
            let e = end & !(GRAIN - 1);
            if e > b {
                out.push((b, e - b));
            }
        }
        at = base.saturating_add(info.RegionSize);
    }
    out
}

/// Reserves `[base, base + size)`, halving on refusal (another thread may
/// have taken part of it since the query).
fn reserve(base: usize, size: usize, least: usize, kept: &mut Vec<usize>) {
    if size < least.max(GRAIN) {
        return;
    }
    // SAFETY: reserving free address space with no access.
    let p = unsafe { VirtualAlloc(base as *const c_void, size, MEM_RESERVE, PAGE_NOACCESS) };
    if !p.is_null() {
        kept.push(p as usize);
        return;
    }
    if size <= GRAIN {
        return;
    }
    let half = (size / 2).next_multiple_of(GRAIN);
    if half >= size {
        return;
    }
    reserve(base, half, least, kept);
    reserve(base + half, size - half, least, kept);
}

/// Reservations made by [`squeeze`], released when dropped.
pub(crate) struct Squeezed {
    kept: Vec<usize>,
    /// Free ranges looked at.
    pub(crate) ranges: usize,
}

impl Squeezed {
    pub(crate) fn reservations(&self) -> usize {
        self.kept.len()
    }
}

impl Drop for Squeezed {
    fn drop(&mut self) {
        for &p in &self.kept {
            // SAFETY: ours, reserved by `squeeze`.
            unsafe { VirtualFree(p as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

/// Reserves every free range that could hold `least` bytes, except the
/// hole `[at, at + len)`; the pieces beside the hole are reserved whatever
/// their size (else the mapping could start just before it).
pub(crate) fn squeeze(at: usize, len: usize, least: usize) -> Squeezed {
    squeeze_sparing(at, len, least, 0)
}

/// [`squeeze`], leaving `spare` bytes (less than `len`) free at the start of
/// the first free range away from the hole that has room for them: too
/// small for the mapping, room for whatever else needs some while it is
/// made (the first placement's stall, J4).
pub(crate) fn squeeze_sparing(at: usize, len: usize, least: usize, spare: usize) -> Squeezed {
    let mut spare = spare.next_multiple_of(GRAIN);
    let mut kept = Vec::new();
    let mut ranges = 0;
    let (hb, he) = (at, at + len);
    for (b, s) in free_ranges(GRAIN, TOP) {
        let e = b + s;
        let holds_hole = hb < e && he > b;
        if s < least && !holds_hole {
            continue;
        }
        ranges += 1;
        if !holds_hole {
            if spare > 0 && s > spare + GRAIN {
                reserve(b + spare, s - spare, GRAIN, &mut kept);
                spare = 0;
            } else {
                reserve(b, s, least, &mut kept);
            }
        } else {
            if hb > b {
                reserve(b, hb - b, GRAIN, &mut kept);
            }
            if e > he {
                reserve(he, e - he, GRAIN, &mut kept);
            }
        }
    }
    Squeezed { kept, ranges }
}

/// A free, 2 MiB-aligned address in `[from, to)` with room for `len` bytes
/// and 4 MiB around it (so the hole is cut out of a larger free range).
pub(crate) fn target(len: usize, from: usize, to: usize) -> Option<usize> {
    const ALIGN: usize = 2 << 20;
    free_ranges(from, to).into_iter().find_map(|(b, s)| {
        let t = b.next_multiple_of(ALIGN) + ALIGN;
        (t + len + (4 << 20) <= b + s).then_some(t)
    })
}

/// Makes something mapped (`make`, returning it and its CPU address) at
/// `at` for `len` bytes: inside a squeeze, with up to `tries` attempts, a
/// result that landed elsewhere kept aside until the end (its address stays
/// taken). The squeeze is released before this returns. The result, if
/// placed; the attempts used; the reservations the squeeze made.
pub(crate) fn placed<T>(
    at: usize,
    len: usize,
    tries: usize,
    make: impl FnMut() -> Option<(T, usize)>,
) -> (Option<T>, usize, usize) {
    placed_sparing(at, len, 0, tries, make)
}

/// [`placed`] with [`squeeze_sparing`]'s `spare`.
pub(crate) fn placed_sparing<T>(
    at: usize,
    len: usize,
    spare: usize,
    tries: usize,
    mut make: impl FnMut() -> Option<(T, usize)>,
) -> (Option<T>, usize, usize) {
    let squeezed = squeeze_sparing(at, len, len, spare.min(len.saturating_sub(GRAIN)));
    let reservations = squeezed.reservations();
    let mut aside = Vec::new();
    let mut used = 0;
    let mut got = None;
    while used < tries {
        used += 1;
        match make() {
            Some((x, p)) if p == at => {
                got = Some(x);
                break;
            }
            Some((x, _)) => aside.push(x),
            None => break,
        }
    }
    drop(squeezed);
    drop(aside);
    (got, used, reservations)
}
