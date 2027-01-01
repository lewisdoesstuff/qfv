//! Wave 31: the page sync's scan (`VICTORY_VK_W31_DESC_OPT`, default on;
//! `=0`: [`super::sync_page_fast`] as c0273d4ff).
//!
//! WPR 2160 (c0273d4ff, house-pan, DLSS Performance): `sync_page_fast` was
//! the hottest function of our code (2.62% of `victory.exe` self, 8.8%
//! inclusive). Of ~62M records a 10 s it reads, ~35M are done at its top:
//! unchanged (~24M), not ours over a slot holding a descriptor (lazy, ~10M)
//! or over an empty one (~0.8M). Each of those still went through the whole
//! per-record prologue: the meta prefetch's bookkeeping, a look-ahead that
//! read the record four slots on and hashed it (a second time, as its own
//! iteration did again), the bounds checks of the handle, the page bytes,
//! the words and the meta, and a texture use stamp per view slot.
//!
//! [`scan`] does those records first, in one tight pass over the page's
//! bytes and metas (bounds checked once a page), and lists the others; the
//! sync's per-record path then runs over the list only, its look-ahead
//! aimed at the listed records (no hashing of records it would skip). The
//! records done here touch their own meta only (`seen`, read `tex` and
//! `kind`), so doing them ahead of the page's changed records leaves every
//! slot as the one pass did; consecutive unchanged slots naming the same
//! texture stamp it once (a stamp within an epoch is idempotent).
//!
//! Counted for the 10 s line `vk w31 desc (10 s)` ([`line()`]), with the TSC
//! cycles of the sync's pages by the switch's state, so a lap A/B
//! (`VICTORY_BENCH_AB=VICTORY_VK_W31_DESC_OPT`) reads both sides' cost a
//! record.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{META_AHEAD, Table, fingerprint, prefetch};

/// `VICTORY_VK_W31_DESC_OPT` (default on; `0`: off). Read once a page or a
/// call (`toggled!`: a lap A/B flips it).
#[inline]
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_W31_DESC_OPT", on)
}

/// Wave H2a: records a page's list holds — 2048 covers a full 64 KiB page of
/// 32-byte records (previously 256 fell back on ~15k 64 KiB pages / 10 s =
/// 33% of all descriptor slots).
pub(super) const LIST: usize = 2048;

/// How many listed records ahead the per-record path prefetches a listed
/// slot's heap shadow lines.
pub(super) const SHADOW_AHEAD: usize = 6;

/// Wave H12a: one changed record carried from [`scan`] into `sync_page_fast`,
/// keeping its already-decoded words and fingerprint so the per-record loop
/// does not re-slice `page_bytes`, re-hash `words`, or re-check `seen`/`empty`/`lazy`.
#[derive(Clone, Copy)]
pub(super) struct W31Item {
    pub slot: u32,
    pub words: [u32; 3],
    pub fp: u64,
}

/// What [`scan`] did with a page.
#[derive(Clone, Copy, Default)]
pub(super) struct Scanned {
    /// Records listed for the per-record path (in index order).
    pub n: usize,
    /// `[scanned_lo, scanned_hi)` are the slots whose `words`/`fp` were already
    /// decoded and filtered by [`scan`]; slots outside came from edge ranges
    /// and fall back to the full slice/bounds checks.
    pub scanned_lo: u32,
    pub scanned_hi: u32,
    pub unch: u64,
    pub empty: u64,
    pub lazy: u64,
    /// Texture use stamps made, and those left out as a repeat of the
    /// previous unchanged slot's texture.
    pub uses: u64,
    pub use_repeats: u64,
}

/// The sync's records `indices` of a page (`page_bytes` from title address
/// `from`, record `i` at `start + i * step`): the unchanged, empty and lazy
/// ones done (as `sync_page_fast`'s top does them), the rest listed in
/// `list` in index order. `None`: the page is not one this scans (the old
/// path takes it whole, nothing done).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn scan(
    t: &Table,
    page_bytes: &[u8],
    from: usize,
    start: u64,
    step: u64,
    indices: std::ops::Range<u64>,
    resid: bool,
    frame: u32,
    lazy: bool,
    list: &mut [MaybeUninit<W31Item>; LIST],
) -> Option<Scanned> {
    let step_us = usize::try_from(step).ok()?;
    if step_us < 12 || indices.end < indices.start {
        return None;
    }
    let all = usize::try_from(indices.end - indices.start).ok()?;
    if all > LIST || indices.end > u64::from(u32::MAX) {
        return None;
    }
    let from64 = from as u64;
    let len64 = page_bytes.len() as u64;
    // Records whose first byte lies before `from` (the old path skips them
    // uncounted), then those whole in the page bytes with a meta, then the
    // rest: the first and last go to the list as they are.
    let mut lo = indices.start;
    if start < from64 {
        lo = lo.max((from64 - start).div_ceil(step));
    }
    let lo = lo.min(indices.end);
    let last_start = from64.checked_add(len64)?.checked_sub(step);
    let hi = match last_start {
        Some(e) if e >= start => (e - start) / step + 1,
        _ => 0,
    };
    let hi = hi.min(indices.end).min(t.slots.len() as u64).max(lo);
    let mut out = Scanned {
        scanned_lo: lo as u32,
        scanned_hi: hi as u32,
        ..Scanned::default()
    };
    let mut push = |item: W31Item, n: &mut usize| {
        list[*n].write(item);
        *n += 1;
    };
    let mut n = 0usize;
    for i in indices.start..lo {
        push(
            W31Item {
                slot: i as u32,
                words: [0; 3],
                fp: 0,
            },
            &mut n,
        );
    }
    let cnt = usize::try_from(hi - lo).ok()?;
    if cnt != 0 {
        let off0 = usize::try_from(start + lo * step - from64).ok()?;
        let bytes = page_bytes.get(off0..off0 + cnt * step_us)?;
        let metas = t.slots.get(lo as usize..hi as usize)?;
        let tag = crate::descriptor::VIEW_TAG;
        let mut last_use = 0u32;
        for (k, (rec, meta)) in bytes.chunks_exact(step_us).zip(metas).enumerate() {
            // The metas `META_AHEAD` on, a line (four metas) at a time.
            if k & 3 == 0 {
                prefetch(metas.as_ptr().wrapping_add(k + META_AHEAD as usize));
            }
            let r: &[u8; 12] = rec[..12].try_into().ok()?;
            let w = [
                u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
                u32::from_le_bytes([r[8], r[9], r[10], r[11]]),
            ];
            let fp = fingerprint(w);
            if meta.seen.load(Relaxed) == fp {
                // A slot left lazily under words not of ours stamps nothing.
                if resid && w[0] == tag {
                    let id = meta.tex.load(Relaxed);
                    if id != 0 {
                        if id != last_use {
                            crate::vk_tex::note_use(victory_mem::TextureId(id), frame);
                            last_use = id;
                            out.uses += 1;
                        } else {
                            out.use_repeats += 1;
                        }
                    }
                }
                out.unch += 1;
                continue;
            }
            if w[0] != tag {
                // Over an empty slot: nothing to write.
                if meta.kind.load(Relaxed) == 0 {
                    meta.seen.store(fp, Relaxed);
                    out.empty += 1;
                    continue;
                }
                // vk-desc-micro-opt's lazy path: nonzero words not of ours
                // leave the slot's descriptor as it is.
                if lazy && w != [0; 3] {
                    meta.seen.store(fp, Relaxed);
                    out.lazy += 1;
                    continue;
                }
            }
            push(
                W31Item {
                    slot: (lo + k as u64) as u32,
                    words: w,
                    fp,
                },
                &mut n,
            );
        }
    }
    for i in hi..indices.end {
        push(
            W31Item {
                slot: i as u32,
                words: [0; 3],
                fp: 0,
            },
            &mut n,
        );
    }
    out.n = n;
    Some(out)
}

// ---- the 10 s line ----------------------------------------------------------

/// [`line()`]'s counters.
pub(super) const PAGES_ON: usize = 0;
pub(super) const PAGES_OFF: usize = 1;
pub(super) const CYC_ON: usize = 2;
pub(super) const CYC_OFF: usize = 3;
pub(super) const SLOTS_ON: usize = 4;
pub(super) const SLOTS_OFF: usize = 5;
pub(super) const UNCH: usize = 6;
pub(super) const EMPTY: usize = 7;
pub(super) const LAZY: usize = 8;
pub(super) const LISTED: usize = 9;
pub(super) const USES: usize = 10;
pub(super) const USE_REPEATS: usize = 11;
pub(super) const FALLBACK: usize = 12;
const N: usize = 13;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

std::thread_local! {
    static HERE: std::cell::Cell<([u64; N], u32)> = const { std::cell::Cell::new(([0; N], 0)) };
}

/// Adds a page's counts (this thread's sums reach the shared ones every
/// 64 pages: no shared line written a page).
#[inline]
pub(super) fn add(page: &[(usize, u64)]) {
    let _ = HERE.try_with(|c| {
        let (mut acc, mut n) = c.get();
        for &(i, v) in page {
            acc[i] += v;
        }
        n += 1;
        if n >= 64 {
            for (g, a) in COUNTS.iter().zip(&mut acc) {
                let v = std::mem::take(a);
                if v != 0 {
                    g.fetch_add(v, Relaxed);
                }
            }
            n = 0;
        }
        c.set((acc, n));
    });
}

/// The 10 s line's text (taken: the counters restart), or `None` when no
/// page was synced since the last one.
pub(crate) fn line() -> Option<String> {
    let v: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let heap = victory_vk::desc::heap::w31_take();
    if v[PAGES_ON] + v[PAGES_OFF] == 0 && heap.iter().all(|&x| x == 0) {
        return None;
    }
    let per = |cyc: u64, n: u64| if n == 0 { 0.0 } else { cyc as f64 / n as f64 };
    Some(format!(
        "on={} pages=on:{}/off:{} cyc_per_page=on:{:.0}/off:{:.0} cyc_per_slot=on:{:.1}/off:{:.1} slots=on:{}/off:{} scan=[unch={} empty={} lazy={} listed={} fallback_pages={}] use_stamps=[made={} repeats_skipped={}] heap=[{}]",
        u8::from(on()),
        v[PAGES_ON],
        v[PAGES_OFF],
        per(v[CYC_ON], v[PAGES_ON]),
        per(v[CYC_OFF], v[PAGES_OFF]),
        per(v[CYC_ON], v[SLOTS_ON]),
        per(v[CYC_OFF], v[SLOTS_OFF]),
        v[SLOTS_ON],
        v[SLOTS_OFF],
        v[UNCH],
        v[EMPTY],
        v[LAZY],
        v[LISTED],
        v[FALLBACK],
        v[USES],
        v[USE_REPEATS],
        victory_vk::desc::heap::W31_NAMES
            .iter()
            .zip(heap)
            .map(|(n, x)| format!("{n}={x}"))
            .collect::<Vec<_>>()
            .join(" "),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vkdesc::SlotMeta;
    use std::sync::atomic::{AtomicU8, AtomicU32};

    const TAG: u32 = crate::descriptor::VIEW_TAG;

    /// xorshift64*: the tests' own numbers (no crate).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn table(n: usize) -> Table {
        Table {
            slots: (0..n)
                .map(|_| SlotMeta {
                    seen: AtomicU64::new(0),
                    tex: AtomicU32::new(0),
                    kind: AtomicU8::new(0),
                })
                .collect(),
            plain_img: (0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    fn copy_of(t: &Table) -> Table {
        Table {
            slots: t
                .slots
                .iter()
                .map(|m| SlotMeta {
                    seen: AtomicU64::new(m.seen.load(Relaxed)),
                    tex: AtomicU32::new(m.tex.load(Relaxed)),
                    kind: AtomicU8::new(m.kind.load(Relaxed)),
                })
                .collect(),
            plain_img: t
                .plain_img
                .iter()
                .map(|w| AtomicU64::new(w.load(Relaxed)))
                .collect(),
        }
    }

    /// What `sync_page_fast`'s top did with a record before Wave 31.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Old {
        /// Done at the top: unchanged, empty, lazy.
        Unch,
        Empty,
        Lazy,
        /// Anything else: skipped uncounted (outside the bytes), refused (no
        /// meta), or on to the rest of the loop. The scan lists these.
        Rest,
    }

    /// The pre-Wave-31 top of `sync_page_fast`'s loop for one record, on
    /// `t` (as c0273d4ff, views: `samplers` false). Also returns the
    /// texture it would stamp a use of.
    #[allow(clippy::too_many_arguments)]
    fn old_top(
        t: &Table,
        page: &[u8],
        from: usize,
        start: u64,
        step: u64,
        index: u64,
        resid: bool,
        lazy: bool,
    ) -> (Old, Option<u32>) {
        let handle = start + index * step;
        let Some(off) = (handle as usize).checked_sub(from) else {
            return (Old::Rest, None);
        };
        let Some(record) = page.get(off..off + step as usize) else {
            return (Old::Rest, None);
        };
        let Some(words) = super::super::words_of(record) else {
            return (Old::Unch, None);
        };
        let Some(meta) = t.slots.get(index as usize) else {
            return (Old::Rest, None);
        };
        let fp = fingerprint(words);
        if meta.seen.load(Relaxed) == fp {
            let mut stamp = None;
            if resid && words[0] == TAG {
                let id = meta.tex.load(Relaxed);
                if id != 0 {
                    stamp = Some(id);
                }
            }
            return (Old::Unch, stamp);
        }
        if words[0] != TAG && meta.kind.load(Relaxed) == 0 {
            meta.seen.store(fp, Relaxed);
            return (Old::Empty, None);
        }
        if lazy && words[0] != TAG && words != [0; 3] {
            meta.seen.store(fp, Relaxed);
            return (Old::Lazy, None);
        }
        (Old::Rest, None)
    }

    /// A random page: records from a small alphabet (zero, ours, not ours),
    /// metas that saw some of them, with kinds and textures.
    struct Case {
        t: Table,
        page: Vec<u8>,
        from: usize,
        start: u64,
        step: u64,
        indices: std::ops::Range<u64>,
        resid: bool,
        lazy: bool,
    }

    fn case(r: &mut Rng) -> Case {
        let step = [32u64, 16, 12, 24][r.below(4) as usize];
        // The heap's first record at `start`; the page's bytes from `from`
        // (aligned or not to a record), its length not always whole records.
        let start = 0x10_0000u64 + r.below(4) * 4;
        let first = r.below(40);
        let skew = r.below(3) as i64 - 1; // the page starts before, at, or after a record
        let from = (start as i64 + (first * step) as i64 + skew * r.below(step) as i64) as usize;
        let len = (r.below(4096) + 1) as usize;
        let mut page = vec![0u8; len];
        let alphabet: Vec<[u32; 3]> = (0..12)
            .map(|k| match k % 4 {
                0 => [0, 0, 0],
                1 | 2 => [TAG, r.below(64) as u32, (r.below(4) as u32) << 30 | 1],
                _ => [r.next() as u32 | 1, r.next() as u32, r.next() as u32],
            })
            .collect();
        for chunk in page.chunks_mut(4) {
            let w = alphabet[r.below(alphabet.len() as u64) as usize][r.below(3) as usize];
            let b = w.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
        // Whole records written over the bytes, so most parse as one.
        let n_rec = len as u64 / step + 2;
        for i in 0..n_rec {
            let h = start + (first + i) * step;
            let Some(off) = (h as usize).checked_sub(from) else {
                continue;
            };
            let w = alphabet[r.below(alphabet.len() as u64) as usize];
            for (j, x) in w.iter().enumerate() {
                for (k, b) in x.to_le_bytes().iter().enumerate() {
                    if let Some(p) = page.get_mut(off + j * 4 + k) {
                        *p = *b;
                    }
                }
            }
        }
        let lo = first.saturating_sub(r.below(3));
        let hi = first + n_rec + r.below(3);
        let metas = (lo + r.below(hi - lo + 1)) as usize + r.below(2) as usize * 4096;
        let t = table(metas);
        // Metas: some saw their record, some hold a kind, some a texture.
        for (i, m) in t.slots.iter().enumerate() {
            let h = start + i as u64 * step;
            let words = (h as usize)
                .checked_sub(from)
                .and_then(|off| page.get(off..off + 12))
                .and_then(super::super::words_of);
            if let Some(w) = words
                && r.below(2) == 0
            {
                m.seen.store(fingerprint(w), Relaxed);
            } else {
                m.seen.store(r.next(), Relaxed);
            }
            if r.below(3) != 0 {
                t.set_kind(i as u32, r.below(8) as u8, Relaxed);
            }
            if r.below(2) == 0 {
                m.tex.store(1 + r.below(3) as u32, Relaxed);
            }
        }
        Case {
            t,
            page,
            from,
            start,
            step,
            indices: lo..hi,
            resid: r.below(2) == 0,
            lazy: r.below(2) == 0,
        }
    }

    // The scan leaves every meta as the old loop's top did, does the same
    // records (counted alike), and lists exactly the others, in order; its
    // use stamps are the old ones less repeats of the texture just stamped.
    #[test]
    fn vk_cpu_w31_scan_is_the_old_loops_top() {
        let mut r = Rng(0x5EED_0031_DE5C_0001);
        let mut scanned_pages = 0;
        for round in 0..4000 {
            let c = case(&mut r);
            let old_t = copy_of(&c.t);
            let mut want_list = Vec::new();
            let mut want = [0u64; 3];
            let mut stamps = Vec::new();
            for i in c.indices.clone() {
                let (what, stamp) =
                    old_top(&old_t, &c.page, c.from, c.start, c.step, i, c.resid, c.lazy);
                match what {
                    Old::Unch => want[0] += 1,
                    Old::Empty => want[1] += 1,
                    Old::Lazy => want[2] += 1,
                    Old::Rest => want_list.push(i as u32),
                }
                stamps.extend(stamp);
            }
            let mut list = [const { MaybeUninit::<W31Item>::uninit() }; LIST];
            let got = scan(
                &c.t,
                &c.page,
                c.from,
                c.start,
                c.step,
                c.indices.clone(),
                c.resid,
                0,
                c.lazy,
                &mut list,
            );
            let Some(got) = got else {
                // Only a page the scan does not take: the old path has it.
                assert!(
                    c.step < 12 || c.indices.end - c.indices.start > LIST as u64,
                    "round {round}: a page the scan should take"
                );
                continue;
            };
            scanned_pages += 1;
            // SAFETY: the scan wrote the first `got.n` entries.
            let listed: Vec<u32> = (0..got.n)
                .map(|k| unsafe { list[k].assume_init() }.slot)
                .collect();
            assert_eq!(listed, want_list, "round {round}: listed records");
            assert_eq!(
                [got.unch, got.empty, got.lazy],
                want,
                "round {round}: records done"
            );
            for (i, (a, b)) in c.t.slots.iter().zip(old_t.slots.iter()).enumerate() {
                assert_eq!(
                    (
                        a.seen.load(Relaxed),
                        a.kind.load(Relaxed),
                        a.tex.load(Relaxed)
                    ),
                    (
                        b.seen.load(Relaxed),
                        b.kind.load(Relaxed),
                        b.tex.load(Relaxed)
                    ),
                    "round {round}: meta {i}"
                );
            }
            let repeats = stamps.windows(2).filter(|w| w[0] == w[1]).count() as u64;
            assert_eq!(
                got.uses + got.use_repeats,
                stamps.len() as u64,
                "round {round}"
            );
            assert_eq!(got.use_repeats, repeats, "round {round}: repeats");
        }
        assert!(scanned_pages > 3000, "the scan took {scanned_pages} pages");
    }

    // Many threads scanning the same pages at once (two sync workers on a
    // page, a title thread's mirror between): every meta ends as the
    // sequential scan leaves it, and each thread's list is a subset of the
    // sequential one (a record another thread did first is done).
    #[test]
    fn vk_cpu_w31_concurrent_scans_agree_with_one() {
        let mut r = Rng(0x5EED_0031_DE5C_0002);
        for round in 0..200 {
            let c = case(&mut r);
            if c.step < 12 || c.indices.end - c.indices.start > LIST as u64 {
                continue;
            }
            let one = copy_of(&c.t);
            let mut list = [const { MaybeUninit::<W31Item>::uninit() }; LIST];
            let seq = scan(
                &one,
                &c.page,
                c.from,
                c.start,
                c.step,
                c.indices.clone(),
                false,
                0,
                c.lazy,
                &mut list,
            )
            .expect("a page the scan takes");
            // SAFETY: as above.
            let seq_list: Vec<u32> = (0..seq.n)
                .map(|k| unsafe { list[k].assume_init() }.slot)
                .collect();
            let lists: Vec<Vec<u32>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..4)
                    .map(|_| {
                        s.spawn(|| {
                            let mut list = [const { MaybeUninit::<W31Item>::uninit() }; LIST];
                            let got = scan(
                                &c.t,
                                &c.page,
                                c.from,
                                c.start,
                                c.step,
                                c.indices.clone(),
                                false,
                                0,
                                c.lazy,
                                &mut list,
                            )
                            .expect("a page the scan takes");
                            // SAFETY: as above.
                            (0..got.n)
                                .map(|k| unsafe { list[k].assume_init() }.slot)
                                .collect()
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for l in &lists {
                assert!(
                    l.iter().all(|i| seq_list.contains(i)),
                    "round {round}: a listed record the sequential scan did"
                );
            }
            for (i, (a, b)) in c.t.slots.iter().zip(one.slots.iter()).enumerate() {
                assert_eq!(
                    a.seen.load(Relaxed),
                    b.seen.load(Relaxed),
                    "round {round}: meta {i}"
                );
            }
        }
    }

    // The switch is on unless set to 0 (toggled!, as its line says).
    #[test]
    fn vk_cpu_w31_switch_defaults_on() {
        if std::env::var_os("VICTORY_VK_W31_DESC_OPT").is_none() {
            assert!(on());
        }
    }
}
