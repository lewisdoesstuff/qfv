//! Wave 15B (`VICTORY_VK_MEM_DENSE_OPT`): a dense per-section page table.
//!
//! Run 2044 / Wave 14A: the claim at each release renews ~1,270 pages a
//! call, nearly all of them card-owned and no-access since an earlier claim,
//! and each page cost two hash probes (the guard table's ~330-byte
//! `PageGuard` entries, ~17 MB for ~50k pages, and the ownership table's
//! ~2 MB map): ~170 ns a page in-game, nearly all of it cache misses. The
//! card base (`post[cbase]`) probes the ownership map once more per page.
//!
//! [`PageSlots`] keeps one small value per page in fixed chunks of
//! [`CHUNK`] pages, indexed by page number within a small per-section map.
//! The pages a claim names come sorted by (section, page), mostly in long
//! runs, so a batch ([`PageSlots::update_many`], [`PageSlots::get_many`])
//! makes one section look per run of pages of one section and then walks
//! the chunks in address order: a linear scan, no hash probe a page.
//!
//! Absent pages read as [`Slot::EMPTY`]; a chunk is allocated on the first
//! non-empty write into it and freed when its last non-empty slot empties,
//! and a section's entry goes with its last chunk, so the table holds only
//! the chunks with a non-empty page ([`PageSlots::bytes`]). Pages at or past
//! [`DENSE_PAGES`] in a section (no xmem section is that large; kept for
//! safety) live in a plain map instead.

use crate::fxhash::SwitchHashMap as HashMap;
use crate::{PhysPage, SectionId};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// A value per page: copyable, with an empty value absent pages read as.
pub(crate) trait Slot: Copy + PartialEq {
    const EMPTY: Self;
}

impl Slot for bool {
    const EMPTY: bool = false;
}

/// log2 of the pages a chunk holds.
pub(crate) const CHUNK_BITS: u32 = 6;
/// Pages a chunk holds (64: 4 MiB of a section).
pub(crate) const CHUNK: usize = 1 << CHUNK_BITS;
/// Pages of a section below this index are dense (2^22 pages: 256 GiB).
pub(crate) const DENSE_PAGES: u32 = 1 << 22;

struct Chunk<T> {
    /// Non-empty slots.
    live: u32,
    slots: [T; CHUNK],
}

struct Sect<T> {
    chunks: Vec<Option<Box<Chunk<T>>>>,
    /// Allocated chunks.
    held: usize,
}

impl<T> Default for Sect<T> {
    fn default() -> Self {
        Sect {
            chunks: Vec::new(),
            held: 0,
        }
    }
}

/// One value per page (see the module doc).
pub(crate) struct PageSlots<T: Slot> {
    sections: HashMap<SectionId, Sect<T>>,
    /// Pages at or past [`DENSE_PAGES`] (non-empty only).
    far: HashMap<PhysPage, T>,
    /// Non-empty pages.
    len: usize,
    /// Allocated chunks, all sections.
    chunks: usize,
}

impl<T: Slot> Default for PageSlots<T> {
    fn default() -> Self {
        PageSlots {
            sections: HashMap::default(),
            far: HashMap::default(),
            len: 0,
            chunks: 0,
        }
    }
}

#[inline]
fn split(page: u32) -> (usize, usize) {
    ((page >> CHUNK_BITS) as usize, page as usize & (CHUNK - 1))
}

impl<T: Slot> PageSlots<T> {
    /// Non-empty pages.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Bytes held (chunks, chunk directories, section and overflow maps;
    /// an estimate of the heap the table keeps).
    pub(crate) fn bytes(&self) -> usize {
        let dirs: usize = self
            .sections
            .values()
            .map(|s| s.chunks.capacity() * std::mem::size_of::<Option<Box<Chunk<T>>>>())
            .sum();
        self.chunks * std::mem::size_of::<Chunk<T>>()
            + dirs
            + self.sections.capacity() * (std::mem::size_of::<(SectionId, Sect<T>)>() + 1)
            + self.far.capacity() * (std::mem::size_of::<(PhysPage, T)>() + 1)
    }

    /// The page's value ([`Slot::EMPTY`] if none).
    #[inline]
    pub(crate) fn get(&self, p: PhysPage) -> T {
        if p.page >= DENSE_PAGES {
            return self.far.get(&p).copied().unwrap_or(T::EMPTY);
        }
        let Some(s) = self.sections.get(&p.section) else {
            return T::EMPTY;
        };
        let (c, i) = split(p.page);
        match s.chunks.get(c) {
            Some(Some(ch)) => ch.slots[i],
            _ => T::EMPTY,
        }
    }

    /// Sets the page's value; returns the old one.
    pub(crate) fn set(&mut self, p: PhysPage, v: T) -> T {
        let mut old = T::EMPTY;
        self.update_many(std::slice::from_ref(&p), |_, slot| {
            old = *slot;
            *slot = v;
        });
        old
    }

    /// `f(i, value)` for each of `pages` in order. One section look per run
    /// of pages of one section.
    pub(crate) fn get_many(&self, pages: &[PhysPage], mut f: impl FnMut(usize, T)) {
        let mut i = 0;
        while i < pages.len() {
            let s = pages[i].section;
            let mut j = i + 1;
            while j < pages.len() && pages[j].section == s {
                j += 1;
            }
            match self.sections.get(&s) {
                None => {
                    for (k, p) in pages.iter().enumerate().take(j).skip(i) {
                        if p.page >= DENSE_PAGES {
                            f(k, self.far.get(p).copied().unwrap_or(T::EMPTY));
                        } else {
                            f(k, T::EMPTY);
                        }
                    }
                }
                Some(sect) => {
                    for (k, p) in pages.iter().enumerate().take(j).skip(i) {
                        if p.page >= DENSE_PAGES {
                            f(k, self.far.get(p).copied().unwrap_or(T::EMPTY));
                            continue;
                        }
                        let (c, x) = split(p.page);
                        let v = match sect.chunks.get(c) {
                            Some(Some(ch)) => ch.slots[x],
                            _ => T::EMPTY,
                        };
                        f(k, v);
                    }
                }
            }
            i = j;
        }
    }

    /// `f(i, &mut value)` for each of `pages` in order (an absent page's
    /// value is [`Slot::EMPTY`] and is stored only if `f` makes it
    /// non-empty; a value `f` empties is dropped). A page named twice is
    /// seen twice, the second time with what the first call left. One
    /// section look per run of pages of one section.
    pub(crate) fn update_many(&mut self, pages: &[PhysPage], mut f: impl FnMut(usize, &mut T)) {
        let PageSlots {
            sections,
            far,
            len,
            chunks,
        } = self;
        let mut i = 0;
        while i < pages.len() {
            let s = pages[i].section;
            let mut j = i + 1;
            while j < pages.len() && pages[j].section == s {
                j += 1;
            }
            let mut sect_opt = sections.get_mut(&s);
            let mut made: Option<Sect<T>> = None;
            for (k, p) in pages.iter().enumerate().take(j).skip(i) {
                if p.page >= DENSE_PAGES {
                    let mut v = far.get(p).copied().unwrap_or(T::EMPTY);
                    let was = v != T::EMPTY;
                    f(k, &mut v);
                    let now = v != T::EMPTY;
                    if now {
                        far.insert(*p, v);
                    } else if was {
                        far.remove(p);
                    }
                    *len = *len + usize::from(now) - usize::from(was);
                    continue;
                }
                let (c, x) = split(p.page);
                let sect: &mut Sect<T> = match sect_opt.as_deref_mut() {
                    Some(st) => st,
                    None => made.get_or_insert_with(Sect::default),
                };
                match sect.chunks.get_mut(c) {
                    Some(Some(ch)) => {
                        let slot = &mut ch.slots[x];
                        let was = *slot != T::EMPTY;
                        f(k, slot);
                        let now = *slot != T::EMPTY;
                        if was != now {
                            if now {
                                ch.live += 1;
                                *len += 1;
                            } else {
                                ch.live -= 1;
                                *len -= 1;
                                if ch.live == 0 {
                                    sect.chunks[c] = None;
                                    sect.held -= 1;
                                    *chunks -= 1;
                                }
                            }
                        }
                    }
                    _ => {
                        let mut v = T::EMPTY;
                        f(k, &mut v);
                        if v != T::EMPTY {
                            if sect.chunks.len() <= c {
                                sect.chunks.resize_with(c + 1, || None);
                            }
                            let mut ch = Box::new(Chunk {
                                live: 1,
                                slots: [T::EMPTY; CHUNK],
                            });
                            ch.slots[x] = v;
                            sect.chunks[c] = Some(ch);
                            sect.held += 1;
                            *chunks += 1;
                            *len += 1;
                        }
                    }
                }
            }
            match (sect_opt, made) {
                (Some(st), _) => {
                    if st.held == 0 {
                        sections.remove(&s);
                    }
                }
                (None, Some(m)) => {
                    if m.held != 0 {
                        sections.insert(s, m);
                    }
                }
                (None, None) => {}
            }
            i = j;
        }
    }

    /// Forgets every page of section `s`; calls `f` with each non-empty one
    /// (in page order) before it goes.
    pub(crate) fn drop_section(&mut self, s: SectionId, mut f: impl FnMut(PhysPage, T)) {
        if let Some(sect) = self.sections.remove(&s) {
            for (c, ch) in sect.chunks.into_iter().enumerate() {
                let Some(ch) = ch else {
                    continue;
                };
                for (x, v) in ch.slots.iter().enumerate() {
                    if *v != T::EMPTY {
                        f(
                            PhysPage {
                                section: s,
                                page: ((c << CHUNK_BITS) | x) as u32,
                            },
                            *v,
                        );
                    }
                }
                self.len -= ch.live as usize;
                self.chunks -= 1;
            }
        }
        if !self.far.is_empty() {
            let gone: Vec<PhysPage> = self
                .far
                .keys()
                .filter(|p| p.section == s)
                .copied()
                .collect();
            for p in gone {
                if let Some(v) = self.far.remove(&p) {
                    f(p, v);
                    self.len -= 1;
                }
            }
        }
    }

    /// `f(page, value)` for every non-empty page (no order).
    pub(crate) fn for_each(&self, mut f: impl FnMut(PhysPage, T)) {
        for (&s, sect) in &self.sections {
            for (c, ch) in sect.chunks.iter().enumerate() {
                let Some(ch) = ch else {
                    continue;
                };
                for (x, v) in ch.slots.iter().enumerate() {
                    if *v != T::EMPTY {
                        f(
                            PhysPage {
                                section: s,
                                page: ((c << CHUNK_BITS) | x) as u32,
                            },
                            *v,
                        );
                    }
                }
            }
        }
        for (&p, &v) in &self.far {
            f(p, v);
        }
    }
}

/// `VICTORY_VK_MEM_DENSE_OPT` (Wave 15B; on unless `0`): the ownership
/// table keeps its pages in a [`PageSlots`] and the guard table answers the
/// claim's no-access look from its dense mirror. `=0` is f281021b9 (both
/// hash maps). Flips at run time ([`set_dense_opt`]: victory-gpu's A/B sets
/// it at each lap); the ownership table moves its pages over at its next
/// lock after a flip.
pub fn dense_opt_on() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(std::cell::Cell::get) {
        return v;
    }
    match DENSE_OPT_SET.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => dense_opt_env(),
    }
}

fn dense_opt_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_MEM_DENSE_OPT").map_or(true, |v| v.trim() != "0"))
}

/// 0: the environment decides; 1: off; 2: on.
static DENSE_OPT_SET: AtomicU8 = AtomicU8::new(0);

/// Sets [`dense_opt_on`] (the in-run A/B).
pub fn set_dense_opt(on: bool) {
    DENSE_OPT_SET.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: [`dense_opt_on`] on this thread only (`None`: as the process has
/// it), so tests that pick a form do not touch each other.
#[cfg(test)]
pub(crate) fn force_dense_here(v: Option<bool>) {
    FORCE.with(|f| f.set(v));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn pg(s: u32, page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(s),
            page,
        }
    }

    impl Slot for u32 {
        const EMPTY: u32 = 0;
    }

    /// A model check: random sets, batched updates and section drops agree
    /// with a BTreeMap, and the table frees every chunk it emptied.
    #[test]
    fn slots_match_a_map_and_free_what_empties() {
        let mut t: PageSlots<u32> = PageSlots::default();
        let mut m: BTreeMap<PhysPage, u32> = BTreeMap::new();
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut rnd = |n: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % u64::from(n)) as u32
        };
        for step in 0..20_000u32 {
            let s = rnd(4);
            let page = match rnd(10) {
                0 => DENSE_PAGES + rnd(5),
                1 => rnd(1 << 20),
                _ => rnd(300),
            };
            let p = pg(s, page);
            match rnd(6) {
                0 => {
                    let v = rnd(3);
                    let old = t.set(p, v);
                    let mo = if v == 0 { m.remove(&p) } else { m.insert(p, v) };
                    assert_eq!(old, mo.unwrap_or(0), "step {step}");
                }
                1 => {
                    let mut ps: Vec<PhysPage> = (0..rnd(40))
                        .map(|d| pg(s, page.saturating_add(d)))
                        .collect();
                    ps.push(pg(rnd(4), rnd(300)));
                    ps.push(ps[0]);
                    t.update_many(&ps, |_, v| *v = (*v + 1) % 3);
                    for p in &ps {
                        let v = (m.get(p).copied().unwrap_or(0) + 1) % 3;
                        if v == 0 {
                            m.remove(p);
                        } else {
                            m.insert(*p, v);
                        }
                    }
                }
                2 if rnd(50) == 0 => {
                    let mut seen = Vec::new();
                    t.drop_section(SectionId(s), |p, v| seen.push((p, v)));
                    let want: Vec<(PhysPage, u32)> = m
                        .iter()
                        .filter(|(p, _)| p.section.0 == s)
                        .map(|(p, v)| (*p, *v))
                        .collect();
                    seen.sort();
                    assert_eq!(seen, want);
                    m.retain(|p, _| p.section.0 != s);
                }
                _ => {
                    let ps: Vec<PhysPage> =
                        (0..rnd(20)).map(|d| pg(s, page.wrapping_add(d))).collect();
                    let mut got = Vec::new();
                    t.get_many(&ps, |i, v| got.push((i, v)));
                    for (i, v) in got {
                        assert_eq!(v, m.get(&ps[i]).copied().unwrap_or(0));
                    }
                    assert_eq!(t.get(p), m.get(&p).copied().unwrap_or(0));
                }
            }
            assert_eq!(t.len(), m.len());
        }
        let mut all = Vec::new();
        t.for_each(|p, v| all.push((p, v)));
        all.sort();
        assert_eq!(all, m.iter().map(|(p, v)| (*p, *v)).collect::<Vec<_>>());
        // Empty it: no chunk, no section is left.
        let keys: Vec<PhysPage> = m.keys().copied().collect();
        for p in keys {
            t.set(p, 0);
        }
        assert_eq!(t.len(), 0);
        assert_eq!(t.chunks, 0);
        assert!(t.sections.is_empty());
        assert!(t.far.is_empty());
    }

    #[test]
    fn bytes_follow_the_chunks_held() {
        let mut t: PageSlots<u32> = PageSlots::default();
        let base = t.bytes();
        let ps: Vec<PhysPage> = (0..1280).map(|i| pg(1, 5000 + i)).collect();
        t.update_many(&ps, |_, v| *v = 7);
        assert_eq!(t.len(), 1280);
        assert_eq!(t.chunks, 1280 / CHUNK + 1);
        assert!(t.bytes() > base);
        t.update_many(&ps, |_, v| *v = 0);
        assert_eq!((t.len(), t.chunks), (0, 0));
    }
}
