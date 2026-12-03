//! CPU watches (WP-M19; owner vk-mem): which bytes of a title range the
//! title's own threads wrote, for a range the kernel's write watch can't
//! cover (class B: section views of physical pages).
//!
//! **Why.** The title writes D3D12 descriptor records straight into its
//! shader-visible heaps (1,300–14,400 32-byte slots a frame, no API call).
//! The heaps sit in class B memory, which can't be kernel write-watched, so
//! under vk nothing saw those writes and the descriptor mirror never learned
//! of them (rung 1: black scene, device loss). The consumer
//! (`descriptor::sync_heaps_vk`) asks `Engine::take_cpu_writes` at each
//! `ExecuteCommandLists` which 4 KiB units changed.
//!
//! **How.** A watch is a title range cut into 4 KiB units. Its physical
//! pages (resolved through the page table) are write-guarded through the
//! protector as the guard table guards CPU-owned backed pages, but they are
//! never backed and never pushed. A write faults into `Engine::on_touch`;
//! the table finds the page in a watch ([`Hit::Watched`](super::Hit)), opens
//! the unit and puts it in the watch's dirty set (not the write log).
//!
//! **A take** (`Engine::take_cpu_writes`) reports the dirty units as title
//! ranges (adjacent units merged, clipped to the watched range) and re-arms
//! them, with the hot-unit rules:
//! - A unit dirty in [`WATCH_HOT_STREAK`] consecutive takes is **hot**: it
//!   stays open, so a ring that is written every frame costs no faults.
//! - Every take hashes every open (hot) unit (4 KiB, the guard table's hash)
//!   and reports it only if the hash changed. A write of the same bytes is
//!   not a change.
//! - A hot unit unchanged for [`WATCH_IDLE_TAKES`] takes is re-guarded. The
//!   re-guard is followed by a second hash: a store that lands between the
//!   first hash and the new protection is reported by that take, not lost.
//!
//! **No lost write.** The consumer reads the bytes after the take returns.
//! Every store, for its unit, is either (1) before the unit's re-arm (or the
//! second hash of a re-guard) in this take, so the consumer's read sees it,
//! or (2) after it: the unit faults (it is armed) and is dirty for the next
//! take, or the unit is still open (hot) and its hash changes at the next
//! take. A fault racing a take is recorded under the engine's protect lock,
//! so it is in this take's drain or in the next one's.
//!
//! **Remaps.** The watch follows the title address, not the physical page:
//! `Engine::map`/`unmap` of a 64 KiB page under a watch re-resolve it
//! ([`GuardTable::watch_remap`]): the new page is guarded, the old one is let
//! go, and the units there are dirty once (their bytes are new).
//!
//! **The card.** A watched page is not expected to be backed or claimed. If
//! it is, the table counts it (`claimed`) and keeps both jobs: the card
//! path guards and pushes as for any backed page, and a write to a watched
//! unit is also recorded in the watch.
//!
//! **State.** Each unit has flags (dirty, open, hot, hashed), its last hash,
//! the take it was last dirty in and two small counters. `armed` of the
//! page's `PageGuard` is the OS truth of every unit; a watched unit is open
//! (`OPEN`) exactly when its `armed` bit is clear on a write-guarded page
//! (`rearmed` keeps the two together when another path arms a unit).
//!
//! **Locks.** `watch`, `unwatch` and a take run on title threads with no
//! backend lock. They take only the engine's `protect` lock and the guard
//! table's lock, in the existing order (xmem `PHYSICAL` → engine `protect`
//! → this table; xmem's view list is taken inside the protector, last). A
//! take holds them per chunk of [`CHUNK`] units, never across hashing: the
//! page bytes (`PageBytes`) are read with no engine lock held.

use std::collections::HashMap;

use super::{
    ALL, GuardOp, GuardTable, Inner, PageGuard, Protect, UNIT, clear_hot, merge_ops, set_protect,
};
use crate::page::PageTable;
use crate::{PAGE, PhysPage, Range, SectionId};

/// A unit dirty in this many consecutive takes stays open (hot).
pub const WATCH_HOT_STREAK: u8 = 2;
/// An open unit unchanged for this many takes is re-guarded.
pub const WATCH_IDLE_TAKES: u8 = 8;
/// Units a take handles per hold of the engine's protect lock.
const CHUNK: usize = 128;

const U64: u64 = UNIT as u64;
const PAGE64: u64 = PAGE;

/// Written (faulted) since the last take.
const DIRTY: u8 = 1;
/// Not write-guarded at the OS.
const OPEN: u8 = 2;
/// Open across takes (hashed at each).
const HOT: u8 = 4;
/// `Unit::hash` is the hash of the bytes as of the last look.
const HASHED: u8 = 8;

/// Exact counters of the CPU watches (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuWatchCounters {
    /// Watches now.
    pub watches: u64,
    /// Units in watches now.
    pub watched_units: u64,
    /// Of those, units with no page mapped now.
    pub unmapped_units: u64,
    /// Write faults on watched units.
    pub faults: u64,
    /// Write faults on the other units of a watched page (opened, nothing
    /// recorded).
    pub collateral_faults: u64,
    /// Hot units now (open across takes).
    pub hot_units: u64,
    /// Bytes hashed by takes.
    pub hashed_bytes: u64,
    /// Takes.
    pub takes: u64,
    /// Units reported by takes (a unit reported twice counts twice).
    pub reported_units: u64,
    /// Times the card touched a watched page (backed it or claimed it).
    pub claimed: u64,
    /// Maps and unmaps that changed a page under a watch.
    pub remaps: u64,
}

/// Exact counters of the texture-source guards (WP-M20b; the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexSourceCounters {
    /// Textures guarded now.
    pub live: u64,
    /// Registrations made (a texture registered again counts again).
    pub registered: u64,
    /// Registrations refused: the range is not class B memory (the kernel's
    /// write watch covers it, or nothing does).
    pub refused: u64,
    /// Guarded units now, and of those the units with no page mapped now.
    pub units: u64,
    pub unmapped_units: u64,
    /// Physical pages under a texture guard now.
    pub pages_guarded: u64,
    /// Write faults on guarded units.
    pub faults: u64,
    /// Of those, faults at bytes outside the texture's exact range (the other
    /// object's share of a boundary unit). The texture is marked all the
    /// same: the unit opens, so a later store of the texture's own in it
    /// would not fault.
    pub collateral_faults: u64,
    /// Marks the faults queued: one `(texture, range)` for each guard that
    /// heard a fault.
    pub marked: u64,
    /// Units the faults opened (the faulting unit and the rest of its page's
    /// units in the same guard; see the module doc).
    pub units_opened: u64,
    /// `rearm_texture_source` calls on a registered texture, and of those the
    /// calls that guarded at least one unit again; the units guarded again.
    pub rearm_calls: u64,
    pub rearms: u64,
    pub rearmed_units: u64,
    /// Maps and unmaps that changed a page under a texture guard.
    pub remaps: u64,
}

#[derive(Clone, Copy, Default)]
struct Unit {
    hash: u64,
    /// The take (`Watch::takes`) this unit was last dirty in.
    last: u32,
    flags: u8,
    /// Consecutive takes dirty, ending at `last`.
    streak: u8,
    /// Takes unchanged while hot.
    idle: u8,
}

/// The unit forgets what it knew of its bytes and of its state at the OS
/// (its page changed or went); a pending `DIRTY` stays.
fn reset(u: &mut Unit) {
    u.flags &= DIRTY;
    u.idle = 0;
    u.streak = 0;
}

/// Where a 64 KiB virtual page falls in a watch.
#[derive(Clone, Copy)]
struct Span {
    /// Index of the first watched unit of the page.
    first: usize,
    /// Its bit in the page's unit masks.
    bit: u32,
    /// Units of the page in the watch.
    n: u32,
}

impl Span {
    fn mask(&self) -> u16 {
        (((1u32 << self.n) - 1) << self.bit) as u16
    }
}

struct Watch {
    /// As asked (reports are clipped to it).
    range: Range,
    /// First byte of unit 0, and one past the last unit.
    start: u64,
    end: u64,
    /// Start of the 64 KiB virtual page `pages[0]` is.
    first_page: u64,
    units: Vec<Unit>,
    /// The physical page at each 64 KiB virtual page of the watch.
    pages: Vec<Option<PhysPage>>,
    /// Dirty units, each once (capacity for all, so a fault never allocates).
    dirty: Vec<u32>,
    /// Hot units (may hold stale ones; cleaned by `GuardTable::watch_hot`).
    hot: Vec<u32>,
    takes: u32,
    /// Bumped when a page under the watch changes (hashes in flight are
    /// stale).
    epoch: u32,
}

impl Watch {
    fn span(&self, va: u64) -> Option<Span> {
        let lo = va.max(self.start);
        let hi = (va + PAGE64).min(self.end);
        (lo < hi).then(|| Span {
            first: ((lo - self.start) / U64) as usize,
            bit: ((lo - va) / U64) as u32,
            n: ((hi - lo) / U64) as u32,
        })
    }

    /// The page of unit `i`, its byte offset in it, and its bit.
    fn locate(&self, i: usize) -> Option<(PhysPage, u32, u16)> {
        let va = self.start + i as u64 * U64;
        let j = ((va - self.first_page) / PAGE64) as usize;
        let page = (*self.pages.get(j)?)?;
        let off = (va & (PAGE64 - 1)) as u32;
        Some((page, off, 1u16 << (off / UNIT)))
    }

    fn mark_dirty(&mut self, i: usize) {
        let u = &mut self.units[i];
        if u.flags & DIRTY == 0 {
            u.flags |= DIRTY;
            self.dirty.push(i as u32);
        }
    }
}

#[derive(Clone, Copy)]
struct Link {
    watch: u32,
    /// The virtual page the physical page shows at.
    va: u64,
}

#[derive(Default)]
pub(super) struct WatchSet {
    next: u32,
    watches: HashMap<u32, Watch>,
    /// The watches each physical page shows in.
    links: HashMap<PhysPage, Vec<Link>>,
    /// The running counters (the gauges are filled in on read).
    pub(super) c: CpuWatchCounters,
}

impl WatchSet {
    /// A write fault at `offset` of `page`: the watched unit opens and is
    /// dirty. Allocates nothing.
    pub(super) fn fault(&mut self, page: PhysPage, offset: u32) {
        let Some(links) = self.links.get(&page) else {
            return;
        };
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let va = l.va + u64::from(offset / UNIT) * U64;
            if va < w.start || va >= w.end {
                continue;
            }
            let i = ((va - w.start) / U64) as usize;
            w.units[i].flags |= OPEN;
            w.mark_dirty(i);
            self.c.faults += 1;
        }
    }

    /// Units `mask` of `page` were armed by someone else (a push's re-arm,
    /// a fetch, a new backing): they are not open any more.
    pub(super) fn rearmed(&mut self, page: PhysPage, mask: u16) {
        if self.links.is_empty() {
            return;
        }
        let Some(links) = self.links.get(&page) else {
            return;
        };
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let m = mask & s.mask();
            for k in 0..s.n {
                if m & (1 << (s.bit + k)) != 0 {
                    w.units[s.first + k as usize].flags &= !OPEN;
                }
            }
        }
    }

    /// The units of `page` any watch covers.
    fn watched_mask(&self, page: PhysPage) -> u16 {
        self.links.get(&page).map_or(0, |ls| {
            ls.iter()
                .filter_map(|l| self.watches.get(&l.watch)?.span(l.va))
                .fold(0, |m, s| m | s.mask())
        })
    }

    /// `page` is gone from every watch: they have no page there now.
    pub(super) fn unlink_page(&mut self, page: PhysPage) {
        let Some(links) = self.links.remove(&page) else {
            return;
        };
        for l in links {
            let Some(w) = self.watches.get_mut(&l.watch) else {
                continue;
            };
            let Some(s) = w.span(l.va) else {
                continue;
            };
            let j = ((l.va - w.first_page) / PAGE64) as usize;
            if w.pages[j] == Some(page) {
                w.pages[j] = None;
                w.epoch = w.epoch.wrapping_add(1);
                for k in 0..s.n as usize {
                    reset(&mut w.units[s.first + k]);
                }
            }
        }
    }
}

impl Inner {
    /// A page `mask` of whose units a watch now covers: guards them (a
    /// watch-only page is made write-guarded; a card page is armed). Pushes
    /// the OS change to `ops`.
    fn watch_guard(&mut self, page: PhysPage, mask: u16, ops: &mut Vec<GuardOp>) {
        let sub = self.sub;
        let g = self
            .pages
            .entry(page)
            .or_insert_with(|| PageGuard::new(sub));
        g.watched |= mask;
        match g.protect {
            Protect::Open => {
                set_protect(&mut self.c, g, Protect::WriteGuard);
                g.armed = mask;
                ops.push(GuardOp {
                    page,
                    units: mask,
                    to: Protect::WriteGuard,
                });
            }
            Protect::WriteGuard => {
                if g.card {
                    self.watch.c.claimed += 1;
                }
                let arm = mask & !g.armed;
                g.armed |= arm;
                if arm != 0 {
                    ops.push(GuardOp {
                        page,
                        units: arm,
                        to: Protect::WriteGuard,
                    });
                }
            }
            // Card-owned: the fetch arms the page whole.
            Protect::NoAccess => self.watch.c.claimed += 1,
        }
    }

    /// A watch let go of units `released` of `page` (its link is already
    /// removed): the page is guarded for the watches that remain, or, if
    /// none is left, as the card path has it (armed), or not at all.
    fn watch_release(&mut self, page: PhysPage, released: u16, ops: &mut Vec<GuardOp>) {
        let watched = self.watch.watched_mask(page);
        let Some(g) = self.pages.get_mut(&page) else {
            return;
        };
        g.watched = watched;
        if watched != 0 {
            return;
        }
        if !g.card {
            // Guarded for the watch alone: open it, forget it.
            if g.protect != Protect::Open {
                self.c.guarded_pages -= 1;
                ops.push(GuardOp {
                    page,
                    units: ALL,
                    to: Protect::Open,
                });
            }
            self.pages.remove(&page);
        } else if g.protect == Protect::WriteGuard {
            // The card path guards the page: its units go back to it armed
            // (an open unit of ours would never be re-armed by a push).
            let arm = released & !g.armed;
            g.armed |= arm;
            if arm != 0 {
                ops.push(GuardOp {
                    page,
                    units: arm,
                    to: Protect::WriteGuard,
                });
            }
        }
    }

    /// Watch `id` shows `phys` at the virtual page `va` (its units there
    /// reset to armed; the caller marks them dirty if their bytes are new).
    fn watch_link(&mut self, id: u32, va: u64, phys: PhysPage, ops: &mut Vec<GuardOp>) {
        let ws = &mut self.watch;
        let Some(w) = ws.watches.get_mut(&id) else {
            return;
        };
        let Some(s) = w.span(va) else {
            return;
        };
        let j = ((va - w.first_page) / PAGE64) as usize;
        w.pages[j] = Some(phys);
        w.epoch = w.epoch.wrapping_add(1);
        for k in 0..s.n as usize {
            reset(&mut w.units[s.first + k]);
        }
        let ls = ws.links.entry(phys).or_default();
        if !ls.iter().any(|l| l.watch == id && l.va == va) {
            ls.push(Link { watch: id, va });
        }
        self.watch_guard(phys, s.mask(), ops);
    }

    /// Watch `id` no longer shows `phys` at `va`: the link goes. The mask of
    /// the units it covered is returned for `watch_release`.
    fn watch_unlink(&mut self, id: u32, va: u64, phys: PhysPage) -> u16 {
        let ws = &mut self.watch;
        let mut released = 0;
        if let Some(w) = ws.watches.get_mut(&id)
            && let Some(s) = w.span(va)
        {
            released = s.mask();
            let j = ((va - w.first_page) / PAGE64) as usize;
            if w.pages[j] == Some(phys) {
                w.pages[j] = None;
            }
            w.epoch = w.epoch.wrapping_add(1);
            for k in 0..s.n as usize {
                reset(&mut w.units[s.first + k]);
            }
        }
        if let Some(ls) = ws.links.get_mut(&phys) {
            ls.retain(|l| !(l.watch == id && l.va == va));
            if ls.is_empty() {
                ws.links.remove(&phys);
            }
        }
        released
    }

    /// One chunk of a take (see [`Take`]): decides each unit, re-arms what
    /// goes back to guarded in the table, and returns the OS changes (to be
    /// applied under the same hold of the protect lock) and whether more
    /// chunks follow. `None`: the watch is gone.
    fn watch_chunk(&mut self, t: &mut Take) -> Option<(Vec<GuardOp>, bool)> {
        let Inner { pages, watch, .. } = self;
        let ws = &mut *watch;
        let w = ws.watches.get_mut(&t.id)?;
        let take = w.takes;
        let end = (t.next + CHUNK).min(t.items.len());
        let mut arms: Vec<(PhysPage, u16)> = Vec::new();
        for k in t.next..end {
            let i = t.items[k] as usize;
            let loc = w.locate(i);
            let hash = t
                .hashes
                .binary_search_by_key(&(i as u32), |h| h.0)
                .ok()
                .and_then(|x| t.hashes[x].1);
            let u = &mut w.units[i];
            let dirty = u.flags & DIRTY != 0;
            u.flags &= !DIRTY;
            let Some((page, _, bit)) = loc else {
                // Nothing mapped: nothing to read or guard (a unit that
                // faulted before its page went is still reported).
                if dirty {
                    t.report.push(i as u32);
                }
                reset(u);
                continue;
            };
            let guarded = pages
                .get(&page)
                .is_some_and(|g| g.protect == Protect::WriteGuard);
            let mut arm = false;
            match (dirty, u.flags & HOT != 0) {
                (true, false) => {
                    t.report.push(i as u32);
                    u.streak = if u.streak > 0 && u.last.wrapping_add(1) == take {
                        u.streak.saturating_add(1)
                    } else {
                        1
                    };
                    u.last = take;
                    if u.streak >= WATCH_HOT_STREAK && guarded {
                        // Written in consecutive takes: stays open. Its
                        // baseline hash is taken at the end of the take.
                        u.flags |= HOT | OPEN;
                        u.flags &= !HASHED;
                        u.idle = 0;
                        w.hot.push(i as u32);
                        t.baseline.push(i as u32);
                    } else {
                        u.flags &= !OPEN;
                        arm = true;
                    }
                }
                (true, true) => {
                    // Faulted while hot (armed by another path): still hot.
                    t.report.push(i as u32);
                    u.idle = 0;
                    u.last = take;
                    u.flags = (u.flags | OPEN) & !HASHED;
                    t.baseline.push(i as u32);
                }
                (false, true) => {
                    let changed = match hash {
                        Some(h) if u.flags & HASHED != 0 => h != u.hash,
                        _ => true,
                    };
                    if changed {
                        t.report.push(i as u32);
                        u.idle = 0;
                        match hash {
                            Some(h) => {
                                u.hash = h;
                                u.flags |= HASHED;
                            }
                            None => u.flags &= !HASHED,
                        }
                    } else {
                        u.idle += 1;
                        if u.idle >= WATCH_IDLE_TAKES {
                            // Quiet: guard it again, then look once more
                            // (a store may have beaten the protection). The
                            // hash it had stays to compare with.
                            u.flags &= !(HOT | OPEN);
                            u.idle = 0;
                            u.streak = 0;
                            arm = true;
                            t.verify.push(i as u32);
                        }
                    }
                }
                (false, false) => {}
            }
            if arm && guarded {
                if let Some(g) = pages.get_mut(&page) {
                    g.armed |= bit;
                }
                arms.push((page, bit));
            }
        }
        t.next = end;
        for &(p, m) in &arms {
            ws.rearmed(p, m);
        }
        Some((merge_ops(arms, Protect::WriteGuard), end < t.items.len()))
    }
}

/// A take in progress (the phases are in `Engine::take_cpu_writes`).
pub(crate) struct Take {
    id: u32,
    epoch: u32,
    /// Hashes of the hot units made before the chunks, by unit.
    hashes: Vec<(u32, Option<u64>)>,
    /// The units to decide: dirty ones and hot ones, ascending.
    items: Vec<u32>,
    next: usize,
    report: Vec<u32>,
    /// Units that turned hot (or were written while hot): hash them last.
    baseline: Vec<u32>,
    /// Units re-guarded: hash them last and report a change.
    verify: Vec<u32>,
    /// Hashes made so far (4 KiB each).
    hashed: u64,
}

/// The hot units of a watch, to hash before a take.
pub(crate) struct Hot {
    pub epoch: u32,
    /// `(unit, page, offset in page)`, ascending by unit.
    pub units: Vec<(u32, PhysPage, u32)>,
}

impl GuardTable {
    /// The exact counters of the CPU watches.
    pub fn cpu_watch_counters(&self) -> CpuWatchCounters {
        let inner = self.lock();
        let mut c = inner.watch.c;
        for w in inner.watch.watches.values() {
            c.watches += 1;
            c.watched_units += w.units.len() as u64;
            c.hot_units += w.units.iter().filter(|u| u.flags & HOT != 0).count() as u64;
            for (j, p) in w.pages.iter().enumerate() {
                if p.is_none()
                    && let Some(s) = w.span(w.first_page + j as u64 * PAGE64)
                {
                    c.unmapped_units += u64::from(s.n);
                }
            }
        }
        c
    }

    /// Whether any CPU watch exists (the map/unmap hook's first look).
    pub(crate) fn has_cpu_watches(&self) -> bool {
        !self.lock().watch.watches.is_empty()
    }

    /// A new watch of `range`: resolves its pages through `pages`, guards
    /// them. Returns the watch id (never 0) and the OS changes, to apply under
    /// the engine's protect lock.
    pub(crate) fn watch_add(&self, range: Range, pages: &PageTable) -> (u32, Vec<GuardOp>) {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let start = range.start & !(U64 - 1);
        let end = range.end.next_multiple_of(U64).max(start);
        let n = ((end - start) / U64) as usize;
        let first_page = start & !(PAGE64 - 1);
        let npages = (end - first_page).div_ceil(PAGE64) as usize;
        inner.watch.next += 1;
        let id = inner.watch.next;
        inner.watch.watches.insert(
            id,
            Watch {
                range,
                start,
                end,
                first_page,
                units: vec![Unit::default(); n],
                pages: vec![None; npages],
                dirty: Vec::with_capacity(n),
                hot: Vec::new(),
                takes: 0,
                epoch: 0,
            },
        );
        let mut ops = Vec::new();
        for j in 0..npages {
            let va = first_page + j as u64 * PAGE64;
            if let Some(phys) = pages.phys_at(va) {
                inner.watch_link(id, va, phys, &mut ops);
            }
        }
        (id, ops)
    }

    /// Drops watch `id`: its pages are opened (a page the card has stays
    /// guarded as the card path has it). The OS changes are returned.
    pub(crate) fn watch_remove(&self, id: u32) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let Some(w) = inner.watch.watches.get(&id) else {
            return Vec::new();
        };
        let links: Vec<(u64, PhysPage)> = w
            .pages
            .iter()
            .enumerate()
            .filter_map(|(j, p)| Some((w.first_page + j as u64 * PAGE64, (*p)?)))
            .collect();
        let mut ops = Vec::new();
        for (va, phys) in links {
            let released = inner.watch_unlink(id, va, phys);
            inner.watch_release(phys, released, &mut ops);
        }
        inner.watch.watches.remove(&id);
        ops
    }

    /// xmem mapped `new` at (or unmapped, `None`) the 64 KiB page at `va`:
    /// every watch over it follows. The new page is guarded and the old one
    /// let go; the units are dirty once (the bytes there are new). The OS
    /// changes are returned.
    pub(crate) fn watch_remap(&self, va: u64, new: Option<PhysPage>) -> Vec<GuardOp> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let va = va & !(PAGE64 - 1);
        let ids: Vec<u32> = inner
            .watch
            .watches
            .iter()
            .filter(|(_, w)| w.span(va).is_some())
            .map(|(id, _)| *id)
            .collect();
        let mut ops = Vec::new();
        for id in ids {
            let (prev, s) = {
                let w = &inner.watch.watches[&id];
                let j = ((va - w.first_page) / PAGE64) as usize;
                (w.pages[j], w.span(va).expect("filtered above"))
            };
            if prev.is_none() && new.is_none() {
                continue;
            }
            inner.watch.c.remaps += 1;
            let mut released = 0;
            if let Some(p) = prev {
                released = inner.watch_unlink(id, va, p);
            }
            if let Some(n) = new {
                inner.watch_link(id, va, n, &mut ops);
                if let Some(w) = inner.watch.watches.get_mut(&id) {
                    for k in 0..s.n as usize {
                        w.mark_dirty(s.first + k);
                    }
                }
            }
            if let Some(p) = prev
                && Some(p) != new
            {
                inner.watch_release(p, released, &mut ops);
            }
        }
        ops
    }

    /// Section `s` was freed: its pages are gone from the watches and from
    /// the table. No OS changes (nothing is left to protect).
    pub(crate) fn watch_drop_section(&self, s: SectionId) {
        let mut inner = self.lock();
        let Inner {
            pages,
            hot_pages,
            c,
            watch,
            ..
        } = &mut *inner;
        if watch.links.is_empty() {
            return;
        }
        let gone: Vec<PhysPage> = watch
            .links
            .keys()
            .filter(|p| p.section == s)
            .copied()
            .collect();
        for p in gone {
            watch.unlink_page(p);
            if let Some(mut g) = pages.remove(&p) {
                clear_hot(c, &mut g);
                hot_pages.remove(&p);
                if g.protect != Protect::Open {
                    c.guarded_pages -= 1;
                }
            }
        }
    }

    /// The pages lost their card backing but are still mapped (reclaim, a
    /// parked page given back): as [`GuardTable::forget`] for a page no
    /// watch covers; a watched page goes back to being guarded for its
    /// watches alone.
    pub fn unback(&self, pages: &[PhysPage]) -> Vec<GuardOp> {
        let mut ops = Vec::new();
        let mut plain = Vec::new();
        {
            let mut inner = self.lock();
            let Inner {
                pages: table,
                hot_pages,
                c,
                watch,
                ..
            } = &mut *inner;
            for &page in pages {
                match table.get_mut(&page) {
                    Some(g) if g.watched != 0 => {
                        clear_hot(c, g);
                        hot_pages.remove(&page);
                        g.hashed = 0;
                        g.card = false;
                        let keep = g.watched;
                        if g.protect == Protect::NoAccess {
                            set_protect(c, g, Protect::WriteGuard);
                            g.armed = keep;
                            watch.rearmed(page, ALL);
                            ops.push(GuardOp {
                                page,
                                units: keep,
                                to: Protect::WriteGuard,
                            });
                        } else {
                            g.armed &= keep;
                        }
                        if keep != ALL {
                            ops.push(GuardOp {
                                page,
                                units: !keep,
                                to: Protect::Open,
                            });
                        }
                    }
                    _ => plain.push(page),
                }
            }
        }
        ops.extend(self.forget(&plain));
        ops
    }

    // ---- a take, in phases (Engine::take_cpu_writes) ---------------------------

    /// Phase 1: the hot units of watch `id` and where their bytes are, for
    /// the engine to hash with no lock held. `None`: no such watch.
    pub(crate) fn watch_hot(&self, id: u32) -> Option<Hot> {
        let mut inner = self.lock();
        let w = inner.watch.watches.get_mut(&id)?;
        let Watch { units, hot, .. } = &mut *w;
        hot.retain(|&i| units[i as usize].flags & HOT != 0);
        hot.sort_unstable();
        hot.dedup();
        let v = w
            .hot
            .iter()
            .filter_map(|&i| {
                let (p, off, _) = w.locate(i as usize)?;
                Some((i, p, off))
            })
            .collect();
        Some(Hot {
            epoch: w.epoch,
            units: v,
        })
    }

    /// Phase 2a: starts the take: drains the dirty set and lists the units
    /// to decide. `hashes` are phase 1's (dropped if a page changed since
    /// `epoch`); `hashed` counts them.
    pub(crate) fn watch_take_begin(
        &self,
        id: u32,
        epoch: u32,
        hashes: Vec<(u32, Option<u64>)>,
        hashed: u64,
    ) -> Option<Take> {
        let mut inner = self.lock();
        let ws = &mut inner.watch;
        let w = ws.watches.get_mut(&id)?;
        w.takes = w.takes.wrapping_add(1);
        ws.c.takes += 1;
        let mut items: Vec<u32> = w.dirty.drain(..).collect();
        let units = &w.units;
        items.extend(
            w.hot
                .iter()
                .copied()
                .filter(|&i| units[i as usize].flags & HOT != 0),
        );
        items.sort_unstable();
        items.dedup();
        let fresh = w.epoch == epoch;
        Some(Take {
            id,
            epoch: w.epoch,
            hashes: if fresh { hashes } else { Vec::new() },
            items,
            next: 0,
            report: Vec::new(),
            baseline: Vec::new(),
            verify: Vec::new(),
            hashed: if fresh { hashed } else { 0 },
        })
    }

    /// Phase 2b: one chunk, under the engine's protect lock (the caller
    /// applies the returned OS changes before letting go of it). The bool:
    /// more chunks follow. `None`: the watch is gone.
    pub(crate) fn watch_take_chunk(&self, t: &mut Take) -> Option<(Vec<GuardOp>, bool)> {
        self.lock().watch_chunk(t)
    }

    /// Phase 3a: the units to hash after the re-arms (new hot units, units
    /// re-guarded). `None`: the watch is gone.
    pub(crate) fn watch_resolve(&self, t: &mut Take) -> Option<Vec<(u32, PhysPage, u32)>> {
        let inner = self.lock();
        let w = inner.watch.watches.get(&t.id)?;
        t.epoch = w.epoch;
        let mut ids: Vec<u32> = t.baseline.iter().chain(&t.verify).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        Some(
            ids.iter()
                .filter_map(|&i| {
                    let (p, off, _) = w.locate(i as usize)?;
                    Some((i, p, off))
                })
                .collect(),
        )
    }

    /// Phase 3b: applies the late hashes (`late`, by unit; a unit with no
    /// hash counts as changed) and appends the report to `out`.
    pub(crate) fn watch_take_finish(
        &self,
        mut t: Take,
        late: &[(u32, Option<u64>)],
        out: &mut Vec<Range>,
    ) {
        let mut inner = self.lock();
        let ws = &mut inner.watch;
        let Some(w) = ws.watches.get_mut(&t.id) else {
            return;
        };
        let hashed = t.hashed + late.iter().filter(|h| h.1.is_some()).count() as u64;
        ws.c.hashed_bytes += hashed * U64;
        let hash_of = |i: u32| {
            late.binary_search_by_key(&i, |h| h.0)
                .ok()
                .and_then(|x| late[x].1)
        };
        let fresh = w.epoch == t.epoch;
        for &i in &t.baseline {
            let u = &mut w.units[i as usize];
            if fresh && u.flags & HOT != 0 {
                match hash_of(i) {
                    Some(h) => {
                        u.hash = h;
                        u.flags |= HASHED;
                    }
                    None => u.flags &= !HASHED,
                }
            }
        }
        for &i in &t.verify {
            let u = &w.units[i as usize];
            let changed = !fresh
                || match hash_of(i) {
                    Some(h) => u.flags & HASHED == 0 || h != u.hash,
                    None => true,
                };
            if changed {
                t.report.push(i);
            }
        }
        t.report.sort_unstable();
        t.report.dedup();
        ws.c.reported_units += t.report.len() as u64;
        let mut cur: Option<Range> = None;
        for &i in &t.report {
            let va = w.start + u64::from(i) * U64;
            let r = Range {
                start: va.max(w.range.start),
                end: (va + U64).min(w.range.end),
            };
            if r.is_empty() {
                continue;
            }
            match &mut cur {
                Some(c) if c.end == r.start => c.end = r.end,
                _ => out.extend(cur.replace(r)),
            }
        }
        out.extend(cur);
    }
}
