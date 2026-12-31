//! Page ownership between the title's CPU and the card (review A3, re-2
//! C-new-2; design: `stage3-section-views-2026-11-30.md` ~l.425-435,
//! "ownership by page with a fetch before the CPU's first touch"). Owner:
//! vk-mem + Sonnet (WP-M3).
//!
//! A backed class B page is one of:
//! - **CPU-owned** (the default; pages never seen are CPU-owned): its bytes
//!   in title memory are current; the card's backing is refreshed from
//!   logged writes before the card reads.
//! - **GPU-owned** since an epoch: the card wrote it (a UAV, copy or render
//!   destination); title memory is stale until a copy-back after the epoch.
//!   A claim covers the whole 64 KiB page even when the card wrote part of
//!   it: the backing is the whole current page (filled when backed, kept
//!   current by pushes), so a whole-page copy-back is right.
//! - **Mixed**: GPU-owned, and exact CPU writes were pushed into it since
//!   the claim (they go *before* the card's next claim in the same
//!   submission, run 942; never widened to the page, run 498).
//! - **Fetching**: a CPU reader asked for it; the copy-back is in flight.
//!   Other readers wait for it ([`OwnershipTable::wait_fetched`]); they
//!   never skip the wait and read stale bytes (re-2 C-new-2.1).
//!
//! **Invariants.**
//! 1. Push before claim: at a submission, `plan_push` runs on the drained
//!    writes before `note_gpu_write` claims that submission's card writes.
//! 2. Push before copy-back (mixed pages, re-2 C-new-2.2): a copy-back of a
//!    page first pushes the page's logged, undrained CPU writes
//!    ([`CopyBackPlan::push_first`], from `WriteLog::pending_on`) in the
//!    same card work, ahead of the card → staging copy. So the whole-page
//!    copy can't overwrite CPU bytes that were never pushed.
//! 3. While a page is Fetching, no CPU writer touches its title bytes: the
//!    title's own stores are held by the fetch-before-touch guard; our
//!    writers acquire first (HLE and DirectStorage's plain writes through
//!    `Engine::kernel_will_write`; DirectStorage's writes through views of
//!    our own through `Engine::acquire_for_overwrite`, which waits out a
//!    fetch in flight and takes whole pages with `overwrite`). A logged
//!    write onto a Fetching page is counted (`writes_while_fetching`).
//! 4. Reclaim never drops a card-owned page's backing without its copy-back
//!    ([`OwnershipTable::split_reclaim`]).
//!
//! Costs follow the pages both sides touch in a frame: 11 at the house, 248
//! at mission1's world entry. Internal mutex + condvar; every method takes
//! `&self` (called from the submitting thread and from CPU readers).

use crate::fxhash::{SwitchHashMap as HashMap, SwitchHashSet as HashSet};
use std::time::{Duration, Instant};

use crate::log::WriteLog;
use crate::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use crate::{GpuEpoch, PAGE, PhysPage, PhysRange, SectionId};

/// CPU-owned runs on one page closer than this many bytes are pushed as one
/// run (the bytes in the gap are current in title memory, so the wider copy
/// is still right). Never applied on card-owned pages (run 498).
const BRIDGE_GAP: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Cpu,
    Gpu(GpuEpoch),
    Mixed(GpuEpoch),
    /// A copy-back is in flight; it waits for this epoch.
    Fetching(GpuEpoch),
}

/// What a CPU reader must do before touching title bytes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CopyBackPlan {
    /// Pages this caller must copy from card backing to title memory (now
    /// Fetching; the caller ends with `finish_cpu_acquire(&fetch)`).
    pub fetch: Vec<PhysPage>,
    /// The epoch the copies must wait for (the latest claim among `fetch`).
    pub after: GpuEpoch,
    /// Logged CPU runs on `fetch` pages not yet pushed: pushed to the card
    /// ahead of the copy-back, in the same card work (invariant 2).
    pub push_first: Vec<(PhysRange, bool)>,
    /// Pages another reader is already fetching: `wait_fetched` on them.
    pub wait: Vec<PhysPage>,
    /// CPU bytes on `fetch` pages the copy-back must leave as they are: the
    /// title's inexact writes the card never got (refused by `plan_push`,
    /// or inexact `push_first` runs). Main 12-03 (run 1180): they were
    /// dropped and the whole page came back from the card's older bytes.
    pub keep: Vec<PhysRange>,
    /// W40-2: the access that asked for the copy-back, when a title fault
    /// or a read at one place did: its page and offset in the page (for the
    /// copy-back check's in/out of the claimed 4 KiB units). Nothing reads
    /// it with the check off.
    pub fault: Option<(PhysPage, u32)>,
    /// W41-2 (`VICTORY_VK_CLAIM_4K`): per `fetch` page, the 4 KiB units the
    /// card owns (bit `u`: bytes `[u * 4 KiB, (u + 1) * 4 KiB)`). The
    /// copy-back writes those units only: the others hold the CPU's current
    /// bytes. A missing entry is the whole page ([`CopyBackPlan::units_of`]).
    pub units: Vec<u16>,
}

/// `VICTORY_VK_KEEP_CPU` (on; `=0` off): a copy-back leaves the title's
/// unpushed inexact writes in place ([`CopyBackPlan::keep`]).
pub fn keep_cpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_KEEP_CPU").as_deref() != Ok("0"))
}

impl CopyBackPlan {
    /// Nothing to fetch or wait for: the title bytes are current.
    pub fn is_empty(&self) -> bool {
        self.fetch.is_empty() && self.wait.is_empty()
    }

    /// The card's units of `fetch[k]` (the whole page when not listed).
    pub fn units_of(&self, k: usize) -> u16 {
        self.units.get(k).copied().unwrap_or(ALL_UNITS)
    }
}

/// Every 4 KiB unit of a 64 KiB page.
pub const ALL_UNITS: u16 = u16::MAX;

/// W41-2 (`VICTORY_VK_CLAIM_4K`, on; `=0` off): a card claim owns the 4 KiB
/// units its write ranges cover, not the whole 64 KiB page. Run 2345: every
/// hot zero-change copy-back was a title read of another unit of a page the
/// card wrote two units of (`fault_out=1 chg_out=0`, ~20 ms a stall).
pub fn claim_4k_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CLAIM_4K").map_or(true, |v| v.trim() != "0"))
}

/// The 4 KiB units of each page `runs` write, unioned per page, sorted by
/// page (one entry a page). `on` false: every claimed page whole.
pub fn claim_page_units(runs: &[PhysRange], on: bool) -> Vec<(PhysPage, u16)> {
    let mut v: Vec<(PhysPage, u16)> = runs
        .iter()
        .filter(|r| r.len > 0)
        .map(|r| {
            let m = crate::guard::unit_mask(r.offset, r.len);
            // A run the mask can't place (past the page's end) claims it whole.
            (r.page, if on && m != 0 { m } else { ALL_UNITS })
        })
        .collect();
    v.sort_unstable_by_key(|(p, _)| *p);
    let mut out: Vec<(PhysPage, u16)> = Vec::with_capacity(v.len());
    for (p, m) in v {
        match out.last_mut() {
            Some(last) if last.0 == p => last.1 |= m,
            _ => out.push((p, m)),
        }
    }
    out
}

/// `r` cut at the borders of `units`: the pieces outside them, then the
/// pieces inside them (each in order).
fn split_at_units(r: PhysRange, units: u16) -> (Vec<PhysRange>, Vec<PhysRange>) {
    let unit = crate::guard::UNIT;
    let (start, end) = (r.offset, r.offset.saturating_add(r.len));
    let (mut out, mut inside) = (Vec::new(), Vec::new());
    let mut at = start;
    while at < end {
        let u = at / unit;
        let owned = u < 16 && units & (1 << u) != 0;
        // The end of the stretch of units with the same ownership.
        let mut stop = (u + 1).saturating_mul(unit).min(end);
        while stop < end {
            let v = stop / unit;
            if (v < 16 && units & (1 << v) != 0) != owned {
                break;
            }
            stop = (v + 1).saturating_mul(unit).min(end);
        }
        let piece = PhysRange {
            page: r.page,
            offset: at,
            len: stop - at,
        };
        if owned {
            inside.push(piece);
        } else {
            out.push(piece);
        }
        at = stop;
    }
    (out, inside)
}

/// What a drain may push to the card.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PushPlan {
    /// CPU-written runs to push. On card-owned pages: the exact runs as
    /// written. On CPU-owned pages runs may be bridged across small gaps
    /// (the title bytes there are current, so a wider copy is still right).
    pub runs: Vec<PhysRange>,
    /// Runs dropped because the card owns the page and the CPU write has no
    /// exact range (counted and reported).
    pub refused: Vec<PhysRange>,
}

/// Cold pages split for reclaim (invariant 4).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    /// CPU-owned: the backing can go now.
    pub now: Vec<PhysPage>,
    /// Card-owned (or Fetching): copy back first (`acquire_for_cpu`), then
    /// reclaim; or leave them backed.
    pub copy_back_first: Vec<PhysPage>,
}

/// Exact counters (for the frame log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnCounters {
    pub gpu_owned: u64,
    pub mixed: u64,
    pub fetching: u64,
    /// Pages fetched (copy-backs finished), all time.
    pub fetched: u64,
    /// Inexact runs refused on card-owned pages, all time.
    pub refused: u64,
    /// CPU writes planned for a Fetching page, all time (invariant 3).
    pub writes_while_fetching: u64,
    /// W41-2: card-owned pages the card owns only some units of, now.
    pub partial: u64,
}

pub(crate) mod slots;

use slots::{PageSlots, Slot, dense_opt_on};

impl Slot for Owner {
    const EMPTY: Owner = Owner::Cpu;
}

/// Where the non-CPU pages live. Both hold only non-CPU pages (absent =
/// CPU-owned), so the common case costs nothing.
enum Store {
    /// f281021b9 (`VICTORY_VK_MEM_DENSE_OPT=0`): a map, and `by_section`
    /// indexing the same pages per section so `drop_section` is O(pages of
    /// the section). `State::set`/`State::clear` are the only writers of
    /// both (and `drop_section`).
    Hash {
        owners: HashMap<PhysPage, Owner>,
        by_section: HashMap<SectionId, HashSet<u32>>,
    },
    /// Wave 15B: a slot a page, chunked per section ([`PageSlots`]): the
    /// claim's and the card base's batches walk it in page order.
    Dense(PageSlots<Owner>),
}

impl Store {
    fn new(dense: bool) -> Store {
        if dense {
            Store::Dense(PageSlots::default())
        } else {
            Store::Hash {
                owners: HashMap::default(),
                by_section: HashMap::default(),
            }
        }
    }

    fn is_dense(&self) -> bool {
        matches!(self, Store::Dense(_))
    }

    /// The same pages in the other form (a flip of the switch).
    fn convert(&mut self, dense: bool) {
        if self.is_dense() == dense {
            return;
        }
        let mut to = Store::new(dense);
        match (&*self, &mut to) {
            (Store::Hash { owners, .. }, Store::Dense(slots)) => {
                let mut pages: Vec<(PhysPage, Owner)> =
                    owners.iter().map(|(p, o)| (*p, *o)).collect();
                pages.sort_unstable_by_key(|(p, _)| *p);
                let keys: Vec<PhysPage> = pages.iter().map(|(p, _)| *p).collect();
                slots.update_many(&keys, |i, o| *o = pages[i].1);
            }
            (Store::Dense(slots), Store::Hash { owners, by_section }) => {
                slots.for_each(|p, o| {
                    owners.insert(p, o);
                    by_section.entry(p.section).or_default().insert(p.page);
                });
            }
            _ => unreachable!("convert between the two forms"),
        }
        *self = to;
    }
}

/// Everything behind the table's one mutex. `set`/`clear` are the only
/// writers of single pages; the batches (`note_gpu_write_pages`,
/// `renew_gpu_claims`) move non-CPU pages only.
struct State {
    store: Store,
    /// Refused inexact CPU runs per card-owned page (offset, len), handed to
    /// the page's next copy-back as [`CopyBackPlan::keep`].
    keep: HashMap<PhysPage, Vec<(u32, u32)>>,
    /// W41-2: the units the card owns of a card-owned page it does not own
    /// whole (absent: the whole page). Only card-owned pages are listed;
    /// `clear` drops the entry.
    units: HashMap<PhysPage, u16>,
    fetched: u64,
    refused: u64,
    writes_while_fetching: u64,
}

impl State {
    fn new() -> State {
        State {
            store: Store::new(dense_opt_on()),
            keep: HashMap::default(),
            units: HashMap::default(),
            fetched: 0,
            refused: 0,
            writes_while_fetching: 0,
        }
    }

    #[inline]
    fn owner(&self, page: PhysPage) -> Owner {
        match &self.store {
            Store::Hash { owners, .. } => owners.get(&page).copied().unwrap_or(Owner::Cpu),
            Store::Dense(slots) => slots.get(page),
        }
    }

    fn set(&mut self, page: PhysPage, o: Owner) {
        if o == Owner::Cpu {
            self.clear(page);
        } else {
            match &mut self.store {
                Store::Hash { owners, by_section } => {
                    owners.insert(page, o);
                    by_section
                        .entry(page.section)
                        .or_default()
                        .insert(page.page);
                }
                Store::Dense(slots) => {
                    slots.set(page, o);
                }
            }
        }
    }

    /// The units the card owns of `page` (0: CPU-owned).
    #[inline]
    fn card_units(&self, page: PhysPage) -> u16 {
        match self.owner(page) {
            Owner::Cpu => 0,
            _ => self.units.get(&page).copied().unwrap_or(ALL_UNITS),
        }
    }

    /// The card claims `mask` of `page` at `epoch`: a CPU page becomes
    /// `Gpu(epoch)` owning `mask`; a card-owned one becomes `Gpu` with the
    /// max epoch (queue by queue) and the union of its units. Mixed ends
    /// here (the push went ahead of this claim, invariant 1); Fetching too
    /// (a later `finish_cpu_acquire` leaves a Gpu page alone).
    fn claim(&mut self, page: PhysPage, mask: u16, epoch: GpuEpoch) {
        let (claim, units) = match self.owner(page) {
            Owner::Cpu => (epoch, mask),
            Owner::Gpu(old) | Owner::Mixed(old) | Owner::Fetching(old) => {
                (old.max(&epoch), self.card_units(page) | mask)
            }
        };
        self.set(page, Owner::Gpu(claim));
        self.set_units(page, units);
    }

    fn set_units(&mut self, page: PhysPage, units: u16) {
        if units == ALL_UNITS || units == 0 {
            self.units.remove(&page);
        } else {
            self.units.insert(page, units);
        }
    }

    /// The page becomes CPU-owned. Whether it was card-owned before.
    fn clear(&mut self, page: PhysPage) -> bool {
        self.keep.remove(&page);
        self.units.remove(&page);
        match &mut self.store {
            Store::Hash { owners, by_section } => {
                if owners.remove(&page).is_none() {
                    return false;
                }
                let now_empty = by_section.get_mut(&page.section).is_some_and(|set| {
                    set.remove(&page.page);
                    set.is_empty()
                });
                if now_empty {
                    by_section.remove(&page.section);
                }
                true
            }
            Store::Dense(slots) => slots.set(page, Owner::Cpu) != Owner::Cpu,
        }
    }
}

/// The pages `runs` cover from byte 0 to byte `PAGE` (the union of the runs
/// on a page counts, so two halves make a whole page).
fn whole_pages(runs: &[PhysRange]) -> HashSet<PhysPage> {
    let mut by_page: HashMap<PhysPage, Vec<(u64, u64)>> = HashMap::default();
    for r in runs {
        if r.len > 0 {
            let start = u64::from(r.offset);
            by_page
                .entry(r.page)
                .or_default()
                .push((start, start + u64::from(r.len)));
        }
    }
    by_page
        .into_iter()
        .filter_map(|(page, mut spans)| {
            spans.sort_unstable();
            let mut reach = 0u64;
            for (start, end) in spans {
                if start > reach {
                    return None;
                }
                reach = reach.max(end);
            }
            (reach >= PAGE).then_some(page)
        })
        .collect()
}

pub struct OwnershipTable {
    state: Mutex<State>,
    /// Signalled whenever a page stops being Fetching.
    fetched: Condvar,
}

impl OwnershipTable {
    pub fn new() -> OwnershipTable {
        OwnershipTable {
            state: Mutex::new(State::new()),
            fetched: Condvar::new(),
        }
    }

    /// The state stays consistent between statements, so a panic elsewhere
    /// (a failing test thread) must not make every later call panic too.
    /// After a flip of [`dense_opt_on`] the pages move to the other form
    /// here (once a flip: ~50k pages, a few ms).
    fn lock(&self) -> MutexGuard<'_, State> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let dense = dense_opt_on();
        if st.store.is_dense() != dense {
            st.store.convert(dense);
        }
        st
    }

    /// Wave 15B: whether the pages are in the dense form now, and the bytes
    /// that form holds (0 in the map form).
    pub fn dense_state(&self) -> (bool, usize) {
        let st = self.lock();
        match &st.store {
            Store::Dense(slots) => (true, slots.bytes()),
            Store::Hash { .. } => (false, 0),
        }
    }

    pub fn owner(&self, page: PhysPage) -> Owner {
        self.lock().owner(page)
    }

    /// W41-2: the 4 KiB units of `page` the card owns (0: CPU-owned;
    /// [`ALL_UNITS`] for a page claimed whole).
    pub fn card_units(&self, page: PhysPage) -> u16 {
        self.lock().card_units(page)
    }

    /// Wave 33: retain only card-owned runs under ONE lock (replaces N per-run locks).
    /// W41-2: a run on a page the card owns part of is card-owned when it
    /// touches one of the card's units.
    pub fn retain_card_owned(&self, runs: &mut Vec<PhysRange>) {
        if runs.is_empty() {
            return;
        }
        let st = self.lock();
        runs.retain(|r| {
            let u = st.card_units(r.page);
            u != 0 && (u == ALL_UNITS || u & crate::guard::unit_mask(r.offset, r.len) != 0)
        });
    }

    /// Wave 33: retain only CPU-owned pages under ONE lock.
    pub fn retain_cpu_owned(&self, pages: &mut Vec<PhysPage>) {
        if pages.is_empty() {
            return;
        }
        let st = self.lock();
        match &st.store {
            Store::Dense(slots) => {
                // Wave 15B: one walk of the slots in page order.
                let mut cpu = vec![false; pages.len()];
                slots.get_many(pages, |i, o| cpu[i] = o == Owner::Cpu);
                let mut k = cpu.iter();
                pages.retain(|_| *k.next().unwrap_or(&false));
            }
            Store::Hash { .. } => pages.retain(|p| matches!(st.owner(*p), Owner::Cpu)),
        }
    }

    /// Wave 15: returns `page` followed by up to `max_pages - 1` contiguous
    /// pages in the same section that are also `Owner::Gpu(e)` with `e <= base`
    /// (same or older GPU epoch, so batching never adds extra GPU wait).
    /// Returns `[page]` if `page` is not `Owner::Gpu` or `max_pages <= 1`.
    pub fn adjacent_gpu_owned(&self, page: PhysPage, max_pages: usize) -> Vec<PhysPage> {
        if max_pages <= 1 {
            return vec![page];
        }
        let st = self.lock();
        let Owner::Gpu(base) = st.owner(page) else {
            return vec![page];
        };
        let mut out = Vec::with_capacity(max_pages);
        out.push(page);
        for d in 1..max_pages as u32 {
            let Some(next_idx) = page.page.checked_add(d) else {
                break;
            };
            let p = PhysPage {
                section: page.section,
                page: next_idx,
            };
            match st.owner(p) {
                Owner::Gpu(e)
                    if e.0[0] <= base.0[0] && e.0[1] <= base.0[1] && e.0[2] <= base.0[2] =>
                {
                    out.push(p);
                }
                _ => break,
            }
        }
        out
    }

    /// The card writes these runs in the submission that ends at `epoch`
    /// (called at submit, after that submission's `plan_push`). Each touched
    /// page becomes `Gpu(epoch)` (a later claim replaces an earlier one; the
    /// epoch is the max, queue by queue). A Fetching page claimed again
    /// becomes `Gpu` and its fetch, when finished, leaves it `Gpu`.
    pub fn note_gpu_write(&self, runs: &[PhysRange], epoch: GpuEpoch) {
        let mut st = self.lock();
        for r in runs {
            if r.len == 0 {
                continue;
            }
            // Mixed ends here: the push went ahead of this claim (invariant
            // 1), and the claim covers the whole page again. Fetching ends
            // here too: a later `finish_cpu_acquire` leaves a Gpu page alone.
            st.claim(r.page, ALL_UNITS, epoch);
        }
    }

    /// W41-2: [`note_gpu_write`](OwnershipTable::note_gpu_write) by page
    /// and unit (`claims`: [`claim_page_units`]). A CPU page becomes
    /// `Gpu(epoch)` owning the claim's units; a card-owned one takes the
    /// max epoch and the union of its units and the claim's.
    pub fn note_gpu_write_units(&self, claims: &[(PhysPage, u16)], epoch: GpuEpoch) {
        let mut st = self.lock();
        for &(page, mask) in claims {
            if mask != 0 {
                st.claim(page, mask, epoch);
            }
        }
    }

    /// [`note_gpu_write`](OwnershipTable::note_gpu_write) by page (Wave 14A,
    /// `VICTORY_VK_MEM_CLAIMS_OPT`): each of `pages` (the pages a claim's
    /// runs write bytes on) becomes `Gpu`, its epoch the max of the old one
    /// and `epoch`. One lookup a page: a page in the map already is in
    /// `by_section` too (`State::set` keeps both), so only a CPU-owned page
    /// is inserted. The same end state as `note_gpu_write` of runs on these
    /// pages.
    pub fn note_gpu_write_pages(&self, pages: &[PhysPage], epoch: GpuEpoch) {
        let mut st = self.lock();
        // A page claimed whole owns every unit again.
        if !st.units.is_empty() {
            for p in pages {
                st.units.remove(p);
            }
        }
        if let Store::Dense(slots) = &mut st.store {
            // Wave 15B: one walk of the slots (no `by_section` to keep).
            slots.update_many(pages, |_, o| {
                let claim = match *o {
                    Owner::Cpu => epoch,
                    Owner::Gpu(old) | Owner::Mixed(old) | Owner::Fetching(old) => old.max(&epoch),
                };
                *o = Owner::Gpu(claim);
            });
            return;
        }
        for &p in pages {
            let Store::Hash { owners, .. } = &mut st.store else {
                unreachable!("the map form");
            };
            match owners.get_mut(&p) {
                Some(o) => {
                    let claim = match *o {
                        Owner::Cpu => epoch,
                        Owner::Gpu(old) | Owner::Mixed(old) | Owner::Fetching(old) => {
                            old.max(&epoch)
                        }
                    };
                    *o = Owner::Gpu(claim);
                }
                None => st.set(p, Owner::Gpu(epoch)),
            }
        }
    }

    /// Wave 14A (`VICTORY_VK_MEM_CLAIMS_OPT`): the steady re-claim. Of
    /// `pages` (with `steady[i]`: the guard table has page `i` no-access),
    /// each one that is exactly `Gpu(old)` now becomes `Gpu(old.max(epoch))`
    /// in place, under one hold of the lock; every other page is returned,
    /// in order, for the full claim. Mixed pages go to the full claim (their
    /// pushed runs end there), Fetching ones too (a fetch is in flight; the
    /// full claim waits for its protect lock). A `Gpu` page has no runs in
    /// the engine's `pushed` (a push onto it makes it Mixed in the same
    /// step) and is backed (no path drops a card-owned page's backing,
    /// invariant 4), so only its epoch moves, as the full claim would move it.
    pub fn renew_gpu_claims(
        &self,
        pages: &[PhysPage],
        steady: &[bool],
        epoch: GpuEpoch,
    ) -> Vec<PhysPage> {
        self.renew_gpu_claims_units(pages, &vec![ALL_UNITS; pages.len()], steady, epoch)
    }

    /// W41-2: [`renew_gpu_claims`](OwnershipTable::renew_gpu_claims) of
    /// claims of `masks[i]` of `pages[i]`: a page is renewed in place only
    /// if the card owns every unit of its claim already (`steady[i]`: the
    /// guard table has those units no-access); the full claim would change
    /// only its epoch.
    pub fn renew_gpu_claims_units(
        &self,
        pages: &[PhysPage],
        masks: &[u16],
        steady: &[bool],
        epoch: GpuEpoch,
    ) -> Vec<PhysPage> {
        debug_assert_eq!(pages.len(), steady.len());
        debug_assert_eq!(pages.len(), masks.len());
        let mut rest = Vec::new();
        let mut st = self.lock();
        let State { store, units, .. } = &mut *st;
        // Whether the card owns all of `mask` of `p` (given it is `Gpu`).
        let owns = |p: &PhysPage, mask: u16| units.get(p).is_none_or(|&u| u & mask == mask);
        match store {
            Store::Dense(slots) => {
                // Wave 15B: one walk of the slots in page order. A page
                // that is not exactly `Gpu`, or not steady, is left as it is.
                slots.update_many(pages, |i, o| {
                    if steady[i]
                        && let Owner::Gpu(old) = o
                        && owns(&pages[i], masks[i])
                    {
                        *old = old.max(&epoch);
                    } else {
                        rest.push(pages[i]);
                    }
                });
            }
            Store::Hash { owners, .. } => {
                for (i, (&p, &s)) in pages.iter().zip(steady).enumerate() {
                    if s && owns(&p, masks[i])
                        && let Some(Owner::Gpu(old)) = owners.get_mut(&p)
                    {
                        *old = old.max(&epoch);
                        continue;
                    }
                    rest.push(p);
                }
            }
        }
        rest
    }

    /// A CPU reader (title fetch-before-touch, HLE, DirectStorage) needs
    /// `runs`. Card-owned pages among them become Fetching and go in
    /// `fetch`, with their undrained CPU writes from `log` in `push_first`;
    /// pages already Fetching go in `wait`; CPU-owned pages need nothing.
    ///
    /// `overwrite`: the caller will overwrite every byte of `runs` without
    /// reading them (DirectStorage). Pages the runs cover whole then need no
    /// copy-back: they become CPU-owned at once. Partly covered pages are
    /// fetched as usual.
    pub fn acquire_for_cpu(
        &self,
        runs: &[PhysRange],
        overwrite: bool,
        log: &WriteLog,
    ) -> CopyBackPlan {
        let mut plan = CopyBackPlan::default();
        {
            let covered = if overwrite {
                whole_pages(runs)
            } else {
                HashSet::default()
            };
            // The units the runs touch, per page, in the order of the pages'
            // first runs.
            let mut index: HashMap<PhysPage, usize> = HashMap::default();
            let mut asked: Vec<(PhysPage, u16)> = Vec::new();
            for r in runs {
                if r.len == 0 {
                    continue;
                }
                let m = match crate::guard::unit_mask(r.offset, r.len) {
                    0 => ALL_UNITS,
                    m => m,
                };
                match index.get(&r.page) {
                    Some(&i) => asked[i].1 |= m,
                    None => {
                        index.insert(r.page, asked.len());
                        asked.push((r.page, m));
                    }
                }
            }
            let mut st = self.lock();
            for (page, m) in asked {
                // W41-2: units the card does not own hold the CPU's bytes
                // (a copy-back never writes them): a reader of those only
                // needs nothing, whatever the rest of the page is doing.
                let card = st.card_units(page);
                if card & m == 0 {
                    continue;
                }
                match st.owner(page) {
                    Owner::Cpu => {}
                    // A fetch in flight lands over the title bytes, so even
                    // an overwriting caller waits for it.
                    Owner::Fetching(_) => plan.wait.push(page),
                    Owner::Gpu(e) | Owner::Mixed(e) => {
                        if covered.contains(&page) {
                            st.clear(page);
                        } else {
                            st.set(page, Owner::Fetching(e));
                            if let Some(k) = st.keep.remove(&page) {
                                plan.keep
                                    .extend(k.into_iter().map(|(offset, len)| PhysRange {
                                        page,
                                        offset,
                                        len,
                                    }));
                            }
                            plan.fetch.push(page);
                            plan.units.push(card);
                            plan.after = plan.after.max(&e);
                        }
                    }
                }
            }
        } // the lock is released: the log is never called with it held
        if !plan.fetch.is_empty() {
            plan.push_first = log.pending_on(&plan.fetch);
            if keep_cpu() {
                plan.keep.extend(
                    plan.push_first
                        .iter()
                        .filter(|&&(_, exact)| !exact)
                        .map(|&(r, _)| r),
                );
            } else {
                plan.keep.clear();
            }
        }
        plan
    }

    /// The pages of `runs` where the card owns (or is handing back) a unit
    /// the runs touch, each once, in the order of their first run; empty
    /// when every byte of `runs` is the CPU's (DirectStorage's fast path,
    /// `Engine::acquire_for_overwrite`: one hold of the lock, no allocation).
    pub fn card_touched(&self, runs: &[PhysRange]) -> Vec<PhysPage> {
        let mut out = Vec::new();
        let st = self.lock();
        for r in runs {
            if r.len == 0 {
                continue;
            }
            let card = st.card_units(r.page);
            if card == 0 {
                continue;
            }
            let m = match crate::guard::unit_mask(r.offset, r.len) {
                0 => ALL_UNITS,
                m => m,
            };
            if card & m != 0 && !out.contains(&r.page) {
                out.push(r.page);
            }
        }
        out
    }

    /// The copy-back of `pages` has landed in title memory: Fetching pages
    /// become CPU-owned (pages claimed again meanwhile stay card-owned) and
    /// waiters wake.
    pub fn finish_cpu_acquire(&self, pages: &[PhysPage]) {
        {
            let mut st = self.lock();
            for &page in pages {
                // Only a page still Fetching lands: one claimed again
                // meanwhile is Gpu and stays so.
                if matches!(st.owner(page), Owner::Fetching(_)) {
                    st.clear(page);
                    st.fetched += 1;
                }
            }
        }
        self.fetched.notify_all();
    }

    /// Waits until none of `pages` is Fetching, up to `timeout`. Returns
    /// whether that happened (false on timeout: the caller reports it; on
    /// device loss the backend calls `finish_cpu_acquire` on everything to
    /// release waiters).
    pub fn wait_fetched(&self, pages: &[PhysPage], timeout: Duration) -> bool {
        // A timeout too large for `Instant` is a wait without a deadline.
        let deadline = Instant::now().checked_add(timeout);
        let mut st = self.lock();
        loop {
            if !pages
                .iter()
                .any(|&p| matches!(st.owner(p), Owner::Fetching(_)))
            {
                return true;
            }
            let left = deadline.map_or(Duration::from_secs(3600), |d| {
                d.saturating_duration_since(Instant::now())
            });
            if left.is_zero() {
                return false;
            }
            st = self
                .fetched
                .wait_timeout(st, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// The CPU's drained writes, filtered for pushing (`exact`: the producer
    /// gave exact byte ranges). Exact runs always go (on a card-owned page
    /// they make it Mixed); inexact runs on card-owned pages are refused.
    pub fn plan_push(&self, writes: &[(PhysRange, bool)]) -> PushPlan {
        let mut plan = PushPlan::default();
        // (page, start, end) of runs on CPU-owned pages, bridged below.
        let mut cpu: Vec<(PhysPage, u64, u64)> = Vec::new();
        let mut st = self.lock();
        for &(r, exact) in writes {
            if r.len == 0 {
                continue;
            }
            // W41-2: a run on a page the card owns part of is cut at the
            // card's units. The pieces outside them hold the CPU's bytes and
            // go as written (never bridged: a bridge could reach into a card
            // unit); the pieces inside go as on a card-owned page.
            let card = st.card_units(r.page);
            if card != 0 && card != ALL_UNITS {
                let (out, inside) = split_at_units(r, card);
                plan.runs.extend(out);
                for piece in inside {
                    Self::plan_one(&mut st, &mut plan, &mut cpu, piece, exact);
                }
                continue;
            }
            Self::plan_one(&mut st, &mut plan, &mut cpu, r, exact);
        }
        drop(st);
        // Bridge CPU-owned runs closer than BRIDGE_GAP on the same page.
        cpu.sort_unstable_by_key(|&(p, start, end)| (p.section.0, p.page, start, end));
        let mut cur: Option<(PhysPage, u64, u64)> = None;
        for (page, start, end) in cpu {
            cur = match cur {
                Some((cp, cs, ce)) if cp == page && start.saturating_sub(ce) < BRIDGE_GAP => {
                    Some((cp, cs, ce.max(end)))
                }
                Some(done) => {
                    plan.runs.push(bridged(done));
                    Some((page, start, end))
                }
                None => Some((page, start, end)),
            };
        }
        if let Some(done) = cur {
            plan.runs.push(bridged(done));
        }
        plan.runs
            .sort_by_key(|r| (r.page.section.0, r.page.page, r.offset));
        plan
    }

    /// One run of [`plan_push`](OwnershipTable::plan_push): on a CPU-owned
    /// page into `cpu` (bridged later); on a card-owned page (or inside the
    /// card's units of one) exact runs go and inexact ones are refused.
    fn plan_one(
        st: &mut State,
        plan: &mut PushPlan,
        cpu: &mut Vec<(PhysPage, u64, u64)>,
        r: PhysRange,
        exact: bool,
    ) {
        match st.owner(r.page) {
            Owner::Cpu => {
                let start = u64::from(r.offset);
                cpu.push((r.page, start, start + u64::from(r.len)));
                return;
            }
            Owner::Gpu(e) => {
                if exact {
                    st.set(r.page, Owner::Mixed(e));
                }
            }
            Owner::Mixed(_) => {}
            Owner::Fetching(_) => st.writes_while_fetching += 1,
        }
        // A card-owned page: exact runs go as written, never widened
        // (run 498); inexact ones would overwrite card bytes.
        if exact {
            plan.runs.push(r);
        } else {
            st.refused += 1;
            if keep_cpu() {
                st.keep.entry(r.page).or_default().push((r.offset, r.len));
            }
            plan.refused.push(r);
        }
    }

    /// Splits cold pages for reclaim (invariant 4).
    pub fn split_reclaim(&self, pages: &[PhysPage]) -> Reclaimable {
        let st = self.lock();
        let mut out = Reclaimable::default();
        for &page in pages {
            match st.owner(page) {
                Owner::Cpu => out.now.push(page),
                _ => out.copy_back_first.push(page),
            }
        }
        out
    }

    /// 12-17: every page the card owns now (any state but `Cpu`: what
    /// [`Self::split_reclaim`] would hand back for a copy-back), a snapshot
    /// under one hold of this table's lock. The budget's cold scan skips
    /// them (`Engine::cold_for_reclaim`).
    pub fn card_owned_pages(&self) -> crate::fxhash::FxHashSet<PhysPage> {
        let st = self.lock();
        let mut out = crate::fxhash::FxHashSet::default();
        match &st.store {
            Store::Hash { owners, .. } => out.extend(
                owners
                    .iter()
                    .filter(|(_, o)| crate::copy::card_owned(**o))
                    .map(|(p, _)| *p),
            ),
            Store::Dense(slots) => slots.for_each(|p, o| {
                if crate::copy::card_owned(o) {
                    out.insert(p);
                }
            }),
        }
        out
    }

    /// The page lost its backing or is gone: it is CPU-owned from now on
    /// (title memory is its only copy). Wakes waiters.
    pub fn forget_page(&self, page: PhysPage) {
        self.lock().clear(page);
        self.fetched.notify_all();
    }

    /// Forgets every page in `pages` (all become CPU-owned). Wakes waiters.
    pub fn forget_pages(&self, pages: &[PhysPage]) {
        if pages.is_empty() {
            return;
        }
        {
            let mut st = self.lock();
            for &page in pages {
                st.clear(page);
            }
        }
        self.fetched.notify_all();
    }

    /// xmem freed section `s`: forgets every page of it. Wakes waiters.
    pub fn drop_section(&self, s: SectionId) {
        {
            let mut st = self.lock();
            if !st.units.is_empty() {
                st.units.retain(|p, _| p.section != s);
            }
            match &mut st.store {
                Store::Hash { owners, by_section } => {
                    if let Some(pages) = by_section.remove(&s) {
                        for page in pages {
                            owners.remove(&PhysPage { section: s, page });
                        }
                    }
                }
                Store::Dense(slots) => slots.drop_section(s, |_, _| {}),
            }
        }
        self.fetched.notify_all();
    }

    /// `gpu_owned`, `mixed` and `fetching` are the pages in that state now
    /// (counted over the card-owned pages only: 11 at the house, a few
    /// hundred at most); the rest are all-time totals.
    pub fn counters(&self) -> OwnCounters {
        let st = self.lock();
        let mut c = OwnCounters {
            fetched: st.fetched,
            refused: st.refused,
            writes_while_fetching: st.writes_while_fetching,
            partial: st.units.len() as u64,
            ..OwnCounters::default()
        };
        let mut count = |o: Owner| match o {
            Owner::Cpu => {}
            Owner::Gpu(_) => c.gpu_owned += 1,
            Owner::Mixed(_) => c.mixed += 1,
            Owner::Fetching(_) => c.fetching += 1,
        };
        match &st.store {
            Store::Hash { owners, .. } => owners.values().for_each(|o| count(*o)),
            Store::Dense(slots) => slots.for_each(|_, o| count(o)),
        }
        c
    }
}

fn bridged((page, start, end): (PhysPage, u64, u64)) -> PhysRange {
    PhysRange {
        page,
        offset: start as u32,
        len: (end - start) as u32,
    }
}

impl Default for OwnershipTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::{Backing, PageTable};
    use crate::table::RangeTable;
    use crate::{ArenaId, Class, Home, Kind, Range};
    use std::sync::Arc;

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }
    fn run(page: u32, offset: u32, len: u32) -> PhysRange {
        PhysRange {
            page: pg(page),
            offset,
            len,
        }
    }
    const E1: GpuEpoch = GpuEpoch([1, 0, 0]);
    const E5: GpuEpoch = GpuEpoch([5, 0, 0]);

    #[test]
    fn a_card_written_page_is_fetched_after_its_epoch_then_cpu_owned() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(3, 0x100, 0x10)], E5); // part of the page
        let p = o.acquire_for_cpu(&[run(3, 0x10, 4)], false, &log);
        assert_eq!((p.fetch.clone(), p.after), (vec![pg(3)], E5));
        assert!(p.wait.is_empty() && p.push_first.is_empty());
        assert_eq!(o.owner(pg(3)), Owner::Fetching(E5));
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.owner(pg(3)), Owner::Cpu);
        assert!(o.acquire_for_cpu(&[run(3, 0, 4)], false, &log).is_empty());
        assert_eq!(o.counters().fetched, 1);
    }

    #[test]
    fn inexact_cpu_writes_never_overwrite_card_bytes() {
        let o = OwnershipTable::new();
        o.note_gpu_write(&[run(4, 0, 0x1_0000)], E1);
        let p = o.plan_push(&[(run(4, 0, 0x1_0000), false), (run(4, 0x20, 8), true)]);
        assert_eq!(p.runs, vec![run(4, 0x20, 8)]);
        assert_eq!(p.refused, vec![run(4, 0, 0x1_0000)]);
        assert_eq!(o.owner(pg(4)), Owner::Mixed(E1));
        assert_eq!(o.counters().refused, 1);
    }

    #[test]
    fn cpu_owned_pages_push_everything() {
        let o = OwnershipTable::new();
        let p = o.plan_push(&[(run(1, 0, 0x1_0000), false), (run(2, 0x20, 8), true)]);
        let bytes: u64 = p.runs.iter().map(|r| u64::from(r.len)).sum();
        assert!(bytes >= 0x1_0000 + 8);
        assert!(p.refused.is_empty());
        assert!(p.runs.iter().all(|r| r.page == pg(1) || r.page == pg(2)));
    }

    #[test]
    fn a_second_reader_waits_for_the_first_fetch() {
        let o = Arc::new(OwnershipTable::new());
        let log = WriteLog::new();
        o.note_gpu_write(&[run(5, 0, 4)], E5);
        let first = o.acquire_for_cpu(&[run(5, 0, 4)], false, &log);
        assert_eq!(first.fetch, vec![pg(5)]);
        let second = o.acquire_for_cpu(&[run(5, 8, 4)], false, &log);
        assert!(second.fetch.is_empty());
        assert_eq!(second.wait, vec![pg(5)]);
        assert!(!o.wait_fetched(&second.wait, Duration::from_millis(10)));
        let waiter = {
            let o = o.clone();
            std::thread::spawn(move || o.wait_fetched(&[pg(5)], Duration::from_secs(10)))
        };
        std::thread::sleep(Duration::from_millis(20));
        o.finish_cpu_acquire(&first.fetch);
        assert!(waiter.join().unwrap());
        assert_eq!(o.owner(pg(5)), Owner::Cpu);
    }

    #[test]
    fn a_page_claimed_again_while_fetching_stays_card_owned() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(6, 0, 4)], E1);
        let p = o.acquire_for_cpu(&[run(6, 0, 4)], false, &log);
        o.note_gpu_write(&[run(6, 0, 4)], E5);
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.owner(pg(6)), Owner::Gpu(E5));
    }

    #[test]
    fn copy_back_pushes_undrained_cpu_writes_first() {
        // Invariant 2: an exact CPU write logged after the last drain sits on
        // a card-owned page; the copy-back must push it first.
        let pool = Range::new(1 << 34, 1 << 30);
        let mut ranges = RangeTable::new();
        ranges
            .insert(
                pool,
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap();
        let pages = PageTable::new(pool);
        pages.map(pool.start, pg(7));
        pages.set_backing(pg(7), Backing { block: 0, page: 0 });
        let log = WriteLog::new();
        let o = OwnershipTable::new();
        o.note_gpu_write(&[run(7, 0, 0x1_0000)], E1);
        log.record(
            &ranges,
            &pages,
            Range::new(pool.start + 0x40, 8),
            crate::Producer::Hle,
        );
        let p = o.acquire_for_cpu(&[run(7, 0x1000, 4)], false, &log);
        assert_eq!(p.fetch, vec![pg(7)]);
        assert_eq!(p.push_first, vec![(run(7, 0x40, 8), true)]);
    }

    #[test]
    fn an_overwrite_of_whole_pages_needs_no_copy_back() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(8, 0, 4), run(9, 0, 4)], E5);
        let p = o.acquire_for_cpu(&[run(8, 0, 0x1_0000), run(9, 0, 0x100)], true, &log);
        assert_eq!(p.fetch, vec![pg(9)]); // 9 is only partly overwritten
        assert_eq!(o.owner(pg(8)), Owner::Cpu);
    }

    #[test]
    fn reclaim_split_and_cleanup() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4)], E1);
        o.note_gpu_write(&[run(2, 0, 4)], E1);
        let f = o.acquire_for_cpu(&[run(2, 0, 4)], false, &log);
        assert_eq!(f.fetch, vec![pg(2)]);
        let r = o.split_reclaim(&[pg(0), pg(1), pg(2)]);
        assert_eq!(r.now, vec![pg(0)]);
        assert_eq!(r.copy_back_first, vec![pg(1), pg(2)]);
        o.forget_page(pg(1));
        assert_eq!(o.owner(pg(1)), Owner::Cpu);
        let other = PhysPage {
            section: SectionId(2),
            page: 0,
        };
        o.note_gpu_write(
            &[PhysRange {
                page: other,
                offset: 0,
                len: 4,
            }],
            E1,
        );
        o.drop_section(SectionId(1));
        assert_eq!(o.owner(pg(2)), Owner::Cpu);
        assert!(o.wait_fetched(&[pg(2)], Duration::from_millis(1)));
        assert_eq!(o.owner(other), Owner::Gpu(E1));
    }

    #[test]
    fn mixed_pages_over_two_submissions() {
        // Submission 1: the card claims page 1. Between: exact and inexact
        // CPU writes. Submission 2: push (exact only), then the card claims
        // page 1 again; a reader then waits for submission 2's epoch.
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 0x100)], E1);
        let p = o.plan_push(&[(run(1, 0x200, 0x10), true), (run(1, 0, 0x1_0000), false)]);
        assert_eq!(p.runs, vec![run(1, 0x200, 0x10)]);
        assert_eq!(o.owner(pg(1)), Owner::Mixed(E1));
        o.note_gpu_write(&[run(1, 0x300, 0x10)], E5);
        assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
        let c = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        assert_eq!(c.after, E5);
        o.finish_cpu_acquire(&c.fetch);
        // After the fetch the page is the CPU's: inexact writes push again.
        let p = o.plan_push(&[(run(1, 0, 0x1_0000), false)]);
        assert!(p.refused.is_empty());
    }

    #[test]
    fn two_threads_acquire_disjoint_pages_concurrently() {
        let o = Arc::new(OwnershipTable::new());
        let log = Arc::new(WriteLog::new());
        let pages_of = |base: u32| (base..base + 64).collect::<Vec<u32>>();
        for base in [100u32, 200] {
            let runs: Vec<PhysRange> = pages_of(base).iter().map(|&p| run(p, 0, 4)).collect();
            o.note_gpu_write(&runs, E5);
        }
        let workers: Vec<_> = [100u32, 200]
            .into_iter()
            .map(|base| {
                let (o, log) = (o.clone(), log.clone());
                std::thread::spawn(move || {
                    let mut got = 0;
                    for p in pages_of(base) {
                        let plan = o.acquire_for_cpu(&[run(p, 0x10, 4)], false, &log);
                        assert_eq!((plan.fetch.clone(), plan.after), (vec![pg(p)], E5));
                        assert!(plan.wait.is_empty());
                        o.finish_cpu_acquire(&plan.fetch);
                        got += plan.fetch.len();
                    }
                    got
                })
            })
            .collect();
        let total: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
        assert_eq!(total, 128);
        let c = o.counters();
        assert_eq!((c.fetched, c.gpu_owned, c.fetching), (128, 0, 0));
        assert!(
            (100..164)
                .chain(200..264)
                .all(|p| o.owner(pg(p)) == Owner::Cpu)
        );
    }

    #[test]
    fn claim_epochs_take_the_max_queue_by_queue() {
        let o = OwnershipTable::new();
        o.note_gpu_write(&[run(1, 0, 4)], GpuEpoch([5, 0, 2]));
        o.note_gpu_write(&[run(1, 8, 4)], GpuEpoch([1, 7, 0]));
        assert_eq!(o.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 7, 2])));
        // An older epoch on every queue changes nothing.
        o.note_gpu_write(&[run(1, 8, 4)], GpuEpoch([0, 0, 1]));
        assert_eq!(o.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 7, 2])));
        // A Mixed page keeps its epoch's max too, and ends Gpu.
        o.plan_push(&[(run(1, 0x40, 4), true)]);
        assert_eq!(o.owner(pg(1)), Owner::Mixed(GpuEpoch([5, 7, 2])));
        o.note_gpu_write(&[run(1, 0, 4)], GpuEpoch([0, 9, 9]));
        assert_eq!(o.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 9, 9])));
        // One call, two runs on one page: both count.
        o.note_gpu_write(&[run(2, 0, 4), run(2, 8, 4)], GpuEpoch([0, 0, 3]));
        assert_eq!(o.owner(pg(2)), Owner::Gpu(GpuEpoch([0, 0, 3])));
    }

    #[test]
    fn a_fetching_page_claimed_again_takes_the_max_epoch() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4)], GpuEpoch([5, 0, 0]));
        let p = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        assert_eq!(p.after, GpuEpoch([5, 0, 0]));
        o.note_gpu_write(&[run(1, 0, 4)], GpuEpoch([2, 6, 0]));
        assert_eq!(o.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 6, 0])));
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.owner(pg(1)), Owner::Gpu(GpuEpoch([5, 6, 0])));
        assert_eq!(o.counters().fetched, 0); // it did not end as the CPU's
        // The next reader waits for the later claim on both queues.
        let again = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        assert_eq!(again.after, GpuEpoch([5, 6, 0]));
    }

    #[test]
    fn push_bridges_small_gaps_on_cpu_owned_pages_and_never_on_card_owned_ones() {
        let o = OwnershipTable::new();
        // Page 1 is CPU-owned: 0x10..0x18 and 0xE0..0xE8 (gap 200 < 256) are
        // one run; 0x1000.. (gap far over 256) is another. Overlapping and
        // touching runs merge as well.
        let p = o.plan_push(&[
            (run(1, 0xE0, 8), true),
            (run(1, 0x10, 8), true),
            (run(1, 0x1000, 8), true),
            (run(1, 0x1004, 8), true),
        ]);
        assert_eq!(p.runs, vec![run(1, 0x10, 0xD8), run(1, 0x1000, 0xC)]);
        // The gap of exactly 256 bytes is not bridged.
        let p = o.plan_push(&[(run(3, 0, 8), true), (run(3, 8 + 256, 8), true)]);
        assert_eq!(p.runs, vec![run(3, 0, 8), run(3, 264, 8)]);
        // Runs on different pages never merge, even when adjacent in memory.
        let p = o.plan_push(&[(run(4, 0xFFF8, 8), true), (run(5, 0, 8), true)]);
        assert_eq!(p.runs, vec![run(4, 0xFFF8, 8), run(5, 0, 8)]);
        // Page 2 is card-owned: the same close runs stay exactly as written.
        o.note_gpu_write(&[run(2, 0, 4)], E1);
        let p = o.plan_push(&[(run(2, 0xE0, 8), true), (run(2, 0x10, 8), true)]);
        assert_eq!(p.runs, vec![run(2, 0x10, 8), run(2, 0xE0, 8)]);
        assert!(p.refused.is_empty());
        assert_eq!(o.owner(pg(2)), Owner::Mixed(E1));
    }

    #[test]
    fn drop_section_wakes_a_waiter() {
        let o = Arc::new(OwnershipTable::new());
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4)], E5);
        let p = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        assert_eq!(p.fetch, vec![pg(1)]);
        let waiter = {
            let o = o.clone();
            std::thread::spawn(move || {
                let t = Instant::now();
                let done = o.wait_fetched(&[pg(1)], Duration::from_secs(30));
                (done, t.elapsed())
            })
        };
        std::thread::sleep(Duration::from_millis(30));
        o.drop_section(SectionId(1));
        let (done, waited) = waiter.join().unwrap();
        assert!(done);
        assert!(waited < Duration::from_secs(10), "woken, not timed out");
        assert_eq!(o.owner(pg(1)), Owner::Cpu);
        // The finish of a page that is gone is harmless.
        o.finish_cpu_acquire(&p.fetch);
        assert_eq!(o.counters().fetched, 0);
    }

    #[test]
    fn forget_page_wakes_a_waiter_too() {
        let o = Arc::new(OwnershipTable::new());
        let log = WriteLog::new();
        o.note_gpu_write(&[run(2, 0, 4)], E1);
        o.acquire_for_cpu(&[run(2, 0, 4)], false, &log);
        let waiter = {
            let o = o.clone();
            std::thread::spawn(move || o.wait_fetched(&[pg(2)], Duration::from_secs(30)))
        };
        std::thread::sleep(Duration::from_millis(30));
        o.forget_page(pg(2));
        assert!(waiter.join().unwrap());
    }

    #[test]
    fn other_readers_and_overwrites_wait_for_a_fetch_in_flight() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4)], E1);
        let first = o.acquire_for_cpu(&[run(1, 0, 4)], false, &log);
        // Even a whole-page overwrite must not race the copy-back landing.
        let w = o.acquire_for_cpu(&[run(1, 0, 0x1_0000)], true, &log);
        assert!(w.fetch.is_empty());
        assert_eq!(w.wait, vec![pg(1)]);
        assert_eq!(o.owner(pg(1)), Owner::Fetching(E1));
        // A plan_push of a write on a Fetching page is counted.
        let p = o.plan_push(&[(run(1, 0x20, 4), true), (run(1, 0, 0x1_0000), false)]);
        assert_eq!(p.runs, vec![run(1, 0x20, 4)]);
        assert_eq!(p.refused.len(), 1);
        assert_eq!(o.counters().writes_while_fetching, 2);
        o.finish_cpu_acquire(&first.fetch);
        assert!(o.acquire_for_cpu(&[run(1, 0, 4)], false, &log).is_empty());
    }

    #[test]
    fn overwrite_coverage_counts_the_union_of_runs() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4), run(2, 0, 4)], E1);
        let p = o.acquire_for_cpu(
            &[
                run(1, 0x8000, 0x8000),
                run(1, 0, 0x8000),
                run(2, 0, 0x8000),
                run(2, 0x8001, 0x7FFF), // a one-byte hole at 0x8000
            ],
            true,
            &log,
        );
        assert_eq!(p.fetch, vec![pg(2)]);
        assert_eq!(o.owner(pg(1)), Owner::Cpu);
    }

    /// Wave 14A: the claim by page ends where the claim by runs ends, for
    /// every state a page can be in, and keeps `by_section` (drop_section
    /// forgets every page it claimed).
    #[test]
    fn note_by_page_ends_as_note_by_runs() {
        let build = || {
            let o = OwnershipTable::new();
            let log = WriteLog::new();
            o.note_gpu_write(&[run(1, 0, 4), run(2, 0, 4), run(3, 0, 4)], E1);
            o.plan_push(&[(run(2, 0x10, 4), true)]); // Mixed
            o.acquire_for_cpu(&[run(3, 0, 4)], false, &log); // Fetching
            o
        };
        let (a, b) = (build(), build());
        let e = GpuEpoch([2, 9, 0]);
        a.note_gpu_write(
            &[
                run(1, 0, 4),
                run(1, 8, 4),
                run(2, 0, 4),
                run(3, 0, 4),
                run(4, 0, 4),
            ],
            e,
        );
        b.note_gpu_write_pages(&[pg(1), pg(2), pg(3), pg(4)], e);
        for p in 0..6 {
            assert_eq!(a.owner(pg(p)), b.owner(pg(p)), "page {p}");
        }
        assert_eq!(b.owner(pg(4)), Owner::Gpu(e));
        assert_eq!(b.owner(pg(1)), Owner::Gpu(E1.max(&e)));
        assert_eq!(a.counters(), b.counters());
        b.drop_section(SectionId(1));
        assert_eq!(b.counters().gpu_owned, 0);
        assert!((0..6).all(|p| b.owner(pg(p)) == Owner::Cpu));
    }

    /// Wave 14A: the steady re-claim moves only exact `Gpu` pages the guard
    /// table says are no-access; every other page is handed back, in order.
    #[test]
    fn renew_moves_only_steady_gpu_pages() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(
            &[run(1, 0, 4), run(2, 0, 4), run(3, 0, 4), run(5, 0, 4)],
            E1,
        );
        o.plan_push(&[(run(2, 0x10, 4), true)]); // Mixed
        o.acquire_for_cpu(&[run(3, 0, 4)], false, &log); // Fetching
        let pages = [pg(1), pg(2), pg(3), pg(4), pg(5)];
        // Page 5 is card-owned but its guard is not no-access: full claim.
        let steady = [true, true, true, true, false];
        let rest = o.renew_gpu_claims(&pages, &steady, E5);
        assert_eq!(rest, vec![pg(2), pg(3), pg(4), pg(5)]);
        assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
        assert_eq!(o.owner(pg(2)), Owner::Mixed(E1), "untouched");
        assert_eq!(o.owner(pg(3)), Owner::Fetching(E1), "untouched");
        assert_eq!(o.owner(pg(4)), Owner::Cpu, "untouched");
        assert_eq!(o.owner(pg(5)), Owner::Gpu(E1), "untouched");
        // An older epoch never moves a claim back.
        assert_eq!(
            o.renew_gpu_claims(&[pg(1)], &[true], E1),
            Vec::<PhysPage>::new()
        );
        assert_eq!(o.owner(pg(1)), Owner::Gpu(E5));
        let c = o.counters();
        assert_eq!((c.gpu_owned, c.mixed, c.fetching), (2, 1, 1));
    }

    #[test]
    fn counters_report_pages_by_state() {
        let o = OwnershipTable::new();
        let log = WriteLog::new();
        o.note_gpu_write(&[run(1, 0, 4), run(2, 0, 4), run(3, 0, 4)], E1);
        o.plan_push(&[(run(2, 0, 4), true)]);
        o.acquire_for_cpu(&[run(3, 0, 4)], false, &log);
        let c = o.counters();
        assert_eq!((c.gpu_owned, c.mixed, c.fetching), (1, 1, 1));
        o.drop_section(SectionId(1));
        let c = o.counters();
        assert_eq!((c.gpu_owned, c.mixed, c.fetching), (0, 0, 0));
    }
}
