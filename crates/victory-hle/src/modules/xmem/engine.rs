//! xmem ↔ the vk backend's memory engine (WP-M7, owner vk-mem; S6's hle
//! half plus the feed). Design: `victory-notes/vk/mem-guards-2026-12-02.md`
//! and `vk/mem-signatures-2026-12-02.md`. Active only with
//! `VICTORY_BACKEND=vk`, once victory-gpu hands over the engine
//! (`victory_gpu::on_vk_engine`, vk-lead's seam); with the D3D12 backend
//! nothing here runs and xmem behaves exactly as before.
//!
//! What it does:
//! - **Section ids.** Each xmem section gets a `victory_mem::SectionId`,
//!   assigned on first use and stable for the section's life. A title
//!   physical page is `PhysPage { section, page: index in the section }`.
//! - **The feed.** Every view xmem maps or unmaps is told to the engine
//!   (`Engine::map`/`unmap` per 64 KiB page; the page table ignores
//!   addresses outside its window). Bytes our own views write into pages
//!   (DirectStorage, `pages_written`) are `record_phys(DirectStorage)`.
//!   A section's free is `Engine::drop_section`. `attach` replays every view
//!   that already exists.
//! - **The protector** (`victory_mem::engine::Protector`): a `GuardOp` on a
//!   physical page sets that protection on its units at **every** title
//!   view that shows the page (xmem's `shown`, the 0x4 aliases included):
//!   one `VirtualProtect` per contiguous run of units per view. Our own
//!   section view (`Section::alias`) is never protected: DirectStorage and
//!   the copy-back write through it.
//! - **The fault handler** (a vectored handler, installed once by `attach`,
//!   first in line). An access violation at a title view is resolved to
//!   `(PhysPage, offset)` ([`phys_of`]) and handed to `Engine::on_touch`. On
//!   anything but `Touch::NotOurs` the thread resumes and retries the
//!   access; on `NotOurs` the fault goes on to the next handler. A page in a
//!   CPU watch (`Engine::watch_cpu`, WP-M19: the title's descriptor heaps)
//!   is tracked by the guard table like a backed page, so it is ours here
//!   too: new views of it are protected (`guard_new_view`), a stale fault is
//!   settled (`settled`), and a store answers `Touch::Watched`.
//!
//! Rules for the handler (lessons: TITLE-GUARDS.md, run 661; vk-lead
//! 12-02):
//! - It never takes a lock the submitting thread can hold while it waits
//!   for this thread. `on_touch` may block on a fetch (the backend's
//!   copy-back), so the handler must not hold xmem's `PHYSICAL` lock, or
//!   anything else, across that call.
//! - The `Opened` path allocates nothing and makes one `VirtualProtect`
//!   per view of the page.
//! - Resolving an address must not wait on xmem's `PHYSICAL` lock for long
//!   (a title thread mapping under that lock can fault on another page).
//!   Keep a resolver of its own: a snapshot or a separate lock, updated by
//!   the feed.
//!
//! Reference (console semantics of what the title does with these views):
//! `D:/Games/gdkdocs/features/console/memory/` (system-memory-details,
//! virtual-memory-allocator, writeable-file-mappings) and
//! `features/console/storage/directstorage/` (completions write through
//! our views). Local reference only; nothing from it goes into code
//! comments verbatim.

//! Locks, in the order they are taken (never the other way round):
//! xmem's `PHYSICAL` (every feed call runs under it) → the resolver's
//! `RwLock` (taken for a moment: no `Engine` call, no syscall but
//! `VirtualProtect`, nothing that waits on another thread inside it) → the
//! engine's own locks. The engine calls the protector while holding some of
//! its locks, so nothing here calls into the engine with the resolver held.
//! The handler takes the resolver for one lookup, lets go, and only then
//! calls `on_touch`.
//!
//! Not in the resolver: the ring's pages (`ring`; copies in an arena, not
//! views) and our own section views.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{
    Arc, LazyLock, Mutex, MutexGuard, Once, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
    Weak,
};

use victory_mem::ceiling;
use victory_mem::engine::{PageBytes, Protector, Touch};
use victory_mem::guard::{GuardOp, Protect, UNIT};
use victory_mem::{Engine, PhysPage, PhysRange, Producer, Range, SectionId};
use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    VirtualProtect, VirtualQuery,
};

use super::{PAGE, Section, Slice, physical};

/// Registers [`attach`] with victory-gpu's `on_vk_engine` (called from
/// xmem's module init; the backend calls it once it exists, or at once if
/// it already does). Idempotent.
pub(crate) fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| victory_gpu::on_vk_engine(attach));
}

/// What `attach` leaves: the engine and the resolver. Made once per attach,
/// leaked (the handler may be running on it when a test detaches).
struct State {
    engine: Arc<Engine>,
    views: Views,
}

/// The attached state; null when xmem is not attached (the D3D12 backend,
/// or before the vk backend exists). The feed's fast path is one load of it.
static STATE: AtomicPtr<State> = AtomicPtr::new(std::ptr::null_mut());

fn state() -> Option<&'static State> {
    // SAFETY: null, or a `State` leaked by `attach`, never freed.
    unsafe { STATE.load(Ordering::Acquire).as_ref() }
}

/// The attached engine (`finals.rs`'s title events), if any.
pub(super) fn attached_engine() -> Option<&'static Engine> {
    state().map(|s| &*s.engine)
}

/// Connects xmem to `engine`: replays every existing view into it,
/// registers the protector, installs the fault handler. Once per process
/// (a second call is ignored, except in tests after [`detach`]).
pub(crate) fn attach(engine: Arc<Engine>) {
    // Every `map`/`unmap` runs under this lock: each is in the replay below
    // or sees the state once it is stored.
    let physical = physical();
    if !STATE.load(Ordering::Acquire).is_null() {
        return;
    }
    let state: &'static State = Box::leak(Box::new(State {
        engine,
        views: Views::default(),
    }));
    for (&base, (len, slice)) in &physical.views {
        state
            .views
            .insert(base, *len, id_of(&slice.section), slice.index as u32);
        for k in 0..len.div_ceil(PAGE) {
            state.engine.map(
                (base + k * PAGE) as u64,
                PhysPage {
                    section: id_of(&slice.section),
                    page: (slice.index + k) as u32,
                },
            );
        }
    }
    state.engine.set_protector(Box::new(XProtector(state)));
    state.engine.set_page_bytes(Box::new(XPageBytes));
    install_handler();
    STATE.store(std::ptr::from_ref(state).cast_mut(), Ordering::Release);
}

/// Disconnects (tests only): xmem stops feeding, the handler passes every
/// fault on. Protections already set stay as they are.
#[cfg(test)]
pub(crate) fn detach() {
    let _physical = physical();
    STATE.store(std::ptr::null_mut(), Ordering::Release);
}

/// The physical page title address `addr` shows, with the byte offset in
/// it, from xmem's views (any view, inside the page table's window or
/// not). `None` if no view shows a page there. Never waits on the
/// `PHYSICAL` lock (see the module doc).
pub(crate) fn phys_of(addr: usize) -> Option<(PhysPage, u32)> {
    state()?.views.resolve(addr)
}

// ---- section ids --------------------------------------------------------

/// The next id: counted up, never given twice (a section's id is made when
/// it is first fed and stays its own until it is freed).
static NEXT_SECTION: AtomicU32 = AtomicU32::new(1);

/// The live sections that have an id, by id (for [`XPageBytes`]); a section
/// leaves it when it is freed ([`dropped`]). A leaf lock: nothing is called
/// while it is held.
static SECTIONS: LazyLock<Mutex<HashMap<u32, Weak<Section>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn sections() -> MutexGuard<'static, HashMap<u32, Weak<Section>>> {
    SECTIONS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `section`'s id, made on first use. `u32::MAX` has no encoding in the
/// engine, so the counter stops short of it.
fn id_of(section: &Arc<Section>) -> SectionId {
    let id = section.4.load(Ordering::Acquire);
    if id != 0 {
        return SectionId(id);
    }
    let mut known = sections();
    // Made by another thread while this one waited.
    let id = section.4.load(Ordering::Acquire);
    if id != 0 {
        return SectionId(id);
    }
    let fresh = NEXT_SECTION.fetch_add(1, Ordering::Relaxed);
    assert!(fresh < u32::MAX - 1, "xmem: out of section ids");
    known.insert(fresh, Arc::downgrade(section));
    section.4.store(fresh, Ordering::Release);
    SectionId(fresh)
}

// ---- the resolver and the protector ----------------------------------------

/// What a view shows: one section's pages from `first` on.
struct ViewInfo {
    len: usize,
    section: SectionId,
    first: u32,
}

/// Where a page shows: the address of its first byte in a view, and that
/// view's base (a protection spans only one view).
struct Shown {
    at: usize,
    view: usize,
    /// What we set at this address, per 4 KiB unit (`VICTORY_VK_VP_SHADOW`,
    /// [`shadow`]): bits 0-15 read-only, 16-31 no-access, neither = the
    /// read-write a fresh view starts with. Changed only under the page's
    /// [`stripe`] lock together with the `VirtualProtect` it mirrors, so it
    /// is the OS truth of this address for every unit we ever set.
    prot: AtomicU32,
}

#[derive(Default)]
struct Resolver {
    /// Every title view xmem has mapped, by address.
    views: BTreeMap<usize, ViewInfo>,
    /// Every address each page shows at now.
    shown: HashMap<PhysPage, Vec<Shown>>,
}

/// A range of one view to give one protection.
#[derive(Clone, Copy)]
struct Seg<'a> {
    at: usize,
    len: usize,
    view: usize,
    prot: u32,
    /// The shadow of the page this range lies in, and the units of it the
    /// range covers (merged ranges keep their pieces' shadows apart).
    shadow: Option<(&'a AtomicU32, u16)>,
}

/// The title's views, kept by the feed: what the handler resolves a fault
/// address with and what the protector sets protections through. Its lock is
/// its own (see the module doc).
#[derive(Default)]
struct Views {
    resolver: RwLock<Resolver>,
}

impl Views {
    fn read(&self) -> RwLockReadGuard<'_, Resolver> {
        self.resolver.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, Resolver> {
        self.resolver
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// A view of `len` bytes at `base` shows `section`'s pages from `first`.
    fn insert(&self, base: usize, len: usize, section: SectionId, first: u32) {
        let mut r = self.write();
        r.views.insert(
            base,
            ViewInfo {
                len,
                section,
                first,
            },
        );
        for k in 0..len.div_ceil(PAGE) {
            let page = PhysPage {
                section,
                page: first + k as u32,
            };
            // A view starts read-write (xmem maps it so): nothing of ours.
            r.shown.entry(page).or_default().push(Shown {
                at: base + k * PAGE,
                view: base,
                prot: AtomicU32::new(0),
            });
        }
    }

    /// The view at `base` is going away.
    fn remove(&self, base: usize, len: usize, section: SectionId, first: u32) {
        let mut r = self.write();
        r.views.remove(&base);
        for k in 0..len.div_ceil(PAGE) {
            let page = PhysPage {
                section,
                page: first + k as u32,
            };
            if let Some(at) = r.shown.get_mut(&page) {
                at.retain(|s| s.at != base + k * PAGE);
                if at.is_empty() {
                    r.shown.remove(&page);
                }
            }
        }
    }

    fn resolve(&self, addr: usize) -> Option<(PhysPage, u32)> {
        self.read().resolve(addr)
    }

    /// Sets each op's protection on its units at every view that shows the
    /// page: one `VirtualProtect` per contiguous run of units per view (runs
    /// of consecutive pages of one view are one, with several ops).
    ///
    /// `VICTORY_VK_VP_SHADOW` (default on, [`shadow::on`]): a run whose
    /// units all have that protection at a view already is not set again
    /// there (each view's shadow says what we set), and a fault's open
    /// ([`shadow::fault_page`]) opens the faulting view only.
    fn protect(&self, ops: &[GuardOp]) {
        self.protect_filtered(ops, None);
    }

    /// Wave H11a: opens `ops` only at virtual aliases overlapping `target`
    /// when `VICTORY_VK_VP_SHADOW` is active (`Protect::Open` only; other
    /// aliases stay write-guarded in the shadow, saving both the kernel-open
    /// and subsequent re-arm `VirtualProtect` TLB shootdowns).
    fn protect_in_range(&self, ops: &[GuardOp], target: Range) {
        self.protect_filtered(ops, Some(target));
    }

    fn protect_filtered(&self, ops: &[GuardOp], target: Option<Range>) {
        let r = self.read();
        let shadow = shadow::on();
        let filter = target.filter(|_| shadow);
        match ops {
            [] => {}
            // The fault path's one op: nothing allocated.
            [op] => {
                let _s = shadow.then(|| stripe::lock_one(op.page));
                if filter.is_none()
                    && shadow
                    && let Some(at) = shadow::fault_view(op)
                    && let Some(s) = r.shown_at(op.page, at)
                {
                    // The faulting view only, whatever its shadow says (the
                    // thread retries there). The other views keep what they
                    // have: stricter than the table, never looser, and a
                    // store through one of them faults and opens it in turn.
                    // Each run is widened over the units next to it that are
                    // open already, here or at another view (never armed:
                    // an armed unit is read-only at every view), so a page a
                    // texture guard opened whole at one view opens whole here
                    // at the first fault too, not one fault a unit.
                    let views = r.shown.get(&op.page).map_or(&[][..], |v| v.as_slice());
                    let open_any = views.iter().fold(0u16, |m, v| {
                        m | shadow::units_at(v.prot.load(Ordering::Relaxed), Protect::Open)
                    });
                    let units = shadow::widen(op.units, op.units | open_any);
                    let prot = os_protection(op.to);
                    each_run(units, |first, n| {
                        apply(&Seg {
                            at: s.at + first * UNIT as usize,
                            len: n * UNIT as usize,
                            view: s.view,
                            prot,
                            shadow: Some((&s.prot, ((((1u32 << n) - 1) << first) & 0xffff) as u16)),
                        })
                    });
                    let others = r
                        .shown
                        .get(&op.page)
                        .map_or(0, |v| v.len().saturating_sub(1));
                    victory_mem::engine::note_os_skips(others as u64);
                } else {
                    let mut skipped = 0;
                    r.segments_filtered(op, filter, |seg| apply(&seg), shadow, &mut skipped);
                    victory_mem::engine::note_os_skips(skipped);
                }
            }
            _ => {
                // Sorting by address reorders the ops: first leave each unit
                // only its last op (a call may open a unit and guard it
                // again; `fold_ops`), so the order no longer matters.
                let ops = victory_mem::guard::fold_ops(ops);
                let _s = shadow.then(|| stripe::lock_many(ops.iter().map(|o| o.page)));
                let mut segs: Vec<Seg> = Vec::new();
                let mut skipped = 0;
                for op in ops.iter() {
                    r.segments_filtered(op, filter, |seg| segs.push(seg), shadow, &mut skipped);
                }
                victory_mem::engine::note_os_skips(skipped);
                segs.sort_unstable_by_key(|s| s.at);
                let mut run: Option<Seg> = None;
                let mut start = 0;
                for (i, seg) in segs.iter().enumerate() {
                    run = match run {
                        Some(mut last)
                            if last.view == seg.view
                                && last.prot == seg.prot
                                && last.at + last.len == seg.at =>
                        {
                            last.len += seg.len;
                            Some(last)
                        }
                        Some(last) => {
                            apply_run(&last, &segs[start..i]);
                            start = i;
                            Some(Seg {
                                shadow: None,
                                ..*seg
                            })
                        }
                        None => Some(Seg {
                            shadow: None,
                            ..*seg
                        }),
                    };
                }
                if let Some(last) = run {
                    apply_run(&last, &segs[start..]);
                }
            }
        }
    }
}

impl Resolver {
    /// The page `addr` shows, and the offset in it.
    fn resolve(&self, addr: usize) -> Option<(PhysPage, u32)> {
        let (&base, view) = self.views.range(..=addr).next_back()?;
        let within = addr - base;
        if within >= view.len {
            return None;
        }
        Some((
            PhysPage {
                section: view.section,
                page: view.first + (within / PAGE) as u32,
            },
            (within % PAGE) as u32,
        ))
    }

    /// The ranges `op` covers, one per run of its units at each view. With
    /// `skip` (the shadow on): at each view, only runs that change a unit;
    /// a run may take in units outside `op` that have its protection there
    /// already, so it is never cut in more pieces than `op`'s own runs.
    /// `skipped` counts the runs left out.
    fn segments_filtered<'a>(
        &'a self,
        op: &GuardOp,
        target: Option<Range>,
        mut f: impl FnMut(Seg<'a>),
        skip: bool,
        skipped: &mut u64,
    ) {
        let Some(shown) = self.shown.get(&op.page) else {
            return;
        };
        let prot = os_protection(op.to);
        let range_filter = target.filter(|_| skip && op.to == Protect::Open);
        for s in shown {
            if let Some(tr) = range_filter
                && (s.at + PAGE <= tr.start as usize || s.at >= tr.end as usize)
            {
                each_run(op.units, |_, _| *skipped += 1);
                continue;
            }
            let mut units = op.units;
            if skip {
                let have = shadow::units_at(s.prot.load(Ordering::Relaxed), op.to);
                let need = op.units & !have;
                if need == 0 {
                    each_run(op.units, |_, _| *skipped += 1);
                    continue;
                }
                // Runs of what may be set (the op's units and those that
                // have its protection already), each cut to the span of
                // units it changes.
                let ok = op.units | have;
                units = 0;
                each_run(ok, |first, n| {
                    let run = ((1u32 << n) - 1) << first;
                    let inside = need as u32 & run;
                    if inside != 0 {
                        let lo = inside.trailing_zeros();
                        let hi = 31 - inside.leading_zeros();
                        units |= ((((1u32 << (hi - lo + 1)) - 1) << lo) & 0xffff) as u16;
                    }
                });
                let (mut before, mut after) = (0u64, 0u64);
                each_run(op.units, |_, _| before += 1);
                each_run(units, |_, _| after += 1);
                *skipped += before.saturating_sub(after);
            }
            each_run(units, |first, n| {
                let mask = ((((1u32 << n) - 1) << first) & 0xffff) as u16;
                f(Seg {
                    at: s.at + first * UNIT as usize,
                    len: n * UNIT as usize,
                    view: s.view,
                    prot,
                    shadow: Some((&s.prot, mask)),
                })
            });
        }
    }

    /// The shown entry of `page` at address `at`, if `page` shows there.
    fn shown_at(&self, page: PhysPage, at: usize) -> Option<&Shown> {
        self.shown.get(&page)?.iter().find(|s| s.at == at)
    }

    /// Sets `units` of `page` at its address `at` only (a new view, a
    /// settled fault) to `prot`, one `VirtualProtect` per run, noted in the
    /// address's shadow. An address the view list doesn't have is set all
    /// the same (it never had a shadow).
    fn set_units(&self, page: PhysPage, at: usize, units: u16, prot: u32) {
        let shown = self.shown_at(page, at);
        let _l = shown.is_some().then(|| stripe::lock_one(page));
        each_run(units, |first, n| {
            apply(&Seg {
                at: at + first * UNIT as usize,
                len: n * UNIT as usize,
                view: shown.map_or(at, |s| s.view),
                prot,
                shadow: shown.map(|s| (&s.prot, ((((1u32 << n) - 1) << first) & 0xffff) as u16)),
            })
        });
    }
}

/// Faults `settled` opened by their address's shadow alone (the table no
/// longer tracked the page).
static SETTLED_SHADOW: AtomicU64 = AtomicU64::new(0);

/// [`SETTLED_SHADOW`] so far (tests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn settled_by_shadow() -> u64 {
    SETTLED_SHADOW.load(Ordering::Relaxed)
}

/// Sets `seg` and notes it in its shadow (the caller holds the page's
/// stripe while the shadow is on).
fn apply(seg: &Seg) {
    set_protection(seg);
    if let Some((sh, units)) = seg.shadow {
        shadow::note(sh, units, seg.prot);
    }
}

/// Sets the merged range `run` and notes each of its `pieces` in its
/// page's shadow.
fn apply_run(run: &Seg, pieces: &[Seg]) {
    set_protection(run);
    for p in pieces {
        if let Some((sh, units)) = p.shadow {
            shadow::note(sh, units, p.prot);
        }
    }
}

/// `VICTORY_VK_VP_SHADOW` (default on): what each title address of a page
/// was set to by us, so a protection it has already is not set again (each
/// `VirtualProtect` is a TLB-shootdown IPI on every core), and a fault opens
/// the view it happened at only (`fault_view`).
mod shadow {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use victory_mem::guard::{GuardOp, Protect};
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY};

    /// Set once a `VirtualProtect` failed: a shadow may then be wrong, so
    /// none is trusted any more (every run is set, as before).
    static BROKEN: AtomicBool = AtomicBool::new(false);

    /// Shadows are trusted: the switch is on and no `VirtualProtect` failed.
    pub(super) fn on() -> bool {
        env_on() && !BROKEN.load(Ordering::Relaxed)
    }

    /// The switch (shadows are kept, and `settled` reads them, even after a
    /// failure: a view a fault left stricter must still open).
    pub(super) fn env_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_VP_SHADOW").map_or(true, |v| v.trim() != "0"))
    }

    pub(super) fn broken() {
        BROKEN.store(true, Ordering::Relaxed);
    }

    /// The units of a shadow that have protection `to` now.
    pub(super) fn units_at(v: u32, to: Protect) -> u16 {
        let (ro, na) = (v as u16, (v >> 16) as u16);
        match to {
            Protect::Open => !(ro | na),
            Protect::WriteGuard => ro,
            Protect::NoAccess => na,
        }
    }

    /// The runs of `ok` that hold a unit of `want` (`want` within `ok`):
    /// `want` widened over the units next to it in `ok`, in as many runs as
    /// `want` has at most.
    pub(super) fn widen(want: u16, ok: u16) -> u16 {
        let mut out = 0u32;
        let mut m = u32::from(ok);
        while m != 0 {
            let first = m.trailing_zeros();
            let n = (m >> first).trailing_ones();
            let run = ((1u32 << n) - 1) << first;
            if run & u32::from(want) != 0 {
                out |= run;
            }
            m &= !run;
        }
        out as u16
    }

    /// `units` of a shadow were set to the OS protection `prot`.
    pub(super) fn note(sh: &AtomicU32, units: u16, prot: u32) {
        let u = u32::from(units);
        let (set_ro, set_na) = match prot {
            PAGE_READONLY => (u, 0),
            PAGE_NOACCESS => (0, u),
            _ => (0, 0),
        };
        let keep = !(u | (u << 16));
        let _ = sh.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some((v & keep) | set_ro | (set_na << 16))
        });
    }

    thread_local! {
        /// The 64 KiB title address this thread faulted at, while its fault
        /// is in the engine (0: none).
        static FAULT_AT: Cell<usize> = const { Cell::new(0) };
        /// That address's page.
        static FAULT_PAGE: Cell<Option<victory_mem::PhysPage>> = const { Cell::new(None) };
    }

    /// The handler is in the engine for a fault at `at` (64 KiB aligned) on
    /// `page`, until the guard drops.
    pub(super) fn fault_page(at: usize, page: victory_mem::PhysPage) -> impl Drop {
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                FAULT_AT.with(|c| c.set(0));
                FAULT_PAGE.with(|c| c.set(None));
            }
        }
        FAULT_AT.with(|c| c.set(at));
        FAULT_PAGE.with(|c| c.set(Some(page)));
        Clear
    }

    /// The faulting view's address of `op`'s page, if `op` is this thread's
    /// fault opening units of it (not of a page the guard table forgot as
    /// it opened it: every view of that one opens, nothing re-arms it).
    pub(super) fn fault_view(op: &GuardOp) -> Option<usize> {
        if op.to != Protect::Open || victory_mem::engine::fault_forgot_page() {
            return None;
        }
        let at = FAULT_AT.with(|c| c.get());
        (at != 0 && FAULT_PAGE.with(|c| c.get()) == Some(op.page)).then_some(at)
    }
}

/// The shadow's locks: a page's shadows and the `VirtualProtect`s they
/// mirror change together under its stripe, so a shadow is never left
/// saying one thing while a racing call set the other (the engine's own
/// locks don't cover every caller: `arm` holds the backed pages' only).
/// Taken after the view list, in stripe order; nothing is called with one.
mod stripe {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use victory_mem::PhysPage;

    const N: usize = 64;
    static LOCKS: [Mutex<()>; N] = [const { Mutex::new(()) }; N];

    fn index(p: PhysPage) -> usize {
        ((p.page as usize) ^ (p.section.0 as usize).wrapping_mul(31)) % N
    }

    pub(super) fn lock_one(p: PhysPage) -> MutexGuard<'static, ()> {
        LOCKS[index(p)]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn lock_many(pages: impl Iterator<Item = PhysPage>) -> Vec<MutexGuard<'static, ()>> {
        let mut mask = 0u64;
        for p in pages {
            mask |= 1 << index(p);
        }
        (0..N)
            .filter(|i| mask >> i & 1 != 0)
            .map(|i| LOCKS[i].lock().unwrap_or_else(PoisonError::into_inner))
            .collect()
    }
}

/// `f(first, count)` for every maximal run of set bits.
fn each_run(units: u16, mut f: impl FnMut(usize, usize)) {
    let mut m = u32::from(units);
    while m != 0 {
        let first = m.trailing_zeros();
        let n = (m >> first).trailing_ones();
        f(first as usize, n as usize);
        m &= !(((1u32 << n) - 1) << first);
    }
}

fn os_protection(to: Protect) -> u32 {
    match to {
        Protect::Open => PAGE_READWRITE,
        Protect::WriteGuard => PAGE_READONLY,
        Protect::NoAccess => PAGE_NOACCESS,
    }
}

/// Failed `VirtualProtect`s so far (the first few are logged).
static PROTECT_FAILED: AtomicU32 = AtomicU32::new(0);

fn set_protection(seg: &Seg) {
    let mut old = 0;
    // SAFETY: a range inside a title view xmem has mapped: the resolver lists
    // only those, and a view leaves it (under its write lock, which waits for
    // this call) before it is unmapped.
    let done = unsafe { VirtualProtect(seg.at as *const c_void, seg.len, seg.prot, &mut old) };
    victory_mem::engine::note_os_protects(1);
    if done == 0 {
        // A shadow may be wrong now: trust none from here on.
        shadow::broken();
    }
    if done == 0 && PROTECT_FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            at = format_args!("{:#x}", seg.at),
            len = seg.len,
            prot = seg.prot,
            error = %std::io::Error::last_os_error(),
            "vk guards: VirtualProtect failed"
        );
    }
}

/// xmem's [`PageBytes`]: the pages' bytes through the sections' own views
/// (`Section::alias`), which no protection ever touches. No `PHYSICAL`, no
/// engine call. The sections are held for the whole call, so none closes
/// meanwhile; the holds are then handed to xmem to let go ([`bury`]), so a
/// section xmem freed meanwhile never closes on the caller's thread.
struct XPageBytes;

impl PageBytes for XPageBytes {
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
        // Wave 33: `pages` is sorted by `(section, page)` and comes from only a
        // handful of sections. Deduplicate `Section` lookups & `Arc` upgrades
        // per unique section instead of doing 5,000+ HashMap/Arc/bury ops!
        let mut unique_secs: Vec<(u32, Option<(Arc<Section>, usize)>)> = Vec::with_capacity(8);
        {
            let known = sections();
            let mut last_id = u32::MAX;
            for p in pages {
                let sid = p.section.0;
                if sid != last_id {
                    last_id = sid;
                    if !unique_secs.iter().any(|(id, _)| *id == sid) {
                        let resolved = known.get(&sid).and_then(Weak::upgrade).and_then(|s| {
                            let alias = s.alias()?;
                            Some((s, alias))
                        });
                        unique_secs.push((sid, resolved));
                    }
                }
            }
        }
        let mut bytes: Vec<Option<NonNull<u8>>> = Vec::with_capacity(pages.len());
        // Wave 28B (`victory_mem::w28b`): each run of pages of one section
        // checks (and commits) them under one hold of its committed set.
        if victory_mem::w28b::on() {
            let mut i = 0;
            while i < pages.len() {
                let sid = pages[i].section.0;
                let mut j = i + 1;
                while j < pages.len() && pages[j].section.0 == sid {
                    j += 1;
                }
                let resolved = unique_secs
                    .iter()
                    .find(|(id, _)| *id == sid)
                    .and_then(|(_, s)| s.as_ref());
                match resolved {
                    Some((section, alias)) => {
                        let mut k = i;
                        section.commit_pages_in_alias(
                            *alias,
                            pages[i..j].iter().map(|p| p.page),
                            |ok| {
                                let at = *alias + pages[k].page as usize * PAGE;
                                bytes.push(ok.then(|| NonNull::new(at as *mut u8)).flatten());
                                k += 1;
                            },
                        );
                    }
                    None => bytes.extend(std::iter::repeat_n(None, j - i)),
                }
                i = j;
            }
            f(&bytes);
            bury(
                unique_secs
                    .into_iter()
                    .filter_map(|(_, s)| s.map(|(sec, _)| sec)),
            );
            return;
        }
        let mut cur_idx = 0usize;
        for p in pages {
            let sid = p.section.0;
            if unique_secs.get(cur_idx).is_none_or(|(id, _)| *id != sid) {
                cur_idx = unique_secs
                    .iter()
                    .position(|(id, _)| *id == sid)
                    .unwrap_or(0);
            }
            let ptr = unique_secs
                .get(cur_idx)
                .and_then(|(_, s)| s.as_ref())
                .and_then(|(section, alias)| {
                    let at = *alias + p.page as usize * PAGE;
                    section
                        .commit_in_alias(*alias, at, PAGE)
                        .then(|| NonNull::new(at as *mut u8))?
                });
            bytes.push(ptr);
        }
        f(&bytes);
        bury(
            unique_secs
                .into_iter()
                .filter_map(|(_, s)| s.map(|(sec, _)| sec)),
        );
    }

    /// vk-eliminate-11mb-cpu-watch (`Engine::write_own`): the page in the
    /// section's own view, which is mapped until the section drops
    /// (`Section`'s drop runs `dropped`, hence `Engine::drop_section`, before
    /// it unmaps the view) and committed over the page from here on.
    fn alias(&self, page: PhysPage) -> Option<NonNull<u8>> {
        let section = sections().get(&page.section.0).and_then(Weak::upgrade)?;
        let at = (|| {
            let alias = section.alias()?;
            let at = alias + page.page as usize * PAGE;
            section
                .commit_in_alias(alias, at, PAGE)
                .then(|| NonNull::new(at as *mut u8))?
        })();
        bury([section]);
        at
    }

    /// One page, nothing allocated (`Engine::read_bytes`, polled under the
    /// submitter's lock): the same section view as `with`.
    fn read(&self, page: PhysPage, offset: usize, out: &mut [u8]) -> bool {
        let Some(section) = sections().get(&page.section.0).and_then(Weak::upgrade) else {
            return false;
        };
        let done = (|| {
            let alias = section.alias()?;
            let at = alias + page.page as usize * PAGE;
            if offset + out.len() > PAGE || !section.commit_in_alias(alias, at, PAGE) {
                return None;
            }
            // SAFETY: our own view of the section, committed over the page
            // and never protected; `section` keeps it mapped; the range is
            // inside it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (at + offset) as *const u8,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            Some(())
        })();
        bury([section]);
        done.is_some()
    }
}

/// xmem's [`Protector`]: through the resolver, to every title view.
struct XProtector(&'static State);

impl Protector for XProtector {
    fn protect(&self, ops: &[GuardOp]) {
        self.0.views.protect(ops);
    }

    fn protect_in_range(&self, ops: &[GuardOp], target: Range) {
        self.0.views.protect_in_range(ops, target);
    }
}

// ---- the feed (called by xmem, under `PHYSICAL`) ---------------------------

/// `mapped` calls that marked textures over newly shown pages
/// (`Engine::mark_textures`), and the pages they marked (P2c / D1).
static REMAP_CALLS: AtomicU64 = AtomicU64::new(0);
static REMAP_PAGES: AtomicU64 = AtomicU64::new(0);

/// `(calls, pages)` marked as remaps so far (tests; the house report
/// reads it once one exists).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn remap_records() -> (u64, u64) {
    (
        REMAP_CALLS.load(Ordering::Relaxed),
        REMAP_PAGES.load(Ordering::Relaxed),
    )
}

/// A view of `len` bytes at `base` now shows `slice` and the pages after
/// it. `fresh`: the engine's page table does not know them there yet (false
/// for the part of a view that stays when `unmap` cuts it: the engine's
/// mapping of those pages never changed, only the OS view did).
pub(super) fn mapped(base: usize, len: usize, slice: &Slice, fresh: bool) {
    empty_graveyard();
    let Some(s) = state() else {
        return;
    };
    mem_report(s);
    let (section, first) = (id_of(&slice.section), slice.index as u32);
    s.views.insert(base, len, section, first);
    // The pages this call newly shows inside the engine's window (P2c / D1;
    // the window is one run of addresses, so these are contiguous): the
    // bytes at those addresses are new, whatever the card holds for a
    // texture over them.
    let mut shown: Option<(usize, usize)> = None; // (first page index, count)
    let n_pages = len.div_ceil(PAGE);
    let page_at = |k: usize| PhysPage {
        section,
        page: first + k as u32,
    };
    // `VICTORY_VK_NEW_VIEW_EXACT` (default on): each page's new view first
    // gets the units the page has protected now (its other views' truth),
    // then the map's own watch changes follow over every view, this one
    // included (it is in the resolver already). Nothing is protected twice,
    // and an open unit is not closed at the new view only.
    let exact = victory_mem::guard::new_view_exact_on();
    if exact {
        if new_view_batch_on() {
            let pages: Vec<PhysPage> = (0..n_pages).map(page_at).collect();
            guard_new_view_exact_many(s, &pages, base);
        } else {
            for k in 0..n_pages {
                guard_new_view_exact(s, page_at(k), base + k * PAGE);
            }
        }
    }
    // The view's pages in one engine call: the watches and texture guards
    // over them follow in one protector call (`Engine::map_many`), not one
    // a page. Then (exact off) each page's view gets the card path's
    // protection, as before (after its watches, as before).
    if fresh {
        let maps: Vec<(u64, PhysPage)> = (0..n_pages)
            .map(|k| ((base + k * PAGE) as u64, page_at(k)))
            .collect();
        for (k, took) in s.engine.map_many(&maps).into_iter().enumerate() {
            if took {
                shown = Some(match shown {
                    Some((from, n)) => (from, n + 1),
                    None => (k, 1),
                });
            }
        }
    }
    if !exact {
        for k in 0..n_pages {
            guard_new_view(s, page_at(k), base + k * PAGE);
        }
    }
    // One mark a call, by address: the textures over these addresses
    // re-upload. No write is recorded: the card's bytes are what they were,
    // and textures over other aliases of the same pages are left alone. Not
    // for the part of a cut view that stays (`!fresh`): its pages and
    // addresses did not change.
    if let Some((from, n)) = shown {
        let range = Range::new((base + from * PAGE) as u64, (n * PAGE) as u64);
        s.engine.mark_textures(range);
        // WP-M17: the textures over these pages have more of themselves
        // mapped now: the backend's residency step recomputes which levels
        // are present (a no-op while the feed is off).
        s.engine.presence_changed(range);
        REMAP_CALLS.fetch_add(1, Ordering::Relaxed);
        REMAP_PAGES.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// Every 10 s (looked at once in 256 maps), one line of the memory engine's
/// guard-rest, new-view, final-class and submit-thread splits
/// (vk-guard-rest-and-finals diagnostics; `VICTORY_VK_MEM_REPORT=0`: none).
fn mem_report(s: &State) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if CALLS.fetch_add(1, Ordering::Relaxed) % 256 != 0
        || !*ON.get_or_init(|| {
            std::env::var("VICTORY_VK_MEM_REPORT").map_or(true, |v| v.trim() != "0")
        })
    {
        return;
    }
    let now = std::time::Instant::now();
    {
        let Ok(mut last) = LAST.try_lock() else {
            return;
        };
        match *last {
            Some(t) if now.duration_since(t).as_secs() < 10 => return,
            None => {
                *last = Some(now);
                return;
            }
            _ => *last = Some(now),
        }
    }
    let t = s.engine.texture_source_running();
    let nv = victory_mem::guard::take_new_view_split();
    let m = victory_mem::engine::take_mem_split();
    let (card, card_us) = victory_mem::guard::card_rest_counters();
    let ms = |ns: u64| ns as f64 / 1e6;
    tracing::info!(
        "vk mem split (10 s): rest[us={} faults={} quick_refaults={} rested_units={} rest_marks={} units_opened={} rearmed_units={}] \
         card_rest[us={} quick_refaults={} rested_pushes={} armed_after_rest={}] \
         new_view_pages[card={} watch={} tex={} lazy={} lazy_left_open={}] final_ended_by[{}] \
         drain[pushed_wait={:.0} body={:.0}]ms claims[calls={} pages={} hashed_pages={} sort={:.0} hot={:.0} block_hash={:.0} pushed_wait={:.0} protect_wait={:.0} claim={:.0}]ms \
         finals[{} hooked_faults={} final_units={} armed_at_final={} armed_rule={}]",
        victory_mem::guard::guard_rest_us(),
        t.faults,
        t.quick_refaults,
        t.rested_units,
        t.rest_marks,
        t.units_opened,
        t.rearmed_units,
        card_us,
        card[0],
        card[1],
        card[2],
        nv[0],
        nv[1],
        nv[2],
        nv[3],
        nv[4],
        victory_mem::guard::final_ended_split(),
        ms(m[0]),
        ms(m[1]),
        m[8],
        m[9],
        m[10],
        ms(m[2]),
        ms(m[3]),
        ms(m[4]),
        ms(m[5]),
        ms(m[6]),
        ms(m[7]),
        s.engine.finals.report(),
        s.engine.guards.counters().final_hooked_faults,
        s.engine.guards.counters().final_units,
        s.engine.guards.counters().final_armed,
        victory_mem::finals::finals_armed(),
    );
    // Wave 23B (`VICTORY_VK_W23B_OPT`): the title's card-path write faults
    // (sequential run-open), the write-log drain and the arm, by side.
    tracing::info!("vk mem w23b (10 s): {}", victory_mem::w23b::report());
}

/// A new view starts read-write; if the page is guarded at its other views,
/// this one gets the same protection (the whole page: the table doesn't say
/// which units are armed, and a store to an open unit that faults is opened
/// again, harmless). The engine reads the page's protection and hands it to
/// us under its protect lock, so a claim made meanwhile cannot slip past.
///
/// W41-2: the units the card claimed of a write-guarded page are no access
/// here (never read-only first).
fn guard_new_view(s: &State, page: PhysPage, at: usize) {
    s.engine.with_protection(page, |now, part| {
        if let Some(now @ (Protect::WriteGuard | Protect::NoAccess)) = now {
            let views = s.views.read();
            views.set_units(page, at, !part, os_protection(now));
            if part != 0 {
                views.set_units(page, at, part, PAGE_NOACCESS);
            }
        }
    });
}

/// [`guard_new_view`] with `VICTORY_VK_NEW_VIEW_EXACT`: the new view gets the
/// protection of the units the page has protected (`armed` of a
/// write-guarded page, the OS truth at its other views; a no-access page
/// whole), one `VirtualProtect` per run; nothing if none is. Called before
/// the map's own watch changes, which then reach this view with the others.
/// Under the engine's protect lock, as `guard_new_view`.
///
/// W41-2: and the units the card claimed of a write-guarded page no access.
fn guard_new_view_exact(s: &State, page: PhysPage, at: usize) {
    s.engine.with_protection_units(page, |now, part| {
        let Some((to @ (Protect::WriteGuard | Protect::NoAccess), units)) = now else {
            return;
        };
        let views = s.views.read();
        views.set_units(page, at, units & !part, os_protection(to));
        if part != 0 {
            views.set_units(page, at, part, PAGE_NOACCESS);
        }
    });
}

/// `VICTORY_VK_NEW_VIEW_BATCH` (default on): a new view's pages get their
/// protection together ([`guard_new_view_exact_many`]), one `VirtualProtect`
/// per run of the view, not per run of each page (`new_view` was ~33k
/// calls / 10 s in house-pan, run 1929).
fn new_view_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NEW_VIEW_BATCH").map_or(true, |v| v.trim() != "0"))
}

/// [`guard_new_view_exact`] for `pages` shown from `base` on, one page after
/// another: their protections are read under the engine's protect locks of
/// all of them at once, and runs that continue from one page into the next
/// at this view are one `VirtualProtect`.
fn guard_new_view_exact_many(s: &State, pages: &[PhysPage], base: usize) {
    let vas: Vec<u64> = (0..pages.len()).map(|k| (base + k * PAGE) as u64).collect();
    s.engine
        .with_new_view_units_many(pages, &vas, |now, parts| {
            let r = s.views.read();
            let _l = stripe::lock_many(pages.iter().copied());
            let mut segs: Vec<Seg> = Vec::new();
            let mut any_part = false;
            for (k, (&page, now)) in pages.iter().zip(now).enumerate() {
                let Some((to @ (Protect::WriteGuard | Protect::NoAccess), units)) = *now else {
                    continue;
                };
                let at = base + k * PAGE;
                let Some(shown) = r.shown_at(page, at) else {
                    continue;
                };
                // W41-2: the card's units of a write-guarded page: no access.
                let part = parts.get(k).copied().unwrap_or(0);
                any_part |= part != 0;
                for (units, prot) in [(units & !part, os_protection(to)), (part, PAGE_NOACCESS)] {
                    each_run(units, |first, n| {
                        segs.push(Seg {
                            at: at + first * UNIT as usize,
                            len: n * UNIT as usize,
                            view: shown.view,
                            prot,
                            shadow: Some((
                                &shown.prot,
                                ((((1u32 << n) - 1) << first) & 0xffff) as u16,
                            )),
                        })
                    });
                }
            }
            // Runs of both kinds of one page in address order, for the merge.
            if any_part {
                segs.sort_by_key(|g| g.at);
            }
            let mut start = 0;
            while start < segs.len() {
                let mut end = start + 1;
                let mut run = segs[start];
                while end < segs.len()
                    && segs[end].prot == run.prot
                    && segs[end].view == run.view
                    && run.at + run.len == segs[end].at
                {
                    run.len += segs[end].len;
                    end += 1;
                }
                apply_run(
                    &Seg {
                        shadow: None,
                        ..run
                    },
                    &segs[start..end],
                );
                start = end;
            }
        });
}

/// The view at `at` (`size` bytes, showing `slice`) was taken away. Pages in
/// `[base, end)` are unmapped for good (the rest of the view is mapped again
/// by [`mapped`]).
pub(super) fn unmapped(at: usize, size: usize, slice: &Slice, base: usize, end: usize) {
    empty_graveyard();
    let Some(s) = state() else {
        return;
    };
    let (section, first) = (id_of(&slice.section), slice.index as u32);
    s.views.remove(at, size, section, first);
    // One engine call for the view's pages (`Engine::unmap_many`: the
    // watches over them follow in one protector call).
    let vas: Vec<u64> = (0..size.div_ceil(PAGE))
        .map(|k| at + k * PAGE)
        .filter(|&va| va >= base && va < end)
        .map(|va| va as u64)
        .collect();
    s.engine.unmap_many(&vas);
    // WP-M17: the textures over the pages just unmapped have less of
    // themselves mapped (the residency step recomputes which levels are
    // present; a no-op while the feed is off).
    let (lo, hi) = (at.max(base), (at + size).min(end));
    if hi > lo {
        s.engine
            .presence_changed(Range::new(lo as u64, (hi - lo) as u64));
    }
}

/// Bytes `[offset, offset + len)` of `pages` were written through a view of
/// ours (DirectStorage's).
pub(super) fn written(pages: &[usize], offset: usize, len: usize) {
    let Some(s) = state() else {
        return;
    };
    let Some(end) = offset.checked_add(len) else {
        return;
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return;
    };
    let mut runs = Vec::with_capacity(touched.len());
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(slice) = physical.pages.get(page) else {
                continue;
            };
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            runs.push(PhysRange {
                page: PhysPage {
                    section: id_of(&slice.section),
                    page: slice.index as u32,
                },
                offset: lo as u32,
                len: (hi - lo) as u32,
            });
        }
    }
    s.engine.record_phys(&runs, Producer::DirectStorage);
}

/// Bytes `[within, within + len)` of the consecutive slices from `first` on
/// are about to be written through a view of ours (DirectStorage's): the
/// card's units under them are taken for the CPU (`VICTORY_VK_DS_ACQUIRE`,
/// `Engine::acquire_for_overwrite`: a copy-back in flight lands first, none
/// starts after) and the engine ends their final generation before the
/// bytes change (`Engine::will_write_phys`); [`written`] /
/// [`written_slices`] record them once they are there. A section the
/// engine never heard of has nothing final and nothing the card owns.
pub(super) fn will_write(first: &Slice, within: usize, len: usize) {
    let Some(s) = state() else {
        return;
    };
    let id = first.section.4.load(Ordering::Acquire);
    if id == 0 || len == 0 {
        return;
    }
    let Some(end) = within.checked_add(len) else {
        return;
    };
    let runs: Vec<PhysRange> = (within / PAGE..end.div_ceil(PAGE))
        .map(|k| {
            let lo = within.max(k * PAGE) - k * PAGE;
            let hi = end.min((k + 1) * PAGE) - k * PAGE;
            PhysRange {
                page: PhysPage {
                    section: SectionId(id),
                    page: (first.index + k) as u32,
                },
                offset: lo as u32,
                len: (hi - lo) as u32,
            }
        })
        .collect();
    let _up = ceiling::raise();
    // `VICTORY_VK_DS_ACQUIRE`: no copy-back may land on these bytes once
    // they are written (`Engine::acquire_for_overwrite`).
    if victory_mem::engine::ds_acquire_on() {
        s.engine.acquire_for_overwrite(&runs);
    }
    s.engine.will_write_phys(&runs);
}

/// Wave H13a: [`will_write`] over a multi-segment plain destination whose
/// pages are already resolved to `(Slice, page_offset, byte_len)` tuples.
pub(super) fn will_write_slices(ranges: &[(Slice, usize, usize)]) {
    let Some(s) = state() else {
        return;
    };
    let mut runs = Vec::with_capacity(ranges.len());
    for (slice, lo, hi) in ranges {
        let id = slice.section.4.load(Ordering::Acquire);
        if id == 0 || hi <= lo {
            continue;
        }
        runs.push(PhysRange {
            page: PhysPage {
                section: SectionId(id),
                page: slice.index as u32,
            },
            offset: *lo as u32,
            len: (hi - lo) as u32,
        });
    }
    if !runs.is_empty() {
        let _up = ceiling::raise();
        // As `will_write`.
        if victory_mem::engine::ds_acquire_on() {
            s.engine.acquire_for_overwrite(&runs);
        }
        s.engine.will_write_phys(&runs);
    }
}

/// [`written`] for bytes `[lo, hi)` of each page, already looked up (one
/// record for a whole batch, `super::Written`).
pub(super) fn written_slices(ranges: &[(Slice, usize, usize)]) {
    let Some(s) = state() else {
        return;
    };
    let runs: Vec<PhysRange> = ranges
        .iter()
        .map(|(slice, lo, hi)| PhysRange {
            page: PhysPage {
                section: id_of(&slice.section),
                page: slice.index as u32,
            },
            offset: *lo as u32,
            len: (hi - lo) as u32,
        })
        .collect();
    s.engine.record_phys(&runs, Producer::DirectStorage);
}

/// A section was freed (nothing shows it, nothing holds it).
pub(super) fn dropped(section: &Section) {
    let id = section.4.load(Ordering::Acquire);
    if id == 0 {
        return;
    }
    sections().remove(&id);
    if let Some(s) = state() {
        // The backing it frees reaches the backend through the next
        // submission plan.
        s.engine.drop_section(SectionId(id));
    }
}

/// Sections [`XPageBytes`] was the last to hold: they close on xmem's own
/// threads, not on a caller of `PageBytes` (the submitter, under its lock):
/// closing one runs `Engine::drop_section`, `UnmapViewOfFile` and
/// `CloseHandle`. Distinct sections only, so it holds at most one hold of
/// each. A leaf lock.
static GRAVEYARD: Mutex<Vec<Arc<Section>>> = Mutex::new(Vec::new());

/// Whether [`GRAVEYARD`] may hold something (read first, so xmem's calls
/// cost a load when it is empty).
static GRAVEYARD_FULL: AtomicBool = AtomicBool::new(false);

/// Hands holds on sections over to xmem to let go.
fn bury(held: impl IntoIterator<Item = Arc<Section>>) {
    let mut grave = GRAVEYARD.lock().unwrap_or_else(PoisonError::into_inner);
    for section in held {
        // A duplicate is let go here, nothing allocated: the graveyard has
        // a hold of it, so this is never the last one and closes nothing.
        if !grave.iter().any(|g| Arc::ptr_eq(g, &section)) {
            grave.push(section);
            GRAVEYARD_FULL.store(true, Ordering::Release);
        }
    }
}

/// Lets go of the buried holds (called by xmem's map, unmap and free).
pub(super) fn empty_graveyard() {
    if !GRAVEYARD_FULL.load(Ordering::Acquire) {
        return;
    }
    let dead = {
        let mut grave = GRAVEYARD.lock().unwrap_or_else(PoisonError::into_inner);
        GRAVEYARD_FULL.store(false, Ordering::Release);
        std::mem::take(&mut *grave)
    };
    drop(dead);
}

// ---- the fault handler ---------------------------------------------------------

fn install_handler() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: the handler only reads the exception and the attached
        // state, and changes protections of title views.
        unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
}

/// Resolves an access violation at a title view to `(page, offset)` and
/// hands it to the engine; resumes the thread when the engine took it.
///
/// # Safety
/// `info` is the exception being dispatched.
unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // 0: a read, 1: a write, 8: an instruction fetch (not ours).
    let kind = record.ExceptionInformation[0];
    let addr = record.ExceptionInformation[1];
    let Some(s) = state() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if kind > 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let write = kind == 1;
    let Some((page, offset)) = phys_of(addr) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // The resolver is let go: `on_touch` may wait on a fetch, and its
    // protections come back through it. A unit it opens opens at this view
    // only (`shadow::fault_view`).
    // The faulting thread (often the title's streaming thread, below its job
    // threads) takes locks the submitter wants.
    let _up = ceiling::raise();
    let touch = {
        let _at = shadow::fault_page(addr - offset as usize, page);
        s.engine.on_touch(page, offset, write)
    };
    match touch {
        Touch::NotOurs => {
            if s.settled(addr, page, write) {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        Touch::Failed => {
            // Resumed on stale bytes (device loss, a wait that timed out):
            // the engine opens the page everywhere and forgets it, or the
            // thread would fault again at once.
            s.engine.give_up(page);
            EXCEPTION_CONTINUE_EXECUTION
        }
        t @ (Touch::Opened(_) | Touch::Watched(_) | Touch::Fetch(_) | Touch::Wait(_)) => {
            if fault_sites::on() {
                let what = match t {
                    Touch::Fetch(_) => 0,
                    Touch::Wait(_) => 1,
                    Touch::Opened(_) => 2,
                    _ => 3,
                };
                fault_sites::note(what, addr, write, record.ExceptionAddress as usize);
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
    }
}

/// `VICTORY_VK_FAULT_SITES=1` (main 12-04, WPR run 1300: ~250 fetches and
/// ~2,900 guard faults a frame on title threads): every 10 s, the title
/// code addresses and 64 KiB title pages that fault most, by kind.
mod fault_sites {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    const KINDS: [&str; 4] = ["fetch", "wait", "guard", "watched"];

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VK_FAULT_SITES").as_deref() == Ok("1"))
    }

    #[derive(Default)]
    struct Books {
        // (kind, write, rip) and (kind, write, page) -> count
        by_rip: HashMap<(u8, bool, usize), u64>,
        by_page: HashMap<(u8, bool, usize), u64>,
        since: Option<Instant>,
    }

    fn books() -> &'static Mutex<Books> {
        static B: OnceLock<Mutex<Books>> = OnceLock::new();
        B.get_or_init(Default::default)
    }

    pub(super) fn note(kind: u8, addr: usize, write: bool, rip: usize) {
        let _ = rip;
        let mut b = books().lock().unwrap_or_else(|e| e.into_inner());
        *b.by_rip.entry((kind, write, rip)).or_default() += 1;
        *b.by_page.entry((kind, write, addr & !0xFFFF)).or_default() += 1;
        let now = Instant::now();
        let since = *b.since.get_or_insert(now);
        if now.duration_since(since).as_secs() < 10 {
            return;
        }
        b.since = Some(now);
        for k in 0..4u8 {
            let mut r: Vec<_> = b.by_rip.iter().filter(|e| e.0.0 == k).collect();
            if r.is_empty() {
                continue;
            }
            let total: u64 = r.iter().map(|e| *e.1).sum();
            r.sort_by(|x, y| y.1.cmp(x.1));
            let rips: Vec<String> = r
                .iter()
                .take(12)
                .map(|e| {
                    let base = module_base(e.0.2);
                    format!(
                        "{}{:#x}+{:#x}={}",
                        if e.0.1 { "W" } else { "R" },
                        base,
                        e.0.2.wrapping_sub(base),
                        e.1
                    )
                })
                .collect();
            let mut p: Vec<_> = b.by_page.iter().filter(|e| e.0.0 == k).collect();
            p.sort_by(|x, y| y.1.cmp(x.1));
            let pages: Vec<String> = p
                .iter()
                .take(12)
                .map(|e| format!("{}{:#x}={}", if e.0.1 { "W" } else { "R" }, e.0.2, e.1))
                .collect();
            tracing::info!(
                kind = KINDS[k as usize],
                total,
                distinct_sites = r.len(),
                distinct_pages = p.len(),
                "vk fault sites (VICTORY_VK_FAULT_SITES, 10 s): sites [{}] pages [{}]",
                rips.join(" "),
                pages.join(" ")
            );
        }
        b.by_rip.clear();
        b.by_page.clear();
    }

    /// The base of the module holding `rip` (0 when none).
    fn module_base(rip: usize) -> usize {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleHandleExW,
        };
        let mut h = std::ptr::null_mut();
        // SAFETY: FROM_ADDRESS reads `rip` as an address only; UNCHANGED_REFCOUNT
        // takes no reference.
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                rip as *const u16,
                &mut h,
            )
        };
        if ok == 0 { 0 } else { h as usize }
    }
}

impl State {
    /// The engine says a fault at `addr` is not its own. It still is a stale
    /// one if the access is allowed now (another thread opened the unit
    /// since), or if this view's protection is stricter than the engine's
    /// for the page (a view mapped while the page changed hands). Then the
    /// thread just retries (true). False: the fault is not ours, because
    /// the guard table never tracked the page, so a protection on its view
    /// is the title's own.
    ///
    /// The engine's protection is read and this view's fix-up applied under
    /// the engine's protect lock (`with_protection`): read outside it, a
    /// claim's no-access could land in between and the fix-up would open a
    /// card-owned page. The view list is held (read) across the fix-up too,
    /// and `addr` is resolved again under it: a remap since `on_touch`
    /// (`phys_of`) may show another page there now, whose protection is not
    /// ours to set; the thread then retries and faults on what is there. If
    /// the page changed hands since `on_touch` (now no-access, or
    /// write-guarded for a write) the thread retries too, and its next
    /// fault takes the fetch or open path. Lock order: the engine's
    /// protect lock, then the view list (the protector's).
    fn settled(&self, addr: usize, page: PhysPage, write: bool) -> bool {
        if allowed(addr, write) {
            return true;
        }
        let mut ours = false;
        let exact = victory_mem::guard::new_view_exact_on();
        let unit = 1u16 << ((addr % PAGE) / UNIT as usize);
        self.engine.with_protection_units(page, |now, part| {
            let Some((now, armed)) = now else {
                return;
            };
            ours = true;
            // W41-2: a unit the card claimed since `on_touch`: the retry
            // faults into the engine and fetches it.
            if part & unit != 0 {
                return;
            }
            let want = match (now, write) {
                (Protect::Open, _) => Protect::Open,
                // `VICTORY_VK_NEW_VIEW_EXACT`: the unit as the page has it
                // (an open unit opens here too), so `armed` stays the OS
                // truth at every view.
                (Protect::WriteGuard, false) if exact && armed & unit == 0 => Protect::Open,
                (Protect::WriteGuard, false) => Protect::WriteGuard,
                // Moved since `on_touch`: the retry faults into the engine.
                _ => return,
            };
            let views = self.views.read();
            let Some((p, offset)) = views.resolve(addr) else {
                return;
            };
            if p != page {
                return;
            }
            let unit = 1u16 << (offset / UNIT);
            views.set_units(page, addr - offset as usize, unit, os_protection(want));
        });
        if !ours && shadow::env_on() {
            // Not tracked by the table (any more), but this address has a
            // protection we set (its shadow): a fault opened another view
            // only (`shadow::fault_view`), or the page was let go with
            // nothing armed in the table. Ours to open; a protection the
            // title set itself is in no shadow and goes on as before.
            self.engine.with_protection_units(page, |now, _| {
                if now.is_some() {
                    return; // tracked again meanwhile: the retry faults into it
                }
                let views = self.views.read();
                let Some((p, offset)) = views.resolve(addr) else {
                    return;
                };
                if p != page {
                    return;
                }
                let unit = 1u16 << (offset / UNIT);
                let Some(shown) = views.shown_at(page, addr - offset as usize) else {
                    return;
                };
                let _l = stripe::lock_one(page);
                if shadow::units_at(shown.prot.load(Ordering::Relaxed), Protect::Open) & unit != 0 {
                    return; // not ours
                }
                ours = true;
                apply(&Seg {
                    at: addr & !(UNIT as usize - 1),
                    len: UNIT as usize,
                    view: shown.view,
                    prot: PAGE_READWRITE,
                    shadow: Some((&shown.prot, unit)),
                });
                SETTLED_SHADOW.fetch_add(1, Ordering::Relaxed);
            });
        }
        ours
    }
}

/// Whether the committed page at `addr` allows a read (`write` false) or a
/// write now.
fn allowed(addr: usize, write: bool) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(addr as *const c_void, &mut info, size_of_val(&info)) };
    // PAGE_GUARD (0x100) makes every access fault once.
    if n == 0 || info.State != MEM_COMMIT || info.Protect & 0x100 != 0 {
        return false;
    }
    // Readable: read-only, read-write, copy-on-write and their executable
    // forms; writable: read-write and copy-on-write ones.
    info.Protect & if write { 0xcc } else { 0xee } != 0
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::*;
    use super::*;
    use std::sync::Mutex;
    use victory_mem::engine::{CopyBackExec, Touch};
    use victory_mem::own::CopyBackPlan;
    use victory_mem::{Backing, GpuEpoch, Range, TextureId};
    use windows_sys::Win32::System::Memory::VirtualProtect;

    /// The backend's copy-back, faked: it "lands" bytes 0xAB over the first
    /// 16 bytes of each fetched page, through our own section view (as the
    /// real one writes title memory), and records the plans.
    struct FakeCopyBack {
        pages: Vec<usize>,
        ran: Mutex<Vec<Vec<PhysPage>>>,
    }
    impl CopyBackExec for FakeCopyBack {
        fn copy_back(&self, plan: &CopyBackPlan) -> bool {
            assert!(write_physical(&self.pages, 0, &[0xAB; 16]));
            self.ran.lock().unwrap().push(plan.fetch.clone());
            true
        }
    }

    /// End to end on real views: one physical page shown at `a` (inside the
    /// engine's window) and at `b` (outside it, like a 0x4 alias).
    /// - attach replays the views; a submission backs the page and arms its
    ///   guards at both views;
    /// - a store through `b` faults once per 4 KiB unit, is logged, opens
    ///   the unit at both views, and the next submission pushes it;
    /// - our own DirectStorage-style write through the section view doesn't
    ///   fault and is recorded;
    /// - a card claim makes both views no-access; a read through `a` runs
    ///   the copy-back once and sees its bytes; the page is CPU-owned and
    ///   write-guarded again.
    ///
    /// `serial_`: process-global state (the handler, xmem's tables); run
    /// with `--test-threads=1`.
    /// An engine for these tests with the guard rests off (victory-mem's
    /// `VICTORY_VK_GUARD_REST_US` / `VICTORY_VK_GUARD_REST_CARD_US`, on in a
    /// non-test build of it): they check what each fault and re-arm does at
    /// the OS. `serial_a_resting_unit_*` checks the rest.
    fn rest_off(engine: Engine) -> Arc<Engine> {
        engine.guards.set_guard_rest_us(0, false);
        engine.guards.set_card_rest_us(0);
        Arc::new(engine)
    }

    /// Process-wide serialization and teardown guard for `serial_*` tests:
    /// they mutate global `STATE` (the attached memory engine and VEH), so
    /// running them concurrently would deadlock, and a real Vulkan backend
    /// attached earlier in the test binary would block `attach`.
    static SERIAL_LOCK: Mutex<()> = Mutex::new(());

    pub(in super::super) struct SerialGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl Drop for SerialGuard {
        fn drop(&mut self) {
            detach();
        }
    }

    pub(in super::super) fn serial_guard() -> SerialGuard {
        let g = SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        victory_gpu::disable_vk_for_tests();
        victory_mem::guard::set_watch_whole_page_for_tests(false);
        detach();
        SerialGuard(g)
    }

    #[test]
    fn serial_engine_guards_fault_once_at_every_view_and_fetch_on_claim() {
        let _serial = serial_guard();
        let mut pages = [0usize; 1];
        let mut n = 1;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        let (a_at, b_at) = (a as usize, b as usize);

        // The engine's class B window covers `a` only.
        let engine = rest_off(Engine::new(Range::new(a_at as u64, PAGE as u64)));
        let copy_back = Arc::new(FakeCopyBack {
            pages: pages.to_vec(),
            ran: Mutex::new(Vec::new()),
        });
        struct Exec(Arc<FakeCopyBack>);
        impl CopyBackExec for Exec {
            fn copy_back(&self, plan: &CopyBackPlan) -> bool {
                self.0.copy_back(plan)
            }
        }
        engine.set_copy_back(Box::new(Exec(copy_back.clone())));
        attach(engine.clone()); // replays both views

        let (phys, off) = phys_of(b_at + 0x10).expect("b shows the page");
        assert_eq!(off, 0x10);
        assert_eq!(phys_of(a_at).map(|x| x.0), Some(phys));
        assert_eq!(engine.pages.phys_at(a_at as u64), Some(phys));
        assert_eq!(engine.pages.phys_at(b_at as u64), None); // outside the window

        // Submission 1: the card names `a`; the page is backed and guarded.
        let plan = engine.begin_submission(1, &[Range::new(a_at as u64, 4)]);
        assert_eq!(plan.back, vec![phys]);
        engine.backed(phys, Backing { block: 0, page: 0 });
        engine.arm(&plan);
        engine.take_binds();

        // A store through the alias faults once and opens unit 0 there (at
        // every view with `VICTORY_VK_VP_SHADOW=0`; with it, at the faulting
        // view only: the other view stays read-only and a store through it
        // faults once more and opens it in turn).
        let view_only = shadow::on();
        // SAFETY: a mapped view of ours; the handler opens it.
        unsafe { (b as *mut u8).add(8).write_volatile(1) };
        assert_eq!(engine.guards.counters().write_faults, 1);
        // SAFETY: as above; unit 0 is open now at `b`.
        unsafe { (b as *mut u8).add(9).write_volatile(2) };
        assert_eq!(engine.guards.counters().write_faults, 1);
        let at_a = |u: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe {
                VirtualQuery(
                    a.cast::<u8>().add(u * UNIT as usize).cast(),
                    &mut info,
                    size_of_val(&info),
                )
            };
            info.Protect
        };
        assert_eq!(
            at_a(0),
            if view_only {
                PAGE_READONLY
            } else {
                PAGE_READWRITE
            }
        );
        // SAFETY: as above (a fault opens it at `a` if it is still guarded there).
        unsafe { (a as *mut u8).add(10).write_volatile(3) };
        let extra = u64::from(view_only);
        assert_eq!(engine.guards.counters().write_faults, 1 + extra);
        assert_eq!(at_a(0), PAGE_READWRITE);
        // Unit 1 is still guarded: another fault.
        // SAFETY: as above.
        unsafe { (a as *mut u8).add(0x1000).write_volatile(4) };
        assert_eq!(engine.guards.counters().write_faults, 2 + extra);

        // Our own write through the section view: no fault, recorded.
        assert!(write_physical(&pages, 0x3000, &[5; 8]));
        pages_written(&pages, 0x3000, 8);
        assert_eq!(engine.guards.counters().write_faults, 2 + extra);

        // Submission 2 pushes units 0 and 1 (guard) and the DirectStorage run.
        let plan = engine.begin_submission(2, &[]);
        let pushed: u64 = plan.push.runs.iter().map(|r| u64::from(r.len)).sum();
        assert!(pushed >= 0x2000 + 8, "pushed {pushed:#x}");
        engine.arm(&plan);

        // The card writes the page: both views become no-access.
        engine.end_submission(&[Range::new(a_at as u64, 0x40)], GpuEpoch([1, 0, 0]));
        // A read through `a` fetches once and sees the card's bytes.
        // SAFETY: as above; the handler fetches, then the read is retried.
        let got = unsafe { (a as *const u8).read_volatile() };
        assert_eq!(got, 0xAB);
        assert_eq!(copy_back.ran.lock().unwrap().as_slice(), &[vec![phys]]);
        // SAFETY: as above; CPU-owned and readable at both views now.
        assert_eq!(unsafe { (b as *const u8).add(1).read_volatile() }, 0xAB);
        assert_eq!(copy_back.ran.lock().unwrap().len(), 1);
        assert_eq!(
            engine.on_touch(phys, 0, false),
            Touch::NotOurs,
            "a read of a write-guarded page is not ours"
        );

        detach();
        // Leave the memory as we found it.
        let _ = engine.guards.forget(&[phys]);
        let mut old = 0;
        for at in [a, b] {
            // SAFETY: our views; opened again before they go.
            unsafe { VirtualProtect(at, PAGE, PAGE_READWRITE, &mut old) };
            assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        }
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// A fault at an address no view shows is passed on (the handler must
    /// not swallow the title's own faults or other handlers').
    #[test]
    fn serial_an_unknown_address_is_not_ours() {
        let _serial = serial_guard();
        assert_eq!(phys_of(0x10), None);
    }

    /// `n` new physical pages, and each of the first `views` addresses
    /// (a reservation of `n` pages each) showing all of them.
    fn pages_and_views(n: usize, views: usize) -> (Vec<usize>, Vec<*mut c_void>) {
        let (mut pages, mut given) = (vec![0usize; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let at = (0..views)
            .map(|_| {
                let at = XMemVirtualAlloc(
                    std::ptr::null_mut(),
                    n * PAGE,
                    MEM_RESERVE | PAGES_64K,
                    0,
                    PAGE_READWRITE,
                );
                assert!(!at.is_null());
                assert_eq!(XMemMapPhysicalPages(at, n, pages.as_ptr()), at);
                at
            })
            .collect();
        (pages, at)
    }

    fn page_id(page: usize) -> PhysPage {
        let slice = physical().pages.get(&page).cloned().unwrap();
        PhysPage {
            section: id_of(&slice.section),
            page: slice.index as u32,
        }
    }

    /// The bytes of `pages` through [`XPageBytes`].
    fn through_page_bytes(pages: &[PhysPage]) -> Vec<Option<usize>> {
        let mut seen = Vec::new();
        XPageBytes.with(pages, &mut |b| {
            seen = b.iter().map(|p| p.map(|p| p.as_ptr() as usize)).collect()
        });
        seen
    }

    /// `PageBytes::read` (the value-wait reader's path) reads what a title
    /// view wrote, refuses a range leaving the page, and an unknown section.
    #[test]
    fn serial_page_bytes_read_matches_the_title_view() {
        let _serial = serial_guard();
        let (pages, at) = pages_and_views(1, 1);
        let id = page_id(pages[0]);
        let want = 0x0102_0304_0506_0708u64.to_le_bytes();
        // SAFETY: the page is mapped read-write at `at[0]`.
        unsafe {
            at[0]
                .cast::<u8>()
                .add(0x128)
                .copy_from_nonoverlapping(want.as_ptr(), 8)
        };
        let mut out = [0u8; 8];
        assert!(XPageBytes.read(id, 0x128, &mut out));
        assert_eq!(out, want);
        assert!(!XPageBytes.read(id, PAGE - 4, &mut out), "leaves the page");
        let unknown = PhysPage {
            section: SectionId(u32::MAX - 7),
            page: 0,
        };
        assert!(!XPageBytes.read(unknown, 0, &mut out));
    }

    /// What a title view writes reads back through `PageBytes`, what
    /// `PageBytes` writes shows at every title view, a page whose title
    /// views are no-access (claimed by the card) is still readable through
    /// it without a fault, and a freed section gives `None`.
    #[test]
    fn serial_page_bytes_meet_every_title_view_and_go_with_their_section() {
        let _serial = serial_guard();
        let (pages, at) = pages_and_views(2, 2);
        let (a, b) = (at[0], at[1]);
        let ids = [page_id(pages[0]), page_id(pages[1])];

        // Title view -> PageBytes.
        // SAFETY: both pages are mapped read-write at `a`.
        unsafe {
            a.cast::<u8>().add(5).write(0x11);
            a.cast::<u8>().add(PAGE + 7).write(0x22);
        }
        let got = through_page_bytes(&[ids[1], ids[0], ids[1]]);
        assert!(got.iter().all(Option::is_some));
        // SAFETY: the pointers are the pages' bytes in our own view.
        unsafe {
            assert_eq!(*(got[0].unwrap() as *const u8).add(7), 0x22);
            assert_eq!(*(got[1].unwrap() as *const u8).add(5), 0x11);
        }
        assert_eq!(got[0], got[2], "the same page, the same address");
        assert_eq!(
            got[0].unwrap(),
            got[1].unwrap() + PAGE,
            "consecutive pages of a section are consecutive"
        );

        // PageBytes -> every title view.
        // SAFETY: as above; writable.
        unsafe { (got[1].unwrap() as *mut u8).add(0x40).write(0x33) };
        // SAFETY: both views are mapped read-write.
        unsafe {
            assert_eq!(a.cast::<u8>().add(0x40).read(), 0x33);
            assert_eq!(b.cast::<u8>().add(0x40).read(), 0x33);
        }

        // A claimed page: no access at the title views, still readable.
        let mut old = 0;
        for v in [a, b] {
            // SAFETY: our views; opened again below.
            unsafe { VirtualProtect(v, 2 * PAGE, PAGE_NOACCESS, &mut old) };
        }
        let got = through_page_bytes(&[ids[0]]);
        // SAFETY: our own view; no title view is touched.
        assert_eq!(unsafe { *(got[0].unwrap() as *const u8).add(0x40) }, 0x33);
        for v in [a, b] {
            // SAFETY: as above.
            unsafe { VirtualProtect(v, 2 * PAGE, PAGE_READWRITE, &mut old) };
        }

        // Unknown section, and a section that is gone.
        let unknown = PhysPage {
            section: SectionId(u32::MAX - 2),
            page: 0,
        };
        assert_eq!(through_page_bytes(&[unknown, ids[0]])[0], None);
        for v in [a, b] {
            assert_eq!(XMemMapPhysicalPages(v, 2, std::ptr::null()), v);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        assert_eq!(through_page_bytes(&[ids[0], ids[1]]), vec![None, None]);
    }

    /// The protector on its own (no engine): every title view of a page gets
    /// the protection on exactly the units asked for, runs that cross pages
    /// of one view go in one piece, and our own section view is never
    /// touched.
    #[test]
    fn serial_the_protector_marks_every_title_view_and_never_our_own() {
        let _serial = serial_guard();
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                2 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        // `a` shows both pages; `b` shows the first only.
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        let (a_at, b_at) = (a as usize, b as usize);
        // Our own view of the section, committed, as DirectStorage's.
        let slice = physical().pages.get(&pages[0]).cloned().unwrap();
        let alias = slice.section.alias().expect("our view");
        let alias_page = alias + slice.index * PAGE;
        assert!(slice.section.commit_in_alias(alias, alias_page, 2 * PAGE));

        let views = Views::default();
        let section = id_of(&slice.section);
        let first = slice.index as u32;
        views.insert(a_at, 2 * PAGE, section, first);
        views.insert(b_at, PAGE, section, first);
        let page = |k: u32| PhysPage {
            section,
            page: first + k,
        };
        assert_eq!(views.resolve(a_at + PAGE + 5), Some((page(1), 5)));
        assert_eq!(views.resolve(b_at + 0x2000), Some((page(0), 0x2000)));
        assert_eq!(views.resolve(b_at + PAGE), None);

        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let unit = |at: usize, u: usize| protection(at + u * UNIT as usize);

        // Units 1 and 2 of the first page: read-only at both views.
        views.protect(&[GuardOp {
            page: page(0),
            units: 0b0110,
            to: Protect::WriteGuard,
        }]);
        for at in [a_at, b_at] {
            let seen: Vec<u32> = (0..4).map(|u| unit(at, u)).collect();
            assert_eq!(
                seen,
                [PAGE_READWRITE, PAGE_READONLY, PAGE_READONLY, PAGE_READWRITE]
            );
        }
        assert_eq!(protection(alias_page), PAGE_READWRITE);

        // The last units of page 0 and the first of page 1 are one run of
        // `a`; page 0's alone at `b`.
        views.protect(&[
            GuardOp {
                page: page(0),
                units: 0xc000,
                to: Protect::NoAccess,
            },
            GuardOp {
                page: page(1),
                units: 0x0003,
                to: Protect::NoAccess,
            },
        ]);
        for u in [14, 15] {
            assert_eq!(unit(a_at, u), PAGE_NOACCESS);
            assert_eq!(unit(b_at, u), PAGE_NOACCESS);
        }
        for u in [0, 1] {
            assert_eq!(unit(a_at + PAGE, u), PAGE_NOACCESS);
        }
        assert_eq!(unit(a_at, 13), PAGE_READWRITE);
        assert_eq!(unit(a_at + PAGE, 2), PAGE_READWRITE);
        assert_eq!(protection(alias_page), PAGE_READWRITE);
        assert_eq!(protection(alias_page + PAGE), PAGE_READWRITE);

        // Everything open again; a view that left is not touched.
        let all = |k: u32| GuardOp {
            page: page(k),
            units: u16::MAX,
            to: Protect::Open,
        };
        views.remove(b_at, PAGE, section, first);
        assert_eq!(views.resolve(b_at), None);
        views.protect(&[all(0), all(1)]);
        for u in [1, 2, 14, 15] {
            assert_eq!(unit(a_at, u), PAGE_READWRITE);
        }
        assert_eq!(unit(b_at, 1), PAGE_READONLY);

        let mut old = 0;
        // SAFETY: our view, opened again before it goes.
        unsafe { VirtualProtect(b, PAGE, PAGE_READWRITE, &mut old) };
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// The OS protection at `at`.
    fn os_prot(at: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
        info.Protect
    }

    fn set_os_prot(at: usize, prot: u32) {
        let mut old = 0;
        // SAFETY: a view of ours.
        assert_ne!(
            unsafe { VirtualProtect(at as *const c_void, UNIT as usize, prot, &mut old) },
            0
        );
    }

    /// `n` pages shown at one view, an engine whose window is that view,
    /// attached.
    fn attached(n: usize) -> (Vec<usize>, usize, Arc<Engine>) {
        let (pages, at) = pages_and_views(n, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (n * PAGE) as u64)));
        attach(engine.clone());
        (pages, a, engine)
    }

    fn release(pages: &[usize], a: usize) {
        let mut old = 0;
        // SAFETY: our view, opened again before it goes.
        unsafe {
            VirtualProtect(
                a as *const c_void,
                pages.len() * PAGE,
                PAGE_READWRITE,
                &mut old,
            )
        };
        detach();
        let a = a as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(a, pages.len(), std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    /// Four pages shown at one view; the engine's window is the first
    /// three (the fourth is a spare to map in, outside the window), a
    /// texture watches the window, and a first submission has drained
    /// whatever the setup logged.
    fn watched_window() -> (Vec<usize>, usize, Arc<Engine>) {
        let (pages, at) = pages_and_views(4, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (3 * PAGE) as u64)));
        attach(engine.clone());
        engine
            .textures
            .watch(TextureId(7), Range::new(a as u64, (3 * PAGE) as u64));
        let first = engine.begin_submission(1, &[]);
        assert!(first.dirty_textures.is_empty(), "attach logs no write");
        (pages, a, engine)
    }

    /// P2c (D1): a remap shows other pages at an address: a texture over the
    /// address re-uploads. Cutting the view around the remapped page leaves
    /// the rest of it alone (its pages and addresses did not change), so
    /// only the remapped page's bytes are dirty.
    #[test]
    fn serial_a_remap_marks_the_texture_over_it_dirty_and_a_cut_leaves_the_rest() {
        let _serial = serial_guard();
        let (pages, a, engine) = watched_window();
        let mid = a + PAGE;
        // Page 3 shows at the middle of the view (page 1 leaves it; the
        // view is cut in three, two of them put back by `map_view(.., false)`).
        assert_eq!(
            XMemMapPhysicalPages(mid as *mut c_void, 1, pages[3..].as_ptr()),
            mid as *mut c_void
        );
        assert_eq!(
            engine.pages.phys_at(mid as u64),
            Some(page_id(pages[3])),
            "the engine's table shows it"
        );
        let plan = engine.begin_submission(2, &[]);
        assert_eq!(
            plan.dirty_textures,
            vec![(TextureId(7), Range::new(mid as u64, PAGE as u64))],
            "the remapped page, not what stayed of the view"
        );
        // Nothing more is marked: the next plan is empty.
        let plan = engine.begin_submission(3, &[]);
        assert!(plan.dirty_textures.is_empty());
        release(&pages, a);
    }

    /// P2c (D1), the choice for a first map: pages mapped where nothing
    /// showed (an `XMemMapPhysicalPages` of untouched pages) mark their
    /// textures too. xmem unmaps a range before it maps it, so the feed cannot tell a
    /// first map from a remap, and the title streams into pool pages (a drain
    /// may run in between) before it maps them under a texture.
    #[test]
    fn serial_a_first_map_marks_the_texture_over_it_dirty() {
        let _serial = serial_guard();
        let (pages, a, engine) = watched_window();
        let last = a + 2 * PAGE;
        assert_eq!(
            XMemMapPhysicalPages(last as *mut c_void, 1, std::ptr::null()),
            last as *mut c_void
        );
        engine.begin_submission(2, &[]); // the unmap logs nothing that matters
        let before = remap_records();
        assert_eq!(
            XMemMapPhysicalPages(last as *mut c_void, 1, pages[2..].as_ptr()),
            last as *mut c_void
        );
        assert_eq!(
            engine.begin_submission(3, &[]).dirty_textures,
            vec![(TextureId(7), Range::new(last as u64, PAGE as u64))]
        );
        let now = remap_records();
        assert_eq!((now.0 - before.0, now.1 - before.1), (1, 1), "calls, pages");
        // A map outside the engine's window marks nothing (no page table
        // entry there).
        let outside = a + 3 * PAGE;
        assert_eq!(
            XMemMapPhysicalPages(outside as *mut c_void, 1, pages[3..].as_ptr()),
            outside as *mut c_void
        );
        assert_eq!(remap_records(), now, "outside the window");
        assert!(engine.begin_submission(4, &[]).dirty_textures.is_empty());
        release(&pages, a);
    }

    /// WP-M17: a map and an unmap of pages under a watched texture queue the
    /// texture for the residency step's presence recompute (while the engine's
    /// feed is on); ones outside any texture queue nothing.
    #[test]
    fn serial_a_map_and_an_unmap_queue_the_texture_for_the_presence_step() {
        let _serial = serial_guard();
        let (pages, a, engine) = watched_window();
        let last = a + 2 * PAGE;
        // Feed off: the unmap queues nothing.
        assert_eq!(
            XMemMapPhysicalPages(last as *mut c_void, 1, std::ptr::null()),
            last as *mut c_void
        );
        assert!(engine.take_presence_changed().is_empty());
        engine.presence.set_on(true);
        // A map.
        assert_eq!(
            XMemMapPhysicalPages(last as *mut c_void, 1, pages[2..].as_ptr()),
            last as *mut c_void
        );
        assert_eq!(engine.take_presence_changed(), vec![TextureId(7)]);
        // An unmap.
        assert_eq!(
            XMemMapPhysicalPages(last as *mut c_void, 1, std::ptr::null()),
            last as *mut c_void
        );
        assert_eq!(engine.take_presence_changed(), vec![TextureId(7)]);
        // Outside the texture: nothing.
        let outside = a + 3 * PAGE;
        assert_eq!(
            XMemMapPhysicalPages(outside as *mut c_void, 1, pages[3..].as_ptr()),
            outside as *mut c_void
        );
        assert!(engine.take_presence_changed().is_empty());
        release(&pages, a);
    }

    /// P2c, the cost of a remap. A backed page shown at `a` (under texture
    /// 1) is mapped at a second address (under texture 3), then at a third
    /// (texture 4):
    /// - only the texture over the address that changed is marked, never the
    ///   one over the page's other aliases;
    /// - nothing is pushed, whoever owns the page (the card's bytes are what
    ///   they were), and nothing is refused: no write was logged.
    #[test]
    fn serial_a_remap_of_a_backed_page_marks_only_its_address_and_pushes_nothing() {
        let _serial = serial_guard();
        let (pages, at) = pages_and_views(6, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (5 * PAGE) as u64)));
        attach(engine.clone());
        let p0 = page_id(pages[0]);
        let watch = |id, k: usize| {
            engine.textures.watch(
                TextureId(id),
                Range::new((a + k * PAGE) as u64, PAGE as u64),
            )
        };
        watch(1, 0);
        watch(3, 2);
        watch(4, 3);

        // Page 0 is backed and CPU-owned.
        let plan = engine.begin_submission(1, &[Range::new(a as u64, 4)]);
        assert_eq!(plan.back, vec![p0]);
        engine.backed(p0, Backing { block: 0, page: 0 });
        engine.arm(&plan);
        engine.take_binds();

        // Map it at the third page: texture 3 only.
        let map_p0_at = |k: usize| {
            let to = (a + k * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(to, 1, pages[..1].as_ptr()), to);
        };
        map_p0_at(2);
        let plan = engine.begin_submission(2, &[]);
        let pushed: u32 = plan.push.runs.iter().map(|r| r.len).sum();
        let marked: Vec<u32> = plan.dirty_textures.iter().map(|(t, _)| t.0).collect();
        eprintln!("cpu-owned remap: pushed {pushed:#x}, textures {marked:?}");
        assert_eq!(pushed, 0, "no upload of the page");
        assert!(plan.push.refused.is_empty());
        assert_eq!(marked, vec![3], "not texture 1, over another alias");

        // The card writes the page: now it owns it.
        engine.end_submission(&[Range::new(a as u64, 0x40)], GpuEpoch([1, 0, 0]));
        map_p0_at(3);
        let plan = engine.begin_submission(3, &[]);
        let pushed: u32 = plan.push.runs.iter().map(|r| r.len).sum();
        let marked: Vec<u32> = plan.dirty_textures.iter().map(|(t, _)| t.0).collect();
        eprintln!(
            "card-owned remap: pushed {pushed:#x}, refused {}, textures {marked:?}",
            plan.push.refused.len()
        );
        assert_eq!(pushed, 0, "never over the card's bytes");
        assert!(plan.push.refused.is_empty());
        assert_eq!(marked, vec![4]);

        let mut old = 0;
        for k in 0..6 {
            // SAFETY: our views, opened again before they go.
            unsafe {
                VirtualProtect(
                    (a + k * PAGE) as *const c_void,
                    PAGE,
                    PAGE_READWRITE,
                    &mut old,
                )
            };
        }
        release(&pages, a);
    }

    /// Neon 3.3: the handler resolved a fault to page 0, then a remap made
    /// the address show page 1 (here: no-access for reasons of its own).
    /// `settled` must act on what shows there now, and so leave it alone.
    #[test]
    fn serial_settled_leaves_an_address_that_shows_another_page_now() {
        let _serial = serial_guard();
        let (pages, a, engine) = attached(2);
        let (p0, p1) = (page_id(pages[0]), page_id(pages[1]));
        assert_eq!(engine.guards.tracked(p1), None);
        // Page 0 is tracked and write-guarded.
        engine.guards.claimed(&[p0]);
        engine.guards.finish_fetch(&[p0]);
        assert_eq!(engine.guards.protection(p0), Protect::WriteGuard);
        let at = a + PAGE; // shows page 1
        set_os_prot(at, PAGE_NOACCESS);
        let s = state().unwrap();
        assert!(s.settled(at, p0, false), "retry");
        assert_eq!(os_prot(at), PAGE_NOACCESS, "what shows there now is not p0");
        release(&pages, a);
    }

    /// Neon 3.3: a protection the title set on a view of a page the guard
    /// table has never tracked is the title's own; the fault goes on.
    #[test]
    fn serial_settled_passes_on_a_protection_the_title_set() {
        let _serial = serial_guard();
        let (pages, a, engine) = attached(1);
        let p = page_id(pages[0]);
        set_os_prot(a, PAGE_NOACCESS);
        let s = state().unwrap();
        assert!(!s.settled(a, p, false), "not ours: search on");
        assert_eq!(os_prot(a), PAGE_NOACCESS);
        // A tracked, write-guarded page with a stale no-access view: fixed.
        engine.guards.claimed(&[p]);
        engine.guards.finish_fetch(&[p]);
        assert!(s.settled(a, p, false));
        assert_eq!(os_prot(a), PAGE_READONLY);
        release(&pages, a);
    }

    /// W41-2 (`VICTORY_VK_CLAIM_4K`): a page the card claimed units 14..15
    /// of. A view mapped after the claim (the batched new view, as `mapped`
    /// does it) and the other new-view paths have those units no access and
    /// the armed rest read-only; `settled` never opens a claimed unit.
    #[test]
    fn serial_a_new_view_of_a_partly_claimed_page_hides_the_claimed_units_only() {
        let _serial = serial_guard();
        let (pages, a, engine) = attached(1);
        let p = page_id(pages[0]);
        // Backed (armed whole), then units 14..15 claimed.
        let _ = engine.guards.after_push(&[p], &[]);
        let _ = engine.guards.claimed_units(&[(p, 0xC000)]);
        assert_eq!(engine.guards.part_units(p), 0xC000);
        let c = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!c.is_null());
        assert_eq!(XMemMapPhysicalPages(c, 1, pages.as_ptr()), c);
        let c_at = c as usize;
        let check = |what: &str| {
            for u in 0..16 {
                let want = if u >= 14 {
                    PAGE_NOACCESS
                } else {
                    PAGE_READONLY
                };
                assert_eq!(os_prot(c_at + u * UNIT as usize), want, "{what}: unit {u}");
            }
        };
        check("mapped");
        let s = state().unwrap();
        for (what, f) in [
            ("exact", guard_new_view_exact as fn(&State, PhysPage, usize)),
            ("whole", guard_new_view),
        ] {
            let mut old = 0;
            // SAFETY: our view; opened, then protected again by `f`.
            unsafe { VirtualProtect(c, PAGE, PAGE_READWRITE, &mut old) };
            f(s, p, c_at);
            check(what);
        }
        // A read of a claimed unit is the engine's to fetch: retried, never
        // opened here.
        assert!(s.settled(c_at + 0xe000, p, false));
        assert_eq!(os_prot(c_at + 0xe000), PAGE_NOACCESS);
        let mut old = 0;
        // SAFETY: our view, opened again before it goes.
        unsafe { VirtualProtect(c, PAGE, PAGE_READWRITE, &mut old) };
        assert_eq!(XMemMapPhysicalPages(c, 1, std::ptr::null()), c);
        let _ = engine.guards.forget(&[p]);
        release(&pages, a);
    }

    /// Neon 3.6: a failed copy-back resumes the thread on stale bytes; the
    /// engine's table and the OS views both say open afterwards.
    #[test]
    fn serial_a_failed_fetch_gives_the_page_up_in_the_table_too() {
        let _serial = serial_guard();
        struct Failing;
        impl CopyBackExec for Failing {
            fn copy_back(&self, _: &CopyBackPlan) -> bool {
                false
            }
        }
        let (pages, at) = pages_and_views(1, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, PAGE as u64)));
        engine.set_copy_back(Box::new(Failing));
        attach(engine.clone());
        let phys = page_id(pages[0]);
        let plan = engine.begin_submission(1, &[Range::new(a as u64, 4)]);
        assert_eq!(plan.back, vec![phys]);
        engine.backed(phys, Backing { block: 0, page: 0 });
        engine.arm(&plan);
        engine.take_binds();
        engine.end_submission(&[Range::new(a as u64, 0x40)], GpuEpoch([1, 0, 0]));
        assert_eq!(os_prot(a), PAGE_NOACCESS);
        // SAFETY: our view; the handler fetches (fails) and resumes us.
        let got = unsafe { (a as *const u8).read_volatile() };
        assert_eq!(got, 0);
        assert_eq!(engine.guards.tracked(phys), None, "given up in the table");
        assert_eq!(os_prot(a), PAGE_READWRITE);
        release(&pages, a);
    }

    // ---- CPU watches on real views (WP-M19) -------------------------------------

    /// Maps every view of `n` pages away and frees the pages (the end of a
    /// test that made `pages_and_views`).
    fn release_views(pages: &[usize], views: &[usize]) {
        detach();
        let mut old = 0;
        for &v in views {
            // SAFETY: our views; opened again before they go.
            unsafe {
                VirtualProtect(
                    v as *const c_void,
                    pages.len() * PAGE,
                    PAGE_READWRITE,
                    &mut old,
                )
            };
            assert_eq!(
                XMemMapPhysicalPages(v as *mut c_void, pages.len(), std::ptr::null()),
                v as *mut c_void
            );
        }
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    /// A title-style store of one byte at `at + 8`.
    fn store(at: usize, v: u8) {
        // SAFETY: a mapped view of ours; the handler opens a guarded unit.
        unsafe { (at as *mut u8).add(8).write_volatile(v) };
    }

    /// `VICTORY_VK_VP_SHADOW`: a fault opens its own view only; a page the
    /// guard table then lets go without opening it (as an exact release
    /// does when nothing is armed) still has the other view read-only, and
    /// a store there is settled by that view's shadow (opened, the thread
    /// retries) instead of passed on as the title's own fault.
    #[test]
    fn serial_a_view_a_fault_left_guarded_opens_by_its_shadow_once_the_page_is_let_go() {
        let _serial = serial_guard();
        if !shadow::on() {
            return;
        }
        let (pages, at) = pages_and_views(1, 2);
        let (a, b) = (at[0] as usize, at[1] as usize);
        let engine = rest_off(Engine::new(Range::new(a as u64, PAGE as u64)));
        attach(engine.clone());
        let p = page_id(pages[0]);
        let plan = engine.begin_submission(1, &[Range::new(a as u64, 4)]);
        assert_eq!(plan.back, vec![p]);
        engine.backed(p, Backing { block: 0, page: 0 });
        engine.arm(&plan);
        engine.take_binds();
        assert_eq!(os_prot(a), PAGE_READONLY);
        assert_eq!(os_prot(b), PAGE_READONLY);
        store(b, 1);
        assert_eq!(engine.guards.counters().write_faults, 1);
        assert_eq!(os_prot(b), PAGE_READWRITE);
        assert_eq!(os_prot(a), PAGE_READONLY, "the other view keeps its guard");
        // The table forgets the page; its ops are not applied.
        let _ = engine.guards.forget(&[p]);
        assert_eq!(engine.guards.tracked(p), None);
        let before = settled_by_shadow();
        store(a, 2);
        assert_eq!(settled_by_shadow(), before + 1, "settled by the shadow");
        assert_eq!(os_prot(a), PAGE_READWRITE);
        assert_eq!(
            engine.guards.counters().write_faults,
            1,
            "not a guard fault"
        );
        // A unit we never set, made no-access behind our back (the title's
        // own protection), is still passed on.
        let s = state().unwrap();
        s.views.read().set_units(p, a, 0b100, PAGE_READWRITE);
        set_os_prot(a + 2 * UNIT as usize, PAGE_NOACCESS);
        assert!(!s.settled(a + 2 * UNIT as usize, p, false));
        set_os_prot(a + 2 * UNIT as usize, PAGE_READWRITE);
        release_views(&pages, &[a, b]);
    }

    /// `VICTORY_VK_VP_SHADOW`: a protection an address has already is not
    /// set again, and (`VICTORY_VK_NEW_VIEW_BATCH`) a new view of pages that
    /// are guarded whole gets one `VirtualProtect` for all of them.
    #[test]
    fn serial_the_shadow_skips_what_is_set_and_a_new_view_is_guarded_in_one_run() {
        let _serial = serial_guard();
        if !shadow::on() {
            return;
        }
        let (pages, at) = pages_and_views(3, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (3 * PAGE) as u64)));
        attach(engine.clone());
        let ps: Vec<PhysPage> = pages.iter().map(|&p| page_id(p)).collect();
        let plan = engine.begin_submission(1, &[Range::new(a as u64, (3 * PAGE) as u64)]);
        assert_eq!(plan.back.len(), 3);
        for (i, &p) in ps.iter().enumerate() {
            engine.backed(
                p,
                Backing {
                    block: 0,
                    page: i as u32,
                },
            );
        }
        let _ = victory_mem::engine::take_os_protects();
        engine.arm(&plan);
        engine.take_binds();
        assert_eq!(
            victory_mem::engine::take_os_protects(),
            1,
            "three pages, one run"
        );
        // Guarding them again: nothing to set.
        let s = state().unwrap();
        let _ = victory_mem::engine::take_os_skips();
        s.views.protect(
            &ps.iter()
                .map(|&page| GuardOp {
                    page,
                    units: u16::MAX,
                    to: Protect::WriteGuard,
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(victory_mem::engine::take_os_protects(), 0);
        assert!(victory_mem::engine::take_os_skips() >= 3);
        // A second view of the three pages: one call if the batch is on.
        let c = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(c, 0);
        let _ = victory_mem::engine::take_os_protects();
        assert_eq!(
            XMemMapPhysicalPages(c as *mut c_void, 3, pages.as_ptr()),
            c as *mut c_void
        );
        let calls = victory_mem::engine::take_os_protects();
        if victory_mem::guard::new_view_exact_on() && new_view_batch_on() {
            assert_eq!(calls, 1);
        }
        // The batch itself (tests map with the whole-page rule): one call
        // over the view's three pages.
        let mut old = 0;
        // SAFETY: our view.
        unsafe { VirtualProtect(c as *const c_void, 3 * PAGE, PAGE_READWRITE, &mut old) };
        guard_new_view_exact_many(s, &ps, c);
        assert_eq!(victory_mem::engine::take_os_protects(), 1);
        for k in 0..3 {
            assert_eq!(os_prot(c + k * PAGE), PAGE_READONLY);
            assert_eq!(os_prot(c + k * PAGE + 15 * UNIT as usize), PAGE_READONLY);
        }
        let mut old = 0;
        // SAFETY: our view; opened again before it goes.
        unsafe { VirtualProtect(c as *const c_void, 3 * PAGE, PAGE_READWRITE, &mut old) };
        assert_eq!(
            XMemMapPhysicalPages(c as *mut c_void, 3, std::ptr::null()),
            c as *mut c_void
        );
        release_views(&pages, &[a]);
    }

    /// `Engine::watch_cpu` on real views, real faults and real protections:
    /// - the watched pages are read-only at every view (an alias too), the
    ///   others are untouched;
    /// - a store through either view faults once, is reported by the next
    ///   take at the watched address, and the take guards the unit again;
    /// - a unit written in two takes stays open: 200 more stores take no
    ///   fault, and a store of the same bytes is not reported;
    /// - a remap (`XMemMapPhysicalPages` over a watched page) is followed:
    ///   reported once, the new page guarded at all its views, the old one
    ///   let go;
    /// - `unwatch_cpu` opens everything.
    #[test]
    fn serial_a_cpu_watch_hears_title_stores_at_every_view_and_hot_units_take_no_faults() {
        let _serial = serial_guard();
        let (pages, at) = pages_and_views(4, 2);
        let (a, b) = (at[0] as usize, at[1] as usize);
        let engine = rest_off(Engine::new(Range::new(a as u64, (4 * PAGE) as u64)));
        attach(engine.clone());
        let w = engine.watch_cpu(Range::new((a + PAGE) as u64, (2 * PAGE) as u64));
        let unit = |view: usize, page: usize, u: usize| view + page * PAGE + u * UNIT as usize;
        let range = |page: usize, u: usize| Range::new(unit(a, page, u) as u64, UNIT as u64);
        let take = || {
            let mut out = Vec::new();
            engine.take_cpu_writes(w, &mut out);
            out
        };
        let faults = || engine.cpu_watch_counters().faults;

        // Watched pages: read-only at both views; the others: untouched.
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 1, 0)), PAGE_READONLY);
            assert_eq!(os_prot(unit(v, 2, 15)), PAGE_READONLY);
            assert_eq!(os_prot(unit(v, 0, 0)), PAGE_READWRITE);
            assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READWRITE);
        }

        // Stores through both views; stores outside the watch are free. A
        // fault opens its unit at the faulting view (every view with
        // `VICTORY_VK_VP_SHADOW=0`).
        store(unit(a, 1, 3), 1);
        assert_eq!(faults(), 1);
        assert_eq!(
            os_prot(unit(a, 1, 3)),
            PAGE_READWRITE,
            "opened where it faulted"
        );
        assert_eq!(
            os_prot(unit(b, 1, 3)),
            if shadow::on() {
                PAGE_READONLY
            } else {
                PAGE_READWRITE
            },
            "the other view"
        );
        store(unit(b, 2, 5), 2);
        store(unit(a, 0, 1), 3);
        store(unit(b, 3, 1), 4);
        assert_eq!(faults(), 2);
        assert_eq!(take(), vec![range(1, 3), range(2, 5)]);
        assert_eq!(take(), vec![]);
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 1, 3)), PAGE_READONLY, "armed again");
        }

        // A unit written in two takes stays open.
        store(unit(a, 1, 3), 5);
        assert_eq!(take(), vec![range(1, 3)]);
        store(unit(b, 1, 3), 6);
        assert_eq!(take(), vec![range(1, 3)]);
        assert_eq!(engine.cpu_watch_counters().hot_units, 1);
        let before = faults();
        for i in 0..200u8 {
            store(unit(if i % 2 == 0 { a } else { b }, 1, 3), 10 + i);
            assert_eq!(take(), vec![range(1, 3)], "store {i}");
        }
        // With `VICTORY_VK_VP_SHADOW` the hot unit was open at `b` only (its
        // last fault): the first store through `a` faults once and opens it.
        assert_eq!(
            faults(),
            before + u64::from(shadow::on()),
            "a hot unit takes no fault"
        );
        assert_eq!(os_prot(unit(a, 1, 3)), PAGE_READWRITE);
        // The same bytes again: not reported.
        store(unit(a, 1, 3), 10 + 199);
        assert_eq!(take(), vec![]);
        assert!(engine.cpu_watch_counters().hashed_bytes >= 200 * u64::from(UNIT));

        // A remap: page 3 now shows where page 1 did.
        let mid = a + PAGE;
        assert_eq!(
            XMemMapPhysicalPages(mid as *mut c_void, 1, pages[3..].as_ptr()),
            mid as *mut c_void
        );
        assert_eq!(
            take(),
            vec![Range::new(mid as u64, PAGE as u64)],
            "the remapped page, once"
        );
        assert_eq!(take(), vec![]);
        assert_eq!(engine.cpu_watch_counters().hot_units, 0);
        // The new page is guarded at every view; the old page, still shown at
        // `b`, is let go.
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READONLY);
        }
        assert_eq!(os_prot(unit(b, 1, 0)), PAGE_READWRITE);
        let f = faults();
        store(unit(b, 1, 3), 1);
        assert_eq!(faults(), f, "the old page is nobody's now");
        // A store to the new page through its other view is reported at the
        // watched address.
        store(unit(b, 3, 4), 1);
        assert_eq!(faults(), f + 1);
        assert_eq!(take(), vec![range(1, 4)]);

        engine.unwatch_cpu(w);
        for v in [a, b] {
            for p in 0..4 {
                assert_eq!(os_prot(unit(v, p, 0)), PAGE_READWRITE);
                assert_eq!(os_prot(unit(v, p, 15)), PAGE_READWRITE);
            }
        }
        assert_eq!(take(), vec![]);
        release_views(&pages, &[a, b]);
    }

    /// `Engine::guard_texture_source` on real views, real faults and real
    /// protections (WP-M20b), the intro movie's case: the title writes a
    /// texture's pages through its views and nothing else sees it.
    /// - the texture's pages are read-only at every view (an alias too), the
    ///   others are untouched;
    /// - a store through either view faults once for the whole 64 KiB page,
    ///   opens the page at both views and marks the texture (the next plan's
    ///   `dirty_textures`) at the address the texture is at, whichever view
    ///   the store came through; the texture's other page stays guarded;
    /// - the re-arm guards the page again at both views, and the next store
    ///   marks again;
    /// - a remap is followed (the new page guarded at every view, a store to
    ///   it marks), and releasing the guard opens everything.
    #[test]
    fn serial_a_texture_source_guard_marks_its_texture_on_a_title_store_at_every_view() {
        let _serial = serial_guard();
        use victory_mem::{ArenaId, Class, Home, Kind};
        let (pages, at) = pages_and_views(4, 2);
        let (a, b) = (at[0] as usize, at[1] as usize);
        let engine = rest_off(Engine::new(Range::new(a as u64, (4 * PAGE) as u64)));
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(a as u64, (4 * PAGE) as u64),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        attach(engine.clone());
        let id = TextureId(5);
        // The texture's source: pages 1 and 2 of the pool.
        let src = Range::new((a + PAGE) as u64, (2 * PAGE) as u64);
        assert!(engine.guard_texture_source(id, &[src]));
        let unit = |view: usize, page: usize, u: usize| view + page * PAGE + u * UNIT as usize;
        let page = |p: usize| Range::new((a + p * PAGE) as u64, PAGE as u64);
        let marks = |frame: u32| engine.begin_submission(frame, &[]).dirty_textures;
        let faults = || engine.texture_source_counters().faults;

        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 1, 0)), PAGE_READONLY);
            assert_eq!(os_prot(unit(v, 2, 15)), PAGE_READONLY);
            assert_eq!(os_prot(unit(v, 0, 0)), PAGE_READWRITE);
            assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READWRITE);
        }
        assert!(marks(1).is_empty(), "nothing before a store");

        // A store through the alias: one fault, the whole page open at both
        // views (`VICTORY_VK_VP_SHADOW`: at the alias only), the texture
        // marked at its own address.
        let view_only = shadow::on();
        store(unit(b, 1, 3), 1);
        assert_eq!(faults(), 1);
        for v in [a, b] {
            let want = if view_only && v == a {
                PAGE_READONLY
            } else {
                PAGE_READWRITE
            };
            assert_eq!(os_prot(unit(v, 1, 0)), want, "opened");
            assert_eq!(os_prot(unit(v, 1, 15)), want, "the whole page");
            assert_eq!(os_prot(unit(v, 2, 0)), PAGE_READONLY, "the next page");
        }
        assert_eq!(marks(2), vec![(id, page(1))]);
        // Stores to the open page take no fault and mark nothing; with the
        // shadow, the first store through the other view faults once more,
        // opens the page there and marks it again (a store after the mark).
        store(unit(a, 1, 9), 2);
        store(unit(b, 1, 0), 3);
        assert_eq!(faults(), 1 + u64::from(view_only));
        if view_only {
            let m = marks(3);
            assert!(!m.is_empty(), "marked again");
            assert!(
                m.iter()
                    .all(|(t, r)| *t == id && r.start >= page(1).start && r.end <= page(1).end),
                "{m:?}"
            );
            store(unit(a, 1, 10), 4);
            store(unit(b, 1, 1), 5);
            assert_eq!(faults(), 2);
        }
        assert!(marks(3).is_empty());

        // The re-arm (the consumer's, before it reads): guarded again at
        // both views; the next store marks again, the other page on its own.
        engine.rearm_texture_source(id);
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 1, 5)), PAGE_READONLY, "armed again");
        }
        store(unit(a, 1, 5), 4);
        store(unit(a, 2, 5), 5);
        assert_eq!(faults(), 3 + u64::from(view_only));
        assert_eq!(
            marks(4),
            vec![(id, Range::new(page(1).start, 2 * PAGE as u64))]
        );
        engine.rearm_texture_source(id);

        // A remap: page 3 now shows where page 1 did.
        let mid = a + PAGE;
        assert_eq!(
            XMemMapPhysicalPages(mid as *mut c_void, 1, pages[3..].as_ptr()),
            mid as *mut c_void
        );
        let modes = engine.guards.remap_modes();
        if modes.defer {
            // `VICTORY_VK_REMAP_DEFER` (victory-mem `guard/watch.rs`): the
            // new page is left open at every view and the texture marked
            // for it, as after a store; the re-arm guards it at every view,
            // and the next store faults and marks.
            for v in [a, b] {
                assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READWRITE, "left open");
            }
            let f = faults();
            store(unit(b, 3, 4), 1);
            assert_eq!(faults(), f, "an open page takes no fault");
            let got = marks(5);
            assert!(
                got.contains(&(id, page(1))),
                "the remap marks the address the texture is at: {got:?}"
            );
            engine.rearm_texture_source(id);
            for v in [a, b] {
                assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READONLY, "armed by the re-arm");
                assert_eq!(os_prot(unit(v, 3, 15)), PAGE_READONLY);
            }
            store(unit(b, 3, 4), 2);
            assert_eq!(faults(), f + 1);
            assert!(marks(6).contains(&(id, page(1))));
            // `VICTORY_VK_REMAP_LAZY`: the old page, still shown at `b`,
            // stays armed, nobody's; a store opens it whole with no mark.
            let lazy = if modes.lazy {
                PAGE_READONLY
            } else {
                PAGE_READWRITE
            };
            assert_eq!(os_prot(unit(b, 1, 0)), lazy);
            store(unit(b, 1, 3), 1);
            assert_eq!(faults(), f + 1, "the old page is nobody's now");
            assert_eq!(os_prot(unit(b, 1, 0)), PAGE_READWRITE);
            assert_eq!(os_prot(unit(b, 1, 15)), PAGE_READWRITE);
            assert_eq!(engine.guards.tracked(phys_of(b + PAGE).unwrap().0), None);
            assert!(marks(7).iter().all(|m| m.0 != id));
        } else {
            // The new page is guarded at every view, the old one let go
            // (still shown at `b`).
            for v in [a, b] {
                assert_eq!(os_prot(unit(v, 3, 0)), PAGE_READONLY);
            }
            assert_eq!(os_prot(unit(b, 1, 0)), PAGE_READWRITE);
            let f = faults();
            store(unit(b, 1, 3), 1);
            assert_eq!(faults(), f, "the old page is nobody's now");
            store(unit(b, 3, 4), 1);
            assert_eq!(faults(), f + 1);
            let got = marks(5);
            assert!(
                got.contains(&(id, page(1))),
                "the store to the new page marks the address the texture is at: {got:?}"
            );
        }

        // Released: everything opens, and a store marks nothing. With
        // `VICTORY_VK_VP_SHADOW` a view a fault never opened may still be
        // read-only (the table had nothing armed there to open): the first
        // store through it is settled and opens it, no mark, no guard fault.
        engine.unguard_texture_source(id);
        let f = faults();
        for v in [a, b] {
            for p in 0..4 {
                for u in [0, 15] {
                    if shadow::on() {
                        store(unit(v, p, u), 9);
                    }
                    assert_eq!(
                        os_prot(unit(v, p, u)),
                        PAGE_READWRITE,
                        "view {}, page {p}, unit {u}",
                        if v == a { "a" } else { "b" }
                    );
                }
            }
        }
        assert_eq!(faults(), f);
        store(unit(a, 2, 1), 1);
        assert!(marks(20).iter().all(|m| m.0 != id));
        assert_eq!(engine.texture_source_counters().live, 0);
        release_views(&pages, &[a, b]);
    }

    /// `VICTORY_VK_NEW_VIEW_LAZY_OPEN` on real views: a page a remap took out
    /// of its texture guard (kept armed, lazy) and then shown at an address
    /// no watch covers gets no protection there, and the table holds it open;
    /// its old view keeps its read-only units, and a store through that view
    /// opens it everywhere and forgets it, with no mark (it is nobody's).
    #[test]
    fn serial_a_lazy_pages_new_view_is_left_open() {
        let _serial = serial_guard();
        use victory_mem::{ArenaId, Class, Home, Kind};
        let (pages, at) = pages_and_views(4, 2);
        let (a, b) = (at[0] as usize, at[1] as usize);
        let engine = rest_off(Engine::new(Range::new(a as u64, (4 * PAGE) as u64)));
        engine
            .guards
            .set_remap_modes(victory_mem::guard::RemapModes {
                defer: true,
                lazy: true,
                exact: true,
            });
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(a as u64, (4 * PAGE) as u64),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        attach(engine.clone());
        let id = TextureId(7);
        assert!(engine.guard_texture_source(id, &[Range::new((a + PAGE) as u64, PAGE as u64)]));
        let p1 = phys_of(b + PAGE).unwrap().0;
        for v in [a, b] {
            assert_eq!(os_prot(v + PAGE), PAGE_READONLY);
        }
        // Page 3 now shows where page 1 did: page 1 leaves the guard, kept
        // armed (still shown at `b`).
        assert_eq!(
            XMemMapPhysicalPages((a + PAGE) as *mut c_void, 1, pages[3..].as_ptr()),
            (a + PAGE) as *mut c_void
        );
        assert_eq!(os_prot(b + PAGE), PAGE_READONLY, "kept armed (lazy)");
        // Page 1 shown again where no watch is: nothing set there.
        let c = a + 2 * PAGE;
        assert_eq!(
            XMemMapPhysicalPages(c as *mut c_void, 1, pages[1..2].as_ptr()),
            c as *mut c_void
        );
        let left_open = victory_mem::guard::new_view_lazy_open_on();
        let want = if left_open {
            PAGE_READWRITE
        } else {
            PAGE_READONLY
        };
        assert_eq!(os_prot(c), want, "the lazy page's new view");
        assert_eq!(os_prot(c + PAGE - 1), want);
        assert_eq!(
            os_prot(b + PAGE),
            PAGE_READONLY,
            "its old view keeps its units"
        );
        let armed = if left_open { 0 } else { 0xFFFF };
        assert_eq!(
            engine.guards.tracked_units(p1),
            Some((Protect::WriteGuard, armed))
        );
        let f = engine.texture_source_counters().faults;
        store(c + 0x10, 1);
        // Through the old view: opened everywhere and forgotten, no mark.
        store(b + PAGE + 0x20, 2);
        assert_eq!(os_prot(b + PAGE), PAGE_READWRITE);
        assert_eq!(os_prot(c), PAGE_READWRITE);
        assert_eq!(engine.guards.tracked(p1), None);
        assert_eq!(engine.texture_source_counters().faults, f, "nobody's");
        assert!(engine.begin_submission(1, &[]).dirty_textures.iter().all(
            |m| m.0 != id || m.1.start >= (a + PAGE) as u64 && m.1.end <= (a + 2 * PAGE) as u64
        ));
        engine.unguard_texture_source(id);
        release_views(&pages, &[a, b]);
    }

    /// `VICTORY_VK_NEW_VIEW_EXACT` on real views: a new view of a page whose
    /// units are partly open gets the protection of its armed units only, so
    /// a store to an open unit through it takes no fault (and marks nothing
    /// again), and a store to an armed unit faults and marks the texture
    /// that has it. Two textures share the page, half each.
    #[test]
    fn serial_a_new_view_is_protected_over_the_armed_units_only() {
        let _serial = serial_guard();
        use victory_mem::{ArenaId, Class, Home, Kind};
        let (pages, at) = pages_and_views(2, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (2 * PAGE) as u64)));
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(a as u64, (2 * PAGE) as u64),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        attach(engine.clone());
        let half = 8 * UNIT as u64;
        let (ta, tb) = (TextureId(11), TextureId(12));
        assert!(engine.guard_texture_source(ta, &[Range::new(a as u64, half)]));
        assert!(engine.guard_texture_source(tb, &[Range::new(a as u64 + half, half)]));
        let marks = |frame: u32| engine.begin_submission(frame, &[]).dirty_textures;
        let faults = || engine.texture_source_counters().faults;
        // A store opens the first texture's half only.
        store(a + UNIT as usize, 1);
        assert_eq!(faults(), 1);
        assert_eq!(marks(1), vec![(ta, Range::new(a as u64, half))]);
        assert_eq!(os_prot(a + UNIT as usize), PAGE_READWRITE);
        assert_eq!(os_prot(a + 9 * UNIT as usize), PAGE_READONLY);

        // A third view of page 0, outside the window.
        let c = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(c, 0);
        assert_eq!(
            XMemMapPhysicalPages(c as *mut c_void, 1, pages.as_ptr()),
            c as *mut c_void
        );
        if victory_mem::guard::new_view_exact_on() {
            for u in 0..8 {
                assert_eq!(
                    os_prot(c + u * UNIT as usize),
                    PAGE_READWRITE,
                    "open unit {u}"
                );
                assert_eq!(
                    os_prot(c + (u + 8) * UNIT as usize),
                    PAGE_READONLY,
                    "armed unit {u}"
                );
            }
            store(c + 2 * UNIT as usize, 2);
            assert_eq!(faults(), 1, "an open unit takes no fault at the new view");
            assert!(marks(2).is_empty());
        }
        store(c + 9 * UNIT as usize, 3);
        assert_eq!(faults(), 2);
        assert!(marks(3).contains(&(tb, Range::new(a as u64 + half, half))));

        engine.unguard_texture_source(ta);
        engine.unguard_texture_source(tb);
        let mut old = 0;
        // SAFETY: our view; opened before it goes.
        unsafe { VirtualProtect(c as *const c_void, PAGE, PAGE_READWRITE, &mut old) };
        assert_eq!(
            XMemMapPhysicalPages(c as *mut c_void, 1, std::ptr::null()),
            c as *mut c_void
        );
        release_views(&pages, &[a]);
    }

    /// A file of `n` bytes of `v`, and the file opened for reading (a real
    /// `ReadFile` is the kernel writing the caller's buffer).
    fn file_of(n: usize, v: u8) -> (tempfile::TempDir, std::fs::File) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, vec![v; n]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        (dir, file)
    }

    /// Guard rest on real views (victory-mem `VICTORY_VK_GUARD_REST_US`): a
    /// store through one view opens its page (at that view only under
    /// `VICTORY_VK_VP_SHADOW`); the consumer's re-arm leaves it open while
    /// it rests and marks the texture again, so a store meanwhile takes no
    /// fault and is in the next read. A `ReadFile` through the other view,
    /// which the fault left read-only under the shadow while the table holds
    /// the unit open, still lands once announced (`kernel_open` opens every
    /// unit it writes at every view; it opened the armed ones only, and the
    /// kernel's write failed there). After its rest the re-arm guards the
    /// page at both views again.
    #[test]
    fn serial_a_resting_unit_stays_open_is_marked_again_and_takes_a_kernel_write_at_any_view() {
        let _serial = serial_guard();
        use std::io::Read;
        use victory_mem::{ArenaId, Class, Home, Kind};
        let (pages, at) = pages_and_views(2, 2);
        let (a, b) = (at[0] as usize, at[1] as usize);
        let engine = rest_off(Engine::new(Range::new(a as u64, (2 * PAGE) as u64)));
        engine.guards.set_guard_rest_us(10_000_000, false);
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(a as u64, (2 * PAGE) as u64),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        attach(engine.clone());
        let id = TextureId(6);
        let src = Range::new(a as u64, PAGE as u64);
        engine.textures.watch(id, src);
        assert!(engine.guard_texture_source(id, &[src]));
        let unit = |view: usize, u: usize| view + u * UNIT as usize;
        let marks = |frame: u32| engine.begin_submission(frame, &[]).dirty_textures;
        let faults = || engine.texture_source_counters().faults;
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 0)), PAGE_READONLY);
        }

        store(unit(b, 2), 1);
        assert_eq!(faults(), 1);
        assert_eq!(os_prot(unit(b, 2)), PAGE_READWRITE);
        assert!(!marks(1).is_empty(), "the fault's mark");
        // The consumer's re-arm: resting, left open, asked about again.
        engine.rearm_texture_source(id);
        assert_eq!(os_prot(unit(b, 2)), PAGE_READWRITE, "resting");
        assert_eq!(marks(2), vec![(id, src)], "marked again by the re-arm");
        store(unit(b, 3), 2);
        assert_eq!(faults(), 1, "no fault while it rests");

        // A kernel write through the other view, announced: it lands.
        let read_into = |at: usize, n: usize| {
            let (_dir, mut file) = file_of(n, 0x5A);
            // SAFETY: our view, `n` bytes; the kernel writes it.
            let buf = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, n) };
            file.read(buf)
        };
        let r = Range::new(unit(a, 4) as u64, UNIT as u64);
        let k = engine.kernel_will_write(r);
        assert_eq!(os_prot(unit(a, 4)), PAGE_READWRITE, "opened at every view");
        assert_eq!(read_into(unit(a, 4), UNIT as usize).unwrap(), UNIT as usize);
        engine.kernel_wrote(k);
        // SAFETY: our view, read back.
        assert_eq!(unsafe { (unit(b, 4) as *const u8).read_volatile() }, 0x5A);

        // The rest is over: the re-arm guards the page at both views.
        engine.guards.set_guard_rest_us(0, false);
        let _ = marks(3);
        engine.rearm_texture_source(id);
        for v in [a, b] {
            assert_eq!(os_prot(unit(v, 2)), PAGE_READONLY, "armed after its rest");
            assert_eq!(os_prot(unit(v, 4)), PAGE_READONLY);
        }
        store(unit(a, 2), 3);
        assert_eq!(faults(), 2, "a store after it faults again");
        engine.unguard_texture_source(id);
        release_views(&pages, &[a, b]);
    }

    /// The loader stall (run 1127), on real views: the title's `ReadFile` into
    /// a guarded page. Without the engine's announcement the kernel's write
    /// fails (it does not fault into the handler) and the title retries it
    /// forever; with it the read succeeds, the texture over the bytes is
    /// marked only once they are there, and the next upload's re-arm guards
    /// the units again. Also for a page a CPU watch guards.
    #[test]
    fn serial_a_readfile_into_a_guarded_page_fails_unannounced_and_succeeds_announced() {
        let _serial = serial_guard();
        use std::io::Read;
        use victory_mem::{ArenaId, Class, Home, Kind};
        let (pages, at) = pages_and_views(4, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (4 * PAGE) as u64)));
        engine.edit_ranges(|t| {
            t.insert(
                Range::new(a as u64, (4 * PAGE) as u64),
                Home {
                    class: Class::Section,
                    kind: Kind::CardOnly,
                    arena: ArenaId(1),
                    offset: 0,
                },
            )
            .unwrap()
        });
        attach(engine.clone());
        let id = TextureId(5);
        let src = Range::new(a as u64, (2 * PAGE) as u64);
        engine.textures.watch(id, src);
        assert!(engine.guard_texture_source(id, &[src]));
        let w = engine.watch_cpu(Range::new((3 * PAGE + a) as u64, PAGE as u64));
        let unit = |page: usize, u: usize| a + page * PAGE + u * UNIT as usize;
        assert_eq!(os_prot(unit(0, 0)), PAGE_READONLY);
        assert_eq!(os_prot(unit(3, 0)), PAGE_READONLY);
        let read_into = |at: usize, n: usize| {
            let (_dir, mut file) = file_of(n, 0x5A);
            // SAFETY: our view, `n` bytes; the kernel writes it.
            let buf = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, n) };
            file.read(buf)
        };

        // The texture's page, unannounced: the kernel's write fails.
        let err = read_into(unit(0, 1), 3 * UNIT as usize).expect_err("a guarded page");
        assert!(
            matches!(err.raw_os_error(), Some(998 | 1784)),
            "ERROR_NOACCESS or ERROR_INVALID_USER_BUFFER: {err:?}"
        );
        // Announced: it lands, nothing is marked until it has, and the
        // units stay open (a re-arm from another thread leaves them).
        let r = Range::new(unit(0, 1) as u64, 3 * UNIT as u64);
        let k = engine.kernel_will_write(r);
        engine.rearm_texture_source(id);
        assert_eq!(os_prot(unit(0, 1)), PAGE_READWRITE);
        assert!(engine.begin_submission(1, &[]).dirty_textures.is_empty());
        assert_eq!(
            read_into(unit(0, 1), 3 * UNIT as usize).unwrap(),
            3 * UNIT as usize
        );
        engine.kernel_wrote(k);
        // SAFETY: our view, read back.
        assert_eq!(unsafe { (unit(0, 2) as *const u8).read_volatile() }, 0x5A);
        assert_eq!(
            engine.begin_submission(2, &[]).dirty_textures,
            vec![(id, r)]
        );
        engine.rearm_texture_source(id);
        assert_eq!(
            os_prot(unit(0, 1)),
            PAGE_READONLY,
            "guarded again at the upload"
        );
        assert_eq!(os_prot(unit(0, 3)), PAGE_READONLY);

        // The CPU watch's page: the same.
        assert!(read_into(unit(3, 4), UNIT as usize).is_err());
        let r = Range::new(unit(3, 4) as u64, UNIT as u64);
        let k = engine.kernel_will_write(r);
        assert_eq!(read_into(unit(3, 4), UNIT as usize).unwrap(), UNIT as usize);
        engine.kernel_wrote(k);
        let mut out = Vec::new();
        engine.take_cpu_writes(w, &mut out);
        assert_eq!(out, vec![r], "the watch hears of it");
        engine.unwatch_cpu(w);
        engine.unguard_texture_source(id);
        release_views(&pages, &[a]);
    }

    /// Costs of a CPU watch on real faults (run by hand, `--ignored
    /// --nocapture`): 10,000 scattered units (every other unit of 1,250
    /// pages), then a 460 KiB contiguous ring written every frame.
    #[test]
    #[ignore = "bench: prints numbers"]
    fn serial_bench_cpu_watch_costs() {
        let _serial = serial_guard();
        use std::time::Instant;
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
        // ---- 10,000 scattered units -----------------------------------------
        let n = 1250;
        let (pages, at) = pages_and_views(n, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (n * PAGE) as u64)));
        attach(engine.clone());
        let t0 = Instant::now();
        let w = engine.watch_cpu(Range::new(a as u64, (n * PAGE) as u64));
        eprintln!(
            "scattered: watch of {} pages ({} MiB): {:.0} us",
            n,
            (n * PAGE) >> 20,
            us(t0.elapsed())
        );
        let units: Vec<usize> = (0..n * 8)
            .map(|k| a + (k / 8) * PAGE + (k % 8) * 2 * UNIT as usize)
            .collect();
        let take = || {
            let mut out = Vec::new();
            let t = Instant::now();
            engine.take_cpu_writes(w, &mut out);
            (out.len(), t.elapsed())
        };
        for round in 0..5 {
            let f0 = engine.cpu_watch_counters().faults;
            let t = Instant::now();
            for (i, &u) in units.iter().enumerate() {
                store(u, (round * 7 + i) as u8);
            }
            let stores = t.elapsed();
            let faults = engine.cpu_watch_counters().faults - f0;
            let (ranges, took) = take();
            let c = engine.cpu_watch_counters();
            eprintln!(
                "scattered round {round}: {} stores {:.0} us, {} faults ({:.1} us/fault); take {:.0} us -> {} ranges; hot {}",
                units.len(),
                us(stores),
                faults,
                if faults > 0 {
                    us(stores) / faults as f64
                } else {
                    0.0
                },
                us(took),
                ranges,
                c.hot_units
            );
        }
        let (ranges, took) = take();
        eprintln!(
            "scattered idle take (hash {} hot units): {:.0} us -> {} ranges",
            engine.cpu_watch_counters().hot_units,
            us(took),
            ranges
        );
        let t = Instant::now();
        engine.unwatch_cpu(w);
        eprintln!("scattered unwatch: {:.0} us", us(t.elapsed()));
        release_views(&pages, &[a]);

        // ---- a 460 KiB contiguous ring ---------------------------------------
        let n = 16;
        let (pages, at) = pages_and_views(n, 1);
        let a = at[0] as usize;
        let engine = rest_off(Engine::new(Range::new(a as u64, (n * PAGE) as u64)));
        attach(engine.clone());
        let ring = Range::new((a + 3 * PAGE) as u64, 460 * 1024);
        let w = engine.watch_cpu(ring);
        let ring_units = 460 * 1024 / UNIT as usize;
        for frame in 0..14 {
            let f0 = engine.cpu_watch_counters().faults;
            let t = Instant::now();
            for k in 0..ring_units {
                store(ring.start as usize + k * UNIT as usize, (frame + k) as u8);
            }
            let stores = t.elapsed();
            let faults = engine.cpu_watch_counters().faults - f0;
            let mut out = Vec::new();
            let t = Instant::now();
            engine.take_cpu_writes(w, &mut out);
            let took = t.elapsed();
            eprintln!(
                "ring frame {frame}: {} stores {:.0} us, {} faults ({:.1} us/fault); take {:.0} us -> {} ranges, hot {}",
                ring_units,
                us(stores),
                faults,
                if faults > 0 {
                    us(stores) / faults as f64
                } else {
                    0.0
                },
                us(took),
                out.len(),
                engine.cpu_watch_counters().hot_units
            );
        }
        engine.unwatch_cpu(w);
        release_views(&pages, &[a]);
    }

    /// Neon 3.5: the last hold on a section that xmem freed meanwhile is
    /// not let go on the thread that reads through `PageBytes`.
    #[test]
    fn serial_a_section_freed_during_a_read_closes_on_xmems_thread() {
        let _serial = serial_guard();
        let (pages, at) = pages_and_views(1, 1);
        let a = at[0];
        let id = page_id(pages[0]);
        XPageBytes.with(&[id], &mut |_| {
            assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
            assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        });
        assert!(
            sections().contains_key(&id.section.0),
            "closed on the reader's thread"
        );
        // The next xmem call lets it go; nothing reads it after.
        empty_graveyard();
        assert!(!sections().contains_key(&id.section.0), "closed by xmem");
        let mut out = [0u8; 8];
        assert!(!XPageBytes.read(id, 0, &mut out));
    }
}
