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
//!   access; on `NotOurs` the fault goes on to the next handler.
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

use std::sync::Arc;

use victory_mem::{Engine, PhysPage};

/// Registers [`attach`] with victory-gpu's `on_vk_engine` (called from
/// xmem's module init; the backend calls it once it exists, or at once if
/// it already does). Idempotent.
pub(crate) fn register() {
    todo!("WP-M7")
}

/// Connects xmem to `engine`: replays every existing view into it,
/// registers the protector, installs the fault handler. Once per process
/// (a second call is ignored, except in tests after [`detach`]).
pub(crate) fn attach(engine: Arc<Engine>) {
    todo!("WP-M7")
}

/// Disconnects (tests only): xmem stops feeding, the handler passes every
/// fault on. Protections already set stay as they are.
#[cfg(test)]
pub(crate) fn detach() {
    todo!("WP-M7")
}

/// The physical page title address `addr` shows, with the byte offset in
/// it, from xmem's views (any view, inside the page table's window or
/// not). `None` if no view shows a page there. Never waits on the
/// `PHYSICAL` lock (see the module doc).
pub(crate) fn phys_of(addr: usize) -> Option<(PhysPage, u32)> {
    todo!("WP-M7")
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use std::sync::Mutex;
    use victory_mem::engine::{CopyBackExec, Touch};
    use victory_mem::own::CopyBackPlan;
    use victory_mem::{Backing, GpuEpoch, Range};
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
    #[test]
    #[ignore = "WP-M7: not built yet"]
    fn serial_engine_guards_fault_once_at_every_view_and_fetch_on_claim() {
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
        let engine = Arc::new(Engine::new(Range::new(a_at as u64, PAGE as u64)));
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

        // A store through the alias faults once, opens unit 0 everywhere.
        // SAFETY: a mapped view of ours; the handler opens it.
        unsafe { (b as *mut u8).add(8).write_volatile(1) };
        assert_eq!(engine.guards.counters().write_faults, 1);
        // SAFETY: as above; unit 0 is open now at both views.
        unsafe {
            (b as *mut u8).add(9).write_volatile(2);
            (a as *mut u8).add(10).write_volatile(3);
        }
        assert_eq!(engine.guards.counters().write_faults, 1);
        // Unit 1 is still guarded: a second fault.
        // SAFETY: as above.
        unsafe { (a as *mut u8).add(0x1000).write_volatile(4) };
        assert_eq!(engine.guards.counters().write_faults, 2);

        // Our own write through the section view: no fault, recorded.
        assert!(write_physical(&pages, 0x3000, &[5; 8]));
        pages_written(&pages, 0x3000, 8);
        assert_eq!(engine.guards.counters().write_faults, 2);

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
    #[ignore = "WP-M7: not built yet"]
    fn serial_an_unknown_address_is_not_ours() {
        assert_eq!(phys_of(0x10), None);
    }
}
