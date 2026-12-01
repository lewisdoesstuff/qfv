//! S4.md §6, the CPU-only tests: a fake card (a fetch that makes a pattern
//! from the submission), a fake fence, and real no-access protection on
//! the "title" view of a pagefile section whose second view stands in for
//! the section writer.

use super::*;
use std::sync::atomic::AtomicUsize;
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_NOACCESS,
    PAGE_READWRITE, UnmapViewOfFile, VirtualProtect,
};

/// Tests share the hooks: one at a time (with watch's lazy tests too).
use super::TEST_SERIAL as SERIAL;

/// The section of the running test: its title view, its alias view, its
/// length.
static TITLE: AtomicUsize = AtomicUsize::new(0);
static ALIAS: AtomicUsize = AtomicUsize::new(0);
static LEN: AtomicUsize = AtomicUsize::new(0);

/// What the fakes saw, in order: ("wait", submission), ("fetch", at),
/// ("written", at).
static LOG: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
/// Arming refused while set.
static REFUSE: AtomicBool = AtomicBool::new(false);
/// A fetch blocks while set (the claim-during-release test).
static HOLD_FETCH: AtomicBool = AtomicBool::new(false);
static IN_FETCH: AtomicBool = AtomicBool::new(false);

use std::sync::atomic::AtomicBool;

fn log(what: &'static str, n: usize) {
    LOG.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((what, n));
}

fn logged() -> Vec<(&'static str, usize)> {
    std::mem::take(&mut *LOG.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The card's bytes for `submission` at title address `at`.
fn pattern(submission: u64, at: usize) -> u8 {
    (submission as u8).wrapping_mul(31) ^ ((at / 4096) as u8) ^ 0x5a
}

fn fake_wait(submission: u64) {
    log("wait", submission as usize);
}

fn fake_fetch(owner: Owner, at: usize, out: &mut [u8]) -> bool {
    IN_FETCH.store(true, Ordering::SeqCst);
    while HOLD_FETCH.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    log("fetch", at);
    for (k, b) in out.iter_mut().enumerate() {
        *b = pattern(owner.submission, at + k);
    }
    IN_FETCH.store(false, Ordering::SeqCst);
    true
}

/// Writes through the alias view, as the section writer does.
fn fake_write(at: usize, bytes: &[u8]) {
    let off = at - TITLE.load(Ordering::SeqCst);
    assert!(off + bytes.len() <= LEN.load(Ordering::SeqCst));
    // SAFETY: the alias view of the test's section, read-write.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (ALIAS.load(Ordering::SeqCst) + off) as *mut u8,
            bytes.len(),
        )
    };
}

fn protect(at: usize, len: usize, p: u32) -> bool {
    let mut old = 0;
    // SAFETY: the test's own view.
    unsafe { VirtualProtect(at as *const _, len, p, &mut old) != 0 }
}

fn fake_arm(at: usize, len: usize) -> bool {
    !REFUSE.load(Ordering::SeqCst) && protect(at, len, PAGE_NOACCESS)
}

fn fake_disarm(at: usize, len: usize) {
    assert!(protect(at, len, PAGE_READWRITE));
}

fn fake_written(at: usize, _len: usize) {
    log("written", at);
}

/// The test VEH: S1's `on_fault` asks [`on_fault`] first.
unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode == windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION
        && r.NumberParameters >= 2
        && on_fault(r.ExceptionInformation[1])
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// A section of `pages` pages with two views; the hooks set; the test
/// serialized. Dropped: views and section gone.
struct Rig {
    _serial: std::sync::MutexGuard<'static, ()>,
    title: usize,
    alias: usize,
    handle: windows_sys::Win32::Foundation::HANDLE,
}

impl Rig {
    fn new(pages: usize) -> Rig {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        static VEH: std::sync::Once = std::sync::Once::new();
        // SAFETY: the handler only touches owned pages of test sections.
        VEH.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(veh));
        });
        force_on();
        forget_demotions();
        let len = pages * PAGE;
        // SAFETY: a pagefile section and two views of it, ours.
        let (handle, title, alias) = unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!handle.is_null());
            let t = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            let a = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            assert!(t != 0 && a != 0 && t % PAGE == 0);
            (handle, t, a)
        };
        TITLE.store(title, Ordering::SeqCst);
        ALIAS.store(alias, Ordering::SeqCst);
        LEN.store(len, Ordering::SeqCst);
        REFUSE.store(false, Ordering::SeqCst);
        HOLD_FETCH.store(false, Ordering::SeqCst);
        set_hooks(Hooks {
            wait: fake_wait,
            fetch: fake_fetch,
            write: fake_write,
            arm: fake_arm,
            disarm: fake_disarm,
            written: fake_written,
        });
        logged();
        Rig {
            _serial: serial,
            title,
            alias,
            handle,
        }
    }

    fn page(&self, k: usize) -> usize {
        self.title + k * PAGE
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        // Nothing of this section stays owned (another test may get the
        // same addresses).
        release(self.title, LEN.load(Ordering::SeqCst), Release::Shutdown);
        if let Some(m) = FAULTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            m.retain(|&p, _| {
                p < self.title / PAGE || p >= (self.title + LEN.load(Ordering::SeqCst)) / PAGE
            });
        }
        // SAFETY: the views and section made in `new`.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.title as *mut _,
            });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.alias as *mut _,
            });
            CloseHandle(self.handle);
        }
    }
}

fn read(at: usize) -> u8 {
    // SAFETY: the test's title view (a fault there releases the page).
    unsafe { std::ptr::read_volatile(at as *const u8) }
}

fn write(at: usize, v: u8) {
    // SAFETY: as `read`.
    unsafe { std::ptr::write_volatile(at as *mut u8, v) }
}

fn owner(copy: ConsumerId, submission: u64) -> Owner {
    Owner { copy, submission }
}

/// R1: a claimed page has the card's bytes when the title reads it; the
/// page is CPU-current after, and its consumers were told.
#[test]
fn a_claimed_page_is_fetched_when_the_title_reads_it() {
    let rig = Rig::new(2);
    let at = rig.page(0);
    write(at + 100, 7);
    let c = claim(at, PAGE, owner(41, 3));
    assert_eq!((c.pages, c.eager.len()), (1, 0));
    assert!(owned(at / PAGE));
    assert_eq!(read(at + 100), pattern(3, at + 100));
    assert_eq!(state(at / PAGE), State::Cpu);
    assert_eq!(read(at + PAGE - 1), pattern(3, at + PAGE - 1));
    assert_eq!(logged(), [("wait", 3), ("fetch", at), ("written", at)]);
    // The page beside it was never claimed: no fetch.
    write(rig.page(1), 9);
    assert_eq!(read(rig.page(1)), 9);
    assert!(logged().is_empty());
}

/// R1: a title write to part of an owned page lands on the fetched rest.
#[test]
fn a_partial_title_write_keeps_the_fetched_rest() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(42, 5));
    write(at + 8192, 0xee);
    assert_eq!(read(at + 8192), 0xee);
    assert_eq!(read(at + 8191), pattern(5, at + 8191));
    assert_eq!(read(at + 8193), pattern(5, at + 8193));
}

/// R2: another consumer's take releases the range first; the owner's
/// own take does not (its card copy is current).
#[test]
fn another_consumers_take_releases_first_and_the_owners_does_not() {
    let rig = Rig::new(3);
    let at = rig.page(0);
    claim(at, 3 * PAGE, owner(43, 2));
    assert_eq!(before_take(43, at, at + 3 * PAGE), Released::default());
    assert!(owned_in(at, 3 * PAGE));
    let r = before_take(44, at + PAGE, at + PAGE + 10);
    assert_eq!(
        r,
        Released {
            pages: 1,
            fetched: PAGE
        }
    );
    assert!(!owned(at / PAGE + 1));
    assert!(owned(at / PAGE) && owned(at / PAGE + 2));
}

/// R3: a kernel write over whole owned pages gives them back with nothing
/// fetched; the pages it writes in part are fetched first.
#[test]
fn a_kernel_write_fetches_only_the_pages_it_writes_in_part() {
    let rig = Rig::new(4);
    let at = rig.page(0);
    claim(at, 4 * PAGE, owner(45, 8));
    let r = before_kernel_write(at + PAGE / 2, 2 * PAGE);
    assert_eq!(r.pages, 3);
    assert_eq!(r.fetched, 2 * PAGE);
    assert!(!owned_in(at, 3 * PAGE));
    assert!(owned(at / PAGE + 3));
    // The whole page in the middle was not fetched: its old bytes stay
    // for the kernel to write over.
    let fetched: Vec<usize> = logged()
        .into_iter()
        .filter(|e| e.0 == "fetch")
        .map(|e| e.1)
        .collect();
    assert_eq!(fetched, [at, at + 2 * PAGE]);
}

/// R4/R5: our own CPU access (a copy, a fill, a held copy) releases the
/// range at the call; no fault is needed.
#[test]
fn our_own_access_releases_at_the_call() {
    let rig = Rig::new(2);
    let at = rig.page(0);
    claim(at, 2 * PAGE, owner(46, 4));
    assert!(owned_in(at + PAGE - 4, 8));
    let r = release(at + PAGE - 4, 8, Release::OurCopy);
    assert_eq!(r.pages, 2);
    // Read with no fault: the protection is back.
    let mut buf = [0u8; 8];
    // SAFETY: the test's title view, read-write again.
    unsafe { std::ptr::copy_nonoverlapping((at + PAGE - 4) as *const u8, buf.as_mut_ptr(), 8) };
    for (k, b) in buf.iter().enumerate() {
        assert_eq!(*b, pattern(4, at + PAGE - 4 + k));
    }
}

/// R6: before an unmap the owned pages are written into the section: a
/// view made after shows the card's bytes.
#[test]
fn an_unmapping_writes_the_cards_bytes_into_the_section() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(47, 6));
    release(at, PAGE, Release::Remap);
    // SAFETY: the alias view of the section, read-write.
    let b = unsafe { std::ptr::read_volatile((rig.alias + 300) as *const u8) };
    assert_eq!(b, pattern(6, at + 300));
}

/// R7: letting the owner's card copy go releases every page it owns, and
/// only those.
#[test]
fn letting_the_owner_go_releases_its_pages() {
    let rig = Rig::new(3);
    let at = rig.page(0);
    claim(at, PAGE, owner(48, 1));
    claim(at + 2 * PAGE, PAGE, owner(48, 2));
    claim(at + PAGE, PAGE, owner(49, 2));
    let r = release_all_of(48, Release::CopyDropped);
    assert_eq!(r.pages, 2);
    assert!(!owned(at / PAGE) && !owned(at / PAGE + 2));
    assert!(owned(at / PAGE + 1));
    assert_eq!(
        release_all_of(48, Release::CopyDropped),
        Released::default()
    );
}

/// R8: a new copy over an owned range is made from title memory: the
/// range is released before it reads.
#[test]
fn a_new_copy_over_an_owned_range_reads_the_cards_bytes() {
    let rig = Rig::new(2);
    let at = rig.page(0);
    claim(at, 2 * PAGE, owner(50, 9));
    release(at, 2 * PAGE, Release::NewCopy);
    let copy: Vec<u8> = (0..2 * PAGE).step_by(4096).map(|k| read(at + k)).collect();
    for (i, b) in copy.iter().enumerate() {
        assert_eq!(*b, pattern(9, at + i * 4096));
    }
}

/// The saving: the owner's next flight claiming the same pages moves the
/// submission on, with nothing fetched and no arming; the release after
/// waits for the newest.
#[test]
fn a_reclaim_by_the_next_flight_fetches_nothing() {
    let rig = Rig::new(2);
    let at = rig.page(0);
    claim(at, 2 * PAGE, owner(51, 10));
    let c = claim(at, 2 * PAGE, owner(51, 11));
    assert_eq!((c.pages, c.reclaimed), (0, 2));
    assert!(logged().is_empty());
    assert_eq!(state(at / PAGE), State::Owned(owner(51, 11)));
    assert_eq!(read(at), pattern(11, at));
    assert_eq!(logged()[0], ("wait", 11));
}

/// A release waits for the claiming flight before it fetches, and tells
/// the consumers after it wrote.
#[test]
fn a_release_waits_for_the_claiming_flight_before_fetching() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(52, 12));
    release(at, PAGE, Release::OurCopy);
    assert_eq!(logged(), [("wait", 12), ("fetch", at), ("written", at)]);
}

/// A claim of a page being released goes eager once; the release ends
/// with the page CPU-current; the next claim takes it.
#[test]
fn a_claim_during_a_release_goes_eager_once() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(53, 13));
    HOLD_FETCH.store(true, Ordering::SeqCst);
    let releaser = std::thread::spawn(move || release(at, PAGE, Release::OurCopy));
    while !IN_FETCH.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    assert!(matches!(state(at / PAGE), State::Releasing(_)));
    let c = claim(at, PAGE, owner(53, 14));
    assert_eq!(
        (c.pages, c.reclaimed, c.eager.clone()),
        (0, 0, vec![(at, at + PAGE)])
    );
    HOLD_FETCH.store(false, Ordering::SeqCst);
    assert_eq!(releaser.join().unwrap().pages, 1);
    assert_eq!(state(at / PAGE), State::Cpu);
    assert_eq!(claim(at, PAGE, owner(53, 15)).pages, 1);
}

/// A page the title keeps touching goes back to eager copy-back.
#[test]
fn a_page_the_title_keeps_touching_is_demoted() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    for k in 0..DEMOTE as u64 {
        assert_eq!(claim(at, PAGE, owner(54, 20 + k)).pages, 1);
        read(at);
    }
    assert!(demoted(at / PAGE));
    let c = claim(at, PAGE, owner(54, 30));
    assert_eq!((c.pages, c.eager), (0, vec![(at, at + PAGE)]));
}

/// A page our own copies keep reading is demoted too: it would be released
/// and claimed again at every submission.
#[test]
fn a_page_our_copies_keep_reading_is_demoted() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    for k in 0..DEMOTE as u64 {
        assert_eq!(claim(at, PAGE, owner(57, 40 + k)).pages, 1);
        before_our_read(at + 8, 16);
    }
    assert!(demoted(at / PAGE));
    let c = claim(at, PAGE, owner(57, 50));
    assert_eq!((c.pages, c.eager), (0, vec![(at, at + PAGE)]));
}

/// A send from the owner's CPU side leaves out owned pages: the card holds
/// newer bytes there.
#[test]
fn sends_leave_out_owned_pages() {
    let rig = Rig::new(4);
    let at = rig.page(0);
    claim(at + PAGE, 2 * PAGE, owner(55, 1));
    assert_eq!(
        owned_runs(at + 100, 4 * PAGE - 200),
        [(at + PAGE, at + 3 * PAGE)]
    );
    assert_eq!(
        owned_runs(at + PAGE + 5, 10),
        [(at + PAGE + 5, at + PAGE + 15)]
    );
    assert!(owned_runs(at, PAGE).is_empty());
}

/// A range whose arming is refused (an alias that refuses no-access, too
/// many views) is not claimed: it comes back the eager way.
#[test]
fn a_range_whose_arming_is_refused_stays_eager() {
    let rig = Rig::new(2);
    let at = rig.page(0);
    REFUSE.store(true, Ordering::SeqCst);
    let c = claim(at, 2 * PAGE, owner(56, 1));
    assert_eq!((c.pages, c.eager), (0, vec![(at, at + 2 * PAGE)]));
    assert!(!owned_in(at, 2 * PAGE));
    write(at, 1);
    assert_eq!(read(at), 1);
}

/// A page another copy owns is not taken over by a claim: that flight's
/// writes come back eagerly, and the owner keeps it.
#[test]
fn a_claim_of_another_copys_page_goes_eager() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(57, 1));
    let c = claim(at, PAGE, owner(58, 2));
    assert_eq!((c.pages, c.eager), (0, vec![(at, at + PAGE)]));
    assert_eq!(state(at / PAGE), State::Owned(owner(57, 1)));
}

/// A held copy (#2810) over an owned page releases it as our own copy does;
/// the frame line reports the releases by why and starts over.
#[test]
fn releases_are_counted_by_why() {
    let rig = Rig::new(1);
    let at = rig.page(0);
    claim(at, PAGE, owner(59, 1));
    let before = COUNTS.releases[Release::HeldCopy as usize].load(Ordering::Relaxed);
    assert_eq!(release(at, PAGE, Release::HeldCopy).pages, 1);
    assert_eq!(
        COUNTS.releases[Release::HeldCopy as usize].load(Ordering::Relaxed),
        before + 1
    );
    line(1.0);
    assert_eq!(
        COUNTS.releases[Release::HeldCopy as usize].load(Ordering::Relaxed),
        0
    );
}

/// `VICTORY_CLAIM_QUICK` (`reclaim_owned`): a range its copy owns whole
/// moves to the new submission in one pass, as `claim` would move it (a
/// release then waits for the new submission); a range with a page not
/// its own is left alone (`None`) and claimed as before.
#[test]
fn a_range_owned_whole_is_claimed_again_in_one_pass() {
    let rig = Rig::new(3);
    let at = rig.page(0);
    // A lazy kind, as the title's write-combined placeholder reservations
    // are (the quick way is only for a range inside one).
    crate::watch::title_memory_reserved(at, 3 * PAGE, 0x404, 0x2040_2000);
    // Not owned yet: the quick way declines.
    assert_eq!(reclaim_owned(at, 3 * PAGE, owner(45, 1)), None);
    assert_eq!(claim(at, 3 * PAGE, owner(45, 1)).pages, 3);
    let c = reclaim_owned(at, 3 * PAGE, owner(45, 2)).expect("owned whole");
    assert_eq!((c.pages, c.reclaimed, c.eager.len()), (0, 3, 0));
    assert_eq!(state(at / PAGE + 2), State::Owned(owner(45, 2)));
    // Another copy's range: declined, nothing moved.
    assert_eq!(reclaim_owned(at, 3 * PAGE, owner(46, 3)), None);
    assert_eq!(state(at / PAGE), State::Owned(owner(45, 2)));
    // A title read releases after the claiming submission, the new one.
    logged();
    assert_eq!(read(at + 5), pattern(2, at + 5));
    assert_eq!(logged()[0], ("wait", 2));
    // One page gone back to the CPU: the range is declined.
    assert_eq!(reclaim_owned(at, 3 * PAGE, owner(45, 4)), None);
    // Not a lazy kind any more (reserved again, not write-combined).
    crate::watch::title_memory_reserved(at, 3 * PAGE, 0x4, 0x2040_2000);
}
