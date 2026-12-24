use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, MutexGuard, mpsc};
use std::time::Duration;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Tests that ask take turns: memory one of them freed may be another's
/// next, and the journal keeps what was found there.
fn journal_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Committed memory the kernel watches, freed when dropped.
struct Watched(usize);

impl Watched {
    fn new(pages: usize) -> Watched {
        // SAFETY: a fresh allocation, freed when this is dropped.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        Watched(p)
    }

    /// Writes a byte of page `page`.
    fn write(&self, page: usize) {
        // SAFETY: a committed page of ours.
        unsafe { ((self.0 + page * PAGE + 8) as *mut u8).write_volatile(1) };
    }

    /// Pages `[a, b)` as a range of addresses.
    fn pages(&self, a: usize, b: usize) -> (usize, usize) {
        (self.0 + a * PAGE, self.0 + b * PAGE)
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        // SAFETY: our allocation.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

#[test]
fn serial_written_pages_are_reported_to_every_asker() {
    let _turn = journal_turn();
    let memory = Watched::new(4);
    let (start, end) = memory.pages(0, 4);
    // Memory another test freed here may have left pages in the journal (it
    // keeps them; saying a page was written when it was not only costs a
    // copy): what it says now is set aside.
    let (_, before) = writes(start, end).expect("watched");
    let new = |v: Vec<(usize, u64)>| -> Vec<(usize, u64)> {
        v.into_iter().filter(|w| !before.contains(w)).collect()
    };
    memory.write(1);
    let (now, after) = writes(start, end).expect("watched");
    assert_eq!(new(after), [(start / PAGE + 1, now)]);
    // Another asker after the kernel's bit was cleared still sees it.
    let (later, again) = writes(start + PAGE, start + 2 * PAGE).expect("watched");
    assert!(later > now);
    assert_eq!(new(again), [(start / PAGE + 1, now)]);
}

/// Two trackers of overlapping ranges (two descriptor heaps that share
/// pages): each takes every write once, whichever asked the kernel first.
#[test]
fn serial_each_tracker_takes_every_write_once() {
    let _turn = journal_turn();
    let memory = Watched::new(4);
    let (all, inner) = (memory.pages(0, 4), memory.pages(1, 3));
    let a = track(all.0, 4 * PAGE).expect("watched");
    let b = track(inner.0, 2 * PAGE).expect("watched");
    // What an earlier test left in the journal at these addresses.
    a.take(all.0, all.1);
    b.take(all.0, all.1);
    for page in [1, 2, 3] {
        memory.write(page);
    }
    assert_eq!(a.take(all.0, all.1), [memory.pages(1, 4)], "one range");
    assert_eq!(a.take(all.0, all.1), [], "taken");
    // The kernel's bits went with `a`'s asking; the range asked is cut to
    // the tracked one.
    assert_eq!(b.take(all.0, all.1), [memory.pages(1, 3)]);
    assert_eq!(b.take(all.0, all.1), []);
    memory.write(0);
    memory.write(2);
    assert_eq!(
        a.take(all.0, all.1),
        [memory.pages(0, 1), memory.pages(2, 3)]
    );
    assert_eq!(b.take(all.0, all.1), [memory.pages(2, 3)]);
    assert_eq!(a.take(all.1, all.1 + PAGE), [], "outside the range");
}

/// A take of a part of a page leaves the page changed: the rest was not
/// taken.
#[test]
fn serial_a_page_taken_in_part_stays_changed() {
    let _turn = journal_turn();
    let memory = Watched::new(2);
    let (start, end) = memory.pages(0, 2);
    let tracked = track(start, 2 * PAGE).expect("watched");
    tracked.take(start, end);
    memory.write(0);
    let middle = start + PAGE / 2;
    assert_eq!(tracked.take(start, middle), [(start, middle)]);
    assert_eq!(tracked.take(middle, end), [(middle, start + PAGE)]);
    assert_eq!(tracked.take(start, end), [(start, start + PAGE)]);
    assert_eq!(tracked.take(start, end), []);
}

/// The kernel answers for write-watched private memory alone: anything else
/// is not tracked, and memory freed since has nothing to take.
#[test]
fn serial_memory_the_kernel_does_not_watch_is_not_tracked() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        UnmapViewOfFile,
    };
    let _turn = journal_turn();
    let plain = vec![0u8; 2 * PAGE];
    assert!(track(plain.as_ptr() as usize, PAGE).is_none());
    // SAFETY: a pagefile section of ours, mapped read-write.
    let view = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            PAGE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
        windows_sys::Win32::Foundation::CloseHandle(section);
        view.Value as usize
    };
    assert_ne!(view, 0);
    assert!(track(view, PAGE).is_none(), "a view");
    // The asking left the view as it was: the title can write there.
    // SAFETY: our view, unmapped after.
    unsafe {
        (view as *mut u8).write_volatile(1);
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: view as *mut _,
        });
    }
    let memory = Watched::new(1);
    assert!(track(memory.0, 0).is_none(), "nothing");
    assert!(track(memory.0, usize::MAX).is_none(), "past the end");
    let (start, end) = memory.pages(0, 1);
    let tracked = track(start, PAGE).expect("watched");
    memory.write(0);
    drop(memory);
    assert_eq!(tracked.take(start, end), []);
}

/// A write said to be there, and one about to come through the kernel, drop
/// what the card holds for the range, and only that.
#[test]
fn serial_a_write_drops_the_bytes_the_card_holds_there() {
    use victory_vk::produced::{self, Slot};
    const LEN: u64 = PAGE as u64;
    // Title addresses and slab offsets no other test uses.
    const TITLE: usize = 0x5a_0000_0000;
    const SLAB: u64 = 1 << 50;
    {
        let mut held = produced::global();
        held.set_slab(ash::vk::Buffer::null(), 1);
        let seq = held.claim(SLAB, SLAB + 3 * LEN).seq;
        for i in 0..3 {
            let slot = Slot {
                seq,
                offset: SLAB + i * LEN,
                len: LEN,
                ready: 0,
            };
            assert!(held.insert(TITLE as u64 + i * LEN, LEN, slot));
        }
        produced::publish(&held);
    }
    let held = || produced::global().len();
    title_memory_written(TITLE + PAGE, 0);
    title_memory_written(TITLE - PAGE, PAGE);
    assert_eq!(held(), 3, "no byte of it was written");
    title_memory_written(TITLE + PAGE + 8, 4);
    assert_eq!(held(), 2);
    let write = writing(TITLE + 2 * PAGE - 1, 2);
    assert_eq!(held(), 1, "dropped before the kernel writes");
    drop(write);
    title_memory_written(TITLE - 8, 16);
    assert_eq!(held(), 0);
}

/// A change of mapping ends the texture read-backs to land in that memory,
/// and no others.
#[test]
fn a_remap_ends_the_read_backs_to_land_there() {
    const AT: usize = 0x5b_0000_0000;
    let there = crate::texback::ticket(0x5b_0001, AT, AT + 4 * PAGE);
    let after = crate::texback::ticket(0x5b_0002, AT + 4 * PAGE, AT + 5 * PAGE);
    title_memory_remapped(AT + 3 * PAGE, PAGE);
    assert!(!there.valid());
    assert!(after.valid());
}

/// A reservation is recorded for the card with the title's own bits, and
/// what is committed of it later.
#[test]
fn a_reservation_and_its_commits_reach_the_arenas() {
    const AT: usize = 0x5c_0000_0000;
    const PROTECT: u32 = 0x2004;
    let recorded = || crate::vk_arenas::global().reservation(AT);
    title_memory_reserved(AT, 0, PROTECT, MEM_RESERVE);
    assert!(recorded().is_none(), "nothing was reserved");
    title_memory_reserved(AT, 4 * PAGE, PROTECT, MEM_RESERVE);
    let r = recorded().expect("recorded");
    assert_eq!((r.at, r.len), (AT as u64, 4 * PAGE as u64));
    assert_eq!((r.protect, r.kind), (PROTECT, MEM_RESERVE));
    assert!(r.committed.is_empty());
    title_memory_committed(AT + PAGE, 2 * PAGE);
    let r = recorded().expect("recorded");
    let runs: Vec<(u64, u64)> = r.committed.iter().map(|c| (c.start, c.end)).collect();
    assert_eq!(runs, [((AT + PAGE) as u64, (AT + 3 * PAGE) as u64)]);
}

/// The pieces of a `ReadFileScatter`: a page each, the last one short, and
/// none of a segment past the length.
#[test]
fn a_scatter_is_told_as_its_pieces() {
    assert_eq!(
        pieces(&[0x7000, 0x1000, 0x5000, 0x9000], 4096, 2 * 4096 + 100),
        [(0x7000, 4096), (0x1000, 4096), (0x5000, 100), (0x9000, 0)]
    );
    assert_eq!(pieces(&[], 4096, 4096), []);
}

/// Ranges the title passes may reach past the end of the address space (a
/// saturated `fread` length, a release of "everything"): nothing here is to
/// overflow.
#[test]
fn ranges_past_the_address_space_end_do_not_overflow() {
    let top = usize::MAX - 16;
    drop(writing(top, PAGE));
    title_memory_written(top, usize::MAX);
    title_memory_remapped(top, usize::MAX);
}

/// A change of mapping waits for a read in place that is under way, and a
/// read in place waits for a change of mapping.
#[test]
fn serial_reads_in_place_and_remappings_wait_for_each_other() {
    // A reader holds; the change does not begin until it lets go.
    let changed = Arc::new(AtomicBool::new(false));
    let reading = title_memory_reading();
    let (began, wait) = mpsc::channel();
    let change = {
        let changed = changed.clone();
        std::thread::spawn(move || {
            began.send(()).unwrap();
            let _changing = title_memory_remapping();
            changed.store(true, Ordering::SeqCst);
        })
    };
    wait.recv().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !changed.load(Ordering::SeqCst),
        "the mapping changed under a read in place"
    );
    drop(reading);
    change.join().unwrap();
    assert!(changed.load(Ordering::SeqCst));
    // A change holds; the read does not begin until it is done.
    let read = Arc::new(AtomicBool::new(false));
    let changing = title_memory_remapping();
    let (began, wait) = mpsc::channel();
    let reader = {
        let read = read.clone();
        std::thread::spawn(move || {
            began.send(()).unwrap();
            let _reading = title_memory_reading();
            read.store(true, Ordering::SeqCst);
        })
    };
    wait.recv().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !read.load(Ordering::SeqCst),
        "a read in place began during a change of mapping"
    );
    drop(changing);
    reader.join().unwrap();
    assert!(read.load(Ordering::SeqCst));
}
