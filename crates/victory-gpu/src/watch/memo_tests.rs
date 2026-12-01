//! The refresh memo ([`Memo`], `VICTORY_REFRESH_FAST`) against a model of
//! a host copy that refreshes as `Shadow::update_free` does: per-page
//! stamps, stale pages copied, a memo kept and asked first.

use super::*;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc,
};

const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// One test at a time: they share the journal, and an asking one test
/// stands (`ask_once`) is ended by another's (`ask_once` ends the last one
/// first). `our_writes_told_to_the_journal_end_the_memo` failed when the
/// join test ran beside it.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    super::journal_turn()
}

/// A host copy of title memory `[start, start + data.len())`.
struct Copy {
    start: usize,
    data: Vec<u8>,
    copied: Vec<u64>,
    memo: Option<Memo>,
    /// Refreshes the memo answered.
    skipped: usize,
}

impl Copy {
    fn new(start: usize, len: usize) -> Copy {
        Copy {
            start,
            data: vec![0; len],
            copied: vec![0; len.div_ceil(PAGE)],
            memo: None,
            skipped: 0,
        }
    }

    /// `Shadow::update_free` of `[from, to)` (addresses).
    fn refresh(&mut self, from: usize, to: usize, guarded: bool) {
        assert!(fast());
        if let Some(m) = self.memo
            && m.from <= from
            && to <= m.to
        {
            if m.holds(from, to) {
                self.skipped += 1;
                return;
            }
            self.memo = None;
        }
        let (now, written, memo) = writes_memo(from, to, guarded).expect("watched or a view");
        let base = self.start / PAGE;
        for page in from / PAGE..to.div_ceil(PAGE) {
            let write = written.iter().find(|w| w.0 == page).map_or(0, |w| w.1);
            let at = &mut self.copied[page - base];
            if *at == 0 || write > *at {
                let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                let off = a - self.start;
                assert!(crate::host::read_into(
                    a as *const u8,
                    &mut self.data[off..off + b - a]
                ));
                if a == page * PAGE && b == (page + 1) * PAGE {
                    *at = now;
                }
            }
        }
        if let Some(m) = memo {
            self.memo = Some(m);
        }
    }

    fn equals_title(&self) -> bool {
        let mut title = vec![0u8; self.data.len()];
        assert!(crate::host::read_into(self.start as *const u8, &mut title));
        title == self.data
    }
}

/// A write-watched reservation of `pages` committed pages, kept for good
/// (the journal keeps its pages).
fn watched(pages: usize) -> usize {
    // SAFETY: a fresh allocation of ours.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(p, 0);
    // A page's first touch (even a read) marks it written: touched here,
    // and the kernel's bits cleared, as the title's pools are long since.
    for k in 0..pages * PAGE / 4096 {
        poke(p + k * 4096, 0);
    }
    let _ = writes(p, p + pages * PAGE, false);
    p
}

/// A pagefile section's view of `blocks` blocks: view memory.
fn view(blocks: usize) -> usize {
    // SAFETY: a fresh section; the view keeps it alive (kept for good).
    let at = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (blocks * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let v = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, blocks * BLOCK);
        windows_sys::Win32::Foundation::CloseHandle(section);
        v.Value as usize
    };
    assert_ne!(at, 0);
    at
}

fn poke(at: usize, v: u8) {
    // SAFETY: title memory of the test (faults open guards).
    unsafe { (at as *mut u8).write_volatile(v) };
}

/// Write-watched memory: while the submission's asking stands, the memo
/// answers as the journal would (a title write after the asking is found
/// by the next asking, with or without the memo); the next asking finds
/// the write and the refresh takes it; a range beside the written page
/// stays answered; with no asking standing, the kernel is asked again.
#[test]
fn serial_write_watched_memory_is_taken_again_when_the_asking_finds_a_write() {
    let _one = one_at_a_time();
    let p = watched(4);
    let end = p + 4 * PAGE;
    let mut c = Copy::new(p, 4 * PAGE);
    ask_once(&[(p, end)]);
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 0);
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 1, "nothing written: the memo answers");
    poke(p + 2 * PAGE + 9, 0x42);
    // Same asking: the journal does not know yet, nor does the memo.
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 2);
    // The next submission's asking finds it.
    ask_once(&[(p, end)]);
    let m = c.memo.unwrap();
    assert!(m.holds(p, p + 2 * PAGE), "pages beside it are current");
    assert!(!m.holds(p + 2 * PAGE, p + 3 * PAGE));
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 2);
    assert!(c.equals_title());
    // No asking standing: the memo of write-watched memory says nothing.
    ask_once_end();
    assert!(!c.memo.unwrap().holds(p, end));
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 2);
    assert!(c.equals_title());
}

/// Our own writes into title memory told to the journal (`wrote`, the
/// title's buffer copies at submission) end the memo where they land.
#[test]
fn serial_our_writes_told_to_the_journal_end_the_memo() {
    let _one = one_at_a_time();
    let p = watched(2);
    let end = p + 2 * PAGE;
    let mut c = Copy::new(p, 2 * PAGE);
    ask_once(&[(p, end)]);
    c.refresh(p, end, false);
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 1);
    // A title buffer copy at submission, through the kernel's copy.
    let bytes = [7u8; 100];
    crate::host::copy_mapped((p + PAGE + 50) as *mut u8, bytes.as_ptr(), 100, true);
    wrote(p + PAGE + 50, 100);
    assert!(!c.memo.unwrap().holds(p, end));
    assert!(c.memo.unwrap().holds(p, p + PAGE));
    c.refresh(p, end, false);
    assert_eq!(c.skipped, 1);
    assert!(c.equals_title());
    ask_once_end();
}

/// View memory: the first look guards it, the memo answers while the
/// guards stay shut, a title write opens a block (the fault) and the
/// refresh takes it, other blocks stay answered; a remapping ends the memo
/// over its blocks. Range edges inside blocks are kept to.
#[test]
fn serial_view_memory_is_taken_again_after_a_fault_or_a_remapping() {
    let _one = one_at_a_time();
    let v = view(4);
    let (from, to) = (v + 100, v + 4 * BLOCK - 100);
    let mut c = Copy::new(v, 4 * BLOCK);
    c.refresh(from, to, true);
    c.refresh(from, to, true);
    assert_eq!(c.skipped, 1);
    poke(v + 2 * BLOCK + 3, 0x11);
    let m = c.memo.unwrap();
    assert!(!m.holds(from, to));
    assert!(m.holds(from, v + 2 * BLOCK), "blocks 0-1 are current");
    assert!(m.holds(v + 3 * BLOCK, to));
    c.refresh(from, to, true);
    assert_eq!(c.skipped, 1);
    assert_eq!(c.data[2 * BLOCK + 3], 0x11);
    c.refresh(from, to, true);
    assert_eq!(c.skipped, 2);
    // A write at the very edge of the range, in its last block.
    poke(to - 1, 0x22);
    c.refresh(from, to, true);
    assert_eq!(c.skipped, 2);
    assert_eq!(c.data[to - 1 - v], 0x22);
    // The runtime remaps block 1.
    title_memory_remapped(v + BLOCK, BLOCK);
    assert!(!c.memo.unwrap().holds(v + BLOCK, v + BLOCK + 1));
    assert!(c.memo.unwrap().holds(v + 3 * BLOCK, to));
    c.refresh(from, to, true);
    assert_eq!(c.skipped, 2);
    let mut title = vec![0u8; to - from];
    assert!(crate::host::read_into(from as *const u8, &mut title));
    assert_eq!(&c.data[100..4 * BLOCK - 100], &title[..]);
    title_memory_remapped(v, 4 * BLOCK);
    // SAFETY: our view, which no other test uses.
    unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as *mut _ }) };
}

/// Memory with nothing mapped (blocks noted absent) is looked at again at
/// every refresh: no memo vouches for it.
#[test]
fn serial_unmapped_view_memory_gets_no_memo() {
    let _one = one_at_a_time();
    // SAFETY: a fresh reservation, nothing committed (kept for good).
    let r =
        unsafe { VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(r, 0);
    let (_, _, memo) = writes_memo(r, r + 2 * BLOCK, true).expect("taken for a view");
    assert_eq!(memo, None);
    let (_, _, memo) = writes_memo(r, r + 2 * BLOCK, true).expect("known absent");
    assert_eq!(memo, None);
}

/// A title thread writes while the copy refreshes over and over (askings
/// per "submission" for write-watched memory, guard faults for view
/// memory). Once it stops, one more asking and refresh make the copy equal
/// to title memory: no write is lost to the memo.
#[test]
fn serial_no_title_write_is_lost_while_refreshes_race_it() {
    let _one = one_at_a_time();
    for viewed in [false, true] {
        let pages = 8;
        let at = if viewed { view(pages) } else { watched(pages) };
        let end = at + pages * PAGE;
        let mut c = Copy::new(at, pages * PAGE);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writer = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut x = 0x9e37_79b9_7f4a_7c15u64;
                let mut n = 0u32;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    poke(at + (x as usize % (pages * PAGE)), x as u8 | 1);
                    n += 1;
                    if n.is_multiple_of(64) {
                        std::thread::yield_now();
                    }
                }
                n
            })
        };
        let started = std::time::Instant::now();
        let mut rounds = 0;
        while started.elapsed() < std::time::Duration::from_millis(300) {
            if !viewed {
                ask_once(&[(at, end)]);
            }
            // Whole and in parts, as a submission's lists ask.
            c.refresh(at, end, viewed);
            c.refresh(at + PAGE / 2, at + 3 * PAGE, viewed);
            c.refresh(at + 5 * PAGE, end - 1, viewed);
            rounds += 1;
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let writes = writer.join().unwrap();
        if !viewed {
            ask_once(&[(at, end)]);
        }
        c.refresh(at, end, viewed);
        assert!(
            c.equals_title(),
            "viewed {viewed}: {rounds} rounds, {writes} writes"
        );
        // Quiet now: the memo answers.
        let skipped = c.skipped;
        c.refresh(at, end, viewed);
        assert_eq!(c.skipped, skipped + 1);
        ask_once_end();
        if viewed {
            title_memory_remapped(at, pages * PAGE);
        }
    }
}

/// Guarded view memory is not asked of the kernel's write watch: the
/// answer is the same as when it was.
#[test]
fn serial_guarded_views_skip_the_kernel_asking() {
    let _one = one_at_a_time();
    let v = view(2);
    let (_, first, _) = writes_memo(v, v + 2 * BLOCK, true).unwrap();
    assert!(known_view(v));
    poke(v + BLOCK + 1, 3);
    let (now, written, memo) = writes_memo(v, v + 2 * BLOCK, true).unwrap();
    assert_eq!(first.len(), 2);
    assert!(written.contains(&(v / PAGE + 1, now)));
    assert!(written.iter().any(|w| w.0 == v / PAGE && w.1 < now));
    assert!(memo.is_some());
    title_memory_remapped(v, 2 * BLOCK);
}

/// [`known_views`] (`VICTORY_VIEWS_ONCE`) answers as [`known_view`] does,
/// range by range: a guarded view and plain watched memory.
#[test]
fn serial_known_views_answer_as_known_view() {
    let _one = one_at_a_time();
    let v = view(2);
    let _ = writes_memo(v, v + 2 * BLOCK, true).unwrap();
    let plain = watched(2);
    let ranges = [
        (v, v + BLOCK),
        (plain, plain + PAGE),
        (v + BLOCK, v + 2 * BLOCK),
        (plain + PAGE, plain + 2 * PAGE),
    ];
    let one_by_one: Vec<bool> = ranges.iter().map(|&(s, _)| known_view(s)).collect();
    assert_eq!(known_views(&ranges), one_by_one);
    assert!(one_by_one[0] && !one_by_one[1]);
    title_memory_remapped(v, 2 * BLOCK);
}

impl Copy {
    /// R1 slice 2's refresh (`Shadow::r1_update`): only the runs marked
    /// written (`crate::r1dirty`) are asked and their stale pages taken;
    /// blocks the asking left open and edge pages are marked again.
    /// Returns the runs asked.
    fn r1_refresh(&mut self, from: usize, to: usize) -> usize {
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let runs = crate::r1dirty::take(first, last);
        let base = self.start / PAGE;
        for &(a, b) in &runs {
            let (ra, rb) = ((a * PAGE).max(from), (b * PAGE).min(to));
            let (now, written, _) = writes_memo(ra, rb, true).expect("watched or a view");
            for page in a..b {
                let write = written.iter().find(|w| w.0 == page).map_or(0, |w| w.1);
                let at = &mut self.copied[page - base];
                if *at == 0 || write > *at {
                    let (x, y) = ((page * PAGE).max(ra), ((page + 1) * PAGE).min(rb));
                    let off = x - self.start;
                    assert!(crate::host::read_into(
                        x as *const u8,
                        &mut self.data[off..off + y - x]
                    ));
                    if x == page * PAGE && y == (page + 1) * PAGE {
                        *at = now;
                    }
                }
            }
            for page in a..b {
                if block_open(page) == Some(true) {
                    crate::r1dirty::mark(page);
                }
            }
        }
        if first * PAGE < from {
            crate::r1dirty::mark(first);
        }
        if last * PAGE > to {
            crate::r1dirty::mark(last - 1);
        }
        runs.len()
    }
}

/// R1 slice 2 over guarded view memory: a copy entering R1 is marked whole
/// and takes everything once; with nothing written nothing is asked; a
/// title write opens a block (the fault marks it), the drain takes it and
/// guards it again, so a write landing between drains faults and is taken
/// too; new bytes under the address with no write through it (another
/// view of the same pages, as the title's page-mapping copies make) are
/// taken once the runtime's remap notice marks them. Range edges inside a
/// block are looked at again.
#[test]
fn serial_r1_drain_takes_guarded_writes_and_remaps() {
    let _one = one_at_a_time();
    let (v, section) = views(4);
    let end = v + 4 * BLOCK;
    let (from, to) = (v + 100, end - 100);
    let mut c = Copy::new(v, 4 * BLOCK);
    crate::r1dirty::mark_range(v / PAGE, end / PAGE);
    assert!(c.r1_refresh(from, to) > 0);
    // Edge pages only partly taken: looked at again, nothing else.
    let again = c.r1_refresh(from, to);
    assert!(again <= 2, "only the edges again: {again} runs");
    assert!(c.r1_refresh(from, to) <= 2, "at most the edges, each time");
    assert_eq!(&c.data[100..4 * BLOCK - 100], &title(from, to)[..]);
    // A title write: the fault marks it; the drain takes it.
    assert_eq!(
        block_open((v + 2 * BLOCK) / PAGE),
        Some(false),
        "guarded by the first drain"
    );
    poke(v + 2 * BLOCK + 3, 0x11);
    c.r1_refresh(from, to);
    assert_eq!(c.data[2 * BLOCK + 3], 0x11);
    // Guarded again: the next write faults and is taken at the next drain.
    assert_eq!(
        block_open((v + 2 * BLOCK) / PAGE),
        Some(false),
        "guarded again"
    );
    poke(v + 2 * BLOCK + 4, 0x12);
    c.r1_refresh(from, to);
    assert_eq!(c.data[2 * BLOCK + 4], 0x12);
    // New bytes under block 1 with no write through the view (another
    // view of its pages; whether that view's write faults depends on the
    // aliases the guards know), taken once the runtime tells of it.
    // SAFETY: a second view of the same section, ours.
    let alias = unsafe {
        let a = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 4 * BLOCK).Value as usize;
        assert_ne!(a, 0);
        ((a + BLOCK + 7) as *mut u8).write_volatile(0x33);
        a
    };
    title_memory_remapped(v + BLOCK, BLOCK);
    c.r1_refresh(from, to);
    assert_eq!(c.data[BLOCK + 7], 0x33, "taken after the remap notice");
    assert_eq!(&c.data[100..4 * BLOCK - 100], &title(from, to)[..]);
    title_memory_remapped(v, 4 * BLOCK);
    // SAFETY: our views, which no other test uses.
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as *mut _ });
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: alias as *mut _,
        });
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

/// Title memory `[from, to)` now.
fn title(from: usize, to: usize) -> Vec<u8> {
    let mut t = vec![0u8; to - from];
    assert!(crate::host::read_into(from as *const u8, &mut t));
    t
}

/// A view of a pagefile section of `blocks` blocks under 2^37 (view memory
/// as the title's), and the section, for a second view made later (one
/// that writes the same pages without touching the first's guards).
fn views(blocks: usize) -> (usize, windows_sys::Win32::Foundation::HANDLE) {
    // SAFETY: a fresh section; the views keep it alive.
    unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (blocks * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        // The first under 2^37, where the table and its marks are.
        let v = (0..64usize)
            .map(|k| (1usize << 34) + (9 << 30) + k * (1 << 30))
            .map(|at| {
                windows_sys::Win32::System::Memory::MapViewOfFileEx(
                    section,
                    FILE_MAP_WRITE,
                    0,
                    0,
                    blocks * BLOCK,
                    at as *const _,
                )
                .Value as usize
            })
            .find(|&v| v != 0)
            .unwrap_or(0);
        assert_ne!(v, 0);
        (v, section)
    }
}

/// A write-watched allocation of `pages` committed pages under 2^37 (where
/// R1's marks are kept), touched and its bits cleared as [`watched`].
fn watched_low(pages: usize) -> usize {
    for step in 24usize..120 {
        // SAFETY: a fresh allocation of ours at a free address, if any.
        let p = unsafe {
            VirtualAlloc(
                (step << 30) as *const core::ffi::c_void,
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        if p != 0 {
            for k in 0..pages * PAGE / 4096 {
                poke(p + k * 4096, 0);
            }
            let _ = writes(p, p + pages * PAGE, false);
            return p;
        }
    }
    panic!("no free span under 2^37");
}

/// R1 slice 2's join ([`ahead_join`], run 684's fallback): write-watched
/// memory no asking covers joins the asking that stands. Its written pages
/// are noted (and marked for R1) at once, the journal answers it while the
/// asking stands, and with no asking standing it is left to the old way.
#[test]
fn serial_write_watched_ranges_join_the_standing_asking() {
    let _one = one_at_a_time();
    let p = watched_low(2);
    let q = watched_low(2);
    let qend = q + 2 * PAGE;
    let written_page = (q + PAGE) / PAGE;
    ask_once_end();
    assert_eq!(ahead_join(q, qend), 1, "no asking stands");
    ask_once(&[(p, p + 2 * PAGE)]);
    assert!(!ahead_covers(q, qend));
    let _ = crate::r1dirty::take(q / PAGE, qend / PAGE);
    poke(q + PAGE + 3, 9);
    assert_eq!(ahead_join(q, qend), 0);
    assert!(ahead_covers(q, qend));
    let runs = crate::r1dirty::take(q / PAGE, qend / PAGE);
    assert!(
        runs.iter()
            .any(|&(a, b)| a <= written_page && written_page < b),
        "the write was marked: {runs:?}"
    );
    let (_, written) = asked(q, qend).expect("the journal answers it");
    assert!(written.iter().any(|w| w.0 == written_page));
    assert_eq!(ahead_join(q, qend), 0, "covered: nothing asked again");
    ask_once_end();
    assert!(
        !ahead_covers(q, qend),
        "the joined range ends with the asking"
    );
}
