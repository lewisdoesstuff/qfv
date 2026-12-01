//! Write-watch askings that cannot succeed, and how cold the ones that do
//! walk.
//!
//! [`skip_on`]: the kernel's write watch only answers for memory reserved
//! with `MEM_WRITE_WATCH`. A view of a section (`MEM_MAPPED`) never is, so an
//! asking there fails, about 3 us whatever the range (on this PC, 11-27),
//! before the guards answer. Run 528 had 298 such askings a frame: view
//! blocks the title wrote are open (not guarded), so nothing says they are
//! view memory and every refresh of a copy there asked the kernel first.
//! Once one failed, the view it lies in is remembered here and not asked
//! about again until the runtime maps, unmaps or reserves memory over it.
//! Private memory is never remembered: it may be write-watched or not.
//!
//! [`cold_note`] (diagnostics): every asking that succeeded walks its range,
//! whether written or not (0.86 us a MiB). Per 2 MiB chunk of such memory,
//! how many askings in a row found nothing written there; the frame line
//! gives the MiB walked by that streak, which says how much of the walk a
//! guard on cold chunks could take away.

use std::collections::BTreeMap;
use std::sync::RwLock;

/// Views (`[start, end)`, by start) the write watch refused.
#[derive(Default)]
pub(super) struct NotWatched {
    views: BTreeMap<usize, usize>,
}

/// The most views kept: past it the set starts again (a stale-free bound,
/// not a cache policy: the title has far fewer views than this).
const MOST: usize = 4096;

impl NotWatched {
    pub(super) const fn new() -> Self {
        NotWatched {
            views: BTreeMap::new(),
        }
    }

    /// Whether `at` lies in a view remembered.
    pub(super) fn covers(&self, at: usize) -> bool {
        self.views
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &end)| at < end)
    }

    /// `[start, end)` is a view the write watch cannot answer for.
    pub(super) fn add(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        if self.views.len() >= MOST {
            self.views.clear();
        }
        self.forget(start, end - start);
        self.views.insert(start, end);
    }

    /// The runtime changed what `[at, at + len)` is: views there are
    /// forgotten (what is there now is asked about again).
    pub(super) fn forget(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len.max(1));
        let gone: Vec<usize> = self
            .views
            .range(..end)
            .filter(|(_, e)| **e > at)
            .map(|(&s, _)| s)
            .collect();
        for s in gone {
            self.views.remove(&s);
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.views.len()
    }
}

static VIEWS: RwLock<NotWatched> = RwLock::new(NotWatched::new());

/// Whether askings in views the write watch refused are skipped
/// (on by default since bundle2, `VICTORY_WATCH_SKIP_VIEWS=0` turns it off; in-run A/B).
pub(super) fn skip_on() -> bool {
    crate::toggled!("VICTORY_WATCH_SKIP_VIEWS", on)
}

/// Since the last frame line: askings skipped, and views remembered.
static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`skip_on`]: whether an asking at `at` would fail for certain.
/// Remembered whether the switch is on or not (the in-run A/B flips it),
/// skipped only while it is on.
pub(super) fn skip(at: usize) -> bool {
    if !skip_on() {
        return false;
    }
    let known = VIEWS.read().unwrap_or_else(|e| e.into_inner()).covers(at);
    if known {
        COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    known
}

/// An asking at `at` failed: if Windows says it is a view of a section,
/// the view (from its allocation's start to the end of this region) is
/// remembered.
pub(super) fn failed(at: usize) {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    crate::vram_home::asked(at, crate::vram_home::Ask::Query);
    // SAFETY: a valid out pointer of the right size.
    let answered = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } != 0;
    if !answered || info.Type != MEM_MAPPED || info.AllocationBase.is_null() {
        return;
    }
    let start = info.AllocationBase as usize;
    let end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    VIEWS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .add(start, end);
    COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The runtime mapped, unmapped or reserved `[at, at + len)`.
pub(super) fn changed(at: usize, len: usize) {
    VIEWS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .forget(at, len);
}

/// 2 MiB chunks.
const CHUNK_SHIFT: u32 = 21;

/// Streak buckets: askings in a row that found the chunk unwritten.
const BUCKETS: [u32; 5] = [0, 1, 4, 16, 64];

/// The bucket of a streak: 0, 1-3, 4-15, 16-63, 64 and more.
pub(super) fn bucket(streak: u32) -> usize {
    BUCKETS.iter().rposition(|&b| streak >= b).unwrap_or(0)
}

/// Per chunk, askings in a row that found nothing written (diagnostics).
#[cfg(feature = "diagnostics")]
static STREAKS: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> =
    std::sync::Mutex::new(None);

/// Since the last frame line: bytes walked per streak bucket.
#[cfg(feature = "diagnostics")]
static WALKED: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Diagnostics: of the bytes walked in chunks cold for 64 askings or more,
/// per frame: in lazy copy-back's classes C/D; otherwise a whole 2 MiB
/// chunk inside the walked range; a part of a chunk, in whole 64 KiB blocks;
/// the rest of such parts; and (of all but lazy) write-combined memory.
#[cfg(feature = "diagnostics")]
static SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Diagnostics: per chunk, whether Windows said it is write-combined (asked
/// once).
#[cfg(feature = "diagnostics")]
static WC: std::sync::Mutex<Option<std::collections::HashMap<usize, bool>>> =
    std::sync::Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn write_combined(chunk: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE, VirtualQuery,
    };
    let mut guard = WC.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    if map.len() > 1 << 16 {
        map.clear();
    }
    *map.entry(chunk).or_insert_with(|| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        crate::vram_home::asked(chunk << CHUNK_SHIFT, crate::vram_home::Ask::Query);
        // SAFETY: a valid out pointer of the right size.
        let answered = unsafe {
            VirtualQuery(
                (chunk << CHUNK_SHIFT) as *const _,
                &mut info,
                size_of_val(&info),
            )
        } != 0;
        answered && info.Protect & PAGE_WRITECOMBINE != 0
    })
}

/// A successful asking walked `[start, end)` and found the pages at
/// `found` (addresses) written (diagnostics): each chunk's streak, and the
/// bytes walked by streak.
#[cfg(feature = "diagnostics")]
pub(super) fn cold_note(start: usize, end: usize, found: &[usize]) {
    if start >= end {
        return;
    }
    let mut written: Vec<usize> = found.iter().map(|&a| a >> CHUNK_SHIFT).collect();
    written.sort_unstable();
    written.dedup();
    let mut guard = STREAKS.lock().unwrap_or_else(|e| e.into_inner());
    let streaks = guard.get_or_insert_with(std::collections::HashMap::new);
    if streaks.len() > 1 << 20 {
        streaks.clear();
    }
    for chunk in start >> CHUNK_SHIFT..=(end - 1) >> CHUNK_SHIFT {
        let (a, b) = (
            start.max(chunk << CHUNK_SHIFT),
            end.min((chunk + 1) << CHUNK_SHIFT),
        );
        let streak = streaks.entry(chunk).or_insert(0);
        // Bucketed by the streak before this asking: how long it had been
        // cold when walked again.
        WALKED[bucket(*streak)].fetch_add((b - a) as u64, std::sync::atomic::Ordering::Relaxed);
        if bucket(*streak) == BUCKETS.len() - 1 {
            use std::sync::atomic::Ordering::Relaxed;
            let base = chunk << CHUNK_SHIFT;
            let bytes = (b - a) as u64;
            if super::lazy_region(base, 1 << CHUNK_SHIFT) {
                SPLIT[0].fetch_add(bytes, Relaxed);
            } else {
                if a == base && b == base + (1 << CHUNK_SHIFT) {
                    SPLIT[1].fetch_add(bytes, Relaxed);
                } else {
                    const BLOCK: usize = 64 << 10;
                    let (ba, bb) = (a.div_ceil(BLOCK) * BLOCK, b / BLOCK * BLOCK);
                    let whole = bb.saturating_sub(ba) as u64;
                    SPLIT[2].fetch_add(whole, Relaxed);
                    SPLIT[3].fetch_add(bytes - whole, Relaxed);
                }
                if write_combined(chunk) {
                    SPLIT[4].fetch_add(bytes, Relaxed);
                }
            }
        }
        if written.binary_search(&chunk).is_ok() {
            *streak = 0;
        } else {
            *streak = streak.saturating_add(1);
        }
    }
}

/// The frame line.
pub(super) fn line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if frames <= 0.0 {
        return;
    }
    let [skipped, views] = [0, 1].map(|i| COUNTS[i].swap(0, Relaxed) as f64);
    tracing::info!(
        "write-watch askings skipped as views it cannot answer for, per frame (VICTORY_WATCH_SKIP_VIEWS={}): {:.1}; views remembered {:.2}",
        u8::from(skip_on()),
        skipped / frames,
        views / frames
    );
    #[cfg(feature = "diagnostics")]
    {
        let mb = WALKED
            .each_ref()
            .map(|w| w.swap(0, Relaxed) as f64 / (1 << 20) as f64 / frames);
        tracing::info!(
            "write-watch walk per frame by how many askings in a row found its 2 MiB chunk unwritten: \
             0 {:.0} MB, 1-3 {:.0} MB, 4-15 {:.0} MB, 16-63 {:.0} MB, 64+ {:.0} MB",
            mb[0],
            mb[1],
            mb[2],
            mb[3],
            mb[4]
        );
        let split = SPLIT
            .each_ref()
            .map(|w| w.swap(0, Relaxed) as f64 / (1 << 20) as f64 / frames);
        tracing::info!(
            "  of the 64+ walk per frame: {:.0} MB in lazy copy-back's classes (C/D); else {:.0} MB whole 2 MiB chunks inside the range, \
             {:.0} MB parts of chunks in whole 64 KiB blocks, {:.0} MB the rest; write-combined (not lazy) {:.0} MB",
            split[0],
            split[1],
            split[2],
            split[3],
            split[4]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{NotWatched, bucket};

    /// A view is covered from its start to its end; forgotten when the
    /// runtime changes any part of it; one remembered again replaces it.
    #[test]
    fn serial_views_the_watch_refused_are_remembered_until_the_runtime_changes_them() {
        let mut n = NotWatched::new();
        assert!(!n.covers(0x1000_0000));
        n.add(0x1000_0000, 0x1260_0000);
        assert!(n.covers(0x1000_0000));
        assert!(n.covers(0x125f_ffff));
        assert!(!n.covers(0x1260_0000), "end is open");
        assert!(!n.covers(0x0fff_ffff));
        n.add(0x2000_0000, 0x2001_0000);
        assert_eq!(n.len(), 2);
        // A remap of one page in the middle of the first view.
        n.forget(0x1100_0000, 0x1_0000);
        assert!(!n.covers(0x1000_0000));
        assert!(n.covers(0x2000_0000), "the other view stays");
        // A remap just past a view's end leaves it.
        n.forget(0x2001_0000, 0x1_0000);
        assert!(n.covers(0x2000_0000));
        // Remembered again over an overlapping old entry: one entry.
        n.add(0x1ff0_0000, 0x2002_0000);
        assert_eq!(n.len(), 1);
        assert!(n.covers(0x2001_8000));
        n.add(5, 5);
        assert_eq!(n.len(), 1, "an empty view is not kept");
    }

    /// A real view of a section, refused: remembered from its start, and
    /// forgotten when the runtime says it changed. Private memory is not
    /// remembered.
    #[test]
    fn serial_a_refused_section_view_is_remembered_and_private_memory_is_not() {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
        };
        let len = 4 << 20;
        // SAFETY: an anonymous section of `len` bytes, mapped whole.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len);
            assert!(!view.Value.is_null());
            (section, view.Value as usize)
        };
        super::failed(view + 0x1_0000);
        let read = || super::VIEWS.read().unwrap().covers(view + 0x2_0000);
        assert!(read(), "a view is remembered");
        assert!(super::VIEWS.read().unwrap().covers(view), "from its start");
        super::changed(view + 0x3_0000, 0x1_0000);
        assert!(!read(), "forgotten when the runtime changes it");
        // SAFETY: committed private memory of ours, let go below.
        let private = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        super::failed(private);
        assert!(
            !super::VIEWS.read().unwrap().covers(private),
            "private memory is not remembered"
        );
        // SAFETY: what was made above.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            );
            windows_sys::Win32::Foundation::CloseHandle(section);
            VirtualFree(private as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn serial_streaks_fall_in_their_buckets() {
        let got: Vec<usize> = [0, 1, 3, 4, 15, 16, 63, 64, 1000]
            .iter()
            .map(|&s| bucket(s))
            .collect();
        assert_eq!(got, vec![0, 1, 1, 2, 2, 3, 3, 4, 4]);
    }
}
