//! Where DirectStorage workers spend their time, by phase, for the debug
//! summary (`victory_hle::modules::dstorage=debug`): what a busy worker
//! that moves few bytes is doing. A few clock reads per request, always on.
//!
//! Phases are exclusive slices of a worker's time on a request (they add up
//! to its busy time, less what is left as "other"), except the lock waits,
//! which lie inside other phases and are reported as "of which".

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    /// A file read (`seek_read`), or a memory source copied.
    Read,
    /// zlib inflate into a buffer of ours, a title address, page window.
    InflateBuffer,
    InflatePlain,
    InflatePages,
    /// BCPack decode, as above.
    BcpackBuffer,
    BcpackPlain,
    BcpackPages,
    /// A copy of a buffer into the destination (a raw read read beside, or
    /// a buffer into physical pages).
    Copy,
    /// `kernel_will_write` (opens the guarded blocks).
    PlainOpen,
    /// `title_memory_written` and the kernel write's end (`Writing` drop).
    PlainDone,
    /// Looking up the pages (`xmem::runs`, the page-table lock).
    PageTable,
    /// `MapViewOfFile` of our own view, `VirtualAlloc(MEM_COMMIT)` on it,
    /// `UnmapViewOfFile`.
    PageMap,
    PageCommit,
    PageUnmap,
    /// `title_pages_written` (the view's drop).
    PageViewNotify,
    /// `pages_written` (where the pages show; `title_memory_written` there).
    PageNotify,
    /// Sleeping between tries of a physical-page write.
    RetrySleep,
    /// A batch of page writes told at once (`VICTORY_VK_DS_BATCH_NOTIFY`,
    /// `xmem::Written::notify`), on whichever thread flushes it.
    BatchNotify,
    /// Lock waits, inside the phases above: the page-table lock (xmem), the
    /// GPU side's guards and shown-views locks.
    PhysicalLock,
    GuardsLock,
    ShownLock,
    /// Outside the workers, any thread: waits for the GPU side's remapping lock
    /// in a change of mapping (`xmem::physical_for_remapping`), and the page
    /// table held by a write through our view (`xmem::write_alias`, the
    /// copy-back).
    RemapWait,
    AliasHold,
    /// The title's mapping calls and the GPU's page-mapping copies, whole
    /// (bytes: pages mapped or unmapped), any thread; inside them the wait
    /// for the page table, the kernel's mapping work (`VirtualFree`,
    /// `MapViewOfFile3`, commit, `UnmapViewOfFile2`), the GPU side's
    /// notices (`title_memory_remapped`, `title_memory_view`), and what
    /// stays of a view an unmap cut, mapped again (its kernel and notice
    /// time also in those two).
    MapPhysCall,
    ScatterCall,
    AliasCall,
    MapLockWait,
    MapKernel,
    MapNotify,
    MapResplit,
    /// Inside `map_kernel`: each system call (`VirtualFree`,
    /// `MapViewOfFile3`, `VirtualAlloc` commit, `UnmapViewOfFile2`), and
    /// commits left out (`VICTORY_MAP_CUTS=1`, no time).
    MapVirtualFree,
    MapView,
    MapCommit,
    MapUnmapView,
    MapCommitSkipped,
}

pub(crate) const PHASES: usize = 35;

const NAMES: [&str; PHASES] = [
    "read",
    "inflate_buf",
    "inflate_plain",
    "inflate_pages",
    "bcpack_buf",
    "bcpack_plain",
    "bcpack_pages",
    "copy",
    "plain_open",
    "plain_done",
    "page_table",
    "page_map",
    "page_commit",
    "page_unmap",
    "page_view_notify",
    "page_notify",
    "retry_sleep",
    "batch_notify",
    "lock_physical",
    "lock_guards",
    "lock_shown",
    "remap_wait",
    "alias_hold",
    "map_call",
    "scatter_call",
    "alias_call",
    "map_lock_wait",
    "map_kernel",
    "map_notify",
    "map_resplit",
    "map_vfree",
    "map_view",
    "map_commit",
    "map_unmap",
    "commit_skipped",
];

/// Lock waits lie inside other phases.
const FIRST_LOCK: usize = Phase::PhysicalLock as usize;

/// Since the last summary: nanoseconds, calls and bytes by phase.
static NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static BYTES: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
/// The same nanoseconds, and bytes by destination kind (as [`KINDS`]),
/// since the last 10 s info line ([`info_line`]; the debug summary resets
/// the ones above every 5 s).
static NS10: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static KINDS10: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Requests the title enqueued (`enqueue_request`), since the last summary.
pub(crate) static ENQUEUED: AtomicU64 = AtomicU64::new(0);

/// Frames presented at the last summary.
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);

/// The title's pace against the frame's: frames presented since the last
/// summary, and per frame the requests it enqueued, the requests done and
/// their megabytes. Flat per frame while the frame rate varies: the title
/// asks for data at its frame's pace, and only a faster frame moves more.
pub(crate) fn per_frame(done: u64, bytes: u64) -> String {
    let now = victory_gpu::queue::frames_presented();
    let frames = now.saturating_sub(LAST_FRAME.swap(now, Relaxed));
    let enqueued = ENQUEUED.swap(0, Relaxed);
    let f = frames.max(1) as f64;
    format!(
        " frames={frames} enqueued={enqueued} per_frame: enqueued={:.0} done={:.0} mb={:.2} views={}",
        enqueued as f64 / f,
        done as f64 / f,
        bytes as f64 / 1e6 / f,
        VIEWS.load(Relaxed)
    )
}

/// Title views of physical pages mapped now (xmem's view table): each is a
/// region of the address space the kernel's mapping calls go through.
pub(crate) static VIEWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Requests by destination: a title address, one page window, pages
/// through a buffer; and their bytes.
pub(crate) static KINDS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Worker CPU time on requests: user and kernel (`GetThreadTimes`, counted
/// by the scheduler's tick, so right on average over many requests).
static CPU: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Where a decode writes, for its phase: 0 a buffer, 1 a title address,
/// 2 a page window.
#[derive(Clone, Copy)]
pub(crate) enum Dest {
    Buffer = 0,
    Plain = 1,
    Pages = 2,
}

thread_local! {
    static WORKER: Cell<bool> = const { Cell::new(false) };
    static DEST: Cell<u8> = const { Cell::new(0) };
}

/// Marks this thread a DirectStorage worker (lock waits count only there).
pub(crate) fn worker() {
    WORKER.with(|w| w.set(true));
}

pub(crate) fn on_worker() -> bool {
    WORKER.with(Cell::get)
}

pub(crate) fn add(phase: Phase, time: Duration, bytes: usize) {
    let i = phase as usize;
    NS[i].fetch_add(time.as_nanos() as u64, Relaxed);
    NS10[i].fetch_add(time.as_nanos() as u64, Relaxed);
    CALLS[i].fetch_add(1, Relaxed);
    BYTES[i].fetch_add(bytes as u64, Relaxed);
    super::w27b::phase(phase, time);
}

/// Runs `f` as `phase`.
pub(crate) fn timed<R>(phase: Phase, bytes: usize, f: impl FnOnce() -> R) -> R {
    let started = Instant::now();
    let r = f();
    add(phase, started.elapsed(), bytes);
    r
}

/// Runs `f` with decodes counted against `dest`.
pub(crate) fn writing_to<R>(dest: Dest, f: impl FnOnce() -> R) -> R {
    let before = DEST.with(|d| d.replace(dest as u8));
    let r = f();
    DEST.with(|d| d.set(before));
    r
}

/// The inflate or BCPack phase for where this thread writes now.
pub(crate) fn decode_phase(bcpack: bool) -> Phase {
    const INFLATE: [Phase; 3] = [
        Phase::InflateBuffer,
        Phase::InflatePlain,
        Phase::InflatePages,
    ];
    const BCPACK: [Phase; 3] = [Phase::BcpackBuffer, Phase::BcpackPlain, Phase::BcpackPages];
    let d = DEST.with(Cell::get).min(2) as usize;
    if bcpack { BCPACK[d] } else { INFLATE[d] }
}

/// A lock wait on a worker: `waited` since `since`, if it was a wait.
pub(crate) fn lock_wait(phase: Phase, since: Instant) {
    if on_worker() {
        add(phase, since.elapsed(), 0);
    }
}

/// This thread's CPU time so far, user and kernel, in nanoseconds.
pub(crate) fn thread_cpu() -> [u64; 2] {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: the current thread's pseudo handle and four FILETIMEs.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let ns =
        |f: &FILETIME| ((u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)) * 100;
    [ns(user), ns(kernel)]
}

pub(crate) fn add_cpu(before: [u64; 2], after: [u64; 2]) {
    let (user, kernel) = (
        after[0].saturating_sub(before[0]),
        after[1].saturating_sub(before[1]),
    );
    CPU[0].fetch_add(user, Relaxed);
    CPU[1].fetch_add(kernel, Relaxed);
    super::w27b::add(super::w27b::C::CpuUserNs, user);
    super::w27b::add(super::w27b::C::CpuKernelNs, kernel);
}

/// Counts a request by its destination (0 an address, 1 a page window, 2
/// pages through a buffer).
pub(crate) fn kind(k: usize, bytes: usize) {
    KINDS[k].fetch_add(1, Relaxed);
    KINDS[3 + k].fetch_add(bytes as u64, Relaxed);
    KINDS10[k].fetch_add(bytes as u64, Relaxed);
}

/// Plain destinations that lie in a view of physical pages (could be
/// written through a view of our own, `VICTORY_VK_DS_PLAIN_VIEW`): bytes.
pub(crate) fn plain_in_view(bytes: usize) {
    KINDS10[3].fetch_add(bytes as u64, Relaxed);
}

/// The 10 s info line's figures (always on), since the last one: by
/// destination, MB (to a title address, of which in views of physical
/// pages; through one page window; through a buffer); then workers (time
/// over `elapsed`) in zlib, BCPack, the file reads, the GPU side's notices
/// and the copies. Resets its own counts only.
pub(crate) fn info_line(elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64().max(1e-9);
    let ns: Vec<u64> = NS10.iter().map(|n| n.swap(0, Relaxed)).collect();
    let kinds: Vec<u64> = KINDS10.iter().map(|k| k.swap(0, Relaxed)).collect();
    let w =
        |phases: &[Phase]| phases.iter().map(|&p| ns[p as usize]).sum::<u64>() as f64 / 1e9 / secs;
    let mb = |b: u64| b as f64 / 1e6;
    format!(
        "plain_mb={:.0} plain_in_views_mb={:.0} page_mb={:.0} buf_mb={:.0} zlib_workers={:.2} bcpack_workers={:.2} read_workers={:.2} notify_workers={:.2} copy_workers={:.2}",
        mb(kinds[0]),
        mb(kinds[3]),
        mb(kinds[1]),
        mb(kinds[2]),
        w(&[
            Phase::InflateBuffer,
            Phase::InflatePlain,
            Phase::InflatePages
        ]),
        w(&[Phase::BcpackBuffer, Phase::BcpackPlain, Phase::BcpackPages]),
        w(&[Phase::Read]),
        w(&[
            Phase::PlainOpen,
            Phase::PlainDone,
            Phase::PageViewNotify,
            Phase::PageNotify,
            Phase::BatchNotify,
        ]),
        w(&[Phase::Copy]),
    )
}

/// `VICTORY_VK_GPU_BCPACK`, since the last 10 s info line: requests the
/// card's batches took, their destination bytes, batches, nanoseconds the
/// batches took (sent to done, the batcher's wall time), and requests
/// decoded whole on the CPU after a batch (the card refused them or found
/// them corrupt); `VICTORY_VK_GPU_BCPACK_DIRECT`: requests whose card copy
/// was offered to the texture uploads, and offers refused (the slab span
/// was reused first); then why a card-decoded request was not offered
/// ([`OfferSkip`], four), offers made after a batched write notification,
/// and offers kept from physical-page destinations.
static GPU10: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Why a request the card decoded was not offered to the texture uploads
/// (`VICTORY_VK_GPU_BCPACK_DIRECT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OfferSkip {
    /// No slot: the direct path is off, or its batch's slab span was still
    /// read and the claim given up.
    NoSlot,
    /// The blocks are not the destination whole (or were not copied in).
    Partial,
    /// No title address shows the destination (a physical-page destination
    /// no view maps, or a null one).
    NoVa,
    /// Every title span is at an address the slab bytes cannot be read at
    /// with the detile's 4-byte loads.
    Unaligned,
}

/// A card-decoded request was not offered, and why.
pub(crate) fn gpu_offer_skip(why: OfferSkip) {
    let i = match why {
        OfferSkip::NoSlot => 7,
        OfferSkip::Partial => 8,
        OfferSkip::NoVa => 9,
        OfferSkip::Unaligned => 10,
    };
    GPU10[i].fetch_add(1, Relaxed);
}

/// An offer made after its request's batched write notification
/// (`VICTORY_VK_DS_BATCH_NOTIFY`).
pub(crate) fn gpu_offer_deferred() {
    GPU10[11].fetch_add(1, Relaxed);
}

/// An offer kept from a physical-page destination.
pub(crate) fn gpu_produced_pages() {
    GPU10[12].fetch_add(1, Relaxed);
}

/// A batch of `requests` requests (`bytes` of destination) was done on the
/// card in `took`.
pub(crate) fn gpu_batch(requests: usize, bytes: u64, took: Duration) {
    GPU10[0].fetch_add(requests as u64, Relaxed);
    GPU10[1].fetch_add(bytes, Relaxed);
    GPU10[2].fetch_add(1, Relaxed);
    GPU10[3].fetch_add(took.as_nanos() as u64, Relaxed);
}

/// A request of a batch was decoded whole on the CPU.
pub(crate) fn gpu_cpu_decode() {
    GPU10[4].fetch_add(1, Relaxed);
}

/// A request's blocks were offered to the texture uploads (`kept`), or the
/// offer came too late (`VICTORY_VK_GPU_BCPACK_DIRECT`).
pub(crate) fn gpu_produced(kept: bool) {
    GPU10[if kept { 5 } else { 6 }].fetch_add(1, Relaxed);
}

/// The 10 s info line's GPU BCPack figures (see [`GPU10`]); resets them.
pub(crate) fn gpu_line() -> String {
    let g: Vec<u64> = GPU10.iter().map(|n| n.swap(0, Relaxed)).collect();
    format!(
        " gpu_bcpack_reqs={} gpu_bcpack_mb={:.0} gpu_bcpack_batches={} gpu_bcpack_ms_per_batch={:.2} gpu_bcpack_cpu={} gpu_bcpack_produced={} gpu_bcpack_produced_late={} gpu_bcpack_produced_pages={} gpu_bcpack_offers_deferred={} gpu_bcpack_skip_no_slot={} gpu_bcpack_skip_partial={} gpu_bcpack_skip_no_va={} gpu_bcpack_skip_unaligned={}",
        g[0],
        g[1] as f64 / 1e6,
        g[2],
        g[3] as f64 / 1e6 / g[2].max(1) as f64,
        g[4],
        g[5],
        g[6],
        g[12],
        g[11],
        g[7],
        g[8],
        g[9],
        g[10]
    ) + &victory_gpu::bcpack_produced_line()
}

/// The summary since the last one, over `elapsed` of wall time with
/// `busy` of worker time on requests: each phase in workers (time over
/// elapsed), average microseconds a call, calls, and for decodes MB/s a
/// worker; "other" is busy time in no phase. Resets the counts.
pub(crate) fn summary(elapsed: Duration, busy: Duration) -> String {
    use std::fmt::Write;
    let secs = elapsed.as_secs_f64().max(1e-9);
    let mut out = String::new();
    let mut inside = 0u64;
    for i in 0..PHASES {
        let ns = NS[i].swap(0, Relaxed);
        let calls = CALLS[i].swap(0, Relaxed);
        let bytes = BYTES[i].swap(0, Relaxed);
        if i < FIRST_LOCK {
            inside += ns;
        }
        if calls == 0 {
            continue;
        }
        let _ = write!(
            out,
            " {}={:.2}w/{:.0}us/{}",
            NAMES[i],
            ns as f64 / 1e9 / secs,
            ns as f64 / 1e3 / calls as f64,
            calls
        );
        if i >= Phase::MapPhysCall as usize {
            // Mapping work: 64 KiB pages a call.
            let _ = write!(out, "/{:.1}p", bytes as f64 / 65536.0 / calls as f64);
        } else if bytes != 0 && ns != 0 {
            let _ = write!(out, "/{:.0}MB/s", bytes as f64 / 1e6 / (ns as f64 / 1e9));
        }
    }
    let other = busy.as_nanos() as f64 - inside as f64;
    let _ = write!(out, " other={:.2}w", other / 1e9 / secs);
    let cpu: Vec<f64> = CPU
        .iter()
        .map(|c| c.swap(0, Relaxed) as f64 / 1e9 / secs)
        .collect();
    let _ = write!(out, " cpu_user={:.2}w cpu_kernel={:.2}w", cpu[0], cpu[1]);
    let kinds: Vec<u64> = KINDS.iter().map(|k| k.swap(0, Relaxed)).collect();
    let _ = write!(
        out,
        " to_plain={}/{}MB to_window={}/{}MB to_scatter={}/{}MB",
        kinds[0],
        kinds[3] / 1_000_000,
        kinds[1],
        kinds[4] / 1_000_000,
        kinds[2],
        kinds[5] / 1_000_000
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_phases() {
        assert_eq!(PHASES, Phase::MapCommitSkipped as usize + 1);
        assert_eq!(NAMES[Phase::RetrySleep as usize], "retry_sleep");
        assert_eq!(NAMES[Phase::PageNotify as usize], "page_notify");
        assert_eq!(NAMES[Phase::PhysicalLock as usize], "lock_physical");
    }

    #[test]
    fn decodes_count_against_their_destination() {
        assert_eq!(decode_phase(false), Phase::InflateBuffer);
        writing_to(Dest::Pages, || {
            assert_eq!(decode_phase(false), Phase::InflatePages);
            writing_to(Dest::Buffer, || {
                assert_eq!(decode_phase(true), Phase::BcpackBuffer)
            });
            assert_eq!(decode_phase(true), Phase::BcpackPages);
        });
        assert_eq!(decode_phase(true), Phase::BcpackBuffer);
    }

    #[test]
    fn the_summary_names_timed_phases() {
        timed(Phase::PageCommit, 0, std::thread::yield_now);
        let line = summary(Duration::from_secs(5), Duration::from_secs(1));
        assert!(line.contains(" page_commit="), "{line}");
        assert!(line.contains(" other="), "{line}");
    }
}
