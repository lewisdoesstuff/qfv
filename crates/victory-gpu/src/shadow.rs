//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::bytes::{changed_runs, first_difference, last_difference};
use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// `buffer`'s description, kept (`crate::desc_cache`).
    pub(crate) desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Pages of title memory (numbers, not indices) our copy-back wrote
    /// since this copy last took them, that the next asking may find
    /// written for that alone: at their next refresh they are compared
    /// with title memory and only what differs is copied
    /// ([`Shadow::copy_diff`]). Locked after `copied` when both are.
    merged: Mutex<std::collections::BTreeSet<usize>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges brought up to date lately, and what the journal and guards
    /// said then (`VICTORY_REFRESH_FAST`): a refresh inside one finds it
    /// current without asking or walking its pages while nothing there
    /// changed since ([`Shadow::current`]).
    memo: Mutex<Vec<crate::watch::Memo>>,
    /// With [`crate::watch::quiet`]: ranges found to hold nothing new, with
    /// the marks and `retaken` as they were before they were asked.
    quiet: Mutex<[Option<Quiet>; QUIETS]>,
    /// Moved before a note of `copied` goes back to an earlier asking (a
    /// refresh that was answered before another and notes after it): a
    /// range kept in `quiet` may hold something new from then on.
    retaken: AtomicU64,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// Diagnostics: pages copied in part (only partly in a refreshed
    /// range), and the asking that did it last ([`Shadow::copy_stale`]).
    #[cfg(feature = "diagnostics")]
    partial: Mutex<std::collections::HashMap<usize, u64>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// A window whose one buffer is in a GPU upload heap ([`window_upload`]):
    /// its bytes, counted with the windows on the card.
    uploaded: u64,
    /// `crate::host`'s pass over the refresh steps under flights
    /// (`VICTORY_STALE_SLOT`): that pass's number in the high half, this
    /// copy's place in its list plus one (0: nothing pending) in the low.
    flight_slot: std::sync::atomic::AtomicU64,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    /// No heap: S3.1's placement on the C4 table (`crate::s31`): `buffer`
    /// is the table, the offset of title address `a` in it is `a` itself.
    place: Option<(
        Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>,
        u64,
    )>,
    /// With [`unaligned_on_tiles`]: the bytes from the first byte of the
    /// copy's buffers (card side and CPU side alike) to `start`. A card copy
    /// of a title buffer that starts off a 64 KiB line is made from the line
    /// below, so its tiles are the title's and it can be in the table. Every
    /// offset into either buffer is the copy's own offset plus this
    /// ([`Shadow::res`]); `data` points `bias` bytes into the CPU side's
    /// mapping and `gpu` `bias` bytes into the card side. 0 otherwise.
    bias: u64,
    /// R1 ([`r1_switch`]): [`R1_OLD`], [`R1_ON`] or [`R1_NEVER`].
    r1: AtomicU8,
    /// R1: pages (indices from `start`'s page) whose CPU side is older than
    /// the card's, left so by R1 ([`Shadow::r1_leave`]), with how many are
    /// set. Each is copied whole, with no compare, before compares resume
    /// there ([`Shadow::copy_unsynced`]). Locked inside `copied`'s lock.
    unsynced: Mutex<Option<(Vec<bool>, usize)>>,
    /// Stage 3's moved class on the table (`crate::s31::in_class`, asked
    /// once in [`Shadow::tabled`]).
    class: std::sync::atomic::AtomicBool,
}

/// R1 (`inplace/R1.md`; `VICTORY_R1`, `toggled!`, off by default; flips
/// with the in-run A/B): a copy in the card's memory that the title-VA
/// table holds (C4-3, `VICTORY_C4_TABLE=1 VICTORY_C4_READ=1`), and whose
/// range no shader has been declared to write, is refreshed by writes, not
/// by compares. The write watch and guards are asked as before, and the
/// stale pages they give go to the card straight from title memory, through
/// an upload chunk (`crate::c4push::stage`). Its CPU side is not written,
/// nothing is compared, and nothing is sent up from it.
/// - Leaving R1 (the switch off): the CPU side is older than the card's
///   wherever R1 took pages. Those pages are copied whole once, with no
///   compare, before compares resume.
/// - Shaders declared to write the copy (`Shadow::gpu_writes`): the copy
///   leaves R1 for good, and its CPU side is copied whole there and then,
///   so the snapshot of what shaders write starts from current bytes.
fn r1_switch() -> bool {
    #[cfg(test)]
    match R1_FORCE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    crate::toggled!("VICTORY_R1")
}

/// Tests: 0 as the switch says, 1 on, 2 off.
#[cfg(test)]
pub(crate) static R1_FORCE: AtomicU8 = AtomicU8::new(0);

/// Diagnostics (R1's sizing for (A), `inplace/R1.md`): what copies cost by
/// class ([`Shadow::cost_class`]) and kind of work, since the last line: ns
/// and calls, summed over threads.
#[cfg(feature = "diagnostics")]
pub(crate) static CLASS_COST: [[[AtomicU64; 2]; KINDS]; CLASSES] =
    [const { [const { [const { AtomicU64::new(0) }; 2] }; KINDS] }; CLASSES];
/// Classes: in R1; in the table, not in R1 (shader-written, or R1 off); a
/// window outside buffers; and outside the table: in the PC's memory under
/// 64 KiB, in the PC's memory from 64 KiB, in the card's memory not on
/// C4-3's tiles (start or size off a 64 KiB line, or C4-3 off), on its
/// tiles but out of the table (overlapping another copy there, or above it).
#[cfg(feature = "diagnostics")]
pub(crate) const CLASS_NAMES: [&str; CLASSES] = [
    "R1",
    "table, not in R1",
    "window",
    "outside: PC memory under 64 KiB",
    "outside: PC memory from 64 KiB",
    "outside: card, not on table tiles",
    "outside: card, overlapping or above",
];
#[cfg(feature = "diagnostics")]
const CLASSES: usize = 7;
/// Kinds: refresh (`update`), per-draw noting (`refresh`), snapshot at
/// submission (`writing`), the worker's merge under flights
/// (`merge_under_writes`), the relay's merge (`relay_merge`), copy-back
/// (`copy_back_with`).
#[cfg(feature = "diagnostics")]
pub(crate) const KIND_NAMES: [&str; KINDS] = [
    "refresh",
    "noting",
    "snapshot",
    "merge under flights",
    "relay merge",
    "copy-back",
];
#[cfg(feature = "diagnostics")]
const KINDS: usize = 6;
#[cfg(feature = "diagnostics")]
const K_UPDATE: usize = 0;
#[cfg(feature = "diagnostics")]
const K_NOTE: usize = 1;
#[cfg(feature = "diagnostics")]
const K_SNAPSHOT: usize = 2;
#[cfg(feature = "diagnostics")]
const K_MERGE: usize = 3;
#[cfg(feature = "diagnostics")]
const K_RELAY: usize = 4;
#[cfg(feature = "diagnostics")]
const K_BACK: usize = 5;

/// Diagnostics: times a call into [`CLASS_COST`].
#[cfg(feature = "diagnostics")]
struct ClassCost(std::time::Instant, usize, usize, usize);

#[cfg(feature = "diagnostics")]
impl ClassCost {
    fn new(shadow: &Shadow, kind: usize) -> ClassCost {
        ClassCost(
            std::time::Instant::now(),
            shadow.cost_class(),
            kind,
            shadow.start as usize,
        )
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for ClassCost {
    fn drop(&mut self) {
        let c = &CLASS_COST[self.1][self.2];
        let ns = self.0.elapsed().as_nanos() as u64;
        crate::hints::cost(self.3, ns);
        c[0].fetch_add(ns, Ordering::Relaxed);
        c[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// Diagnostics: the class line (`crate::c4read::line`).
#[cfg(feature = "diagnostics")]
pub(crate) fn class_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let mut parts = Vec::new();
    for (c, name) in CLASS_NAMES.iter().enumerate() {
        let mut kinds = Vec::new();
        let mut total = 0.0;
        for (k, kname) in KIND_NAMES.iter().enumerate() {
            let ns = CLASS_COST[c][k][0].swap(0, Ordering::Relaxed) as f64;
            let n = CLASS_COST[c][k][1].swap(0, Ordering::Relaxed) as f64;
            if n > 0.0 {
                kinds.push(format!(
                    "{kname} {:.2} ms in {:.0}",
                    ns / 1e6 / frames,
                    n / frames
                ));
                total += ns / 1e6 / frames;
            }
        }
        parts.push(format!("{name} {total:.2} ms ({})", kinds.join(", ")));
    }
    let d: Vec<u64> = R1_DRAIN
        .iter()
        .map(|x| x.swap(0, Ordering::Relaxed))
        .collect();
    tracing::info!(
        "copies' cost per frame by class (summed over threads; diagnostics): {}; R1 drain (VICTORY_R1_DRAIN): {:.0} refreshes by marks spanning {:.0} pages, {:.0} marked runs asked ({:.0} pages), {} askings refused, {:.0} refreshes outside a standing asking (the old way), {:.0} outside one but all guarded view memory (drained); not covered: {:.0} with holes, {:.0} view memory mixed with write-watched, {:.0} write-watched with no asking standing, {:.0} write-watched joined to the standing asking (drained), {:.0} write-watched the kernel did not answer; {:.0} pages remapped (marked whole); card copies with a bias (VICTORY_C4_UNALIGNED) {} made so far, {} of them in the table",
        parts.join("; "),
        d[0] as f64 / frames,
        d[1] as f64 / frames,
        d[2] as f64 / frames,
        d[3] as f64 / frames,
        d[4],
        d[5] as f64 / frames,
        d[6] as f64 / frames,
        d[7] as f64 / frames,
        d[8] as f64 / frames,
        d[9] as f64 / frames,
        d[10] as f64 / frames,
        d[11] as f64 / frames,
        crate::r1dirty::REMAPPED.swap(0, Ordering::Relaxed) as f64 / frames,
        UNALIGNED[0].load(Ordering::Relaxed),
        UNALIGNED[1].load(Ordering::Relaxed),
    );
}

/// R1 slice 2 (`inplace/R1.md`; `VICTORY_R1_DRAIN`, on by default, `=0`
/// off; matters only with [`r1_switch`]): a copy in R1 whose memory is
/// watched refreshes a range by the pages marked written there
/// (`crate::r1dirty`), asking and taking only their runs, with no look at
/// the rest of the range (no light check, memo or quiet marks, no asking
/// of pages nothing wrote). Its cost follows the pages written.
fn r1_drain() -> bool {
    crate::toggled!("VICTORY_R1_DRAIN", on)
}

/// R1: the copy takes the old way.
const R1_OLD: u8 = 0;
/// R1: the copy takes writes straight to the card.
const R1_ON: u8 = 1;
/// R1: shaders write the copy; never R1 again.
const R1_NEVER: u8 = 2;

/// R1 slice 2, since the last line: refreshes by marks, pages they span,
/// runs marked (askings), pages marked, askings refused.
/// 7..12: why refreshes were not covered (684's fallback): holes, view
/// memory partly open or mixed with write-watched pages, write-watched with
/// no asking standing, write-watched joined to the asking standing
/// (drained), write-watched the kernel did not answer.
pub(crate) static R1_DRAIN: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Whether R1's drain joins write-watched ranges no asking covers to the
/// asking that stands (`crate::watch::ahead_join`; `VICTORY_R1_JOIN`, on by
/// default, `=0` off: the counters alone).
fn r1_join() -> bool {
    crate::toggled!("VICTORY_R1_JOIN", on)
}

/// R1, since the last line: copies that went into R1, that left it, bytes
/// copied whole to bring CPU sides back; refreshes of copies whose memory
/// is not watched (asking refused: every refresh takes the whole range,
/// never clean) that R1 sent, and their bytes.
pub(crate) static R1_MOVES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Whether `dirty` is in order and apart (runs came in order since it
    /// was last taken): the relay's merge then searches it
    /// (`crate::sent_notes::dirty_touching`).
    dirty_sorted: std::sync::atomic::AtomicBool,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<crate::sent_notes::SentNotes>,
    /// Masked pages of the CPU side not sent yet (`crate::merge_mask`).
    /// Locked inside `dirty`'s lock, before `sent`'s.
    masked: Mutex<Vec<crate::merge_mask::Masked>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// On the list of copies with something to send up
    /// (`crate::send_list`).
    listed: crate::send_list::Listed,
    /// With [`merge_stripes`]: the merge locks, by title page (its number
    /// modulo their count), in place of the copy's one lock (`before`'s)
    /// ([`Shadow::merge_hold`]). Empty without the switch.
    stripes: Box<[Mutex<()>]>,
    /// C4-3 (`crate::c4read`): the buffer is a reserved one on tiles of
    /// ours, which the page table may map at the copy's title pages too.
    #[cfg(windows)]
    c4: Option<crate::c4read::Backing>,
}

/// Whether merges into a copy in the card's memory lock only the title
/// pages they touch (`VICTORY_MERGE_STRIPES`; on by default since the sw4
/// pair, `=0` off: the copy's one lock; 406/411: the worker's merge waits
/// 4.8 -> 0.2 ms a frame, the relay's 62.8 -> 2.6). Both merges (the submit worker's of title writes under
/// flights, [`Shadow::merge_under_writes`], and the relay's of what the
/// card wrote, [`Shadow::card_merge_relay`]) work page by page, and need
/// each other kept out only on the same page: with one lock a copy, the
/// worker waited 8.2 ms a frame (run 283's profile) for the wide merge
/// threads, which also waited for one another on the big copies.
pub(crate) fn merge_stripes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switches::on_unless_0(std::env::var_os("VICTORY_MERGE_STRIPES").as_deref())
    })
}

/// Merge locks a card copy has with [`merge_stripes`]: the wide merge runs
/// on a few threads, and neighbouring pages get different locks.
const STRIPES: usize = 64;

/// A card copy's merge locks ([`Card::stripes`]).
fn new_stripes() -> Box<[Mutex<()>]> {
    if merge_stripes() {
        (0..STRIPES).map(|_| Mutex::new(())).collect()
    } else {
        Box::new([])
    }
}

/// Since the last frame-rate line: microseconds waited for a merge lock,
/// and the waits, by the submit worker's merge ([`Shadow::merge_under_writes`])
/// and by the relay's ([`Shadow::card_merge_relay`]); and locks taken by each.
static MERGE_WAITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Who takes a merge lock ([`MERGE_WAITS`]).
const BY_WORKER: usize = 0;
const BY_RELAY: usize = 1;

/// [`MERGE_WAITS`], taken: µs, waits and locks, worker's then relay's.
pub(crate) fn merge_wait_stats() -> [u64; 6] {
    std::array::from_fn(|i| MERGE_WAITS[i].swap(0, Ordering::Relaxed))
}

/// `lock`, counted in [`MERGE_WAITS`] for `who`.
fn merge_locked<T>(lock: &Mutex<T>, who: usize) -> std::sync::MutexGuard<'_, T> {
    MERGE_WAITS[4 + who].fetch_add(1, Ordering::Relaxed);
    match lock.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let waited = std::time::Instant::now();
            let held = lock.lock().unwrap_or_else(|e| e.into_inner());
            MERGE_WAITS[who].fetch_add(waited.elapsed().as_micros() as u64, Ordering::Relaxed);
            MERGE_WAITS[2 + who].fetch_add(1, Ordering::Relaxed);
            held
        }
    }
}

/// What a merge holds ([`Shadow::merge_hold`]): the copy's one lock, with
/// its snapshot, or the locks of the pages it touches.
enum MergeHold<'a> {
    Whole(std::sync::MutexGuard<'a, Option<Vec<u8>>>),
    Pages(#[allow(dead_code)] Vec<std::sync::MutexGuard<'a, ()>>),
}

impl MergeHold<'_> {
    /// The snapshot, if the copy's one lock is held and the copy has one.
    fn snapshot(&mut self) -> Option<&mut Vec<u8>> {
        match self {
            MergeHold::Whole(before) => before.as_mut(),
            MergeHold::Pages(_) => None,
        }
    }
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_KB` (64; or `VICTORY_CARD_BUFFERS_MIN_MB`, as
/// before) and `VICTORY_CARD_BUFFERS_MB` (1536).
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
                << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        // From 64 KiB up and 1,536 MB in all by default since gpu-passes
        // (they were 1 MiB and 1,024 MB): compute passes bind small buffers
        // (tile lists, counters, allocation tables) whose copies in the PC's
        // memory made every load cross the bus and every store with holes
        // run at ~0.1 GB/s; on the card the title's dispatches went from
        // 43 to 12 ms a frame (run 137), for ~3,700 more copies and ~256 MB.
        // `VICTORY_CARD_BUFFERS_MIN_KB` sets the line in KiB (64 KiB at
        // least; 1024 gives the old line); `VICTORY_CARD_BUFFERS_MIN_MB`, if
        // set and `_KB` is not, in MiB as before.
        let kb = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        };
        let least = match (
            kb("VICTORY_CARD_BUFFERS_MIN_KB"),
            kb("VICTORY_CARD_BUFFERS_MIN_MB"),
        ) {
            (Some(kb), _) => (kb << 10).max(1 << 16),
            (None, Some(mb)) => (mb << 20).max(1 << 20),
            (None, None) => 64 << 10,
        };
        (least, mb("VICTORY_CARD_BUFFERS_MB", 1536))
    })
}

/// Title buffers' host copies made since the start, by where they went
/// and by size: in the card's memory; in the PC's memory of 64 KiB (the
/// least a copy is), up to 256 KiB, up to 1 MiB, larger; each as (copies,
/// bytes). Said with the memory lines ([`placed_line`]).
static PLACED: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];

fn placed_count(size: u64, on_card: bool) {
    let class = match (on_card, size) {
        (true, _) => 0,
        (false, ..=0x1_0000) => 1,
        (false, ..=0x4_0000) => 2,
        (false, ..=0x10_0000) => 3,
        _ => 4,
    };
    PLACED[class][0].fetch_add(1, Ordering::Relaxed);
    PLACED[class][1].fetch_add(size, Ordering::Relaxed);
}

/// Where title buffers' host copies went, since the start (a line with
/// the frame-rate line, when a copy was made since the last one).
pub(crate) fn placed_line() {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let v: Vec<(u64, u64)> = PLACED
        .iter()
        .map(|c| (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed)))
        .collect();
    let made: u64 = v.iter().map(|c| c.0).sum();
    if SAID.swap(made, Ordering::Relaxed) == made {
        return;
    }
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    tracing::info!(
        "title buffers' host copies made so far, by where shaders read them: {} in the card's memory {:.0} MB; in the PC's          memory (read over the bus): {} of 64 KiB {:.0} MB, {} up to 256 KiB {:.0} MB, {} up to 1 MiB {:.0} MB, {} larger {:.0} MB          (the least size for the card: {} KiB; VICTORY_CARD_BUFFERS_MIN_KB)",
        v[0].0,
        mb(v[0].1),
        v[1].0,
        mb(v[1].1),
        v[2].0,
        mb(v[2].1),
        v[3].0,
        mb(v[3].1),
        v[4].0,
        mb(v[4].1),
        card_limits().0 >> 10,
    );
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    card_limits().1.saturating_sub(
        CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed),
    )
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = {
        // Gone ones leave here (with `crate::send_list`, `card_dirty` no
        // longer goes through all of them).
        let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        carded.retain(|w| w.strong_count() > 0);
        carded.len() as u64
    };
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The title ranges the copies in the card's memory hold (J2's census:
/// what is carded already, by pattern).
#[cfg(feature = "diagnostics")]
pub(crate) fn carded_spans() -> Vec<(usize, usize)> {
    // Taken out first: a copy whose last holder this is drops (and takes
    // the lock) after it is let go.
    let alive: Vec<std::sync::Arc<Shadow>> = CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|w| w.upgrade())
        .collect();
    alive
        .iter()
        .map(|s| {
            let (at, len) = s.span();
            (at as usize, len as usize)
        })
        .collect()
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each piece ([`card_piece`]; a copy that does not start on a piece
/// boundary has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / card_piece() as u64 + 2) * 16
}

/// The piece the compare of a copy in the card's memory hashes, flags and
/// has fetched (`VICTORY_CARD_PIECE_KB`: 4, 8, 16, 32 or 64; 16 by default,
/// 64 as before). A shader that writes a few bytes of a piece costs the
/// whole piece's fetch: at 64 KiB the copy-back fetched ~98 MB a frame
/// for ~40 MB that had changed. Finer pieces cost 16 bytes of hash each on
/// the card and a dword of results each per compare; a hash pass also
/// takes the time of one piece, which is shorter.
pub(crate) fn card_piece() -> usize {
    static PIECE_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PIECE_BYTES.get_or_init(|| {
        match std::env::var("VICTORY_CARD_PIECE_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(kb @ (4 | 8 | 16 | 32 | 64)) => kb << 10,
            _ => 16 << 10,
        }
    })
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(start: u64, size: u64) -> Option<(ID3D12Resource, Option<CardBacking>)> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = card_buffer(start, size, false, || host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Whether a card copy of a title buffer that starts off a 64 KiB line is
/// made from the line below, both its sides biased, so its tiles are the
/// title's and it can be in the table (`VICTORY_C4_UNALIGNED=1`; off by
/// default; read once: a copy keeps the bias it was made with, so the
/// switch is not for the in-run A/B). R1-WIDEN population 2: run 684's
/// copies outside the table were all card copies off the table's tiles,
/// 12.4 ms a frame, and C4-3 turned down 108.6 unaligned a frame while
/// loading against 19.3 made.
fn unaligned_on_tiles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_C4_UNALIGNED").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`unaligned_on_tiles`] on this thread whatever the
    /// environment, C4-3 or not (a card copy off the table's tiles takes the
    /// bias too: the offsets are what is tested).
    pub(crate) static UNALIGNED_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The bias a copy of the title buffer `[start, start + len)` takes
/// ([`Shadow::bias`]), if [`unaligned_on_tiles`] and C4-3 say so: its start
/// off a 64 KiB line, on 256 bytes (so every view's offset keeps the
/// alignment it has without one: constant views 256, raw views 16).
fn unaligned_bias(start: u64, len: u64) -> Option<u64> {
    #[cfg(test)]
    let forced = UNALIGNED_FORCE.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let forced = false;
    let on = forced || (unaligned_on_tiles() && c4_read_on());
    let bias = start % (1 << 16);
    (on && bias != 0 && bias.is_multiple_of(256) && len > 0).then_some(bias)
}

#[cfg(windows)]
fn c4_read_on() -> bool {
    crate::c4read::on()
}
#[cfg(not(windows))]
fn c4_read_on() -> bool {
    false
}

/// Copies made with a bias ([`unaligned_bias`]), and of them those in the
/// table, since the start.
pub(crate) static UNALIGNED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// C4-3's tiles for a copy in the card's memory (`crate::c4read`), if any.
#[cfg(windows)]
type CardBacking = crate::c4read::Backing;
#[cfg(not(windows))]
type CardBacking = ();

/// The card's side of a copy of title memory from `start`: on C4-3's tiles
/// when that is on and can have it, else `committed`'s buffer.
fn card_buffer(
    start: u64,
    size: u64,
    window: bool,
    committed: impl FnOnce() -> Option<ID3D12Resource>,
) -> Option<(ID3D12Resource, Option<CardBacking>)> {
    #[cfg(windows)]
    if let Some((buffer, backing)) = crate::c4read::card_buffer(start, size, u8::from(window)) {
        return Some((buffer, Some(backing)));
    }
    let _ = start;
    committed().map(|b| (b, None))
}

/// Whether a refresh of watched memory takes the whole 64 KiB pages it
/// touches (`VICTORY_REFRESH_WHOLE_PAGES`; on by default, `=0` off). A page only
/// partly in a refreshed range is copied in part and stays stale, so every
/// later refresh that reaches it copies it again until one takes it whole
/// (upstream #3289, re-made here: our refreshes cut to the range in
/// `Shadow::copy_stale` the same way).
fn whole_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On (cell pair 417/413: 88.1 vs 88.4 ms by wall, 54 vs 70 MB copied a
    // frame, no partial pages copied again); tests keep the old ranges.
    *ON.get_or_init(|| match std::env::var_os("VICTORY_REFRESH_WHOLE_PAGES") {
        Some(v) => v != "0",
        None => !cfg!(test),
    })
}

/// `[from, to)` grown to the 64 KiB pages it touches, cut to the copy's
/// `[start, end)` ([`whole_pages`]).
fn whole_pages_of(from: usize, to: usize, start: usize, end: usize) -> (usize, usize) {
    (
        (from / PAGE * PAGE).max(start),
        to.div_ceil(PAGE).saturating_mul(PAGE).min(end),
    )
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            // 2,048 by default since base30 (`0` off).
            .unwrap_or(2048)
            << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether windows that go to the card's memory are one buffer in a GPU
/// upload heap, which the CPU fills directly (`VICTORY_WINDOW_UPLOAD=1`;
/// off by default), where the device has such heaps
/// (`Host::gpu_upload_buffer`).
///
/// A window on the card ([`window_card_most`]) is two buffers: the CPU's
/// side in the PC's memory, which takes title memory as before, and the
/// card's side, which a list of ours brings up to date before each
/// submission (`Host::card_before`: its copies are part of "our
/// send-and-hash lists", 11 to 14 ms of the card's frame in runs 270 and
/// 271). No shader writes a window (run 91, and every run since: "0.0 MB
/// compared in 0 ranges of windows"), so nothing is ever looked for in one
/// or fetched from one: the CPU's side is only a stop on the way. With
/// the card's memory mapped through a resizable BAR the stop goes: title
/// memory is copied into the card's memory where shaders read it, with no
/// second buffer in the PC's memory and no copy on the card. The same
/// limits hold as for windows on the card (the most asked, the card's
/// room), and a window turned down or not makeable stays in the PC's
/// memory as before.
fn window_upload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_UPLOAD").is_some_and(|v| v == "1"))
}

/// A window's buffer in a GPU upload heap and where it is mapped, if
/// [`window_upload`] says so and a window of `size` bytes may go to the
/// card ([`window_card_room`]).
fn window_upload_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !window_upload() || !host()?.gpu_upload() {
        return None;
    }
    if !window_card_room(size, "in a GPU upload heap:") {
        return None;
    }
    let made = host()?.gpu_upload_buffer(size);
    if made.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(start: u64, size: u64) -> Option<(ID3D12Resource, Option<CardBacking>)> {
    if !window_card_room(size, "on the card:") {
        return None;
    }
    let host = host()?;
    let buffer = card_buffer(start, size, true, || host.uav_buffer(size));
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Whether a window of `size` bytes may go to the card's memory
/// ([`window_card_most`], the card's room); if so its bytes are counted
/// there from now, and the caller makes the buffer (or takes them off
/// again). `how` is the word for the log.
fn window_card_room(size: u64, how: &str) -> bool {
    let most = window_card_most();
    if most == 0 || !cards() {
        return false;
    }
    let Some(host) = host() else { return false };
    if !host.card_ready() {
        return false;
    }
    // Windows that went to the card, and those turned down for the card's
    // room or for the most asked: said at the first of each and then now
    // and again, so a run shows what the switch did.
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let say = |which: usize, what: &str| {
        let n = COUNTS[which].fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_multiple_of(64) {
            tracing::info!(
                "windows outside buffers and the card's memory (VICTORY_CARD_WINDOWS_MB={}): {what} one of {} KiB; so far {} on the card ({} MB), {} turned down for the card's room, {} for the most asked",
                most >> 20,
                size >> 10,
                COUNTS[0].load(Ordering::Relaxed),
                WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
                COUNTS[1].load(Ordering::Relaxed),
                COUNTS[2].load(Ordering::Relaxed)
            );
        }
    };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        say(1, "no room on the card for");
        return false;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        say(2, "the most is reached at");
        return false;
    }
    say(0, how);
    true
}

/// A copy in the card's memory, the ranges of its CPU side to send up, and
/// its masked pages ([`card_dirty`]).
pub(crate) type CardSend = (
    Arc<Shadow>,
    Vec<(usize, usize)>,
    Vec<crate::merge_mask::Masked>,
);

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
/// Bytes of copies' CPU sides not sent up because lazy copy-back owns
/// their pages (the card's are newer), since the last frame line.
pub(crate) static SENDS_SKIPPED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn card_dirty(sent_as: u64) -> Vec<CardSend> {
    let mut out = Vec::new();
    // Held throughout: the takings are one at a time, in the order of
    // their send numbers.
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    // The copies listed as changed, and those holding notes of sends to
    // prune (`crate::send_list`); not all of them.
    if crate::send_list::on() {
        let mut noted = crate::send_list::NOTED
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let visit = crate::send_list::to_visit(crate::send_list::take(), &noted);
        noted.clear();
        crate::send_list::LOOKED[0].fetch_add(1, Ordering::Relaxed);
        crate::send_list::LOOKED[1].fetch_add(visit.len() as u64, Ordering::Relaxed);
        for weak in visit {
            if let Some(shadow) = weak.upgrade()
                && card_take(shadow, fetched, sent_as, &mut out)
            {
                noted.push(weak);
            }
        }
        return out;
    }
    crate::send_list::LOOKED[0].fetch_add(1, Ordering::Relaxed);
    crate::send_list::LOOKED[1].fetch_add(carded.len() as u64, Ordering::Relaxed);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        card_take(shadow, fetched, sent_as, &mut out);
        true
    });
    out
}

/// [`card_dirty`] of one copy: what changed on its CPU side goes to `out`.
/// Returns whether it holds notes of sends after this (with [`relay`]).
fn card_take(shadow: Arc<Shadow>, fetched: u64, sent_as: u64, out: &mut Vec<CardSend>) -> bool {
    let mut noted = false;
    let ranges = shadow
        .card
        .as_ref()
        .map(|c| {
            let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let ranges = std::mem::take(&mut *dirty);
            let masked = std::mem::take(&mut *c.masked.lock().unwrap_or_else(|e| e.into_inner()));
            let sorted = c.dirty_sorted.swap(true, Ordering::Relaxed);
            c.listed.taken();
            if relay() {
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.prune(fetched);
                sent.push(&ranges, sent_as);
                sent.push_masked(&masked, sent_as);
                noted = !sent.is_empty();
            }
            (ranges, masked, sorted)
        })
        .unwrap_or_default();
    let (mut ranges, mut masked, sorted) = ranges;
    // Lazy copy-back: pages a copy owns are newer on its card than on
    // its CPU side; nothing of them is sent up.
    if crate::owner::on() && (!ranges.is_empty() || !masked.is_empty()) {
        let start = shadow.start as usize;
        let mut kept = Vec::with_capacity(ranges.len());
        for &(a, b) in &ranges {
            let owned = crate::owner::owned_runs(start + a, b - a);
            if owned.is_empty() {
                kept.push((a, b));
                continue;
            }
            let mut cursor = start + a;
            for (oa, ob) in owned {
                if cursor < oa {
                    kept.push((cursor - start, oa - start));
                }
                SENDS_SKIPPED.fetch_add((ob - oa) as u64, Ordering::Relaxed);
                cursor = ob;
            }
            if cursor < start + b {
                kept.push((cursor - start, b));
            }
        }
        ranges = kept;
        masked.retain(|m| !crate::owner::owned_in(start + m.at, m.len));
    }
    if !ranges.is_empty() || !masked.is_empty() {
        // In order and apart already: nothing to sort or join.
        out.push((shadow, if sorted { ranges } else { joined(ranges) }, masked));
    }
    noted
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first piece ([`card_piece`]
/// bytes; pieces are cut at multiples of that of title memory; piece 0
/// holds offset 0), how many pieces hold it, and where the copy starts in
/// piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    card_span_in(start, from, to, card_piece())
}

/// [`card_span_of`] with pieces of `unit` bytes.
fn card_span_in(start: usize, from: usize, to: usize, unit: usize) -> CardSpan {
    let pieces = pieces_in(start, from, to, unit);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % unit) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    card_piece_in(start, len, span, i, card_piece())
}

/// [`card_piece_of`] with pieces of `unit` bytes.
fn card_piece_in(start: usize, len: usize, span: &CardSpan, i: u32, unit: usize) -> (usize, usize) {
    let (lo, hi) = piece_in(start, len, (span.first + i) as usize, unit);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{
        CardSpan, PIECE, card_piece_in, card_piece_of, card_span_in, card_span_of, joined,
        joined_piece_runs,
    };

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![
            run(40, 1),
            run(3, 2),
            run(4, 1),
            run(5, 3),
            run(40, 1),
            run(9, 1),
            run(41, 2),
            run(100, 1),
        ];
        let mut wanted: Vec<u32> = runs
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        assert_eq!(got, wanted);
        assert_eq!(
            joined
                .iter()
                .map(|r| (r.first, r.pieces))
                .collect::<Vec<_>>(),
            [(3, 5), (9, 1), (40, 3), (100, 1)]
        );
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32, unit: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * unit;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * unit - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for unit in [4096usize, 16 << 10, PIECE] {
            cut_the_same_pieces(unit);
        }
    }

    fn cut_the_same_pieces(unit: usize) {
        for start in [
            0usize,
            4096,
            PIECE - 16,
            PIECE,
            3 * PIECE + 0x1f00,
            0xd_b790_df00,
        ] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [
                (0, len),
                (0, 1),
                (16, PIECE),
                (PIECE - 4, PIECE + 4),
                (2 * PIECE, len),
                (12345, 4 * PIECE + 7),
            ] {
                let span = card_span_in(start, from, to, unit);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_in(start, len, &span, i, unit);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= unit);
                    // Pieces end at multiples of the unit of title memory.
                    assert!(hi == to || (start + hi) % unit == 0);
                    assert_eq!(
                        shader_piece(&span, i, unit as u32),
                        (lo as u32, hi as u32),
                        "{start:#x} {from} {to} piece {i}"
                    );
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The fetch inside flights (`CARD_FETCH` in host.rs) copies each piece
    /// from `inflight_piece_from` on: what the merge takes of the piece lies
    /// in that slot.
    #[test]
    fn a_piece_fetched_in_flight_fits_its_slot() {
        let slot = crate::host::INFLIGHT_SLOT as usize;
        for start in [
            0usize,
            4096,
            7,
            PIECE - 16,
            PIECE - 3,
            3 * PIECE + 0x1f09,
            0xd_b790_df00,
        ] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [
                (0, len),
                (0, 1),
                (16, PIECE),
                (PIECE - 4, PIECE + 4),
                (2 * PIECE, len),
                (12345, 4 * PIECE + 7),
            ] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let at = crate::host::inflight_piece_from(&span, i);
                    assert_eq!(at % 16, 0);
                    assert!(
                        lo >= at && hi - at <= slot,
                        "{start:#x} {from} {to} piece {i}: {lo}..{hi} from {at}"
                    );
                }
            }
        }
    }

    /// The slots are a power of two, one per 64 KiB asked, within the
    /// shader's 32-bit offsets.
    #[test]
    fn inflight_slots_are_a_power_of_two() {
        use crate::host::{INFLIGHT_SLOT, inflight_slots};
        assert_eq!(inflight_slots(64 << 20), 1024);
        assert_eq!(inflight_slots(100 << 20), 1024);
        assert_eq!(inflight_slots(1), 1);
        assert_eq!(inflight_slots(1 << 20), 16);
        let most = inflight_slots(u64::MAX);
        assert!(most.is_power_of_two() && u64::from(most) * INFLIGHT_SLOT <= 1 << 32);
    }

    /// Tickets drawn and landed in order, the mark raised as the landing
    /// raises it (every ticket a landed flight drew), through the counter's
    /// wrap with the slots the default gives: no two tickets in the air
    /// that got a slot share one, slots are still given after the wrap, and
    /// the mark follows the counter.
    #[test]
    fn inflight_tickets_never_share_a_slot_across_the_wrap() {
        use crate::host::{inflight_gets_slot, inflight_raise, inflight_slots};
        let slots = inflight_slots(64 << 20);
        let mut landed = u32::MAX - 3000;
        let mut next = landed;
        // Flights of 1 to 700 flagged pieces, up to three in the air:
        // (tickets drawn, those that got a slot).
        let mut air: std::collections::VecDeque<(Vec<u32>, Vec<u32>)> = Default::default();
        let mut after_wrap = 0;
        for flight in 0..40u32 {
            let drawn: Vec<u32> = (0..1 + flight * 37 % 700)
                .map(|i| next.wrapping_add(i))
                .collect();
            next = next.wrapping_add(drawn.len() as u32);
            let slotted: Vec<u32> = drawn
                .iter()
                .copied()
                .filter(|&k| inflight_gets_slot(k, landed, slots))
                .collect();
            after_wrap += slotted.iter().filter(|&&k| k < 1 << 20).count();
            air.push_back((drawn, slotted));
            let mut used: Vec<u32> = air
                .iter()
                .flat_map(|a| a.1.iter())
                .map(|k| k % slots)
                .collect();
            let n = used.len();
            used.sort_unstable();
            used.dedup();
            assert_eq!(
                used.len(),
                n,
                "flight {flight}: two tickets in the air share a slot"
            );
            if air.len() == 3
                && let Some((drawn, _)) = air.pop_front()
            {
                for k in drawn {
                    landed = inflight_raise(landed, k);
                }
            }
        }
        while let Some((drawn, _)) = air.pop_front() {
            for k in drawn {
                landed = inflight_raise(landed, k);
            }
        }
        assert!(next < 1 << 20, "the counter wrapped");
        assert!(after_wrap > 0, "slots after the wrap");
        assert_eq!(landed, next);
        // Raised in wrapping order, never back.
        assert_eq!(inflight_raise(u32::MAX - 1, u32::MAX), 0);
        assert_eq!(inflight_raise(5, 2), 5);
        assert_eq!(inflight_raise(u32::MAX - 1, 3), 4);
        assert!(!inflight_gets_slot(3, 4, 8));
    }

    /// Flights 5, 6, 7 in the air with the fetch inside flights: 5 lands
    /// the old way with the queue's count at 7. The title's byte that went
    /// up in send 7 must still be told apart when 6 lands from its slot
    /// (its merge leaves out sends after 6), so send 7's note must outlive
    /// the mark (`card_dirty` keeps notes above it, `card_merge_relay`
    /// leaves out those above its "fetched after").
    #[test]
    fn a_fetch_the_old_way_keeps_the_notes_flights_in_the_air_need() {
        use crate::host::fallback_fetched_mark;
        let notes = [5u64, 6, 7];
        let mark = fallback_fetched_mark(true, 7, Some(5));
        let kept: Vec<u64> = notes.iter().copied().filter(|&s| s > mark).collect();
        assert!(
            kept.iter().any(|&s| s > 6),
            "send 7's note was dropped before flight 6 merged"
        );
        assert_eq!(mark, 5);
        // Without the switch every later merge fetches after 7: as before.
        assert_eq!(fallback_fetched_mark(false, 7, Some(5)), 7);
        assert_eq!(fallback_fetched_mark(true, 7, None), 0);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(
            joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]),
            [(0, 6), (8, 20), (30, 31)]
        );
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| {
        std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps()
    })
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    // `held` takes `now` where they differ, and elsewhere holds it already.
    crate::bytes::merge_take_new(title, now, held)
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(
    from: usize,
    to: usize,
    mut skip: Vec<(usize, usize)>,
) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The runs of 4-byte words of title memory (cut on its addresses;
/// `read` and `merged` are of the memory at `address`) that hold a byte in
/// which `merged` differs from `read`, as (offset, bytes) in order to
/// `put`. A shader stores words, so these are what the card wrote; every
/// other byte of `merged` is the title's as it was read.
fn word_runs(address: usize, read: &[u8], merged: &[u8], mut put: impl FnMut(usize, usize)) {
    let n = read.len().min(merged.len());
    let mut i = 0;
    while i < n {
        // Equal bytes are passed over, 32 at a time while they last.
        match first_difference(&read[i..n], &merged[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        // From the word that holds this byte (or the stretch's first
        // byte) to the end of the last word in a row that holds one.
        let first = i - ((address + i) & 3).min(i);
        let mut end = first;
        while end < n {
            let word = (((address + end) | 3) + 1 - address).min(n);
            if read[end..word] == merged[end..word] {
                break;
            }
            end = word;
        }
        put(first, end - first);
        i = end;
    }
}

/// Whether the merges that write a stretch of title memory back
/// ([`Shadow::relay_merge`], [`Shadow::card_merge`],
/// [`Shadow::card_merge_relay`]) look, right before that write, for title
/// bytes it is about to put back to older values (`VICTORY_MERGE_RACE=1`;
/// off by default). Logging only: [`merge_race`].
fn merge_race_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_RACE").is_some_and(|v| v == "1"))
}

/// [`merge_race`]'s sums. Of frame `frame`, and in `total` since the
/// start: stretches written back, their bytes, title bytes put back to
/// older values, bytes the title and the card both changed, stretches with
/// either, the runs a write of the card's words alone makes
/// ([`word_runs`]) and their bytes. `said`: the frame's first stretches
/// with either. `quiet`: frames since the last line.
struct MergeRace {
    frame: u64,
    now: [u64; 7],
    said: Vec<String>,
    total: [u64; 7],
    quiet: u64,
}

static MERGE_RACE: Mutex<MergeRace> = Mutex::new(MergeRace {
    frame: 0,
    now: [0; 7],
    said: Vec::new(),
    total: [0; 7],
    quiet: 0,
});

/// With [`merge_race_on`], right before a merge writes `merged` over title
/// memory at `address` (a stretch of the copy of the title buffer `copy`:
/// start and bytes): title memory is read once more and compared with
/// `read`, what the merge read of it before. A byte that changed in
/// between and that the write-back stores with its value as first read
/// (the card did not change it) is a title byte put back to an older
/// value; one the write-back stores with the card's byte is one both
/// changed. Only bytes the write-back stores are looked at. Summed per
/// frame; a line for every frame that has any, and one every 100 frames
/// whatever it holds, so that "none" is said, not assumed.
///
/// A lower bound: a title write that lands after this read (while the
/// write-back itself runs) is not seen, nor one that wrote a byte and then
/// its old value again. Costs one more read and two compares of every
/// stretch written back, on the thread that merges.
fn merge_race(
    read: Option<&[u8]>,
    copy: (u64, u64),
    address: usize,
    merged: &[u8],
    which: &'static str,
) {
    if !merge_race_on() {
        return;
    }
    let Some(read) = read else {
        return;
    };
    let n = read.len().min(merged.len());
    let (read, merged) = (&read[..n], &merged[..n]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    word_runs(address, read, merged, |off, len| runs.push((off, len)));
    let whole = [(0, n)];
    let looked: &[(usize, usize)] = &whole;
    let mut again = vec![0u8; n];
    let (mut put_back, mut both, mut first) = (0u64, 0u64, None);
    if crate::host::read_into(address as *const u8, &mut again) {
        for &(off, len) in looked {
            for i in off..off + len {
                if again[i] == read[i] || again[i] == merged[i] {
                    continue;
                }
                if merged[i] == read[i] {
                    put_back += 1;
                    first.get_or_insert(i);
                } else {
                    both += 1;
                }
            }
        }
    }
    let frame = crate::frame::current();
    let mut race = MERGE_RACE.lock().unwrap_or_else(|e| e.into_inner());
    if race.frame != frame {
        race.quiet += 1;
        if race.now[4] > 0 || race.quiet >= 100 {
            tracing::info!(
                frame = race.frame,
                stretches = race.now[0],
                stretch_bytes = race.now[1],
                put_back = race.now[2],
                both_changed = race.now[3],
                stretches_hit = race.now[4],
                word_runs = race.now[5],
                word_run_bytes = race.now[6],
                stretches_since_start = race.total[0],
                stretch_bytes_since_start = race.total[1],
                put_back_since_start = race.total[2],
                both_changed_since_start = race.total[3],
                stretches_hit_since_start = race.total[4],
                word_runs_since_start = race.total[5],
                word_run_bytes_since_start = race.total[6],
                first = ?race.said,
                "merge race: title bytes that changed between a merge's read of title memory and its write-back of what shaders wrote, in this frame (VICTORY_MERGE_RACE=1)"
            );
            race.quiet = 0;
        }
        race.frame = frame;
        race.now = [0; 7];
        race.said.clear();
    }
    let hit = u64::from(put_back + both > 0);
    let run_bytes: u64 = runs.iter().map(|r| r.1 as u64).sum();
    let add = [
        1,
        n as u64,
        put_back,
        both,
        hit,
        runs.len() as u64,
        run_bytes,
    ];
    for (i, v) in add.iter().enumerate() {
        race.now[i] += v;
        race.total[i] += v;
    }
    if hit > 0 && race.said.len() < 8 {
        race.said.push(format!(
            "{which}: copy {:#x}+{:#x} stretch {address:#x}+{n:#x}: {put_back} put back (first at {:#x}), {both} both changed",
            copy.0,
            copy.1,
            address + first.unwrap_or(0)
        ));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!(
                    (title[at], held[at]),
                    (now[at], now[at]),
                    "the card's byte at {at}"
                );
            } else {
                assert_eq!(
                    (title[at], held[at]),
                    (title0[at], held0[at]),
                    "untouched at {at}"
                );
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    /// The relay's skip with masked pages (`crate::merge_mask`), against a
    /// byte model: a fetched byte is left to the title exactly when it is
    /// in a run not sent yet, a run sent after the fetch, a masked byte of
    /// a page not sent yet, or a masked byte of a page sent after the
    /// fetch. A masked page's unmasked bytes, and every byte of a page sent
    /// at or before the fetch, are the card's.
    #[test]
    fn masked_bytes_and_only_they_are_left_to_the_title() {
        use crate::merge_mask::{Masked, diff_mask};
        use std::sync::Arc;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        const N: usize = 3 * 4096 + 77;
        for _ in 0..200 {
            let mut skip_model = vec![false; N];
            let mark = |skip: &mut Vec<bool>, a: usize, b: usize| {
                for x in &mut skip[a..b] {
                    *x = true;
                }
            };
            let fetched_after = 5u64;
            // Runs not sent, and sent notes either side of the fetch.
            let mut dirty = Vec::new();
            let mut sent = Vec::new();
            for _ in 0..next() % 6 {
                let a = next() % N;
                let b = (a + 1 + next() % 40).min(N);
                dirty.push((a, b));
                mark(&mut skip_model, a, b);
            }
            for _ in 0..next() % 6 {
                let a = next() % N;
                let b = (a + 1 + next() % 40).min(N);
                let n = 3 + (next() % 5) as u64;
                sent.push((a, b, n));
                if n > fetched_after {
                    mark(&mut skip_model, a, b);
                }
            }
            // Masked pages at unaligned offsets, unsent or sent either side.
            let mut unsent = Vec::new();
            let mut notes = crate::sent_notes::SentNotes::default();
            for _ in 0..1 + next() % 4 {
                let at = next() % (N - 64);
                let len = 1 + next() % (N - at).min(4096);
                let old: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let mut new = old.clone();
                for (i, b) in new.iter_mut().enumerate() {
                    if (next() + i) % 3 == 0 {
                        *b ^= 1 + (next() % 255) as u8;
                    }
                }
                let (bits, _) = diff_mask(&new, &old);
                let m = Masked {
                    at,
                    len,
                    bits: Arc::new(bits),
                };
                let to_title = match next() % 3 {
                    0 => {
                        unsent.push(m);
                        true
                    }
                    1 => {
                        notes.push_masked(&[m], fetched_after + 1);
                        true
                    }
                    _ => {
                        notes.push_masked(&[m], fetched_after);
                        false
                    }
                };
                if to_title {
                    for i in 0..len {
                        if new[i] != old[i] {
                            skip_model[at + i] = true;
                        }
                    }
                }
            }
            // A stretch inside the copy, as a fetch's piece.
            let from = next() % N;
            let to = from + 1 + next() % (N - from);
            let mut skip = super::left_to_title(&dirty, &sent, fetched_after, from, to);
            super::masked_left_to_title(
                &mut skip,
                unsent.iter().filter(|m| m.touches(from, to)).cloned(),
                notes.masked_touching(fetched_after, from, to),
                from,
                to,
            );
            let mut merged = vec![false; N];
            for (a, b) in outside(from, to, skip) {
                assert!(
                    from <= a && a < b && b <= to,
                    "{a}..{b} outside {from}..{to}"
                );
                for x in &mut merged[a..b] {
                    *x = true;
                }
            }
            for i in 0..N {
                let want = (from..to).contains(&i) && !skip_model[i];
                assert_eq!(merged[i], want, "byte {i} of {from}..{to}");
            }
            // Pruned past the fetch, no masked notes are left to skip.
            notes.prune(fetched_after + 1);
            assert!(notes.masked_touching(0, 0, N).is_empty());
        }
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(
            outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]),
            vec![(12, 30), (40, 48)]
        );
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!(
            (title[8], title[9], title[20], title[50]),
            (0x77, 0x77, 0x77, 0x77)
        );
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted
            .iter()
            .filter(|s| s.2 > fetched_after)
            .map(|s| (s.0, s.1))
            .collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`, 8 by
/// default, as before; after avatarmanz 52e0c03f, whose default is 1024).
///
/// With two or three frames in the air eight buffers were the eight
/// largest, and every other snapshot was memory fresh from the kernel,
/// given back to it after (11 % of AvatarManz's submitting thread in the
/// opening, `NtAllocateVirtualMemory`, and the page faults of filling it).
/// The pool's bytes stay capped at 512 MB whatever the count ([`give_back`]).
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(8, |n| n.clamp(1, 4096))
    })
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all. What goes is given back to the kernel without the lock.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;

/// Memos a copy keeps ([`Shadow::remember`]): most copies are refreshed
/// through one or two ranges; the big windows through a few.
const MEMOS: usize = 4;

/// Ranges a copy keeps as holding nothing new ([`crate::watch::quiet`]).
const QUIETS: usize = 4;

/// A range a copy found nothing new in, and the marks before the asking
/// ([`crate::watch::quiet_mark`], `Shadow::retaken`).
#[derive(Clone, Copy)]
struct Quiet {
    from: usize,
    to: usize,
    mark: (u64, u64),
    retaken: u64,
}

/// [`crate::watch::quiet`]'s counts since the last line: ranges answered
/// from a kept one, ranges asked and kept, ranges asked that held something
/// new (or could not be told), ranges too wide to keep.
static QUIET_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`crate::watch::quiet`]'s line, per frame.
pub(crate) fn quiet_line(frames: f64) {
    if !crate::watch::quiet() {
        return;
    }
    let [kept, asked, new, wide] =
        [0, 1, 2, 3].map(|i| QUIET_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "refreshes of copies asked whether anything is new (VICTORY_QUIET=1), per frame: {kept:.0} answered from a range kept as holding nothing new, \
         {asked:.0} asked of the journal and kept, {new:.0} asked that held something new or could not be told, {wide:.0} too wide to keep"
    );
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe {
                    std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n)
                };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 4)
            .clamp(2, 6);
        WIDE_WORKERS.store(n, Ordering::Relaxed);
        for i in 0..n {
            let _ = std::thread::Builder::new()
                .name(format!("victory-wide-{i}"))
                .spawn(move || {
                    let workers = WORKERS.get().expect("made above");
                    loop {
                        let job = {
                            let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(job) = jobs.pop_front() {
                                    break job;
                                }
                                jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        crate::gating_priority::apply();
                        job();
                    }
                });
        }
    });
    workers
}

/// The kept threads [`workers`] started.
static WIDE_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `VICTORY_WAKE_FEW` (reaudit 12-01, park-wake-2026-12-01.md; on by
/// default since run 1003: wall -0.5 clear, process thread-ms -7.7;
/// `=0` off): `jobs` jobs were queued for the kept threads, so only as many
/// of them are woken (one each, at most all of them), not every one. Off:
/// all, as before.
/// A thread that wakes and finds the line empty parks again either way.
fn wake_workers(workers: &Workers, jobs: usize) {
    if crate::toggled!("VICTORY_WAKE_FEW", on) {
        for _ in 0..jobs.min(WIDE_WORKERS.load(Ordering::Relaxed).max(1)) {
            workers.more.notify_one();
        }
    } else {
        workers.more.notify_all();
    }
}

/// The job count `left` reached zero: its one waiter (the caller of
/// [`wide`] or [`wide_run_own`]) is told.
fn wake_caller(left: &std::sync::Condvar) {
    if crate::toggled!("VICTORY_WAKE_FEW", on) {
        left.notify_one();
    } else {
        left.notify_all();
    }
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let count = jobs.len();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            queue.push_back(Box::new(move || {
                {
                    budget!(WideJob);
                    job();
                }
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    wake_caller(&left.1);
                }
            }));
        }
    }
    // (This thread takes jobs too: one fewer kept thread is needed.)
    wake_workers(workers, count - 1);
    {
        budget!(WideOwn);
        loop {
            let job = workers
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front();
            match job {
                Some(job) => job(),
                None => break,
            }
        }
    }
    budget!(WideTail);
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], where the calling thread runs only `jobs`, never another
/// caller's: for a caller that holds a lock while it waits here, which a
/// job of another thread's may take (`crate::under_wide` holds a copy's
/// reference lock; the relay's merges on these threads take it). With
/// [`wide`] the waiting caller could run such a job itself and lock what it
/// holds: run 239 hung its submitting thread that way, and the title died at
/// its fatal 30 s later. The kept threads take the jobs through stand-ins in
/// the shared line; one that finds them all taken does nothing.
pub(crate) fn wide_run_own(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let n = jobs.len();
    let left = Arc::new((Mutex::new(n), std::sync::Condvar::new()));
    let mine: Arc<Mutex<std::collections::VecDeque<Job>>> = Arc::new(Mutex::new(
        jobs.into_iter()
            .map(|job| {
                let left = left.clone();
                Box::new(move || {
                    job();
                    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                    *n -= 1;
                    if *n == 0 {
                        wake_caller(&left.1);
                    }
                }) as Job
            })
            .collect(),
    ));
    let workers = workers();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 1..n {
            let mine = mine.clone();
            queue.push_back(Box::new(move || {
                let job = mine.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                if let Some(job) = job {
                    job();
                }
            }));
        }
    }
    wake_workers(workers, n - 1);
    {
        budget!(WideOwn);
        loop {
            let job = mine.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            match job {
                Some(job) => job(),
                None => break,
            }
        }
    }
    budget!(WideTail);
    let mut left_now = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *left_now > 0 {
        left_now = left.1.wait(left_now).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow
                .before
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                Some(before) => (
                    shadow.data as usize,
                    before.as_ptr() as usize,
                    shadow.start as usize,
                    from,
                    to,
                ),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    /// A caller that holds a lock and waits in `wide_run_own` never runs
    /// another thread's job that takes the same lock (run 239's hang): with
    /// the line full of such jobs it still returns, its own jobs all run.
    #[test]
    fn a_caller_holding_a_lock_runs_only_its_own_jobs() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static DONE: AtomicUsize = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let held = LOCK.lock().unwrap();
            // Another thread fills the line with jobs that take the lock.
            let flood = std::thread::spawn(|| {
                let jobs: Vec<super::Job> = (0..64)
                    .map(|_| {
                        Box::new(|| {
                            drop(LOCK.lock().unwrap_or_else(|e| e.into_inner()));
                        }) as super::Job
                    })
                    .collect();
                super::wide_run(jobs);
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            let jobs: Vec<super::Job> = (0..16)
                .map(|_| {
                    Box::new(|| {
                        DONE.fetch_add(1, Relaxed);
                    }) as super::Job
                })
                .collect();
            super::wide_run_own(jobs);
            drop(held);
            flood.join().unwrap();
            tx.send(()).unwrap();
        });
        assert!(
            rx.recv_timeout(std::time::Duration::from_secs(30)).is_ok(),
            "the caller ran a job that takes the lock it holds"
        );
        assert_eq!(DONE.load(Relaxed), 16);
    }

    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [
            0,
            1,
            1,
            4096,
            70_000,
            WIDE_JOB + 3,
            2 * WIDE_JOB + 3,
            2 * WIDE_JOB + 9,
            len,
        ];
        let copies: Vec<(usize, usize, usize)> = cuts
            .windows(2)
            .map(|w| (s + w[0], d + w[0], w[1] - w[0]))
            .collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [
            0usize,
            1,
            PIECE - 1,
            PIECE,
            3 * PIECE + 5,
            WIDE_JOB - 1,
            WIDE_JOB,
            WIDE_JOB + PIECE / 2,
            2 * WIDE_JOB + 9,
            len - 1,
        ] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [
                (0, len),
                (0, 1),
                (1, 2),
                (PIECE - 1, PIECE + 1),
                (3 * PIECE, 3 * PIECE),
                (12345, len - 1),
                (WIDE_JOB - 3, 2 * WIDE_JOB + 10),
            ] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title
        .iter_mut()
        .zip(host.iter_mut())
        .zip(old)
        .zip(mask.iter_mut())
    {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame-rate line: pages of copies in the card's memory
/// merged under flights as one masked send, and as runs
/// (`crate::merge_mask`).
static MASKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`MASKED`], taken.
pub(crate) fn masked_stats() -> [u64; 2] {
    [0, 1].map(|i| MASKED[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// `runs` (in order) with those a gap of `gap` bytes or fewer apart made
/// one run, the gap's bytes included.
fn joined_over(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, n) in runs {
        match out.last_mut() {
            Some(last) if at - (last.0 + last.1) <= gap => last.1 = at + n - last.0,
            _ => out.push((at, n)),
        }
    }
    out
}

/// The gap, in bytes, over which the title bytes put into a copy in the
/// card's memory under flights' shader writes are joined into one run
/// (`VICTORY_MERGE_GAP`, 0 to 64; 0 by default: only the bytes the title
/// changed go up, as before).
///
/// Run 219: the title rewrites some hundred pages of its big buffer a
/// frame while flights that may write that buffer are in the air, and
/// byte by byte the new content differs from the old in 38,000 runs a
/// frame (equal bytes in between, mostly zeros), far over the 512 runs a
/// submission may send, so the flights were settled twice a frame, 50 ms
/// of the submitting thread. Joined over small gaps the same pages are a
/// few runs.
///
/// What it gives up: a gap byte is equal in title memory and on the CPU
/// side of the copy, and goes up with its run. If a flight in the air
/// wrote exactly that byte on the card (a shader store within `gap` bytes
/// between two bytes the title changed in the same frame), the store is
/// overwritten with the old value, and no compare finds it. Exact (0) is
/// the default for that reason.
/// Whether a page's changed runs are noted under one lock
/// ([`Shadow::card_changed_runs`]; `VICTORY_MERGE_BATCH=0`: one lock a run,
/// as before).
fn merge_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_BATCH").is_none_or(|v| v != "0"))
}

fn merge_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_MERGE_GAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(0, |n| n.min(64))
    })
}

/// Whether a refresh of a copy in the card's memory stores and sends on
/// only the bytes that differ from the copy's CPU side
/// (`VICTORY_COPY_CHANGED`; on by default since run 600, `=0` off; flips
/// with the in-run A/B; run 600: -0.6 +-0.3 ms wall, 4 of 4).
///
/// Why: the write watch and the guards say which pages the title wrote
/// to, 4 KiB or 64 KiB at a time, not which bytes changed. A refresh
/// copied every such page into the copy's CPU side and noted all of it
/// for the card: about 78 MB a frame crossed to the card and their 64 KiB
/// pieces were hashed again there (the layer's "sync" lists, 13 to 20 ms
/// of the card a frame), for pages of which the title had changed a few
/// bytes, or had written the same bytes again. The CPU side holds what
/// the card's side holds outside the ranges shaders are writing (which a
/// refresh leaves alone), so bytes that are equal there need not go.
/// `VICTORY_COPY_MERGE` (on by default since run 605, `=0` off; flips with
/// the in-run A/B; run 605: clean 5 cycles -4.0 +-4.9 ms wall, 4 of 5, p90
/// -17.4, the card idle behind the submitting thread -6.7): a refresh
/// compares title memory with the copy's CPU side in place, 256 bytes at a
/// time (`crate::safe_copy::merge`: fault-guarded like the copies), and
/// stores and notes only the chunks that differ, with ordinary stores.
/// [`copy_changed`] read the title's bytes into a buffer first; this reads
/// them once. Run 596: 65% of the refreshes' ~43 MB a frame was already
/// equal (carded private memory 89%); run 600: of what `copy_changed` read,
/// 25% differed. For every copy, in the card's memory or not.
fn copy_merge() -> bool {
    crate::toggled!("VICTORY_COPY_MERGE", on)
}

/// [`copy_merge`]: bytes refreshed through it, bytes of them stored.
pub(crate) static COPY_MERGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn copy_changed() -> bool {
    // Flippable with the in-run A/B (was `alt`: twenty seconds each way).
    // Run 596: the refreshes store ~43 MB a frame, 65% of it (sampled, 4 KiB
    // chunks) equal to the copy's CPU side already: carded private memory
    // ~89%, carded scattered views ~46%.
    crate::toggled!("VICTORY_COPY_CHANGED", on)
}

/// Since the start, with [`copy_changed`]: bytes of title memory read,
/// bytes that went on, their stretches, and the refreshes.
static COPY_CHANGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The chunk a refresh by what differs compares at a time
/// ([`changed_chunks`]): whole chunks go on, so that the compare is the
/// machine's compare of two blocks and a refresh makes a few stretches,
/// not forty (run 254: found byte by byte, the stretches cost the
/// submitting thread more than the card gained). A chunk holds at most
/// this many equal bytes beside a changed one: four times the gap the
/// merges under flights join by, which is why this form is not used for
/// ranges a flight's shaders are writing (they never come here: a refresh
/// leaves them alone, and `Shadow::copy_stale` is given whole pages).
const COPY_CHANGED_CHUNK: usize = 256;

/// The stretches of `now` that differ from `was` (of one length), in
/// whole chunks of `chunk` bytes (the last one shorter), as (offset,
/// bytes) in order, chunks side by side made one stretch.
fn changed_chunks(now: &[u8], was: &[u8], chunk: usize) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < n {
        let len = chunk.min(n - at);
        if now[at..at + len] != was[at..at + len] {
            match out.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += len,
                _ => out.push((at, len)),
            }
        }
        at += len;
    }
    out
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
/// Whether pages our copy-back wrote are compared at their next refresh
/// instead of copied whole (`VICTORY_WRITE_BACK_DIFF=0`: copied, as
/// before).
fn diff_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_BACK_DIFF").is_none_or(|v| v != "0"))
}

/// Puts the bytes of `title` that differ into `copy` (same length);
/// returns the runs (offset, bytes) it changed.
fn diff_into(title: &[u8], copy: &mut [u8]) -> Vec<(usize, usize)> {
    let runs = changed_runs(title, copy);
    for &(o, n) in &runs {
        copy[o..o + n].copy_from_slice(&title[o..o + n]);
    }
    runs
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_chunks, changed_runs};

    #[test]
    fn changed_chunks_hold_every_changed_byte() {
        let was: Vec<u8> = (0..2000u32).map(|i| (i * 31 + 7) as u8).collect();
        for changes in [
            vec![],
            vec![0usize],
            vec![1999],
            vec![255, 256],
            vec![5, 300, 301, 1024, 1990],
        ] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x5A;
            }
            for chunk in [1usize, 64, 256, 4096] {
                let stretches = changed_chunks(&now, &was, chunk);
                let mut put = was.clone();
                for &(at, n) in &stretches {
                    assert!(at % chunk == 0 && n > 0 && at + n <= now.len());
                    put[at..at + n].copy_from_slice(&now[at..at + n]);
                }
                assert_eq!(put, now, "{changes:?} chunk {chunk}");
                // No stretch without a changed byte in each of its chunks, and none touching the next.
                assert!(stretches.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0));
                let chunks: usize = stretches.iter().map(|s| s.1.div_ceil(chunk)).sum();
                let mut changed: Vec<usize> = changes.iter().map(|c| c / chunk).collect();
                changed.dedup();
                assert_eq!(chunks, changed.len(), "{changes:?} chunk {chunk}");
            }
        }
        assert_eq!(
            changed_chunks(&[1, 2, 3], &[1, 2, 4], 256),
            [(0, 3)],
            "a last chunk shorter than the others"
        );
    }

    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(
            back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read),
            Some((5, 5))
        );
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(
            scratch.capacity() < PIECE / 2,
            "scratch of {} bytes for a stretch of 5",
            scratch.capacity()
        );

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(
            back_piece(
                &mut same,
                &old,
                &mut scratch,
                &mut mask,
                &mut runs,
                |_, _| unreachable!()
            ),
            None
        );
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(
            back_piece(
                &mut host,
                &old,
                &mut scratch,
                &mut mask,
                &mut runs,
                |_, _| false
            ),
            None
        );
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(
            back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read),
            None
        );
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(
            back_piece(
                &mut host,
                &old,
                &mut scratch,
                &mut mask,
                &mut runs,
                |_, into| into.len() == PIECE
            ),
            Some((0, PIECE))
        );
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(
            back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read),
            Some((1, 4))
        );
        assert_eq!(
            scratch,
            [20, 3, 44, 50],
            "the title's byte where both changed"
        );
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    /// Write-watched memory (no other mapping): our copy-back is written
    /// as before and the page is found written at the next refresh, which
    /// compares it with the copy (`diff_into`). A title write to the page
    /// between our copy-back and the refresh is taken, and nothing else.
    #[test]
    fn a_title_write_after_our_copy_back_is_taken_by_the_compare() {
        use crate::watch::{PAGE, WriteBack, write_back, writes};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: a fresh write-watched page, kept (see the end).
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        // The copy took the page (zeros); the kernel's bits are cleared.
        let _ = writes(p, p + PAGE, false);
        let mut copy = vec![0u8; PAGE];
        // Our copy-back: the copy holds the merged bytes, title memory
        // gets them.
        copy[100..112].copy_from_slice(b"from the GPU");
        assert_eq!(write_back(p + 100, &copy[100..112]), WriteBack::Plain);
        // The title writes the page before the refresh.
        // SAFETY: our committed page.
        unsafe { ((p + 5000) as *mut u8).write_volatile(7) };
        let (_, written) = writes(p, p + PAGE, false).expect("write-watched");
        assert!(
            written.iter().any(|w| w.0 == p / PAGE),
            "the page is found written"
        );
        let mut title = vec![0u8; PAGE];
        assert!(crate::host::read_into(p as *const u8, &mut title));
        let runs = super::diff_into(&title, &mut copy);
        assert_eq!(runs, [(5000, 1)], "only the title's byte is copied");
        assert_eq!(copy, title);
        // The page stays allocated: the journal keeps its pages for good,
        // and a later test's fresh allocation at this address would find
        // it written.
    }

    /// The runs are the ones a walk byte by byte finds, for lengths around
    /// the steps of eight and sixty-four the compare takes, and for bytes
    /// that differ one here and there, in stretches, and nearly everywhere.
    #[test]
    fn changed_runs_are_the_ones_a_walk_byte_by_byte_finds() {
        let by_bytes = |now: &[u8], was: &[u8]| {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for i in 0..now.len().min(was.len()) {
                if now[i] != was[i] {
                    match runs.last_mut() {
                        Some(last) if last.0 + last.1 == i => last.1 += 1,
                        _ => runs.push((i, 1)),
                    }
                }
            }
            runs
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..20_000u32 {
            let n = match case % 4 {
                0 => (next() % 20) as usize,
                1 => 56 + (next() % 20) as usize,
                2 => 120 + (next() % 20) as usize,
                _ => (next() % 700) as usize,
            };
            let was: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut now = was.clone();
            // One byte in `rarity` differs; some cases also get a stretch
            // that differs throughout, and some differ nearly everywhere.
            let rarity = [1, 2, 3, 9, 40, 300][(next() % 6) as usize];
            for b in now.iter_mut() {
                if next() % rarity == 0 {
                    *b ^= 1 + (next() % 255) as u8;
                }
            }
            if n > 0 && next() % 3 == 0 {
                let from = (next() as usize) % n;
                let to = (from + (next() % 90) as usize).min(n);
                for b in &mut now[from..to] {
                    *b = !*b;
                }
            }
            // (A byte may also keep a zero difference inside a stretch.)
            assert_eq!(
                changed_runs(&now, &was),
                by_bytes(&now, &was),
                "case {case}, {n} bytes"
            );
        }
        // Slices of unlike lengths: the shorter one's bytes.
        assert_eq!(
            changed_runs(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 2, 0]),
            vec![(2, 1)]
        );
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [
            vec![],
            vec![0],
            vec![299],
            vec![7, 8, 9],
            vec![7, 9],
            vec![
                15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299,
            ],
        ] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(
                runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0),
                "{changes:?}"
            );
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        #[cfg(windows)]
        crate::c4table::untrack(self.start, self.len);
        #[cfg(windows)]
        self.note_gone();
        // Lazy copy-back (R7): the pages this copy owns come back while its
        // card buffer is still there.
        if crate::owner::on() {
            crate::lazy_back::dropped(self.id);
        }
        if self.place.is_some() {
            #[cfg(windows)]
            if self.is_table() {
                crate::s31::copy_gone(self.id, (self.start / crate::c4table::TILE) as u32);
            }
            // Never counted with the copies (`Shadow::placed`).
            if !self.is_table() {
                crate::inplace::gone(self.window, self.len);
            }
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.uploaded != 0 {
            WINDOW_CARD_BYTES.fetch_sub(self.uploaded, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                // Counted with the bytes below `start` (`Shadow::bias`).
                CARD_BYTES[0].fetch_sub(card.size + self.bias, Ordering::Relaxed);
            }
            if card
                .before
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
            {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    pieces_in(start, from, to, PIECE)
}

/// [`pieces_of`] with pieces of `unit` bytes.
fn pieces_in(start: usize, from: usize, to: usize, unit: usize) -> std::ops::Range<usize> {
    let first = start / unit;
    (start + from) / unit - first..(start + to - 1) / unit - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    piece_in(start, len, piece, PIECE)
}

/// [`piece_at`] with pieces of `unit` bytes.
fn piece_in(start: usize, len: usize, piece: usize, unit: usize) -> (usize, usize) {
    let first = start / unit;
    let lo = ((first + piece) * unit).saturating_sub(start);
    let hi = ((first + piece + 1) * unit - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [
            0usize,
            1,
            4096,
            PIECE - 1,
            PIECE,
            PIECE + 77,
            5 * PIECE + 12345,
        ] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(
    base: usize,
    copied: &[u64],
    a: usize,
    e: usize,
    written: &[(usize, u64)],
) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    /// A refresh widened to whole pages (`VICTORY_REFRESH_WHOLE_PAGES`)
    /// takes every page it touches whole, and nothing outside the copy.
    #[test]
    fn a_refresh_grows_to_the_whole_pages_it_touches_within_the_copy() {
        let at = |page: usize| page * PAGE;
        // Inside one page; across two; already whole.
        assert_eq!(
            whole_pages_of(at(5) + 64, at(5) + 80, at(4), at(9)),
            (at(5), at(6))
        );
        assert_eq!(
            whole_pages_of(at(5) + 64, at(6) + 1, at(4), at(9)),
            (at(5), at(7))
        );
        assert_eq!(whole_pages_of(at(5), at(7), at(4), at(9)), (at(5), at(7)));
        // A copy that starts and ends inside pages: cut to it.
        let (start, end) = (at(4) + 100, at(6) + 200);
        assert_eq!(
            whole_pages_of(at(4) + 300, at(4) + 400, start, end),
            (start, at(5))
        );
        assert_eq!(
            whole_pages_of(at(6) + 10, at(6) + 20, start, end),
            (at(6), end)
        );
        // Near the address space's end: no overflow.
        let top = usize::MAX / PAGE * PAGE;
        assert_eq!(
            whole_pages_of(top + 8, top + 16, top, usize::MAX),
            (top, usize::MAX)
        );
    }

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(
            stale_pages_in(base, &copied, at(0x100), at(0x104), &written),
            [0x101, 0x102]
        );
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(
            stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]),
            [0x101]
        );
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [
        LET_GO[0].load(Ordering::Relaxed),
        LET_GO[1].load(Ordering::Relaxed),
        asked,
    ]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle = |s: &Arc<Shadow>| {
            Arc::strong_count(s) == 1
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
        };
        let keys: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| idle(s))
            .map(|(key, _)| *key)
            .collect();
        // Counted before they leave the table, with its lock held, and
        // each looked at AGAIN after the count ([`TABLES_CHANGED`]): a
        // thread that took one from its own memory of asks before the
        // count moved holds it by now, and it stays.
        if !keys.is_empty() {
            tables_changed(Changed::LetGo);
        }
        let mut gone = Vec::new();
        for key in keys {
            if map.get(&key).is_some_and(&idle) {
                gone.extend(map.remove(&key));
            }
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot",
                bytes >> 10
            )
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (
            pool.len() as u64,
            pool.iter().map(|v| v.capacity() as u64).sum::<u64>(),
        )
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        #[cfg(windows)]
        if let Some(va) = self.table_va(address) {
            return va;
        }
        self.gpu + (address - self.start)
    }

    /// C4-3: the page table's address of `address`, while shaders read the
    /// copy through it (`crate::c4read`).
    #[cfg(windows)]
    fn table_va(&self, address: u64) -> Option<u64> {
        self.card.as_ref()?.c4.as_ref()?.table_va(address)
    }

    /// The GPU address [`Shadow::gpu`]'s are offsets from, as the buffer's
    /// own start is: `gpu(a) - buffer_va()` is `a`'s offset in `buffer`.
    pub(crate) fn buffer_va(&self) -> u64 {
        #[cfg(windows)]
        if let Some(va) = self.table_va(self.start) {
            return va - self.bias;
        }
        // S3.1: addresses are the table's, offsets the own buffer's.
        if let Some((None, bias)) = &self.place {
            return self.gpu - bias;
        }
        // SAFETY: a live buffer.
        unsafe { self.buffer.GetGPUVirtualAddress() }
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Diagnostics (`record_roots`' copy check): 0 the title's memory in
    /// place (with `VICTORY_VRAM_HOME`, the card's), 1 a card copy held in
    /// the C4 table, 2 a card copy out of it, 3 a copy in the PC's memory.
    #[cfg(all(windows, feature = "diagnostics"))]
    pub(crate) fn kind(&self) -> usize {
        if self.place.is_some() {
            0
        } else if self.table_va(self.start).is_some() {
            1
        } else if self.card.is_some() {
            2
        } else {
            3
        }
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Where shaders see the copy, and its size (diagnostics: the timing
    /// run's notes): the card's memory, or the PC's (a window outside
    /// buffers, a title buffer's copy, the title's own memory in place).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn placement(&self) -> String {
        let at = if self.place.is_some() {
            "pc in place"
        } else if self.card.is_some() {
            "card"
        } else if self.window {
            "pc window"
        } else {
            "pc buffer"
        };
        format!("{at} {} KiB", self.len >> 10)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1) + self.bias
    }

    /// The offset in the copy's buffers (card side and CPU side) of the
    /// copy's own offset `off` (from `start`): `off` plus [`Shadow::bias`].
    /// Every offset handed to Direct3D for those buffers goes through it.
    pub(crate) fn res(&self, off: u64) -> u64 {
        off + self.bias
    }

    /// The GPU address of the card side's (or the only buffer's) offset
    /// `res(0)`: where the copy's own offset 0 is, for passes that take
    /// offsets from `start` (hashes, compares).
    pub(crate) fn res_va(&self) -> u64 {
        // SAFETY: a live buffer.
        unsafe { self.buffer.GetGPUVirtualAddress() + self.bias }
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || {
            format!("title memory {start:#x}+{len:#x} in place")
        });
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((Some(placed.heap), placed.bias));
        shadow
    }

    /// S3.1 (`crate::s31`): title memory `[start, start + len)`, all of it
    /// section views, on the C4 table: shaders reach a title address at the
    /// table's address plus it, on the tile of the physical page it shows.
    /// Nothing is copied by the copy; pages are named to the card as they
    /// are asked for ([`find`]) and pushed by `crate::s31`.
    #[cfg(windows)]
    fn tabled(start: u64, len: u64, window: bool) -> Option<Shadow> {
        if !crate::s31::on() {
            return None;
        }
        crate::s31::home_class_seen(start);
        // The moved class (stage 3 §5b): all of it on the table, whatever
        // writes it; one that cannot be is counted on the old path.
        let class = crate::s31::in_class(start);
        let off = |why: &str| {
            if class {
                crate::s31::class_off(0, 1);
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        "stage 3 class 0x2404: a copy left on the old path ({why}): {start:#x}+{len:#x}"
                    );
                }
            }
            None
        };
        if start.checked_add(len)? > crate::c4table::SPAN {
            return off("above the table");
        }
        // Pages shaders were declared to write stay on today's path.
        if !class && (crate::s31::refused(start, len) || crate::s31::full()) {
            return None;
        }
        if matches!(
            crate::inplace::cover(start as usize, len as usize),
            crate::inplace::Cover::None | crate::inplace::Cover::Holes
        ) {
            return off("not all section views");
        }
        // Across a 4 GiB line (two of the table's parts): no one table
        // address, so it stays on today's path (counted).
        if !crate::c4table::one_part(start, len) {
            crate::c4read::tabled_across();
            return off("across a 4 GiB line");
        }
        let host = host()?;
        let va = crate::c4read::table_va_of(&host.device, start)?;
        // Its own buffer on the same tiles, from the 64 KiB line below: views
        // and barriers go on it; GPU addresses are the table's (its part's).
        let bias = start % crate::c4table::TILE;
        let first = (start / crate::c4table::TILE) as u32;
        let tiles = (bias + len).div_ceil(crate::c4table::TILE) as u32;
        let own = crate::c4read::reserved_buffer(&host.device, tiles)?;
        crate::host::name(&own, || {
            format!("title memory {start:#x}+{len:#x} on the C4 table (S3.1)")
        });
        let mut shadow = Shadow::new(own.clone(), start as *mut u8, va, start, len);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((None, bias));
        crate::s31::copy_made(shadow.id, first, tiles, &own);
        crate::s31::placed(class);
        shadow.class.store(class, Ordering::Relaxed);
        Some(shadow)
    }

    /// Whether the copy is stage 3's moved class on the table.
    pub(crate) fn is_class(&self) -> bool {
        self.class.load(Ordering::Relaxed)
    }

    /// Whether the copy is title memory in place on a heap opened on it
    /// (`vram_home`'s arenas, `crate::inplace`), not a copy.
    pub(crate) fn is_placed(&self) -> bool {
        matches!(self.place, Some((Some(_), _)))
    }

    /// Whether the copy is S3.1's placement on the table.
    pub(crate) fn is_table(&self) -> bool {
        self.place.as_ref().is_some_and(|p| p.0.is_none())
    }

    /// Notes the card side's staging buffer made (`crate::hang_ring`).
    #[cfg(windows)]
    fn note_staging(&self) {
        if let Some(card) = &self.card {
            // SAFETY: a live buffer.
            let gpu = unsafe { card.staging.GetGPUVirtualAddress() };
            let bytes = card.size;
            crate::hang_ring::note(
                true,
                crate::hang_ring::Kind::Staging,
                gpu,
                windows::core::Interface::as_raw(&card.staging) as usize,
                bytes,
                self.start,
            );
        }
    }

    /// Notes the copy's buffers let go (`crate::hang_ring`): the last
    /// reference is going, so they go once nothing else holds them.
    #[cfg(windows)]
    fn note_gone(&self) {
        if !crate::hang_ring::on() {
            return;
        }
        crate::hang_ring::note(
            false,
            crate::hang_ring::Kind::Copy,
            self.gpu,
            windows::core::Interface::as_raw(&self.buffer) as usize,
            self.len,
            self.start,
        );
        if let Some(card) = &self.card {
            // SAFETY: a live buffer.
            let gpu = unsafe { card.staging.GetGPUVirtualAddress() };
            let bytes = card.size;
            crate::hang_ring::note(
                false,
                crate::hang_ring::Kind::Staging,
                gpu,
                windows::core::Interface::as_raw(&card.staging) as usize,
                bytes,
                self.start,
            );
        }
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    #[track_caller]
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        budget!(RecordRefresh);
        crate::writeback::refreshed(address, len, std::panic::Location::caller());
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_NOTE);
        let len = self.refresh_len(address, len);
        // S3.1: what a list binds is named to the card, with its length.
        #[cfg(windows)]
        if self.is_table() {
            crate::s31::refreshed(self.start, self.len, address, len);
        }
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of a refresh of `len` bytes at `address`: no further than
    /// the copy's end.
    pub(crate) fn refresh_len(&self, address: u64, len: u64) -> u64 {
        len.min(self.start + self.len - address)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        #[cfg(windows)]
        crate::c4table::track(start, len);
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        #[cfg(windows)]
        crate::hang_ring::note(
            true,
            crate::hang_ring::Kind::Copy,
            gpu,
            windows::core::Interface::as_raw(&buffer) as usize,
            len,
            start,
        );
        Shadow {
            // SAFETY: a live buffer.
            desc: unsafe { buffer.GetDesc() },
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            merged: Mutex::default(),
            watched: AtomicU8::new(0),
            memo: Mutex::default(),
            quiet: Mutex::default(),
            retaken: AtomicU64::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            kept: Mutex::default(),
            #[cfg(feature = "diagnostics")]
            partial: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            uploaded: 0,
            flight_slot: std::sync::atomic::AtomicU64::new(0),
            place: None,
            bias: 0,
            r1: AtomicU8::new(R1_OLD),
            unsynced: Mutex::new(None),
            class: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Diagnostics: the copy's class for [`CLASS_COST`].
    #[cfg(feature = "diagnostics")]
    fn cost_class(&self) -> usize {
        if self.r1_on() {
            return 0;
        }
        let in_table = self
            .card
            .as_ref()
            .and_then(|c| c.c4.as_ref())
            .is_some_and(crate::c4read::Backing::in_table);
        if in_table {
            1
        } else if self.window {
            2
        } else {
            match &self.card {
                None if self.len < 64 << 10 => 3,
                None => 4,
                Some(c) if c.c4.is_none() => 5,
                Some(_) => 6,
            }
        }
    }

    /// Whether R1 takes this copy's bytes now.
    pub(crate) fn r1_on(&self) -> bool {
        self.r1.load(Ordering::Acquire) == R1_ON
    }

    /// Tests: the copy's R1 state (0 old, 1 R1, 2 never).
    #[cfg(test)]
    pub(crate) fn r1_state(&self) -> u8 {
        self.r1.load(Ordering::Acquire)
    }

    /// R1: whether the table holds this copy (and so R1 may take it).
    #[cfg(windows)]
    fn r1_eligible(&self) -> bool {
        self.place.is_none()
            && self
                .card
                .as_ref()
                .and_then(|c| c.c4.as_ref())
                .is_some_and(crate::c4read::Backing::in_table)
    }

    /// R1, at a refresh's start: moves the copy into R1 or out of it as the
    /// switch says.
    #[cfg(windows)]
    fn r1_follow(&self) {
        let state = self.r1.load(Ordering::Acquire);
        if state == R1_NEVER {
            return;
        }
        let want = r1_switch() && self.r1_eligible();
        match (state, want) {
            (R1_OLD, true) => {
                if self
                    .r1
                    .compare_exchange(R1_OLD, R1_ON, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    // Every page looked at once: writes before now were not
                    // marked for this copy.
                    crate::r1dirty::mark_range(
                        self.start as usize / PAGE,
                        (self.start + self.len).div_ceil(PAGE as u64) as usize,
                    );
                    R1_MOVES[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            (R1_ON, false) => self.r1_leave(R1_OLD, false),
            _ => {}
        }
    }

    /// R1: the copy leaves R1 for `to`. Every page R1 may have taken has a
    /// CPU side older than the card's: marked to be copied whole, or, with
    /// `now`, copied whole here (with what is marked from an earlier leave).
    #[cfg(windows)]
    fn r1_leave(&self, to: u8, now: bool) {
        let _copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let was = self.r1.swap(to, Ordering::AcqRel);
        let mut unsynced = self.unsynced.lock().unwrap_or_else(|e| e.into_inner());
        if was == R1_ON {
            R1_MOVES[1].fetch_add(1, Ordering::Relaxed);
            let pages =
                (self.start + self.len).div_ceil(PAGE as u64) as usize - self.start as usize / PAGE;
            *unsynced = Some((vec![true; pages], pages));
        }
        if !now {
            return;
        }
        let Some((marks, _)) = unsynced.take() else {
            return;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let mut i = 0;
        while i < marks.len() {
            if !marks[i] {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < marks.len() && marks[j] {
                j += 1;
            }
            let (a, b) = (((base + i) * PAGE).max(start), ((base + j) * PAGE).min(end));
            if a < b {
                self.copy_plain(a, b);
                R1_MOVES[2].fetch_add((b - a) as u64, Ordering::Relaxed);
            }
            i = j;
        }
    }

    /// Title memory `[from, to)` (inside the buffer) copied into the CPU
    /// side whole, with no compare, and noted for snapshots and the card.
    fn copy_plain(&self, from: usize, to: usize) {
        let start = self.start as usize;
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
    }

    /// R1: `[from, to)` (inside the buffer) where pages R1 left are: those
    /// copied whole ([`Shadow::copy_plain`], unmarked where the whole page
    /// is), the rest as usual. False with nothing done if none is marked.
    #[track_caller]
    fn copy_unsynced(&self, from: usize, to: usize) -> bool {
        let mut unsynced = self.unsynced.lock().unwrap_or_else(|e| e.into_inner());
        let Some((marks, left)) = unsynced.as_mut() else {
            return false;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let mut plain: Vec<(usize, usize)> = Vec::new();
        let mut rest: Vec<(usize, usize)> = Vec::new();
        for page in from / PAGE..=(to - 1) / PAGE {
            let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            let i = page - base;
            let out = if marks[i] {
                // Whole (as far as the copy goes): unmarked.
                if a == (page * PAGE).max(start) && b == ((page + 1) * PAGE).min(end) {
                    marks[i] = false;
                    *left -= 1;
                }
                &mut plain
            } else {
                &mut rest
            };
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        if *left == 0 {
            *unsynced = None;
        }
        drop(unsynced);
        for (a, b) in plain {
            self.copy_plain(a, b);
            R1_MOVES[2].fetch_add((b - a) as u64, Ordering::Relaxed);
        }
        for (a, b) in rest {
            self.copy_old(a, b);
        }
        true
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::poolcensus::gpu_wrote(address as usize, len.min(self.left(address)) as usize);
        // (in place too: a clamp hoisted before the list would not see it)
        crate::indirect_hoist::written(list);
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            // S3.1: pushes leave those bytes out (mixed pages).
            #[cfg(windows)]
            if self.is_table() {
                let len = len.min(self.left(address));
                // The moved class: pages pushed whole and claimed whole,
                // staying on the table whatever writes them, so its declared
                // ranges are not S3.1's to keep (run 837: 10,200 a frame, most
                // of the flush on the submitting thread).
                // (`VICTORY_S3_CLASS_RANGES=1`: kept as before, for an A/B.)
                if !self.class.load(Ordering::Relaxed) || crate::toggled!("VICTORY_S3_CLASS_RANGES")
                {
                    crate::s31::gpu_wrote(address, len);
                    // S3.1 is for copies shaders only read: this one leaves
                    // the table at the next flush, and its pages stay off it.
                    let (start, all) = self.span();
                    crate::s31::written_off(start, all);
                }
                // Declared, for lazy copy-back from the tiles
                // (`crate::host`'s `claim_table`); never the eager way.
                list.defer_gpu_write(self, address as usize, len as usize);
                return;
            }
            // Home memory (`crate::vram_home::declare`): the flight's writes
            // all the same, for the CPU's reads of it to wait for.
            #[cfg(windows)]
            if crate::vram_home::declare() && crate::vram_home::inside(address as usize, 1) {
                let len = len.min(self.left(address));
                list.home_written(address as usize, len as usize);
            }
            return;
        }
        #[cfg(windows)]
        if self.r1.load(Ordering::Acquire) != R1_NEVER {
            self.r1_leave(R1_NEVER, true);
        }
        let len = len.min(self.left(address));
        #[cfg(windows)]
        if crate::writeback::skip_declared(address as usize, len as usize) {
            return;
        }
        crate::hints::declared(address as usize, len as usize);
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_SNAPSHOT);
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts
            .iter()
            .map(|&(from, to)| to.saturating_sub(from))
            .sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.data.add(lo),
                            snapshot.as_mut_ptr().add(lo),
                            hi - lo,
                        );
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(
                parts
                    .into_iter()
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (data + from, snapshot + from, to - from)),
            );
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(
                        self.data.add(from),
                        snapshot.as_mut_ptr().add(from),
                        to - from,
                    );
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(
        &self,
        address: usize,
        len: usize,
        found: Option<Vec<(usize, usize)>>,
    ) -> usize {
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_BACK);
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before =
                unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| {
                    crate::host::read_into((start + at + first) as *const u8, title)
                };
                let Some((first, n)) =
                    back_piece(host, old, &mut title, &mut mask, &mut runs, read)
                else {
                    continue;
                };
                let at = at + first;
                crate::host::shaders_write(start + at, &title[..n.min(title.len())]);
                // Only the GPU's bytes (upstream #2009): the rest of the
                // stretch is the title's as read, and a title write landing
                // there since stays. Each run goes back as recopy's write
                // back does (the copy holds these bytes).
                for &(off, len) in &runs {
                    self.write_back(at + off, &title[off..off + len], true);
                    written += len;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::BackSyncUs,
                syncing.elapsed().as_micros() as u64,
            );
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::write_sites::compared(self.start as usize + from, self.start as usize + to);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(
        &self,
        at: usize,
        n: usize,
        now: &mut Vec<u8>,
        title: &mut Vec<u8>,
    ) -> usize {
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_RELAY);
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Who touched the page since its last store is looked at before our
        // own read of it (`VICTORY_BACK_READS`): counted only.
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::MERGE, self.id);
        #[cfg(feature = "diagnostics")]
        crate::backreads::before(start + at);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = merge_race_on().then(|| title.clone());
        if !merge_piece(now, held, title) {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            #[cfg(feature = "diagnostics")]
            crate::backreads::stored(self.id, (self.start, self.len), start + at, n, true);
            return n;
        }
        merge_race(
            as_read.as_deref(),
            (self.start, self.len),
            start + at,
            &title[..],
            "pc relay",
        );
        self.write_back(at, title, false);
        n
    }

    /// With `crate::inplace::back_own` (`VICTORY_BACK_OWN_VIEW=1`): stores
    /// what a merge made of title memory `[at, at + bytes.len())` (inside
    /// one 64 KiB page, as every merged stretch is) through a view of our
    /// own, tells the journal, and notes the page current for this copy if
    /// it was current before: the copy holds the same bytes (the merge put
    /// them into both), so the next refresh need not take the page again.
    /// The guards are not touched: a title write to the page still faults
    /// and is reported at a later asking, which every copy then takes,
    /// this one too. False with nothing done if the switch is off or the
    /// memory cannot be written that way (the caller writes as before).
    fn put_back_own(&self, at: usize, bytes: &[u8]) -> bool {
        /// Since the start: stretches and bytes stored this way, pages
        /// noted current for their copy, stretches written the old way;
        /// and with `VICTORY_BACK_OWN_CHECK=1`: stores the title's own
        /// address did not show afterwards, pages noted current whose
        /// CPU side in the copy differs from title memory, and those of
        /// them whose guard was clean (a hole in the rule: a title write
        /// on its way leaves the guard open).
        static OWN_WRITES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *CHECK
            .get_or_init(|| std::env::var_os("VICTORY_BACK_OWN_CHECK").is_some_and(|v| v == "1"));
        if !crate::inplace::back_own() {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        crate::readback_probe::overwriting(at, bytes.len());
        let Some(shown) = crate::inplace::write_own(at, bytes) else {
            OWN_WRITES[3].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        #[cfg(feature = "diagnostics")]
        {
            crate::readback_probe::copied_back(at, bytes.len(), self.len);
            crate::hints::changed(at, bytes.len());
        }
        if check {
            // The title's own address must show what went in through ours.
            let mut back = vec![0u8; bytes.len()];
            if crate::host::read_into(at as *const u8, &mut back) && back != bytes {
                OWN_WRITES[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        let page = at / PAGE;
        let others: Vec<usize> = shown
            .iter()
            .map(|&a| a / PAGE)
            .filter(|&p| p != page)
            .collect();
        let (before, now) = crate::watch::wrote_own(page, &others);
        // A placed texture there changed with no descriptor written (what
        // `crate::watch::writing` tells the texture table on the old way).
        crate::descriptor::host::remapped(at, bytes.len());
        let base = self.start as usize / PAGE;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(taken) = page.checked_sub(base).and_then(|i| copied.get_mut(i))
                && *taken != 0
                && *taken >= before
            {
                *taken = (*taken).max(now);
                OWN_WRITES[2].fetch_add(1, Ordering::Relaxed);
                // A copy in the card's memory only: its CPU side is never
                // written by the card, so it must equal title memory now.
                if check && self.card.is_some() {
                    let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                    let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                    if lo < hi {
                        let mut title = vec![0u8; hi - lo];
                        // SAFETY: inside the copy's mapping; read only.
                        let held = unsafe {
                            std::slice::from_raw_parts(
                                self.data.add(lo - start).cast_const(),
                                hi - lo,
                            )
                        };
                        if crate::host::read_into(lo as *const u8, &mut title) && title != held {
                            OWN_WRITES[5].fetch_add(1, Ordering::Relaxed);
                            if crate::watch::clean(page) {
                                OWN_WRITES[6].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        OWN_WRITES[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let n = OWN_WRITES[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n % 16384 == 0 {
            tracing::info!(
                "what shaders wrote, stored through views of our own (VICTORY_BACK_OWN_VIEW=1), since the start: {n} stretches {} MB, {} pages noted current for the copy that wrote them (not copied in again), {} stretches written the old way; with VICTORY_BACK_OWN_CHECK=1: {} stores the title's address did not show, {} pages noted current whose CPU side differs from title memory, {} of those with the guard clean",
                OWN_WRITES[1].load(Ordering::Relaxed) >> 20,
                OWN_WRITES[2].load(Ordering::Relaxed),
                OWN_WRITES[3].load(Ordering::Relaxed),
                OWN_WRITES[4].load(Ordering::Relaxed),
                OWN_WRITES[5].load(Ordering::Relaxed),
                OWN_WRITES[6].load(Ordering::Relaxed)
            );
        }
        true
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| slice_cut(start, from, to, threads, i);
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self
                .flights
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    /// [`Shadow::flight_slot`].
    pub(crate) fn flight_slot(&self) -> &std::sync::atomic::AtomicU64 {
        &self.flight_slot
    }

    pub(crate) fn writes_pending(&self) -> bool {
        !self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter()
            .any(|(a, e)| match crate::watch::asked(a, e) {
                Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
                None => true,
            })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_MERGE);
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::UNDER, self.id);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            #[cfg(feature = "diagnostics")]
            self.stale_settle(crate::stale_diag::NOT_WATCHED, busy[0], &[], 0);
            return true;
        }
        let base = start / PAGE;
        let mut title_buf = vec![0u8; PAGE];
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let asked = {
                budget!(MergeAsk);
                crate::watch::writes(a, e, true)
            };
            let Some((now, written)) = asked else {
                #[cfg(feature = "diagnostics")]
                self.stale_settle(crate::stale_diag::NO_ANSWER, (a, e), &[], 0);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            #[cfg(feature = "diagnostics")]
            let all = stale.clone();
            // `VICTORY_UNDER_WIDE`: a card copy's pages read and compared
            // on the helper threads first, under the reference's lock held
            // for all of them (`crate::under_wide`).
            let mut wide = (crate::under_wide::on()
                && self.card.is_some()
                && crate::merge_mask::on()
                && stale.len() >= 2)
                .then(|| {
                    let lock = self.merge_hold(stale.iter().copied(), BY_WORKER);
                    let pages = stale
                        .iter()
                        .map(|&page| (page, (page * PAGE).max(a), ((page + 1) * PAGE).min(e)))
                        .filter(|&(_, lo, hi)| lo < hi)
                        .map(|(page, lo, hi)| crate::under_wide::Page {
                            page,
                            title: lo,
                            len: hi - lo,
                            // SAFETY: inside the mapping of the copy's CPU side.
                            held: unsafe { self.data.add(lo - start) } as usize,
                        })
                        .collect();
                    (lock, crate::under_wide::compare(pages))
                });
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let compared = wide
                    .as_mut()
                    .map(|(_, pages)| pages.remove(&page).flatten());
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread ([`relay`]) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                // (Held already for the batch with `VICTORY_UNDER_WIDE`.)
                let mut before = wide.is_none().then(|| self.merge_hold([page], BY_WORKER));
                #[cfg(feature = "diagnostics")]
                let compare = crate::budget::span(crate::budget::K::MergeCompare);
                // A page that is not there is left as it is, and looked at
                // again next time.
                let (title, mask): (&[u8], _) = match compared {
                    Some(Some((ref t, ref bits, count))) => (&t[..n], Some((bits.clone(), count))),
                    Some(None) => continue,
                    None => {
                        let title = &mut title_buf[..n];
                        if !crate::host::read_into(lo as *const u8, title) {
                            continue;
                        }
                        (title, None)
                    }
                };
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                let opener = crate::stale_diag::merged(page);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    // With masked pages: one compare into a mask, and a
                    // page of many runs goes as that mask.
                    let runs = if crate::merge_mask::on() {
                        let (bits, count) = match mask {
                            Some(mask) => mask,
                            None if crate::under_wide::on() => {
                                crate::under_wide::diff_mask(title, held)
                            }
                            None => crate::merge_mask::diff_mask(title, held),
                        };
                        if count > crate::merge_mask::LEAST_RUNS && merge_gap() == 0 {
                            #[cfg(feature = "diagnostics")]
                            drop(compare);
                            let page_mask = crate::merge_mask::Masked {
                                at,
                                len: n,
                                bits: Arc::new(bits),
                            };
                            let bytes = page_mask.count();
                            {
                                budget!(MergeNote);
                                // Its other bytes are the title's already.
                                held.copy_from_slice(title);
                                self.card_masked(page_mask);
                            }
                            *runs_left = runs_left.saturating_sub(1);
                            MERGED[1].fetch_add(count as u64, Ordering::Relaxed);
                            MERGED[2].fetch_add(bytes as u64, Ordering::Relaxed);
                            MASKED[0].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            crate::stale_diag::merged_runs(opener, count, true);
                            drop(before);
                            if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                                let mut copied =
                                    self.copied.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(at) = copied.get_mut(page - base) {
                                    self.retake(*at, now);
                                    *at = now;
                                }
                            }
                            continue;
                        }
                        joined_over(crate::merge_mask::runs_in(&bits, 0, n), merge_gap())
                    } else {
                        joined_over(changed_runs(title, held), merge_gap())
                    };
                    #[cfg(feature = "diagnostics")]
                    drop(compare);
                    MASKED[1].fetch_add(1, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    crate::stale_diag::merged_runs(opener, runs.len(), false);
                    if runs.len() > *runs_left {
                        #[cfg(feature = "diagnostics")]
                        self.stale_settle(crate::stale_diag::RUNS_OUT, (a, e), &all, runs.len());
                        return true;
                    }
                    *runs_left -= runs.len();
                    budget!(MergeNote);
                    let mut bytes = 0;
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        bytes += m;
                    }
                    if merge_batch() {
                        self.card_changed_runs(at, &runs);
                    } else {
                        for &(r, m) in &runs {
                            self.card_changed(at + r, at + r + m);
                        }
                    }
                    MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    MERGED[2].fetch_add(bytes as u64, Ordering::Relaxed);
                } else {
                    let Some(snapshot) = before.as_mut().and_then(|b| b.snapshot()) else {
                        #[cfg(feature = "diagnostics")]
                        self.stale_settle(crate::stale_diag::NO_SNAPSHOT, (a, e), &all, 0);
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held =
                        unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                title.as_ptr().add(r),
                                self.data.add(at + r),
                                m,
                            )
                        };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        self.retake(*at, now);
                        *at = now;
                    }
                }
            }
        }
        false
    }

    /// The merge lock of title pages `pages` (numbers) for `who`: the
    /// copy's one lock (`before`'s), or with [`merge_stripes`] on a copy in
    /// the card's memory the locks of those pages, in order. Two merges
    /// that touch the same page take the same lock either way.
    fn merge_hold(&self, pages: impl IntoIterator<Item = usize>, who: usize) -> MergeHold<'_> {
        if let Some(card) = &self.card
            && !card.stripes.is_empty()
        {
            let mut stripes: Vec<usize> = pages
                .into_iter()
                .map(|page| page % card.stripes.len())
                .collect();
            stripes.sort_unstable();
            stripes.dedup();
            return MergeHold::Pages(
                stripes
                    .into_iter()
                    .map(|i| merge_locked(&card.stripes[i], who))
                    .collect(),
            );
        }
        MergeHold::Whole(merge_locked(&self.before, who))
    }

    /// Diagnostics: [`Shadow::merge_under_writes`] gives up on `busy`.
    #[cfg(feature = "diagnostics")]
    fn stale_settle(&self, why: usize, busy: (usize, usize), pages: &[usize], runs: usize) {
        crate::stale_diag::settle(
            why,
            (self.start as usize, self.len as usize),
            self.card.is_some(),
            self.watched.load(Ordering::Relaxed),
            busy,
            pages,
            runs,
        );
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        #[cfg(windows)]
        self.r1_follow();
        #[cfg(feature = "diagnostics")]
        let _cost = ClassCost::new(self, K_UPDATE);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        #[cfg(feature = "diagnostics")]
        if from < to {
            crate::hints::refreshed(from, to - from, self.cost_class());
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::poolcensus::referenced(from, to.saturating_sub(from));
        #[cfg(windows)]
        if from < to
            && self.r1_on()
            && r1_drain()
            && self.watched.load(Ordering::Relaxed) == 1
            && let Some(bytes) = self.r1_update(from, to)
        {
            return bytes;
        }
        if from >= to {
            return 0;
        }
        // Whole pages (`VICTORY_REFRESH_WHOLE_PAGES=1`): a page only partly
        // in the range would be copied in part and stay stale, and be copied
        // again by every later refresh that reaches it. Widened, it is taken
        // once. Ranges shaders are writing are still left out (below).
        let (from, to) = if whole_pages() && self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let (low, high) = whole_pages_of(from, to, start, end);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::WidenedBytes,
                ((from - low) + (high - to)) as u64,
            );
            (low, high)
        } else {
            (from, to)
        };
        let mut busy: Vec<(usize, usize)> = {
            budget!(ShadowPending);
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        };
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// R1 slice 2: `[from, to)` (inside the buffer) of a copy in R1 whose
    /// memory is watched, by the pages marked written there
    /// (`crate::r1dirty`). Each run is asked (re-guarding what was opened,
    /// noting what was found) and its stale pages taken as `copy_stale`
    /// takes them. Pages only partly in the range are marked again. `None`
    /// if an asking was refused: the memory is not watched after all (the
    /// caller refreshes the range the old way, whole; marks taken are put
    /// back).
    #[cfg(windows)]
    fn r1_update(&self, from: usize, to: usize) -> Option<usize> {
        // Write-watched pages are marked only when a walk notes them: the
        // range must lie in a standing asking ahead, else the old way asks.
        // Guarded view memory needs no walk: its faults mark at once (the
        // handler's fast path), so a range all of it is drained anyway.
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        // Holes are asked every time: one filled with no one telling is
        // found only by an asking.
        let mut holes = false;
        for page in first..last {
            if crate::watch::block_absent(page) {
                crate::r1dirty::mark(page);
                holes = true;
            }
        }
        if !crate::watch::ahead_covers(from, to) {
            let guarded = (first..last)
                .filter(|&page| crate::watch::block_open(page).is_some())
                .count();
            if holes {
                R1_DRAIN[7].fetch_add(1, Ordering::Relaxed);
                R1_DRAIN[5].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if guarded == last - first {
                R1_DRAIN[6].fetch_add(1, Ordering::Relaxed);
            } else if guarded > 0 {
                // Mixed: the asking would fail on the guarded pages.
                R1_DRAIN[8].fetch_add(1, Ordering::Relaxed);
                R1_DRAIN[5].fetch_add(1, Ordering::Relaxed);
                return None;
            } else if !crate::watch::ahead_stands() || !r1_join() {
                R1_DRAIN[9].fetch_add(1, Ordering::Relaxed);
                R1_DRAIN[5].fetch_add(1, Ordering::Relaxed);
                return None;
            } else {
                // Write-watched: asked now, into the asking that stands.
                let joined = {
                    budget!(ShadowAsk);
                    crate::watch::ahead_join(from, to)
                };
                match joined {
                    0 => {
                        R1_DRAIN[10].fetch_add(1, Ordering::Relaxed);
                    }
                    1 => {
                        R1_DRAIN[9].fetch_add(1, Ordering::Relaxed);
                        R1_DRAIN[5].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    _ => {
                        R1_DRAIN[11].fetch_add(1, Ordering::Relaxed);
                        R1_DRAIN[5].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                }
            }
        }
        let runs = crate::r1dirty::take(first, last);
        R1_DRAIN[0].fetch_add(1, Ordering::Relaxed);
        R1_DRAIN[1].fetch_add((last - first) as u64, Ordering::Relaxed);
        let mut bytes = 0;
        for (i, &(a, b)) in runs.iter().enumerate() {
            let (ra, rb) = ((a * PAGE).max(from), (b * PAGE).min(to));
            R1_DRAIN[2].fetch_add(1, Ordering::Relaxed);
            R1_DRAIN[3].fetch_add((b - a) as u64, Ordering::Relaxed);
            let asked = {
                budget!(ShadowAsk);
                crate::watch::writes_memo(ra, rb, true)
            };
            let Some((now, written, _memo)) = asked else {
                for &(a, b) in &runs[i..] {
                    crate::r1dirty::mark_range(a, b);
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
                R1_DRAIN[4].fetch_add(1, Ordering::Relaxed);
                return None;
            };
            bytes += {
                budget!(ShadowStale);
                self.copy_stale(ra, rb, now, &written)
            };
            // A guarded block the asking left open (not guarded again)
            // takes later writes without a fault: looked at again.
            for page in a..b {
                if crate::watch::block_open(page) == Some(true) {
                    crate::r1dirty::mark(page);
                }
            }
        }
        // Edge pages only partly in the range: looked at again next time.
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        if (first * PAGE).max(start) < from {
            crate::r1dirty::mark(first);
        }
        if (last * PAGE).min(end) > to {
            crate::r1dirty::mark(last - 1);
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from).saturating_sub(bytes) as u64);
        }
        Some(bytes)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            // The light refresh (`VICTORY_LIGHT_REFRESH`): nothing of the
            // range was written that the copy does not hold, and the
            // journal says so with nothing asked.
            let light = {
                budget!(ShadowLight);
                crate::watch::light() && self.nothing_new(from, to)
            };
            if light {
                {
                    budget!(ShadowLight);
                    self.refresh_check(from, to);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return 0;
            }
            let memo_hit = {
                budget!(ShadowMemo);
                crate::watch::fast() && self.current(from, to)
            };
            if memo_hit {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::MemoHits, 1);
                    add(C::MemoBytes, (to - from) as u64);
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return 0;
            }
            let asked = {
                budget!(ShadowAsk);
                crate::watch::writes_memo(from, to, true)
            };
            if let Some((now, written, memo)) = asked {
                self.watched.store(1, Ordering::Relaxed);
                let copied = {
                    budget!(ShadowStale);
                    self.copy_stale(from, to, now, &written)
                };
                // The read probe's second source: pages the CPU wrote that
                // this refresh took (`VICTORY_READBACK_PROBE=2`).
                #[cfg(feature = "diagnostics")]
                if crate::readback_probe::on() {
                    for &(page, _) in &written {
                        let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                        if a < b {
                            crate::readback_probe::refreshed(a, b - a, self.len);
                        }
                    }
                }
                // Every stale page of the range is taken (in the range):
                // the bytes are current as of the asking.
                if let Some(memo) = memo.filter(|_| crate::watch::fast()) {
                    self.remember(memo);
                }
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        {
            budget!(ShadowWhole);
            self.copy(from, to);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Whether `[from, to)` is current by a memo of a refresh around it
    /// ([`crate::watch::Memo::holds`]). A memo that no longer holds there
    /// is dropped: the refresh that follows makes a new one.
    fn current(&self, from: usize, to: usize) -> bool {
        let found = {
            let memos = self.memo.lock().unwrap_or_else(|e| e.into_inner());
            memos
                .iter()
                .rposition(|m| m.from <= from && to <= m.to)
                .map(|i| (i, memos[i]))
        };
        let Some((i, memo)) = found else {
            return false;
        };
        if memo.holds(from, to) {
            return true;
        }
        let mut memos = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        if memos.get(i) == Some(&memo) {
            memos.remove(i);
        }
        false
    }

    /// Keeps `memo` (at most [`MEMOS`], the oldest let go first), in place
    /// of memos inside it.
    fn remember(&self, memo: crate::watch::Memo) {
        let mut memos = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        memos.retain(|m| !(memo.from <= m.from && m.to <= memo.to));
        if memos.len() >= MEMOS {
            memos.remove(0);
        }
        memos.push(memo);
    }

    /// Whether [`Shadow::update_free`] of `[from, to)` would copy nothing,
    /// known without asking the kernel or the guards
    /// (`crate::watch::nothing_new`): the memory is watched, every page of
    /// the range was taken, and none was noted written after it was.
    /// `false` if the refresh would have to ask.
    fn nothing_new(&self, from: usize, to: usize) -> bool {
        if self.watched.load(Ordering::Relaxed) != 1 {
            return false;
        }
        if !crate::watch::quiet() {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            return crate::watch::nothing_new(from, to, self.start as usize / PAGE, &copied);
        }
        if self.kept_quiet(from, to) {
            QUIET_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        // The marks before the asking: whatever moves them after it is
        // found by the next look.
        let retaken = self.retaken.load(Ordering::SeqCst);
        let mark = crate::watch::quiet_mark(from, to);
        let quiet = {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            crate::watch::nothing_new(from, to, self.start as usize / PAGE, &copied)
        };
        match (quiet, mark) {
            (true, Some(mark)) => {
                QUIET_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                let mut kept = self.quiet.lock().unwrap_or_else(|e| e.into_inner());
                // In place of one inside it, else in a free place, else in
                // place of the oldest.
                let inside = kept
                    .iter()
                    .position(|q| q.is_some_and(|q| from <= q.from && q.to <= to));
                let at = match inside.or_else(|| kept.iter().position(Option::is_none)) {
                    Some(at) => at,
                    None => {
                        kept.rotate_left(1);
                        QUIETS - 1
                    }
                };
                kept[at] = Some(Quiet {
                    from,
                    to,
                    mark,
                    retaken,
                });
            }
            (true, None) => {
                QUIET_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            }
            (false, _) => {
                QUIET_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        quiet
    }

    /// Whether `[from, to)` lies in a range kept as holding nothing new
    /// ([`crate::watch::quiet`]) whose marks have not moved since.
    fn kept_quiet(&self, from: usize, to: usize) -> bool {
        let retaken = self.retaken.load(Ordering::SeqCst);
        let around: [Option<Quiet>; QUIETS] = {
            let kept = self.quiet.lock().unwrap_or_else(|e| e.into_inner());
            *kept
        };
        around.iter().flatten().any(|q| {
            q.from <= from
                && to <= q.to
                && q.retaken == retaken
                && crate::watch::quiet_mark(q.from, q.to) == Some(q.mark)
        })
    }

    /// A note of `copied` is about to go from `note` to `now`: if that
    /// takes it back, the ranges kept as holding nothing new may not
    /// ([`crate::watch::quiet`]).
    fn retake(&self, note: u64, now: u64) {
        if now < note {
            self.retaken.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
        {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe {
                    std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n)
                };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Whether the copy took page `page` (a 64 KiB page number) at or
    /// after asking `write`, the journal's last write of it (0: none
    /// found): the copy holds the title's bytes there.
    /// The copy's stamps of pages `[first, last)` (64 KiB page numbers):
    /// the asking it last took each at, 0 for never or outside the buffer.
    /// Taken before a class C claim: its check runs with no lock of ours
    /// held, as a refresh may hold this one while it waits for a held page.
    pub(crate) fn took_stamps(&self, first: usize, last: usize) -> Vec<u64> {
        let base = self.start as usize / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        (first..last)
            .map(|page| {
                page.checked_sub(base)
                    .and_then(|i| copied.get(i))
                    .copied()
                    .unwrap_or(0)
            })
            .collect()
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut merged = self.merged.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run): (usize, Option<usize>) = (0, None);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                let had = *at != 0;
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
                if whole {
                    self.retake(*at, now);
                    *at = now;
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    let part = (((page + 1) * PAGE).min(end).min(to)
                        - (page * PAGE).max(start).max(from)) as u64;
                    if whole {
                        add(C::TakenWholeBytes, part);
                    } else {
                        let mut p = self.partial.lock().unwrap_or_else(|e| e.into_inner());
                        let again = p.get(&page).is_some_and(|&last| write <= last);
                        p.insert(page, now);
                        if again {
                            add(C::TakenPartAgainBytes, part);
                        } else {
                            add(C::TakenPartFirst, 1);
                            add(C::TakenPartFirstBytes, part);
                        }
                    }
                }
                // A page our copy-back wrote (that this copy had taken):
                // compared, only what differs copied. Exact whatever else
                // wrote it meanwhile.
                if had && merged.remove(&page) {
                    if let Some(first) = run.take() {
                        bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    bytes += self.copy_diff((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    continue;
                }
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy((first * PAGE).max(from), ((last + 1) * PAGE).min(to));
        }
        bytes
    }

    /// Our copy-back: puts `bytes` into title memory at offset `at` of the
    /// copy. `holds`: the copy holds the same bytes there (the default
    /// copy-back; the relay's does not touch the copy).
    ///
    /// The next refresh used to copy every page written so again, whole,
    /// though this copy held it already: two thirds of the bytes copied a
    /// frame in the world (write-site runs 17-28, 94 of 140 MB). Now view
    /// memory whose guards are shut is written through another mapping and
    /// the copy counts itself current where no other write came in between
    /// (`watch::write_back`); every other page we write is compared with
    /// title memory at its next refresh instead of copied
    /// ([`Shadow::copy_diff`]). `VICTORY_WRITE_BACK_DIFF=0` copies those
    /// whole, as before.
    fn write_back(&self, at: usize, bytes: &[u8], holds: bool) {
        let start = self.start as usize;
        #[cfg(windows)]
        crate::writeback::changed_back(start + at, bytes.len());
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::poolcensus::ours(1, start + at, bytes.len());
        let base = start / PAGE;
        let pages = (start + at) / PAGE..(start + at + bytes.len()).div_ceil(PAGE);
        #[cfg(feature = "diagnostics")]
        crate::readback_probe::overwriting(start + at, bytes.len());
        let outcome = if holds {
            crate::watch::write_back(start + at, bytes)
        } else {
            let _writing = crate::watch::writing(start + at, bytes.len());
            crate::host::write_mapped((start + at) as *mut u8, bytes.as_ptr(), bytes.len());
            crate::watch::WriteBack::Plain
        };
        #[cfg(feature = "diagnostics")]
        {
            crate::readback_probe::copied_back(start + at, bytes.len(), self.len);
            crate::hints::changed(start + at, bytes.len());
        }
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut stale = Vec::new();
        match outcome {
            crate::watch::WriteBack::Clean(now, before) => {
                for (page, was) in before {
                    match copied.get_mut(page - base) {
                        Some(c) if crate::watch::current_after_write_back(*c, was) => {
                            self.retake(*c, now);
                            *c = now;
                        }
                        _ => stale.push(page),
                    }
                }
            }
            crate::watch::WriteBack::Plain => stale.extend(pages),
        }
        if diff_on() {
            self.merged
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(stale);
        }
    }

    /// Brings `[from, to)` (inside one page) up to date by comparing it
    /// with title memory and copying only what differs; whole, as
    /// [`Shadow::copy`], if title memory cannot be read there.
    fn copy_diff(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // R1, or pages R1 left: the CPU side is not what the card holds.
        if self.r1.load(Ordering::Acquire) == R1_ON
            || self
                .unsynced
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
        {
            return self.copy(from, to);
        }
        let mut title = pooled(to - from);
        title.resize(to - from, 0);
        #[cfg(feature = "diagnostics")]
        let reading = std::time::Instant::now();
        if !crate::host::read_into(from as *const u8, &mut title) {
            give_back(title);
            return self.copy(from, to);
        }
        #[cfg(feature = "diagnostics")]
        let comparing = {
            use crate::copystat::{C, add};
            add(C::DiffReadNs, reading.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // SAFETY: inside the mapping; the refresh is the only writer here
        // (the range is outside what shaders of pending submissions write).
        let host =
            unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), to - from) };
        let runs = diff_into(&title, host);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::DiffCompareNs,
            comparing.elapsed().as_nanos() as u64,
        );
        give_back(title);
        let mut bytes = 0;
        for &(o, n) in &runs {
            #[cfg(feature = "diagnostics")]
            crate::write_sites::copied(from + o, from + o + n);
            bytes += n;
        }
        // Scattered bytes differ as thousands of short runs (runs 82 and
        // 86: 400,000-500,000 sends a frame to copies in the card's memory,
        // each a copy and a hash pass): runs close together go up as one.
        // The bytes between them are equal here, and no shader writes this
        // range (the refresh leaves those alone).
        for (o, n) in join_runs(&runs, send_gap()) {
            let at = from - start + o;
            self.changed(at, at + n);
            self.card_changed(at, at + n);
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::DiffChecked, (to - from) as u64);
            add(C::DiffCopied, bytes as u64);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    #[track_caller]
    fn copy(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::REFRESH, self.id);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // R1: straight to the card, from title memory.
        #[cfg(windows)]
        if self.r1.load(Ordering::Acquire) == R1_ON
            && let Some(host) = crate::host::host()
            && crate::c4push::stage(
                &host.device,
                &self.buffer,
                self.res((from - start) as u64),
                from,
                to - from,
            )
        {
            if self.unwatched() {
                R1_MOVES[3].fetch_add(1, Ordering::Relaxed);
                R1_MOVES[4].fetch_add((to - from) as u64, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::write_sites::copied(from, to);
            return to - from;
        }
        if self.copy_unsynced(from, to) {
            return to - from;
        }
        self.copy_old(from, to)
    }

    /// [`Shadow::copy`] the old way: into the CPU side.
    #[track_caller]
    fn copy_old(&self, from: usize, to: usize) -> usize {
        let start = self.start as usize;
        if from < to && copy_merge() && self.copy_merge(from, to) {
            return to - from;
        }
        if self.card.is_some() && from < to && copy_changed() && self.copy_changed(from, to) {
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        #[cfg(feature = "diagnostics")]
        crate::write_sites::copied(from, to);
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] with [`copy_merge`]: title memory `[from, to)` is
    /// compared in place with the copy's CPU side, 256 bytes at a time, and
    /// only the chunks that differ are stored and noted (for snapshots and
    /// the card). False with the chunks done so far noted if title memory
    /// could not be read whole there: the caller copies the range as before.
    #[track_caller]
    fn copy_merge(&self, from: usize, to: usize) -> bool {
        use crate::safe_copy::MERGE_CHUNK;
        thread_local! {
            static FLAGS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if !crate::safe_copy::on() {
            return false;
        }
        let start = self.start as usize;
        let n = to - from;
        let whole = n / MERGE_CHUNK * MERGE_CHUNK;
        crate::owner::before_our_read(from, n);
        #[cfg(feature = "diagnostics")]
        crate::backreads::touched(from, n, false);
        let (ok, stored) = FLAGS.with(|flags| {
            let mut flags = flags.borrow_mut();
            let chunks = whole / MERGE_CHUNK;
            if flags.len() < chunks {
                flags.resize(chunks, 0);
            }
            flags[..chunks].fill(0);
            // SAFETY: the copy's CPU side, inside its mapping (`from` and
            // `to` are within the buffer); title memory faults are caught.
            let ok = unsafe {
                crate::safe_copy::merge(
                    self.data.add(from - start),
                    from as *const u8,
                    whole,
                    &mut flags[..chunks],
                )
            };
            // Runs of stored chunks, noted (also those done before a fault).
            let mut stored = 0usize;
            let mut i = 0;
            while i < chunks {
                if flags[i] == 0 {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                while j < chunks && flags[j] == 1 {
                    j += 1;
                }
                let (a, b) = (
                    from - start + i * MERGE_CHUNK,
                    from - start + j * MERGE_CHUNK,
                );
                self.changed(a, b);
                self.card_changed(a, b);
                stored += b - a;
                i = j;
            }
            (ok, stored)
        });
        if !ok {
            return false;
        }
        // The tail under a chunk: copied as before.
        if whole < n {
            // SAFETY: inside the mapping.
            let at = unsafe { self.data.add(from - start + whole) };
            crate::host::copy_mapped(at, (from + whole) as *const u8, n - whole, false);
            self.changed(from - start + whole, to - start);
            self.card_changed(from - start + whole, to - start);
        }
        COPY_MERGE[0].fetch_add(n as u64, Ordering::Relaxed);
        COPY_MERGE[1].fetch_add((stored + (n - whole)) as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::write_sites::copied(from, to);
        true
    }

    /// [`Shadow::copy`] for a copy in the card's memory, with
    /// [`copy_changed`]: title memory `[from, to)` (inside the buffer) is
    /// read beside the copy's CPU side and only the stretches that differ
    /// are stored there and noted for the card. False with nothing done if
    /// title memory could not be read whole (the caller copies as before).
    fn copy_changed(&self, from: usize, to: usize) -> bool {
        thread_local! {
            static NOW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, n) = (self.start as usize, to - from);
        NOW.with(|now| {
            let mut now = now.borrow_mut();
            if now.len() < n {
                now.resize(n, 0);
            }
            if !crate::host::read_into(from as *const u8, &mut now[..n]) {
                return false;
            }
            // SAFETY: inside the copy's mapping (`from` and `to` are within
            // the buffer); nothing else writes the CPU side of these bytes
            // while a refresh has them (a refresh is one thread's).
            let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), n) };
            let stretches = changed_chunks(&now[..n], held, COPY_CHANGED_CHUNK);
            let mut sent = 0;
            for &(at, len) in &stretches {
                // SAFETY: as above; the stretch lies inside both.
                unsafe { std::ptr::copy_nonoverlapping(now.as_ptr().add(at), self.data.add(from - start + at), len) };
                // After the bytes are in: a snapshot taken meanwhile is not current.
                self.changed(from - start + at, from - start + at + len);
                self.card_changed(from - start + at, from - start + at + len);
                sent += len;
            }
            COPY_CHANGED[0].fetch_add(n as u64, Ordering::Relaxed);
            COPY_CHANGED[1].fetch_add(sent as u64, Ordering::Relaxed);
            COPY_CHANGED[2].fetch_add(stretches.len() as u64, Ordering::Relaxed);
            let calls = COPY_CHANGED[3].fetch_add(1, Ordering::Relaxed) + 1;
            if calls % 65536 == 0 {
                tracing::info!(
                    "copies in the card's memory, refreshed by what differs (VICTORY_COPY_CHANGED=1), since the start: {calls} refreshes read {} MB of title memory the title had written to; {} MB of it differed from the copy and went on to the card, in {} stretches",
                    COPY_CHANGED[0].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[1].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[2].load(Ordering::Relaxed)
                );
            }
            true
        })
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    /// Diagnostics: the copy's title memory (start, bytes).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn extent(&self) -> (usize, usize) {
        (self.start as usize, self.len as usize)
    }

    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether the card can copy into `buffer`: neither title memory in
    /// place (`crate::inplace`) nor a window in a GPU upload heap.
    pub(crate) fn card_writable(&self) -> bool {
        self.place.is_none() && self.uploaded == 0
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        Self::note_dirty(card, &mut dirty, from, to);
        card.listed.changed();
    }

    /// [`Shadow::card_changed`] of the runs `(offset, bytes)` from `at`, under
    /// one lock: a page merged under flights has thousands (run 162: 211
    /// pages, 293,711 runs a frame).
    fn card_changed_runs(&self, at: usize, runs: &[(usize, usize)]) {
        let Some(card) = &self.card else {
            return;
        };
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for &(r, m) in runs {
            if m > 0 {
                Self::note_dirty(card, &mut dirty, at + r, at + r + m);
            }
        }
        if !dirty.is_empty() {
            card.listed.changed();
        }
    }

    /// A masked page of the CPU side changed (`crate::merge_mask`): it goes
    /// to the card's side before the next submission, its masked bytes
    /// only. A page masked again before it went is one mask.
    fn card_masked(&self, page: crate::merge_mask::Masked) {
        let Some(card) = &self.card else {
            return;
        };
        let _dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let mut masked = card.masked.lock().unwrap_or_else(|e| e.into_inner());
        match masked
            .iter_mut()
            .find(|m| m.at == page.at && m.len == page.len)
        {
            Some(m) => m.or(&page),
            None => masked.push(page),
        }
        card.listed.changed();
    }

    fn note_dirty(card: &Card, dirty: &mut Vec<(usize, usize)>, from: usize, to: usize) {
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => {
                *last = (last.0.min(from), last.1.max(to));
                // Merged into the last run: in order still unless it now
                // reaches back over an earlier one.
                if dirty.len() > 1 && dirty[dirty.len() - 2].1 >= dirty[dirty.len() - 1].0 {
                    card.dirty_sorted.store(false, Ordering::Relaxed);
                }
            }
            Some(last) if to < last.0 => {
                card.dirty_sorted.store(false, Ordering::Relaxed);
                dirty.push((from, to));
            }
            _ => dirty.push((from, to)),
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card
            .before
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Some((&card.staging, before, card.size))
    }

    /// The bytes of the copy the card's hashes cover: with
    /// `VICTORY_CARD_HASH_LEN=1` the title buffer's own, rounded up to the
    /// hash's 16-byte step; else the copy's whole buffer, as before (the
    /// short form has not run in a game yet, so it is not the default). A copy's buffer is the title
    /// buffer rounded up to 64 KiB, and one thread walked all of a piece: for
    /// a title buffer of 288 bytes, 4,096 steps where 18 hold everything
    /// that can go back to the title (the pieces fetched are cut to the
    /// title buffer too, [`Shadow::card_piece`]). With every title buffer's
    /// copy on the card (`VICTORY_CARD_BUFFERS_MIN_KB=64`) run 275 had 160
    /// more hash passes and 300 more compare passes a frame over such
    /// copies, and the send-and-hash lists took 19.7 ms of the card a frame
    /// where they had taken 10.9.
    pub(crate) fn card_hashed(&self) -> Option<u64> {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref()?.size;
        if *WHOLE.get_or_init(
            || // The title buffer's own bytes by default since base30 (`0`: whole).
            std::env::var_os("VICTORY_CARD_HASH_LEN").is_some_and(|v| v == "0"),
        ) {
            return Some(size);
        }
        Some(self.len.next_multiple_of(16).min(size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(
        &self,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> =
            Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| {
                    format!(
                        "{at:#x}+{:#x}: {} pieces, {} fetched, {} written",
                        v.0, v.1, v.2, v.3
                    )
                })
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        #[cfg(feature = "diagnostics")]
        let merging = std::time::Instant::now();
        let written = self.card_merge_timed(at, gpu, title);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::CardMergeNs,
            merging.elapsed().as_nanos() as u64,
        );
        written
    }

    /// [`Shadow::card_merge`], without its timing.
    fn card_merge_timed(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        #[cfg(feature = "diagnostics")]
        let mut kernel = std::time::Instant::now();
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let found = first_difference(gpu, old).map(|first| (first, last_difference(gpu, old)));
        #[cfg(feature = "diagnostics")]
        let mut kernel_ns = kernel.elapsed().as_nanos() as u64;
        let Some((first, last)) = found else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::CardKernelNs, kernel_ns);
            return 0;
        };
        let last = last.unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            #[cfg(feature = "diagnostics")]
            {
                kernel = std::time::Instant::now();
            }
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            let as_read = merge_race_on().then(|| title.clone());
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let changed = crate::bytes::merge_keep_old(title, gpu, old);
            #[cfg(feature = "diagnostics")]
            {
                kernel_ns += kernel.elapsed().as_nanos() as u64;
            }
            if changed {
                crate::host::shaders_write(start + at, &title[..]);
                merge_race(
                    as_read.as_deref(),
                    (self.start, self.len),
                    start + at,
                    &title[..],
                    "card",
                );
                self.write_back(at, title, true);
                written = n;
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::CardKernelNs, kernel_ns);
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(
        &self,
        at: usize,
        gpu: &[u8],
        fetched_after: u64,
        title: &mut Vec<u8>,
    ) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.merge_hold(
            (start + at) / PAGE..(start + at + gpu.len()).div_ceil(PAGE),
            BY_RELAY,
        );
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sorted = card.dirty_sorted.load(Ordering::Relaxed);
            let masked = card.masked.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            // Only the runs and notes near the stretch (`crate::sent_notes`).
            let mut skip = left_to_title(
                &crate::sent_notes::dirty_touching(&dirty, sorted, at, at + n),
                &sent.touching(at, at + n),
                fetched_after,
                at,
                at + n,
            );
            // Masked pages: exactly their masked bytes, not sent yet or
            // sent after the fetch (`crate::merge_mask`).
            masked_left_to_title(
                &mut skip,
                masked.iter().filter(|m| m.touches(at, at + n)).cloned(),
                sent.masked_touching(fetched_after, at, at + n),
                at,
                at + n,
            );
            skip
        };
        title.clear();
        title.resize(n, 0);
        // Who touched the page since its last store is looked at before our
        // own read of it (`VICTORY_BACK_READS`): counted only.
        #[cfg(feature = "diagnostics")]
        let _reads_as = crate::backreads::reading_as(crate::backreads::MERGE, self.id);
        #[cfg(feature = "diagnostics")]
        crate::backreads::before(start + at);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = (mapped && merge_race_on()).then(|| title.clone());
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            #[cfg(feature = "diagnostics")]
            crate::backreads::stored(self.id, (self.start, self.len), start + at, n, true);
            return n;
        }
        merge_race(
            as_read.as_deref(),
            (self.start, self.len),
            start + at,
            &title[..],
            "card relay",
        );
        self.write_back(at, title, false);
        n
    }
}

/// For the relay's merge of a fetch (`Shadow::card_merge_relay`): the
/// ranges of `[from, to)` (offsets in a copy in the card's memory) whose
/// bytes stay the title's, whatever the fetch brought: those of the CPU's
/// side not sent up yet (`dirty`), and those sent up (`sent`: range, send
/// number) after send `fetched_after`, which the card may not have had
/// when the fetch read it. A fetch on the main queue counts every send put
/// on the queue ahead of it; one on the relay's copy queue only those ahead
/// of the flights it lands (`crate::copy_queue`).
pub(crate) fn left_to_title(
    dirty: &[(usize, usize)],
    sent: &[(usize, usize, u64)],
    fetched_after: u64,
    from: usize,
    to: usize,
) -> Vec<(usize, usize)> {
    dirty
        .iter()
        .copied()
        .chain(
            sent.iter()
                .filter(|s| s.2 > fetched_after)
                .map(|s| (s.0, s.1)),
        )
        .filter(|&(a, b)| a < to && b > from)
        .collect()
}

/// [`left_to_title`] for masked pages (`crate::merge_mask`): the masked
/// bytes of `[from, to)` of the pages not sent yet (`unsent`) and of those
/// sent after the fetch (`sent_after`), added to `skip`. Only the masked
/// bytes: the bytes beside them in the page are the card's, shaders' if
/// they changed.
pub(crate) fn masked_left_to_title(
    skip: &mut Vec<(usize, usize)>,
    unsent: impl Iterator<Item = crate::merge_mask::Masked>,
    sent_after: Vec<crate::merge_mask::Masked>,
    from: usize,
    to: usize,
) {
    for m in unsent.chain(sent_after) {
        skip.extend(m.set_ranges(from, to));
    }
}

/// Runs `(offset, length)` in order, joined where fewer than `gap` bytes lie
/// between them; every byte of a run is in exactly one joined run, and no
/// joined run reaches past the first or last run.
pub(crate) fn join_runs(runs: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len().min(64));
    for &(o, n) in runs {
        match out.last_mut() {
            Some((a, m)) if o < *a + *m + gap => *m = (o + n).max(*a + *m) - *a,
            _ => out.push((o, n)),
        }
    }
    out
}

/// The gap below which the changed runs a refresh's compare finds go up to
/// a copy in the card's memory as one (`VICTORY_CARD_SEND_GAP`, bytes; 4096
/// by default; 0 sends each run, as before).
fn send_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_CARD_SEND_GAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4096)
    })
}

#[cfg(test)]
mod relay_order_tests;

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// (A lock readers share: `VICTORY_BUFFERS_READ=1`, [`buffers_read`].)
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> =
    std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether finding a buffer's copy that is made already shares the lock
/// with other finders (`VICTORY_BUFFERS_READ=1`; off: every finder takes
/// it alone, as with the mutex before). Run 329 had the recording threads
/// wait 1.67 ms a frame in all for it (`shadow::buffers`); vspeed f766c5d4.
fn buffers_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFERS_READ").is_some_and(|v| v == "1"))
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    // With the lock held: a count read under the lock is of this table.
    BUFFERS_GEN.fetch_add(1, Ordering::SeqCst);
    // After the insert, with the table's lock still held ([`TABLES_CHANGED`];
    // fork pull request #1245: said before it, a thread that asked between
    // the two kept the old table's answer under the new count for good).
    tables_changed_over(Changed::Register, start, start + len);
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    match map.get(&(start, resource)) {
        Some(entry) => tables_changed_over(Changed::Unregister, start, entry.end),
        None => tables_changed(Changed::Unregister),
    }
    if map.remove(&(start, resource)).is_some() {
        BUFFERS_GEN.fetch_add(1, Ordering::SeqCst);
    }
}

/// Moves (under [`BUFFERS`]' write lock) each time a title buffer's (start,
/// end) enters or leaves it: what [`extent`]'s snapshot is keyed by. Unlike
/// [`TABLES_CHANGED`], windows and copies let go do not move it.
static BUFFERS_GEN: AtomicU64 = AtomicU64::new(0);

/// [`extent`]'s shared snapshot of [`BUFFERS`] (`extent_snap::Snap`), the
/// count it is of ([`BUFFERS_GEN`]; `u64::MAX` before the first), how many
/// buffers it holds, and the asks answered by the walk since it went stale.
static EXTENT_SNAP: Mutex<Option<Arc<extent_snap::Snap>>> = Mutex::new(None);
static EXTENT_SNAP_GEN: AtomicU64 = AtomicU64::new(u64::MAX);
static EXTENT_SNAP_LEN: AtomicU64 = AtomicU64::new(0);
static EXTENT_STALE_ASKS: AtomicU64 = AtomicU64::new(0);

mod extent_snap;

/// `extent` from a snapshot (on unless `VICTORY_EXTENT_SNAP=0`: the walk of
/// [`BUFFERS`] under its lock on every ask, as before).
fn extent_snap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXTENT_SNAP").is_none_or(|v| v != "0"))
}

/// The snapshot of the table at count `count` or later, if there is one or
/// it is time to make one; `None`: ask the table itself. A stale snapshot is
/// rebuilt (a pass over every buffer) only once the asks answered by the walk
/// since it went stale would have paid for it (~64 buffers a walk), so a run
/// of registrations costs at most about twice the walks it replaces.
fn extent_snapshot(count: u64) -> Option<Arc<extent_snap::Snap>> {
    if EXTENT_SNAP_GEN.load(Ordering::Acquire) != count {
        let len = EXTENT_SNAP_LEN.load(Ordering::Relaxed);
        let asked = EXTENT_STALE_ASKS.fetch_add(1, Ordering::Relaxed) + 1;
        if asked < (len / extent_snap::LOOK as u64).max(4) {
            return None;
        }
    }
    let mut slot = EXTENT_SNAP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = slot.as_ref()
        && s.count >= count
    {
        return Some(s.clone());
    }
    let snap = {
        let map = BUFFERS.read().unwrap_or_else(|e| e.into_inner());
        // Under the lock, the count is this table's (it moves only under
        // the write lock): at least `count`.
        let now = BUFFERS_GEN.load(Ordering::SeqCst);
        Arc::new(extent_snap::Snap::build(
            now,
            map.iter().map(|(key, entry)| (key.0, entry.end)),
        ))
    };
    EXTENT_SNAP_LEN.store(snap.len() as u64, Ordering::Relaxed);
    EXTENT_STALE_ASKS.store(0, Ordering::Relaxed);
    EXTENT_SNAP_GEN.store(snap.count, Ordering::Release);
    *slot = Some(snap.clone());
    Some(snap)
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names;
/// vk: a root view's bound, as D3D12's "all that is left of its buffer").
///
/// The answer: among the 64 buffers whose (start, resource) key is highest at
/// or below `address`, the first going down that holds it.
///
/// From a snapshot of the table (`extent_snap`; WPR 1736 / uProf 1737: the
/// walk below was the top hotspot of the render workers): a thread keeps the
/// snapshot while [`BUFFERS_GEN`] stays, and its last 8 answers with the
/// address ranges each holds for (misses too). No lock, no B-tree.
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    if !extent_snap_on() {
        return extent_walk(address);
    }
    thread_local! {
        static LOCAL: std::cell::RefCell<extent_snap::Local> =
            const { std::cell::RefCell::new(extent_snap::Local::new()) };
    }
    let count = BUFFERS_GEN.load(Ordering::Acquire);
    LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.snap.as_ref().is_none_or(|s| s.count != count) {
            match extent_snapshot(count) {
                Some(snap) => local.take(snap),
                None => {
                    drop(local);
                    return extent_tree(address);
                }
            }
        } else if let Some(kept) = local.kept(address) {
            return kept;
        }
        let found = local.snap.as_ref().map(|s| s.find(address));
        match found {
            Some(found) => {
                local.keep(found);
                found.extent
            }
            None => {
                drop(local);
                extent_tree(address)
            }
        }
    })
}

/// [`extent`] by a walk of [`BUFFERS`] under its lock.
fn extent_tree(address: u64) -> Option<(u64, u64)> {
    BUFFERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=(address, usize::MAX))
        .rev()
        .take(extent_snap::LOOK)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// `VICTORY_EXTENT_SNAP=0`: [`extent`] as before the snapshot.
///
/// Wave 48: use shared `BUFFERS.read()` (was exclusive `BUFFERS.write()`!)
/// behind an 8-entry per-thread `(start, end)` cache keyed by `TABLES_CHANGED`.
/// Eliminates global write-lock serialization across title recording threads.
fn extent_walk(address: u64) -> Option<(u64, u64)> {
    struct TlsExt {
        epoch: u64,
        next: usize,
        entries: [(u64, u64); 8],
    }
    thread_local! {
        static CACHE: std::cell::RefCell<TlsExt> = const {
            std::cell::RefCell::new(TlsExt {
                epoch: u64::MAX,
                next: 0,
                entries: [(0, 0); 8],
            })
        };
    }
    let epoch = TABLES_CHANGED.load(std::sync::atomic::Ordering::Acquire);
    let cached = CACHE.with(|cell| {
        let mut c = cell.borrow_mut();
        if c.epoch != epoch {
            c.epoch = epoch;
            c.next = 0;
            c.entries = [(0, 0); 8];
            return None;
        }
        for &(s, e) in &c.entries {
            if address >= s && address < e {
                return Some((s, e - s));
            }
        }
        None
    });
    if cached.is_some() {
        return cached;
    }
    let found = BUFFERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0));
    if let Some((s, len)) = found {
        let e = s + len;
        CACHE.with(|cell| {
            let mut c = cell.borrow_mut();
            if c.epoch == epoch {
                let idx = c.next & 7;
                c.entries[idx] = (s, e);
                c.next = c.next.wrapping_add(1);
            }
        });
    }
    found
}

/// The window outside buffers holding `address`, as (start, length), if
/// one has a copy (diagnostics: where a write landed).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_at(address: u64) -> Option<(u64, u64)> {
    LOOSE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=(address, u64::MAX))
        .rev()
        .take(64)
        .find(|(key, _)| key.0 + key.1 > address)
        .map(|(key, _)| *key)
}

/// Diagnostics (`VICTORY_EI_DIAG=2`, `crate::ei_diag`): every copy whose
/// span overlaps `[at, at + len)`, among title buffers' copies, windows'
/// and copies of a view's own bytes: where, its kind (`Shadow::kind`),
/// whether it is in place, has a card copy, has shader writes pending to
/// copy back, holds a snapshot for a compare (shader writes declared).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn overlapping(at: u64, len: u64) -> Vec<String> {
    let end = at.saturating_add(len);
    let mut found: Vec<(&str, Arc<Shadow>)> = Vec::new();
    {
        let map = BUFFERS.read().unwrap_or_else(|e| e.into_inner());
        for entry in map.values() {
            if let Some(s) = &entry.shadow {
                found.push(("buffer", s.clone()));
            }
        }
    }
    for s in LOOSE.lock().unwrap_or_else(|e| e.into_inner()).values() {
        found.push(("window", s.clone()));
    }
    for (s, _) in EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.values() {
        found.push(("own bytes", s.clone()));
    }
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (what, s) in found {
        let (start, l) = s.span();
        if start >= end || start + l <= at || !seen.insert(s.id()) {
            continue;
        }
        let snapshot = s.before.lock().map(|b| b.is_some()).unwrap_or(false);
        out.push(format!(
            "{what} copy {start:#x}+{l:#x} kind {} in place {} card copy {} writes pending {} snapshot {}",
            s.kind(),
            u8::from(s.place.is_some()),
            u8::from(s.card.is_some()),
            u8::from(s.writes_pending()),
            u8::from(snapshot)
        ));
    }
    out
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            tables_changed(Changed::InPlaceLetGo);
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        let placed = |entry: &Entry| {
            entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some())
        };
        if map
            .range(..(end, 0))
            .rev()
            .take(256)
            .any(|(_, entry)| placed(entry))
        {
            tables_changed(Changed::InPlaceLetGo);
            for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
                if placed(entry) {
                    gone.extend(entry.shadow.take());
                }
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// S3.1: the copies on the C4 table over `[at, at + len)` leave the lookup
/// tables (asks make copies the old way from now on); how many.
#[cfg(windows)]
pub(crate) fn table_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.is_table() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            tables_changed(Changed::InPlaceLetGo);
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        let mut map = buffers();
        let tabled =
            |entry: &Entry| entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.is_table());
        if map
            .range(..(end, 0))
            .rev()
            .take(256)
            .any(|(_, entry)| tabled(entry))
        {
            tables_changed(Changed::InPlaceLetGo);
            for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
                if tabled(entry) {
                    gone.extend(entry.shadow.take());
                }
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers()
        .iter()
        .map(|(key, entry)| (key.0, entry.end - key.0, false))
        .collect();
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    named(lookup(address, len, false), address, len)
}

/// S3.1: what the card is handed in a copy on the table is named to it
/// (`crate::s31::name`), up to the copy's end.
fn named(found: Option<Arc<Shadow>>, address: u64, len: u64) -> Option<Arc<Shadow>> {
    #[cfg(windows)]
    if let Some(s) = &found
        && s.is_table()
    {
        let len = if len <= 1 {
            len
        } else {
            len.min(s.left(address))
        };
        crate::s31::name(address, len);
    }
    #[cfg(not(windows))]
    let _ = (address, len);
    found
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    named(lookup(address, len, true), address, len)
}

/// Counts the changes of the tables [`lookup`] reads that can change what an
/// ask finds: a buffer registered or released, a copy taken out of a table,
/// a window made. A thread's remembered answers ([`FOUND`]) are from one
/// count.
///
/// The order that makes a thread's remembered answer safe with no lock on
/// a remembered ask: a copy that LEAVES a table is counted before it
/// leaves, an entry that COMES is counted after it is in, both with the
/// table's lock held; and a thread that finds a remembered answer looks at
/// the count again before it uses it ([`lookup`]). So an answer used was
/// the tables' own at the moment of that second look, or a moment before
/// a change that had not been made yet: what an ask of the tables just
/// ahead of the change would have found. The idle sweep, which lets go
/// only what nobody holds, looks at each copy's holders again after it
/// counted: the thread took its handle and then read the count, the sweep
/// counts and then reads the holders, so one of the two sees the other.
/// (That last step leans on the processor: the handle's count is the
/// standard library's, whose orderings are not ours to choose; on x86-64,
/// the only processor the layer runs on, taking a handle and adding to the
/// count are both locked instructions, which is what it needs.)
static TABLES_CHANGED: AtomicU64 = AtomicU64::new(0);

fn tables_changed(why: Changed) {
    tables_changed_over(why, 0, u64::MAX);
}

/// [`tables_changed`] for a change that can change only what asks
/// overlapping title memory `[start, end)` find, said in [`CHANGE_LOG`].
fn tables_changed_over(why: Changed, start: u64, end: u64) {
    let to = TABLES_CHANGED.fetch_add(1, Ordering::SeqCst) + 1;
    // As a sequence lock: the count it is for written last, after a 0, so a
    // reader that sees the count before and after the range read the range
    // of that change.
    let logged = &CHANGE_LOG[to as usize % CHANGES_LOGGED];
    logged.0.store(0, Ordering::SeqCst);
    logged.1.store(start, Ordering::SeqCst);
    logged.2.store(end, Ordering::SeqCst);
    logged.0.store(to, Ordering::SeqCst);
    CHANGES[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Changes of the copies' tables kept in [`CHANGE_LOG`].
const CHANGES_LOGGED: usize = 256;

/// `VICTORY_REPLAY_CACHE` (`crate::replay_cache`, #2): by the count each
/// change moved [`TABLES_CHANGED`] to (its place: that count modulo
/// [`CHANGES_LOGGED`]), the title memory whose asks it can change: (count,
/// start, end); 0 while being written. A title buffer registered or
/// released changes what asks within it find, a window made what asks
/// within the window find; anything else is logged over all memory.
static CHANGE_LOG: [(AtomicU64, AtomicU64, AtomicU64); CHANGES_LOGGED] =
    [const { (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)) }; CHANGES_LOGGED];

/// The most changes [`untouched`] looks back over.
const CHANGES_LOOKED_BACK: u64 = CHANGES_LOGGED as u64 / 2;

/// Whether no change of the copies' tables after count `from`, up to count
/// `to`, can change what an ask of title memory `[start, end)` finds: so an
/// answer the tables gave under `from` is theirs under `to` too. False when
/// that cannot be told (too many changes since, or one still being logged).
pub(crate) fn untouched(from: u64, to: u64, start: u64, end: u64) -> bool {
    if from == to {
        return true;
    }
    if from > to || to - from > CHANGES_LOOKED_BACK {
        return false;
    }
    (from + 1..=to).all(|count| {
        let logged = &CHANGE_LOG[count as usize % CHANGES_LOGGED];
        if logged.0.load(Ordering::SeqCst) != count {
            return false;
        }
        let (s, e) = (
            logged.1.load(Ordering::SeqCst),
            logged.2.load(Ordering::SeqCst),
        );
        logged.0.load(Ordering::SeqCst) == count && (e <= start || end <= s)
    })
}

/// What moved [`TABLES_CHANGED`] (counted for the lookup line).
#[derive(Clone, Copy)]
enum Changed {
    /// The idle sweep let copies go.
    LetGo,
    /// A title buffer registered.
    Register,
    /// A title buffer released.
    Unregister,
    /// In-place copies let go over a range.
    InPlaceLetGo,
    /// A window made over loose memory (in place, a copy, or other).
    LooseInPlace,
    LooseWindow,
    LooseOther,
}

/// Since the last lookup line: [`TABLES_CHANGED`] moves by [`Changed`].
static CHANGES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The count of [`TABLES_CHANGED`] now: an answer of the tables found under
/// one count is the tables' answer while the count stays
/// (`crate::readable_once`).
pub(crate) fn tables_count() -> u64 {
    TABLES_CHANGED.load(Ordering::SeqCst)
}

/// Tests: the copies' tables changed (nothing else done).
#[cfg(test)]
pub(crate) fn tables_changed_for_test() {
    TABLES_CHANGED.fetch_add(1, Ordering::SeqCst);
}

#[cfg(test)]
mod registration_tests {
    use super::{TABLES_CHANGED, buffers, register, unregister};
    use std::sync::{Barrier, atomic::Ordering};
    use std::time::{Duration, Instant};

    /// A registration that waits for the table's lock has not counted yet:
    /// who reads the old table reads it under the old count (fork pull
    /// request #1245's test).
    #[test]
    fn a_pending_registration_invalidates_readers_of_the_old_table() {
        // No card: the address of a stack slot is the key.
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        let table = buffers();
        let initial = TABLES_CHANGED.load(Ordering::Acquire);
        let ready = Barrier::new(2);
        let observed = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                register(resource, start, 8);
            });
            ready.wait();
            // Time for a writer that counted before taking the lock to
            // show it; a right one stays blocked all the while.
            let deadline = Instant::now() + Duration::from_millis(50);
            while TABLES_CHANGED.load(Ordering::Acquire) == initial && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let count = TABLES_CHANGED.load(Ordering::Acquire);
            assert!(!table.contains_key(&(start, resource)));
            drop(table);
            count
        });
        let committed = TABLES_CHANGED.load(Ordering::Acquire);
        unregister(resource, start);
        assert_ne!(
            committed, observed,
            "the old table still has the current count"
        );
    }
}

#[cfg(test)]
mod front_tests {
    use super::Front;
    use std::sync::Arc;

    /// A key put is found under the same count, not under another, not
    /// once what it found is gone, and not for a key sharing its place.
    #[test]
    fn the_front_answers_only_its_key_under_its_count() {
        let mut f = Front::<u32>::new();
        let a = Arc::new(7);
        let key = (0x1000, 64, false);
        assert!(f.get(1, key, false).is_none());
        f.put(1, key, &a);
        assert_eq!(f.get(1, key, false).as_deref(), Some(&7));
        assert!(
            f.get(1, (0x1000, 64, true), false).is_none(),
            "another kind"
        );
        assert!(
            f.get(1, (0x1000, 65, false), false).is_none(),
            "another length"
        );
        // Another key in the same place takes it.
        let other = (1..u64::MAX)
            .map(|i| (0x1000 + i * 16, 64, false))
            .find(|&k| Front::<u32>::place(k) == Front::<u32>::place(key))
            .unwrap();
        let b = Arc::new(8);
        f.put(1, other, &b);
        assert!(f.get(1, key, false).is_none(), "replaced");
        assert_eq!(f.get(1, other, false).as_deref(), Some(&8));
        // A count that moved forgets all.
        assert!(f.get(2, other, false).is_none());
        f.put(2, key, &a);
        assert!(f.get(2, key, false).is_some());
        drop(a);
        assert!(f.get(2, key, false).is_none(), "gone");
    }
}

/// `VICTORY_REPLAY_CACHE` (#2): an answer outlives a change of the copies'
/// tables only when the change did not touch the asked memory and the log
/// can still tell.
#[cfg(test)]
mod change_log_tests {
    use super::{
        CHANGE_LOG, CHANGES_LOGGED, CHANGES_LOOKED_BACK, Changed, Front, TABLES_CHANGED,
        tables_changed, tables_changed_over, untouched,
    };
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    fn count() -> u64 {
        TABLES_CHANGED.load(Ordering::SeqCst)
    }

    #[test]
    fn serial_a_change_touches_only_asks_within_its_memory() {
        let from = count();
        // A buffer registered over [0x10000, 0x20000).
        tables_changed_over(Changed::Register, 0x10000, 0x20000);
        let to = count();
        assert!(!untouched(from, to, 0x18000, 0x18100), "within");
        assert!(!untouched(from, to, 0xff00, 0x10100), "across its start");
        assert!(!untouched(from, to, 0x1ff00, 0x20100), "across its end");
        assert!(untouched(from, to, 0x20000, 0x20100), "just after");
        assert!(untouched(from, to, 0xff00, 0x10000), "just before");
        assert!(untouched(to, to, 0x18000, 0x18100), "no change since");
        // A change of no particular memory touches every ask.
        tables_changed(Changed::LetGo);
        assert!(!untouched(to, count(), 0x5000_0000, 0x5000_0100));
        assert!(!untouched(from, count(), 0x20000, 0x20100));
    }

    #[test]
    fn serial_the_log_tells_nothing_it_no_longer_holds() {
        let from = count();
        for i in 0..=CHANGES_LOOKED_BACK {
            tables_changed_over(Changed::LooseWindow, 0x1000 * i, 0x1000 * i + 0x100);
        }
        // Far apart from all of them, but too many changes to look over.
        assert!(!untouched(from, count(), 0x7000_0000, 0x7000_0100));
        assert!(untouched(from + 1, count(), 0x7000_0000, 0x7000_0100));
        // A change still being written (its count not yet there) tells
        // nothing either.
        let to = count();
        let logged = &CHANGE_LOG[to as usize % CHANGES_LOGGED];
        let was = logged.0.swap(0, Ordering::SeqCst);
        assert!(!untouched(to - 1, to, 0x7000_0000, 0x7000_0100));
        logged.0.store(was, Ordering::SeqCst);
        assert!(untouched(to - 1, to, 0x7000_0000, 0x7000_0100));
        // A count moved with nothing logged (as `tables_changed_for_test`).
        TABLES_CHANGED.fetch_add(1, Ordering::SeqCst);
        assert!(!untouched(to, count(), 0x7000_0000, 0x7000_0100));
    }

    #[test]
    fn serial_a_remembered_answer_lives_past_changes_elsewhere_only_when_ranged() {
        let mut f = Front::<u32>::new();
        let a = Arc::new(7);
        let key = (0x40_0000, 0x100, false);
        let from = count();
        f.put(from, key, &a);
        tables_changed_over(Changed::Register, 0x80_0000, 0x90_0000);
        let to = count();
        assert!(f.get(to, key, false).is_none(), "off: any change forgets");
        f.put(from, key, &a);
        assert_eq!(f.get(to, key, true).as_deref(), Some(&7), "elsewhere");
        // Now kept as from `to`; a change over the asked memory forgets it.
        tables_changed_over(Changed::Unregister, 0x40_0080, 0x40_1000);
        assert!(f.get(count(), key, true).is_none(), "touched");
        assert!(f.get(count(), key, true).is_none(), "and stays forgotten");
    }
}

/// Since the last frame line: asks answered from a thread's own memory of
/// them, and asks that went to the tables.
pub(crate) static LOOKUPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`lookup_cache`]'s mode: 0 off, 1 on, 2 in turn.
fn lookup_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LOOKUP_CACHE").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => u8::from(!cfg!(test)),
    })
}

/// The line of [`LOOKUPS`] per frame (with the late-wait lines), when the
/// cache is on.
pub(crate) fn lookup_line(frames: f64) {
    if lookup_mode() == 0 {
        return;
    }
    let found = [0, 1].map(|i| LOOKUPS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let front = FRONT_HITS.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "asks for a buffer's host copy per frame: {:.0} answered from the asking thread's memory of them ({front:.0} of them from its latest asks, VICTORY_LOOKUP_FRONT={}), {:.0} from the tables (VICTORY_LOOKUP_CACHE)",
        found[0],
        u8::from(lookup_front()),
        found[1]
    );
    let s = SPAN_COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if lookup_spans() || s.iter().any(|&v| v > 0.0) {
        tracing::info!(
            "asks for a buffer's host copy per frame by span (VICTORY_LOOKUP_SPANS={}): {:.0} answered by a kept span (before the memory above), of those from the tables {:.0} kept by span, {:.0} with none (a first copy, a buffer sharing its start, a window a buffer reaches into)",
            u8::from(lookup_spans()),
            s[0],
            s[1],
            s[2]
        );
    }
    let c = CHANGES
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "copy table changes per frame, by what: {:.2} idle copies let go, {:.2} title buffers registered, {:.2} released, \
         {:.2} in-place copies let go, windows made: {:.2} in place, {:.2} copies, {:.2} other",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6]
    );
}

/// Whether a thread remembers what its asks found (fork pull request
/// #1237; on by default, `VICTORY_LOOKUP_CACHE=0` turns it off).
///
/// Every bind of a draw asks for the host copy of each buffer it reads:
/// under the tables' one lock, among the 64 buffers that start below the
/// address, then, for memory outside buffers, under the windows' lock. The
/// title's six recording threads spent 54 ms a frame there together in the
/// prologue cell (`VICTORY_PROFILE`), and asked for the same ranges again
/// and again. A thread now keeps what each ask (address, length, kind)
/// found, weakly (a copy nothing else holds can still be let go), for as
/// long as the tables have not changed ([`TABLES_CHANGED`]).
///
/// Here: on by default since base30 (run 257, `alt`: 135-142 ms a frame with
/// it, 151-155 without, at the same world point; recording 384-400 against
/// 445-451 ms on all threads), but not in tests; `VICTORY_LOOKUP_CACHE=0`
/// turns it off; `alt`: twenty seconds with, twenty without, in turn, each
/// change said in the log.
fn lookup_cache() -> bool {
    match lookup_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a thread remembers what its asks for a buffer's host copy found from now (VICTORY_LOOKUP_CACHE=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, every ask goes to the tables as usual"
                    }
                );
            }
            on
        }
    }
}

/// The most asks a thread remembers before it starts again.
const FOUND_MOST: usize = 8192;

/// An ask's answer, and the count of table changes it is from.
type Answer = (std::sync::Weak<Shadow>, u64);
type Found = std::collections::HashMap<(u64, u64, bool), Answer>;
/// [`Found`] hashed by `crate::readable_once::Quick` ([`found_quick`]).
type FoundQuick = crate::readable_once::Map<(u64, u64, bool), Answer>;

/// The title memory an ask is for.
fn asked_span(key: (u64, u64, bool)) -> (u64, u64) {
    (key.0, key.0.saturating_add(key.1.max(1)))
}

/// Whether an answer to `key` from count `from` is the tables' answer
/// under `to`: the same count, or with `ranged` (`VICTORY_REPLAY_CACHE`)
/// no change since touched the asked memory ([`untouched`]).
fn still_answers(from: u64, to: u64, key: (u64, u64, bool), ranged: bool) -> bool {
    from == to
        || ranged && {
            let (start, end) = asked_span(key);
            untouched(from, to, start, end)
        }
}

thread_local! {
    /// What this thread's asks found, and the count of table changes they
    /// are from: hashed as std's maps are, and quickly ([`found_quick`]).
    static FOUND: std::cell::RefCell<(u64, Found, FoundQuick)> =
        std::cell::RefCell::new((u64::MAX, Found::new(), FoundQuick::default()));
}

/// Whether [`lookup`]'s memory of its asks is hashed by
/// `crate::readable_once::Quick` (a multiply and a rotate per word) instead
/// of std's keyed SipHash (`VICTORY_FOUND_QUICK=1`; off by default; in-run
/// A/B). Run 568: 14.6 ms a frame of the recording threads in `lookup`,
/// 2.3 of it hashing the key and 2.7 finding it, at 85-87 % of asks
/// answered from that memory.
fn found_quick() -> bool {
    crate::toggled!("VICTORY_FOUND_QUICK")
}

/// Whether [`lookup`] first looks in a small array of this thread's latest
/// asks, one place per key by its hash, before [`FOUND`]'s map
/// (on by default, `VICTORY_LOOKUP_FRONT=0` turns it off; in-run A/B). Run 586:
/// `lookup` was 13.5 ms a frame of the recording threads, 6.9 of it in the
/// map (hashing with SipHash, probing up to 8,192 keys) at 83 % of asks
/// answered from it; a draw asks for the same few ranges again and again.
/// Same rule as the map: a key found under another count of table changes
/// is not used.
fn lookup_front() -> bool {
    crate::toggled!("VICTORY_LOOKUP_FRONT", on)
}

/// Places in [`Front`].
const FRONT_PLACES: usize = 256;

/// The latest asks by place: key, what it found (weakly), and the count of
/// table changes it is from.
struct Front<T> {
    places: [((u64, u64, bool), Option<std::sync::Weak<T>>, u64); FRONT_PLACES],
}

impl<T> Front<T> {
    const fn new() -> Self {
        Front {
            places: [const { ((0, 0, false), None, u64::MAX) }; FRONT_PLACES],
        }
    }

    fn place(key: (u64, u64, bool)) -> usize {
        let h =
            (key.0 ^ key.1.rotate_left(29) ^ u64::from(key.2)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (h >> 56) as usize % FRONT_PLACES
    }

    /// What `key` found, if it is still alive and the tables' answer under
    /// `changes` ([`still_answers`]; then kept as from `changes`).
    fn get(&mut self, changes: u64, key: (u64, u64, bool), ranged: bool) -> Option<Arc<T>> {
        let (k, found, from) = &mut self.places[Self::place(key)];
        if *k != key {
            return None;
        }
        if *from != changes {
            if !still_answers(*from, changes, key, ranged) {
                *found = None;
                return None;
            }
            *from = changes;
        }
        found.as_ref().and_then(std::sync::Weak::upgrade)
    }

    /// `key` found `it`, under `changes` (read before the asking).
    fn put(&mut self, changes: u64, key: (u64, u64, bool), it: &Arc<T>) {
        self.places[Self::place(key)] = (key, Some(Arc::downgrade(it)), changes);
    }
}

thread_local! {
    static FRONT: std::cell::RefCell<Front<Shadow>> = const { std::cell::RefCell::new(Front::new()) };
}

/// Since the last frame line: asks answered by [`Front`].
pub(crate) static FRONT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_LOOKUP_SPANS` (on by default, `=0` off; in-run A/B; Neon's
/// layout audit #2, 12-01; run 1049: pool -5.6 +-5.4 thread-ms, 6/6
/// cycles, wall null, table asks ~17k -> ~1.7k a frame): a thread keeps its last few answers by the span of asks each
/// one answers, not by the exact (address, length, kind) asked ([`Front`],
/// [`FOUND`]). Run 1034: of ~105k asks a frame, ~18k missed both and took
/// the copy tables' lock alone (`buffers`) for a key they had not seen,
/// with ~1.2 table changes a frame: a new constant offset in a buffer or
/// window the thread had just found is the same answer.
///
/// The span of an answer is what the tables would answer the same:
/// - a title buffer found at `start` (no other buffer of that start the
///   scan looks at first): asks from `start` up to the next buffer's start
///   that end within it;
/// - a window of memory outside buffers (whole 4 MiB windows, `!fine`, no
///   buffer over the window): asks with the same window.
///
/// Kept as from a count of table changes, and kept past changes that did
/// not touch the span ([`untouched`]), as the replay cache keeps answers.
fn lookup_spans() -> bool {
    crate::toggled!("VICTORY_LOOKUP_SPANS", on)
}

/// What asks an answer of the tables answers the same: see [`lookup_spans`].
#[derive(Clone, Copy)]
struct SpanInfo {
    /// Asks from `lo` (inclusive) to `hi` (exclusive) ending at `end_max`
    /// at most, for a buffer; for a window, asks with this window.
    lo: u64,
    hi: u64,
    end_max: u64,
    window: Option<(u64, u64)>,
}

impl SpanInfo {
    fn answers(&self, address: u64, end: u64) -> bool {
        match self.window {
            Some(w) => window_of(address, end, WINDOW) == w,
            None => self.lo <= address && address < self.hi && end <= self.end_max,
        }
    }

    /// The title memory a change must not touch for the answer to stand.
    fn touch(&self) -> (u64, u64) {
        (self.lo, self.end_max)
    }
}

/// [`SpanInfo`] of a title buffer the scan found at `key` (ending at
/// `end`): none if another buffer of the same start comes first in the
/// scan's order (an ask with another end could find that one).
fn buffer_span(
    map: &BTreeMap<(u64, usize), Entry>,
    key: (u64, usize),
    end: u64,
) -> Option<SpanInfo> {
    if key.1 != usize::MAX
        && map
            .range((key.0, key.1 + 1)..=(key.0, usize::MAX))
            .next()
            .is_some()
    {
        return None;
    }
    let next = map
        .range((key.0.saturating_add(1), 0)..)
        .next()
        .map_or(u64::MAX, |(k, _)| k.0);
    Some(SpanInfo {
        lo: key.0,
        hi: next.min(end),
        end_max: end,
        window: None,
    })
}

/// [`SpanInfo`] of the window an ask outside buffers gets (whole windows
/// only): none if a buffer the scan looks at begins in the window or
/// reaches into it.
fn window_span(map: &BTreeMap<(u64, usize), Entry>, address: u64, end: u64) -> Option<SpanInfo> {
    if fine() {
        return None;
    }
    let (start, len) = window_of(address, end, WINDOW);
    let stop = start.checked_add(len)?;
    for (&(s, _), e) in map.range(..(stop, 0)).rev().take(64) {
        if s >= start || e.end > start {
            return None;
        }
    }
    Some(SpanInfo {
        lo: start,
        hi: stop,
        end_max: stop,
        window: Some((start, len)),
    })
}

/// A kept answer: its span, the copy (weakly), and the count it is from.
struct Span {
    info: SpanInfo,
    shadow: std::sync::Weak<Shadow>,
    from: u64,
}

/// Places in a thread's [`Spans`].
const SPAN_PLACES: usize = 8;

/// A thread's latest answers by span, replaced in turn.
struct Spans {
    at: [Option<Span>; SPAN_PLACES],
    next: usize,
}

impl Spans {
    const fn new() -> Self {
        Spans {
            at: [const { None }; SPAN_PLACES],
            next: 0,
        }
    }

    /// The copy a kept span answers the ask with, as the tables would
    /// under `changes`, and the memory it stands on.
    fn get(&mut self, changes: u64, address: u64, end: u64) -> Option<(Arc<Shadow>, (u64, u64))> {
        for place in &mut self.at {
            let Some(span) = place else { continue };
            if !span.info.answers(address, end) {
                continue;
            }
            let touch = span.info.touch();
            if span.from != changes {
                if !untouched(span.from, changes, touch.0, touch.1) {
                    *place = None;
                    continue;
                }
                span.from = changes;
            }
            return span.shadow.upgrade().map(|s| (s, touch));
        }
        None
    }

    fn put(&mut self, changes: u64, info: SpanInfo, shadow: &Arc<Shadow>) {
        self.at[self.next] = Some(Span {
            info,
            shadow: Arc::downgrade(shadow),
            from: changes,
        });
        self.next = (self.next + 1) % SPAN_PLACES;
    }
}

thread_local! {
    static SPANS: std::cell::RefCell<Spans> = const { std::cell::RefCell::new(Spans::new()) };
    /// The span of the answer [`lookup_tables`] last gave on this thread.
    static SPAN_OUT: std::cell::Cell<Option<SpanInfo>> = const { std::cell::Cell::new(None) };
}

/// Since the last frame line: asks answered by a kept span, answers of the
/// tables kept by span, and answers with none.
pub(crate) static SPAN_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`lookup_tables`] found its answer over `info` (spans on).
fn span_out(info: Option<SpanInfo>) {
    SPAN_OUT.with(|s| s.set(info));
}

/// Notes an ask of a window handed out (as `loose` notes one).
fn note_window_ask(shadow: &Shadow, address: u64, len: u64) {
    if shadow.window {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(address.saturating_add(len.max(1)), Ordering::Relaxed);
        if len <= 1 {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::upload_watch::at_record(address);
    if !lookup_cache() {
        return lookup_tables(address, len, any);
    }
    let changes = TABLES_CHANGED.load(Ordering::Acquire);
    // `VICTORY_LOOKUP_SPANS`: a kept answer whose span holds the ask, with
    // the count looked at again after the copy is taken (as below).
    let spans = lookup_spans();
    if spans {
        let end = address.saturating_add(len.max(1));
        if let Some((shadow, touch)) = SPANS.with(|s| s.borrow_mut().get(changes, address, end))
            && untouched(
                changes,
                TABLES_CHANGED.load(Ordering::SeqCst),
                touch.0,
                touch.1,
            )
        {
            crate::hot_count::add(&SPAN_COUNTS[0], 1);
            note_window_ask(&shadow, address, len);
            return Some(shadow);
        }
    }
    // `VICTORY_REPLAY_CACHE` (#2): an answer kept past changes of the
    // tables that did not touch the asked memory; the memory hashed quickly.
    let ranged = crate::replay_cache::on();
    let quick = found_quick() || ranged;
    let front = lookup_front();
    let key = (address, len, any);
    let in_front = if front {
        FRONT.with(|f| f.borrow_mut().get(changes, key, ranged))
    } else {
        None
    };
    let from_front = in_front.is_some();
    let found = in_front.or_else(|| {
        FOUND.with(|f| {
            let f = &mut *f.borrow_mut();
            if f.0 != changes && !ranged {
                f.1.clear();
                f.2.clear();
                f.0 = changes;
            }
            let answer = if quick {
                f.2.get_mut(&key)
            } else {
                f.1.get_mut(&key)
            }?;
            if !still_answers(answer.1, changes, key, ranged) {
                return None;
            }
            answer.1 = changes;
            answer.0.upgrade()
        })
    });
    // (The count again: a copy the sweep is taking out of its table at
    // this moment can still be alive for the weak handle.)
    if let Some(shadow) =
        found.filter(|_| still_answers(changes, TABLES_CHANGED.load(Ordering::SeqCst), key, ranged))
    {
        crate::hot_count::add(&LOOKUPS[0], 1);
        if from_front {
            crate::hot_count::add(&FRONT_HITS, 1);
        } else if front {
            FRONT.with(|f| f.borrow_mut().put(changes, key, &shadow));
        }
        // As `loose` notes an ask of a window it hands out.
        note_window_ask(&shadow, address, len);
        return Some(shadow);
    }
    crate::hot_count::add(&LOOKUPS[1], 1);
    if spans {
        span_out(None);
    }
    let shadow = lookup_tables(address, len, any)?;
    if spans {
        match SPAN_OUT.with(std::cell::Cell::take) {
            Some(info) => {
                crate::hot_count::add(&SPAN_COUNTS[1], 1);
                SPANS.with(|s| s.borrow_mut().put(changes, info, &shadow));
            }
            None => crate::hot_count::add(&SPAN_COUNTS[2], 1),
        }
    }
    FOUND.with(|f| {
        let f = &mut *f.borrow_mut();
        // (from the count read before the tables were: a change since
        // clears it at the next ask, or with `ranged` is looked at then)
        if f.0 == changes || ranged {
            if quick {
                // (With `ranged` answers outlive a count: room for more.)
                if f.2.len() >= if ranged { FOUND_MOST * 8 } else { FOUND_MOST } {
                    f.2.clear();
                }
                f.2.insert(key, (Arc::downgrade(&shadow), changes));
            } else {
                if f.1.len() >= FOUND_MOST {
                    f.1.clear();
                }
                f.1.insert(key, (Arc::downgrade(&shadow), changes));
            }
        }
    });
    if front {
        FRONT.with(|f| f.borrow_mut().put(changes, key, &shadow));
    }
    Some(shadow)
}

fn lookup_tables(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    // A copy made already is found under the shared lock; one to make (or
    // none) as before, under the lock alone, looked for again.
    let spans = lookup_spans();
    if buffers_read() {
        let map = BUFFERS.read().unwrap_or_else(|e| e.into_inner());
        let found = map
            .range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= end)
            .map(|(k, e)| (*k, e.end, e.shadow.clone()));
        match found {
            Some((key, found_end, Some(shadow))) => {
                if spans {
                    span_out(buffer_span(&map, key, found_end));
                }
                return Some(shadow);
            }
            None => {
                if spans {
                    span_out(window_span(&map, address, end));
                }
                drop(map);
                return loose(address, end, len <= 1, any);
            }
            Some((_, _, None)) => {}
        }
    }
    let mut map = buffers();
    // The entry found is the one used: no second look-up of its key
    // (upstream #3503: ~230 ns -> ~108 ns a find).
    let Some((key, entry)) = map
        .range_mut(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
    else {
        if spans {
            span_out(window_span(&map, address, end));
        }
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let key = *key;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && size >= card_limits().0;
        // Home memory (`crate::vram_home`): the title's memory is the card's;
        // in place, big or not.
        #[cfg(windows)]
        if let Some(placed) = crate::vram_home::placed(key.0, len) {
            crate::inplace::taken(false, len);
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // S3.1: section views on the C4 table.
        #[cfg(windows)]
        if let Some(tabled) = Shadow::tabled(key.0, len, false) {
            entry.shadow = Some(Arc::new(tabled));
            return entry.shadow.clone();
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // Off a 64 KiB line, with `unaligned_on_tiles`: both sides from the
        // line below, so the card side's tiles are the title's and the copy
        // can be in the table (`Shadow::bias`).
        let bias = unaligned_bias(key.0, len);
        let sides = bias.and_then(|bias| {
            let wide = (len + bias).next_multiple_of(1 << 16);
            let (staging, data) = host()?.shared_buffer(wide)?;
            match card_for(key.0 - bias, wide) {
                Some(card) => {
                    UNALIGNED[0].fetch_add(1, Ordering::Relaxed);
                    #[cfg(windows)]
                    if card.1.as_ref().is_some_and(|c| c.in_table()) {
                        UNALIGNED[1].fetch_add(1, Ordering::Relaxed);
                    }
                    // SAFETY: inside the mapping (`bias` < `wide`).
                    Some((
                        staging,
                        unsafe { data.add(bias as usize) },
                        wide - bias,
                        bias,
                        card,
                    ))
                }
                // No card side: made as before, with no bias.
                None => None,
            }
        });
        let (bias, size, buffer, data, carded) = match sides {
            Some((staging, data, size, bias, card)) => (bias, size, staging, data, Some(card)),
            None => {
                let (buffer, data) = host()?.shared_buffer(size)?;
                (0, size, buffer, data, None)
            }
        };
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let made = match carded {
            Some(card) => Some(card),
            None => card_for(key.0, size),
        };
        let (buffer, card) = match made {
            Some((on_card, c4)) => {
                crate::host::name(&on_card, || {
                    format!("title buffer {:#x}+{len:#x} on the card", key.0)
                });
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    dirty_sorted: std::sync::atomic::AtomicBool::new(true),
                    sent: Mutex::default(),
                    masked: Mutex::default(),
                    size,
                    listed: Default::default(),
                    stripes: new_stripes(),
                    #[cfg(windows)]
                    c4,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        placed_count(size, card.is_some());
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + bias;
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        shadow.bias = bias;
        #[cfg(windows)]
        shadow.note_staging();
        let shadow = Arc::new(shadow);
        if let Some(card) = &shadow.card {
            card.listed.made(Arc::downgrade(&shadow));
            CARDED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Arc::downgrade(&shadow));
        }
        entry.shadow = Some(shadow);
    }
    let (found, found_end) = (entry.shadow.clone(), entry.end);
    if spans {
        span_out(buffer_span(&map, key, found_end));
    }
    found
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(
    windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    let (start, len) = if unsized_ask && tails() {
        let there = map
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened, or home
    // memory (`crate::vram_home`): the window is the title's own memory,
    // with nothing to copy.
    #[cfg(windows)]
    let home = crate::vram_home::placed(start, len).inspect(|_| crate::inplace::taken(true, len));
    #[cfg(not(windows))]
    let home = None;
    if let Some(placed) = home.or_else(|| crate::inplace::place_for(start, len, true)) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        tables_changed_over(Changed::LooseInPlace, start, start.saturating_add(len));
        return Some(shadow);
    }
    // S3.1: section views on the C4 table.
    #[cfg(windows)]
    if let Some(tabled) = Shadow::tabled(start, len, true) {
        let shadow = Arc::new(tabled);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        tables_changed_over(Changed::LooseInPlace, start, start.saturating_add(len));
        return Some(shadow);
    }
    // In a GPU upload heap, if asked for and there is room: one buffer in
    // the card's memory, which the CPU fills and shaders read.
    if let Some((buffer, data)) = window_upload_for(len) {
        crate::host::name(&buffer, || {
            format!("title memory {start:#x}+{len:#x} in a GPU upload heap")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.uploaded = len;
        let shadow = Arc::new(shadow);
        note(&shadow);
        map.insert((start, len), shadow.clone());
        tables_changed_over(Changed::LooseWindow, start, start.saturating_add(len));
        return Some(shadow);
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(start, len) {
        Some((on_card, c4)) => {
            crate::host::name(&on_card, || {
                format!("title memory {start:#x}+{len:#x} on the card")
            });
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                dirty_sorted: std::sync::atomic::AtomicBool::new(true),
                sent: Mutex::default(),
                masked: Mutex::default(),
                size: len,
                listed: Default::default(),
                stripes: new_stripes(),
                #[cfg(windows)]
                c4,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    #[cfg(windows)]
    shadow.note_staging();
    let shadow = Arc::new(shadow);
    if let Some(card) = &shadow.card {
        card.listed.made(Arc::downgrade(&shadow));
        CARDED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(&shadow));
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    tables_changed_over(Changed::LooseOther, start, start.saturating_add(len));
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> =
    Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `own_bytes`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    if len == 0 {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1
                || crate::host::references(&shadow.buffer) > 1
                || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_OWN_COPY=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{WINDOW, cover, grid, holder, longest_tail, tail_of, window_of};

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),             // ends below the ask
            (cell + 0x8_0000, 0x2_0000),  // holds its first half only
            (cell + 0x8_0000, 0x4_0000),  // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(
            holder(there.into_iter(), ask, end),
            Some((cell + 0x4_0000, 0x10_0000))
        );
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(
            holder(two.into_iter(), ask, end),
            Some((cell + 0x4_0000, 0x8_0000))
        );
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(
            tail_of(ask, ask + 1),
            (cell + 0x10_0000, WINDOW - 0x10_0000)
        );
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(
            longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1),
            None
        );
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(
            longest_tail(there.into_iter(), ask, ask + 1),
            Some(tail(0x8_0000))
        );
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(
            longest_tail(with_whole.into_iter(), ask, ask + 1),
            Some((cell, WINDOW))
        );
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(
            window_of(address, end, 256 << 10),
            (0xd_1234_0000, 256 << 10)
        );
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(
            window_of(address, end, 256 << 10),
            (0xd_1234_0000, 512 << 10)
        );
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(test)]
mod card_merge_tests {
    use super::{Card, STRIPES, Shadow, new_stripes};
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    /// A plain buffer on the software adapter: what a copy's `buffer` and
    /// its card's `staging` are; the merge never touches them.
    fn warp_buffer() -> Option<ID3D12Resource> {
        crate::gate::warp("shadow::warp_buffer");
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .ok()?;
            buffer
        }
    }

    /// The mixed landing the fetch inside flights must survive, on a real
    /// copy in the card's memory and its merge (`Shadow::card_merge_relay`):
    /// flights 5, 6, 7 in the air; 5 lands the old way with the queue's
    /// count at 7; the title wrote a byte that went up in send 7 into a
    /// piece flight 6's shaders write; 6 then lands from its own slot, which
    /// holds that byte as it was before send 7. The notes of sends are
    /// dropped as `card_dirty` drops them, below the mark the old-way fetch
    /// sets (`crate::host::fallback_fetched_mark`): with the mark at the
    /// landed plans' send the title's byte survives and the shader's write
    /// lands; with the mark at the fetch's count (as before the fix) the
    /// title's byte is put back to the card's older one.
    #[test]
    fn warp_a_title_byte_sent_after_a_flight_survives_its_slot() {
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let (title_byte, shader_byte) = (100usize, 200usize);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let land = |mark: u64| -> Vec<u8> {
            let mut title = content.clone();
            let mut side = content.clone();
            // The title's byte, refreshed into the CPU's side and sent up in send 7.
            title[title_byte] ^= 0x5a;
            side[title_byte] = title[title_byte];
            let mut shadow = Shadow::new(
                buffer.clone(),
                side.as_mut_ptr(),
                0,
                title.as_ptr() as u64,
                LEN as u64,
            );
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                dirty_sorted: std::sync::atomic::AtomicBool::new(true),
                sent: Mutex::new(vec![(title_byte, title_byte + 1, 7)].into()),
                masked: Mutex::default(),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
                listed: Default::default(),
                stripes: new_stripes(),
                #[cfg(windows)]
                c4: None,
            });
            // As `card_dirty` with the mark set by the old-way fetch.
            if let Some(card) = &shadow.card {
                card.sent.lock().unwrap().prune(mark);
            }
            // Flight 6's slot: the card's bytes behind its lists, before send 7.
            let mut slot = content.clone();
            slot[shader_byte] ^= 0xc3;
            let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new());
            assert!(written > 0);
            drop(shadow);
            title
        };
        let fixed = land(crate::host::fallback_fetched_mark(true, 7, Some(5)));
        assert_eq!(
            fixed[title_byte],
            content[title_byte] ^ 0x5a,
            "the title's byte was lost"
        );
        assert_eq!(
            fixed[shader_byte],
            content[shader_byte] ^ 0xc3,
            "the shader's write did not land"
        );
        // The mark at the fetch's count: the note of send 7 is gone and the
        // older card byte is taken for a shader's write.
        let before = land(7);
        assert_eq!(before[title_byte], content[title_byte]);
    }

    /// Masked pages through the relay's merge (`crate::merge_mask`), on a
    /// real copy in the card's memory: a fetch lands while one masked page
    /// is not sent yet and another went up after the fetch; a third went
    /// up before it. Flight 6's shaders wrote bytes interleaved with the
    /// masked ones, in the same dwords. The masked bytes of the first two
    /// stay the title's; every shader byte lands; the third page's bytes
    /// are the card's (equal to the CPU side, so nothing moves).
    #[test]
    fn warp_masked_title_bytes_survive_beside_shader_bytes_in_their_dwords() {
        use crate::merge_mask::{Masked, diff_mask};
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let mut title = content.clone();
        let mut side = content.clone();
        // Bytes 1 and 2 of each dword in [at, at + len): the title's; bytes
        // 0 and 3: flight 6's shaders'.
        let page = |at: usize, len: usize, title: &mut Vec<u8>, side: &mut Vec<u8>| {
            let old = side[at..at + len].to_vec();
            for i in at..at + len {
                if matches!(i % 4, 1 | 2) {
                    title[i] ^= 0x5a;
                    side[i] = title[i];
                }
            }
            let (bits, _) = diff_mask(&side[at..at + len], &old);
            Masked {
                at,
                len,
                bits: std::sync::Arc::new(bits),
            }
        };
        let unsent = page(1001, 3000, &mut title, &mut side);
        let after = page(9003, 2001, &mut title, &mut side);
        let before = page(20_000, 1000, &mut title, &mut side);
        let mut shadow = Shadow::new(
            buffer.clone(),
            side.as_mut_ptr(),
            0,
            title.as_ptr() as u64,
            LEN as u64,
        );
        let sent = {
            let mut notes = crate::sent_notes::SentNotes::default();
            notes.push_masked(&[before.clone()], 6);
            notes.push_masked(&[after.clone()], 7);
            notes
        };
        shadow.card = Some(Card {
            staging: staging.clone(),
            before: Mutex::new(None),
            dirty: Mutex::default(),
            dirty_sorted: std::sync::atomic::AtomicBool::new(true),
            sent: Mutex::new(sent),
            masked: Mutex::new(vec![unsent.clone()]),
            size: 0,
            listed: Default::default(),
            // The merge by page (`VICTORY_MERGE_STRIPES=1`).
            stripes: (0..STRIPES).map(|_| Mutex::new(())).collect(),
            #[cfg(windows)]
            c4: None,
        });
        // Flight 6's slot: the card had send 6 (the third page), not send
        // 7 nor the unsent page; its shaders wrote bytes 0 and 3 of the
        // dwords of all three pages.
        let mut slot = content.clone();
        slot[20_000..21_000].copy_from_slice(&side[20_000..21_000]);
        let shader = |i: usize| matches!(i % 4, 0 | 3);
        let in_pages = |i: usize| {
            [&unsent, &after, &before]
                .iter()
                .any(|m| (m.at..m.at + m.len).contains(&i))
        };
        for i in 0..LEN {
            if in_pages(i) && shader(i) {
                slot[i] ^= 0xc3;
            }
        }
        let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new());
        assert!(written > 0);
        drop(shadow);
        for i in 0..LEN {
            let want = if in_pages(i) && shader(i) {
                content[i] ^ 0xc3
            } else if in_pages(i) {
                content[i] ^ 0x5a
            } else {
                content[i]
            };
            assert_eq!(title[i], want, "byte {i}");
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// [`Shadow::differing`]'s cut `i` of `threads` over `[from, to)` of a copy
/// whose title memory starts at `start`: on a piece of title memory, never
/// below `from`. (Saturating: near the copy's start the piece the cut lies
/// in may begin before the copy does; it wrapped before, and the first
/// slice was never compared: fork pull request #1407, fxceless 81d54b06f.)
fn slice_cut(start: usize, from: usize, to: usize, threads: usize, i: usize) -> usize {
    if i == threads {
        return to;
    }
    let at = from + (to - from) / threads * i;
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod slice_cut_tests {
    /// A copy whose title memory starts 32 KiB into a piece: the first cut
    /// is its start, every cut lies on a piece or the range's ends, and the
    /// cuts go up.
    #[test]
    fn the_first_slice_starts_at_the_range() {
        let piece = super::PIECE;
        let start = 0x0012_3456_8000usize;
        let (from, to) = (0usize, 48 << 20);
        let threads = 3;
        let cuts: Vec<usize> = (0..=threads)
            .map(|i| super::slice_cut(start, from, to, threads, i))
            .collect();
        assert_eq!(cuts[0], from);
        assert_eq!(cuts[threads], to);
        assert!(cuts.windows(2).all(|w| w[0] <= w[1]), "{cuts:x?}");
        for &c in &cuts[1..threads] {
            assert_eq!((start + c) % piece, 0, "{c:#x}");
        }
    }
}

/// `VICTORY_LOOKUP_SPANS`: the span an answer of the tables is kept by
/// answers exactly the asks the tables' scan would answer the same.
#[cfg(test)]
mod span_tests {
    use super::{BTreeMap, Entry, WINDOW, buffer_span, window_span};

    fn map(entries: &[((u64, usize), u64)]) -> BTreeMap<(u64, usize), Entry> {
        entries
            .iter()
            .map(|&(k, end)| (k, Entry { end, shadow: None }))
            .collect()
    }

    /// The scan `lookup_tables` makes: the first of the 64 buffers that
    /// start at or below the ask, from the highest, that holds its end.
    fn scan(m: &BTreeMap<(u64, usize), Entry>, address: u64, end: u64) -> Option<(u64, usize)> {
        m.range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= end)
            .map(|(k, _)| *k)
    }

    #[test]
    fn a_buffer_span_answers_what_the_scan_answers_the_same() {
        // An outer buffer, one nested in it, a third after a gap.
        let m = map(&[
            ((0x1_0000, 1), 0x9_0000),
            ((0x4_0000, 2), 0x5_0000),
            ((0xa_0000, 3), 0xb_0000),
        ]);
        let mut checked = 0;
        for &(address, len) in &[
            (0x1_0100, 0x40),
            (0x2_0000, 0x100),
            (0x3_ff00, 0x100),
            (0x4_0010, 0x10),
            (0x4_ff00, 0x100),
            (0x5_0000, 0x10),
            (0x8_fff0, 0x10),
        ] {
            let end = address + len;
            let Some(key) = scan(&m, address, end) else {
                continue;
            };
            let span = buffer_span(&m, key, m[&key].end).expect("a span");
            // Every ask the span answers, the scan answers with the same buffer.
            for probe in (0..0xc_0000u64).step_by(0x800) {
                for plen in [1u64, 0x10, 0x100, 0x4000] {
                    if span.answers(probe, probe + plen) {
                        assert_eq!(
                            scan(&m, probe, probe + plen),
                            Some(key),
                            "{probe:#x}+{plen:#x} under {key:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100);
        // The outer buffer's span stops at the nested one's start.
        let outer = buffer_span(&m, (0x1_0000, 1), 0x9_0000).unwrap();
        assert!(outer.answers(0x3_ff00, 0x4_0000));
        assert!(!outer.answers(0x4_0000, 0x4_0010));
    }

    #[test]
    fn a_buffer_sharing_its_start_and_scanned_first_gives_no_span() {
        let m = map(&[((0x1_0000, 1), 0x2_0000), ((0x1_0000, 2), 0x1_8000)]);
        // An ask ending past 0x1_8000 finds (0x1_0000, 1); a shorter one would
        // find (0x1_0000, 2) first: no span for the first.
        assert_eq!(scan(&m, 0x1_0000, 0x1_9000), Some((0x1_0000, 1)));
        assert!(buffer_span(&m, (0x1_0000, 1), 0x2_0000).is_none());
        assert!(buffer_span(&m, (0x1_0000, 2), 0x1_8000).is_some());
    }

    #[test]
    fn a_window_span_needs_no_buffer_over_the_window() {
        let w = WINDOW;
        let m = map(&[((w * 3 + 0x100, 1), w * 3 + 0x200)]);
        // Window 1: clear.
        let span = window_span(&m, w + 0x40, w + 0x80).expect("a span");
        assert!(span.answers(w + 0x10_0000, w + 0x10_0100));
        assert!(!span.answers(w * 2 + 0x10, w * 2 + 0x20));
        for probe in (w..2 * w).step_by(0x1_0000) {
            if span.answers(probe, probe + 0x10) {
                assert_eq!(scan(&m, probe, probe + 0x10), None);
            }
        }
        // Window 3 holds a buffer: no span.
        assert!(window_span(&m, w * 3 + 0x1000, w * 3 + 0x1010).is_none());
        // A buffer below that reaches into window 2: no span.
        let m = map(&[((w * 2 - 0x100, 1), w * 2 + 0x100)]);
        assert!(window_span(&m, w * 2 + 0x1000, w * 2 + 0x1010).is_none());
    }
}
