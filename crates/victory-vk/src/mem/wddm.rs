//! Card memory that Windows moved to the PC's memory, and getting it back.
//!
//! **What happens.** WDDM's memory manager (VidMm) gives every process's
//! card allocations a place on the card while they fit. When they don't, it
//! moves the lowest-priority ones to the PC's memory (a *demotion*), and the
//! card then reads them over the bus: a demoted block of the sparse pool
//! reads at ~22 GB/s against ~180. Nothing of Vulkan's says so:
//! `VK_EXT_memory_budget` and DXGI count the allocation as before.
//!
//! **Why it lasted** (playtest 12-23, 4 h: a cutscene took usage from
//! 14.5 to 14.9 GB, frames went from 28 to 130 ms and stayed at ~90 after a
//! save was loaded and usage was back at 14.0; `mem::wddm_probe` repeats it):
//!
//! 1. VidMm brings demoted memory back in its own time, and only with a lot
//!    of room. Measured: 1.1 GB in 11 s with 2.5 GB free in the game (run
//!    2586), ~4 MB a second with 1.5 GB free in the probe, nothing in 13 s
//!    with 0.2-0.35 GB free (the playtest's case: usage stayed within 0.3 GB
//!    of the budget for its four minutes). Setting the priority again does
//!    nothing. A **new** allocation goes to the card at once: 448 MB made
//!    again and copied took 108 ms.
//! 2. The budget is not the line. The memory the driver keeps for itself
//!    (~300 MB here: the swapchain's, DLSS's) is in no usage figure, so
//!    the card was full ~100 MB *under* the budget, and everything that
//!    waits for "at the budget" (the texture burst, the kept mips' peak
//!    trim) had not begun.
//!
//! **What this does** (`VICTORY_VK_SPILL_RECOVERY`, on; `=0` off). A thread
//! of its own reads `D3DKMTQueryStatistics` ([`crate::platform::wddm_residency`])
//! every [`POLL_MS`]:
//!
//! - [`capacity`]: the usage at which the card is really full, which
//!   [`super::budget`] takes when it is under the system's budget; while
//!   memory is demoted, usage is over it by just that much, so every
//!   reclaim runs until there is room to bring it back;
//! - [`short`]: demoted memory, or under [`SHORT_ROOM`] left: "at the
//!   budget" for whatever keeps its hardest measures for that;
//! - **recovery**: with memory demoted and room on the card, it times a read
//!   of every sparse block on the card (a demoted one is several times
//!   slower), makes new memory for the slow ones, and has the submitter
//!   copy and rebind them ([`SubmitHandle::move_sparse_blocks`]): no address
//!   changes. The sparse pool has the lowest priority of all our card memory
//!   (`vram::priority`), so it is what a spike demotes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk;

use super::sparse::{BlockMove, SparsePool, alloc_block, block_bytes};
use crate::error::{Error, Result};
use crate::platform::WddmResidency;
use crate::submit::{DevRef, QueueKind, SubmitHandle};

const MB: u64 = 1 << 20;

/// How often the figures are read.
pub const POLL_MS: u64 = 250;
/// VidMm stops filling the card's segment about this much under its size
/// (the probe: 15,893 of 15,995 MB resident, whatever was asked for).
const SEGMENT_SPARE: u64 = 104 * MB;
/// Demoted bytes under this are the figures' noise (paging buffers come and
/// go; one demotion is 32 MB: the driver packs our 4 MB blocks into those).
const DEMOTED_MIN: u64 = 32 * MB;
/// Less room than this on the card is "at the budget" ([`short`]): what a
/// cutscene's textures took in one second (12-23: +330 MB in 5 s).
pub const SHORT_ROOM: u64 = 192 * MB;
/// Room a recovery leaves on the card.
const KEEP_ROOM: u64 = 64 * MB;
/// Blocks one move takes at the most (128 MB: ~6 ms of bus time while the
/// card waits, once in a frame or two that take 100 ms for being spilled).
const MOVE_BLOCKS: usize = 32;
/// Blocks the first move of a try takes (64 MB): whether it brings anything
/// back is known only afterwards ([`worked`]).
const TRY_BLOCKS: usize = 16;
/// Bytes read of each block to tell where it is (the first ones; a block is
/// 2 MB at the least). A quarter of it took the 3070 Ti 5 us from its own
/// memory and 12 from the PC's; this keeps the two well apart.
const LOOK: u64 = MB;
/// The longest a card item of ours is waited for.
const WAIT_NS: u64 = 2_000_000_000;
/// The pauses after tries that brought nothing back: the first, doubled
/// each time up to the longest.
const PAUSE_MS: u64 = 1_000;
const MAX_PAUSE_MS: u64 = 16_000;
/// Usage falling by this much since such a try is reason for the next one.
const FREED: u64 = 64 * MB;

/// `VICTORY_VK_SPILL_RECOVERY` (on; `=0` / `off`: no capacity, no
/// recovery, as v0.2.0).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wanted() != Some(false))
}

/// `VICTORY_VK_SPILL_MOVES` (on; `=0` / `off`: the capacity and [`short`]
/// alone, no block is moved): which half of the recovery does the work.
fn moves_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_SPILL_MOVES")
                .as_deref()
                .map(str::trim),
            Ok("0" | "off")
        )
    })
}

/// What the switch says, if anything.
fn wanted() -> Option<bool> {
    match std::env::var("VICTORY_VK_SPILL_RECOVERY")
        .as_deref()
        .map(str::trim)
    {
        Ok("0" | "off") => Some(false),
        Ok("1" | "on") => Some(true),
        _ => None,
    }
}

/// What one reading says, bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Figures {
    /// Our card memory that is not on the card.
    pub demoted: u64,
    /// What still fits on the card, for any process.
    pub room: u64,
    /// The device usage (`VK_EXT_memory_budget`'s, the whole process's) at
    /// which the card is full.
    pub capacity: u64,
    /// The other processes' bytes on the card.
    pub others: u64,
    /// The device usage itself.
    pub usage: u64,
}

/// WDDM's books against Vulkan's, over time.
///
/// Both count this process's allocations, WDDM by where they are, Vulkan by
/// where they were asked for: a demoted allocation leaves WDDM's figure for
/// the card and joins the one for elsewhere, while Vulkan's stay. Measured
/// on NVIDIA 621.40: elsewhere is Vulkan's host usage less 4-5 MB, all
/// through two games' runs; the card's is Vulkan's device usage plus the
/// driver's own memory (50 MB with nothing running, 316-338 in the game).
#[derive(Debug, Default)]
pub struct Books {
    /// The most the card's figure was over Vulkan's at a quiet reading: the
    /// driver's own. `None` before the first one.
    own: Option<i64>,
    /// Vulkan's device usage at the reading before.
    last: Option<u64>,
}

impl Books {
    /// [`Figures`] from WDDM's `r` and Vulkan's usage read just before and
    /// just after it (the device-local heaps', the others').
    ///
    /// What is elsewhere beyond Vulkan's host usage is what was demoted, as
    /// long as the card's figure fell too: else it is system memory Vulkan
    /// doesn't know of (DLSS's). The card's figure says only yes or no. It
    /// can't be learnt while memory is being made (an allocation joins
    /// WDDM's books at its first use, Vulkan's at once), and taken for the
    /// amount it told 462 MB of the 672 demoted, so 160 MB stayed behind.
    pub fn judge(&mut self, r: &WddmResidency, before: (u64, u64), after: (u64, u64)) -> Figures {
        let (device, host) = after;
        let own = r.local as i64 - device as i64;
        let over = r.elsewhere.saturating_sub(host.max(before.1));
        let quiet = |was: u64| was.abs_diff(device) < 16 * MB;
        if quiet(before.0) && self.last.is_some_and(quiet) {
            self.own = match self.own {
                Some(o) => Some(o.max(own)),
                // Never first from a reading with something elsewhere: it
                // would make that the normal state.
                None => (over < DEMOTED_MIN).then_some(own),
            };
        }
        self.last = Some(device);
        let fell = self.own.is_none_or(|o| o - own >= DEMOTED_MIN as i64 / 2);
        let demoted = if over >= DEMOTED_MIN && fell { over } else { 0 };
        let room = r
            .segment_limit
            .saturating_sub(SEGMENT_SPARE)
            .saturating_sub(r.segment_resident);
        Figures {
            demoted,
            room,
            capacity: device.saturating_sub(demoted) + room,
            others: r.segment_resident.saturating_sub(r.local),
            usage: device,
        }
    }
}

/// The last reading: when (pace ms + 1; 0: none), and its [`Figures`].
static LAST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// A reading older than this is not believed.
const STALE_MS: u64 = 2_000;

fn now_ms() -> u64 {
    crate::pace::now_ns() / 1_000_000 + 1
}

fn publish(f: &Figures) {
    for (a, v) in LAST[1..]
        .iter()
        .zip([f.demoted, f.room, f.capacity, f.others, f.usage])
    {
        a.store(v, Relaxed);
    }
    LAST[0].store(now_ms(), Relaxed);
}

/// The last reading, if there was one in the last [`STALE_MS`].
pub fn figures() -> Option<Figures> {
    let at = LAST[0].load(Relaxed);
    (at != 0 && now_ms().saturating_sub(at) <= STALE_MS).then(|| Figures {
        demoted: LAST[1].load(Relaxed),
        room: LAST[2].load(Relaxed),
        capacity: LAST[3].load(Relaxed),
        others: LAST[4].load(Relaxed),
        usage: LAST[5].load(Relaxed),
    })
}

/// The device usage at which the card is full, as of the last reading
/// ([`Figures::capacity`]); `None` without one.
pub fn capacity() -> Option<u64> {
    figures().filter(|_| on()).map(|f| f.capacity)
}

/// Whether the card is as good as full: memory of ours is demoted, or less
/// than [`SHORT_ROOM`] is left.
pub fn short() -> bool {
    figures().is_some_and(|f| on() && (f.demoted > 0 || f.room < SHORT_ROOM))
}

/// Counters for the 10 s line, all time: demotions seen (from none), polls
/// with memory demoted, reads of the pool's blocks, blocks found slow,
/// blocks moved, microseconds in the moves, tries without room, tries that
/// failed, tries that brought nothing back.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const S_SPILLS: usize = 0;
const S_POLLS: usize = 1;
const S_LOOKS: usize = 2;
const S_SLOW: usize = 3;
const S_MOVED: usize = 4;
const S_MOVE_US: usize = 5;
const S_NO_ROOM: usize = 6;
const S_FAILED: usize = 7;
const S_FUTILE: usize = 8;

/// `demoted_mb=… room_mb=… …` for the allocator line; `off` without figures.
pub fn report() -> String {
    let Some(f) = figures() else {
        return "off".into();
    };
    let s: [u64; 9] = std::array::from_fn(|i| STATS[i].load(Relaxed));
    format!(
        "on={} demoted_mb={} room_mb={} capacity_mb={} others_mb={} spills={} spilled_polls={} looks={} slow_blocks={} moved_blocks={} move_ms={:.1} no_room={} failed={} futile={}",
        u8::from(on()),
        f.demoted >> 20,
        f.room >> 20,
        f.capacity >> 20,
        f.others >> 20,
        s[S_SPILLS],
        s[S_POLLS],
        s[S_LOOKS],
        s[S_SLOW],
        s[S_MOVED],
        s[S_MOVE_US] as f64 / 1e3,
        s[S_NO_ROOM],
        s[S_FAILED],
        s[S_FUTILE],
    )
}

/// The blocks read over the bus, by their reads' `speeds` (any unit), the
/// slowest first and at most `most`: under half the 90th percentile. A
/// block on the card reads at 100-180 GB/s (less while the compute queue is
/// busy, all blocks alike), a demoted one at the bus's 22-26 (PCIe 4) or
/// 45-55 (PCIe 5). With nine blocks in ten demoted there is no telling, and
/// none is named.
pub fn slow_blocks(speeds: &[f32], most: usize) -> Vec<usize> {
    if speeds.is_empty() {
        return Vec::new();
    }
    let mut s = speeds.to_vec();
    s.sort_unstable_by(f32::total_cmp);
    let line = s[(s.len() - 1) * 9 / 10] * 0.5;
    let mut slow: Vec<usize> = (0..speeds.len()).filter(|&i| speeds[i] < line).collect();
    slow.sort_by(|&a, &b| speeds[a].total_cmp(&speeds[b]));
    slow.truncate(most);
    slow
}

/// Whether moving `moved` bytes of demoted blocks was worth it: at least
/// half of them left the PC's memory (`before` and `after`: what was demoted).
///
/// With the card full a move brings nothing back, whatever the figures say
/// of room (VidMm leaves 130-350 MB it doesn't use): the new blocks push
/// others of the pool out. Run 2594 moved 1,125 blocks in 16 s that way, with
/// 1.1 GB demoted all along and frames of 134-282 ms for 85 without.
pub fn worked(moved: u64, before: u64, after: u64) -> bool {
    moved > 0 && before.saturating_sub(after) >= moved / 2
}

/// When recovery tries next: after two readings in a row with memory
/// demoted, then at once for as long as tries bring memory back
/// ([`worked`]). After one that doesn't, at twice the pause of the last such
/// try, or once [`FREED`] bytes of usage have gone since.
#[derive(Debug, Default)]
pub struct Pace {
    seen: u32,
    pause_ms: u64,
    next_ms: u64,
    /// The usage at the last try that brought nothing back.
    futile_at: Option<u64>,
}

/// What the watch does with a reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Nothing is demoted (`true`: something was until now).
    Clear(bool),
    /// Memory is demoted: wait (`true`: for room on the card).
    Wait(bool),
    /// Bring back up to this many bytes.
    Recover(u64),
}

impl Pace {
    pub fn step(&mut self, f: &Figures, now_ms: u64) -> Step {
        if f.demoted == 0 {
            let was = self.seen > 0;
            *self = Pace::default();
            return Step::Clear(was);
        }
        self.seen = self.seen.saturating_add(1);
        let freed = self.futile_at.is_some_and(|u| f.usage + FREED <= u);
        if self.seen < 2 || (now_ms < self.next_ms && !freed) {
            return Step::Wait(false);
        }
        // A move makes the new blocks before it frees the old ones.
        let fits = f.room.saturating_sub(KEEP_ROOM);
        if fits < DEMOTED_MIN {
            return Step::Wait(true);
        }
        Step::Recover(fits)
    }

    /// A try is over, with `usage` now; `good`: it brought memory back.
    pub fn tried(&mut self, good: bool, usage: u64, now_ms: u64) {
        self.pause_ms = if good {
            0
        } else {
            (self.pause_ms * 2).clamp(PAUSE_MS, MAX_PAUSE_MS)
        };
        self.futile_at = (!good).then_some(usage);
        self.next_ms = now_ms + self.pause_ms;
    }
}

/// The spike test's memory that no usage figure of ours counts (0 without the
/// test): it stands for the driver's own, and makes the playtest's state of
/// 12-23, a full card with usage under the budget.
pub(super) fn hidden() -> u64 {
    HIDDEN.load(Relaxed)
}

static HIDDEN: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_VK_SPIKE_TEST=<start s>:<MB>:<hold s>[h][,...]` (tests; off): card
/// memory of the highest priority taken `start` seconds after the backend
/// was made and given back `hold` seconds later: a cutscene's spike, at
/// will. Several may overlap (one that goes soon and one that stays leave
/// the card with little room). With the recovery off the watch still runs then, and only says what
/// it sees.
///
/// With an `h` the memory is [`hidden`].
fn spikes(v: &str) -> Vec<Spike> {
    v.split(',')
        .filter_map(|s| {
            let s = s.trim();
            let (s, hidden) = s.strip_suffix('h').map_or((s, false), |s| (s, true));
            let mut n = s.split(':').map(|x| x.trim().parse::<u64>().ok());
            Some(Spike {
                start: n.next()??,
                mb: n.next()??,
                hold: n.next()??,
                hidden,
            })
        })
        .collect()
}

/// One spike of the test: seconds and MB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spike {
    start: u64,
    mb: u64,
    hold: u64,
    hidden: bool,
}

/// The watch thread; stopped and joined when dropped (before the submitter
/// and the device go).
pub struct Watch {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watch {
    /// Starts the thread, unless switched off (and no spike test is asked
    /// for), the system has no figures (Linux), or the card isn't NVIDIA's
    /// ([`Books`] is measured there; `VICTORY_VK_SPILL_RECOVERY=1` starts it
    /// on any).
    pub fn start(
        dev: DevRef,
        sparse: &Arc<Mutex<SparsePool>>,
        submit: SubmitHandle,
    ) -> Option<Watch> {
        if !on() {
            tracing::info!("vk spill recovery: off (VICTORY_VK_SPILL_RECOVERY=0)");
        }
        let asked = on() || std::env::var_os("VICTORY_VK_SPIKE_TEST").is_some();
        let known = dev.props.vendor_id == crate::device::NVIDIA || wanted() == Some(true);
        if !asked || !known {
            return None;
        }
        let luid = super::device_luid(&dev)?;
        let first = crate::platform::wddm_residency(luid)?;
        tracing::info!(
            segment_mb = first.segment_limit >> 20,
            resident_mb = first.segment_resident >> 20,
            "vk spill recovery: watching what WDDM demotes (VICTORY_VK_SPILL_RECOVERY)"
        );
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let mut w = Worker::new(dev, sparse.clone(), submit, luid);
        let seen = stop.clone();
        let thread = std::thread::Builder::new()
            .name("vk-spill-watch".into())
            .spawn(move || {
                loop {
                    let g = seen.0.lock().unwrap_or_else(|e| e.into_inner());
                    let (g, _) = seen
                        .1
                        .wait_timeout_while(g, Duration::from_millis(POLL_MS), |s| !*s)
                        .unwrap_or_else(|e| e.into_inner());
                    if *g {
                        break;
                    }
                    drop(g);
                    w.tick();
                }
                w.end();
            })
            .ok()?;
        Some(Watch {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        *self.stop.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.stop.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Worker {
    dev: DevRef,
    sparse: Arc<Mutex<SparsePool>>,
    submit: SubmitHandle,
    luid: [u8; 8],
    books: Books,
    pace: Pace,
    /// When the demotion in progress was first seen, and its most bytes.
    since: Option<(Instant, u64)>,
    spikes: Vec<Spike>,
    /// The spike test's memory, each with when it goes (seconds since
    /// `began`) and its [`hidden`] bytes.
    held: Vec<(u64, u64, Vec<crate::device::Buf>)>,
    began: Instant,
}

impl Worker {
    fn new(
        dev: DevRef,
        sparse: Arc<Mutex<SparsePool>>,
        submit: SubmitHandle,
        luid: [u8; 8],
    ) -> Worker {
        Worker {
            dev,
            sparse,
            submit,
            luid,
            books: Books::default(),
            pace: Pace::default(),
            since: None,
            spikes: std::env::var("VICTORY_VK_SPIKE_TEST")
                .map(|v| spikes(&v))
                .unwrap_or_default(),
            held: Vec::new(),
            began: Instant::now(),
        }
    }

    fn lock_pool(&self) -> std::sync::MutexGuard<'_, SparsePool> {
        self.sparse.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read(&mut self) -> Option<Figures> {
        let usage = || {
            let b = super::usage(&self.dev);
            (b.device_usage, b.host_usage)
        };
        let before = usage();
        let r = crate::platform::wddm_residency(self.luid)?;
        let f = self.books.judge(&r, before, usage());
        publish(&f);
        Some(f)
    }

    fn tick(&mut self) {
        self.spike_tick();
        let Some(f) = self.read() else { return };
        if f.demoted > 0 {
            STATS[S_POLLS].fetch_add(1, Relaxed);
            match &mut self.since {
                Some((_, most)) => *most = f.demoted.max(*most),
                None => {
                    self.since = Some((Instant::now(), f.demoted));
                    STATS[S_SPILLS].fetch_add(1, Relaxed);
                    tracing::warn!(
                        demoted_mb = f.demoted >> 20,
                        room_mb = f.room >> 20,
                        capacity_mb = f.capacity >> 20,
                        others_mb = f.others >> 20,
                        "vk spill: WDDM moved card memory of ours to the PC's memory"
                    );
                }
            }
        }
        match self.pace.step(&f, now_ms()) {
            Step::Clear(false) | Step::Wait(false) => {}
            Step::Clear(true) => {
                if let Some((t, most)) = self.since.take() {
                    tracing::info!(
                        after_ms = t.elapsed().as_millis() as u64,
                        most_mb = most >> 20,
                        room_mb = f.room >> 20,
                        report = %report(),
                        "vk spill: over, all card memory of ours is on the card again"
                    );
                }
            }
            Step::Wait(true) => {
                STATS[S_NO_ROOM].fetch_add(1, Relaxed);
            }
            Step::Recover(_) if !on() || !moves_on() => {}
            Step::Recover(fits) => {
                let t = Instant::now();
                let (moved, good) = match self.recover(&f, fits) {
                    Ok(r) => r,
                    Err(e) => {
                        STATS[S_FAILED].fetch_add(1, Relaxed);
                        tracing::warn!(error = %e, "vk spill: a recovery failed");
                        (0, false)
                    }
                };
                if !good {
                    STATS[S_FUTILE].fetch_add(1, Relaxed);
                }
                let after = self.read().unwrap_or_default();
                self.pace.tried(good, after.usage, now_ms());
                tracing::info!(
                    moved_blocks = moved,
                    good,
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    demoted_before_mb = f.demoted >> 20,
                    demoted_mb = after.demoted >> 20,
                    room_mb = after.room >> 20,
                    "vk spill: demoted sparse blocks made again on the card"
                );
            }
        }
    }

    /// Finds the pool's demoted blocks and moves them, a few to begin with
    /// and then more for as long as that brings memory back and there is room;
    /// the blocks moved, and whether the last ones came back. The pool frees
    /// no block meanwhile.
    fn recover(&mut self, f: &Figures, fits: u64) -> Result<(usize, bool)> {
        let (blocks, ty) = {
            let mut p = self.lock_pool();
            (p.hold_blocks(), p.block_type())
        };
        let r = self.recover_of(&blocks, ty, f.demoted, fits);
        self.lock_pool().release_blocks();
        r
    }

    fn recover_of(
        &mut self,
        blocks: &[(u32, vk::DeviceMemory)],
        ty: u32,
        mut demoted: u64,
        mut fits: u64,
    ) -> Result<(usize, bool)> {
        let memory: Vec<vk::DeviceMemory> = blocks.iter().map(|b| b.1).collect();
        let speeds = self.look(&memory)?;
        STATS[S_LOOKS].fetch_add(1, Relaxed);
        // The figures say how much there is to find; half as many again, as
        // a block can be slow only for being read at a bad moment.
        let want = (demoted / block_bytes()) as usize;
        let slow = slow_blocks(&speeds, want + want / 2 + 8);
        STATS[S_SLOW].fetch_add(slow.len() as u64, Relaxed);
        let (mut moved, mut good) = (0, false);
        while moved < slow.len() {
            let n = (slow.len() - moved)
                .min(if moved == 0 { TRY_BLOCKS } else { MOVE_BLOCKS })
                .min((fits / block_bytes()) as usize);
            let from: Vec<_> = slow[moved..moved + n].iter().map(|&i| blocks[i]).collect();
            let t = Instant::now();
            let Some((n, epoch, freed)) = self.move_part(&from, ty)? else {
                break;
            };
            // One part at a time: the title's work goes in between. Then
            // until the old memory is freed (the retire queue's thread),
            // which is when it leaves the figures.
            self.submit.wait_epoch(epoch, WAIT_NS)?;
            let until = Instant::now() + Duration::from_millis(250);
            while !freed.load(Relaxed) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(2));
            }
            STATS[S_MOVE_US].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            moved += n;
            let Some(f) = self.read() else { break };
            // The last few blocks are under what the figures can tell
            // ([`DEMOTED_MIN`]), but each was timed: they go too.
            good = demoted == 0 || worked(n as u64 * block_bytes(), demoted, f.demoted);
            if !good {
                break;
            }
            // The room may have gone to the title meanwhile.
            (demoted, fits) = (f.demoted, f.room.saturating_sub(KEEP_ROOM));
        }
        Ok((moved, good))
    }

    /// Moves `from` (block, memory) to new memory: how many went, the epoch
    /// at which they have, and what is set once the old memory is freed after
    /// it. `None`: none could (or `from` is empty).
    fn move_part(
        &self,
        from: &[(u32, vk::DeviceMemory)],
        ty: u32,
    ) -> Result<Option<(usize, victory_mem::GpuEpoch, Arc<AtomicBool>)>> {
        let freed = Arc::new(AtomicBool::new(false));
        let mut m = Moving {
            freed: freed.clone(),
            dev: self.dev.clone(),
            moves: Vec::new(),
            buffers: Vec::new(),
            moved: false,
        };
        for &(block, old) in from {
            // Refused (the card is out of memory or of allocations): move
            // what there is.
            let Ok(new) = alloc_block(&self.dev, ty) else {
                break;
            };
            crate::vram::made(crate::vram::Site::Sparse, block_bytes());
            m.moves.push(BlockMove { block, old, new });
            for memory in [old, new] {
                m.buffers.push(self.over(memory, block_bytes())?);
            }
        }
        let regions = [vk::BufferCopy::default().size(block_bytes())];
        let sent =
            self.submit
                .move_sparse_blocks(&self.sparse, &m.moves, &mut |d: &ash::Device, cb| {
                    for b in m.buffers.chunks_exact(2) {
                        // SAFETY: recording; both buffers cover a whole block.
                        unsafe { d.cmd_copy_buffer(cb, b[0], b[1], &regions) };
                    }
                });
        let epoch = match sent {
            Ok(Some(e)) => e,
            Ok(None) => return Ok(None),
            // The submitter has failed for good, and the card may have half
            // of the move: nothing of it is destroyed.
            Err(e) => {
                std::mem::forget(m);
                return Err(e);
            }
        };
        m.moved = true;
        let n = m.moves.len();
        STATS[S_MOVED].fetch_add(n as u64, Relaxed);
        self.submit.retire_after(epoch, Box::new(move || drop(m)));
        Ok(Some((n, epoch, freed)))
    }

    /// A transfer buffer over the first `size` bytes of `memory`.
    fn over(&self, memory: vk::DeviceMemory, size: u64) -> Result<vk::Buffer> {
        let d = &self.dev.device;
        let mut share = [0u32; 3];
        let bci = self.dev.share_copy_lane(
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
            &mut share,
        );
        // SAFETY: valid create info.
        let b = unsafe { d.create_buffer(&bci, None) }
            .map_err(|r| Error::vk("vkCreateBuffer (sparse move)", r))?;
        // SAFETY: a fresh buffer over live memory of the pool's type, which
        // a transfer buffer of this size takes (`SparsePool::new` checked it
        // for its zero page).
        if let Err(r) = unsafe { d.bind_buffer_memory(b, memory, 0) } {
            // SAFETY: never used.
            unsafe { d.destroy_buffer(b, None) };
            return Err(Error::vk("vkBindBufferMemory (sparse move)", r));
        }
        Ok(b)
    }

    /// GB/s at which the card reads the first [`LOOK`] bytes of each of
    /// `memory` (the caller keeps it alive), one after another.
    fn look(&self, memory: &[vk::DeviceMemory]) -> Result<Vec<f32>> {
        let d = &self.dev.device;
        if memory.is_empty() {
            return Ok(Vec::new());
        }
        let n = memory.len() as u32;
        let mut l = Looking {
            dev: self.dev.clone(),
            buffers: Vec::with_capacity(memory.len()),
            sink: None,
            pool: vk::QueryPool::null(),
        };
        l.sink = Some(
            self.dev
                .buffer(
                    LOOK,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .map_err(Error::Other)?,
        );
        let sink = l.sink.as_ref().map_or(vk::Buffer::null(), |s| s.buffer);
        for &m in memory {
            l.buffers.push(self.over(m, LOOK)?);
        }
        let qci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2 * n);
        // SAFETY: valid create info; `hostQueryReset` is on (`device`).
        unsafe {
            l.pool = d
                .create_query_pool(&qci, None)
                .map_err(|r| Error::vk("vkCreateQueryPool (spill)", r))?;
            d.reset_query_pool(l.pool, 0, 2 * n);
        }
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(all)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(all)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
        let regions = [vk::BufferCopy::default().size(LOOK)];
        // Not on the copy lane (`run_item_ex`): its engines read the card's
        // own memory little faster than the bus.
        let (q, value, epoch) = self.submit.run_item_ex(
            QueueKind::Transfer,
            victory_mem::GpuEpoch::default(),
            &mut |d, cb| {
                // SAFETY: recording; the buffers, the sink and the pool live
                // until the item has run (`Looking` goes after its epoch).
                unsafe {
                    d.cmd_pipeline_barrier2(cb, &dep);
                    for (i, &b) in l.buffers.iter().enumerate() {
                        let i = 2 * i as u32;
                        d.cmd_write_timestamp2(cb, all, l.pool, i);
                        d.cmd_copy_buffer(cb, b, sink, &regions);
                        d.cmd_pipeline_barrier2(cb, &dep);
                        d.cmd_write_timestamp2(cb, all, l.pool, i + 1);
                    }
                }
            },
        )?;
        let done = self.submit.wait_queue(q, value, WAIT_NS);
        if !matches!(done, Ok(true)) {
            self.submit.retire_after(epoch, Box::new(move || drop(l)));
            done?;
            return Err(Error::Other(
                "the read of the pool's blocks timed out".into(),
            ));
        }
        let mut t = vec![0u64; 2 * memory.len()];
        // SAFETY: the item has run: every query is written.
        unsafe { d.get_query_pool_results(l.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64) }
            .map_err(|r| Error::vk("vkGetQueryPoolResults (spill)", r))?;
        let ns = self.dev.props.limits.timestamp_period;
        Ok(t.chunks_exact(2)
            .map(|t| LOOK as f32 / (t[1].saturating_sub(t[0]) as f32 * ns).max(1.0))
            .collect())
    }

    fn spike_tick(&mut self) {
        let at = self.began.elapsed().as_secs();
        self.spike_end(at);
        while let Some(i) = self
            .spikes
            .iter()
            .position(|s| (s.start..s.start + s.hold).contains(&at))
        {
            let Spike {
                start,
                mb,
                hold,
                hidden,
            } = self.spikes.remove(i);
            let mut held = Vec::new();
            for _ in 0..mb.div_ceil(64) {
                match self.dev.buffer(
                    64 * MB,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                ) {
                    Ok(b) => held.push(b),
                    Err(_) => break,
                }
            }
            tracing::warn!(
                mb = held.len() * 64,
                hold_s = hold,
                hidden,
                "vk spike test: card memory taken (VICTORY_VK_SPIKE_TEST)"
            );
            let r = self.submit.run_item(
                QueueKind::Transfer,
                victory_mem::GpuEpoch::default(),
                &mut |d, cb| {
                    for b in &held {
                        // SAFETY: recording; ours until the epoch passes
                        // (`spike_end` waits a second at the least).
                        unsafe { d.cmd_fill_buffer(cb, b.buffer, 0, vk::WHOLE_SIZE, 0) };
                    }
                },
            );
            if let Ok(e) = r {
                let _ = self.submit.wait_epoch(e, WAIT_NS);
            }
            let bytes = if hidden {
                held.len() as u64 * 64 * MB
            } else {
                0
            };
            HIDDEN.fetch_add(bytes, Relaxed);
            self.held.push((start + hold, bytes, held));
        }
    }

    /// Gives back the spikes whose time is up at `at` seconds.
    fn spike_end(&mut self, at: u64) {
        for (_, bytes, held) in self.held.extract_if(.., |h| at >= h.0) {
            HIDDEN.fetch_sub(bytes, Relaxed);
            tracing::warn!(
                mb = held.len() * 64,
                "vk spike test: card memory given back"
            );
            for b in &held {
                self.dev.free(b);
            }
        }
    }

    fn end(&mut self) {
        self.spike_end(u64::MAX);
    }
}

/// A move under way: its buffers, and the memory that goes when it is
/// dropped (the old once `moved`, else the new).
struct Moving {
    dev: DevRef,
    moves: Vec<BlockMove>,
    buffers: Vec<vk::Buffer>,
    moved: bool,
    freed: Arc<AtomicBool>,
}

// SAFETY: Vulkan handles, used by one thread at a time.
unsafe impl Send for Moving {}

impl Drop for Moving {
    fn drop(&mut self) {
        let d = &self.dev.device;
        // SAFETY: ours; dropped once the card is done with the move, or
        // before anything of it was submitted.
        unsafe {
            for &b in &self.buffers {
                d.destroy_buffer(b, None);
            }
            for m in &self.moves {
                let gone = if self.moved { m.old } else { m.new };
                crate::vram::mem_freed(gone);
                crate::vram::freed(crate::vram::Site::Sparse, block_bytes());
                d.free_memory(gone, None);
            }
        }
        self.freed.store(true, Relaxed);
    }
}

/// [`Worker::look`]'s objects.
struct Looking {
    dev: DevRef,
    buffers: Vec<vk::Buffer>,
    sink: Option<crate::device::Buf>,
    pool: vk::QueryPool,
}

// SAFETY: Vulkan handles, used by one thread at a time.
unsafe impl Send for Looking {}

impl Drop for Looking {
    fn drop(&mut self) {
        // SAFETY: ours; dropped once the item that uses them has run, or
        // before it was submitted.
        unsafe {
            for &b in &self.buffers {
                self.dev.device.destroy_buffer(b, None);
            }
            self.dev.device.destroy_query_pool(self.pool, None);
        }
        if let Some(s) = self.sink.take() {
            self.dev.free(&s);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::cell::Cell;

    use victory_mem::{ArenaId, Bind, PAGE, PhysPage, SectionId};

    use super::*;
    use crate::submit::tests::{Rig, rig};
    use crate::testkit::Kit;

    const SECOND: u64 = 1_000_000_000;

    /// A pool of its own with `n` pages backed, page `i` bound at
    /// `i * PAGE` and at [`alias`]`(i)`.
    pub(crate) fn pool_of(k: &'static Kit, r: &Rig, n: u32) -> Arc<Mutex<SparsePool>> {
        let mut p = SparsePool::new(&k.dev, ArenaId(9)).unwrap();
        let pages: Vec<PhysPage> = (0..n)
            .map(|page| PhysPage {
                section: SectionId(1),
                page,
            })
            .collect();
        let backed = p.back(&k.dev, &pages).unwrap();
        let binds: Vec<Bind> = backed
            .iter()
            .flat_map(|&(page, b)| {
                [u64::from(page.page) * PAGE, alias(page.page)].map(|va| Bind { va, to: Some(b) })
            })
            .collect();
        p.bind(&binds);
        // The first operation of the pool's: as a release flushes it.
        let p = Arc::new(Mutex::new(p));
        r.h.flush_pool_for_test(&p);
        p
    }

    /// The blocks of `pool` the card reads slowly now.
    pub(crate) fn slow_now(k: &'static Kit, r: &Rig, pool: &Arc<Mutex<SparsePool>>) -> Vec<usize> {
        let w = Worker::new(DevRef::Static(&k.dev), pool.clone(), r.h.clone(), [0; 8]);
        let blocks = pool.lock().unwrap().hold_blocks();
        let memory: Vec<_> = blocks.iter().map(|b| b.1).collect();
        let speeds = w.look(&memory).unwrap();
        pool.lock().unwrap().release_blocks();
        slow_blocks(&speeds, usize::MAX)
    }

    fn alias(i: u32) -> u64 {
        (8 << 30) + (100_000 - u64::from(i)) * PAGE
    }

    fn full(k: &Kit, cb: vk::CommandBuffer) {
        k.dev.barrier(cb);
    }

    /// The moves while title work on both queues keeps writing and reading
    /// the pool, some of it still ahead of each move on the card and some
    /// submitted right behind it: every read sees the last write, at either
    /// address of a page, and at the end every page holds its last write.
    /// The old memory is freed at each move's epoch, so work that still
    /// named it would fault.
    #[test]
    fn vk_gpu_spill_moved_blocks_keep_every_write_and_every_alias() {
        let Some(k) = Kit::for_test() else { return };
        let (dev, d) = (&k.dev, &k.dev.device);
        let r = rig(k);
        let per = super::super::sparse::block_pages();
        let n = 3 * per + 7;
        let pool = pool_of(k, &r, n);
        let buffer = pool.lock().unwrap().buffer;
        let w = Worker::new(DevRef::Static(dev), pool.clone(), r.h.clone(), [0; 8]);
        // Something to keep the card behind the host.
        let big = dev
            .buffer(
                256 << 20,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap();
        let last: Vec<Cell<u32>> = (0..n).map(|_| Cell::new(0)).collect();
        // Queue `q` has the pages of its parity to itself; word `100 + q *
        // 400 + round` of `vals` is what its round read.
        let round = |q: u32, i: u32| {
            let queue = [QueueKind::Graphics, QueueKind::Compute][q as usize];
            let write = (i * 26 + q) % (n - 1) / 2 * 2 + q;
            let read = (i * 14 + q) % (n - 1) / 2 * 2 + q;
            let value = 0x1000 * (q + 1) + i;
            let want = if read == write {
                value
            } else {
                last[read as usize].get()
            };
            last[write as usize].set(value);
            let at = |p: u32| {
                if i % 3 == 0 {
                    alias(p)
                } else {
                    u64::from(p) * PAGE
                }
            };
            let record = |cb: vk::CommandBuffer| {
                full(k, cb);
                // SAFETY: recording; every range is inside its buffer.
                unsafe {
                    if q == 0 {
                        d.cmd_fill_buffer(cb, big.buffer, 0, vk::WHOLE_SIZE, i);
                    }
                    d.cmd_fill_buffer(cb, buffer, at(write), PAGE, value);
                    full(k, cb);
                    let c = [vk::BufferCopy::default()
                        .src_offset(at(read) + PAGE - 4)
                        .dst_offset(u64::from(100 + q * 400 + i) * 4)
                        .size(4)];
                    d.cmd_copy_buffer(cb, buffer, r.vals.buffer, &c);
                }
                full(k, cb);
            };
            let l = r.list_on(dev, queue, vec![(None, vec![], &record)]);
            r.s.submit(dev, queue, vec![l], i).unwrap();
            want
        };
        const ROUNDS: u32 = 240;
        let mut wants = [Vec::new(), Vec::new()];
        let mut moves = 0;
        for i in 0..ROUNDS {
            for q in 0..2 {
                wants[q as usize].push(round(q, i));
            }
            if i % 8 == 3 {
                let blocks = pool.lock().unwrap().hold_blocks();
                assert_eq!(blocks.len(), 4);
                let ty = pool.lock().unwrap().block_type();
                let one = (i / 8 % 4) as usize;
                let from = if i % 16 == 3 {
                    &blocks[..]
                } else {
                    &blocks[one..=one]
                };
                let (n, epoch, _) = w.move_part(from, ty).unwrap().unwrap();
                assert_eq!(n, from.len());
                pool.lock().unwrap().release_blocks();
                moves += n;
                // Half of the moves are waited for, the rest are not.
                if i % 32 == 3 {
                    assert!(r.h.wait_epoch(epoch, 10 * SECOND).unwrap());
                }
            }
        }
        assert_eq!(moves, 15 * 5);
        assert!(r.h.wait_epoch(r.h.submitted(), 20 * SECOND).unwrap());
        for (q, w) in wants.iter().enumerate() {
            for (i, &want) in w.iter().enumerate() {
                assert_eq!(r.get(100 + q * 400 + i), want, "queue {q} round {i}");
            }
        }
        // Every page whole, at both of its addresses.
        let back = dev
            .buffer(
                u64::from(2 * n) * PAGE,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let l = r.list(
            dev,
            vec![(None, vec![], &|cb| {
                full(k, cb);
                let c: Vec<_> = (0..n)
                    .flat_map(|p| [(p, u64::from(p) * PAGE), (n + p, alias(p))])
                    .map(|(to, from)| {
                        vk::BufferCopy::default()
                            .src_offset(from)
                            .dst_offset(u64::from(to) * PAGE)
                            .size(PAGE)
                    })
                    .collect();
                // SAFETY: recording; inside both buffers.
                unsafe { d.cmd_copy_buffer(cb, buffer, back.buffer, &c) };
                dev.host_read_barrier(cb);
            })],
        );
        let e =
            r.s.submit(dev, QueueKind::Graphics, vec![l], ROUNDS)
                .unwrap();
        assert!(r.h.wait_epoch(e, 10 * SECOND).unwrap());
        for (i, page) in back.words().chunks_exact(PAGE as usize / 4).enumerate() {
            let want = last[i % n as usize].get();
            // A page never written has no defined bytes.
            if want != 0 {
                assert!(page.iter().all(|&x| x == want), "page {i}: not {want:#x}");
            }
        }
        dev.free(&back);
        dev.free(&big);
        drop(w);
        r.end(dev);
        Arc::into_inner(pool)
            .unwrap()
            .into_inner()
            .unwrap()
            .destroy(dev);
        k.vvl_check().unwrap();
    }

    /// The read that tells demoted blocks: with room on the card, blocks all
    /// read far faster than any bus, and none is named slow.
    #[test]
    fn vk_gpu_spill_look_times_every_block() {
        let Some(k) = Kit::for_test() else { return };
        let r = rig(k);
        let pool = pool_of(k, &r, 5 * super::super::sparse::block_pages());
        let w = Worker::new(DevRef::Static(&k.dev), pool.clone(), r.h.clone(), [0; 8]);
        let blocks = pool.lock().unwrap().hold_blocks();
        let memory: Vec<_> = blocks.iter().map(|b| b.1).collect();
        let speeds = w.look(&memory).unwrap();
        eprintln!("GB/s: {speeds:?}");
        assert_eq!(speeds.len(), 5);
        assert!(speeds.iter().all(|&s| s > 0.0));
        assert!(w.look(&[]).unwrap().is_empty());
        // Held blocks stay, whatever is given back; then they go.
        let all: Vec<_> = (0..5)
            .flat_map(|block| {
                (0..super::super::sparse::block_pages())
                    .map(move |page| victory_mem::Backing { block, page })
            })
            .collect();
        {
            let mut p = pool.lock().unwrap();
            assert_eq!(p.reclaim_and_free_with_cushion(&k.dev.device, &all, 0), 0);
            assert_eq!(p.hold_blocks().len(), 5);
            p.release_blocks();
            let freed = p.reclaim_and_free_with_cushion(&k.dev.device, &[], 0);
            assert_eq!(freed, 5 * block_bytes());
        }
        drop(w);
        r.end(&k.dev);
        Arc::into_inner(pool)
            .unwrap()
            .into_inner()
            .unwrap()
            .destroy(&k.dev);
        k.vvl_check().unwrap();
    }

    fn wddm(resident: u64, local: u64, elsewhere: u64) -> WddmResidency {
        WddmResidency {
            segment_limit: 15_995 * MB,
            segment_resident: resident * MB,
            segment_evicted: 0,
            local: local * MB,
            elsewhere: elsewhere * MB,
        }
    }

    #[test]
    fn vk_cpu_spill_figures_of_the_house_and_of_the_probe() {
        let judge = |b: &mut Books, r: WddmResidency, device: u64, host: u64| {
            let u = (device * MB, host * MB);
            b.judge(&r, u, u)
        };
        // Run 2580 at the house: nothing demoted, 1.5 GB of room.
        let mut b = Books::default();
        let f = judge(&mut b, wddm(14_351, 13_765, 2_342), 13_449, 2_346);
        assert_eq!(f.demoted, 0);
        assert_eq!(f.room, 1_540 * MB);
        assert_eq!(f.capacity, 14_989 * MB);
        assert_eq!(f.others, 586 * MB);
        // The probe after its spike went: 544 MB still demoted, and usage
        // that fits the card counted as over what it holds by nothing but
        // the demoted bytes and the room.
        let mut b = Books::default();
        assert_eq!(
            judge(&mut b, wddm(15_215, 14_569, 47), 14_520, 47).demoted,
            0
        );
        let f = judge(&mut b, wddm(14_482, 14_025, 47 + 544), 14_520, 47);
        assert_eq!(f.demoted, 544 * MB);
        assert_eq!(f.room, 1_409 * MB);
        assert_eq!(f.capacity, (14_520 - 544 + 1_409) * MB);
        // The card full with memory demoted: usage is over the capacity by
        // the demoted bytes.
        let f = judge(&mut b, wddm(15_893, 15_436, 47 + 541), 15_928, 47);
        assert_eq!(f.room, 0);
        assert_eq!(15_928 * MB - f.capacity, 541 * MB);
    }

    #[test]
    fn vk_cpu_spill_only_what_left_the_card_is_demoted() {
        let same = |b: &mut Books, r, device: u64, host: u64| {
            b.judge(&r, (device * MB, host * MB), (device * MB, host * MB))
        };
        let mut b = Books::default();
        for _ in 0..2 {
            let f = same(&mut b, wddm(14_000, 13_300, 2_342), 13_000, 2_346);
            assert_eq!(f.demoted, 0);
        }
        // A few MB of difference between the two books is no demotion.
        assert_eq!(
            same(&mut b, wddm(14_000, 13_270, 2_373), 13_000, 2_346).demoted,
            0
        );
        // System memory Vulkan doesn't count, with nothing gone from the card.
        assert_eq!(
            same(&mut b, wddm(14_000, 13_300, 2_600), 13_000, 2_346).demoted,
            0
        );
        // The driver gives up card memory of its own: nothing elsewhere.
        assert_eq!(
            same(&mut b, wddm(13_800, 13_050, 2_342), 13_000, 2_346).demoted,
            0
        );
        // Both: 200 MB moved.
        assert_eq!(
            same(&mut b, wddm(14_000, 13_100, 2_546), 13_000, 2_346).demoted,
            200 * MB
        );
        // Usage read while a level load frees 500 MB, and the first reading
        // after it: nothing is learnt.
        let r = wddm(14_000, 13_300, 2_342);
        b.judge(&r, (13_000 * MB, 0), (12_500 * MB, 0));
        same(&mut b, wddm(14_000, 13_400, 2_342), 13_000, 2_346);
        assert_eq!(b.own, Some(300 * MB as i64));
        // More driver memory is, once it is quiet.
        same(&mut b, wddm(14_100, 13_340, 2_342), 13_000, 2_346);
        assert_eq!(b.own, Some(340 * MB as i64));
    }

    /// The 5070 Ti on 12-24: a watch started while memory was being made
    /// knew nothing of the driver's own yet. All of what is elsewhere counts.
    #[test]
    fn vk_cpu_spill_the_whole_amount_counts_whatever_was_learnt() {
        let mut b = Books::default();
        // Usage climbs 128 MB a reading, WDDM's figure behind it.
        for i in 0..6u64 {
            let u = ((14_500 + i * 128) * MB, 47 * MB);
            let f = b.judge(&wddm(15_200 + i * 100, 14_400 + i * 100, 47), u, u);
            assert_eq!(f.demoted, 0);
        }
        assert_eq!(b.own, None);
        let u = (15_800 * MB, 47 * MB);
        let r = wddm(15_893, 15_436, 47 + 672);
        assert_eq!(b.judge(&r, u, u).demoted, 672 * MB);
        // Quiet from here on: a spill is never learnt as the normal state.
        for _ in 0..3 {
            assert_eq!(b.judge(&r, u, u).demoted, 672 * MB);
        }
        assert_eq!(b.own, None);
        // Learnt too low (by 150 MB): still the whole of it.
        b.own = Some(-150 * MB as i64);
        assert_eq!(b.judge(&r, u, u).demoted, 672 * MB);
    }

    #[test]
    fn vk_cpu_spill_slow_blocks_are_told_from_the_rest() {
        let mut s = vec![170.0f32; 90];
        s[7] = 22.0;
        s[40] = 19.0;
        s[41] = 100.0; // read beside a busy compute queue
        assert_eq!(slow_blocks(&s, 10), vec![40, 7]);
        assert_eq!(slow_blocks(&s, 1), vec![40], "the slowest first");
        // PCIe 5: 55 against 170.
        s[9] = 55.0;
        assert_eq!(slow_blocks(&s, 10), vec![40, 7, 9]);
        // Most of the pool demoted: still told from the few that are not.
        let mut s = vec![23.0f32; 80];
        s.extend([160.0; 20]);
        assert_eq!(slow_blocks(&s, 1000).len(), 80);
        // All alike: none.
        assert!(slow_blocks(&[23.0; 50], 50).is_empty());
        assert!(slow_blocks(&[], 5).is_empty());
    }

    #[test]
    fn vk_cpu_spill_pace_waits_for_a_second_look_for_room_and_after_failures() {
        let f = |demoted: u64, room: u64| Figures {
            demoted: demoted * MB,
            room: room * MB,
            ..Default::default()
        };
        let mut p = Pace::default();
        assert_eq!(p.step(&f(0, 500), 0), Step::Clear(false));
        assert_eq!(p.step(&f(200, 500), 250), Step::Wait(false), "seen once");
        assert_eq!(p.step(&f(200, 60), 500), Step::Wait(true), "no room");
        assert_eq!(p.step(&f(200, 500), 750), Step::Recover(436 * MB));
        p.tried(true, 0, 760);
        assert_eq!(p.step(&f(40, 500), 1000), Step::Recover(436 * MB), "again");
        // Tries that bring nothing back come further and further apart.
        let mut at = 1000;
        for pause in [1000, 2000, 4000, 8000, 16000, 16000] {
            p.tried(false, 0, at);
            assert_eq!(p.step(&f(40, 500), at + pause - 1), Step::Wait(false));
            at += pause;
            assert_eq!(p.step(&f(40, 500), at), Step::Recover(436 * MB));
        }
        assert_eq!(p.step(&f(0, 500), at + 250), Step::Clear(true));
        assert_eq!(p.step(&f(0, 500), at + 500), Step::Clear(false));
        // The next spill starts over.
        assert_eq!(p.step(&f(64, 500), at + 750), Step::Wait(false));
        assert!(matches!(p.step(&f(64, 500), at + 1000), Step::Recover(_)));
    }

    /// Run 2594's first case: 1.1 GB demoted with ~150 MB of room that no
    /// move can use. Moving counts for nothing, only what came back does; and
    /// memory given up in the meantime is worth a try before the pause ends.
    #[test]
    fn vk_cpu_spill_a_try_is_judged_by_what_came_back() {
        assert!(!worked(64 * MB, 1_168 * MB, 1_160 * MB), "8 of 64 MB");
        assert!(!worked(64 * MB, 1_100 * MB, 1_140 * MB), "more than before");
        assert!(worked(64 * MB, 444 * MB, 380 * MB));
        assert!(worked(64 * MB, 48 * MB, 0), "the rest of it");
        assert!(!worked(0, 100 * MB, 0), "nothing was moved");

        let f = |usage: u64| Figures {
            demoted: 1_160 * MB,
            room: 152 * MB,
            usage: usage * MB,
            ..Default::default()
        };
        let mut p = Pace::default();
        p.step(&f(16_236), 0);
        assert!(matches!(p.step(&f(16_236), 250), Step::Recover(_)));
        // 19 s with nothing freed: a handful of tries, not one after another.
        let mut tries = 0;
        for at in (250..19_000).step_by(250) {
            if matches!(p.step(&f(16_236), at), Step::Recover(_)) {
                tries += 1;
                p.tried(false, 16_236 * MB, at);
            }
        }
        assert_eq!(tries, 5, "at 0.25, 1.25, 3.25, 7.25 and 15.25 s");
        // 60 MB gone is not enough, 64 is.
        assert_eq!(p.step(&f(16_176), 19_000), Step::Wait(false));
        assert!(matches!(p.step(&f(16_172), 19_250), Step::Recover(_)));
    }

    #[test]
    fn vk_cpu_spill_spike_test_switch() {
        let s = |start, mb, hold, hidden| Spike {
            start,
            mb,
            hold,
            hidden,
        };
        assert_eq!(spikes("120:2048:20"), vec![s(120, 2048, 20, false)]);
        assert_eq!(
            spikes("1:2:3, 4:5:6h"),
            vec![s(1, 2, 3, false), s(4, 5, 6, true)]
        );
        assert_eq!(hidden(), 0);
        assert!(spikes("").is_empty());
        assert!(spikes("5:x:1").is_empty());
    }
}
