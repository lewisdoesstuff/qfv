//! Card memory that Windows moved to the PC's memory: seeing it, and saying
//! when the card is really full.
//!
//! **What happens.** WDDM's memory manager (VidMm) gives every process's
//! card allocations a place on the card while they fit. When they don't, it
//! moves the lowest-priority ones to the PC's memory (a *demotion*), and the
//! card then reads them over the bus: a demoted block of the sparse pool
//! reads at ~22 GB/s against ~180 (`mem::wddm_probe`). Nothing of Vulkan's
//! says so: `VK_EXT_memory_budget` and DXGI count the allocation as before.
//!
//! **Why it lasts.** The budget is not the line. Memory the driver keeps for
//! itself (~320 MB in the house: its figure and Vulkan's differ by that) is
//! in no usage figure, so the card can be full with usage under the budget,
//! and what waits for "at the budget" (the texture burst, the kept mips' last
//! trim, the quarantine's early release) need not begin. Runs 2600 and 2652
//! make that state on purpose (1.9 GB no figure counts, [`hidden`]): ~0.5 GB
//! was off the card for 39 s and for all of 98. In 2652 (and 2641) the ~1 GB
//! of kept mips, which nothing draws, stayed throughout.
//!
//! How slow it is depends on which blocks went: 80-91 ms a frame in 2600,
//! 26-28 in 2652, 24-25 before.
//!
//! The playtest of 12-23 (85-134 ms for four minutes from a cutscene on, 28
//! before) fits this: usage at or over the budget in 2 of 3,764 readings. But
//! its log has no figure for the card's room, and its kept mips were gone by
//! then (~60 MB): live textures were over what fit. There the memory leaked
//! by `list::clamp_pool` counts for more than this module.
//!
//! **What this does** (`VICTORY_VK_SPILL_RECOVERY`, on; `=0` off). A thread
//! of its own reads `D3DKMTQueryStatistics` ([`crate::platform::wddm_residency`])
//! every [`POLL_MS`]:
//!
//! - [`capacity`]: the usage at which the card is really full, which
//!   [`super::budget`] takes when it is under the system's budget; while
//!   memory is demoted, usage is over it by just that much;
//! - [`short`]: no room for the demoted memory and [`SHORT_ROOM`] more is
//!   "at the budget" for whatever keeps its hardest measures for that.
//!
//! The existing reclaim then makes the room, and VidMm brings the memory back
//! by itself once there is some (runs 2586, 2590, 2597: within 6-20 s; not
//! with 0.1-0.35 GB free). Runs 2606, 2610 and 2655, as 2600: the kept mips
//! dropped and 170-220 MB given up in 10 s, all back after 14, 11 and 38 s.
//!
//! **What it can't do.** More than can be given up stays demoted (3.5 GB held:
//! ~155 ms a frame, ~200 without this; runs 2644, 2641). And image memory
//! given up stays on the card for `desc::tic_hold`'s 30 s, which is there
//! against device losses and is left alone: ~0.5 GB of the kept mips' (2600,
//! 2606, 2610, 2644, 2655). Where what goes at once is too little, that is how
//! long a spill lasts: 2600 and 2655 were over as the 30 s were.
//!
//! The title's own streaming can load less, and is told so by
//! `VICTORY_HOOK_VRAM_BUDGET` ([`on_reading`]).
//!
//! **Tried and dropped: moving the demoted blocks ourselves** (made again on
//! the card, copied, rebound). It was no faster in run 2603 than the figures
//! alone in 2606, and with no room to be had each block it brought back
//! pushed another out: 134-282 ms in run 2594 for ~90 without.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk;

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
/// Room under this says "the card is full" of a moment when memory turned up
/// elsewhere ([`Books::judge`]). Right after a demotion there is some room
/// again: 235 MB in run 2638, 225 in 2610.
const FULL_ROOM: u64 = 2 * SHORT_ROOM;
/// The longest the spike test's one item on the card is waited for.
const WAIT_NS: u64 = 2_000_000_000;

/// `VICTORY_VK_SPILL_RECOVERY` (on; `=0` / `off`: the budget alone, as
/// v0.2.0).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wanted() != Some(false))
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
}

impl Figures {
    /// Less than [`SHORT_ROOM`] would be left with all of our memory on the
    /// card. With more room than that, giving up more gains nothing: VidMm
    /// has what it needs to bring the demoted memory back.
    fn short(&self) -> bool {
        self.room < self.demoted + SHORT_ROOM
    }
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
    /// System memory of ours that Vulkan doesn't know of and that is no
    /// demoted memory: what was elsewhere with room on the card.
    extra: u64,
    /// Memory is demoted, and not all back yet.
    spilled: bool,
}

impl Books {
    /// [`Figures`] from WDDM's `r` and Vulkan's usage read just before and
    /// just after it (the device-local heaps', the others').
    ///
    /// What is elsewhere beyond Vulkan's host usage was demoted if the card's
    /// figure fell too, or if the card was full when it turned up; else it is
    /// system memory Vulkan doesn't know of ([`Books::extra`]). From then on
    /// all of it counts until it is gone.
    ///
    /// The card's figure alone doesn't do: memory that no usage figure counts
    /// can come as ours goes, and hide it (run 2638: 3.5 GB came, 2.1 went,
    /// and the watch said "over" at 170-280 ms a frame). Nor is it an amount:
    /// it can't be learnt while memory is being made (an allocation joins
    /// WDDM's books at its first use, Vulkan's at once), and taken for one it
    /// told 462 MB of the 672 demoted, so 160 MB stayed behind.
    pub fn judge(&mut self, r: &WddmResidency, before: (u64, u64), after: (u64, u64)) -> Figures {
        let (device, host) = after;
        let own = r.local as i64 - device as i64;
        let room = r
            .segment_limit
            .saturating_sub(SEGMENT_SPARE)
            .saturating_sub(r.segment_resident);
        let elsewhere = r.elsewhere.saturating_sub(host.max(before.1));
        self.extra = self.extra.min(elsewhere);
        let over = elsewhere - self.extra;
        let fell = self.own.is_none_or(|o| o - own >= DEMOTED_MIN as i64 / 2);
        self.spilled = over >= DEMOTED_MIN && (self.spilled || fell || room < FULL_ROOM);
        let demoted = if self.spilled { over } else { 0 };
        let quiet = |was: u64| was.abs_diff(device) < 16 * MB;
        // Never from a reading with memory demoted: it would make that the
        // normal state.
        if !self.spilled && quiet(before.0) && self.last.is_some_and(quiet) {
            self.own = Some(self.own.map_or(own, |o| o.max(own)));
            // Nothing is demoted from a card with room. On a full one a few
            // MB a reading may be going.
            if room >= FULL_ROOM {
                self.extra = elsewhere;
            }
        }
        self.last = Some(device);
        Figures {
            demoted,
            room,
            capacity: device.saturating_sub(demoted) + room,
            others: r.segment_resident.saturating_sub(r.local),
        }
    }
}

/// The last reading: when (pace ms + 1; 0: none), and its [`Figures`].
static LAST: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// A reading older than this is not believed.
const STALE_MS: u64 = 2_000;

fn now_ms() -> u64 {
    crate::pace::now_ns() / 1_000_000 + 1
}

fn publish(f: &Figures) {
    for (a, v) in LAST[1..]
        .iter()
        .zip([f.demoted, f.room, f.capacity, f.others])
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
    })
}

/// The device usage at which the card is full, as of the last reading
/// ([`Figures::capacity`]); `None` without one.
pub fn capacity() -> Option<u64> {
    figures().filter(|_| on()).map(|f| f.capacity)
}

/// Whether the card is as good as full ([`Figures::short`]).
pub fn short() -> bool {
    figures().is_some_and(|f| on() && f.short())
}

/// Told of each reading, `None` when there was no figure.
static LISTENER: std::sync::OnceLock<fn(Option<Figures>)> = std::sync::OnceLock::new();

/// Sets the one listener of the readings (victory-loader's budget for the
/// title's streaming), called from the watch's thread every [`POLL_MS`].
/// Before the title runs.
pub fn on_reading(listener: fn(Option<Figures>)) {
    let _ = LISTENER.set(listener);
}

/// Demotions seen (from none) and polls with memory demoted, all time.
static SPILLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `demoted_mb=… room_mb=… …` for the allocator line; `off` without figures.
pub fn report() -> String {
    let Some(f) = figures() else {
        return "off".into();
    };
    format!(
        "on={} short={} demoted_mb={} room_mb={} capacity_mb={} others_mb={} spills={} spilled_polls={}",
        u8::from(on()),
        u8::from(short()),
        f.demoted >> 20,
        f.room >> 20,
        f.capacity >> 20,
        f.others >> 20,
        SPILLS[0].load(Relaxed),
        SPILLS[1].load(Relaxed),
    )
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
/// the card with little room). With an `h` the memory is [`hidden`].
///
/// With `VICTORY_VK_SPILL_RECOVERY=0` the watch still runs then, and only
/// says what it sees.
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
    pub fn start(dev: DevRef, submit: SubmitHandle) -> Option<Watch> {
        if !on() {
            tracing::info!("vk spill watch: off (VICTORY_VK_SPILL_RECOVERY=0)");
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
            "vk spill watch: reading what WDDM demotes (VICTORY_VK_SPILL_RECOVERY)"
        );
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let mut w = Worker::new(dev, submit, luid);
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
    /// For the spike test alone.
    submit: SubmitHandle,
    luid: [u8; 8],
    books: Books,
    /// When the demotion in progress was first seen, and its most bytes.
    since: Option<(Instant, u64)>,
    spikes: Vec<Spike>,
    /// The spike test's memory, each with when it goes (seconds since
    /// `began`) and its [`hidden`] bytes.
    held: Vec<(u64, u64, Vec<crate::device::Buf>)>,
    began: Instant,
}

impl Worker {
    fn new(dev: DevRef, submit: SubmitHandle, luid: [u8; 8]) -> Worker {
        Worker {
            dev,
            submit,
            luid,
            books: Books::default(),
            since: None,
            spikes: std::env::var("VICTORY_VK_SPIKE_TEST")
                .map(|v| spikes(&v))
                .unwrap_or_default(),
            held: Vec::new(),
            began: Instant::now(),
        }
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
        let f = self.read();
        if let Some(listener) = LISTENER.get() {
            listener(f);
        }
        let Some(f) = f else { return };
        if f.demoted > 0 {
            SPILLS[1].fetch_add(1, Relaxed);
            if let Some((_, most)) = &mut self.since {
                *most = f.demoted.max(*most);
                return;
            }
            self.since = Some((Instant::now(), f.demoted));
            SPILLS[0].fetch_add(1, Relaxed);
            tracing::warn!(
                demoted_mb = f.demoted >> 20,
                room_mb = f.room >> 20,
                capacity_mb = f.capacity >> 20,
                others_mb = f.others >> 20,
                "vk spill: WDDM moved card memory of ours to the PC's memory"
            );
        } else if let Some((t, most)) = self.since.take() {
            tracing::info!(
                after_ms = t.elapsed().as_millis() as u64,
                most_mb = most >> 20,
                room_mb = f.room >> 20,
                report = %report(),
                "vk spill: over, all card memory of ours is on the card again"
            );
        }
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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Run 2638: 3.5 GB no usage figure counts came as 2.1 GB of ours went,
    /// so the card's figure rose.
    #[test]
    fn vk_cpu_spill_memory_nobody_counts_does_not_hide_a_demotion() {
        let same = |b: &mut Books, r| {
            let u = (13_462 * MB, 2_346 * MB);
            b.judge(&r, u, u).demoted
        };
        let mut b = Books::default();
        for _ in 0..3 {
            assert_eq!(same(&mut b, wddm(14_300, 13_780, 2_342)), 0);
        }
        let full = wddm(15_632, 15_150, 2_346 + 2_071);
        // As long as it lasts, however still the figures are.
        for _ in 0..20 {
            assert_eq!(same(&mut b, full), 2_071 * MB);
        }
        // Some of it back, and room on the card: the rest still counts.
        let part = wddm(14_300, 13_700, 2_346 + 500);
        for _ in 0..20 {
            assert_eq!(same(&mut b, part), 500 * MB);
        }
        // All of it.
        assert_eq!(same(&mut b, wddm(14_300, 13_780, 2_342)), 0);
        assert_eq!(b.own, Some(318 * MB as i64));
    }

    /// A few MB a reading off a full card add up to a demotion.
    #[test]
    fn vk_cpu_spill_a_trickle_is_not_learnt_as_the_normal_state() {
        let mut b = Books::default();
        let u = (13_462 * MB, 2_346 * MB);
        for _ in 0..3 {
            b.judge(&wddm(14_300, 13_780, 2_346), u, u);
        }
        let mut told = 0;
        for i in 1..=20u64 {
            let r = wddm(15_880, 13_780 - 8 * i, 2_346 + 8 * i);
            told = b.judge(&r, u, u).demoted;
        }
        assert_eq!(told, 160 * MB);
    }

    #[test]
    fn vk_cpu_spill_short_until_there_is_room_for_what_went() {
        let f = |demoted, room| {
            Figures {
                demoted: demoted * MB,
                room: room * MB,
                ..Default::default()
            }
            .short()
        };
        assert!(!f(0, 1_500) && !f(0, 192) && f(0, 191));
        // Runs 2610 and 2632: some room, and VidMm brings nothing back.
        assert!(f(524, 225) && f(1_010, 401));
        // The probe: 544 MB still demoted with 1.4 GB of room.
        assert!(!f(544, 1_409));
    }

    /// System memory Vulkan doesn't know of, made with room on the card, is
    /// not taken for a demotion when the card fills later.
    #[test]
    fn vk_cpu_spill_unknown_system_memory_stays_apart() {
        let same = |b: &mut Books, r| {
            let u = (13_000 * MB, 2_346 * MB);
            b.judge(&r, u, u).demoted
        };
        let mut b = Books::default();
        for _ in 0..3 {
            assert_eq!(same(&mut b, wddm(14_000, 13_300, 2_346)), 0);
        }
        for _ in 0..3 {
            assert_eq!(same(&mut b, wddm(14_000, 13_300, 2_346 + 250)), 0);
        }
        // Others fill the card: nothing of ours moved.
        assert_eq!(same(&mut b, wddm(15_880, 13_300, 2_346 + 250)), 0);
        // Then 100 MB of ours goes.
        assert_eq!(same(&mut b, wddm(15_880, 13_200, 2_346 + 350)), 100 * MB);
        // And back, and the unknown memory with it.
        assert_eq!(same(&mut b, wddm(15_880, 13_300, 2_346 + 250)), 0);
        assert_eq!(same(&mut b, wddm(15_880, 13_300, 2_346)), 0);
        assert_eq!(b.extra, 0);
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
