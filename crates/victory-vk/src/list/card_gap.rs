//! H28: what the card's idle gaps are (`VICTORY_VK_CARD_TIME=lists` or `1`
//! with `VICTORY_VK_CARD_TIMELINE=<s>` or `VICTORY_VK_CARD_TIMELINE_SEG`).
//!
//! The 3 s timeline of [`super::card_time`] has the title's lists only. Run
//! 2420 (4K `city-drive`, c47f58daa): 542 ms of 3,058 ms had no list on the
//! card, in gaps up to 32 ms. A gap is one of three things, and this module
//! tells them apart:
//!
//! 1. **Card work outside the lists**: each release's prelude command buffer
//!    (the memory half's pushes, fills, uploads, the view heap's writes),
//!    the ring's DMA on the copy lane, the flip's blit, a title fence's
//!    value store, the hoisted clamps, and `run_item` items (copy-backs,
//!    residency, RT). While the window is open each of these gets a pair of
//!    `ALL_COMMANDS` timestamps ([`begin`] / [`end`]) and shows on the
//!    timeline as `[prelude]`, `[tx:ring_dma]`, `[flip]`, `[signal]`,
//!    `[clamp]`, `[item]`.
//! 2. **The card starved**: the work after the gap reached
//!    `vkQueueSubmit2` only after the card ran dry. Each timed command
//!    buffer and each list segment carries the host time of the
//!    `vkQueueSubmit2` that carried it ([`note_submit`], on whichever thread
//!    made the call), turned into card ticks by one
//!    `vkGetCalibratedTimestamps` at the window's start
//!    (`VK_KHR/EXT_calibrated_timestamps`, enabled only when a timeline is
//!    asked for). The part of a gap before the call began is *CPU late*; the
//!    host intervals of ours that overlap it ([`host`]: the release, its
//!    memory half and texture hook, sparse binds, presents, queue locks)
//!    say what the submitting side was doing meanwhile.
//! 3. **Submitted, but the card waited**: the call had returned before the
//!    gap began (or during it). The work waited on a semaphore (another
//!    queue, the copy lane, a bind, a present's acquire) or on the driver.
//!
//! [`summary`] prints the *gap attribution summary* at the end of the
//! timeline dump. Nothing here runs unless a timeline was asked for: every
//! entry point is one relaxed atomic load first ([`active`] /
//! [`stamping`]), and the extension is not enabled otherwise.

use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Timestamp pairs in the window (each timed command buffer uses one, never
/// reused: the window is once a run). Run 2420 had ~200 items a frame, ~100
/// frames in 3 s; preludes, flips and items are well under that.
const PAIRS: u32 = 32768;

/// Whether a timeline is asked for at all (card time on and
/// `VICTORY_VK_CARD_TIMELINE` or `VICTORY_VK_CARD_TIMELINE_SEG` set). Read
/// once; decides the calibration extension at device creation.
pub fn wanted() -> bool {
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| {
        super::card_time::on()
            && (std::env::var_os("VICTORY_VK_CARD_TIMELINE").is_some()
                || std::env::var_os("VICTORY_VK_CARD_TIMELINE_SEG").is_some())
    })
}

/// The window's phase: 0 off, 1 open (spans are timed, lists registered),
/// 2 closing (only submissions and host intervals still noted, until the
/// dump takes them).
static PHASE: AtomicU8 = AtomicU8::new(0);

/// The window is open: time command buffers and register lists.
#[inline]
pub(crate) fn active() -> bool {
    PHASE.load(Relaxed) == 1
}

/// The window is open or closing: note submissions and host intervals.
#[inline]
pub(crate) fn stamping() -> bool {
    PHASE.load(Relaxed) != 0
}

/// A timed command buffer's kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    /// A release's prelude (the first command buffer of every batch).
    Prelude,
    /// The ring's DMA on the copy lane (`Shared::ring_dma`).
    RingDma,
    /// A flip's blit (`record_flip`).
    Flip,
    /// A title fence's value store.
    Signal,
    /// A list's hoisted clamps.
    Clamp,
    /// A `run_item` item (copy-backs, residency, RT, value priming).
    Item,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Prelude => "[prelude]",
            Kind::RingDma => "[tx:ring_dma]",
            Kind::Flip => "[flip]",
            Kind::Signal => "[signal]",
            Kind::Clamp => "[clamp]",
            Kind::Item => "[item]",
        }
    }
}

/// A host interval of ours ([`host`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum Host {
    /// `Shared::release`, whole (on the submitting thread).
    Release,
    /// The memory half's `before` (claims, pushes, binds).
    MemBefore,
    /// The release hook (texture uploads, the ring's sync).
    Hook,
    /// `vkQueueBindSparse` calls.
    BindSparse,
    /// The lock wait before a `vkQueueSubmit2` (a present holds it).
    QsubLock,
    /// `vkQueueSubmit2` calls.
    QsubCall,
    /// `vkQueuePresentKHR` calls.
    PresentKhr,
    /// The present's wait for its blit before `vkQueuePresentKHR`.
    PresentGate,
    /// A release's host wait for a list still pending (`wait_pending`).
    WaitPending,
}

impl Host {
    fn name(self) -> &'static str {
        match self {
            Host::Release => "release",
            Host::MemBefore => "mem_before",
            Host::Hook => "hook(tex+ring)",
            Host::BindSparse => "bind_sparse",
            Host::QsubLock => "qsub_lock",
            Host::QsubCall => "qsub_call",
            Host::PresentKhr => "present_khr",
            Host::PresentGate => "present_gate",
            Host::WaitPending => "wait_pending",
        }
    }
}

/// A host submission's call: (began, returned).
pub(crate) type Sub = (Instant, Instant);

struct Span {
    kind: Kind,
    q: u8,
    pair: u32,
    /// Items in flight on the queue's timeline when it was recorded.
    ahead: u64,
    sub: Option<Sub>,
}

/// A list segment's command buffer, registered at its release.
#[derive(Clone, Copy)]
pub(crate) struct ListSub {
    pub(crate) q: u8,
    pub(crate) ahead: u64,
    pub(crate) sub: Option<Sub>,
}

struct Clock {
    dev: ash::Device,
    pool: vk::QueryPool,
    next: u32,
    /// Per queue family: it has timestamps (`timestampValidBits`).
    ts_ok: Vec<bool>,
    period_ns: f64,
}

#[derive(Default)]
struct State {
    clock: Option<Clock>,
    spans: Vec<Span>,
    /// Command buffer → its last span (index into `spans`).
    by_cb: HashMap<u64, usize>,
    lists: HashMap<u64, ListSub>,
    host: Vec<(Host, Instant, Instant)>,
    dropped: u64,
    /// (card ticks, host instant) of one calibration at the window's open.
    calib: Option<(u64, Instant)>,
    /// The same at its close (the steps dump gives both).
    calib_close: Option<(u64, Instant)>,
    open: Option<Instant>,
    close: Option<Instant>,
}

fn state() -> std::sync::MutexGuard<'static, State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

enum Calibrator {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}

fn calibrator() -> &'static Mutex<Option<(vk::Device, Calibrator)>> {
    static C: OnceLock<Mutex<Option<(vk::Device, Calibrator)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// The calibration extension to enable (device creation): the KHR one,
/// else the EXT one, when a timeline is asked for and the card has it.
pub(crate) fn calibration_ext(has: &dyn Fn(&str) -> bool) -> Option<&'static str> {
    if !wanted() {
        return None;
    }
    [
        "VK_KHR_calibrated_timestamps",
        "VK_EXT_calibrated_timestamps",
    ]
    .into_iter()
    .find(|n| has(n))
}

/// Loads `ext`'s calibration function for `device` (made with it enabled).
pub(crate) fn set_calibrator(instance: &ash::Instance, device: &ash::Device, ext: &str) {
    let c = if ext.starts_with("VK_KHR") {
        Calibrator::Khr(ash::khr::calibrated_timestamps::Device::new(
            instance, device,
        ))
    } else {
        Calibrator::Ext(ash::ext::calibrated_timestamps::Device::new(
            instance, device,
        ))
    };
    *calibrator().lock().unwrap_or_else(|e| e.into_inner()) = Some((device.handle(), c));
    eprintln!("victory-vk: card timeline: {ext} on (gap attribution)");
}

/// One (card ticks, host instant) pair, the host instant taken in the
/// middle of the call. `None` without the extension (or for another
/// device).
fn calibrate(dev: vk::Device) -> Option<(u64, Instant)> {
    let g = calibrator().lock().unwrap_or_else(|e| e.into_inner());
    let (d, c) = g.as_ref()?;
    if *d != dev {
        return None;
    }
    let info = [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
    let t0 = Instant::now();
    // SAFETY: the device was made with the extension (`set_calibrator`) and
    // is alive (the submitter that owns the clock is).
    let r = unsafe {
        match c {
            Calibrator::Khr(f) => f.get_calibrated_timestamps(&info),
            Calibrator::Ext(f) => f.get_calibrated_timestamps(&info),
        }
    };
    let t1 = Instant::now();
    let (ts, _) = r.ok()?;
    Some((ts[0], t0 + (t1 - t0) / 2))
}

/// The submitter's clock: a timestamp pool for the window (the submitter
/// calls it when [`wanted`]).
pub(crate) fn init(dev: &crate::device::Device) {
    if wanted() {
        make_clock(dev);
    }
}

/// [`init`]'s clock, asked or not (tests).
fn make_clock(dev: &crate::device::Device) {
    let mut s = state();
    if s.clock.is_some() {
        return;
    }
    let ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(PAIRS * 2);
    // SAFETY: a valid create info; destroyed by `shutdown`.
    let Ok(pool) = (unsafe { dev.device.create_query_pool(&ci, None) }) else {
        return;
    };
    // SAFETY: `hostQueryReset` is enabled (device.rs); the pool is new. Each
    // query is written at most once (the window is once a run).
    unsafe { dev.device.reset_query_pool(pool, 0, PAIRS * 2) };
    // SAFETY: plain query.
    let families = unsafe {
        dev.instance
            .get_physical_device_queue_family_properties(dev.pdev)
    };
    s.clock = Some(Clock {
        dev: dev.device.clone(),
        pool,
        next: 0,
        ts_ok: families
            .iter()
            .map(|f| f.timestamp_valid_bits > 0)
            .collect(),
        period_ns: f64::from(dev.props.limits.timestamp_period),
    });
}

/// Tests: a clock for `dev` (asked or not) and the window open.
#[cfg(test)]
pub(crate) fn test_open(dev: &crate::device::Device) {
    make_clock(dev);
    open();
}

/// The clock's pool goes (the submitter's destroy, every queue idle).
pub(crate) fn shutdown(d: &ash::Device) {
    let mut s = state();
    if s.clock
        .as_ref()
        .is_some_and(|c| c.dev.handle() == d.handle())
    {
        let c = s.clock.take().unwrap();
        // SAFETY: every queue is idle (the caller waited); nothing else uses
        // the pool.
        unsafe { d.destroy_query_pool(c.pool, None) };
        PHASE.store(0, Relaxed);
    }
}

/// Opens the window (the timeline's first due harvest): calibrates once.
pub(crate) fn open() {
    let mut s = state();
    let Some(c) = &s.clock else {
        return;
    };
    let dev = c.dev.handle();
    s.calib = calibrate(dev);
    s.open = Some(Instant::now());
    PHASE.store(1, Relaxed);
}

/// The window's open found a calibration (submissions and host intervals
/// can be placed on the card's clock).
pub(crate) fn calibrated() -> bool {
    stamping() && state().calib.is_some()
}

/// Closes the window to new spans (submissions are still noted until
/// [`take`]).
pub(crate) fn close() {
    if PHASE.load(Relaxed) == 1 {
        let mut s = state();
        s.calib_close = s.clock.as_ref().and_then(|c| calibrate(c.dev.handle()));
        s.close = Some(Instant::now());
        PHASE.store(2, Relaxed);
    }
}

/// A token of an open span ([`begin`]).
#[derive(Clone, Copy)]
pub(crate) struct Tok(u32);

/// Times `cb` (recording, of queue family `family`) from here to [`end`]:
/// a timestamp at `ALL_COMMANDS` (it lands when everything before it on the
/// queue is done). `q`: the title timeline (0 graphics, 1 compute, 2
/// transfer); `ahead`: items in flight on it now. `None` (nothing written)
/// unless the window is open.
#[inline]
pub(crate) fn begin(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    family: u32,
    kind: Kind,
    q: usize,
    ahead: u64,
) -> Option<Tok> {
    if !active() {
        return None;
    }
    begin_slow(d, cb, family, kind, q, ahead)
}

#[cold]
fn begin_slow(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    family: u32,
    kind: Kind,
    q: usize,
    ahead: u64,
) -> Option<Tok> {
    use vk::Handle;
    let mut s = state();
    let ok = s.clock.as_ref().is_some_and(|c| {
        c.dev.handle() == d.handle()
            && c.next < PAIRS
            && c.ts_ok.get(family as usize).copied().unwrap_or(false)
    });
    if !ok {
        s.dropped += 1;
        return None;
    }
    let c = s.clock.as_mut().unwrap();
    let pair = c.next;
    c.next += 1;
    let pool = c.pool;
    // SAFETY: recording; the query was reset on the host at `init` and is
    // written once.
    unsafe { d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, pair * 2) };
    let i = s.spans.len();
    s.spans.push(Span {
        kind,
        q: q as u8,
        pair,
        ahead,
        sub: None,
    });
    s.by_cb.insert(cb.as_raw(), i);
    Some(Tok(pair))
}

/// Closes the span of [`begin`] on the same `cb`.
#[inline]
pub(crate) fn end(d: &ash::Device, cb: vk::CommandBuffer, tok: Option<Tok>) {
    let Some(Tok(pair)) = tok else {
        return;
    };
    let pool = match &state().clock {
        Some(c) => c.pool,
        None => return,
    };
    // SAFETY: recording; the pair's second query, reset at `init`.
    unsafe {
        d.cmd_write_timestamp2(
            cb,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            pool,
            pair * 2 + 1,
        )
    };
}

/// A list segment's command buffer goes to timeline `q` with `ahead` items
/// in flight there (its timeline segment takes these, [`list_sub`]).
#[inline]
pub(crate) fn register_list(cb: vk::CommandBuffer, q: usize, ahead: u64) {
    if !active() {
        return;
    }
    use vk::Handle;
    state().lists.insert(
        cb.as_raw(),
        ListSub {
            q: q as u8,
            ahead,
            sub: None,
        },
    );
}

/// The registration of a list segment's command buffer (taken).
pub(crate) fn list_sub(cb: vk::CommandBuffer) -> Option<ListSub> {
    if !stamping() {
        return None;
    }
    use vk::Handle;
    state().lists.remove(&cb.as_raw())
}

/// The command buffers `cbs` went to Vulkan in a call made from `t0` to
/// `t1` (the first submission of each that is not stamped yet).
#[inline]
pub(crate) fn note_submit(cbs: impl Iterator<Item = vk::CommandBuffer>, t0: Instant, t1: Instant) {
    if !stamping() {
        return;
    }
    use vk::Handle;
    let mut s = state();
    let s = &mut *s;
    for cb in cbs {
        let raw = cb.as_raw();
        if let Some(&i) = s.by_cb.get(&raw)
            && s.spans[i].sub.is_none()
        {
            s.spans[i].sub = Some((t0, t1));
        }
        if let Some(l) = s.lists.get_mut(&raw)
            && l.sub.is_none()
        {
            l.sub = Some((t0, t1));
        }
    }
}

/// A host interval of ours (`t0..t1`): into the per-frame totals while the
/// slow-frame line is on ([`set_frame_host`]), and onto the timeline while
/// the window is open or closing.
#[inline]
pub fn host(kind: Host, t0: Instant) {
    let frame = FRAME_ON.load(Relaxed);
    if !frame && !stamping() {
        return;
    }
    let t1 = Instant::now();
    if frame {
        let ns = t1.saturating_duration_since(t0).as_nanos() as u64;
        let i = kind as usize;
        FRAME_NS[i].fetch_add(ns, Relaxed);
        FRAME_MAX[i].fetch_max(ns, Relaxed);
        FRAME_N[i].fetch_add(1, Relaxed);
    }
    if stamping() {
        state().host.push((kind, t0, t1));
    }
}

// ---- H35a: per-frame host totals for the slow-frame line ----------------------

/// Every [`Host`] kind, in its `as usize` order.
pub const HOSTS: [Host; 9] = [
    Host::Release,
    Host::MemBefore,
    Host::Hook,
    Host::BindSparse,
    Host::QsubLock,
    Host::QsubCall,
    Host::PresentKhr,
    Host::PresentGate,
    Host::WaitPending,
];

/// Whether [`host`] keeps the per-frame totals (victory-gpu's slow-frame
/// line, `VICTORY_VK_SLOW_FRAME_MS`).
static FRAME_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Per [`Host`] kind since the last [`take_frame_host`]: ns in all, the
/// longest single interval, and how many.
static FRAME_NS: [std::sync::atomic::AtomicU64; HOSTS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HOSTS.len()];
static FRAME_MAX: [std::sync::atomic::AtomicU64; HOSTS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HOSTS.len()];
static FRAME_N: [std::sync::atomic::AtomicU64; HOSTS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HOSTS.len()];

/// Turns the per-frame host totals on or off.
pub fn set_frame_host(on: bool) {
    FRAME_ON.store(on, Relaxed);
}

/// A frame's host intervals per [`Host`] kind (index: `kind as usize`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameHost {
    pub ns: [u64; HOSTS.len()],
    pub max_ns: [u64; HOSTS.len()],
    pub n: [u64; HOSTS.len()],
}

/// The totals since the last call (they start again). An interval that
/// ends on another thread meanwhile lands in this frame or the next.
pub fn take_frame_host() -> FrameHost {
    FrameHost {
        ns: std::array::from_fn(|i| FRAME_NS[i].swap(0, Relaxed)),
        max_ns: std::array::from_fn(|i| FRAME_MAX[i].swap(0, Relaxed)),
        n: std::array::from_fn(|i| FRAME_N[i].swap(0, Relaxed)),
    }
}

/// A kind's short name for the slow-frame line.
pub fn host_name(kind: Host) -> &'static str {
    kind.name()
}

/// A timed span, read back.
pub(crate) struct Read {
    pub(crate) kind: Kind,
    pub(crate) q: u8,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) ahead: u64,
    pub(crate) sub: Option<Sub>,
}

/// What the window collected, for the dump.
pub(crate) struct Taken {
    pub(crate) spans: Vec<Read>,
    pub(crate) unread: usize,
    pub(crate) dropped: u64,
    pub(crate) host: Vec<(Host, Instant, Instant)>,
    pub(crate) calib: Option<(u64, Instant)>,
    pub(crate) calib_close: Option<(u64, Instant)>,
    pub(crate) open: Option<Instant>,
    pub(crate) close: Option<Instant>,
    pub(crate) period_ns: f64,
}

/// Ends the window: reads the spans that landed (no wait) and takes
/// everything. `None` when no clock was made.
pub(crate) fn take() -> Option<Taken> {
    PHASE.store(0, Relaxed);
    let mut s = state();
    let c = s.clock.as_ref()?;
    let (dev, pool, period_ns) = (c.dev.clone(), c.pool, c.period_ns);
    let spans = std::mem::take(&mut s.spans);
    let mut read = Vec::with_capacity(spans.len());
    let mut unread = 0;
    for sp in spans {
        let mut t = [[0u64; 2]; 2];
        // SAFETY: the pair's queries; no WAIT, availability asked: a query
        // not landed yet reads 0 there.
        let _ = unsafe {
            dev.get_query_pool_results(
                pool,
                sp.pair * 2,
                &mut t,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        if t[0][1] == 0 || t[1][1] == 0 || t[1][0] < t[0][0] {
            unread += 1;
            continue;
        }
        read.push(Read {
            kind: sp.kind,
            q: sp.q,
            start: t[0][0],
            end: t[1][0],
            ahead: sp.ahead,
            sub: sp.sub,
        });
    }
    s.by_cb.clear();
    s.lists.clear();
    Some(Taken {
        spans: read,
        unread,
        dropped: std::mem::take(&mut s.dropped),
        host: std::mem::take(&mut s.host),
        calib: s.calib,
        calib_close: s.calib_close,
        open: s.open,
        close: s.close,
        period_ns,
    })
}

/// Host instant `t` in card ticks, by the calibration `c`.
pub(crate) fn to_ticks(c: (u64, Instant), period_ns: f64, t: Instant) -> u64 {
    let (g, at) = c;
    if t >= at {
        g.saturating_add(((t - at).as_nanos() as f64 / period_ns) as u64)
    } else {
        g.saturating_sub(((at - t).as_nanos() as f64 / period_ns) as u64)
    }
}

/// One item of the merged timeline (a list segment or a timed span), in
/// card ticks.
pub(crate) struct Item {
    pub(crate) start: u64,
    pub(crate) end: u64,
    /// `None`: a list segment.
    pub(crate) kind: Option<Kind>,
    pub(crate) q: Option<u8>,
    pub(crate) ahead: Option<u64>,
    /// The submit call, in ticks (began, returned).
    pub(crate) sub: Option<(u64, u64)>,
    /// What gaps are grouped by (a list's first program, a span's kind).
    pub(crate) name: String,
    /// The timeline line's text after the calls column.
    pub(crate) detail: String,
    /// Marks in a list segment (0 for a span).
    pub(crate) calls: u32,
}

/// Gap classes.
#[derive(Default, Clone, Copy)]
struct Split {
    /// Before the submit call began (the card starved: CPU late).
    late: f64,
    /// Inside the submit call (driver / queue lock).
    call: f64,
    /// After the call returned (semaphore or dependency wait, driver).
    waited: f64,
    /// No submit stamp (no calibration, or not registered).
    unknown: f64,
}

/// Total of the intervals in `v` (sorted by start, may overlap) inside
/// `[a, b)`.
fn union_len(v: &[(u64, u64)]) -> u64 {
    let mut total = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for &(s, e) in v {
        match cur {
            Some((cs, ce)) if s <= ce => cur = Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                total += ce - cs;
                cur = Some((s, e));
            }
            None => cur = Some((s, e)),
        }
    }
    if let Some((cs, ce)) = cur {
        total += ce - cs;
    }
    total
}

/// The gap attribution summary over `items` (sorted by start, clipped to
/// the window) and the host intervals `host` (in ticks).
pub(crate) fn summary(items: &[Item], host: &[(Host, u64, u64)], period_ns: f64, notes: &str) {
    let ms = |t: u64| t as f64 * period_ns / 1e6;
    let Some(first) = items.first() else {
        return;
    };
    let t0 = first.start;
    let span_end = items.iter().map(|i| i.end).max().unwrap_or(t0);
    let all: Vec<(u64, u64)> = items.iter().map(|i| (i.start, i.end)).collect();
    let lists: Vec<(u64, u64)> = items
        .iter()
        .filter(|i| i.kind.is_none())
        .map(|i| (i.start, i.end))
        .collect();
    let busy_all = union_len(&all);
    let busy_lists = union_len(&lists);
    let span = span_end - t0;
    // Per kind: summed lengths and the time only that kind kept the card
    // busy (its union minus the lists' union over both).
    let mut by_kind: Vec<(Kind, f64, usize)> = Vec::new();
    for k in [
        Kind::Prelude,
        Kind::RingDma,
        Kind::Flip,
        Kind::Signal,
        Kind::Clamp,
        Kind::Item,
    ] {
        let v: Vec<&Item> = items.iter().filter(|i| i.kind == Some(k)).collect();
        if v.is_empty() {
            continue;
        }
        let sum: u64 = v.iter().map(|i| i.end - i.start).sum();
        by_kind.push((k, ms(sum), v.len()));
    }
    let mut per_q = [Vec::new(), Vec::new(), Vec::new()];
    for i in items {
        if let Some(q) = i.q
            && (q as usize) < 3
        {
            per_q[q as usize].push((i.start, i.end));
        }
    }
    // The gaps, each ended by the item that starts it.
    let mut busy_to = t0;
    let mut prev_name = String::from("(start)");
    let mut split = Split::default();
    let mut buckets = [(0usize, 0.0f64); 3];
    let mut by_next: HashMap<String, (usize, f64)> = HashMap::new();
    let mut by_pair: HashMap<(String, String), (usize, f64)> = HashMap::new();
    let mut late_host: HashMap<Host, f64> = HashMap::new();
    let mut call_host: HashMap<Host, f64> = HashMap::new();
    let mut wait_host: HashMap<Host, f64> = HashMap::new();
    let mut dry = (0usize, 0.0f64);
    struct Gap {
        at: f64,
        len: f64,
        prev: String,
        next: String,
        s: Split,
        top: String,
    }
    let mut gaps: Vec<Gap> = Vec::new();
    let overlap = |a: u64, b: u64, kind_out: &mut HashMap<Host, f64>| -> Option<(Host, f64)> {
        let mut best: Option<(Host, f64)> = None;
        let mut per: HashMap<Host, u64> = HashMap::new();
        for &(k, s, e) in host {
            let (s, e) = (s.max(a), e.min(b));
            if e > s {
                *per.entry(k).or_default() += e - s;
            }
        }
        for (k, t) in per {
            let m = ms(t);
            *kind_out.entry(k).or_default() += m;
            if best.is_none_or(|(_, bm)| m > bm) {
                best = Some((k, m));
            }
        }
        best
    };
    for it in items {
        if it.start > busy_to {
            let (g0, g1) = (busy_to, it.start);
            let len = ms(g1 - g0);
            let mut s = Split::default();
            let mut top = None;
            match it.sub {
                Some((c0, c1)) => {
                    let late_to = c0.clamp(g0, g1);
                    let call_to = c1.clamp(g0, g1);
                    s.late = ms(late_to - g0);
                    s.call = ms(call_to - late_to);
                    s.waited = ms(g1 - call_to);
                    // Host overlaps only for gaps of 0.1 ms and more (the
                    // dump walks every host interval per gap).
                    let attribute = len >= 0.1;
                    if attribute && late_to > g0 {
                        top = overlap(g0, late_to, &mut late_host);
                    }
                    if attribute && call_to > late_to {
                        let c = overlap(late_to, call_to, &mut call_host);
                        if top.is_none() {
                            top = c;
                        }
                    }
                    if attribute && g1 > call_to {
                        let w = overlap(call_to, g1, &mut wait_host);
                        if top.is_none() {
                            top = w;
                        }
                    }
                }
                None => s.unknown = len,
            }
            split.late += s.late;
            split.call += s.call;
            split.waited += s.waited;
            split.unknown += s.unknown;
            let b = if len >= 1.0 {
                0
            } else if len >= 0.1 {
                1
            } else {
                2
            };
            buckets[b].0 += 1;
            buckets[b].1 += len;
            if it.ahead == Some(0) {
                dry.0 += 1;
                dry.1 += len;
            }
            let e = by_next.entry(it.name.clone()).or_default();
            e.0 += 1;
            e.1 += len;
            if len >= 1.0 {
                let e = by_pair
                    .entry((prev_name.clone(), it.name.clone()))
                    .or_default();
                e.0 += 1;
                e.1 += len;
            }
            gaps.push(Gap {
                at: ms(g0 - t0),
                len,
                prev: prev_name.clone(),
                next: it.name.clone(),
                s,
                top: top.map_or_else(|| "-".to_string(), |(k, m)| format!("{}:{m:.2}", k.name())),
            });
        }
        if it.end >= busy_to {
            prev_name = it.name.clone();
        }
        busy_to = busy_to.max(it.end);
    }
    let idle = ms(span) - ms(busy_all);
    tracing::info!(
        span_ms = format!("{:.1}", ms(span)),
        busy_all_ms = format!("{:.1}", ms(busy_all)),
        busy_lists_ms = format!("{:.1}", ms(busy_lists)),
        outside_lists_ms = format!("{:.1}", ms(busy_all - busy_lists)),
        idle_ms = format!("{idle:.1}"),
        idle_pct = format!("{:.1}", 100.0 * idle / ms(span).max(1e-9)),
        busy_g_ms = format!("{:.1}", ms(union_len(&sorted(&per_q[0])))),
        busy_c_ms = format!("{:.1}", ms(union_len(&sorted(&per_q[1])))),
        busy_t_ms = format!("{:.1}", ms(union_len(&sorted(&per_q[2])))),
        notes,
        "vk card gap attribution (H28): span, card busy (any queue), lists only, card work outside the lists, true idle"
    );
    for (k, m, n) in &by_kind {
        tracing::info!(
            "vk card gap attribution:   {:14} {:8.1} ms {:6} spans {:7.3} ms/span",
            k.name(),
            m,
            n,
            m / (*n).max(1) as f64
        );
    }
    tracing::info!(
        cpu_late_ms = format!("{:.1}", split.late),
        in_submit_call_ms = format!("{:.1}", split.call),
        waited_after_submit_ms = format!("{:.1}", split.waited),
        unstamped_ms = format!("{:.1}", split.unknown),
        queue_dry_at_record = format!("{} gaps {:.1} ms", dry.0, dry.1),
        "vk card gap attribution: idle split (late: the next work's vkQueueSubmit2 began after the card ran dry; call: inside it; waited: submitted, the card waited on a semaphore or the driver)"
    );
    tracing::info!(
        ge_1ms = format!("{} gaps {:.1} ms", buckets[0].0, buckets[0].1),
        ms_0_1_to_1 = format!("{} gaps {:.1} ms", buckets[1].0, buckets[1].1),
        lt_0_1ms = format!("{} gaps {:.1} ms", buckets[2].0, buckets[2].1),
        "vk card gap attribution: gap sizes"
    );
    let mut lh: Vec<(Host, f64)> = late_host.into_iter().collect();
    lh.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut ch: Vec<(Host, f64)> = call_host.into_iter().collect();
    ch.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut wh: Vec<(Host, f64)> = wait_host.into_iter().collect();
    wh.sort_by(|a, b| b.1.total_cmp(&a.1));
    let fmt = |v: &[(Host, f64)]| {
        v.iter()
            .map(|(k, m)| format!("{}={m:.1}", k.name()))
            .collect::<Vec<_>>()
            .join(" ")
    };
    tracing::info!(
        "vk card gap attribution: host work of ours overlapping the CPU-late part (ms; threads overlap): {}",
        fmt(&lh)
    );
    tracing::info!(
        "vk card gap attribution: host work of ours overlapping the in-call part (ms): {}",
        fmt(&ch)
    );
    tracing::info!(
        "vk card gap attribution: host work of ours overlapping the waited part (ms): {}",
        fmt(&wh)
    );
    let mut host_tot: HashMap<Host, f64> = HashMap::new();
    for &(k, s, e) in host {
        *host_tot.entry(k).or_default() += ms(e.saturating_sub(s));
    }
    let mut ht: Vec<(Host, f64)> = host_tot.into_iter().collect();
    ht.sort_by(|a, b| b.1.total_cmp(&a.1));
    tracing::info!(
        "vk card gap attribution: host work of ours in the window (ms, all threads): {}",
        fmt(&ht)
    );
    let mut bn: Vec<(String, (usize, f64))> = by_next.into_iter().collect();
    bn.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    for (n, (c, m)) in bn.iter().take(10) {
        tracing::info!("vk card gap attribution:   ended by {n:44} {c:5}x {m:8.1} ms");
    }
    let mut bp: Vec<((String, String), (usize, f64))> = by_pair.into_iter().collect();
    bp.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    for ((p, n), (c, m)) in bp.iter().take(10) {
        tracing::info!(
            "vk card gap attribution:   >=1 ms after {p:40} -> {n:40} {c:5}x {m:8.1} ms"
        );
    }
    gaps.sort_by(|a, b| b.len.total_cmp(&a.len));
    for g in gaps.iter().take(15) {
        tracing::info!(
            "vk card gap attribution:   gap at {:9.2} ms {:7.2} ms  late {:6.2} call {:5.2} waited {:6.2} ?{:6.2}  {} -> {}  host {}",
            g.at,
            g.len,
            g.s.late,
            g.s.call,
            g.s.waited,
            g.s.unknown,
            g.prev,
            g.next,
            g.top
        );
    }
}

fn sorted(v: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v = v.to_vec();
    v.sort_unstable();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn it(start: u64, end: u64, kind: Option<Kind>, sub: Option<(u64, u64)>) -> Item {
        Item {
            start,
            end,
            kind,
            q: Some(0),
            ahead: Some(0),
            sub,
            name: kind.map_or("list".into(), |k| k.name().into()),
            detail: String::new(),
            calls: 0,
        }
    }

    #[test]
    fn vk_cpu_card_gap_h35a_frame_host_totals_only_with_the_switch() {
        // The kinds' order is their `as usize` (the totals are indexed so).
        for (i, k) in HOSTS.iter().enumerate() {
            assert_eq!(*k as usize, i);
        }
        let i = Host::WaitPending as usize;
        set_frame_host(false);
        let _ = take_frame_host();
        host(Host::WaitPending, Instant::now());
        // Other tests may run `host` meanwhile, but none of them times
        // `WaitPending` with the switch on.
        assert_eq!(take_frame_host().n[i], 0, "off: nothing kept");
        set_frame_host(true);
        let t0 = Instant::now() - std::time::Duration::from_millis(3);
        host(Host::WaitPending, t0);
        host(Host::WaitPending, Instant::now());
        let f = take_frame_host();
        set_frame_host(false);
        assert_eq!(f.n[i], 2);
        assert!(f.max_ns[i] >= 3_000_000, "the longest one: {}", f.max_ns[i]);
        assert!(f.ns[i] >= f.max_ns[i]);
        let g = take_frame_host();
        assert_eq!(
            (g.n[i], g.ns[i], g.max_ns[i]),
            (0, 0, 0),
            "taken: they start again"
        );
        assert_eq!(host_name(Host::MemBefore), "mem_before");
    }

    #[test]
    fn vk_cpu_card_gap_union_merges_overlaps() {
        assert_eq!(union_len(&[(0, 10), (5, 15), (20, 30)]), 25);
        assert_eq!(union_len(&[]), 0);
        assert_eq!(union_len(&[(0, 10), (2, 3)]), 10);
    }

    #[test]
    fn vk_cpu_card_gap_to_ticks_both_sides_of_the_calibration() {
        let at = Instant::now();
        let c = (1_000_000u64, at);
        let later = at + std::time::Duration::from_micros(10);
        assert_eq!(to_ticks(c, 1.0, later), 1_010_000);
        assert_eq!(to_ticks(c, 2.0, later), 1_005_000);
    }

    #[test]
    fn vk_gpu_card_gap_h28_spans_are_timed_only_in_the_window() {
        // H28: a span opened outside the window writes nothing; inside it,
        // its pair lands and is read back by `take` (start <= end), with the
        // submission's stamp; the clock goes with `shutdown`.
        use crate::testkit::Kit;
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev.device;
        make_clock(&k.dev);
        let family = k.dev.queues.family;
        k.dev
            .once(|cb| assert!(begin(d, cb, family, Kind::Item, 0, 0).is_none()))
            .unwrap();
        open();
        let mut cb_seen = vk::CommandBuffer::null();
        k.dev
            .once(|cb| {
                let tok = begin(d, cb, family, Kind::Prelude, 0, 3);
                assert!(tok.is_some(), "timed in the window");
                end(d, cb, tok);
                cb_seen = cb;
            })
            .unwrap();
        let t = Instant::now();
        note_submit(std::iter::once(cb_seen), t, t);
        close();
        let got = take().expect("a clock");
        assert_eq!(got.spans.len(), 1, "one span ({} unread)", got.unread);
        let sp = &got.spans[0];
        assert_eq!(sp.kind, Kind::Prelude);
        assert_eq!(sp.ahead, 3);
        assert!(sp.end >= sp.start);
        assert!(sp.sub.is_some(), "stamped");
        assert!(!active() && !stamping(), "the window is over");
        k.vvl_check().unwrap();
        shutdown(d);
        assert!(state().clock.is_none());
    }

    #[test]
    fn vk_cpu_card_gap_summary_runs_on_a_small_timeline() {
        // Smoke: a list, a gap the next prelude's late submit explains, a
        // gap after a submit that returned early, an overlap.
        let items = vec![
            it(0, 100, None, None),
            it(200, 250, Some(Kind::Prelude), Some((180, 190))),
            it(240, 400, None, Some((180, 190))),
            it(900, 950, Some(Kind::Flip), Some((100, 110))),
        ];
        let host = vec![(Host::Hook, 100, 180), (Host::BindSparse, 400, 900)];
        summary(&items, &host, 1.0, "test");
    }
}
