//! Card time per program (main 12-04, `VICTORY_VK_CARD_TIME=1`).
//!
//! The recorder writes a timestamp before each draw and dispatch (and at the
//! start and end of each command buffer). The gap between two timestamps is
//! charged to the program of the call recorded after the first one (the
//! frontend's `tag_calls`, its shader hash). The arena's marks are read when
//! the arena is checked out again (its lists have finished on the card by
//! then), and a report of the busiest programs is logged every 10 s.
//!
//! Timestamps are written at `ALL_COMMANDS`: each one lands when all earlier
//! work is done, so an interval is roughly the extra time the call took on
//! top of what was already running. Work on overlapping queues counts twice.

use super::card_gap;
use ash::vk;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The interval after this mark is not charged (a command buffer ended).
pub(crate) const END: u64 = u64::MAX;
/// The recorder's own work: barriers, copies, clears, the start of a list.
pub(crate) const OWN: u64 = u64::MAX - 1;
/// External RT structure builds (`Recorder::external`, e.g. `vkrt` BLAS/TLAS).
pub(crate) const RT: u64 = u64::MAX - 2;
/// The recorder's own work right after an `external` call (its state and
/// pass re-emitted, the barriers after it).
pub(crate) const OWN_AFTER_RT: u64 = u64::MAX - 3;
/// H25: the view heap's card writes in a release prelude (B4 / true
/// Architecture A, `desc::gpu::GpuDesc::record`: its barriers, the
/// translate, ops and sweep dispatches). A prelude is outside every list's
/// marks, so this is charged apart ([`PreludeClock`]) and not counted in
/// the lists' busy total.
pub(crate) const PRELUDE_DESC: u64 = u64::MAX - 4;
/// The recorder's own commands by kind ([`own_op`]): `OWN_OPS - op`.
const OWN_OPS: u64 = u64::MAX - 16;
/// Kinds of [`crate::sync::CrumbOp`] (it has 9).
const OWN_OP_KINDS: u64 = 12;

/// The label of the recorder's own command `op` (a copy, clear, value write
/// ...): the interval after it is that command and what the recorder
/// records before the next mark.
pub(crate) fn own_op(op: crate::sync::CrumbOp) -> u64 {
    OWN_OPS - (op as u64).min(OWN_OP_KINDS - 1)
}

/// Whether `label` is one of the recorder's own (any `OWN*` label).
fn is_own(label: u64) -> bool {
    label == OWN
        || label == OWN_AFTER_RT
        || (OWN_OPS - (OWN_OP_KINDS - 1)..=OWN_OPS).contains(&label)
}

/// The report's name of an own label.
fn own_name(label: u64) -> String {
    use crate::sync::CrumbOp as C;
    if label == OWN {
        return "(recorder: list start)".to_string();
    }
    if label == OWN_AFTER_RT {
        return "(recorder: after vkrt)".to_string();
    }
    let ops = [
        C::CopyBuffer,
        C::CopyImage,
        C::BufferToImage,
        C::ImageToBuffer,
        C::Resolve,
        C::ClearColor,
        C::ClearDepth,
        C::WriteValue,
        C::Timestamp,
    ];
    match ops.iter().find(|&&o| own_op(o) == label) {
        Some(o) => format!("(recorder: {})", o.name()),
        None => "(recorder: other)".to_string(),
    }
}
/// Marks per arena between two checkouts; later ones are dropped.
const PER_ARENA: u32 = 32768;

pub fn on() -> bool {
    mode() != Mode::Off
}

/// `VICTORY_VK_CARD_TIME`: `1` a mark before every call; `lists` (frame
/// pacing, 12-09) only at each command buffer's start and end and around
/// the RT builds, each segment named by its first call's program, so the
/// card's per-list times come without a timestamp between every two draws
/// (an `ALL_COMMANDS` mark waits for all earlier work and changes the
/// frame it measures).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    Calls,
    Lists,
}

pub fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("VICTORY_VK_CARD_TIME").as_deref() {
        Ok("1") => Mode::Calls,
        Ok("lists") => Mode::Lists,
        _ => Mode::Off,
    })
}

/// Whether a mark with `label` writes a timestamp in [`Mode::Lists`]: the
/// start and end of a command buffer and the RT builds' edges.
fn list_edge(label: u64) -> bool {
    label == OWN || label == END || label == RT || label == OWN_AFTER_RT
}

/// A timeline asked for now (`timeline_start`), taken at the next harvest.
static TIMELINE_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Starts the 3 s timeline at the next harvest (once a run; the bench's
/// `VICTORY_VK_CARD_TIMELINE_SEG` calls it as the named segment opens).
pub fn timeline_start() {
    TIMELINE_ASKED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// One command-buffer segment on the card (`VICTORY_VK_CARD_TIMELINE`).
struct Seg {
    start: u64,
    end: u64,
    calls: u32,
    top: Vec<(u64, f64)>,
    /// H28: harvested in the grace after the window.
    late: bool,
    /// H28: the timeline (0 G, 1 C, 2 T), the items in flight on it at the
    /// release, and the `vkQueueSubmit2` call that carried it
    /// (`card_gap::register_list` / `note_submit`).
    q: Option<u8>,
    ahead: Option<u64>,
    sub: Option<card_gap::Sub>,
}

/// `VICTORY_VK_CARD_TIMELINE=<s>` (main 12-04: frames alternate ~70 / ~550
/// ms on vk): the segments harvested from <s> seconds after the first
/// harvest, for 3 s, logged once as a timeline (start, length, gap to the
/// last end, calls, top programs).
fn timeline_from() -> Option<f64> {
    static T: OnceLock<Option<f64>> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("VICTORY_VK_CARD_TIMELINE")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

/// H28: after the 3 s window, lists are still harvested this long (they
/// finish on the card after the window's last submissions) before the dump;
/// only the parts inside the window are kept ([`card_gap`]).
const TIMELINE_GRACE_S: f64 = 0.75;

fn timeline_due(b: &mut Books) -> bool {
    if b.timeline_done {
        return false;
    }
    let t0 = *b.t0.get_or_insert_with(Instant::now);
    let s = t0.elapsed().as_secs_f64();
    if b.forced_from.is_none() && TIMELINE_ASKED.swap(false, std::sync::atomic::Ordering::Relaxed) {
        b.forced_from = Some(s);
    }
    let Some(from) = b.forced_from.or_else(timeline_from) else {
        return false;
    };
    if s < from {
        return false;
    }
    if s < from + 3.0 {
        if !b.timeline_open {
            b.timeline_open = true;
            card_gap::open();
        }
        return true;
    }
    // H28: the window closes to new spans; lists finishing on the card
    // after it are still taken for a short grace (kept only inside it).
    card_gap::close();
    if card_gap::calibrated() && s < from + 3.0 + TIMELINE_GRACE_S {
        b.timeline_grace = true;
        return true;
    }
    b.timeline_done = true;
    dump_timeline(b);
    false
}

/// The program name of a list segment's top label.
fn label_name(b: &Books, l: u64) -> String {
    match l {
        l if is_own(l) => own_name(l),
        l => b
            .names
            .get(&l)
            .map(|n| n.chars().take(40).collect())
            .unwrap_or_else(|| format!("{l:x}")),
    }
}

fn dump_timeline(b: &mut Books) {
    use card_gap::Item;
    let segs = std::mem::take(&mut b.segs);
    let period = PERIOD_NS.get().copied().unwrap_or(1.0);
    // H28: the timed spans outside the lists, the host intervals and the
    // window's bounds in card ticks (with a calibration).
    let taken = card_gap::take();
    let period = taken.as_ref().map_or(period, |t| t.period_ns);
    let calib = taken.as_ref().and_then(|t| t.calib);
    let ticks = |t: Instant| calib.map(|c| card_gap::to_ticks(c, period, t));
    let window = taken
        .as_ref()
        .and_then(|t| Some((ticks(t.open?)?, ticks(t.close?)?)));
    let mut items: Vec<Item> = Vec::with_capacity(segs.len());
    for s in segs {
        if s.late && window.is_none_or(|(_, hi)| s.start >= hi) {
            continue;
        }
        let name = s
            .top
            .first()
            .map_or_else(|| own_name(OWN), |&(l, _)| label_name(b, l));
        let detail: Vec<String> = s
            .top
            .iter()
            .map(|&(l, m)| format!("{}:{m:.2}", label_name(b, l)))
            .collect();
        items.push(Item {
            start: s.start,
            end: s.end,
            kind: None,
            q: s.q,
            ahead: s.ahead,
            sub: s.sub.and_then(|(a, z)| Some((ticks(a)?, ticks(z)?))),
            name,
            detail: detail.join(" "),
            calls: s.calls,
        });
    }
    let mut notes = String::new();
    let mut host = Vec::new();
    if let Some(t) = &taken {
        for sp in &t.spans {
            items.push(Item {
                start: sp.start,
                end: sp.end,
                kind: Some(sp.kind),
                q: Some(sp.q),
                ahead: Some(sp.ahead),
                sub: sp.sub.and_then(|(a, z)| Some((ticks(a)?, ticks(z)?))),
                name: sp.kind.name().to_string(),
                detail: format!(
                    "{}:{:.2}",
                    sp.kind.name(),
                    (sp.end - sp.start) as f64 * period / 1e6
                ),
                calls: 0,
            });
        }
        for &(k, a, z) in &t.host {
            if let (Some(a), Some(z)) = (ticks(a), ticks(z)) {
                host.push((k, a, z));
            }
        }
        notes = format!(
            "spans {} (not landed {}, not timed {}), host intervals {}, calibrated {}",
            t.spans.len(),
            t.unread,
            t.dropped,
            t.host.len(),
            calib.is_some()
        );
    }
    // Inside the window only (with a calibration): the lists harvested
    // in it ran partly before it, the grace's partly after.
    if let Some((lo, hi)) = window {
        items.retain(|i| i.end > lo && i.start < hi);
        for i in &mut items {
            i.start = i.start.max(lo);
            i.end = i.end.min(hi);
        }
    }
    items.sort_by_key(|i| i.start);
    let Some(t0) = items.first().map(|s| s.start) else {
        return;
    };
    let ms = |t: u64| t.saturating_sub(t0) as f64 * period / 1e6;
    let mut last_end = t0;
    let mut busy_to = t0;
    let mut idle = 0.0;
    tracing::info!(
        segments = items.len(),
        "vk card timeline (VICTORY_VK_CARD_TIMELINE): start ms, length ms, gap ms (card idle before it), calls, top programs [H28: q=G/C/T, ahead=items in flight on its queue at release, sub=start minus its vkQueueSubmit2's return ms]"
    );
    for s in &items {
        let gap = if s.start > busy_to {
            (s.start - busy_to) as f64 * period / 1e6
        } else {
            0.0
        };
        idle += gap;
        let q = match s.q {
            Some(0) => "G",
            Some(1) => "C",
            Some(2) => "T",
            _ => "?",
        };
        let sub = s.sub.map_or_else(
            || "-".to_string(),
            |(_, z)| format!("{:.2}", (s.start as f64 - z as f64) * period / 1e6),
        );
        let ahead = s.ahead.map_or_else(|| "-".to_string(), |a| a.to_string());
        tracing::info!(
            "vk card timeline: {:9.2} {:7.2} {:7.2} {:5} {} q={q} ahead={ahead} sub={sub}",
            ms(s.start),
            (s.end - s.start) as f64 * period / 1e6,
            gap,
            s.calls,
            s.detail,
        );
        last_end = last_end.max(s.end);
        busy_to = busy_to.max(s.end);
    }
    tracing::info!(
        span_ms = format!("{:.1}", ms(last_end)),
        idle_ms = format!("{idle:.1}"),
        "vk card timeline: end"
    );
    card_gap::summary(&items, &host, period, &notes);
}

static PERIOD_NS: OnceLock<f64> = OnceLock::new();

#[derive(Default)]
struct Books {
    segs: Vec<Seg>,
    t0: Option<Instant>,
    timeline_done: bool,
    /// H28: the window was opened (`card_gap::open`) / is in its grace.
    timeline_open: bool,
    timeline_grace: bool,
    /// When [`timeline_start`] asked (s after `t0`).
    forced_from: Option<f64>,
    by_label: HashMap<u64, (f64, u64)>,
    names: HashMap<u64, String>,
    busy_ms: f64,
    lists: u64,
    dropped: u64,
    since: Option<Instant>,
}

fn books() -> &'static Mutex<Books> {
    static B: OnceLock<Mutex<Books>> = OnceLock::new();
    B.get_or_init(Default::default)
}

/// Names `label` (a shader hash) in the reports.
pub fn name(label: u64, name: &str) {
    let mut b = books().lock().unwrap_or_else(|e| e.into_inner());
    b.names.entry(label).or_insert_with(|| name.to_string());
}

/// [`name`], with the name made only for a label not named yet. A thread
/// that has named `label` (or found it named) before returns without the
/// shared lock. WPR run 1958 (`VICTORY_VK_CARD_TIME=lists`): the frontend
/// made each bound stage's name (a scan of the shader's whole container and
/// a `String`) at every bind, 15.7% of the process's samples on the five
/// render workers, to have `name` drop it.
pub fn name_with(label: u64, make: impl FnOnce() -> Option<String>) {
    use std::cell::RefCell;
    use std::collections::HashSet;
    thread_local! {
        static NAMED: RefCell<HashSet<u64>> = RefCell::new(HashSet::new());
    }
    if NAMED
        .try_with(|n| n.borrow().contains(&label))
        .unwrap_or(false)
    {
        return;
    }
    let known = books()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .names
        .contains_key(&label);
    if !known {
        // Made outside the lock: the other recording threads name too.
        let made = make().unwrap_or_default();
        books()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .names
            .entry(label)
            .or_insert(made);
    }
    let _ = NAMED.try_with(|n| n.borrow_mut().insert(label));
}

/// One arena's timestamp marks.
pub(crate) struct Marks {
    pool: vk::QueryPool,
    labels: Vec<u64>,
    /// H28: the command buffer of each mark (a segment's first one names
    /// its submission, `card_gap::list_sub`).
    cbs: Vec<vk::CommandBuffer>,
    /// [`Mode::Lists`]: the first program after each mark (0: none yet).
    first: Vec<u64>,
    dropped: u64,
}

impl Marks {
    pub(crate) fn new(d: &ash::Device) -> Option<Marks> {
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(PER_ARENA);
        // SAFETY: a valid create info; destroyed by `destroy`.
        let pool = unsafe { d.create_query_pool(&ci, None) }.ok()?;
        // SAFETY: `hostQueryReset` is enabled (device.rs); the pool is new.
        unsafe { d.reset_query_pool(pool, 0, PER_ARENA) };
        Some(Marks {
            pool,
            labels: Vec::new(),
            cbs: Vec::new(),
            first: Vec::new(),
            dropped: 0,
        })
    }

    /// A timestamp into `cb` charged to `label` until the next one.
    pub(crate) fn mark(&mut self, d: &ash::Device, cb: vk::CommandBuffer, label: u64) {
        if mode() == Mode::Lists && !list_edge(label) {
            // Names the interval of the last mark (its first program).
            if !is_own(label)
                && let Some(f) = self.first.last_mut()
                && *f == 0
            {
                *f = label;
            }
            return;
        }
        let slot = self.labels.len() as u32;
        if slot >= PER_ARENA {
            self.dropped += 1;
            return;
        }
        // SAFETY: recording; the slot was reset on the host and is used once
        // between checkouts.
        unsafe {
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, slot)
        };
        self.labels.push(label);
        self.cbs.push(cb);
        self.first.push(0);
    }

    /// Reads the marks of lists that have finished (the arena came back),
    /// charges the intervals and resets the slots.
    pub(crate) fn harvest(&mut self, d: &ash::Device, period_ns: f64) {
        let _ = PERIOD_NS.set(period_ns);
        let n = self.labels.len();
        if n == 0 {
            return;
        }
        let mut t = vec![0u64; n];
        // SAFETY: the arena's lists have finished; the slots 0..n were
        // written. No WAIT: a slot not written (a list never submitted)
        // returns NOT_READY and is skipped.
        let ok = unsafe {
            d.get_query_pool_results(self.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64)
        }
        .is_ok();
        let mut b = books().lock().unwrap_or_else(|e| e.into_inner());
        if ok && timeline_due(&mut b) {
            // Segments: from the mark after an END (or the first) to the END.
            let mut first = 0usize;
            for i in 0..n {
                if self.labels[i] != END {
                    continue;
                }
                let (a, z) = (t[first], t[i]);
                if z >= a && i > first {
                    let mut by: HashMap<u64, f64> = HashMap::new();
                    for j in first..i {
                        if t[j + 1] >= t[j] {
                            *by.entry(self.labels[j]).or_default() +=
                                (t[j + 1] - t[j]) as f64 * period_ns / 1e6;
                        }
                    }
                    let mut v: Vec<(u64, f64)> = by.into_iter().collect();
                    v.sort_by(|x, y| y.1.total_cmp(&x.1));
                    let mut top: Vec<(u64, f64)> = v.into_iter().take(3).collect();
                    if mode() == Mode::Lists {
                        // The segment by its first program.
                        let name = self.first[first..i].iter().copied().find(|&f| f != 0);
                        top = vec![(name.unwrap_or(OWN), (z - a) as f64 * period_ns / 1e6)];
                    }
                    let reg = card_gap::list_sub(self.cbs[first]);
                    let late = b.timeline_grace;
                    b.segs.push(Seg {
                        start: a,
                        end: z,
                        calls: (i - first) as u32,
                        top,
                        late,
                        q: reg.map(|r| r.q),
                        ahead: reg.map(|r| r.ahead),
                        sub: reg.and_then(|r| r.sub),
                    });
                }
                first = i + 1;
            }
        }
        if ok {
            for i in 0..n.saturating_sub(1) {
                let mut label = self.labels[i];
                if mode() == Mode::Lists && label == OWN && self.first[i] != 0 {
                    label = self.first[i];
                }
                if label == END {
                    b.lists += 1;
                    continue;
                }
                let (a, z) = (t[i], t[i + 1]);
                if z < a {
                    continue;
                }
                let ms = (z - a) as f64 * period_ns / 1e6;
                // A gap over a second is a list that waited (not work).
                if ms > 1000.0 {
                    continue;
                }
                let e = b.by_label.entry(label).or_default();
                e.0 += ms;
                e.1 += 1;
                b.busy_ms += ms;
            }
        }
        b.dropped += std::mem::take(&mut self.dropped);
        let now = Instant::now();
        let since = *b.since.get_or_insert(now);
        let secs = now.duration_since(since).as_secs_f64();
        if secs >= 10.0 {
            report(&mut b, secs);
            b.since = Some(now);
        }
        drop(b);
        // SAFETY: the lists that wrote the slots have finished.
        unsafe { d.reset_query_pool(self.pool, 0, n as u32) };
        self.labels.clear();
        self.cbs.clear();
        self.first.clear();
    }

    pub(crate) fn destroy(self, d: &ash::Device) {
        // SAFETY: the arena's lists have finished (the pool's destroy waits).
        unsafe { d.destroy_query_pool(self.pool, None) };
    }
}

/// Prelude spans a [`PreludeClock`] keeps (two timestamps each): a span's
/// pair is read back when the clock comes round to it again, ~1024
/// preludes (seconds) later.
const PRELUDE_PAIRS: usize = 1024;

/// H25: card time of work recorded outside the lists (a release prelude's
/// view heap writes), charged to one label. A timestamp at `ALL_COMMANDS`
/// before the span (it lands when everything before it is done) and one
/// after it.
pub(crate) struct PreludeClock {
    pool: vk::QueryPool,
    label: u64,
    period_ns: f64,
    used: Vec<bool>,
    next: usize,
}

impl PreludeClock {
    pub(crate) fn new(d: &ash::Device, label: u64, period_ns: f64) -> Option<PreludeClock> {
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(PRELUDE_PAIRS as u32 * 2);
        // SAFETY: a valid create info; destroyed by `destroy`.
        let pool = unsafe { d.create_query_pool(&ci, None) }.ok()?;
        // SAFETY: `hostQueryReset` is enabled (device.rs); the pool is new.
        unsafe { d.reset_query_pool(pool, 0, PRELUDE_PAIRS as u32 * 2) };
        Some(PreludeClock {
            pool,
            label,
            period_ns,
            used: vec![false; PRELUDE_PAIRS],
            next: 0,
        })
    }

    /// Opens a span in `cb` (recording): its pair, or `None` (not timed:
    /// the pair's last span has not landed yet). Charges the pair's last
    /// span first.
    pub(crate) fn begin(&mut self, d: &ash::Device, cb: vk::CommandBuffer) -> Option<u32> {
        let i = self.next;
        self.next = (i + 1) % PRELUDE_PAIRS;
        let first = i as u32 * 2;
        if self.used[i] {
            let mut t = [0u64; 2];
            // SAFETY: the pair's queries; no WAIT (NOT_READY: still pending,
            // or never submitted).
            let ok = unsafe {
                d.get_query_pool_results(self.pool, first, &mut t, vk::QueryResultFlags::TYPE_64)
            }
            .is_ok();
            if !ok {
                return None;
            }
            if t[1] >= t[0] {
                charge(
                    self.label,
                    (t[1] - t[0]) as f64 * self.period_ns / 1e6,
                    self.period_ns,
                );
            }
        }
        // SAFETY: the pair's last span (if any) has landed; reset on the
        // host before its next use.
        unsafe {
            d.reset_query_pool(self.pool, first, 2);
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, first);
        }
        self.used[i] = true;
        Some(i as u32)
    }

    /// Closes span `pair` (from [`Self::begin`] on the same `cb`).
    pub(crate) fn end(&self, d: &ash::Device, cb: vk::CommandBuffer, pair: u32) {
        // SAFETY: recording; the pair was reset by `begin`.
        unsafe {
            d.cmd_write_timestamp2(
                cb,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                self.pool,
                pair * 2 + 1,
            )
        };
    }

    pub(crate) fn destroy(&self, d: &ash::Device) {
        // SAFETY: no work may use the pool any more (the owner's contract).
        unsafe { d.destroy_query_pool(self.pool, None) };
    }
}

/// `ms` of card time to `label`, outside the lists' busy total (the next
/// report shows it).
fn charge(label: u64, ms: f64, period_ns: f64) {
    let _ = PERIOD_NS.set(period_ns);
    if ms > 1000.0 {
        return;
    }
    let mut b = books().lock().unwrap_or_else(|e| e.into_inner());
    let e = b.by_label.entry(label).or_default();
    e.0 += ms;
    e.1 += 1;
}

fn report(b: &mut Books, secs: f64) {
    let mut v: Vec<(u64, f64, u64)> = b.by_label.iter().map(|(k, e)| (*k, e.0, e.1)).collect();
    v.sort_by(|x, y| y.1.total_cmp(&x.1));
    let busy = b.busy_ms;
    let (own_ms, own_calls) = v
        .iter()
        .filter(|(l, _, _)| is_own(*l))
        .fold((0.0, 0u64), |(m, c), (_, ms, n)| (m + ms, c + n));
    tracing::info!(
        own_ms_per_s = format!("{:.1}", own_ms / secs),
        own_calls,
        "vk card time: the recorder's own work, all kinds"
    );
    tracing::info!(
        secs = format!("{secs:.1}"),
        busy_ms_per_s = format!("{:.0}", busy / secs),
        lists = b.lists,
        programs = v.len(),
        dropped = b.dropped,
        "vk card time (VICTORY_VK_CARD_TIME): charged card ms per wall second"
    );
    // `VICTORY_VK_CARD_TIME_TOP=<n>`: rows a report lists (40; the whole
    // table for a ranking of every program).
    static TOP: OnceLock<usize> = OnceLock::new();
    let top = *TOP.get_or_init(|| {
        std::env::var("VICTORY_VK_CARD_TIME_TOP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(40)
    });
    for (label, ms, calls) in v.iter().take(top) {
        let name = match *label {
            l if is_own(l) => own_name(l),
            RT => "(vkrt: BLAS/TLAS builds)".to_string(),
            PRELUDE_DESC => "(prelude: view heap card writes, not in busy)".to_string(),
            0 => "(untagged)".to_string(),
            l => b.names.get(&l).cloned().unwrap_or_default(),
        };
        tracing::info!(
            "vk card time:   {:7.1} ms/s {:5.1}%  {:7} calls  {:7.3} ms/call  {:016x} {}",
            ms / secs,
            100.0 * ms / busy.max(1e-9),
            calls,
            ms / (*calls).max(1) as f64,
            label,
            name
        );
    }
    b.by_label.clear();
    b.busy_ms = 0.0;
    b.lists = 0;
    b.dropped = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    #[test]
    fn vk_gpu_card_time_h25_prelude_clock_charges_each_span_once_round() {
        // H25: a span's pair is read back (charged to the clock's label,
        // outside the lists' busy total) when the clock comes round to it,
        // and reused after a host reset.
        let Some(k) = Kit::for_test() else { return };
        let d = &k.dev.device;
        const LABEL: u64 = u64::MAX - 5;
        let period = f64::from(k.dev.props.limits.timestamp_period);
        let mut c = PreludeClock::new(d, LABEL, period).unwrap();
        let charged = || {
            let b = books().lock().unwrap();
            (b.by_label.get(&LABEL).copied(), b.busy_ms)
        };
        let busy0 = charged().1;
        let spans = PRELUDE_PAIRS + 3;
        for _ in 0..spans {
            k.dev
                .once(|cb| {
                    let pair = c.begin(d, cb).expect("every earlier span landed");
                    c.end(d, cb, pair);
                })
                .unwrap();
        }
        let (got, busy) = charged();
        let (ms, calls) = got.expect("charged");
        assert_eq!(calls, 3, "the first three pairs came round");
        assert!((0.0..1.0).contains(&ms), "{ms} ms for three empty spans");
        assert_eq!(busy, busy0, "not in the lists' busy total");
        k.vvl_check().unwrap();
        books().lock().unwrap().by_label.remove(&LABEL);
        c.destroy(d);
    }
}
