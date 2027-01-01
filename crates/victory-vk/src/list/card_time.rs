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
/// [`Mode::Steps`]: a barrier the recorder emitted; the interval after it is
/// what ran until the next one.
pub(crate) const STEP: u64 = u64::MAX - 6;
/// Foreign external commands (`Recorder::external_foreign`) without a more
/// specific tag (e.g. FG, guide prep).
pub const EXT_FOREIGN: u64 = u64::MAX - 7;
/// DLSS Super Resolution (`vklist::dlss`) external commands.
pub const DLSS_SR: u64 = u64::MAX - 8;
/// DLSS Ray Reconstruction (`vklist::rr`) external commands.
pub const DLSS_RR: u64 = u64::MAX - 9;
/// Smooth mist (`vklist::mist`) external commands.
pub const MIST: u64 = u64::MAX - 10;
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
        || label == STEP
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
    if label == STEP {
        return "(recorder: a step with no call)".to_string();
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
/// frame it measures); `steps` at the same places and after every barrier
/// the recorder emits. The card drains there anyway, so the marks add no
/// wait of their own and an interval is a *step*: everything that ran
/// between two barriers and the second one's drain, with the programs,
/// calls and direct workgroups in it ([`Notes`]). `1` sums the draws of a
/// pass as if each ran alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    Calls,
    Lists,
    Steps,
}

pub fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("VICTORY_VK_CARD_TIME").as_deref() {
        Ok("1") => Mode::Calls,
        Ok("lists") => Mode::Lists,
        Ok("steps") => Mode::Steps,
        _ => Mode::Off,
    })
}

/// Whether a mark with `label` writes a timestamp in `mode`:
/// [`Mode::Lists`] at the start and end of a command buffer and the RT
/// builds' edges, [`Mode::Steps`] also at the recorder's barriers.
fn stamped(mode: Mode, label: u64) -> bool {
    match mode {
        Mode::Off => false,
        Mode::Calls => label != STEP,
        Mode::Lists => {
            matches!(
                label,
                OWN | END | RT | OWN_AFTER_RT | EXT_FOREIGN | DLSS_SR | DLSS_RR | MIST
            )
        }
        Mode::Steps => label == STEP || stamped(Mode::Lists, label),
    }
}

/// What one mark's interval ran, in recording order ([`Mode::Steps`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Note {
    /// The mark (its index among the arena's).
    mark: u32,
    /// A program's hash or one of the recorder's own labels.
    label: u64,
    calls: u32,
    /// Workgroups of its direct dispatches (0: draws, indirect calls).
    groups: u64,
}

/// The arena's [`Note`]s, sorted by mark; calls of one program in a row are
/// one note.
#[derive(Default)]
struct Notes(Vec<Note>);

impl Notes {
    fn add(&mut self, mark: u32, label: u64) {
        match self.0.last_mut() {
            Some(n) if n.mark == mark && n.label == label => n.calls += 1,
            _ => self.0.push(Note {
                mark,
                label,
                calls: 1,
                groups: 0,
            }),
        }
    }

    /// The last call was a direct dispatch of `n` workgroups.
    fn groups(&mut self, n: u64) {
        if let Some(l) = self.0.last_mut() {
            l.groups += n;
        }
    }

    /// The notes of `mark`.
    fn of(&self, mark: u32) -> &[Note] {
        let a = self.0.partition_point(|n| n.mark < mark);
        let z = self.0.partition_point(|n| n.mark <= mark);
        &self.0[a..z]
    }
}

/// `VICTORY_VK_CARD_DUMP=<file>` with [`Mode::Steps`]: the timeline window's
/// steps go to this file as they are (see [`write_steps`]), to be joined
/// with a trace of the card's counters, and not to the log line by line.
fn dump_path() -> Option<&'static std::path::Path> {
    static P: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    P.get_or_init(|| {
        (mode() == Mode::Steps)
            .then(|| std::env::var_os("VICTORY_VK_CARD_DUMP"))
            .flatten()
            .map(Into::into)
    })
    .as_deref()
}

/// Whether [`rt_stamp`] stamps (the steps dump is on).
pub(crate) fn dumps() -> bool {
    dump_path().is_some()
}

/// A timeline asked for now (`timeline_start`), taken at the next harvest.
static TIMELINE_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Starts the timeline at the next harvest (once a run; the bench's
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
/// harvest, for [`window_s`], logged once as a timeline (start, length, gap
/// to the last end, calls, top programs).
fn timeline_from() -> Option<f64> {
    static T: OnceLock<Option<f64>> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("VICTORY_VK_CARD_TIMELINE")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

/// `VICTORY_VK_CARD_TIMELINE_S`: the window's length in seconds (3).
fn window_s() -> f64 {
    static S: OnceLock<f64> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_VK_CARD_TIMELINE_S")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite())
            .unwrap_or(3.0)
            .clamp(0.1, 20.0)
    })
}

/// H28: after the window, lists are still harvested this long (they
/// finish on the card after the window's last submissions) before the dump;
/// only the parts inside the window are kept ([`card_gap`]).
const TIMELINE_GRACE_S: f64 = 0.75;

fn timeline_due(b: &mut Books, d: &ash::Device) -> bool {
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
    if s < from + window_s() {
        if !b.timeline_open {
            b.timeline_open = true;
            card_gap::open();
        }
        return true;
    }
    // H28: the window closes to new spans; lists finishing on the card
    // after it are still taken for a short grace (kept only inside it).
    card_gap::close();
    if card_gap::calibrated() && s < from + window_s() + TIMELINE_GRACE_S {
        b.timeline_grace = true;
        return true;
    }
    b.timeline_done = true;
    // Only what is read off the card is read here: the caller holds the
    // submitter's lock, and every thread that records takes the books'. The
    // lines (and the steps' file) are made on a thread of their own.
    // (In a cell, so that it is still ours if there is no thread.)
    let dump = std::sync::Arc::new(Mutex::new(Some(Dump::take(b, d))));
    let write = |d: &Mutex<Option<Dump>>| {
        let d = d.lock().unwrap_or_else(|e| e.into_inner()).take();
        d.map_or((), dump_timeline)
    };
    let theirs = dump.clone();
    let made = std::thread::Builder::new()
        .name("vk-card-dump".into())
        .spawn(move || write(&theirs));
    if made.is_err() {
        write(&dump);
    }
    false
}

/// The program name of a list segment's top label.
fn label_name(names: &HashMap<u64, String>, l: u64) -> String {
    match l {
        l if is_own(l) => own_name(l),
        l => names
            .get(&l)
            .map(|n| n.chars().take(40).collect())
            .unwrap_or_else(|| format!("{l:x}")),
    }
}

/// What the window collected, off the card and out of the books.
struct Dump {
    segs: Vec<Seg>,
    steps: Vec<Step>,
    step_notes: Vec<Note>,
    names: HashMap<u64, String>,
    taken: Option<card_gap::Taken>,
    /// The [`rt_stamp`]s that ran.
    rt: Vec<RtRan>,
}

impl Dump {
    fn take(b: &mut Books, d: &ash::Device) -> Dump {
        Dump {
            segs: std::mem::take(&mut b.segs),
            steps: std::mem::take(&mut b.steps),
            step_notes: std::mem::take(&mut b.step_notes),
            names: b.names.clone(),
            taken: card_gap::take(),
            rt: if dump_path().is_some() {
                read_rt(d)
            } else {
                Vec::new()
            },
        }
    }
}

fn dump_timeline(dump: Dump) {
    use card_gap::Item;
    let Dump {
        segs,
        steps,
        step_notes,
        names,
        taken,
        rt,
    } = dump;
    let period = PERIOD_NS.get().copied().unwrap_or(1.0);
    // H28: the timed spans outside the lists, the host intervals and the
    // window's bounds in card ticks (with a calibration).
    let period = taken.as_ref().map_or(period, |t| t.period_ns);
    let calib = taken.as_ref().and_then(|t| t.calib);
    if let Some(path) = dump_path() {
        let r = std::fs::File::create(path).and_then(|f| {
            let mut w = std::io::BufWriter::new(f);
            write_steps(&mut w, &steps, &step_notes, &names, taken.as_ref(), period)?;
            write_rt(&mut w, &rt)?;
            std::io::Write::flush(&mut w)
        });
        tracing::info!(
            steps = steps.len(),
            ok = r.is_ok(),
            "vk card timeline: steps written (VICTORY_VK_CARD_DUMP)"
        );
    }
    let ticks = |t: Instant| calib.map(|c| card_gap::to_ticks(c, period, t));
    let subs = taken.as_ref().map_or(Vec::new(), |t| sub_ticks(t, period));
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
            .map_or_else(|| own_name(OWN), |&(l, _)| label_name(&names, l));
        let detail: Vec<String> = s
            .top
            .iter()
            .map(|&(l, m)| format!("{}:{m:.2}", label_name(&names, l)))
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
            waits: Vec::new(),
            signal: None,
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
                detail: sp.waits.iter().fold(
                    format!(
                        "{}:{:.2}",
                        sp.kind.name(),
                        (sp.end - sp.start) as f64 * period / 1e6
                    ),
                    |d, w| d + &format!(" waits={}@{}", w.tag.name(), w.value),
                ),
                calls: 0,
                waits: sp.waits.clone(),
                signal: sp.signal,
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
        if dump_path().is_none() {
            tracing::info!(
                "vk card timeline: {:9.2} {:7.2} {:7.2} {:5} {} q={q} ahead={ahead} sub={sub}",
                ms(s.start),
                (s.end - s.start) as f64 * period / 1e6,
                gap,
                s.calls,
                s.detail,
            );
        }
        last_end = last_end.max(s.end);
        busy_to = busy_to.max(s.end);
    }
    tracing::info!(
        span_ms = format!("{:.1}", ms(last_end)),
        idle_ms = format!("{idle:.1}"),
        "vk card timeline: end"
    );
    card_gap::summary(&items, &host, period, &notes);
    let window = window.unwrap_or((t0, last_end));
    let each = dump_path().is_none();
    card_gap::sub::report(&items, &subs, window, t0, period, each);
    if let (Some(t), Some(c)) = (taken, calib) {
        let ticks = |i: Instant| card_gap::to_ticks(c, period, i);
        let title: Vec<_> = t.title.into_iter().map(|t| t.in_ticks(&ticks)).collect();
        card_gap::title::report(&items, &subs, &title, t0, period, each);
    }
}

/// What the submit thread did at each moment, in card ticks (nothing without a
/// calibration).
fn sub_ticks(t: &card_gap::Taken, period_ns: f64) -> Vec<card_gap::sub::SubSpan<u64>> {
    let Some(c) = t.calib else {
        return Vec::new();
    };
    let ticks = |i: Instant| card_gap::to_ticks(c, period_ns, i);
    let spans = t.subs.iter().map(|s| card_gap::sub::SubSpan {
        state: s.state,
        what: s.what,
        what_ns: s.what_ns,
        from: ticks(s.from),
        to: ticks(s.to),
    });
    card_gap::sub::flat(spans.collect())
}

/// One step of the window ([`Mode::Steps`] with [`dump_path`]).
struct Step {
    /// The timeline of its list (0 G, 1 C, 2 T; `None`: recorded before the
    /// window opened).
    q: Option<u8>,
    /// Its command buffer (a list's steps share one).
    cb: u64,
    start: u64,
    end: u64,
    /// The mark that began it.
    label: u64,
    /// Its notes in [`Books::step_notes`].
    notes: std::ops::Range<usize>,
}

/// The window's steps as text, a record a line, times in card ticks:
/// `P` ns a tick; `C` a calibration (`open` / `close`: ticks, ns since the
/// Unix epoch); `W` the window's bounds (ns since the epoch); `N` a label's
/// name; `X` a span outside the lists (kind, queue, start, end); `H` a state of
/// the submit thread (its name, start, end; `card_gap::sub`); `S` a step
/// (queue, command buffer, start, end, the mark that began it, then
/// `label:calls:groups` for what it ran). Names are the title's: the file
/// stays on this PC.
fn write_steps(
    w: &mut impl std::io::Write,
    steps: &[Step],
    notes: &[Note],
    names: &HashMap<u64, String>,
    taken: Option<&card_gap::Taken>,
    period_ns: f64,
) -> std::io::Result<()> {
    writeln!(w, "P {period_ns}")?;
    if let Some(t) = taken {
        let (now, utc) = (Instant::now(), std::time::SystemTime::now());
        let ns = |i: Instant| {
            let at = utc - now.saturating_duration_since(i);
            at.duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        };
        for (at, c) in [("open", t.calib), ("close", t.calib_close)] {
            if let Some((ticks, i)) = c {
                writeln!(w, "C {at} {ticks} {}", ns(i))?;
            }
        }
        if let (Some(a), Some(z)) = (t.open, t.close) {
            writeln!(w, "W {} {}", ns(a), ns(z))?;
        }
        for s in &t.spans {
            writeln!(w, "X {} {} {} {}", s.kind.name(), s.q, s.start, s.end)?;
        }
        for s in sub_ticks(t, period_ns) {
            writeln!(w, "H {} {} {}", s.label(), s.from, s.to)?;
        }
    }
    let mut used: Vec<u64> = notes.iter().map(|n| n.label).collect();
    used.extend([
        OWN,
        STEP,
        RT,
        OWN_AFTER_RT,
        EXT_FOREIGN,
        DLSS_SR,
        DLSS_RR,
        MIST,
    ]);
    used.sort_unstable();
    used.dedup();
    for l in used {
        let name = match l {
            RT => "(vkrt)".to_string(),
            EXT_FOREIGN => "(external: foreign)".to_string(),
            DLSS_SR => "(dlss: sr)".to_string(),
            DLSS_RR => "(dlss: rr)".to_string(),
            MIST => "(mist: smooth)".to_string(),
            l if is_own(l) => own_name(l),
            l => names.get(&l).cloned().unwrap_or_default(),
        };
        writeln!(w, "N {l:x} {name}")?;
    }
    for s in steps {
        let q = s.q.map_or(-1, i32::from);
        write!(w, "S {q} {:x} {} {} {:x}", s.cb, s.start, s.end, s.label)?;
        for n in &notes[s.notes.clone()] {
            write!(w, " {:x}:{}:{}", n.label, n.calls, n.groups)?;
        }
        writeln!(w)?;
    }
    Ok(())
}

/// [`Mode::Steps`] with [`dump_path`]: the stamps inside structure builds
/// ([`rt_stamp`]).
struct RtStamps {
    pool: vk::QueryPool,
    /// Per slot: what ended there, and its counts.
    said: Mutex<Vec<(&'static str, [u32; 4])>>,
}

const RT_STAMPS: u32 = 1 << 16;
static RT_STAMP: OnceLock<Option<RtStamps>> = OnceLock::new();

/// A timestamp on `cb` just after a barrier inside a structure build, for
/// the steps dump: `what` ran since the one before it, `n` counts of it.
/// Nothing unless [`Mode::Steps`] dumps, or once its slots are used up.
pub fn rt_stamp(d: &ash::Device, cb: vk::CommandBuffer, what: &'static str, n: [u32; 4]) {
    if dump_path().is_none() {
        return;
    }
    let Some(s) = RT_STAMP.get_or_init(|| {
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(RT_STAMPS);
        // SAFETY: a valid create info; the pool lives as long as the
        // process (a diagnostic). `hostQueryReset` is enabled (device.rs).
        unsafe {
            let pool = d.create_query_pool(&ci, None).ok()?;
            d.reset_query_pool(pool, 0, RT_STAMPS);
            Some(RtStamps {
                pool,
                said: Mutex::new(Vec::new()),
            })
        }
    }) else {
        return;
    };
    let mut said = s.said.lock().unwrap_or_else(|e| e.into_inner());
    let slot = said.len() as u32;
    if slot < RT_STAMPS {
        said.push((what, n));
        // SAFETY: recording outside a pass; the slot was reset and is used
        // once.
        unsafe { d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, s.pool, slot) };
    }
}

/// A stamp that ran: its ticks, what ended there and its counts.
type RtRan = (u64, &'static str, [u32; 4]);

/// The [`rt_stamp`]s that ran.
fn read_rt(d: &ash::Device) -> Vec<RtRan> {
    let Some(s) = RT_STAMP.get().and_then(Option::as_ref) else {
        return Vec::new();
    };
    let said = s.said.lock().unwrap_or_else(|e| e.into_inner());
    let mut t = vec![[0u64; 2]; said.len()];
    if t.is_empty() {
        return Vec::new();
    }
    // SAFETY: our pool; a slot whose list has not run comes back unavailable
    // (the second word 0).
    let _ = unsafe {
        d.get_query_pool_results(
            s.pool,
            0,
            &mut t,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
        )
    };
    (said.iter().zip(&t))
        .filter(|(_, t)| t[1] != 0)
        .map(|(&(what, n), t)| (t[0], what, n))
        .collect()
}

/// [`read_rt`]'s: `R <ticks> <what> <counts>`.
fn write_rt(w: &mut impl std::io::Write, ran: &[RtRan]) -> std::io::Result<()> {
    for (ticks, what, n) in ran {
        writeln!(w, "R {ticks} {what} {} {} {} {}", n[0], n[1], n[2], n[3])?;
    }
    Ok(())
}

static PERIOD_NS: OnceLock<f64> = OnceLock::new();

#[derive(Default)]
struct Books {
    segs: Vec<Seg>,
    /// [`Mode::Steps`] with [`dump_path`]: the window's steps and notes.
    steps: Vec<Step>,
    step_notes: Vec<Note>,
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
    /// [`Mode::Lists`] and [`Mode::Steps`]: the first program after each
    /// mark (0: none yet).
    first: Vec<u64>,
    /// [`Mode::Steps`]: what ran after each mark.
    notes: Notes,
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
            notes: Notes::default(),
            dropped: 0,
        })
    }

    /// The last mark's call was a direct dispatch of `n` workgroups.
    pub(crate) fn groups(&mut self, n: u64) {
        if mode() == Mode::Steps {
            self.notes.groups(n);
        }
    }

    /// A timestamp into `cb` charged to `label` until the next one.
    pub(crate) fn mark(&mut self, d: &ash::Device, cb: vk::CommandBuffer, label: u64) {
        if !stamped(mode(), label) {
            if mode() == Mode::Steps && !self.labels.is_empty() {
                self.notes.add(self.labels.len() as u32 - 1, label);
            }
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
        if ok && timeline_due(&mut b, d) {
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
                    if mode() != Mode::Calls {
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
                    if dump_path().is_some() {
                        use vk::Handle;
                        for j in first..i {
                            let from = b.step_notes.len();
                            b.step_notes.extend_from_slice(self.notes.of(j as u32));
                            let to = b.step_notes.len();
                            b.steps.push(Step {
                                q: reg.map(|r| r.q),
                                cb: self.cbs[j].as_raw(),
                                start: t[j],
                                end: t[j + 1],
                                label: self.labels[j],
                                notes: from..to,
                            });
                        }
                    }
                }
                first = i + 1;
            }
        }
        if ok {
            for i in 0..n.saturating_sub(1) {
                let mut label = self.labels[i];
                if mode() != Mode::Calls && (label == OWN || label == STEP) && self.first[i] != 0 {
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
        self.notes.0.clear();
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
            EXT_FOREIGN => "(external: foreign)".to_string(),
            DLSS_SR => "(dlss: sr)".to_string(),
            DLSS_RR => "(dlss: rr)".to_string(),
            MIST => "(mist: smooth)".to_string(),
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
    fn vk_cpu_card_time_modes_stamp_their_own_marks() {
        let program = 0x1234;
        for (m, step, call, edge) in [
            (Mode::Off, false, false, false),
            (Mode::Calls, false, true, true),
            (Mode::Lists, false, false, true),
            (Mode::Steps, true, false, true),
        ] {
            assert_eq!(stamped(m, STEP), step, "{m:?}: a barrier");
            assert_eq!(stamped(m, program), call, "{m:?}: a call");
            assert_eq!(
                stamped(m, own_op(crate::sync::CrumbOp::CopyBuffer)),
                call,
                "{m:?}: a copy"
            );
            for l in [
                OWN,
                END,
                RT,
                OWN_AFTER_RT,
                EXT_FOREIGN,
                DLSS_SR,
                DLSS_RR,
                MIST,
            ] {
                assert_eq!(stamped(m, l), edge, "{m:?}: a list's edge {l:x}");
            }
        }
    }

    #[test]
    fn vk_cpu_card_time_external_labels_are_distinct_and_named() {
        let labels = [
            OWN,
            END,
            RT,
            OWN_AFTER_RT,
            PRELUDE_DESC,
            STEP,
            EXT_FOREIGN,
            DLSS_SR,
            DLSS_RR,
            MIST,
        ];
        let mut sorted = labels.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), labels.len());
        for l in [EXT_FOREIGN, DLSS_SR, DLSS_RR, MIST] {
            assert!(!is_own(l), "external label {l:x} must not count as own");
        }
        let mut out = Vec::new();
        write_steps(&mut out, &[], &[], &HashMap::new(), None, 1.0).unwrap();
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains(&format!("N {RT:x} (vkrt)")));
        assert!(out.contains(&format!("N {EXT_FOREIGN:x} (external: foreign)")));
        assert!(out.contains(&format!("N {DLSS_SR:x} (dlss: sr)")));
        assert!(out.contains(&format!("N {DLSS_RR:x} (dlss: rr)")));
        assert!(out.contains(&format!("N {MIST:x} (mist: smooth)")));
    }

    #[test]
    fn vk_cpu_card_time_notes_keep_what_each_step_ran() {
        let mut n = Notes::default();
        // A group count with no call before it goes nowhere.
        n.groups(9);
        n.add(0, 7);
        n.groups(100);
        n.add(0, 7);
        n.groups(20);
        n.add(0, 8);
        n.add(0, 7);
        // Mark 1 ran nothing.
        n.add(2, 7);
        let note = |mark, label, calls, groups| Note {
            mark,
            label,
            calls,
            groups,
        };
        assert_eq!(
            n.of(0),
            [note(0, 7, 2, 120), note(0, 8, 1, 0), note(0, 7, 1, 0)]
        );
        assert_eq!(n.of(1), []);
        assert_eq!(n.of(2), [note(2, 7, 1, 0)]);
        assert_eq!(n.of(3), []);
    }

    #[test]
    fn vk_cpu_card_time_steps_dump_is_a_record_a_line() {
        let notes = [
            Note {
                mark: 0,
                label: 0xab,
                calls: 2,
                groups: 64,
            },
            Note {
                mark: 0,
                label: own_op(crate::sync::CrumbOp::CopyBuffer),
                calls: 1,
                groups: 0,
            },
        ];
        let step = |q, start, end, label, notes| Step {
            q,
            cb: 0x10,
            start,
            end,
            label,
            notes,
        };
        let steps = [step(Some(1), 5, 9, OWN, 0..2), step(None, 9, 9, STEP, 2..2)];
        let names = HashMap::from([(0xab, "a program".to_string())]);
        let mut out = Vec::new();
        write_steps(&mut out, &steps, &notes, &names, None, 1.0).unwrap();
        let out = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "P 1");
        assert!(lines.contains(&"N ab a program"), "{out}");
        let own = own_op(crate::sync::CrumbOp::CopyBuffer);
        assert_eq!(
            lines[lines.len() - 2..],
            [
                format!("S 1 10 5 9 {OWN:x} ab:2:64 {own:x}:1:0").as_str(),
                format!("S -1 10 9 9 {STEP:x}").as_str()
            ]
        );
    }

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
