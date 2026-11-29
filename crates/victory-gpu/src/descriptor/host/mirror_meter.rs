//! Diagnostics: what `super::super::sync_heaps` mirrors, by kind, how long
//! each kind takes, and how often a record is one seen before. The
//! structural review of 11-27 (proposal 2a) would keep each view's host
//! descriptor in a heap the processor alone sees and copy it from there in
//! place of `Create*View`; the profile of run 437 put the made views
//! (`make`) at 0.4 % of the pass and the slot's bookkeeping (`note_buffer`,
//! `keep`, slot locks) at most of it. This line says which kinds the some
//! 11,000 mirrored records a frame are, what each costs whole, how many
//! end in a made host slot, and whether the record is one the slot held
//! among its last four (the title writing the same few views into a slot
//! in turn), one some slot held within the last two frames, or new.

use std::collections::HashMap;
use std::sync::Mutex;

use super::super::{VIEW_TAG, View, view_at};

/// Kinds, in the line's order.
const KINDS: [&str; 10] = [
    "not ours",
    "constant",
    "shader buffer",
    "shader texture",
    "unordered buffer",
    "unordered texture",
    "sampler",
    "placed buffer",
    "placed texture",
    "placed unordered",
];

#[derive(Default)]
struct Meter {
    /// Per kind: records, nanoseconds of `HostHeap::mirror`, made.
    kinds: [(u64, u64, u64); KINDS.len()],
    /// Records the slot held among its last four; held by some slot within
    /// the last two frames; new.
    repeat: [u64; 3],
    /// Per slot: its last four keys.
    slots: HashMap<u32, [u64; 4]>,
    /// Per record (a fold of its 32 bytes): its kind and the frame it was
    /// last mirrored in.
    keys: HashMap<u64, (usize, u64)>,
}

static METER: Mutex<Option<Meter>> = Mutex::new(None);

/// Whether the meter runs (`VICTORY_MIRROR_METER=1`; off by default: in
/// run 536 it was some 5 ms a frame of the heap sync itself, on both sides
/// of every pair).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_METER").is_some_and(|v| v == "1"))
}

/// What [`kind`] says of a record: its kind, the key a host slot made
/// from it keeps (0: not a view of ours), and a fold of its 32 bytes (never
/// 0; records named whole, constant and placed views, differ past the key).
pub(super) type Kind = (usize, u64, u64);

/// The kind of the record at `handle`.
pub(super) fn kind(handle: u64) -> Kind {
    // SAFETY: the handle is a descriptor slot in title memory (the caller
    // read the page it is on just now; `HostHeap::mirror` reads it in place
    // too).
    let words = unsafe { (handle as *const [u32; 8]).read_unaligned() };
    let record = words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| {
        (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3)
    }) | 1;
    let [tag, i, generation, ..] = words;
    if tag != VIEW_TAG {
        return (0, 0, record);
    }
    let key = u64::from(generation) << 32 | u64::from(i);
    let kind = match view_at(i, generation) {
        None => 0,
        Some(View::Constant(..)) => 1,
        Some(View::Shader(r, _)) => {
            if crate::resource::buffer_bytes(r as crate::object::This).is_some() {
                2
            } else {
                3
            }
        }
        Some(View::Unordered(r, ..)) => {
            if crate::resource::buffer_bytes(r as crate::object::This).is_some() {
                4
            } else {
                5
            }
        }
        Some(View::Sampler(_) | View::ConsoleSampler(_)) => 6,
        Some(View::Placed(_, resource, _)) if resource[0] == 1 => 7,
        Some(View::Placed(false, ..)) => 8,
        Some(View::Placed(true, ..)) => 9,
    };
    (kind, key, record)
}

/// Counts one mirrored record: slot `index`, its `kind` and `key`, the
/// nanoseconds `HostHeap::mirror` took, and whether the slot was made from
/// it (`made`).
pub(super) fn add(index: u32, (kind, key, record): Kind, nanos: u64, made: bool) {
    let frame = crate::frame::current();
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let m = meter.get_or_insert_with(Meter::default);
    let k = &mut m.kinds[kind];
    k.0 += 1;
    k.1 += nanos;
    k.2 += u64::from(made);
    if key != 0 {
        let last = m.slots.entry(index).or_insert([0; 4]);
        let class = if last.contains(&record) {
            0
        } else if m
            .keys
            .get(&record)
            .is_some_and(|&(_, seen)| frame.saturating_sub(seen) <= 2)
        {
            1
        } else {
            2
        };
        m.repeat[class] += 1;
        last.rotate_right(1);
        last[0] = record;
        m.keys.insert(record, (kind, frame));
    }
}

/// The line, per frame over `frames`. Keys not seen for 120 frames are let
/// go of.
pub(crate) fn line(frames: f64) {
    let frame = crate::frame::current();
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.as_mut() else {
        return;
    };
    let all: u64 = m.kinds.iter().map(|k| k.0).sum();
    if all == 0 || frames <= 0.0 {
        return;
    }
    let nanos: u64 = m.kinds.iter().map(|k| k.1).sum();
    let kinds: Vec<String> = KINDS
        .iter()
        .zip(&m.kinds)
        .filter(|(_, k)| k.0 > 0)
        .map(|(name, &(n, ns, made))| {
            format!(
                "{name} {:.0} ({:.2} us each, {:.0}% made)",
                n as f64 / frames,
                ns as f64 / 1000.0 / n as f64,
                100.0 * made as f64 / n as f64
            )
        })
        .collect();
    let r = m.repeat;
    m.keys
        .retain(|_, (_, seen)| frame.saturating_sub(*seen) <= 120);
    let mut distinct = [0u64; KINDS.len()];
    for &(kind, _) in m.keys.values() {
        distinct[kind] += 1;
    }
    let distinct: Vec<String> = KINDS
        .iter()
        .zip(distinct)
        .filter(|(_, n)| *n > 0)
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    let entries = {
        let views = super::super::VIEWS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        (views.list.len(), views.free.len())
    };
    let keyed = (r[0] + r[1] + r[2]).max(1) as f64;
    tracing::info!(
        "heap sync mirrors per frame (diagnostics): {:.0} records, {:.2} ms in HostHeap::mirror; by kind: {}; of the views, \
         {:.0}% one the slot held among its last four, {:.0}% one some slot held within two frames, {:.0}% new;          distinct records mirrored in the last 120 frames by kind: {}; view table: {} entries, {} free",
        all as f64 / frames,
        nanos as f64 / 1e6 / frames,
        kinds.join(", "),
        100.0 * r[0] as f64 / keyed,
        100.0 * r[1] as f64 / keyed,
        100.0 * r[2] as f64 / keyed,
        distinct.join(", "),
        entries.0,
        entries.1
    );
    m.kinds = Default::default();
    m.repeat = [0; 3];
    if m.slots.len() > 400_000 {
        m.slots.clear();
    }
}

/// Since the last line, of the tables `State::tables` filled (2b-2's
/// question): tables, of them with a constant view, of them whose title
/// slots have no host counterparts (no entries possible); entries that are
/// constant views, texture views, other views, nothing.
static TABLES: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// One table being filled.
pub(crate) struct TableMeter {
    constant: bool,
    placed: bool,
}

impl TableMeter {
    pub(crate) fn new(title_slots: bool) -> TableMeter {
        TableMeter {
            constant: false,
            placed: title_slots,
        }
    }

    /// One of its entries.
    pub(crate) fn entry(&mut self, view: Option<&View>) {
        let at = match view {
            Some(View::Constant(..)) => {
                self.constant = true;
                3
            }
            Some(v) if super::is_texture_view(v) => 4,
            Some(_) => 5,
            None => 6,
        };
        TABLES[at].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for TableMeter {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        TABLES[0].fetch_add(1, Relaxed);
        TABLES[1].fetch_add(u64::from(self.constant), Relaxed);
        TABLES[2].fetch_add(u64::from(!self.placed), Relaxed);
    }
}

/// The tables' line, per frame over `frames`.
pub(crate) fn table_line(frames: f64) {
    let t = [0, 1, 2, 3, 4, 5, 6].map(|i| TABLES[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if t[0] == 0 || frames <= 0.0 {
        return;
    }
    let f = |n: u64| n as f64 / frames;
    tracing::info!(
        "tables filled per frame (diagnostics; 2b-2): {:.0} tables, {:.0} with a constant view, {:.0} whose title slots have no host counterparts; entries: {:.0} constant views, {:.0} texture views, {:.0} other views, {:.0} nothing",
        f(t[0]),
        f(t[1]),
        f(t[2]),
        f(t[3]),
        f(t[4]),
        f(t[5]),
        f(t[6])
    );
}
