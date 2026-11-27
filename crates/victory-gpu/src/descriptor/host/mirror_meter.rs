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
    /// Per key: the frame it was last mirrored in.
    keys: HashMap<u64, u64>,
}

static METER: Mutex<Option<Meter>> = Mutex::new(None);

/// The kind of the record at `handle` and its key (0: not a view of ours).
pub(super) fn kind(handle: u64) -> (usize, u64) {
    // SAFETY: the handle is a descriptor slot in title memory (the caller
    // read the page it is on just now).
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return (0, 0);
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
    (kind, key)
}

/// Counts one mirrored record: slot `index`, its `kind` and `key`, the
/// nanoseconds `HostHeap::mirror` took, and whether the slot was made from
/// it (`made`).
pub(super) fn add(index: u32, (kind, key): (usize, u64), nanos: u64, made: bool) {
    let frame = crate::frame::current();
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let m = meter.get_or_insert_with(Meter::default);
    let k = &mut m.kinds[kind];
    k.0 += 1;
    k.1 += nanos;
    k.2 += u64::from(made);
    if key != 0 {
        let last = m.slots.entry(index).or_insert([0; 4]);
        let class = if last.contains(&key) {
            0
        } else if m
            .keys
            .get(&key)
            .is_some_and(|&seen| frame.saturating_sub(seen) <= 2)
        {
            1
        } else {
            2
        };
        m.repeat[class] += 1;
        last.rotate_right(1);
        last[0] = key;
        m.keys.insert(key, frame);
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
    let keyed = (r[0] + r[1] + r[2]).max(1) as f64;
    tracing::info!(
        "heap sync mirrors per frame (diagnostics): {:.0} records, {:.2} ms in HostHeap::mirror; by kind: {}; of the views, \
         {:.0}% one the slot held among its last four, {:.0}% one some slot held within two frames, {:.0}% new",
        all as f64 / frames,
        nanos as f64 / 1e6 / frames,
        kinds.join(", "),
        100.0 * r[0] as f64 / keyed,
        100.0 * r[1] as f64 / keyed,
        100.0 * r[2] as f64 / keyed
    );
    m.kinds = Default::default();
    m.repeat = [0; 3];
    m.keys.retain(|_, seen| frame.saturating_sub(*seen) <= 120);
    if m.slots.len() > 400_000 {
        m.slots.clear();
    }
}
