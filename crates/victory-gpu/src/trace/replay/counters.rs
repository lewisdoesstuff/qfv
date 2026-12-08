//! Values that only grow, across loops: fences and the memory the title's
//! lists wait on (`wait_value`) and write (`write32`/`write64`).
//!
//! A loop runs the window's calls again, so every value one writes or waits
//! for moves up by a step each loop (the fence steps of [`super::Ctx`] did
//! this for queue signals and waits only). Without it loop 1's waits named
//! values loop 0 had passed, or values the lists and the title's CPU writes
//! (the memory deltas) never wrote again: 12-08, queues held 2 s at a value
//! wait, then the device was lost.
//!
//! A counter is a capture address that a list waits on or a fence lives at.
//! Its step is `max - min + 1` over its start value and every value written
//! or waited for in the window, so loop `l + 1`'s values all lie above loop
//! `l`'s. A fence's step is its address's (one step for both).

use std::collections::{BTreeMap, HashMap};

use super::super::format::Dec;
use super::super::methods as m;
use super::{Ctx, Loaded};

/// One counter: its width and its step a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counter {
    pub(crate) wide: bool,
    pub(crate) step: u64,
}

#[derive(Default)]
struct Seen {
    wide: bool,
    lo: u64,
    hi: u64,
    any: bool,
}

impl Seen {
    fn add(&mut self, v: u64) {
        if self.any {
            self.lo = self.lo.min(v);
            self.hi = self.hi.max(v);
        } else {
            (self.lo, self.hi, self.any) = (v, v, true);
        }
    }
}

/// The value ops of a list call: `(capture address, value, wide, offset of
/// the value in the args)`.
pub(crate) fn value_op(method: u16, args: &[u8]) -> Option<(u64, u64, bool, usize)> {
    let mut d = Dec::new(args);
    let at = d.u64().ok()?;
    match method {
        m::L_WRITE32 => Some((at, u64::from(d.u32().ok()?), false, 8)),
        m::L_WRITE64 => Some((at, d.u64().ok()?, true, 8)),
        m::L_WAIT_VALUE | m::L_WAIT_VALUE64 => {
            let _comparison = d.u32().ok()?;
            Some((at, d.u64().ok()?, method == m::L_WAIT_VALUE64, 12))
        }
        _ => None,
    }
}

/// Finds the counters and their steps; widens the fences' steps to their
/// addresses'. `start(at, wide)` reads a counter's value at the window's
/// start (the title memory written at start-up).
pub(crate) fn find(
    l: &Loaded,
    fence_at: &HashMap<u64, u32>,
    fence_start: &HashMap<u32, u64>,
    fence_steps: &mut HashMap<u32, u64>,
    start: impl Fn(u64, bool) -> Option<u64>,
) -> BTreeMap<u64, Counter> {
    let mut seen: BTreeMap<u64, Seen> = BTreeMap::new();
    // Addresses waited on are counters; the writes count only there.
    for c in &l.calls {
        if c.seq > l.end_seq {
            continue;
        }
        if matches!(c.method, m::L_WAIT_VALUE | m::L_WAIT_VALUE64)
            && let Some((at, v, wide, _)) = value_op(c.method, &l.bytes[c.at..c.at + c.len])
        {
            let s = seen.entry(at).or_default();
            s.wide |= wide;
            s.add(v);
        }
    }
    for (&at, id) in fence_at {
        let s = seen.entry(at).or_default();
        s.wide = true;
        if let Some(&v) = fence_start.get(id) {
            s.add(v);
        }
        if let Some(&step) = fence_steps.get(id)
            && let Some(&v) = fence_start.get(id)
        {
            s.add(v + step);
        }
    }
    // The title's CPU writes, at their place in the calls: counters too.
    for c in &l.calls {
        if c.seq > l.end_seq || c.method != m::COUNTER_WRITE {
            continue;
        }
        let mut d = Dec::new(&l.bytes[c.at..c.at + c.len]);
        if let (Ok(at), Ok(v), Ok(w)) = (d.u64(), d.u64(), d.u8()) {
            let s = seen.entry(at).or_default();
            s.wide |= w != 0;
            s.add(v);
        }
    }
    for c in &l.calls {
        if c.seq > l.end_seq || !matches!(c.method, m::L_WRITE32 | m::L_WRITE64) {
            continue;
        }
        if let Some((at, v, _, _)) = value_op(c.method, &l.bytes[c.at..c.at + c.len])
            && let Some(s) = seen.get_mut(&at)
        {
            s.add(v);
        }
    }
    // The title's CPU writes (the memory deltas) to a counter.
    for v in l.deltas.values() {
        for (at, r) in v {
            let b = &l.bytes[r.clone()];
            for (&a, s) in seen.range_mut(*at..*at + b.len() as u64) {
                if let Some(x) = read_in(*at, b, a, s.wide) {
                    s.add(x);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (at, mut s) in seen {
        if let Some(v) = start(at, s.wide)
            && (!s.any || v <= s.hi)
        {
            s.add(v);
        }
        if !s.any {
            continue;
        }
        out.insert(
            at,
            Counter {
                wide: s.wide,
                step: s.hi - s.lo + 1,
            },
        );
    }
    // One step for a fence and its address.
    for (&at, id) in fence_at {
        if let Some(c) = out.get_mut(&at) {
            let f = fence_steps.entry(*id).or_insert(0);
            let step = c.step.max(*f);
            (c.step, *f) = (step, step);
        }
    }
    out
}

/// The value at `a` in a delta `(at, bytes)`, when the delta holds all of it.
pub(crate) fn read_in(at: u64, bytes: &[u8], a: u64, wide: bool) -> Option<u64> {
    let w = if wide { 8 } else { 4 };
    if a < at || a + w > at + bytes.len() as u64 {
        return None;
    }
    let o = (a - at) as usize;
    Some(if wide {
        u64::from_le_bytes(bytes[o..o + 8].try_into().ok()?)
    } else {
        u64::from(u32::from_le_bytes(bytes[o..o + 4].try_into().ok()?))
    })
}

/// A value op's args with the value moved up `loop_` steps (none when the
/// address is no counter or this is loop 0).
pub(crate) fn shifted_args(cx: &Ctx, method: u16, args: &[u8], loop_: u64) -> Option<Vec<u8>> {
    if loop_ == 0 {
        return None;
    }
    let (at, v, wide, o) = value_op(method, args)?;
    let c = cx.counter(at)?;
    let nv = v.wrapping_add(loop_ * c.step);
    let mut b = args.to_vec();
    if method == m::L_WRITE32 {
        b[o..o + 4].copy_from_slice(&(nv as u32).to_le_bytes());
    } else {
        // `wait_value`'s reference is a u64 in the args either way.
        let _ = wide;
        b[o..o + 8].copy_from_slice(&nv.to_le_bytes());
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::format::Enc;

    fn call(method: u16, args: &[u8], bytes: &mut Vec<u8>, seq: u64) -> super::super::Call {
        let c = super::super::Call {
            seq,
            tid: 0,
            method,
            this: 0,
            flags: 0,
            at: bytes.len(),
            len: args.len(),
        };
        bytes.extend_from_slice(args);
        c
    }

    /// A counter waited on, written by a list and by the title's CPU: its
    /// step covers every value, and a fence at an address shares its step.
    #[test]
    fn steps_cover_lists_deltas_and_fences() {
        let mut bytes = Vec::new();
        let mut calls = Vec::new();
        let mut e = Enc::new();
        e.u64(0x1000).u32(7).u64(10);
        calls.push(call(m::L_WAIT_VALUE64, &e.0, &mut bytes, 1));
        let mut e = Enc::new();
        e.u64(0x1000).u64(12).u32(0).u32(0);
        calls.push(call(m::L_WRITE64, &e.0, &mut bytes, 2));
        // A write to memory nobody waits on is no counter.
        let mut e = Enc::new();
        e.u64(0x3000).u32(5).u32(0).u32(0);
        calls.push(call(m::L_WRITE32, &e.0, &mut bytes, 3));
        let delta_at = bytes.len();
        let mut page = vec![0u8; 16];
        page[8..16].copy_from_slice(&14u64.to_le_bytes());
        bytes.extend_from_slice(&page);
        let mut deltas = std::collections::BTreeMap::new();
        deltas.insert(1, vec![(0xff8u64, delta_at..delta_at + 16)]);
        let l = Loaded {
            calls,
            bytes,
            deltas,
            desc_deltas: Default::default(),
            frames: Default::default(),
            end_seq: u64::MAX,
            counter_calls: false,
            desc_sync: false,
            restart: Vec::new(),
            pages: Vec::new(),
            views: Vec::new(),
        };
        let fence_at = HashMap::from([(0x2000u64, 5u32)]);
        let fence_start = HashMap::from([(5u32, 100u64)]);
        let mut steps = HashMap::from([(5u32, 3u64)]);
        let got = find(&l, &fence_at, &fence_start, &mut steps, |a, _| {
            (a == 0x1000).then_some(9)
        });
        assert_eq!(
            got.get(&0x1000),
            Some(&Counter {
                wide: true,
                step: 14 - 9 + 1
            })
        );
        assert_eq!(got.get(&0x2000).map(|c| c.step), Some(4), "100..=103");
        assert_eq!(steps[&5], 4, "the fence takes its address's step");
        assert!(!got.contains_key(&0x3000));
    }

    #[test]
    fn value_ops_read_their_value() {
        let mut e = Enc::new();
        e.u64(0x10).u32(3).u64(0x55);
        assert_eq!(
            value_op(m::L_WAIT_VALUE, &e.0),
            Some((0x10, 0x55, false, 12))
        );
        let mut e = Enc::new();
        e.u64(0x10).u32(0x66).u32(0).u32(0);
        assert_eq!(value_op(m::L_WRITE32, &e.0), Some((0x10, 0x66, false, 8)));
        assert_eq!(read_in(0x0, &[1, 0, 0, 0, 2, 0, 0, 0], 4, false), Some(2));
        assert_eq!(read_in(0x0, &[1, 0, 0, 0], 2, false), None);
    }
}
