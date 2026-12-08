//! Descriptor heaps as views, not bytes. A view record in a heap names an
//! entry of a process-global table by index and generation
//! (`descriptor::record`); a render target record holds a resource's
//! address. Neither means anything in another process, so the capture
//! reads each slot back into what it names (a view, with its resources as
//! object ids) and the replay writes it again through `descriptor::record`,
//! which makes the replay's own entry. Slots holding anything else (a
//! constant buffer view, whole in its words; the title's own bytes) are
//! kept as bytes.
//!
//! **Payload** (`Kind::Desc`, and `Kind::DescDelta` after a frame number):
//! `heap start u64, slot bytes u32`, then slots: `index var, tag u8, data`,
//! tags [`ZERO`], [`VIEW`], [`TARGET`], [`RAW`].

use std::sync::{Mutex, MutexGuard};

use victory_decode::view::View;

use super::capture::{id_of, send_record};
use super::format::{Dec, Enc, Kind, Short};
use crate::object::This;

const ZERO: u8 = 0;
const VIEW: u8 = 1;
const TARGET: u8 = 2;
const RAW: u8 = 3;
/// Slots per record.
const PER_RECORD: usize = 1 << 15;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap the capture keeps: where it is, its slot size, and its bytes as
/// last written to the trace.
struct Heap {
    start: u64,
    len: usize,
    slot: usize,
    shadow: Vec<u8>,
}

static HEAPS: Mutex<Vec<Heap>> = Mutex::new(Vec::new());
static VIEWED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The descriptor heaps live at the window's start: `(start, len, kind)`.
pub(crate) fn set_heaps(heaps: Vec<(u64, u64, u32)>) {
    let mut h = lock(&HEAPS);
    h.clear();
    for (start, len, kind) in heaps {
        let slot = crate::descriptor::increment_of(kind).unwrap_or(32) as usize;
        if start == 0 || len == 0 {
            continue;
        }
        h.push(Heap {
            start,
            len: len as usize,
            slot,
            shadow: Vec::new(),
        });
    }
}

/// The heaps' ranges (title memory left out of `content`).
pub(crate) fn heap_ranges() -> Vec<(u64, u64)> {
    lock(&HEAPS)
        .iter()
        .map(|h| (h.start, h.len as u64))
        .collect()
}

/// The buffers the live descriptors view (for `content`).
pub(crate) fn viewed_buffers() -> Vec<(u64, u64)> {
    std::mem::take(&mut *lock(&VIEWED))
}

/// Reads a heap's bytes without faulting (unreadable slots read as zero).
fn read_heap(start: u64, len: usize) -> Vec<u8> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut out = vec![0u8; len];
    const STEP: usize = 4096;
    let mut at = 0;
    while at < len {
        let n = (len - at).min(STEP);
        let mut got = 0usize;
        // SAFETY: our own process; only readable bytes are copied.
        unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                (start as usize + at) as *const _,
                out.as_mut_ptr().add(at).cast(),
                n,
                &mut got,
            )
        };
        at += n;
    }
    out
}

/// Writes one slot's meaning.
fn enc_slot(e: &mut Enc, bytes: &[u8], viewed: &mut Vec<(u64, u64)>) {
    if bytes.iter().all(|&b| b == 0) {
        e.u8(ZERO);
        return;
    }
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4"));
    let tag = word(0);
    if tag == crate::descriptor::VIEW_TAG
        && let Some(view) = crate::descriptor::view_of_words([tag, word(1), word(2)])
        && !crate::descriptor::is_constant_words(word(2))
    {
        e.u8(VIEW);
        enc_view(e, &view, viewed);
        return;
    }
    if (tag == crate::descriptor::RTV_TAG || tag == crate::descriptor::DSV_TAG) && bytes.len() >= 40
    {
        let resource = u64::from_le_bytes(bytes[8..16].try_into().expect("8"));
        e.u8(TARGET)
            .u32(tag)
            .u32(word(1))
            .u32(id_of(resource as This))
            .raw(&bytes[16..40]);
        return;
    }
    e.u8(RAW).raw(bytes);
}

fn enc_words<const N: usize>(e: &mut Enc, w: &[u32; N]) {
    for &x in w {
        e.u32(x);
    }
}

fn enc_view(e: &mut Enc, v: &View, viewed: &mut Vec<(u64, u64)>) {
    match v {
        View::Constant(a, size) => {
            e.u8(0).u64(*a).u32(*size);
            viewed.push((*a, u64::from(*size)));
        }
        View::Shader(r, d) => {
            e.u8(1).u32(id_of(*r as This));
            enc_opt(e, d);
            buffer_of(*r, viewed);
        }
        View::Unordered(r, c, d) => {
            e.u8(2).u32(id_of(*r as This)).u32(id_of(*c as This));
            enc_opt(e, d);
            buffer_of(*r, viewed);
        }
        View::Sampler(w) => {
            e.u8(3);
            enc_words(e, w);
        }
        View::ConsoleSampler(w) => {
            e.u8(4);
            enc_words(e, w);
        }
        View::Placed(u, r, d) => {
            e.u8(5).u8(u8::from(*u));
            enc_words(e, r);
            enc_words(e, d);
            // A buffer (dimension 1): its address in view words 10-11, its
            // bytes the resource's width (words 4-5).
            if r[0] == 1 {
                let at = u64::from(d[10]) | u64::from(d[11]) << 32;
                let len = u64::from(r[4]) | u64::from(r[5]) << 32;
                viewed.push((at, len));
            }
        }
    }
}

fn enc_opt(e: &mut Enc, d: &Option<[u32; 10]>) {
    match d {
        None => {
            e.u8(0);
        }
        Some(w) => {
            e.u8(1);
            enc_words(e, w);
        }
    }
}

fn buffer_of(r: usize, viewed: &mut Vec<(u64, u64)>) {
    if let Some((at, len)) = crate::resource::buffer_bytes(r as This) {
        viewed.push((at as u64, len));
    }
}

fn words<const N: usize>(d: &mut Dec<'_>) -> Result<[u32; N], Short> {
    let mut w = [0u32; N];
    for x in &mut w {
        *x = d.u32()?;
    }
    Ok(w)
}

fn dec_view(d: &mut Dec<'_>, rx: &dyn super::args::Rx) -> Result<View, Short> {
    Ok(match d.u8()? {
        0 => View::Constant(d.u64()?, d.u32()?),
        1 => {
            let r = rx.obj(d.u32()?) as usize;
            View::Shader(r, dec_opt(d)?)
        }
        2 => {
            let r = rx.obj(d.u32()?) as usize;
            let c = rx.obj(d.u32()?) as usize;
            View::Unordered(r, c, dec_opt(d)?)
        }
        3 => View::Sampler(words(d)?),
        4 => View::ConsoleSampler(words(d)?),
        5 => {
            let u = d.u8()? != 0;
            View::Placed(u, words(d)?, words(d)?)
        }
        _ => return Err(Short),
    })
}

fn dec_opt(d: &mut Dec<'_>) -> Result<Option<[u32; 10]>, Short> {
    Ok(match d.u8()? {
        0 => None,
        _ => Some(words(d)?),
    })
}

/// Writes the slots of `bytes` whose index `keep` accepts, in records of at
/// most [`PER_RECORD`] slots.
fn send_slots(
    kind: Kind,
    frame: Option<u32>,
    start: u64,
    slot: usize,
    bytes: &[u8],
    keep: impl Fn(usize) -> bool,
    viewed: &mut Vec<(u64, u64)>,
) -> usize {
    let mut sent = 0;
    let n = bytes.len() / slot;
    let head = |e: &mut Enc| {
        if let Some(k) = frame {
            e.u32(k);
        }
        e.u64(start).u32(slot as u32);
    };
    let mut e = Enc::new();
    head(&mut e);
    let mut in_rec = 0;
    for i in 0..n {
        if !keep(i) {
            continue;
        }
        e.var(i as u64);
        enc_slot(&mut e, &bytes[i * slot..(i + 1) * slot], viewed);
        in_rec += 1;
        sent += 1;
        if in_rec == PER_RECORD {
            send_record(kind, &e.0);
            e = Enc::new();
            head(&mut e);
            in_rec = 0;
        }
    }
    if in_rec > 0 {
        send_record(kind, &e.0);
    }
    sent
}

/// The heaps at the window's start (every slot that isn't zero).
pub(crate) fn snapshot() {
    let mut heaps = lock(&HEAPS);
    let mut viewed = Vec::new();
    let mut slots = 0;
    for h in heaps.iter_mut() {
        h.shadow = read_heap(h.start, h.len);
        let bytes = &h.shadow;
        let slot = h.slot;
        slots += send_slots(
            Kind::Desc,
            None,
            h.start,
            slot,
            bytes,
            |i| bytes[i * slot..(i + 1) * slot].iter().any(|&b| b != 0),
            &mut viewed,
        );
    }
    tracing::info!(
        heaps = heaps.len(),
        slots,
        viewed_buffers = viewed.len(),
        "trace: descriptor heaps written as views"
    );
    *lock(&VIEWED) = viewed;
}

/// A present of the window ends frame `k`: the slots that changed.
/// The slots changed since the last look, as `Kind::DescDelta` records
/// of sync `k` (an ExecuteCommandLists of the window): how many.
pub(crate) fn frame_end(k: u32) -> usize {
    let mut heaps = lock(&HEAPS);
    let mut viewed = Vec::new();
    let mut slots = 0;
    for h in heaps.iter_mut() {
        let now = read_heap(h.start, h.shadow.len());
        let slot = h.slot;
        let old = &h.shadow;
        slots += send_slots(
            Kind::DescDelta,
            Some(k),
            h.start,
            slot,
            &now,
            |i| now[i * slot..(i + 1) * slot] != old[i * slot..(i + 1) * slot],
            &mut viewed,
        );
        h.shadow = now;
    }
    // Buffers new descriptors view join the memory noted.
    for (s, l) in viewed {
        super::content::note_why(s, l, super::content::Why::Descriptor);
    }
    tracing::debug!(sync = k, slots, "trace: descriptor slots changed");
    slots
}

// ---- the replay -----------------------------------------------------------------

/// Applies a `Kind::Desc` payload (or a `Kind::DescDelta`'s after its frame
/// number): each slot written as the capture read it.
pub(crate) fn apply(d: &mut Dec<'_>, cx: &super::replay::Ctx) -> Result<usize, Short> {
    let start = cx.addr_of_heap(d.u64()?);
    let slot = d.u32()? as u64;
    let mut n = 0;
    let t_all = std::time::Instant::now();
    // What each kind of slot costs: [count, ns] per view kind (0-5), then
    // zero (6), target (7) and raw (8).
    let mut cost = [[0u64; 2]; 9];
    while d.left() > 0 {
        let i = d.var()?;
        let at = start + i * slot;
        super::replay::save_first(at, slot as usize, slot as usize);
        let t = std::time::Instant::now();
        let tag = d.u8()?;
        let mut k = 6;
        match tag {
            ZERO => write(at, &vec![0u8; slot as usize]),
            VIEW => {
                let view = dec_view(d, cx)?;
                k = match &view {
                    View::Constant(..) => 0,
                    View::Shader(..) => 1,
                    View::Unordered(..) => 2,
                    View::Sampler(_) => 3,
                    View::ConsoleSampler(_) => 4,
                    View::Placed(..) => 5,
                };
                crate::descriptor::record_for_trace(at, view);
            }
            TARGET => {
                let (tag, described, id) = (d.u32()?, d.u32()?, d.u32()?);
                let rest = d.take(24)?;
                let mut b = [0u8; 40];
                b[..4].copy_from_slice(&tag.to_le_bytes());
                b[4..8].copy_from_slice(&described.to_le_bytes());
                b[8..16].copy_from_slice(&(super::args::Rx::obj(cx, id) as u64).to_le_bytes());
                b[16..].copy_from_slice(rest);
                write(at, &b);
                k = 7;
            }
            RAW => {
                write(at, d.take(slot as usize)?);
                k = 8;
            }
            _ => return Err(Short),
        }
        cost[k][0] += 1;
        cost[k][1] += t.elapsed().as_nanos() as u64;
        n += 1;
    }
    if t_all.elapsed().as_millis() >= 200 {
        let us = |k: usize| cost[k][1] / cost[k][0].max(1) / 1000;
        tracing::info!(
            slots = n,
            ms = t_all.elapsed().as_millis() as u64,
            constant = %format_args!("{}x{}us", cost[0][0], us(0)),
            shader = %format_args!("{}x{}us", cost[1][0], us(1)),
            unordered = %format_args!("{}x{}us", cost[2][0], us(2)),
            sampler = %format_args!("{}x{}us", cost[3][0] + cost[4][0], (cost[3][1] + cost[4][1]) / (cost[3][0] + cost[4][0]).max(1) / 1000),
            placed = %format_args!("{}x{}us", cost[5][0], us(5)),
            target = %format_args!("{}x{}us", cost[7][0], us(7)),
            raw = %format_args!("{}x{}us", cost[8][0], us(8)),
            "replay: descriptor slots written (per kind: count x mean)"
        );
    }
    Ok(n)
}

fn write(at: u64, b: &[u8]) {
    super::replay::write_memory(at, b);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ids;
    impl super::super::args::Rx for Ids {
        fn obj(&self, id: u32) -> This {
            id as usize as This
        }
        fn addr(&self, at: u64) -> u64 {
            at
        }
    }

    /// Views with no resource read back as themselves (a resource's is its
    /// id, which needs the capture's table).
    #[test]
    fn views_round_trip() {
        let views = [
            View::Constant(0x1234_5000, 256),
            View::Shader(0, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
            View::Unordered(0, 0, None),
            View::Sampler([7; 13]),
            View::ConsoleSampler([9; 27]),
            // A texture (dimension 3): no buffer noted.
            View::Placed(true, [3; 14], [2; 16]),
        ];
        let mut e = Enc::new();
        let mut viewed = Vec::new();
        for v in &views {
            enc_view(&mut e, v, &mut viewed);
        }
        let mut d = Dec::new(&e.0);
        for v in &views {
            assert_eq!(&dec_view(&mut d, &Ids).unwrap(), v);
        }
        assert_eq!(d.left(), 0);
        assert_eq!(
            viewed,
            vec![(0x1234_5000, 256)],
            "a constant view's buffer is noted"
        );
    }

    /// A slot that is all zero, or holds bytes that are no record, is kept
    /// as such.
    #[test]
    fn non_records_are_zero_or_bytes() {
        let mut e = Enc::new();
        let mut viewed = Vec::new();
        enc_slot(&mut e, &[0u8; 32], &mut viewed);
        let mut junk = [0u8; 32];
        junk[0] = 0x55;
        enc_slot(&mut e, &junk, &mut viewed);
        let mut d = Dec::new(&e.0);
        assert_eq!(d.u8().unwrap(), ZERO);
        assert_eq!(d.u8().unwrap(), RAW);
        assert_eq!(d.take(32).unwrap(), &junk);
    }
}
