//! `VICTORY_VK_GPU_DESC_VERIFY`: what the CPU would have written, compared with
//! what the card wrote.

use super::*;

// ---- VERIFY: the shadow oracle ----------------------------------------------------

/// What a card slot should hold: binding 0, the strides entry and (V3, with
/// the texel array) binding 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Want {
    pub(super) b0: [u8; 16],
    pub(super) st: (u32, u64),
    /// `None`: not checked (no texel array).
    pub(super) b1: Option<[u8; 16]>,
    /// V4: binding 2 (its first stride bytes; `None`: not checked) and, for
    /// a texture view, its image table entry and version (an expectation of
    /// an older version is no longer the slot's: re-pointed since).
    pub(super) b2: Option<[u8; 16]>,
    pub(super) img: Option<(u32, u32, u32)>,
}

/// A card slot's expected outcome: (batch serial, slot, words, outcome).
type Expect = (u64, u32, [u32; 3], Want);

static EXPECT: Mutex<Vec<Expect>> = Mutex::new(Vec::new());
pub(super) static BAD: Mutex<Vec<(u32, [u32; 3], Want, Want)>> = Mutex::new(Vec::new());

/// Per slot, the last batch serial a staging named it in (any lane: given
/// to the card, translated, masked, taken back). A later batch's prelude
/// may have run before an earlier expectation is checked (its batch is not
/// done, but the card wrote the slot): such an expectation is no longer the
/// slot's.
fn touched() -> &'static [AtomicU64] {
    static T: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    T.get_or_init(|| {
        (0..TITLE_SLOTS as usize)
            .map(|_| AtomicU64::new(0))
            .collect()
    })
}

/// The CPU path's outcome for a record the card makes (`write_view`'s
/// resolve and packing, H19's 16-byte rows for a constant buffer view when
/// `vec4`, V3's typed views and nulls): `None` when the card's outcome
/// depends on the slot's earlier state (a record that is not ours) or is
/// not the card's.
fn expected(
    b: &Backend,
    s: &victory_vk::addr::AddrTable,
    vec4: bool,
    words: [u32; 3],
) -> Option<Want> {
    if words[0] != crate::descriptor::VIEW_TAG {
        return None;
    }
    let null = b.heap.null_slot_bytes(NullKind::Storage);
    // Binding 1 after any record but a typed view: the texel null.
    let tnull = b.heap.has_texel_array().then(|| b.heap.texel_null_bytes());
    let (va, len, stride, cbv, texel) = match words[2] >> 30 {
        1 => {
            let (a, size) = crate::descriptor::constant_addr_size(words)?;
            (a, u64::from(size), 0, true, None)
        }
        2 => {
            let (a, len, stride, _) = crate::descriptor::placed_storage_inline(words)?;
            (a, len, stride, false, None)
        }
        0 => match gpu::gx_of(words) {
            Some(gx) => {
                let cbv = gx.raw & 0x07 == code(NullKind::Uniform);
                (
                    gx.address,
                    u64::from(gx.len),
                    if cbv { 0 } else { gx.stride },
                    cbv,
                    None,
                )
            }
            None => {
                let view = crate::descriptor::view_of_words(words)?;
                let buffer_base = |r: usize| {
                    crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64)
                };
                let nul = |kind: NullKind, st: (u32, u64)| Want {
                    b0: b.heap.null_slot_bytes(kind),
                    st,
                    b1: tnull,
                    b2: None,
                    img: None,
                };
                match plan(&view, buffer_base) {
                    Plan::Null(
                        k @ (NullKind::Storage | NullKind::UniformTexel | NullKind::StorageTexel),
                    ) => return Some(nul(k, (0, 0))),
                    // V4 part 1 (binding 2 depends on what the slot held).
                    Plan::Null(k @ (NullKind::SampledImage | NullKind::StorageImage))
                        if null_img_on() =>
                    {
                        return Some(nul(k, (0, 0)));
                    }
                    // V4: a texture view the card makes: its image table
                    // entry's descriptor in binding 0 and binding 2 (the
                    // entry made by the CPU path's own view lookup).
                    Plan::Texture { .. } => {
                        let (bytes, ver) = img::entry_now(words[1], words[2])?;
                        return Some(Want {
                            b0: bytes,
                            st: (0, 0),
                            b1: tnull,
                            b2: Some(bytes),
                            img: Some((words[1], words[2], ver)),
                        });
                    }
                    Plan::Cbv { size: 0, .. } => return Some(nul(NullKind::Uniform, (0, 0))),
                    Plan::Buffer {
                        address,
                        len,
                        shape,
                        writable,
                        stride,
                    } => {
                        let both = b.heap.has_texel_array() && matches!(shape, Shape::Texel(_));
                        let kind = if both {
                            NullKind::Storage
                        } else {
                            buffer_kind(shape, writable)
                        };
                        if len == 0 {
                            return Some(nul(kind, (stride, address)));
                        }
                        match shape {
                            Shape::Texel(format) if both => {
                                (address, len, stride, false, Some((format, writable)))
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
        },
        // V5: a texture view of placed memory: its entry's descriptor.
        3 => {
            let (i, generation) = img::placed::entry_of(words)?;
            let (bytes, ver) = img::entry_now(i, generation)?;
            return Some(Want {
                b0: bytes,
                st: (0, 0),
                b1: tnull,
                b2: Some(bytes),
                img: Some((i, generation, ver)),
            });
        }
        _ => return None,
    };
    let (b0, b1) = if len == 0 {
        (null, tnull)
    } else {
        match s.resolve(va, len) {
            Ok(r) => {
                let b0 = match u32::try_from(len) {
                    Ok(l) if cbv => {
                        if victory_vk::desc::cbv_vec4::align_probe() {
                            victory_vk::desc::cbv_vec4::probe_note(r.address, u64::from(l));
                        }
                        let (a, l) = xl::cbv_rows(vec4, r.address, l);
                        b.heap.pack_storage(a, u64::from(l))
                    }
                    _ => b.heap.pack_storage(r.address, len),
                }
                .unwrap_or(null);
                let b1 = match texel {
                    Some((format, writable)) => b
                        .heap
                        .texel_desc_bytes(&b.dev, r.address, len, format, writable),
                    None => tnull,
                };
                (b0, b1)
            }
            Err(victory_vk::addr::Miss::Unbound(..)) => return None,
            Err(_) => (null, tnull),
        }
    };
    Some(Want {
        b0,
        st: if cbv { (0, 0) } else { (stride, va) },
        b1,
        b2: None,
        img: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_note(
    b: &Backend,
    xg: &XlatGpu,
    x: &XCore,
    s: &victory_vk::addr::AddrTable,
    serial: u64,
    first: u32,
    n: u32,
    rec: &dyn Fn(u32) -> Option<[u8; 32]>,
) {
    let touch = touched();
    let mut out = Vec::new();
    for k in 0..n {
        let slot = first + k;
        if let Some(c) = touch.get(slot as usize) {
            c.fetch_max(serial, Relaxed);
        }
        if !x.gpu.get(slot) || !xl::verify_picks(slot, serial, xl::verify_every()) {
            continue;
        }
        let Some(r) = rec(k) else { continue };
        let words = words32(&r);
        match expected(b, s, xg.cbv_vec4(), words) {
            Some(want) => out.push((serial, slot, words, want)),
            None => add(C_VERIFY_SKIP, 1),
        }
    }
    let full = {
        let mut e = EXPECT.lock().unwrap_or_else(|e| e.into_inner());
        if e.len() < VERIFY_CAP {
            e.extend(out);
        } else {
            add(C_VERIFY_SKIP, out.len() as u64);
        }
        e.len() >= VERIFY_CAP / 2
    };
    // Checked as the batches pass, not only every 10 s (a bounded window).
    if full {
        verify_check(b, heap_start());
    }
}

/// Expectations held at most (each ~64 bytes).
const VERIFY_CAP: usize = 1 << 18;

/// The claimed view heap's first record (title address).
pub(super) fn heap_start() -> Option<u64> {
    let at = VIEWS_HEAP.load(Relaxed);
    // SAFETY: a claimed heap stays registered while claimed.
    (at != 0).then(|| unsafe { &*(at as *const Heap) }.start)
}

/// What [`verify_check`] makes of one expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Ok,
    Bad,
    /// No longer the slot's (written again, given back, staged later).
    Skip,
    Later,
    /// The card deferred it (the storage null, the strides entry made): the
    /// CPU syncs it again once the batch's flags are collected.
    Deferred,
}

/// An expectation of batch `ser` against the slot as it is now: `touched`
/// its last staging's serial, `owned` whether the card has it, `same`
/// whether the title's record is still the expectation's. Binding 1 is
/// compared when the expectation has it.
#[allow(clippy::too_many_arguments)]
pub(super) fn verdict(
    ser: u64,
    touched: u64,
    owned: bool,
    same: bool,
    want: Want,
    got: Want,
    null: [u8; 16],
) -> Verdict {
    if touched > ser {
        return Verdict::Later;
    }
    if !owned || !same {
        return Verdict::Skip;
    }
    if got.b0 == want.b0
        && got.st == want.st
        && (want.b1.is_none() || got.b1 == want.b1)
        && (want.b2.is_none() || got.b2 == want.b2)
    {
        return Verdict::Ok;
    }
    if got.b0 == null && got.st == want.st && want.b0 != null {
        return Verdict::Deferred;
    }
    Verdict::Bad
}

/// Checks the expectations whose batch is done against what the card wrote
/// (a slot written again since, staged again, or given back to the CPU, is
/// skipped).
pub(super) fn verify_check(b: &Backend, heap_start: Option<u64>) {
    let Some(g) = b.heap.gpu_desc() else { return };
    g.refresh_done();
    let Some(x) = g.core.x.as_ref() else { return };
    let ready: Vec<Expect> = {
        let mut e = EXPECT.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, keep): (Vec<Expect>, Vec<Expect>) =
            e.drain(..).partition(|(ser, ..)| g.core.done(*ser));
        *e = keep;
        ready
    };
    let (mut ok, mut bad, mut skip, mut later, mut deferred, mut b1) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    // The latest expectation per slot only.
    let mut last: HashMap<u32, Expect> = HashMap::new();
    for e in ready {
        last.insert(e.1, e);
    }
    let null = b.heap.null_slot_bytes(NullKind::Storage);
    let touch = touched();
    // V4: binding 2's first stride bytes (the heap's read gives zeros past).
    let stride = g.xlat.as_ref().map_or(0, |xg| xg.b2_stride()).min(16) as usize;
    let first = |v: [u8; 16]| {
        let mut o = [0u8; 16];
        o[..stride].copy_from_slice(&v[..stride]);
        o
    };
    let mut b2 = 0u64;
    for (_, (ser, slot, words, want)) in last {
        if let Some((i, generation, ver)) = want.img
            && img::entry_now(i, generation).map(|e| e.1) != Some(ver)
        {
            // Re-pointed (or dead) since: no longer the slot's.
            skip += 1;
            continue;
        }
        let want = Want {
            b2: want.b2.map(first),
            ..want
        };
        let now = heap_start.map(|h| crate::descriptor::record_words(h + u64::from(slot) * 32));
        let got = Want {
            b0: b.heap.slot_bytes(slot).unwrap_or_default(),
            st: b.strides.mapped_entry(slot),
            b1: want.b1.and_then(|_| b.heap.texel_heap_bytes(slot)),
            b2: want.b2.and_then(|_| b.heap.image_heap_bytes(slot)),
            img: want.img,
        };
        b1 += u64::from(want.b1.is_some());
        b2 += u64::from(want.b2.is_some());
        let v = verdict(
            ser,
            touch.get(slot as usize).map_or(0, |c| c.load(Relaxed)),
            x.gpu.get(slot),
            now.is_none_or(|w| w == words),
            want,
            got,
            null,
        );
        match v {
            Verdict::Ok => ok += 1,
            Verdict::Skip => skip += 1,
            Verdict::Later => later += 1,
            Verdict::Deferred => deferred += 1,
            Verdict::Bad => {
                bad += 1;
                let mut v = BAD.lock().unwrap_or_else(|e| e.into_inner());
                if v.len() < 16 {
                    v.push((slot, words, want, got));
                }
            }
        }
    }
    add(C_VERIFY_OK, ok);
    add(C_VERIFY_BAD, bad);
    add(C_VERIFY_SKIP, skip);
    add(C_VERIFY_LATER, later);
    add(C_VERIFY_DEFER, deferred);
    add(C_VERIFY_B1, b1);
    add(C_VERIFY_B2, b2);
}
