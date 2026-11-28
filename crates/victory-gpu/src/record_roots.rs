//! Review3 step 4's host side (`VICTORY_RECORD_ROOTS=1`, the translation;
//! `victory_shader::emit::record_roots_on`). The shaders read a table's
//! constant buffers through root CBVs (slice K) and its buffers read untyped
//! through root SRVs (slice P), whatever the host does with the table; this
//! module binds those root views at each draw, and two host switches say
//! whether the table work they replace is still done:
//!
//! - `VICTORY_ROOTS_K` (toggled!, off): a table whose constant buffers are all
//!   root CBVs is no longer made afresh in dynamic slots for them, and those
//!   constant buffers' title slots are not made for the draw. Off: tables are
//!   filled as before (the root CBVs are bound all the same).
//! - `VICTORY_ROOTS_P` (toggled!, off): a buffer the shader reads only
//!   through its root SRV is not made for the draw at its title slot.
//!
//! Slice A (a view's own host slot) is off here: its generation table is left
//! zero, so the shaders read SLOT_VIEW's slots.
//!
//! A root CBV is bound at its bytes' place in their host copy (`Shadow::gpu`:
//! with `VICTORY_C4_TABLE=1 VICTORY_C4_READ=1`, the C4 table's address, title
//! address = table offset), aligned down to 256, with the 16-byte rows it
//! starts early by in the per-draw parameters; bytes with no copy, or whose
//! aligned start lies before it, are filled into scratch as the title's root
//! CBVs are (`draw::root_view`). A root SRV is bound at the buffer view's copy
//! (`descriptor::host::buffer_copy`), its bytes in the parameters.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the shaders read tables' constant buffers and untyped buffers
/// through root views (the translation).
pub(crate) fn on() -> bool {
    victory_shader::emit::record_roots_on()
}

/// `VICTORY_ROOTS_K`: tables whose constant buffers are root CBVs not filled.
pub(crate) fn k_on() -> bool {
    on() && crate::toggled!("VICTORY_ROOTS_K")
}

/// `VICTORY_ROOTS_P`: buffers read through root SRVs not made at their slots.
pub(crate) fn p_on() -> bool {
    on() && crate::toggled!("VICTORY_ROOTS_P")
}

/// `VICTORY_ROOTS_VERIFY` (toggled!, off; diagnostics): one frame in 16, each
/// root view bound is checked against its record (module note of `line`).
pub(crate) fn verify() -> bool {
    on() && crate::toggled!("VICTORY_ROOTS_VERIFY")
}

/// The root CBV a table's constant buffer `k` is read through.
pub(crate) fn cbv_slot(k: usize) -> u8 {
    victory_shader::emit::ROOT_CBV0 + k as u8
}

/// The root SRV a table's buffer `j` is read through.
pub(crate) fn srv_slot(j: usize) -> u8 {
    victory_shader::emit::ROOT_SRV0 + j as u8
}

/// Whether `slot` is one of the root CBVs (`srv` false) or SRVs (`srv`) of
/// this module.
pub(crate) fn ours(slot: u8, srv: bool) -> bool {
    let first = if srv {
        victory_shader::emit::ROOT_SRV0
    } else {
        victory_shader::emit::ROOT_CBV0
    };
    (first..first + 16).contains(&slot) || (srv && slot == victory_shader::emit::SLOT_ROOT_PARAMS)
}

/// Since the last line, per way: K bound at a copy's place (0), at the C4
/// table (1, of 0), filled (2), null (3, the record no constant buffer of
/// ours); P bound at a copy (4), null (5); tables kept at their title slots
/// (6), title slots not made for a draw (7); verify: checked (8), wrong (9).
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn count(k: usize) {
    COUNTS[k].fetch_add(1, Relaxed);
}

/// A table kept at its title slots (`VICTORY_ROOTS_K`).
pub(crate) fn note_kept() {
    count(6);
}

/// A title slot not made for a draw (`VICTORY_ROOTS_K` / `_P`).
pub(crate) fn note_unmade() {
    count(7);
}

/// 64 KiB of zeros on the card, for a root view whose record names nothing.
fn zeros() -> Option<u64> {
    type Zeros = Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)>;
    static ZEROS: std::sync::OnceLock<Zeros> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            let (buffer, data) = crate::host::host()?.upload_buffer(1 << 16)?;
            // SAFETY: the buffer's whole mapping; kept for the run.
            let gpu = unsafe {
                std::ptr::write_bytes(data, 0, 1 << 16);
                buffer.GetGPUVirtualAddress()
            };
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|z| z.1)
}

/// What a stage's root views are bound to: each root CBV's and SRV's GPU
/// address, and the per-draw parameters'.
pub(crate) struct Bound {
    pub(crate) cbv: [u64; 16],
    pub(crate) srv: [u64; 16],
    pub(crate) params: u64,
}

/// Root CBV bytes of `size` at title `address`: (GPU address on 256, rows).
fn constant(list: &crate::host::HostList, address: u64, size: u32) -> Option<(u64, u32)> {
    let size = u64::from(size.clamp(16, 1 << 16));
    if let Some(shadow) = crate::shadow::find(address, 1) {
        let gpu = shadow.gpu(address);
        let early = gpu % 256;
        let (start, len) = shadow.span();
        if early.is_multiple_of(16) && address - early >= start {
            let from = address - early;
            let bytes = (size + early).min(start + len - from);
            shadow.refresh(list, from, bytes);
            count(0);
            #[cfg(windows)]
            if crate::c4read::table_covers(address, 1).is_some() {
                count(1);
            }
            return Some((gpu - early, (early / 16) as u32));
        }
    }
    count(2);
    Some((list.fill_scratch(address as *const u8, size)?, 0))
}

/// A stage's root views of this module (`t` its translation) for a draw
/// whose roots are `roots`: `None` if it has none.
pub(crate) fn bind(
    list: &crate::host::HostList,
    t: &crate::pipeline::Translated,
    table_of: impl Fn(&victory_shader::UsedResource) -> Option<u64>,
) -> Option<Bound> {
    use victory_shader::{ResourceType, RootType};
    let host = &t.host;
    let any = host.root_cbvs.iter().any(|&s| ours(s, false))
        || host.root_srvs.iter().any(|&s| ours(s, true));
    if !any {
        return None;
    }
    let zero = zeros()?;
    let mut b = Bound {
        cbv: [zero; 16],
        srv: [zero; 16],
        params: 0,
    };
    let mut params = [0u32; victory_shader::emit::ROOT_PARAMS_DWORDS as usize];
    let checking = verify() && crate::frame::current().is_multiple_of(16);
    let tabled = |kind| {
        t.used
            .iter()
            .filter(move |u| u.root == RootType::Table && u.kind == kind)
            .take(16)
            .enumerate()
    };
    for (k, u) in tabled(ResourceType::Cbv) {
        if !host.root_cbvs.contains(&cbv_slot(k)) {
            continue;
        }
        let view = table_of(u).and_then(crate::descriptor::view);
        match view {
            Some(crate::descriptor::View::Constant(address, size)) => {
                if let Some((gpu, rows)) = constant(list, address, size) {
                    b.cbv[k] = gpu;
                    params[k] = rows;
                    if checking {
                        // The bytes the shader reads first are the record's.
                        count(8);
                        let at = crate::shadow::find(address, 1).map(|s| s.gpu(address));
                        if at.is_some_and(|at| at != gpu + 16 * u64::from(rows)) && rows > 0 {
                            count(9);
                        }
                    }
                }
            }
            _ => count(3),
        }
    }
    for (j, u) in tabled(ResourceType::Srv) {
        if !host.root_srvs.contains(&srv_slot(j)) {
            continue;
        }
        let copy = table_of(u)
            .and_then(crate::descriptor::view)
            .and_then(|v| crate::descriptor::host::buffer_copy(&v));
        match copy {
            Some((shadow, address, len)) => {
                let gpu = shadow.gpu(address);
                shadow.refresh(list, address, len);
                b.srv[j] = gpu;
                params[16 + j] = len.min(u64::from(u32::MAX)) as u32;
                count(4);
                if checking {
                    count(8);
                    let (start, size) = shadow.span();
                    if address < start || address + len > start + size || !gpu.is_multiple_of(4) {
                        count(9);
                    }
                }
            }
            None => count(5),
        }
    }
    // Written now (scratch is the list's upload memory; `fill_scratch`
    // would copy from `params` at submission, after it is gone).
    let bytes = std::mem::size_of_val(&params) as u64;
    let (gpu, to) = list.scratch(bytes)?;
    // SAFETY: `bytes` of the list's mapped upload memory, given to us.
    unsafe { std::ptr::copy_nonoverlapping(params.as_ptr().cast::<u8>(), to, bytes as usize) };
    b.params = gpu;
    Some(b)
}

/// Per frame: the root views bound by way, the table work left out, and the
/// verify's counts (an ERROR line if one is wrong).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let c = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|k| COUNTS[k].swap(0, Relaxed));
    if c[9] > 0 {
        tracing::error!(
            wrong = c[9],
            "VICTORY_ROOTS_VERIFY: a root view bound off its record's bytes"
        );
    }
    tracing::info!(
        "root views per frame (VICTORY_RECORD_ROOTS=1, VICTORY_ROOTS_K={}, VICTORY_ROOTS_P={}): constant buffers \
         {:.0} at their copy ({:.0} of them through the C4 table), {:.1} filled, {:.1} null; buffers {:.0} at \
         their copy, {:.1} null; tables kept at their title slots {:.0}, title slots not made for a draw {:.0}; \
         verify (1 frame in 16): {:.0} checked, {:.1} wrong",
        u8::from(k_on()),
        u8::from(p_on()),
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / frames,
        c[6] as f64 / frames,
        c[7] as f64 / frames,
        c[8] as f64 / frames,
        c[9] as f64 / frames,
    );
}
