//! Constant buffers that descriptor tables name, read by the card in place
//! from their buffer's host copy (`VICTORY_TABLE_CBV_IN_PLACE`: `card`, the
//! default, for copies in the card's own memory; `all` for every copy; `0`
//! fills them as before).
//!
//! Before: every table holding a constant buffer was made afresh for the
//! draw, the constant data copied into the list's upload memory when the
//! list was submitted ("a fill"). A fill reads title memory on the CPU, so
//! with flights in the air that may write it, it had to wait for them to
//! land: the title has an unordered view over the whole of its 174 MB
//! buffer, whose per-draw constants lie in the same buffer, so the first
//! such fill of a frame waited, 56-95 ms of the submitting thread standing
//! still (runs 134/135: 480-byte fills of that buffer's copy, ~70 % of the
//! "title memory read" waits). The fork's fills read ahead and are checked
//! afterwards; one real mismatch turned the waiting back on (run 138).
//!
//! In place, the card reads the constants when the draw runs, in the
//! queue's order: the title's bytes go up to the copy ahead of the lists
//! (the refresh, `card_before`, the merge under flights), and every earlier
//! flight's shader writes are there already. That is what the console
//! does, and nothing waits. Aligned root constant buffers were read this
//! way already (`draw::root_view`). Where it cannot be done (the address
//! not 256-byte aligned in the copy, the view past the copy's end, no copy,
//! or a copy in the PC's memory under `card`) the fill stays.
//!
//! The copy cannot move or go while the draw may read it: its GPU address
//! is fixed for its life, the list's refresh step holds it until the list
//! has run, and the slot keeps its buffer (`HostHeap::constant_in`), so the
//! sweep of idle copies passes it by.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;

/// 0: off; 1: copies in the card's memory; 2: every copy.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("VICTORY_TABLE_CBV_IN_PLACE").as_deref() {
            Ok("0") => 0,
            Ok("all") => 2,
            _ => 1,
        },
    )
}

/// Since the last report: placed in place; filled because there is no
/// copy, the copy is in the PC's memory (`card`), the address is not
/// aligned, the view runs past the copy.
static COUNT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// If the card can read `[address, address + size)` in place: refreshes it
/// for `list` and returns the GPU address and the buffer that holds it.
pub(crate) fn place(list: &HostList, address: u64, size: u32) -> Option<(u64, ID3D12Resource)> {
    let mode = mode();
    if mode == 0 {
        return None;
    }
    let Some(shadow) = crate::shadow::find(address, u64::from(size).max(1)) else {
        COUNT[1].fetch_add(1, Relaxed);
        return None;
    };
    // `crate::home_consts`: class C is the card's own memory; with the
    // recording's switch its constants are read where they are.
    let home = mode == 1
        && !shadow.carded()
        && crate::vram_home::class_c_inside(address as usize, size.max(1) as usize)
        && list.home_constants();
    if mode == 1 && !shadow.carded() && !home {
        COUNT[2].fetch_add(1, Relaxed);
        return None;
    }
    // H1b: past its copy's end is no matter in class C, whose arena is one
    // buffer: the view must only lie in the arena.
    match fits(&shadow, address, size) {
        Err(4)
            if home
                && !crate::port_cbv::on()
                && crate::vram_home::class_c_inside(address as usize, needed(size) as usize) =>
        {
            crate::home_consts::add(crate::home_consts::C_PAST_END, 1);
        }
        Err(why) => {
            COUNT[why].fetch_add(1, Relaxed);
            return None;
        }
        Ok(()) => {}
    }
    if home {
        crate::home_consts::add(crate::home_consts::C_IN_PLACE, 1);
    }
    let gpu = shadow.gpu(address);
    shadow.refresh(list, address, u64::from(size));
    #[cfg(feature = "diagnostics")]
    crate::ecl_async::hash::read(list, crate::ecl_async::hash::Kind::Place, address, size);
    COUNT[0].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    order::placed(list, address as usize, size as usize);
    Some((gpu, shadow.buffer.clone()))
}

/// Where the constant buffer of `size` bytes at `address` would be read in
/// place, without refreshing it ([`place`] refreshes it for a draw): its GPU
/// address and buffer. R2.4 makes a constant's entry once, when the entry
/// is made (`descriptor::host::entries`).
pub(crate) fn placed_at(address: u64, size: u32) -> Option<(u64, ID3D12Resource)> {
    let mode = mode();
    if mode == 0 {
        return None;
    }
    let shadow = crate::shadow::find(address, u64::from(size).max(1))?;
    if mode == 1 && !shadow.carded() {
        return None;
    }
    fits(&shadow, address, size).ok()?;
    Some((shadow.gpu(address), shadow.buffer.clone()))
}

/// Whether the constant buffer of `size` bytes at `address` can be read in
/// place from `shadow`, else which count says why not: 3 not aligned (256
/// bytes; 16 for renderer port 5), 4 past the copy's end; with
/// `VICTORY_PORT_CBV=aligned` (a view on 256 bytes below, the shader adding
/// the rows): 5 the padded view over 64 KiB, 6 its start before the copy's
/// buffer.
fn fits(shadow: &crate::shadow::Shadow, address: u64, size: u32) -> Result<(), usize> {
    let gpu = shadow.gpu(address);
    if crate::port_cbv::aligned() {
        if !gpu.is_multiple_of(16) {
            return Err(3);
        }
        let early = gpu & 255;
        let Some(padded) = crate::port_cbv::padded(early, size) else {
            return Err(5);
        };
        // The view, from `early` bytes before, must lie in the copy, and
        // that start in its buffer.
        if size == 0 || shadow.left(address) + early < padded {
            return Err(4);
        }
        // SAFETY: a live buffer.
        let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
        if gpu - early < base {
            return Err(6);
        }
        return Ok(());
    }
    if !gpu.is_multiple_of(crate::port_cbv::align()) {
        return Err(3);
    }
    // The view is 256-byte multiples long: all of it must lie in the copy
    // (renderer port 5's raw view ends with the copy: the bytes named must).
    if shadow.left(address) < needed(size) {
        return Err(4);
    }
    Ok(())
}

/// The bytes from a constant buffer of `size` bytes on that its copy must
/// hold for it to be read in place: a constant buffer view's 256-byte steps,
/// or (renderer port 5's raw view, which ends with the copy) the bytes named.
fn needed(size: u32) -> u64 {
    if crate::port_cbv::on() {
        u64::from(size).next_multiple_of(4)
    } else {
        u64::from(size).next_multiple_of(256).max(256)
    }
}

/// A table made earlier in the list is used again: its constant buffers
/// that are read in place are refreshed again (once per submission unless
/// a copy step came between).
pub(crate) fn again(list: &HostList, address: u64, size: u32) {
    if mode() == 0 {
        return;
    }
    if let Some(shadow) = crate::shadow::find(address, u64::from(size).max(1))
        && (mode() == 2 || shadow.carded())
        && fits(&shadow, address, size).is_ok()
    {
        shadow.refresh(list, address, u64::from(size));
    }
}

/// The report's line.
pub(crate) fn line(frames: f64) {
    let [placed, none, pc, unaligned, short, over, before] =
        [0, 1, 2, 3, 4, 5, 6].map(|i| COUNT[i].swap(0, Relaxed) as f64 / frames);
    if placed + none + pc + unaligned + short == 0.0 {
        return;
    }
    if crate::port_cbv::aligned() {
        tracing::info!(
            "renderer port 5 (VICTORY_PORT_CBV=aligned) per frame: tables' constant buffers filled because:              {unaligned:.0} not on 16 bytes, {over:.0} the view padded down to 256 bytes over 64 KiB,              {before:.0} the padded view's start before its copy's buffer, {short:.0} past the copy's end (or of no bytes); \
             constant buffer reads translated without the rows (a table's descriptor with no heap index), since the start: {}",
            victory_shader::emit::CBV_ROWS_MISSED.load(Relaxed)
        );
    }
    #[cfg(feature = "diagnostics")]
    let later = order::LATER_COPIES.load(Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let later = 0;
    tracing::info!(
        "table constant buffers per frame (VICTORY_TABLE_CBV_IN_PLACE: {}): {placed:.0} read in place; filled: {none:.0} with no copy, \
         {pc:.0} in a copy in the PC's memory, {unaligned:.0} not {}-byte aligned in the copy, {short:.0} past the copy's end; \
         title copies after a draw that read their bytes in place, since the start: {later}",
        ["off", "card", "all"][mode() as usize],
        crate::port_cbv::align(),
    );
}

/// Diagnostics: a title buffer copy later in the same list into constants
/// a draw reads in place. Such a draw sees the copy's bytes (the card reads
/// when it runs), where a fill took the bytes from before it; the console
/// runs the copy in order, so the draw should not. Counted, to say whether
/// it ever happens (aligned root constant buffers have read in place all
/// along, with the same question).
#[cfg(feature = "diagnostics")]
mod order {
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Per list: (from, to, steps recorded before the draw).
    static PLACED: Mutex<Option<HashMap<usize, Vec<(usize, usize, usize)>>>> = Mutex::new(None);
    pub(super) static LATER_COPIES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    pub(super) fn placed(list: &crate::host::HostList, from: usize, len: usize) {
        let at = list.steps_so_far();
        let key = std::ptr::from_ref(list) as usize;
        let mut p = PLACED.lock().unwrap_or_else(|e| e.into_inner());
        let v = p.get_or_insert_with(HashMap::new).entry(key).or_default();
        if v.len() < 4096 {
            v.push((from, from + len, at));
        }
    }

    pub(super) fn check(list: &crate::host::HostList, steps: &[crate::host::Step]) {
        let key = std::ptr::from_ref(list) as usize;
        let Some(placed) = PLACED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|p| p.remove(&key))
        else {
            return;
        };
        for (i, step) in steps.iter().enumerate() {
            if let &crate::host::Step::Copy(dst, _, len) = step
                && placed
                    .iter()
                    .any(|&(a, b, at)| at <= i && dst < b && a < dst + len)
            {
                let n = LATER_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 20 {
                    tracing::warn!(
                        "a title buffer copy into {dst:#x}+{len:#x} comes after a draw of the same list that reads constants there in place (VICTORY_TABLE_CBV_IN_PLACE): the draw sees the copy's bytes"
                    );
                }
            }
        }
    }
}

/// Diagnostics: see [`order`]; at submission, before the steps run.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_order(list: &HostList, steps: &[crate::host::Step]) {
    order::check(list, steps);
}
