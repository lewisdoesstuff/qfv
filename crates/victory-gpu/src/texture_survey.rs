//! Diagnostics for stage S6 (textures detiled on the card): what the
//! texture refresh at submission spends its time on, and which console
//! layouts the detiled bytes are in, weighted by bytes. Logged with the
//! copy statistics (`crate::copystat::log`), per frame since the last line.
//!
//! The refresh (`crate::texture::Staging::refresh`) asks the write watch
//! and the guards, may wait for title memory to hold still, checks that
//! the texture's pages are there, reads them (in place or through the
//! kernel), hashes them, and detiles them into the staging buffer if they
//! changed. The frame line already says the asking, the wait and the hash;
//! this adds the page check, the reads through the kernel and the detile,
//! so the rest is known too, and says per layout how many bytes were
//! detiled: what a detile on the card would take over.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Nanoseconds summed over threads: the check that a texture's pages are
/// there (`texture::committed`), reads through the kernel into the read
/// buffer, and detiling into staging buffers.
static TIME: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) enum Spent {
    Committed,
    Read,
}

/// `f`'s result; its time is added to `what`.
pub(crate) fn timed<T>(what: Spent, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    TIME[what as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    out
}

/// `nanos` spent detiling a texture.
pub(crate) fn add_detile(nanos: u64) {
    TIME[2].fetch_add(nanos, Relaxed);
}

/// A console layout as far as a detiler cares: swizzle mode, element bytes,
/// texels per element side (4: block compressed), 3D or not.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Mode {
    swizzle: u32,
    element_bytes: u32,
    block: u32,
    three_d: bool,
}

#[derive(Default, Clone, Copy)]
struct Detiled {
    textures: u64,
    /// Tiled bytes (the texture's layout size).
    bytes: u64,
    /// Subresources (mips times slices).
    parts: u64,
    nanos: u64,
}

static MODES: Mutex<Option<HashMap<Mode, Detiled>>> = Mutex::new(None);

/// Since the start, for the summary at the end of each line.
static SINCE_START: Mutex<Option<HashMap<Mode, Detiled>>> = Mutex::new(None);

/// A texture of layout `layout` was detiled in `nanos`, `parts`
/// subresources of it.
pub(crate) fn detiled(layout: &victory_formats::texture::Layout, parts: u64, nanos: u64) {
    let d = layout.desc;
    let mode = Mode {
        swizzle: d.swizzle.0,
        element_bytes: d.element_bytes,
        block: d.block,
        three_d: d.dimension == victory_formats::texture::Dimension::Tex3d,
    };
    for table in [&MODES, &SINCE_START] {
        let mut map = table.lock().unwrap_or_else(|e| e.into_inner());
        let e = map
            .get_or_insert_with(HashMap::new)
            .entry(mode)
            .or_default();
        e.textures += 1;
        e.bytes += layout.size;
        e.parts += parts;
        e.nanos += nanos;
    }
}

fn swizzle_name(s: u32) -> &'static str {
    match s {
        0 => "LINEAR",
        1 => "256B_S",
        2 => "256B_D",
        5 => "4KB_S",
        6 => "4KB_D",
        9 => "64KB_S",
        10 => "64KB_D",
        17 => "64KB_S_T",
        18 => "64KB_D_T",
        21 => "4KB_S_X",
        22 => "4KB_D_X",
        23 => "4KB_R_X",
        24 => "64KB_Z_X",
        25 => "64KB_S_X",
        26 => "64KB_D_X",
        27 => "64KB_R_X",
        _ => "?",
    }
}

fn describe(map: &HashMap<Mode, Detiled>, scale: f64) -> String {
    let mut rows: Vec<_> = map.iter().collect();
    rows.sort_by_key(|(_, d)| std::cmp::Reverse(d.bytes));
    let all: u64 = rows.iter().map(|(_, d)| d.bytes).sum::<u64>().max(1);
    rows.iter()
        .take(8)
        .map(|(m, d)| {
            format!(
                "{} {}B{}{} {:.1} MB ({:.0}%) in {:.1} textures, {:.1} parts, {:.2} ms",
                swizzle_name(m.swizzle),
                m.element_bytes,
                if m.block == 4 { " BC" } else { "" },
                if m.three_d { " 3D" } else { "" },
                d.bytes as f64 / 1e6 / scale,
                d.bytes as f64 * 100.0 / all as f64,
                d.textures as f64 / scale,
                d.parts as f64 / scale,
                d.nanos as f64 / 1e6 / scale
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// The lines, per frame over `frames` frames.
pub(crate) fn log(frames: f64) {
    let time = TIME
        .each_ref()
        .map(|t| t.swap(0, Relaxed) as f64 / 1e6 / frames);
    let modes = MODES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let detiled: u64 = modes.values().map(|d| d.bytes).sum();
    let present = crate::texture_present::COUNTS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "  texture refresh per frame (S6 survey; summed over threads): {:.2} ms checking that \
         pages are there ({:.0} checks remembered, {:.0} asked; VICTORY_TEXTURE_PRESENT_CACHE \
         {}), {:.2} ms reading through the kernel, {:.2} ms detiling {:.1} MB; detiled by \
         layout: {}",
        time[0],
        present[0],
        present[1],
        if crate::texture_present::on() {
            "on"
        } else {
            "off"
        },
        time[1],
        time[2],
        detiled as f64 / 1e6 / frames,
        describe(&modes, frames)
    );
    let since = SINCE_START.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(since) = since.as_ref() {
        tracing::info!(
            "  texture detiles since the start by layout (S6 survey): {}",
            describe(since, 1.0)
        );
    }
}
