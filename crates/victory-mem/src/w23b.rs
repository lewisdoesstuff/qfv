//! Wave 23B (`VICTORY_VK_W23B_OPT`, default on; `=0` is the 010d7ac21
//! path exactly): the title's write faults and the submitting thread's
//! write-log drain.
//!
//! - **Sequential run-open** (`guard.rs`, `GuardTable::on_touch_marks`): a
//!   card-path write fault on unit `u` whose unit `u - 1` faulted (or was
//!   opened this way) in the current frame, or unit 0 of a page whose
//!   previous page's last unit did, opens the armed units after `u` too (up
//!   to [`seq_units`], never a watched, hot, probing or final unit); a fault
//!   whose unit `u + 1` faulted opens the units before it. A stream of
//!   stores through a page then costs one or two faults, not sixteen (each
//!   ~7 us, ~5.5 us of it the `VirtualProtect`, run 2099). The opened units
//!   are logged as one `Producer::Guard` run, so their bytes are pushed (and
//!   judged by hash, dropped when unchanged) and re-armed at the next
//!   submission, like any opened unit: nothing written is missed.
//! - **Drain fast path** (`log.rs`, `WriteLog::drain`): the same output
//!   (pushes, dirty textures, homeless, `upto`) with the pages' backing and
//!   aliases read flat (no `Vec` per page), the arena lookups cached by home,
//!   a packed sort key, reused scratch vectors, and a bucket cache in the
//!   texture lookup.
//!
//! The switch flips at run time ([`set_on`]; the bench A/B by lap sets it,
//! `victory-gpu/src/ab.rs`); each fault and each drain reads it once.
//! Counters are kept apart by the side that ran ([`report`]).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// 0: the environment decides; 1: off; 2: on.
static SET: AtomicU8 = AtomicU8::new(0);

fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W23B_OPT").map_or(true, |v| v.trim() != "0"))
}

/// Whether Wave 23B is on now.
#[inline]
pub fn on() -> bool {
    match SET.load(Relaxed) {
        1 => false,
        2 => true,
        _ => env_on(),
    }
}

/// Sets [`on`] (the backend's in-run A/B).
pub fn set_on(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// Most units a sequential fault opens past the faulting one
/// (`VICTORY_VK_W23B_SEQ_UNITS`, 1..=15, default 15: the rest of the page).
pub fn seq_units() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_W23B_SEQ_UNITS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(15)
            .clamp(1, 15)
    })
}

/// Card-path write-fault counters, `[off, on]` by the side in force at the
/// fault (`F_*` indices).
pub(crate) static FAULTS: [[AtomicU64; F_N]; 2] = [const { [const { AtomicU64::new(0) }; F_N] }; 2];
/// `Hit::Opened` faults (card path).
pub(crate) const F_OPENED: usize = 0;
/// ... whose unit `u - 1` faulted (or was run-opened) this frame.
pub(crate) const F_SEQ_PREV: usize = 1;
/// ... whose unit `u + 1` faulted (or was run-opened) this frame.
pub(crate) const F_SEQ_NEXT: usize = 2;
/// ... at unit 0, whose previous page's unit 15 did (looked up when on only).
pub(crate) const F_SEQ_PAGE: usize = 3;
/// Faults that opened more than their unit.
pub(crate) const F_WIDENED: usize = 4;
/// Units opened past the faulting ones.
pub(crate) const F_WIDE_UNITS: usize = 5;
/// ns in `Engine::on_touch` for opened faults (start to protected).
pub(crate) const F_NS: usize = 6;
/// ns in the opened faults' `VirtualProtect` (the protector call).
pub(crate) const F_VP_NS: usize = 7;
const F_N: usize = 8;

/// `WriteLog::drain` counters, `[off, on]` (`D_*` indices).
pub(crate) static DRAIN: [[AtomicU64; D_N]; 2] = [const { [const { AtomicU64::new(0) }; D_N] }; 2];
pub(crate) const D_CALLS: usize = 0;
/// Class B runs taken.
pub(crate) const D_RUNS: usize = 1;
/// Their page groups.
pub(crate) const D_GROUPS: usize = 2;
/// Texture ranges looked up (before the union).
pub(crate) const D_TEX: usize = 3;
/// ns taking the threads' buffers.
pub(crate) const D_TAKE_NS: usize = 4;
/// ns sorting, grouping, backing and alias look-ups, merging.
pub(crate) const D_SORT_NS: usize = 5;
/// ns in the texture look-up.
pub(crate) const D_TEX_NS: usize = 6;
const D_N: usize = 7;

/// `Engine::arm` counters, `[off, on]` (`A_*` indices).
pub(crate) static ARM: [[AtomicU64; A_N]; 2] = [const { [const { AtomicU64::new(0) }; A_N] }; 2];
pub(crate) const A_CALLS: usize = 0;
/// ns waiting for the protect shards.
pub(crate) const A_LOCK_NS: usize = 1;
/// ns in `GuardTable::after_push`.
pub(crate) const A_TABLE_NS: usize = 2;
/// ns in the protector (`VirtualProtect`s).
pub(crate) const A_VP_NS: usize = 3;
/// Ops (pages) re-armed.
pub(crate) const A_OPS: usize = 4;
const A_N: usize = 5;

#[inline]
pub(crate) fn side(on: bool) -> usize {
    usize::from(on)
}

#[inline]
pub(crate) fn add(c: &[AtomicU64], i: usize, n: u64) {
    if n != 0 {
        c[i].fetch_add(n, Relaxed);
    }
}

fn take<const N: usize>(c: &[[AtomicU64; N]; 2]) -> [[u64; N]; 2] {
    std::array::from_fn(|s| std::array::from_fn(|i| c[s][i].swap(0, Relaxed)))
}

/// The counters since the last call, as one line's body (xmem's 10 s
/// report): per side, faults with their per-fault µs, drains with their ms,
/// arms with their ms.
pub fn report() -> String {
    let f = take(&FAULTS);
    let d = take(&DRAIN);
    let a = take(&ARM);
    let ms = |ns: u64| ns as f64 / 1e6;
    let per = |ns: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            ns as f64 / n as f64 / 1e3
        }
    };
    let mut out = format!("on={}", u8::from(on()));
    for (s, name) in [(0usize, "off"), (1, "on")] {
        let (f, d, a) = (&f[s], &d[s], &a[s]);
        if f[F_OPENED] == 0 && d[D_CALLS] == 0 && a[A_CALLS] == 0 {
            continue;
        }
        out.push_str(&format!(
            " {name}[faults[n={} seq_prev={} seq_next={} seq_page={} widened={} wide_units={} us={:.1} vp_us={:.1} total_ms={:.0} vp_ms={:.0}] \
             drain[calls={} runs={} groups={} tex={} body_ms={:.0} take={:.0} sort_back={:.0} tex_ms={:.0}] \
             arm[calls={} ops={} lock_ms={:.0} table_ms={:.0} vp_ms={:.0}]]",
            f[F_OPENED],
            f[F_SEQ_PREV],
            f[F_SEQ_NEXT],
            f[F_SEQ_PAGE],
            f[F_WIDENED],
            f[F_WIDE_UNITS],
            per(f[F_NS], f[F_OPENED]),
            per(f[F_VP_NS], f[F_OPENED]),
            ms(f[F_NS]),
            ms(f[F_VP_NS]),
            d[D_CALLS],
            d[D_RUNS],
            d[D_GROUPS],
            d[D_TEX],
            ms(d[D_TAKE_NS] + d[D_SORT_NS] + d[D_TEX_NS]),
            ms(d[D_TAKE_NS]),
            ms(d[D_SORT_NS]),
            ms(d[D_TEX_NS]),
            a[A_CALLS],
            a[A_OPS],
            ms(a[A_LOCK_NS]),
            ms(a[A_TABLE_NS]),
            ms(a[A_VP_NS]),
        ));
    }
    out
}
