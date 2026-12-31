//! Where the layer's time goes, by call.

use super::*;

// ---- where the time goes ------------------------------------------------------

macro_rules! spots {
    ($($s:ident),* $(,)?) => {
        /// A place whose calls are timed ([`timed`]): the title's replaced
        /// functions (on its threads), the layer's entries from other
        /// threads, and the worker's phases.
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        pub(crate) enum Spot { $($s),* }
        const SPOT_NAMES: &[&str] = &[$(stringify!($s)),*];
    };
}
spots!(
    residency_update,
    release_levels,
    release_ready,
    drop_ready,
    swap_in,
    slot_free_memory,
    gpu_address,
    write_view,
    rewrite_view,
    readback_once,
    init_loaded,
    release,
    ramp_address,
    ramp_layout,
    rows_from_memory,
    fill,
    bc_level0,
    wind_levels,
    hand_out,
    hand_out_loaded,
    read_into,
    landed,
    texture,
    view,
    let_go,
    retire,
    worker_images,
    worker_begin,
    worker_wait,
    worker_finish,
    worker_repoint,
    // The locks (not hooks): waits for the records' lock to change them, to
    // look at them, for the landing index, and the records' lock held.
    lock_write,
    lock_read,
    lock_landings,
    lock_held,
);
const SPOTS: usize = SPOT_NAMES.len();
/// Per spot: calls, ticks of [`now`], the longest call's (since the last line).
static SPOT_TIME: [[AtomicU64; 3]; SPOTS] = [const { [const { AtomicU64::new(0) }; 3] }; SPOTS];

/// `VICTORY_VK_MIPS_TSC` (on; `=0`: the system's clock, as before): the spots are
/// timed by the processor's time stamp counter. A texture's swap-in passes some
/// seven of them, and the system's clock was 12 of the 99 samples of the hooks in
/// a slow frame (run 3031).
fn by_tsc() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VK_MIPS_TSC").is_none_or(|v| v != "0"))
}

/// The two clocks when the first spot was timed.
static BEGUN: OnceLock<(Instant, u64)> = OnceLock::new();

fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 processor has the instruction.
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// The spots' clock, in ticks of [`tick_ns`] each.
#[inline]
pub(super) fn now() -> u64 {
    let (begun, _) = *BEGUN.get_or_init(|| (Instant::now(), tsc()));
    if cfg!(target_arch = "x86_64") && by_tsc() {
        tsc()
    } else {
        begun.elapsed().as_nanos() as u64
    }
}

/// The length of a tick, by both clocks since [`BEGUN`].
fn tick_ns() -> f64 {
    match BEGUN.get() {
        Some((begun, ticks)) if cfg!(target_arch = "x86_64") && by_tsc() => {
            begun.elapsed().as_nanos() as f64 / tsc().saturating_sub(*ticks).max(1) as f64
        }
        _ => 1.0,
    }
}

/// Times the call it lives through, with the calling thread at the locks'
/// ceiling: the title calls the hooks on its streaming thread, below its job
/// threads, and they take locks the recording threads want (the records',
/// the textures', the view caches').
pub(crate) struct Timed(
    pub(super) Spot,
    pub(super) u64,
    #[allow(dead_code)] pub(super) Option<victory_mem::ceiling::Ceiling>,
);

pub(crate) fn timed(spot: Spot) -> Timed {
    let up = victory_mem::ceiling::raise();
    Timed(spot, now(), Some(up))
}

/// [`timed`] with the thread left as it is: for a call that takes no lock (to
/// raise a thread and put it back is four system calls). What it calls that
/// does take one raises the thread itself.
pub(crate) fn timed_as_is(spot: Spot) -> Timed {
    Timed(spot, now(), None)
}

impl Drop for Timed {
    fn drop(&mut self) {
        spot_add(self.0, now().saturating_sub(self.1));
    }
}

pub(super) fn spot_add(spot: Spot, ticks: u64) {
    let c = &SPOT_TIME[spot as usize];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(ticks, Relaxed);
    c[2].fetch_max(ticks, Relaxed);
}

/// The spots of the last 10 s, most time first: `name=calls/ms/max_ms`.
pub(super) fn times_line() -> String {
    let ms = tick_ns() / 1e6;
    let mut all: Vec<(u64, String)> = SPOT_TIME
        .iter()
        .zip(SPOT_NAMES)
        .filter_map(|(c, name)| {
            let (n, ns, max) = (
                c[0].swap(0, Relaxed),
                c[1].swap(0, Relaxed),
                c[2].swap(0, Relaxed),
            );
            (n > 0).then(|| {
                (
                    ns,
                    format!("{name}={n}/{:.1}/{:.2}", ns as f64 * ms, max as f64 * ms),
                )
            })
        })
        .collect();
    all.sort_by_key(|b| std::cmp::Reverse(b.0));
    let parts: Vec<String> = all.into_iter().map(|(_, s)| s).collect();
    format!(
        "mips times (10 s; calls/ms/max ms): {} {} {} {} {}",
        parts.join(" "),
        views_line(),
        pool_times(),
        pressure_line(),
        mips_gpu_detile_line(),
    )
}
