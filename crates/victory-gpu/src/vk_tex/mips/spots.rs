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
/// Per spot: calls, ns, the longest call's ns (since the last line).
static SPOT_TIME: [[AtomicU64; 3]; SPOTS] = [const { [const { AtomicU64::new(0) }; 3] }; SPOTS];

/// Times the call it lives through, with the calling thread at the locks'
/// ceiling: the title calls the hooks on its streaming thread, below its job
/// threads, and they take locks the recording threads want (the records',
/// the textures', the view caches').
pub(crate) struct Timed(
    pub(super) Spot,
    pub(super) Instant,
    #[allow(dead_code)] pub(super) victory_mem::ceiling::Ceiling,
);

pub(crate) fn timed(spot: Spot) -> Timed {
    let up = victory_mem::ceiling::raise();
    Timed(spot, Instant::now(), up)
}

impl Drop for Timed {
    fn drop(&mut self) {
        spot_add(self.0, self.1.elapsed().as_nanos() as u64);
    }
}

pub(super) fn spot_add(spot: Spot, ns: u64) {
    let c = &SPOT_TIME[spot as usize];
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(ns, Relaxed);
    c[2].fetch_max(ns, Relaxed);
}

/// The spots of the last 10 s, most time first: `name=calls/ms/max_ms`.
pub(super) fn times_line() -> String {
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
                    format!("{name}={n}/{:.1}/{:.2}", ns as f64 / 1e6, max as f64 / 1e6),
                )
            })
        })
        .collect();
    all.sort_by_key(|b| std::cmp::Reverse(b.0));
    let parts: Vec<String> = all.into_iter().map(|(_, s)| s).collect();
    format!(
        "mips times (10 s; calls/ms/max ms): {} {} {}",
        parts.join(" "),
        pool_times(),
        pressure_line()
    )
}
