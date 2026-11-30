//! `VICTORY_EI_DIAG=1` (diagnostics builds, read once): what an
//! ExecuteIndirect's argument and count ranges are when it is recorded and
//! when our line releases its submission (cpath/frame-chain-861, run 920:
//! the card hung inside a run of ~975 indirect commands with the title at
//! 3 frames in flight).
//!
//! Per indirect command: whether the host copies holding its arguments and
//! its count have shader writes pending (written on the card by a flight
//! not landed: arguments a culling pass makes) and how many flights are in
//! the air, at recording and again at release. If arguments a flight's
//! shaders write are refreshed from title memory at release while that
//! flight is still in the air, or the in-air count at release is well above
//! the one at recording, the card can run the commands on bytes of another
//! frame.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EI_DIAG").is_some_and(|v| v != "0"))
}

/// Flights in the air (`crate::host`'s relay: sent, not landed).
static FLIGHTS: AtomicI64 = AtomicI64::new(0);

pub(crate) fn flight_sent() {
    FLIGHTS.fetch_add(1, Relaxed);
}

pub(crate) fn flight_landed() {
    FLIGHTS.fetch_sub(1, Relaxed);
}

fn flights() -> u64 {
    FLIGHTS.load(Relaxed).max(0) as u64
}

struct Recorded {
    list: usize,
    args: Arc<crate::shadow::Shadow>,
    count: Option<Arc<crate::shadow::Shadow>>,
    args_pending: bool,
    count_pending: bool,
    flights: u64,
}

static RECORDED: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());

/// Counts since the last line: 0 recorded, 1 released, 2/3 arguments with
/// shader writes pending at recording / at release, 4/5 the same for
/// counts, 6/7 flights in the air summed at recording / at release, 8 more
/// flights at release than at recording, 9 left unmatched (dropped).
static C: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An indirect command recorded into `list`.
pub(crate) fn recorded(
    list: usize,
    args: &Arc<crate::shadow::Shadow>,
    count: Option<&Arc<crate::shadow::Shadow>>,
) {
    let f = flights();
    let args_pending = args.writes_pending();
    let count_pending = count.is_some_and(|c| c.writes_pending());
    C[0].fetch_add(1, Relaxed);
    C[2].fetch_add(u64::from(args_pending), Relaxed);
    C[4].fetch_add(u64::from(count_pending), Relaxed);
    C[6].fetch_add(f, Relaxed);
    MOST[0].fetch_max(f, Relaxed);
    let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
    if v.len() >= 1 << 17 {
        C[9].fetch_add(v.len() as u64, Relaxed);
        v.clear();
    }
    v.push(Recorded {
        list,
        args: args.clone(),
        count: count.cloned(),
        args_pending,
        count_pending,
        flights: f,
    });
}

/// `lists` released by our line to the card (before their refreshes run).
pub(crate) fn released(lists: &[usize]) {
    let f = flights();
    let mut mine = Vec::new();
    {
        let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        if v.is_empty() {
            return;
        }
        let mut i = 0;
        while i < v.len() {
            if lists.contains(&v[i].list) {
                mine.push(v.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }
    for r in &mine {
        let args_now = r.args.writes_pending();
        let count_now = r.count.as_ref().is_some_and(|c| c.writes_pending());
        C[1].fetch_add(1, Relaxed);
        C[3].fetch_add(u64::from(args_now), Relaxed);
        C[5].fetch_add(u64::from(count_now), Relaxed);
        C[7].fetch_add(f, Relaxed);
        C[8].fetch_add(u64::from(f > r.flights), Relaxed);
        MOST[1].fetch_max(f, Relaxed);
        let _ = (r.args_pending, r.count_pending);
    }
    line();
}

static LINE_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn line() {
    let now = std::time::Instant::now();
    {
        let Ok(mut at) = LINE_AT.try_lock() else {
            return;
        };
        let then = *at.get_or_insert(now);
        if now.duration_since(then).as_secs_f64() < 2.0 {
            return;
        }
        *at = Some(now);
    }
    let c: Vec<u64> = C.iter().map(|a| a.swap(0, Relaxed)).collect();
    let avg = |sum: u64, n: u64| if n == 0 { 0.0 } else { sum as f64 / n as f64 };
    tracing::info!(
        "indirect commands (VICTORY_EI_DIAG), last 2 s: {} recorded, {} released; arguments with shader writes pending {} at recording, {} at release; counts {} / {}; flights in the air {:.2} at recording (most {}), {:.2} at release (most {}); {} released with more flights in the air than at recording; {} dropped unmatched",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        avg(c[6], c[0]),
        MOST[0].swap(0, Relaxed),
        avg(c[7], c[1]),
        MOST[1].swap(0, Relaxed),
        c[8],
        c[9],
    );
}
