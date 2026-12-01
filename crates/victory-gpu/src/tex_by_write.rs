//! `VICTORY_TEX_BY_WRITE`: texture uploads by write. A title texture's
//! staging buffer is detiled again when a known writer touched its memory
//! ([`crate::known_writes`]), instead of asking the watch, the guards and
//! the turn hashes at every submission that samples it
//! ([`crate::texture::Staging::refresh`]).
//!
//! - unset or `0`: off, nothing noted.
//! - `count`: textures are refreshed as today; the feed is kept beside it,
//!   and each refresh is tallied by what found the change: both, asking
//!   only (a writer we do not know of, as a title thread's own store),
//!   or the feed only (written with the same bytes, or asking missed it).
//! - `1`: by write. A texture detiled once is detiled again only when the
//!   feed says its memory was written; the asking is not done.
//!
//! Tallied in bytes of texture memory, logged every 30 s; the first
//! textures found by asking only are named (address, bytes), as the
//! writers still unknown.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// 0: off; 1: count; 2: by write.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_TEX_BY_WRITE")
            .as_deref()
            .map(str::trim)
        {
            Ok("count") => 1,
            Ok("1") => 2,
            // Off unless asked (back to off 12-01: the skip trusts the feed
            // alone, and a rewrite by a writer the feed does not know is
            // never asked for, so never learned; run 973's off phases found
            // 15 such a second by asking only; inplace's queue2 WARP test
            // reads round 0's texels in every round).
            _ => 0,
        }
    })
}

/// Refreshes since the last line, and their texture bytes: detiled with
/// the feed and the asking both saying written; by the asking only; the
/// feed said written and nothing changed; neither (kept); skipped by
/// write (`1`: not asked).
static TALLY: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
const NAMES: [&str; 5] = [
    "both",
    "asking only",
    "write only, unchanged",
    "neither",
    "not asked",
];
static LINE_AT: AtomicU64 = AtomicU64::new(0);
static NAMED: AtomicU64 = AtomicU64::new(0);

/// Whether the feed is trusted now: `1`, or under `count` the switch
/// `VICTORY_TEX_BY_WRITE_SKIP` (`toggled!`, off: an in-run A/B bit; unsafe
/// until writers the feed does not know are caught, see [`mode`]). A flip
/// back is safe: the asking then answers from its own last stamp.
pub(crate) fn trusted() -> bool {
    match mode() {
        2 => true,
        1 => crate::toggled!("VICTORY_TEX_BY_WRITE_SKIP"),
        _ => false,
    }
}

/// Memory where a texture changed with no known writer (by address): a
/// texture made again there stays on the asking too.
static LEARNED: std::sync::Mutex<Option<std::collections::HashSet<usize>>> =
    std::sync::Mutex::new(None);

/// Whether a texture at `at` changed with no known writer before.
pub(crate) fn learned(at: usize) -> bool {
    LEARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&at))
}

/// Before a refresh of a texture at `[at, at + len)` that last took the
/// feed at `seen` (0: never detiled): whether the feed says written, and
/// whether the refresh is skipped (`trust`, detiled before, not written).
/// `runs`: the texture's own cache of its physical runs
/// ([`crate::known_writes::written_since_cached`]).
pub(crate) fn before(
    at: usize,
    len: usize,
    seen: u64,
    trust: bool,
    runs: &std::sync::Mutex<Option<Vec<(usize, usize, usize)>>>,
) -> (bool, bool) {
    let written = seen == 0 || crate::known_writes::written_since_cached(at, len, seen, runs);
    let skip = trust && !written;
    if skip {
        tally(4, len);
    }
    (written, skip)
}

/// After a refresh that ran: `written` as [`before`] said, `detiled`
/// whether it detiled, `shape` the texture's width, height and format.
/// True if it changed with no known writer (it is then learned).
pub(crate) fn after(at: usize, len: usize, written: bool, detiled: bool, shape: [u32; 3]) -> bool {
    let slot = match (written, detiled) {
        (true, true) => 0,
        (false, true) => 1,
        (true, false) => 2,
        (false, false) => 3,
    };
    tally(slot, len);
    if slot != 1 {
        return false;
    }
    let new = LEARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(at);
    // Diagnostics (`VICTORY_WRITE_SITES=sample`): its pages are sampled
    // first, and the code that writes them is logged.
    #[cfg(feature = "diagnostics")]
    if new {
        crate::write_sites::prefer(at, at + len);
    }
    if new && NAMED.fetch_add(1, Relaxed) < 100 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = len,
            width = shape[0],
            height = shape[1],
            format = shape[2],
            pages = %crate::known_writes::explain(at, len),
            "texture by write (VICTORY_TEX_BY_WRITE): changed with no known writer; kept on the asking"
        );
    }
    true
}

/// Thread-µs on the texture path by the feed's trust at the time (0 off,
/// 1 on) and by part (0: the submission's refresh, 1: the list's upload
/// recording), and the µs of wall spent in each state.
static SPENT: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
static IN_STATE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static STATE_AT: AtomicU64 = AtomicU64::new(0);

fn clock_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

/// `us` of a thread spent on `part` (0: refresh, 1: upload recording).
pub(crate) fn spent(part: usize, us: u64) {
    let state = usize::from(trusted());
    SPENT[state][part].fetch_add(us, Relaxed);
    // The wall since the last call is the current state's (calls come
    // thousands of times a second; a flip is placed within a few ms).
    let now = clock_us();
    let last = STATE_AT.swap(now, Relaxed);
    if last != 0 && now > last {
        IN_STATE[state].fetch_add(now - last, Relaxed);
    }
}

/// The per-state line part: thread-ms a second of each state's wall.
fn spent_line() -> String {
    let mut s = String::new();
    for (state, name) in ["off", "on"].iter().enumerate() {
        let wall = IN_STATE[state].swap(0, Relaxed);
        let refresh = SPENT[state][0].swap(0, Relaxed);
        let upload = SPENT[state][1].swap(0, Relaxed);
        if wall == 0 {
            continue;
        }
        let per = |us: u64| us as f64 / (wall as f64 / 1e6) / 1e3;
        s += &format!(
            "; {name} ({:.1} s): refresh {:.1} thread-ms/s, upload recording {:.1} thread-ms/s",
            wall as f64 / 1e6,
            per(refresh),
            per(upload)
        );
    }
    s
}

fn tally(slot: usize, len: usize) {
    TALLY[slot][0].fetch_add(1, Relaxed);
    TALLY[slot][1].fetch_add(len as u64, Relaxed);
    let now = crate::host::coarse_ms();
    let last = LINE_AT.load(Relaxed);
    if last == 0 {
        LINE_AT.store(now, Relaxed);
        return;
    }
    if now < last + 30_000
        || LINE_AT
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let secs = (now - last) as f64 / 1000.0;
    let mut line = String::new();
    for (k, name) in NAMES.iter().enumerate() {
        let n = TALLY[k][0].swap(0, Relaxed);
        let b = TALLY[k][1].swap(0, Relaxed);
        line += &format!(
            "; {name} {:.0}/s {:.1} MB/s",
            n as f64 / secs,
            b as f64 / secs / 1e6
        );
    }
    let mut noted = String::new();
    for (k, name) in crate::known_writes::KINDS.iter().enumerate() {
        let n = crate::known_writes::NOTED[k][0].swap(0, Relaxed);
        let b = crate::known_writes::NOTED[k][1].swap(0, Relaxed);
        if n != 0 {
            noted += &format!(
                " {name} {:.0}/s {:.1} MB/s",
                n as f64 / secs,
                b as f64 / secs / 1e6
            );
        }
    }
    let vn = crate::known_writes::ALIAS_UNMAPS[0].swap(0, Relaxed);
    let vb = crate::known_writes::ALIAS_UNMAPS[1].swap(0, Relaxed);
    noted += &format!(
        " aliases of unmapped pages {:.0}/s {:.1} MB/s",
        vn as f64 / secs,
        vb as f64 / secs / 1e6
    );
    let spent = spent_line();
    tracing::info!(
        "texture by write (VICTORY_TEX_BY_WRITE) refreshes{line}; known writes:{noted}; texture path by state{spent}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The skip path's parts, one at a time, at the house's scale: ~100k
    /// pages noted, ~5,000 textures of ~22 pages. ns a call. CPU only;
    /// run behind wait-quiet.
    #[test]
    #[ignore = "benchmark: CPU only, behind wait-quiet"]
    fn skip_path_cost() {
        const PAGE: usize = 64 << 10;
        TEST_MODE.with(|m| m.set(Some(1)));
        let base = 0x7_0000_0000usize;
        for k in 0..100_000 {
            crate::known_writes::note(base + k * PAGE, PAGE, crate::known_writes::Kind::Kernel);
        }
        let seen = crate::known_writes::now();
        let textures: Vec<(usize, std::sync::Mutex<Option<Vec<(usize, usize, usize)>>>)> = (0
            ..5000)
            .map(|k| {
                (
                    base + (k * 19 % 100_000) * PAGE,
                    std::sync::Mutex::new(None),
                )
            })
            .collect();
        let n = 200_000;
        let time = |name: &str, f: &dyn Fn(usize)| {
            let t = std::time::Instant::now();
            for i in 0..n {
                f(i);
            }
            eprintln!(
                "{name:>28}: {:.0} ns a call",
                t.elapsed().as_nanos() as f64 / n as f64
            );
        };
        time("written_since_cached", &|i| {
            let (at, runs) = &textures[i % 5000];
            std::hint::black_box(crate::known_writes::written_since_cached(
                *at,
                22 * PAGE,
                seen,
                runs,
            ));
        });
        time("learned", &|i| {
            std::hint::black_box(learned(textures[i % 5000].0));
        });
        time("trusted", &|_| {
            std::hint::black_box(trusted());
        });
        time("tally", &|_| tally(4, 1 << 20));
        time("spent", &|_| spent(0, 7));
        time("before (all of it)", &|i| {
            let (at, runs) = &textures[i % 5000];
            std::hint::black_box(before(*at, 22 * PAGE, seen, true, runs));
        });
        TEST_MODE.with(|m| m.set(None));
    }
}
