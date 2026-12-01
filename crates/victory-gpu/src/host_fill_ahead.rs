//! Fills of upload memory (a constant buffer a table names, copied into
//! the list's own memory when the list is submitted) that read title memory
//! flights "may write" are no longer waited for; what the flights then
//! write is checked against them, and the first fill that read bytes a
//! flight changed afterwards turns the waiting back on for good.
//!
//! Why: a flight declares every range its shaders can store to, and the
//! title has an unordered view over the whole of its 174 MB buffer, whose
//! copy is in the card's memory. Its per-draw constants lie in the same
//! buffer, at new addresses every frame. So the first such fill of a frame
//! waited until those flights had landed: one wait a frame, 56 to 95 ms of
//! the submitting thread standing still (runs 202 and 206; 145 ms while
//! the world loaded in 208), the largest single wait of the frame. Run 208
//! looked at every one of them: 44 fills of 480 bytes, and after the wait
//! the bytes were the same 44 times.
//!
//! What it risks, and how it is bounded: a fill that reads bytes a flight
//! in the air is about to change takes the old bytes, and the lists of
//! that one submission draw with them. `wrote` sees it when the flight
//! lands (the bytes going into title memory are compared with the ones
//! there, over every fill that read ahead of them) and from then on fills
//! wait as before. `VICTORY_FILL_WAIT=1`: they wait from the start.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Fills are looked up by the 64 KiB of title memory they read.
const PIECE: usize = 1 << 16;
/// A fill is checked against flights that land this many frames after
/// it at most (flights are settled at 256 lists in the air, and by
/// every present that waits).
const KEEP: u64 = 16;

/// A flight changed bytes a fill had read ahead of it: fills wait
/// (all of them with `VICTORY_FILL_WAIT_GLOBAL=1`, as the fork did).
static WAIT: AtomicBool = AtomicBool::new(false);
/// Else only fills of the 64 KiB pieces where that happened wait: one
/// stale draw (that submission's) per such piece, not the waiting of
/// every fill for the rest of the session.
static WAITING: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

fn global() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_WAIT_GLOBAL").is_some_and(|v| v == "1"))
}
/// Since the last frame line: fills that read ahead; landings' writes
/// that touched one's piece. Since the start: fills that read bytes a
/// flight then changed.
static COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[derive(Default)]
struct Piece {
    /// The frame its old fills were last dropped in.
    pruned: u64,
    /// From, to, frame, and the number of the last submission started
    /// when it read: the flights in the air then have that number or
    /// a lower one, and only their writes can be ones it missed; and
    /// (diagnostics, up to 4 KiB) the bytes title memory held then.
    fills: Vec<(usize, usize, u64, u64, Option<std::sync::Arc<[u8]>>)>,
}

/// The lowest submission number among the flights the landing thread
/// is landing now; 0: not known (a landing by another way), and then
/// every write counts. (Run 211: a read of frame 1381 was taken for
/// missed because shaders wrote the same 80 bytes in frame 1397, in a
/// flight sent sixteen frames after it.)
static LANDING: AtomicU64 = AtomicU64::new(0);

pub(super) fn landing(first: u64) {
    LANDING.store(first, Relaxed);
}

static READ: Mutex<Option<HashMap<usize, Piece>>> = Mutex::new(None);

// At `host/fill_ahead/tests.rs`, where it was while this module was
// inline in `host.rs` (a file named by `#[path]` looks for its children
// beside it, so the path is given).
#[cfg(test)]
#[path = "host/fill_ahead/tests.rs"]
mod tests;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_WAIT").is_none_or(|v| v != "1"))
        && !WAIT.load(Relaxed)
}

/// Whether a read of `[src, src + len)` goes ahead of the flights
/// (else it waits for them).
pub(super) fn ahead(src: usize, len: usize) -> bool {
    if !on() {
        return false;
    }
    let waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(w) = waiting.as_ref() else {
        return true;
    };
    len == 0 || !(src / PIECE..=(src + len - 1) / PIECE).any(|p| w.contains(&p))
}

/// Fills read ahead in one look at the steps (`blocked_by`), noted
/// together when it is dropped, whichever way that look ends: one lock
/// and one pass instead of one per fill (`VICTORY_FILL_BATCH=0` notes
/// each at once, as before).
pub(super) struct Batch {
    count: bool,
    fills: Vec<(usize, usize)>,
}

fn batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_BATCH").is_none_or(|v| v != "0"))
}

impl Batch {
    pub(super) fn new(count: bool) -> Batch {
        Batch {
            count,
            fills: Vec::new(),
        }
    }

    pub(super) fn read(&mut self, src: usize, len: usize) {
        if !self.count {
            return;
        }
        if batch_on() {
            self.fills.push((src, len));
        } else {
            read_many(&[(src, len)]);
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        if !self.fills.is_empty() {
            read_many(&self.fills);
        }
    }
}

/// A fill reads `len` bytes at `src` ahead of flights that may write
/// them.
#[cfg(test)]
pub(super) fn read(src: usize, len: usize) {
    read_many(&[(src, len)]);
}

/// Fills, each reading `len` bytes at `src` ahead of flights that may
/// write them.
fn read_many(fills: &[(usize, usize)]) {
    if fills.iter().all(|f| f.1 == 0) {
        return;
    }
    budget!(FillAhead);
    let frame = crate::frame::current();
    let started = super::STARTED.load(Relaxed);
    // Diagnostics: what each fill read, to tell at a mismatch whether
    // the landing changed it or put back what was there before (read
    // before the lock: the landing takes it).
    #[cfg(feature = "diagnostics")]
    let bytes: Vec<Option<std::sync::Arc<[u8]>>> = fills
        .iter()
        .map(|&(src, len)| {
            (len <= 4096)
                .then(|| {
                    let mut b = vec![0u8; len];
                    super::read_into(src as *const u8, &mut b).then(|| b.into())
                })
                .flatten()
        })
        .collect();
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let map = read.get_or_insert_with(HashMap::new);
    #[allow(unused_variables)]
    for (i, &(src, len)) in fills.iter().enumerate() {
        if len == 0 {
            continue;
        }
        COUNT[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        let bytes = &bytes[i];
        #[cfg(not(feature = "diagnostics"))]
        let bytes: &Option<std::sync::Arc<[u8]>> = &None;
        for piece in src / PIECE..=(src + len - 1) / PIECE {
            let p = map.entry(piece).or_default();
            if p.pruned != frame {
                p.pruned = frame;
                p.fills.retain(|f| f.2 + KEEP >= frame);
            }
            p.fills
                .push((src, src + len, frame, started, bytes.clone()));
        }
    }
}

/// A landing is about to put `new` into title memory at `at`: bytes
/// shaders wrote, merged into the title's.
pub(crate) fn wrote(at: usize, new: &[u8]) {
    if new.is_empty() || WAIT.load(Relaxed) || !on() {
        return;
    }
    let frame = crate::frame::current();
    let landing = LANDING.load(Relaxed);
    #[allow(clippy::type_complexity)]
    let hits: Vec<(usize, usize, u64, u64, Option<std::sync::Arc<[u8]>>)> = {
        let read = READ.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = read.as_ref() else { return };
        let end = at + new.len();
        (at / PIECE..=(end - 1) / PIECE)
            .filter_map(|piece| map.get(&piece))
            .flat_map(|p| p.fills.iter().cloned())
            .filter(|f| {
                f.0 < end && f.1 > at && f.2 + KEEP >= frame && (landing == 0 || landing <= f.3)
            })
            .collect()
    };
    if hits.is_empty() {
        return;
    }
    COUNT[1].fetch_add(1, Relaxed);
    let mut now = Vec::new();
    for (from, to, read_in, started, was) in hits {
        let (a, b) = (from.max(at), to.min(at + new.len()));
        now.clear();
        now.resize(b - a, 0);
        // Title memory as it is, which is what the fill read unless the
        // title wrote it since; not there: nothing to say.
        if !super::read_into(a as *const u8, &mut now) || now[..] == new[a - at..b - at] {
            continue;
        }
        let n = COUNT[2].fetch_add(1, Relaxed) + 1;
        let first = now
            .iter()
            .zip(&new[a - at..b - at])
            .position(|(x, y)| x != y)
            .unwrap_or(0);
        #[cfg(feature = "diagnostics")]
        say_why(
            from,
            to,
            a + first,
            &was,
            &now,
            &new[a - at..b - at],
            a,
            read_in,
            started,
            landing,
        );
        #[cfg(not(feature = "diagnostics"))]
        let _ = (started, was);
        if !global() {
            // Only this fill's pieces wait from now on.
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let w = waiting.get_or_insert_with(std::collections::HashSet::new);
            let fresh = (from / PIECE..=(to - 1) / PIECE).fold(false, |f, p| w.insert(p) | f);
            if fresh {
                tracing::warn!(
                    "a fill of upload memory read {} bytes at {from:#x} in frame {read_in} ahead of a flight whose shaders                          changed them (first at {:#x}, landed in frame {frame}): the lists of that submission drew with the bytes                          from before. Fills of its 64 KiB wait for flights from here on ({n} such fills; {} pieces wait)",
                    to - from,
                    a + first,
                    w.len()
                );
            }
            continue;
        }
        if !WAIT.swap(true, Relaxed) {
            tracing::warn!(
                "a fill of upload memory read {} bytes at {from:#x} in frame {read_in} ahead of a flight whose shaders changed \
                 them (first at {:#x}, landed in frame {frame}): the lists of that submission drew with the bytes from before. \
                 Fills wait for flights again from here on, as with VICTORY_FILL_WAIT=1 ({n} such fills)",
                to - from,
                a + first
            );
        }
        return;
    }
}

/// Diagnostics: what a mismatch was. At its first differing byte, what
/// the fill read (`was`), title memory now (`now`), and what the landing
/// puts there (`new`; `now` and `new` start at `a`):
/// - `new` == what the fill read, `now` other: the title wrote the bytes
///   after the fill and the landing puts the old ones back: not a missed
///   shader write (a false positive), and the landing's merge took the
///   card's stale bytes for the shaders';
/// - `now` == what the fill read, `new` other: shaders changed bytes the
///   fill read ahead of them: a real dependency;
/// - all three differ: both wrote them.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn say_why(
    from: usize,
    to: usize,
    first: usize,
    was: &Option<std::sync::Arc<[u8]>>,
    now: &[u8],
    new: &[u8],
    a: usize,
    read_in: u64,
    started: u64,
    landing: u64,
) {
    static LINES: AtomicU64 = AtomicU64::new(0);
    if LINES.fetch_add(1, Relaxed) >= 40 {
        return;
    }
    let window = |bytes: &[u8], at: usize| -> String {
        let lo = at.saturating_sub(4);
        let hi = (at + 12).min(bytes.len());
        bytes
            .get(lo..hi)
            .map(|b| {
                b.iter()
                    .map(|x| format!("{x:02x}"))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
    };
    let (n, w) = (first - a, first - from);
    let kind = match was.as_deref() {
        None => "the fill's bytes not kept (over 4 KiB or unmapped)",
        Some(was) => {
            let (r, x, y) = (was.get(w), now.get(n), new.get(n));
            if y == r && x != r {
                "FALSE POSITIVE: the title wrote them after the fill; the landing puts the fill's (old) bytes back"
            } else if x == r && y != r {
                "REAL: shaders changed bytes the fill read ahead of them"
            } else {
                "BOTH: the title and shaders changed them"
            }
        }
    };
    tracing::info!(
        "fill mismatch: {kind}; fill {from:#x}+{:#x} read in frame {read_in} after submission {started}, landing from \
         submission {landing}; at {first:#x}: fill read {}, title now {}, landing puts {}",
        to - from,
        was.as_deref().map(|b| window(b, w)).unwrap_or_default(),
        window(now, n),
        window(new, n),
    );
}

/// With the frame line.
pub(super) fn line(frames: f64) {
    let [ahead, looked] = [0, 1].map(|i| COUNT[i].swap(0, Relaxed));
    if ahead == 0 && looked == 0 {
        return;
    }
    let kept = {
        let frame = crate::frame::current();
        let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
        read.as_mut().map_or(0, |map| {
            map.retain(|_, p| {
                p.fills.retain(|f| f.2 + KEEP >= frame);
                !p.fills.is_empty()
            });
            map.values().map(|p| p.fills.len()).sum::<usize>()
        })
    };
    tracing::info!(
        "fills of upload memory that read title memory flights may write, not waited for (VICTORY_FILL_WAIT=1 waits): {:.1} per \
         frame; {:.1} landings' writes per frame fell in the same 64 KiB as one and were compared with it; fills that read \
         bytes a flight then changed, since the start: {}{}; {kept} fills kept to check",
        ahead as f64 / frames,
        looked as f64 / frames,
        COUNT[2].load(Relaxed),
        if WAIT.load(Relaxed) {
            " (fills wait again)".to_string()
        } else {
            let w = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            match w.as_ref().map_or(0, |w| w.len()) {
                0 => String::new(),
                n => format!(" ({n} pieces of 64 KiB wait again)"),
            }
        }
    );
}
