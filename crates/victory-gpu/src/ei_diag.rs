//! `VICTORY_EI_DIAG=1` (diagnostics builds, read once): what an
//! ExecuteIndirect's argument and count ranges are when it is recorded and
//! when our line releases its submission (cpath/frame-chain-861, runs 920
//! and 924: the card hung inside a run of indirect commands with the title
//! at 3 frames in flight).
//!
//! Per indirect command: whether the host copies holding its arguments and
//! its count have shader writes pending (written on the card by a flight
//! not landed) and how many flights are in the air, at recording and at
//! release. Release is matched by range: a released submission's refresh
//! steps (host copy, title address, bytes) against the ranges recorded
//! (924 matched by list and found none: the list released is not the one
//! recorded). And which host copies the arguments live in, by how many
//! commands read them (run 924's lead: shaders that store through buffers
//! they pick by a computed index, writes the host cannot place).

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
    /// The host copy (its address), the title range.
    copy: usize,
    at: usize,
    len: usize,
    flights: u64,
    /// reaudit §3.5: who owns the range (0 other, 1 an upload block, 2 the
    /// 2-slot arena) and the title's frame counter at recording.
    owner: u8,
    frame: u32,
}

/// Owner of title memory at `address` and the title's frame counter.
fn owner(address: u64) -> (u8, u32) {
    #[cfg(not(test))]
    {
        let (owner, _, _, frame) = crate::limiter::owner_of(address);
        (owner, frame)
    }
    #[cfg(test)]
    {
        let _ = address;
        (0, 0)
    }
}

fn frame_now() -> u32 {
    #[cfg(not(test))]
    {
        crate::limiter::title_frame()
    }
    #[cfg(test)]
    {
        0
    }
}

/// By owner (other, upload block, arena) of argument and count ranges: at
/// recording; at release by title frames since recording (0, 1, 2, 3+).
static OWNERS: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];
static AGES: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];

static RECORDED: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());

/// Host copies holding arguments (and counts): title start, bytes, and how
/// many commands read them since the last line.
static COPIES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// Counts since the last line: 0 recorded, 1 released, 2/3 ranges whose
/// copy has shader writes pending at recording / at release, 4 unused,
/// 5 released while a flight was in the air, 6/7 flights in the air summed
/// at recording / at release, 8 more flights at release than at recording,
/// 9 left unmatched (dropped). gpu's join (df72ac518): 10/11 arguments
/// overlapped / covered by an unordered buffer view of a shader-visible
/// heap at recording, 12/13 the same for counts; 14-17 arguments by their
/// host copy's kind (`Shadow::kind`: in place, C4-table card copy, card
/// copy, PC copy), 18-21 of them those overlapped; 22 the unordered buffer
/// views at the last look (kept).
static C: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

/// Unordered-access buffer views in shader-visible heaps (what a shader
/// storing through a buffer picked by computed index can reach; run 924):
/// sorted by start, with the most end up to each, made again at most every
/// 500 ms (gpu, df72ac518).
struct Uavs {
    at: Option<std::time::Instant>,
    starts: Vec<u64>,
    most_end: Vec<u64>,
}

static UAVS: Mutex<Uavs> = Mutex::new(Uavs {
    at: None,
    starts: Vec::new(),
    most_end: Vec::new(),
});

/// Whether [a, b) is overlapped by an unordered view, and covered whole by one.
fn under_uav(a: u64, b: u64) -> (bool, bool) {
    let mut u = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    if u.at.is_none_or(|t| t.elapsed().as_millis() >= 500) {
        let mut v = crate::descriptor::unordered_buffer_ranges();
        v.sort_unstable();
        u.starts = v.iter().map(|r| r.0).collect();
        let mut most = 0;
        u.most_end = v
            .iter()
            .map(|r| {
                most = most.max(r.1);
                most
            })
            .collect();
        u.at = Some(std::time::Instant::now());
        C[22].store(v.len() as u64, Relaxed);
    }
    let most_before = |x: u64, inclusive: bool| {
        let n = u
            .starts
            .partition_point(|&s| if inclusive { s <= x } else { s < x });
        if n == 0 { 0 } else { u.most_end[n - 1] }
    };
    (most_before(b, false) > a, most_before(a, true) >= b)
}
static MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An indirect command recorded: its arguments (`args`, at `at`, `len`
/// bytes) and its count (4 bytes at `count_at`), if any.
/// `VICTORY_EI_DIAG=2` (cpath 11-30, the 3-frame hang (ii')): windows of
/// 30 title frames, one every 60 s, in which the first 8 indirect commands
/// of each title frame are logged with their argument (and count) offset
/// in the host copy, the title's frame counter and ours, to see a ring
/// that alternates by frame; and at each window's start, every copy
/// overlapping the argument copies seen so far and the two named ones.
fn parity_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EI_DIAG").is_some_and(|v| v == "2"))
}

/// The parity window: its start, the title frame being logged, commands
/// logged in it, title frames logged in the window, argument copies seen.
struct Parity {
    started: Option<std::time::Instant>,
    frame: u32,
    in_frame: u32,
    frames: u32,
    copies: Vec<(u64, u64)>,
}

static PARITY: Mutex<Parity> = Mutex::new(Parity {
    started: None,
    frame: u32::MAX,
    in_frame: 0,
    frames: 0,
    copies: Vec::new(),
});

fn parity(
    args: &Arc<crate::shadow::Shadow>,
    at: u64,
    len: u64,
    count: Option<(&Arc<crate::shadow::Shadow>, u64)>,
) {
    #[cfg(not(test))]
    let title = crate::limiter::title_frame();
    #[cfg(test)]
    let title = 0u32;
    let mut p = PARITY.lock().unwrap_or_else(|e| e.into_inner());
    let window_due = p.started.is_none_or(|t| t.elapsed().as_secs() >= 60);
    if window_due {
        p.started = Some(std::time::Instant::now());
        p.frames = 0;
        p.frame = u32::MAX;
        let mut ranges = p.copies.clone();
        ranges.push((0x56b3_0000, 0xae0_0000));
        ranges.push((0xd_6610_6000, 0x8000));
        ranges.sort_unstable();
        ranges.dedup();
        for (start, l) in ranges {
            let over = crate::shadow::overlapping(start, l);
            tracing::info!(
                "indirect arguments (VICTORY_EI_DIAG=2): copies overlapping {start:#x}+{l:#x}: {}: {}",
                over.len(),
                over.join("; ")
            );
        }
    }
    if p.frames > 30 {
        return;
    }
    if title != p.frame {
        p.frame = title;
        p.in_frame = 0;
        p.frames += 1;
        if p.frames > 30 {
            return;
        }
    }
    if p.in_frame >= 8 {
        return;
    }
    p.in_frame += 1;
    let (start, l) = args.span();
    if p.copies.len() < 16 && !p.copies.contains(&(start, l)) {
        p.copies.push((start, l));
    }
    let n = p.in_frame;
    drop(p);
    let counted = count.map(|(s, c)| {
        let (cs, _) = s.span();
        format!(", count at {cs:#x}+{:#x}", c - cs)
    });
    tracing::info!(
        "indirect arguments (VICTORY_EI_DIAG=2): title frame {title} (parity {}), our frame {}, command {n}: arguments at {start:#x}+{:#x} ({len} bytes) of the copy {start:#x}+{l:#x}{}; flights in the air {}",
        title & 1,
        crate::frame::current(),
        at.wrapping_sub(start),
        counted.unwrap_or_default(),
        flights()
    );
}

pub(crate) fn recorded(
    args: &Arc<crate::shadow::Shadow>,
    at: u64,
    len: u64,
    count: Option<(&Arc<crate::shadow::Shadow>, u64)>,
) {
    if parity_on() {
        parity(args, at, len, count);
    }
    let f = flights();
    C[0].fetch_add(1, Relaxed);
    C[2].fetch_add(u64::from(args.writes_pending()), Relaxed);
    C[6].fetch_add(f, Relaxed);
    MOST[0].fetch_max(f, Relaxed);
    let (over, whole) = under_uav(at, at + len.max(1));
    C[10].fetch_add(u64::from(over), Relaxed);
    C[11].fetch_add(u64::from(whole), Relaxed);
    let kind = args.kind().min(3);
    C[14 + kind].fetch_add(1, Relaxed);
    if over {
        C[18 + kind].fetch_add(1, Relaxed);
    }
    if let Some((_, count_at)) = count {
        let (over, whole) = under_uav(count_at, count_at + 4);
        C[12].fetch_add(u64::from(over), Relaxed);
        C[13].fetch_add(u64::from(whole), Relaxed);
    }
    {
        let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        let mut note = |s: &Arc<crate::shadow::Shadow>, is_count: bool| {
            let (start, len) = s.span();
            match copies.iter().position(|c| c.0 == start && c.3 == is_count) {
                Some(i) => copies[i].2 += 1,
                None if copies.len() < 4096 => copies.push((start, len, 1, is_count)),
                None => {}
            }
        };
        note(args, false);
        if let Some((c, _)) = count {
            note(c, true);
        }
    }
    let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
    if v.len() >= 1 << 17 {
        C[9].fetch_add(v.len() as u64, Relaxed);
        v.clear();
    }
    let (args_owner, frame) = owner(at);
    OWNERS[usize::from(args_owner)][0].fetch_add(1, Relaxed);
    v.push(Recorded {
        copy: Arc::as_ptr(args) as usize,
        at: at as usize,
        len: len as usize,
        flights: f,
        owner: args_owner,
        frame,
    });
    if let Some((c, count_at)) = count {
        let (count_owner, frame) = owner(count_at);
        OWNERS[usize::from(count_owner)][1].fetch_add(1, Relaxed);
        v.push(Recorded {
            copy: Arc::as_ptr(c) as usize,
            at: count_at as usize,
            len: 4,
            flights: f,
            owner: count_owner,
            frame,
        });
    }
}

/// A submission released by our line: its refresh steps (host copy, title
/// address, bytes), before they run.
pub(crate) fn released(steps: &[(Arc<crate::shadow::Shadow>, usize, usize)]) {
    if steps.is_empty() {
        return;
    }
    let f = flights();
    let mut matched: Vec<(u64, bool)> = Vec::new();
    let now_frame = frame_now();
    {
        let mut v = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
        if v.is_empty() {
            return;
        }
        let mut i = 0;
        while i < v.len() {
            let r = &v[i];
            let hit = steps.iter().find(|(s, a, l)| {
                Arc::as_ptr(s) as usize == r.copy && *a < r.at + r.len && r.at < a + l
            });
            if let Some((s, ..)) = hit {
                matched.push((r.flights, s.writes_pending()));
                let age = now_frame.wrapping_sub(r.frame).min(3) as usize;
                AGES[usize::from(r.owner)][age].fetch_add(1, Relaxed);
                v.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }
    for (at_record, pending) in matched {
        C[1].fetch_add(1, Relaxed);
        C[3].fetch_add(u64::from(pending), Relaxed);
        C[5].fetch_add(u64::from(f > 0), Relaxed);
        C[7].fetch_add(f, Relaxed);
        C[8].fetch_add(u64::from(f > at_record), Relaxed);
        MOST[1].fetch_max(f, Relaxed);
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
    let c: Vec<u64> = C
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if i == 22 {
                a.load(Relaxed)
            } else {
                a.swap(0, Relaxed)
            }
        })
        .collect();
    let avg = |sum: u64, n: u64| if n == 0 { 0.0 } else { sum as f64 / n as f64 };
    let copies = {
        let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
        copies.sort_by(|a, b| b.2.cmp(&a.2));
        let ranges: Vec<(u64, u64)> = copies.iter().take(8).map(|c| (c.0, c.1)).collect();
        let reached = crate::descriptor::buffer_slots_reaching(&ranges);
        let top: Vec<String> = copies
            .iter()
            .take(8)
            .zip(reached)
            .map(|((start, len, n, count), slots)| {
                format!(
                    "{}{start:#x}+{len:#x} x{n} (heap buffer slots reaching it: {slots})",
                    if *count { "count " } else { "" }
                )
            })
            .collect();
        copies.clear();
        top.join(", ")
    };
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let owners: Vec<String> = ["other", "upload block", "arena"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "{name}: {} args, {} counts recorded; released at title frames since 0/1/2/3+: {}/{}/{}/{}",
                take(&OWNERS[i][0]),
                take(&OWNERS[i][1]),
                take(&AGES[i][0]),
                take(&AGES[i][1]),
                take(&AGES[i][2]),
                take(&AGES[i][3]),
            )
        })
        .collect();
    tracing::info!(
        "indirect commands (VICTORY_EI_DIAG), last 2 s: {} recorded, {} ranges released; ranges whose copy has shader writes pending {} at recording, {} at release; released with a flight in the air {}; flights in the air {:.2} at recording (most {}), {:.2} at release (most {}); {} released with more flights in the air than at recording; {} dropped unmatched; under an unordered buffer view of the shader heaps ({} views): arguments overlapped {} (covered {}), counts overlapped {} (covered {}); arguments by host copy: in place {} (overlapped {}), C4-table card copy {} ({}), card copy {} ({}), PC copy {} ({}); by owner (reaudit §3.5): {}; their host copies (title start + bytes, commands): {}",
        c[0],
        c[1],
        c[2],
        c[3],
        c[5],
        avg(c[6], c[0]),
        MOST[0].swap(0, Relaxed),
        avg(c[7], c[1]),
        MOST[1].swap(0, Relaxed),
        c[8],
        c[9],
        c[22],
        c[10],
        c[11],
        c[12],
        c[13],
        c[14],
        c[18],
        c[15],
        c[19],
        c[16],
        c[20],
        c[17],
        c[21],
        owners.join("; "),
        copies,
    );
}
