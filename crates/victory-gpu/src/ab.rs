//! Diagnostics: switches that change while the title runs, so that one run
//! measures both sides in the same scene. `VICTORY_AB=<seconds>,<switch>[,<switch>..]`:
//! every so many seconds, at a present, the next phase begins; a cycle of
//! 2^switches phases goes through every combination of them (switch n on
//! where bit n of the phase's bits is set), odd cycles in reverse. Each phase's frame times are
//! logged at its end (the frames of its first second left out). A switch
//! named here does not go by its own variable any more. `<a>+<b>` names
//! several switches that share one bit (a bundle flipped as one).
//!
//! Ported from Peppacodes/playablegames-peppa (GPL-3.0) e042b3a6
//! `crates/victory-gpu/src/ab.rs` (4137064c9 bundles), audited: it uses only
//! the environment, a mutex, the clock and the log. The line format below is
//! read by `tools/runq/measure.py` (the "A/B" table); keep it stable:
//!
//! `A/B phase <k> bits <b> on [<sw> ..]: <n> frames, wall <ms> ms/frame, median <ms>, p90 <ms>, p99 <ms>, over125 <pct>%, <d> draws a frame`
//!
//! Diagnostics and release builds both read it (release since run 712, whose
//! A/B never began); with `VICTORY_AB` unset nothing changes: one read of a
//! `OnceLock` a present, and a switch reads its own variable once.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Seconds at the start of each phase whose frames are not counted.
const SETTLE_S: f64 = 1.0;

struct Asked {
    seconds: f64,
    switches: Vec<String>,
    /// Phases set by the bench by lap (`VICTORY_BENCH_AB`), not by time.
    driven: bool,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts
        .next()?
        .parse::<f64>()
        .ok()
        .filter(|s| *s > SETTLE_S)?;
    let switches: Vec<String> = parts
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    (!switches.is_empty() && switches.len() <= 8).then_some(Asked {
        seconds,
        switches,
        driven: false,
    })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let Ok(text) = std::env::var("VICTORY_AB") else {
                return bench_driven();
            };
            let asked = parse(&text)?;
            tracing::info!(
                "A/B: every {} s, switches [{}] (first {SETTLE_S} s of each phase not counted)",
                asked.seconds,
                asked.switches.join(" ")
            );
            Some(asked)
        })
        .as_ref()
}

/// `VICTORY_BENCH_AB=<switch>[+<switch>]` with `VICTORY_BENCH` (and no
/// `VICTORY_AB`): one bit, set by the bench at each lap ([`drive`]).
fn bench_driven() -> Option<Asked> {
    std::env::var_os("VICTORY_BENCH")?;
    let switch = std::env::var("VICTORY_BENCH_AB").ok()?;
    let switch = switch.trim();
    if switch.is_empty() {
        return None;
    }
    tracing::info!("A/B by bench lap: switch [{switch}] (VICTORY_BENCH_AB)");
    Some(Asked {
        seconds: f64::INFINITY,
        switches: vec![switch.to_string()],
        driven: true,
    })
}

/// The bench sets the bits for its next lap (`VICTORY_BENCH_AB`).
pub(crate) fn drive(bits: u32) {
    if asked().is_some_and(|a| a.driven) {
        BITS.store(bits, Relaxed);
        sync_switches();
    }
}

/// Switches read outside victory-gpu, which `toggled!` cannot reach: their
/// crate gets the A/B's value whenever it may have changed (each present and
/// each lap). Wave 14A: `VICTORY_VK_MEM_CLAIMS_OPT` (victory-mem's claim);
/// also `VICTORY_VK_CONSOLE_BLOCK`, `VICTORY_VK_CONSOLE_FLUSH` and
/// `VICTORY_VK_CLEAR_FENCE` (victory-vk's barriers).
/// Not named in the A/B: nothing is set, the crate reads its environment.
fn sync_switches() {
    static CLAIMS: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *CLAIMS.get_or_init(|| bit("VICTORY_VK_MEM_CLAIMS_OPT")) {
        victory_mem::engine::set_claims_opt(on(b));
    }
    // Wave 15B: victory-mem's dense page tables.
    static DENSE: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *DENSE.get_or_init(|| bit("VICTORY_VK_MEM_DENSE_OPT")) {
        victory_mem::engine::set_dense_opt(on(b));
    }
    // Wave 23B: victory-mem's write faults and drain (read per fault/drain).
    static W23B: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *W23B.get_or_init(|| bit("VICTORY_VK_W23B_OPT")) {
        victory_mem::w23b::set_on(on(b));
    }
    // Wave 28B: the release's serial CPU (read per release, drain and arm).
    static W28B: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *W28B.get_or_init(|| bit("VICTORY_VK_W28B_REL_OPT")) {
        victory_mem::w28b::set_on(on(b));
    }
    // Wave 40-3: victory-mem's hot pre-judge (read per release).
    static HOT_PREJUDGE: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *HOT_PREJUDGE.get_or_init(|| bit("VICTORY_VK_HOT_PREJUDGE")) {
        victory_mem::engine::set_hot_prejudge(on(b));
    }
    // Wave 42-1: its parallel hash and lean kept effects (read per release).
    static HOT_PREJUDGE_PAR: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *HOT_PREJUDGE_PAR.get_or_init(|| bit("VICTORY_VK_HOT_PREJUDGE_PAR")) {
        victory_mem::engine::set_hot_prejudge_par(on(b));
    }
    static HOT_PREJUDGE_LEAN: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *HOT_PREJUDGE_LEAN.get_or_init(|| bit("VICTORY_VK_HOT_PREJUDGE_LEAN")) {
        victory_mem::engine::set_hot_prejudge_lean(on(b));
    }
    // H20: the kept effects' alias memo and the guard table's prefetching
    // hot walks (read per release).
    static HOT_FX_MEMO: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *HOT_FX_MEMO.get_or_init(|| bit("VICTORY_VK_HOT_FX_MEMO")) {
        victory_mem::engine::set_hot_fx_memo(on(b));
    }
    static HOT_PF: OnceLock<Option<u32>> = OnceLock::new();
    if let Some(b) = *HOT_PF.get_or_init(|| bit("VICTORY_VK_HOT_PF")) {
        victory_mem::guard::set_hot_pf(on(b));
    }
    // Wave 22A: victory-vk's arena resets (read per reset).
    #[cfg(feature = "vk")]
    {
        static W22A: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *W22A.get_or_init(|| bit("VICTORY_VK_W22A_OPT")) {
            victory_vk::list::w22a::set_on(on(b));
        }
        // Main 12-13: victory-vk's console-style blocking barriers (read
        // per title barrier).
        static CONSOLE_BLOCK: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *CONSOLE_BLOCK.get_or_init(|| bit("VICTORY_VK_CONSOLE_BLOCK")) {
            victory_vk::sync::set_console_block(on(b));
        }
        // Main 12-13 (Objective 1): their shader-cache flush of outstanding
        // shader writes (read per title barrier).
        static CONSOLE_FLUSH: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *CONSOLE_FLUSH.get_or_init(|| bit("VICTORY_VK_CONSOLE_FLUSH")) {
            victory_vk::sync::set_console_flush(on(b));
        }
        // Main 12-13 (Objective 1): the barrier after clears recorded
        // outside a pass, and render-target barriers naming clears (read at
        // P1 (12-22): indirect-argument visibility only before an indirect
        // call (read per barrier; what is owed when it goes off is paid).
        static EXACT_INDIRECT: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *EXACT_INDIRECT.get_or_init(|| bit("VICTORY_VK_EXACT_INDIRECT")) {
            victory_vk::list::indirect_vis::set_on(on(b));
        }
        // each list's begin and per title barrier).
        static CLEAR_FENCE: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *CLEAR_FENCE.get_or_init(|| bit("VICTORY_VK_CLEAR_FENCE")) {
            victory_vk::sync::set_clear_fence(on(b));
        }
        // H27A: victory-vk's barrier narrowing (read per barrier).
        static BARRIER_OPT: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *BARRIER_OPT.get_or_init(|| bit("VICTORY_VK_BARRIER_OPT")) {
            victory_vk::list::set_barrier_opt(on(b));
        }
        // Wave 35: victory-vk's push blocks (read per push block); the
        // descriptor sync's half reads the same switch with `toggled!`.
        static W35: OnceLock<Option<u32>> = OnceLock::new();
        if let Some(b) = *W35.get_or_init(|| bit("VICTORY_VK_W35_OPT")) {
            victory_vk::list::w35::set_on(on(b));
        }
        // Wave 36: victory-vk's switch, which victory-gpu's structure builds
        // read too (`vkrt::w36_on`): the RT barriers, TLAS sizes and drops
        // (read per op / query / retired recording) and the recorders'
        // deferred clears (read at each recording's begin).
        static W36: OnceLock<Option<u32>> = OnceLock::new();
        sync_w36(*W36.get_or_init(|| bit(W36_SWITCH)));
    }
}

/// Wave 36's switch (`VICTORY_BENCH_AB=VICTORY_VK_W36_OPT`).
#[cfg(feature = "vk")]
const W36_SWITCH: &str = "VICTORY_VK_W36_OPT";

/// Wave 36: victory-vk's switch follows bit `b` of the A/B, when the A/B
/// names it.
#[cfg(feature = "vk")]
fn sync_w36(b: Option<u32>) {
    if let Some(b) = b {
        victory_vk::w36::set_on(on(b));
    }
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that change.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    bit(switch).map(on)
}

/// The number of `switch` among those that change.
pub(crate) fn bit(switch: &str) -> Option<u32> {
    Some(position(&asked()?.switches, switch)? as u32)
}

/// Which of `switches` holds `switch`, alone or in a `<a>+<b>` bundle.
fn position(switches: &[String], switch: &str) -> Option<usize> {
    switches
        .iter()
        .position(|s| s.split('+').any(|part| part == switch))
}

/// When the first phase began, in microseconds since [`epoch`] plus one (0:
/// not yet), and the number of the phase under way: for the stats overlay,
/// which reads them (atomics, no lock) to show where the run is.
static STARTED_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHASE_NUMBER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn epoch() -> std::time::Instant {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    *EPOCH.get_or_init(std::time::Instant::now)
}

/// The switches the run flips, as `VICTORY_AB` named them (a bundle is one
/// entry, `a+b`); none unless `VICTORY_AB` is set and read.
pub(crate) fn switches() -> Option<&'static [String]> {
    Some(&asked()?.switches)
}

/// Where the run is: the phase under way, its bits (which switches are on),
/// the cycle it is in (from 0), seconds left in it, and whether it is still
/// in its first second, whose frames are not counted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Status {
    pub(crate) phase: u64,
    pub(crate) bits: u32,
    pub(crate) cycle: u64,
    pub(crate) left_s: f64,
    pub(crate) settling: bool,
}

/// [`Status`] for phase `phase` of `count` switches, `into_s` seconds into
/// a phase of `seconds`.
fn status_of(phase: u64, bits: u32, count: usize, seconds: f64, into_s: f64) -> Status {
    Status {
        phase,
        bits,
        cycle: phase >> count,
        left_s: (seconds - into_s).clamp(0.0, seconds),
        settling: into_s <= SETTLE_S,
    }
}

/// The run's phase now, from atomics and the clock; none until the first
/// present, or without `VICTORY_AB`.
pub(crate) fn status() -> Option<Status> {
    let asked = asked()?;
    let started = STARTED_US.load(Relaxed).checked_sub(1)?;
    let elapsed = epoch().elapsed().as_secs_f64() - started as f64 / 1e6;
    let phase = PHASE_NUMBER.load(Relaxed);
    let into = (elapsed - phase as f64 * asked.seconds).max(0.0);
    Some(status_of(
        phase,
        BITS.load(Relaxed),
        asked.switches.len(),
        asked.seconds,
        into,
    ))
}

/// Whether the switch of that number is on now.
pub(crate) fn on(bit: u32) -> bool {
    BITS.load(Relaxed) >> bit & 1 != 0
}

/// The bits of phase `number` with `count` switches: every combination in
/// a cycle of 2^count phases, odd cycles in reverse, so that a trend in
/// the scene (frames falling as it streams in) weighs on neither side of
/// any switch (with 0,1,2,3 alone, bit 1 is off in each cycle's first half).
fn bits_of(number: u64, count: usize) -> u32 {
    let size = 1u64 << count;
    let at = number % size;
    (if (number / size) % 2 == 1 {
        size - 1 - at
    } else {
        at
    }) as u32
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
}

/// A phase's frames: wall (mean), median, p90, p99, % over 125 ms.
#[derive(Debug, PartialEq)]
struct Summary {
    wall: f32,
    median: f32,
    p90: f32,
    p99: f32,
    over125: f32,
}

fn summary(frames: &mut [f32]) -> Summary {
    if frames.is_empty() {
        return Summary {
            wall: 0.0,
            median: 0.0,
            p90: 0.0,
            p99: 0.0,
            over125: 0.0,
        };
    }
    let n = frames.len();
    let wall = frames.iter().sum::<f32>() / n as f32;
    frames.sort_by(f32::total_cmp);
    let at = |q: usize| frames[(n * q / 100).min(n - 1)];
    let over = frames.iter().filter(|f| **f > 125.0).count();
    Summary {
        wall,
        median: frames[n / 2],
        p90: at(90),
        p99: at(99),
        over125: over as f32 * 100.0 / n as f32,
    }
}

/// The title's present is over (any thread; one at a time under the lock).
/// `change`: called when another phase begins, before any switch changes,
/// with what `switch` is and what it will be.
pub(crate) fn presented(change: impl Fn(&str, bool, bool)) {
    if asked().is_none() {
        return;
    }
    sync_switches();
    let Some(asked) = asked().filter(|a| !a.driven) else {
        return;
    };
    static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let p = phase.get_or_insert_with(|| {
        STARTED_US.store(now.duration_since(epoch()).as_micros() as u64 + 1, Relaxed);
        Phase {
            started: now,
            number: 0,
            began: now,
            last: now,
            drawn,
            frames: Vec::new(),
            draws: 0,
        }
    });
    if (now - p.began).as_secs_f64() > SETTLE_S {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / asked.seconds) as u64;
    if number == p.number {
        return;
    }
    let (was, will) = (
        bits_of(p.number, asked.switches.len()),
        bits_of(number, asked.switches.len()),
    );
    let s = summary(&mut p.frames);
    let on: Vec<&str> = asked
        .switches
        .iter()
        .enumerate()
        .filter(|(n, _)| was >> n & 1 != 0)
        .map(|(_, s)| s.as_str())
        .collect();
    tracing::info!(
        "A/B phase {} bits {was} on [{}]: {} frames, wall {:.1} ms/frame, median {:.1}, p90 {:.1}, p99 {:.1}, over125 {:.1}%, {:.0} draws a frame",
        p.number,
        on.join(" "),
        p.frames.len(),
        s.wall,
        s.median,
        s.p90,
        s.p99,
        s.over125,
        p.draws as f64 / p.frames.len().max(1) as f64
    );
    for (n, switches) in asked.switches.iter().enumerate() {
        for switch in switches.split('+') {
            change(switch, was >> n & 1 != 0, will >> n & 1 != 0);
        }
    }
    BITS.store(will, Relaxed);
    sync_switches();
    PHASE_NUMBER.store(number, Relaxed);
    (p.number, p.began, p.draws) = (number, now, 0);
    p.frames.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_and_seconds_are_read() {
        let a = parse("10, VICTORY_A,VICTORY_B").unwrap();
        assert_eq!(
            (a.seconds, a.switches),
            (10.0, vec!["VICTORY_A".to_string(), "VICTORY_B".to_string()])
        );
        assert!(parse("10").is_none());
        assert!(parse("x,VICTORY_A").is_none());
        assert!(parse("0,VICTORY_A").is_none());
        assert!(parse("1,VICTORY_A").is_none());
        assert!(parse("5,A,B,C,D,E,F,G,H,I").is_none());
        assert!(parse("5,A,B,C,D,E,F,G,H").is_some());
    }

    #[test]
    fn bundles_share_a_bit() {
        let bundle = parse("10,VICTORY_A,VICTORY_B+VICTORY_C").unwrap().switches;
        assert_eq!(bundle.len(), 2);
        assert_eq!(position(&bundle, "VICTORY_A"), Some(0));
        assert_eq!(position(&bundle, "VICTORY_B"), Some(1));
        assert_eq!(position(&bundle, "VICTORY_C"), Some(1));
        assert_eq!(position(&bundle, "VICTORY_B+VICTORY_C"), None);
        assert_eq!(position(&bundle, "VICTORY_D"), None);
        assert_eq!(pick("VICTORY_NONE_SUCH"), None);
    }

    #[test]
    fn phases_walk_every_combination() {
        let one: Vec<u32> = (0..6).map(|n| bits_of(n, 1)).collect();
        assert_eq!(one, [0, 1, 1, 0, 0, 1]);
        let two: Vec<u32> = (0..9).map(|n| bits_of(n, 2)).collect();
        assert_eq!(two, [0, 1, 2, 3, 3, 2, 1, 0, 0]);
        assert_eq!(bits_of(255, 8), 255);
        assert_eq!(bits_of(256, 8), 255);
        // Over two cycles every bit is on as long as off, and a straight
        // trend (phase number) sums the same on both sides.
        for count in 1..=3 {
            for bit in 0..count {
                let (mut on, mut off) = (0u64, 0u64);
                for n in 0..(2u64 << count) {
                    if bits_of(n, count) >> bit & 1 != 0 {
                        on += n
                    } else {
                        off += n
                    }
                }
                assert_eq!(on, off, "count {count} bit {bit}");
            }
        }
    }

    #[test]
    fn the_status_says_where_the_run_is() {
        // Two switches, phases of 20 s: phase 5 is bits 2, in cycle 1.
        let s = status_of(5, bits_of(5, 2), 2, 20.0, 7.5);
        assert_eq!(
            s,
            Status {
                phase: 5,
                bits: 2,
                cycle: 1,
                left_s: 12.5,
                settling: false
            }
        );
        // The first second of a phase is not counted.
        assert!(status_of(0, 0, 1, 20.0, 0.4).settling);
        assert!(status_of(0, 0, 1, 20.0, 1.0).settling);
        assert!(!status_of(0, 0, 1, 20.0, 1.01).settling);
        // Never negative, never more than the phase (a present late to change it).
        assert_eq!(status_of(3, 0, 1, 20.0, 20.4).left_s, 0.0);
        assert_eq!(status_of(3, 0, 1, 20.0, 0.0).left_s, 20.0);
        // Cycles: one switch, 2 phases a cycle; three, 8.
        assert_eq!(status_of(3, 0, 1, 20.0, 5.0).cycle, 1);
        assert_eq!(status_of(15, 0, 3, 20.0, 5.0).cycle, 1);
        assert_eq!(status_of(16, 0, 3, 20.0, 5.0).cycle, 2);
        // Without VICTORY_AB, nothing.
        assert!(status().is_none() && switches().is_none());
    }

    /// Wave 36: a lap A/B of `VICTORY_VK_W36_OPT` (one bit, the bench's)
    /// flips victory-vk's switch, which victory-gpu's structure builds read
    /// too; a run that does not name it leaves the switch alone.
    #[cfg(feature = "vk")]
    #[test]
    fn serial_w36_lap_ab_flips_the_victory_vk_switch() {
        let asked = vec!["VICTORY_VK_W35_OPT".to_string(), W36_SWITCH.to_string()];
        let b = position(&asked, W36_SWITCH).map(|p| p as u32);
        assert_eq!(b, Some(1));
        let (was_bits, was_on) = (BITS.load(Relaxed), victory_vk::w36::on());
        BITS.store(0b10, Relaxed);
        sync_w36(b);
        assert!(victory_vk::w36::on(), "bit set: on");
        BITS.store(0b01, Relaxed);
        sync_w36(b);
        assert!(!victory_vk::w36::on(), "bit clear: off");
        // Not named: untouched.
        sync_w36(None);
        assert!(!victory_vk::w36::on());
        victory_vk::w36::set_on(true);
        sync_w36(None);
        assert!(victory_vk::w36::on());
        BITS.store(was_bits, Relaxed);
        victory_vk::w36::set_on(was_on);
        assert_eq!(
            position(&["VICTORY_A+VICTORY_VK_W36_OPT".to_string()], W36_SWITCH),
            Some(0),
            "in a bundle"
        );
    }

    #[test]
    fn frames_are_summed_up() {
        let mut f: Vec<f32> = (1..=100).map(|n| n as f32).collect();
        f.push(200.0);
        f.reverse();
        let s = summary(&mut f);
        assert_eq!(s.median, 51.0);
        assert_eq!(s.p90, 91.0);
        assert_eq!(s.p99, 100.0);
        assert!((s.over125 - 100.0 / 101.0).abs() < 1e-4);
        assert!((s.wall - (5050.0 + 200.0) / 101.0).abs() < 1e-3);
        assert_eq!(summary(&mut []).wall, 0.0);
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]).median, 20.0);
    }
}
