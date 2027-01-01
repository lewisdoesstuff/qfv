//! When the builder does its own work: compaction copies and defrag clones.
//!
//! Neither is anything the title asked for, and both used to be recorded in
//! front of whatever builds the title gave, in the same list. A drive through
//! a dense part of the city builds 2,300 to 3,000 BLASes in 10 s, in bursts,
//! and each of them asks to be compacted a few frames later, into the next
//! burst; what compaction empties then calls for the defrag at its fastest
//! pace. So the frames that already had the most structure work got up to 128
//! compactions an *op* (several ops a frame) and 16 MB of clones on top.
//!
//! With `VICTORY_VK_RT_UPKEEP` (on; `=0` off, as before) the title's builds
//! come first in an op, the upkeep after them, and only in a frame that is
//! [calm](Upkeep::turn): one in which, as in the frame before, the title built
//! few BLASes. A frame has one kind of upkeep and a bounded amount of it. A
//! storm that goes on does not hold it off for ever ([`most_wait`]): then a
//! small share is done now and then.
//!
//! Only copies are put off. Every build and rebuild runs where the title put
//! it, and what a TLAS names is as complete as before: the structure a copy
//! would have replaced is used until there is one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vk::mem::VramPressure;

/// `VICTORY_VK_RT_UPKEEP`.
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_RT_UPKEEP", on)
}

/// `VICTORY_VK_RT_PRESSURE_GATE` (default ON; `=0` off): when VRAM pressure is
/// `Normal` AND total live BLAS footprint is under 512 MiB, skip inline
/// compaction queries/copies and defrag clones. Explicit
/// `VICTORY_VK_RT_COMPACT=1` or `VICTORY_VK_RT_DEFRAG=1` overrides this gate.
pub(super) fn pressure_gate_on() -> bool {
    crate::toggled!("VICTORY_VK_RT_PRESSURE_GATE", on)
}

const PRESSURE_GATE_BLAS_BYTES: u64 = 512 << 20;

fn blas_used_bytes(dev: &victory_vk::device::Device) -> u64 {
    victory_vk::rt::slab_fills(dev).iter().map(|s| s.used).sum()
}

/// Whether inline compaction/defrag is allowed under the VRAM pressure gate.
/// Skips whenever `blas_bytes < 512 MiB` unless VRAM is actually `Over` budget.
fn pressure_allows(pressure: VramPressure, blas_bytes: u64) -> bool {
    pressure == VramPressure::Over
        || (pressure >= VramPressure::High && blas_bytes >= PRESSURE_GATE_BLAS_BYTES)
}

pub(super) fn allow_compact(dev: &victory_vk::device::Device) -> bool {
    if !victory_vk::rt::compact_on() {
        return false;
    }
    if !pressure_gate_on() {
        return true;
    }
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FORCE.get_or_init(|| std::env::var("VICTORY_VK_RT_COMPACT").as_deref() == Ok("1")) {
        return true;
    }
    pressure_allows(victory_vk::mem::vram_pressure(), blas_used_bytes(dev))
}

pub(super) fn allow_defrag(dev: &victory_vk::device::Device) -> bool {
    if !victory_vk::rt::defrag_on() {
        return false;
    }
    if !pressure_gate_on() {
        return true;
    }
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FORCE.get_or_init(|| std::env::var("VICTORY_VK_RT_DEFRAG").as_deref() == Ok("1")) {
        return true;
    }
    pressure_allows(victory_vk::mem::vram_pressure(), blas_used_bytes(dev))
}

/// This many new BLASes in a frame, or triangles in them, make it a busy one.
const BUSY_BUILDS: u64 = 16;
const BUSY_TRIANGLES: u64 = 128 << 10;

/// Compactions waiting that no storm holds off any more: the queue drops what
/// is over 4,096, and those never get smaller.
const BACKLOG: usize = 2048;

/// What a frame may copy: structures and bytes read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Share {
    pub copies: usize,
    pub bytes: u64,
}

/// A calm frame's (about 1 ms of copies at the ~10 GB/s of an RTX 3070 Ti),
/// and one's in a storm that has gone on for [`most_wait`].
const CALM: Share = Share {
    copies: 64,
    bytes: 8 << 20,
};
const STORM: Share = Share {
    copies: 16,
    bytes: 2 << 20,
};

/// The most frames a storm holds upkeep off. Copies give memory back: a card
/// that is short of it waits less, one that already pages least. When slab
/// holes are also large (`>= 128 MiB`) under `High`/`Over`, wait even less so
/// compaction and defrag keep up during dense transitions.
fn most_wait(pressure: VramPressure, holes_big: bool) -> u64 {
    match (pressure, holes_big) {
        (VramPressure::Over, true) => 4,
        (VramPressure::Over, false) => 8,
        (VramPressure::High, true) => 8,
        (VramPressure::High, false) => 30,
        (VramPressure::Normal, _) => 90,
    }
}

/// The kinds of upkeep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Compact = 0,
    Defrag = 1,
}

/// Upkeep put off, by [`Kind`], and the builds of the busiest frame with its
/// thousands of triangles, since the last 10 s line.
pub(super) static PUT_OFF: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(super) static BUSIEST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Busy frames since then.
pub(super) static BUSY_FRAMES: AtomicU64 = AtomicU64::new(0);

/// The title's builds by frame, and the last upkeep. Frame numbers only grow,
/// but lists of two frames are recorded side by side: a late one counts for
/// the newest frame seen.
#[derive(Debug, Default)]
pub(super) struct Upkeep {
    frame: u64,
    /// New BLASes and their triangles: this frame's, the last one's.
    now: (u64, u64),
    before: (u64, u64),
    /// The first frame of the busy stretch that is still going on.
    busy_since: Option<u64>,
    /// The last frame with upkeep, and of each kind.
    last: Option<u64>,
    did: [Option<u64>; 2],
}

fn busy(n: (u64, u64)) -> bool {
    n.0 >= BUSY_BUILDS || n.1 >= BUSY_TRIANGLES
}

impl Upkeep {
    fn at(&mut self, frame: u64) {
        if frame <= self.frame {
            return;
        }
        self.before = if frame == self.frame + 1 {
            self.now
        } else {
            (0, 0)
        };
        self.now = (0, 0);
        self.frame = frame;
        if !busy(self.before) {
            self.busy_since = None;
        }
    }

    /// `builds` new BLASes of `triangles` were recorded in `frame`.
    pub(super) fn built(&mut self, frame: u64, builds: u64, triangles: u64) {
        self.at(frame);
        let was = busy(self.now);
        self.now.0 += builds;
        self.now.1 += triangles;
        if busy(self.now) {
            self.busy_since.get_or_insert(self.frame);
            if !was {
                BUSY_FRAMES.fetch_add(1, Relaxed);
            }
        }
        BUSIEST[0].fetch_max(self.now.0, Relaxed);
        BUSIEST[1].fetch_max(self.now.1 >> 10, Relaxed);
    }

    /// Whether `kind`, which has `waiting` copies to make, may make some in
    /// `frame`, and how many. The caller says so with [`Upkeep::done`] if it
    /// made any.
    #[cfg(test)]
    pub(super) fn turn(
        &mut self,
        frame: u64,
        kind: Kind,
        waiting: usize,
        pressure: VramPressure,
    ) -> Option<Share> {
        self.turn_with_holes(frame, kind, waiting, pressure, false)
    }

    pub(super) fn turn_with_holes(
        &mut self,
        frame: u64,
        kind: Kind,
        waiting: usize,
        pressure: VramPressure,
        holes_big: bool,
    ) -> Option<Share> {
        self.at(frame);
        if self.last == Some(self.frame) {
            return None;
        }
        let Some(since) = self.busy_since else {
            return Some(CALM);
        };
        if waiting > BACKLOG {
            return Some(CALM);
        }
        // Held off since the storm began, or since its last share.
        let from = self.did[kind as usize].map_or(since, |d| d.max(since));
        if self.frame - from >= most_wait(pressure, holes_big) {
            return Some(STORM);
        }
        PUT_OFF[kind as usize].fetch_add(1, Relaxed);
        None
    }

    /// `kind` recorded copies in the frame of its last [`Upkeep::turn`].
    pub(super) fn done(&mut self, kind: Kind) {
        self.last = Some(self.frame);
        self.did[kind as usize] = Some(self.frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::{Compact, Defrag};
    use VramPressure::{High, Normal, Over};

    #[test]
    fn vk_rt_upkeep_waits_for_the_burst_and_the_frame_after_it() {
        let mut u = Upkeep::default();
        assert_eq!(u.turn(10, Compact, 1, Normal), Some(CALM));
        // A few builds leave a frame calm.
        u.built(11, BUSY_BUILDS - 1, 1000);
        assert_eq!(u.turn(11, Compact, 1, Normal), Some(CALM));
        // One more, from another op of the frame, does not.
        u.built(11, 1, 0);
        assert_eq!(u.turn(11, Compact, 1, Normal), None);
        assert_eq!(u.turn(12, Defrag, 1, Normal), None);
        assert_eq!(u.turn(13, Defrag, 1, Normal), Some(CALM));
        // One BLAS of many triangles is a burst too.
        u.built(14, 1, BUSY_TRIANGLES);
        assert_eq!(u.turn(14, Compact, 1, Normal), None);
        // A list of an older frame counts for the newest.
        assert_eq!(u.turn(12, Compact, 1, Normal), None);
        assert_eq!(u.turn(20, Compact, 1, Normal), Some(CALM));
    }

    #[test]
    fn vk_rt_upkeep_is_one_kind_and_one_share_a_frame() {
        let mut u = Upkeep::default();
        assert!(u.turn(5, Compact, 1, Normal).is_some());
        // Nothing was made: the other may.
        assert!(u.turn(5, Defrag, 1, Normal).is_some());
        u.done(Defrag);
        assert_eq!(u.turn(5, Compact, 1, Normal), None);
        assert_eq!(u.turn(5, Defrag, 1, Normal), None);
        assert_eq!(u.turn(6, Compact, 1, Normal), Some(CALM));
    }

    #[test]
    fn vk_rt_upkeep_goes_on_a_little_in_a_long_storm() {
        for (pressure, wait) in [(Normal, 90), (High, 30), (Over, 8)] {
            let mut u = Upkeep::default();
            let mut at = Vec::new();
            for f in 1000..1200 {
                u.built(f, 40, 0);
                if let Some(s) = u.turn(f, Compact, 100, pressure) {
                    assert_eq!(s, STORM);
                    u.done(Compact);
                    at.push(f);
                }
            }
            let want: Vec<u64> = (1..)
                .map(|i| 1000 + i * wait)
                .take_while(|&f| f < 1200)
                .collect();
            assert_eq!(at, want, "{pressure:?}");
        }
    }

    #[test]
    fn vk_rt_upkeep_takes_a_backlog_before_it_is_dropped() {
        let mut u = Upkeep::default();
        u.built(7, 500, 0);
        assert_eq!(u.turn(7, Compact, BACKLOG, Normal), None);
        assert_eq!(u.turn(7, Compact, BACKLOG + 1, Normal), Some(CALM));
    }

    /// The wait of a new storm begins with it, however long ago the last
    /// share was.
    #[test]
    fn vk_rt_upkeep_an_old_share_does_not_let_a_new_storm_in() {
        let mut u = Upkeep::default();
        assert!(u.turn(1, Defrag, 1, Over).is_some());
        u.done(Defrag);
        u.built(5000, 100, 0);
        assert_eq!(u.turn(5000, Defrag, 1, Over), None);
        u.built(5001, 100, 0);
        assert_eq!(u.turn(5001, Defrag, 1, Over), None);
    }

    #[test]
    fn vk_rt_upkeep_waits_less_when_slab_holes_are_big() {
        for (pressure, wait) in [(Normal, 90), (High, 8), (Over, 4)] {
            let mut u = Upkeep::default();
            let mut at = Vec::new();
            for f in 1000..1120 {
                u.built(f, 40, 0);
                if let Some(s) = u.turn_with_holes(f, Compact, 100, pressure, true) {
                    assert_eq!(s, STORM);
                    u.done(Compact);
                    at.push(f);
                }
            }
            let want: Vec<u64> = (1..)
                .map(|i| 1000 + i * wait)
                .take_while(|&f| f < 1120)
                .collect();
            assert_eq!(at, want, "{pressure:?}");
        }
    }

    #[test]
    fn vk_rt_upkeep_pressure_gate_skips_small_blas_unless_over() {
        let small = 282 << 20;
        let big = 512 << 20;
        assert!(!pressure_allows(Normal, small));
        assert!(!pressure_allows(High, small));
        assert!(pressure_allows(Over, small));
        assert!(!pressure_allows(Normal, big));
        assert!(pressure_allows(High, big));
        assert!(pressure_allows(Over, big));
    }
}
