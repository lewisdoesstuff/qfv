//! `VICTORY_VK_STAGING_SPARE` (on; `=0` off): the up direction's next slab is
//! made before the ones it has are full.
//!
//! **Why.** A [`StagingRing::take`] that found every slab full made one itself:
//! a 64 MiB `vkAllocateMemory` and map with the ring's lock held, on
//! `vk-pipe-submit` in the middle of a release's fills. That is 37 to 46 ms on a
//! 3070 Ti on Linux (`vk_gpu_p99_bench_slab`). What it takes on Windows has not
//! been measured; it is the likely cause of the fills' 9 to 16 ms peaks there.
//!
//! **On a thread of its own** (`VICTORY_VK_STAGING_SPARE_ASIDE`, on; `=0`: on
//! the watcher, as at first). The watcher (`vk-submit-watch`) made the spare in
//! its turn. It also wakes the title's fence waits and gives back what the card
//! is done with, so all of those stood still for as long as the slab took.
//!
//! **Sooner:** once less than a whole slab is free. It was half a slab, and a
//! surge of fills writes more than 32 MiB in the frame or two that the spare
//! takes to make. While the PC is short of memory ([`host_pressure`]) it is
//! still half a slab, where none was made at all: the trim had just given the
//! idle slabs back, and the next surge made them again in its fills. The trim
//! leaves the spare now. Its pages are touched here too: the first write to each
//! is a page fault, a third of a fill's copy time.
//!
//! **One at a time, without the lock** ([`StagingRing::spot`]). A take that
//! finds the ring full while a slab is being made waits for that one. It began
//! another, and the driver makes one after the other, so the fill waited for
//! both (91 ms here for 46). A take that makes one itself lets the ring's lock
//! go for that long, or the watcher waits with it in [`StagingRing::recycle`].

use std::sync::{Arc, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::{Direction, Grow, Inner, Slab, StagingRing, dir_index, phys_pressure, place};
use crate::device::Buf;
use crate::error::Result;

fn unless_0(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var(name).map_or(true, |v| v.trim() != "0"))
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    unless_0(&ON, "VICTORY_VK_STAGING_SPARE")
}

fn aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    unless_0(&ON, "VICTORY_VK_STAGING_SPARE_ASIDE")
}

/// After a spare could not be made, how long until the next try.
const AGAIN: Duration = Duration::from_secs(1);

/// The bytes a take finds in `slabs`.
pub(super) fn free(slabs: &[Slab]) -> u64 {
    slabs
        .iter()
        .map(|s| s.buf.size - if s.pending == 0 { 0 } else { s.used })
        .sum()
}

/// Whether `slabs` (some in use) have less than `least` bytes free in all, and
/// may grow: the bytes of the slab to make.
fn wants(slabs: &[Slab], grow: Grow, least: u64) -> Option<u64> {
    (!slabs.is_empty() && free(slabs) < least)
        .then(|| grow.next(slabs, grow.slab))
        .flatten()
}

/// Direction `.1` has a slab under way; when this goes it has not, however the
/// making ended, and whoever waits for it looks again.
struct Making<'a>(&'a StagingRing, usize);

impl Drop for Making<'_> {
    fn drop(&mut self) {
        self.0.lock().making[self.1] = false;
        self.0.made.notify_all();
    }
}

impl StagingRing {
    /// Makes a slab of `size` for `dir` without the lock, which `guard` is.
    /// Nobody else makes one meanwhile (`Inner::making` was clear).
    fn make_unlocked<'a>(
        &'a self,
        mut guard: MutexGuard<'a, Inner>,
        dir: Direction,
        size: u64,
    ) -> (Making<'a>, Result<Buf>) {
        let d = dir_index(dir);
        guard.making[d] = true;
        drop(guard);
        let making = Making(self, d);
        let made = self.make_slab(dir, size);
        (making, made)
    }

    /// Space for a piece of `len` in `dir`, as (slab, offset): in a slab there,
    /// else in a new one if `grow` allows. `Ok(None)`: the direction is at its
    /// cap. The lock is held since the space was found, not before.
    pub(super) fn spot(
        &self,
        dir: Direction,
        len: u64,
        align: u64,
        grow: Grow,
    ) -> (MutexGuard<'_, Inner>, Result<Option<(usize, u64)>>) {
        let d = dir_index(dir);
        let mut guard = self.lock();
        loop {
            if let Some(spot) = place(&mut guard.slabs[d], len, align, Instant::now()) {
                return (guard, Ok(Some(spot)));
            }
            if guard.making[d] {
                guard = (self.made.wait(guard)).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            let Some(size) = grow.next(&guard.slabs[d], len) else {
                return (guard, Ok(None));
            };
            let (making, made) = self.make_unlocked(guard, dir, size);
            let buf = match made {
                Ok(buf) => buf,
                Err(e) => {
                    drop(making);
                    return (self.lock(), Err(e));
                }
            };
            guard = self.lock();
            guard.slabs[d].push(Slab {
                buf,
                used: len,
                pending: 1,
                last: Instant::now(),
            });
            let spot = (guard.slabs[d].len() - 1, 0);
            drop(guard);
            drop(making);
            // (The piece is this take's already: the slab stays.)
            return (self.lock(), Ok(Some(spot)));
        }
    }

    /// The bytes under which the up direction gets a spare (0: it gets none).
    pub(super) fn spare_least(&self) -> u64 {
        match (on(), aside(), phys_pressure()) {
            (false, ..) | (_, false, true) => 0,
            (_, true, false) => self.slab,
            _ => self.slab / 2,
        }
    }

    /// The bytes of the up slab that will be wanted soon.
    fn spare_wanted(&self, least: u64) -> Option<u64> {
        let guard = self.lock();
        let d = dir_index(Direction::Up);
        (!guard.making[d])
            .then(|| wants(&guard.slabs[d], self.grow(Direction::Up), least))
            .flatten()
    }

    /// Makes the up direction's next slab if it will be wanted soon. `false`:
    /// it could not be made (a take meets that too, and reports it).
    fn make_spare(&self, least: u64) -> bool {
        let d = dir_index(Direction::Up);
        let guard = self.lock();
        let size = wants(&guard.slabs[d], self.grow(Direction::Up), least);
        let (false, Some(size)) = (guard.making[d], size) else {
            return true;
        };
        let (_making, made) = self.make_unlocked(guard, Direction::Up, size);
        let Ok(buf) = made else {
            return false;
        };
        for at in (0..size as usize).step_by(4096) {
            // SAFETY: inside the slab, mapped whole; nobody else has it yet.
            unsafe { buf.mapped.add(at).write_volatile(0) };
        }
        self.lock().slabs[d].push(Slab {
            buf,
            used: 0,
            pending: 0,
            last: Instant::now(),
        });
        true
    }
}

/// The watcher's part: looks at the ring at each of its turns.
#[derive(Default)]
pub(crate) struct Maker {
    /// The spare under way (`false`: it failed). Joined when this goes, so no
    /// thread holds the ring past the watcher.
    making: Option<std::thread::JoinHandle<bool>>,
    /// No try before this.
    not_before: Option<Instant>,
}

impl Maker {
    /// After a [`StagingRing::recycle`].
    pub(crate) fn turn(&mut self, ring: &Arc<StagingRing>) {
        let least = ring.spare_least();
        if least > 0 {
            self.look(ring, least, aside());
        }
    }

    fn look(&mut self, ring: &Arc<StagingRing>, least: u64, aside: bool) {
        if self.making.as_ref().is_some_and(|m| !m.is_finished()) {
            return;
        }
        if self
            .making
            .take()
            .is_some_and(|m| !m.join().unwrap_or(false))
        {
            self.not_before = Some(Instant::now() + AGAIN);
        }
        if self.not_before.is_some_and(|t| Instant::now() < t) {
            return;
        }
        if !aside {
            if !ring.make_spare(least) {
                self.not_before = Some(Instant::now() + AGAIN);
            }
            return;
        }
        if ring.spare_wanted(least).is_none() {
            return;
        }
        let ring = ring.clone();
        self.making = std::thread::Builder::new()
            .name("vk-staging".into())
            .spawn(move || {
                // Takes on `vk-pipe-submit` may wait for it, and for what the
                // driver locks meanwhile.
                crate::feed_prio::apply_shared(2);
                ring.make_spare(least)
            })
            .ok();
        if self.making.is_none() {
            self.not_before = Some(Instant::now() + AGAIN);
        }
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        if let Some(m) = self.making.take() {
            let _ = m.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;
    use ash::vk;

    const MIB: u64 = 1 << 20;

    /// The next slab is wanted while the ones there have too little free, never
    /// past the cap, and never for a ring nobody uses.
    #[test]
    fn vk_cpu_p99_a_spare_slab_is_wanted_only_when_the_others_fill() {
        let grow = Grow {
            slab: 64 * MIB,
            cap: 192 * MIB,
            max_n: 3,
        };
        let slab = |used: u64, pending: u32| Slab {
            buf: Buf {
                buffer: vk::Buffer::null(),
                memory: vk::DeviceMemory::null(),
                mapped: std::ptr::null_mut(),
                address: 0,
                size: 64 * MIB,
            },
            used: used * MIB,
            pending,
            last: Instant::now(),
        };
        let half = |s: &[Slab]| wants(s, grow, 32 * MIB);
        let whole = |s: &[Slab]| wants(s, grow, 64 * MIB);
        assert_eq!((half(&[]), whole(&[])), (None, None));
        assert_eq!(half(&[slab(30, 4)]), None);
        assert_eq!(whole(&[slab(30, 4)]), Some(64 * MIB));
        assert_eq!(half(&[slab(40, 4)]), Some(64 * MIB));
        // Full once, but nothing in it now: it starts again at its front.
        assert_eq!(whole(&[slab(64, 0)]), None);
        assert_eq!(whole(&[slab(60, 1), slab(0, 0)]), None);
        assert_eq!(whole(&[slab(60, 1), slab(10, 1)]), Some(64 * MIB));
        let full = || slab(64, 1);
        assert_eq!(whole(&[full(), full()]), Some(64 * MIB));
        assert_eq!(whole(&[full(), full(), full()]), None);
    }

    /// The spare is made on a ring that fills up, once, and the next take uses
    /// it; the look that asks for it does not wait for it.
    #[test]
    fn vk_gpu_p99_the_next_slab_is_made_ahead() {
        let Some(k) = Kit::for_test() else { return };
        for aside in [false, true] {
            let ring = Arc::new(StagingRing::new(&k.dev, MIB, 2).unwrap());
            let slabs = || ring.lock().slabs[0].len();
            let mut maker = Maker::default();
            let mut look = || {
                maker.look(&ring, MIB, aside);
                if let Some(m) = &maker.making {
                    while !m.is_finished() {
                        std::thread::yield_now();
                    }
                }
            };
            look();
            assert_eq!(slabs(), 0, "an unused ring stays empty");
            let a = ring.take(Direction::Up, 900 << 10, 16).unwrap();
            look();
            look();
            assert_eq!(slabs(), 2);
            let b = ring.take(Direction::Up, 900 << 10, 16).unwrap();
            assert_ne!(a.buffer, b.buffer);
            assert_eq!(slabs(), 2, "the take found the spare");
            look();
            assert_eq!(slabs(), 2, "at its cap");
            ring.cancel(&[a.ticket, b.ticket]);
            drop(maker);
            Arc::into_inner(ring)
                .expect("no thread has it")
                .destroy(&k.dev);
        }
        k.vvl_check().unwrap();
    }

    /// Many threads that find the ring full at once: one slab is made for all of
    /// them where one is enough, and `recycle` never waits for the making.
    #[test]
    fn vk_gpu_p99_takes_wait_for_the_slab_under_way() {
        let Some(k) = Kit::for_test() else { return };
        let ring = StagingRing::new(&k.dev, 4 * MIB, 3).unwrap();
        let a = ring.take(Direction::Up, 4 * MIB, 16).unwrap();
        let got: Vec<_> = std::thread::scope(|s| {
            let take = || ring.take(Direction::Up, MIB / 2, 16).unwrap();
            let all: Vec<_> = (0..8).map(|_| s.spawn(take)).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(ring.lock().slabs[0].len(), 2);
        assert!(got.iter().all(|g| g.buffer == got[0].buffer));
        let mut at: Vec<u64> = got.iter().map(|g| g.offset).collect();
        at.sort_unstable();
        assert_eq!(at, (0..8).map(|k| k * MIB / 2).collect::<Vec<_>>());
        // One is said to be under way: a take waits, `recycle` does not.
        let b = ring.take(Direction::Up, 4 * MIB, 16).unwrap();
        ring.lock().making[0] = true;
        std::thread::scope(|s| {
            let t = s.spawn(|| ring.take(Direction::Up, MIB, 16));
            std::thread::sleep(Duration::from_millis(20));
            assert!(!t.is_finished());
            ring.commit(&[b.ticket], victory_mem::GpuEpoch([1, 0, 0]));
            ring.recycle(victory_mem::GpuEpoch([1, 0, 0]));
            drop(Making(&ring, 0));
            assert_eq!(t.join().unwrap().unwrap().buffer, b.buffer);
        });
        let tickets: Vec<_> = got.iter().map(|g| g.ticket).chain([a.ticket]).collect();
        ring.cancel(&tickets);
        ring.destroy(&k.dev);
        k.vvl_check().unwrap();
    }

    /// A surge of fills, 48 or 24 MiB a frame of ~40 ms for 6 frames, taken 1 MiB at a
    /// time and copied: the longest frame's takes and copies on the submitting
    /// thread, and the watcher's longest turn. Release build, `--ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn vk_gpu_p99_bench_slab() {
        let Some(k) = Kit::for_test() else { return };
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        {
            let ring = StagingRing::new(&k.dev, 64 * MIB, 8).unwrap();
            let t = Instant::now();
            let s = ring.make_slab(Direction::Up, 64 * MIB).unwrap();
            println!("bench a slab of 64 MiB: {:.1} ms", ms(t));
            ring.free_slab(0, s);
            ring.destroy(&k.dev);
        }
        let src = vec![7u8; MIB as usize];
        let ways = [
            ("none", None),
            ("on the watcher", Some(false)),
            ("aside", Some(true)),
        ];
        for ((name, how), mib) in ways.iter().flat_map(|w| [(w, 48), (w, 24)]) {
            let (mut fill, mut turn) = (Vec::new(), Vec::new());
            for _ in 0..5 {
                let ring = Arc::new(StagingRing::new(&k.dev, 64 * MIB, 8).unwrap());
                let stop = std::sync::atomic::AtomicBool::new(false);
                std::thread::scope(|s| {
                    let watcher = s.spawn(|| {
                        let (mut maker, mut most) = (Maker::default(), 0f64);
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            let t = Instant::now();
                            ring.recycle(victory_mem::GpuEpoch([0; 3]));
                            if let &Some(aside) = how {
                                let least = if aside { 64 * MIB } else { 32 * MIB };
                                maker.look(&ring, least, aside);
                            }
                            most = most.max(ms(t));
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        most
                    });
                    // The game runs already: its first slab is there.
                    ring.take(Direction::Up, 1024, 16).unwrap();
                    std::thread::sleep(Duration::from_millis(100));
                    let mut most = 0f64;
                    for _ in 0..6 {
                        let t = Instant::now();
                        for _ in 0..mib {
                            let p = ring.take(Direction::Up, MIB, 16).unwrap();
                            // SAFETY: a piece of ours, `src` as long.
                            unsafe {
                                std::ptr::copy_nonoverlapping(src.as_ptr(), p.ptr, src.len())
                            };
                        }
                        most = most.max(ms(t));
                        std::thread::sleep(Duration::from_millis(35));
                    }
                    fill.push(most);
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    turn.push(watcher.join().unwrap());
                });
                Arc::into_inner(ring).unwrap().destroy(&k.dev);
            }
            fill.sort_by(f64::total_cmp);
            turn.sort_by(f64::total_cmp);
            println!(
                "bench spare {name}: longest frame's {mib} MiB {:.1} ms (p50; max {:.1}), the watcher's longest turn {:.1} ms",
                fill[2], fill[4], turn[2]
            );
        }
    }
}
