//! The title's streaming thread gets a processor when a pass of it is late.
//!
//! **What the thread does.** One thread of the title takes in everything that
//! was read from the disk: it places it, makes its textures, and frees what is
//! no longer wanted. Once in each pass over that work ([`TICK`]) it also looks
//! at which textures should be sharper and asks for their levels. So a road
//! that should be sharp waits for the end of the pass before anything at all is
//! read for it.
//!
//! **What goes wrong on a PC.** The title runs the thread below normal, under
//! a dozen job threads at `THREAD_PRIORITY_HIGHEST`. On a console it finds a
//! free core all the same. On a PC with six cores there is none in a drive, and
//! the thread stands ready without a processor for most of a pass. QFV's own
//! locks add to that: they lift the thread while it holds one and put it back
//! after (`victory_mem::ceiling`), and each time it is put back, a job thread
//! takes its processor. Measured on 12-25 (5600X, 4K, daytime drive): 60 passes
//! a second with nothing to load, 5 to 15 in the drive, and the longest of each
//! lap took 1 to 3 s. Hundreds of textures waited meanwhile, with room in the
//! title's pool and nothing on its way from the disk.
//!
//! **What this does.** A pass that has taken [`LATE_MS`] goes on at the level
//! of the title's job threads, so that it gets its share of the processors, and
//! at its end the thread is back at the title's level. That is the way the
//! storage workers for late reads work, too.
//!
//! **What it costs.** The world that comes in time is drawn, and bringing it in
//! takes processor time that frames on six cores would have used
//! (`docs/title-hooks.md` has the figures). Dropped: the thread raised for as
//! long as there is anything to load, which costs more, and its mip pass alone
//! on a thread of ours, which made the slow frames slower.

use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::time::{Duration, Instant};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "stream-late",
    switch: "VICTORY_HOOK_STREAM_LATE",
    class: Class::Parity,
    what: "a late pass of the title's streaming thread goes on at its job threads' level",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// The streaming thread's own call of the pass over the mip lists, once in each
/// pass of its loop, and the function: `tick()`.
const TICK: (usize, [u8; 5]) = (0x259_324F, [0xE8, 0xAC, 0xF8, 0xC1, 0xFD]);
const TICK_FN: usize = 0x1B_2B00;

/// How long a pass may take before it is late.
const LATE_MS: u64 = 60;
/// Between two looks at the pass under way.
const LOOK: Duration = Duration::from_millis(8);
/// `THREAD_PRIORITY_HIGHEST`, the title's job threads' level.
const RAISED: i32 = 2;

/// The thread, and the pass it is in.
struct Streamer<T: Level> {
    level: T,
    /// When the pass began (µs; 0: none yet).
    began: AtomicU64,
    raised: AtomicBool,
    /// The title's level for the thread, as read at the end of a pass.
    own: AtomicI32,
}

/// A thread's level, as Windows has it.
trait Level {
    fn get(&self) -> Option<i32>;
    fn set(&self, level: i32) -> bool;
}

impl<T: Level> Streamer<T> {
    fn new(level: T) -> Self {
        let own = level.get().unwrap_or(RAISED);
        Streamer {
            level,
            began: AtomicU64::new(0),
            raised: AtomicBool::new(false),
            own: AtomicI32::new(own),
        }
    }

    /// On the thread: a pass ended, and the next one begins `now`. How long
    /// it took, and whether it was raised.
    fn next(&self, now: u64) -> (u64, bool) {
        let began = self.began.swap(now, SeqCst);
        let raised = self.raised.swap(false, SeqCst);
        if raised {
            self.back();
        } else if let Some(l) = self.level.get() {
            self.own.store(l, SeqCst);
        }
        (
            if began == 0 {
                0
            } else {
                now.saturating_sub(began)
            },
            raised,
        )
    }

    /// The title's level again, unless the title has set another meanwhile.
    fn back(&self) {
        if self.level.get() == Some(RAISED) {
            self.level.set(self.own.load(SeqCst));
        }
    }

    /// On the watching thread: raises the thread if its pass is `late` µs old.
    fn look(&self, now: u64, late: u64) -> bool {
        let began = self.began.load(SeqCst);
        if began == 0
            || now.saturating_sub(began) < late
            || self.own.load(SeqCst) >= RAISED
            || self.raised.swap(true, SeqCst)
        {
            return false;
        }
        if !self.level.set(RAISED) {
            self.raised.store(false, SeqCst);
            return false;
        }
        if self.began.load(SeqCst) != began {
            // The pass ended just now, perhaps before the level was set.
            self.raised.store(false, SeqCst);
            self.back();
            return false;
        }
        true
    }
}

/// Upper edges (ms) of the passes' buckets; one more beyond the last.
const EDGES_MS: [u64; 9] = [4, 8, 16, 33, 66, 133, 266, 533, 1066];

/// Passes since the last line.
struct Passes {
    buckets: [AtomicU64; EDGES_MS.len() + 1],
    us: AtomicU64,
    /// The sum of the squares (ms²): a texture that is wanted at any time
    /// waits half of this over the time for the end of the pass.
    square: AtomicU64,
    most: AtomicU64,
    raised: AtomicU32,
}

static PASSES: Passes = Passes::new();

impl Passes {
    const fn new() -> Passes {
        Passes {
            buckets: [const { AtomicU64::new(0) }; EDGES_MS.len() + 1],
            us: AtomicU64::new(0),
            square: AtomicU64::new(0),
            most: AtomicU64::new(0),
            raised: AtomicU32::new(0),
        }
    }

    fn add(&self, us: u64, raised: bool) {
        let at = EDGES_MS.partition_point(|e| *e <= us / 1000);
        self.buckets[at].fetch_add(1, Relaxed);
        self.us.fetch_add(us, Relaxed);
        self.square
            .fetch_add((us / 100) * (us / 100) / 100, Relaxed);
        self.most.fetch_max(us, Relaxed);
        self.raised.fetch_add(u32::from(raised), Relaxed);
    }

    /// The figures, which then start again.
    fn take(&self) -> String {
        let n: Vec<u64> = self.buckets.iter().map(|b| b.swap(0, Relaxed)).collect();
        let all: u64 = n.iter().sum();
        let ms = self.us.swap(0, Relaxed) as f64 / 1000.0;
        let square = self.square.swap(0, Relaxed) as f64;
        let most = self.most.swap(0, Relaxed) / 1000;
        let raised = self.raised.swap(0, Relaxed);
        if all == 0 || ms == 0.0 {
            return "no pass".into();
        }
        let edge = |pct: u64| {
            let mut seen = 0;
            let at = n.iter().position(|c| {
                seen += c;
                seen * 100 >= all * pct
            });
            match at.and_then(|i| EDGES_MS.get(i)) {
                Some(e) => format!("<={e}"),
                None => format!(">{}", EDGES_MS[EDGES_MS.len() - 1]),
            }
        };
        format!(
            "passes={all} mean/p50/p90/max={:.1}/{}/{}/{most} ms, late and raised={raised}, a texture waits {:.0} ms",
            ms / all as f64,
            edge(50),
            edge(90),
            square / ms / 2.0
        )
    }
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    let hook = tick as *const () as usize;
    d.retarget("the streaming thread's mip pass", TICK.0, TICK.1, hook)?;
    Ok(format!("after {LATE_MS} ms"))
}

fn report() -> String {
    PASSES.take()
}

fn micros() -> u64 {
    static BEGAN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    // Never 0, which is "no pass".
    BEGAN.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

/// In place of the streaming thread's call of `tick()`: runs it, and ends the
/// pass.
extern "win64" fn tick() {
    // SAFETY: the title's own function, called as it was called here.
    let run: extern "win64" fn() = unsafe { std::mem::transmute(title(TICK_FN)) };
    run();
    static THREAD: std::sync::OnceLock<Option<Streamer<os::Thread>>> = std::sync::OnceLock::new();
    let Some(s) = THREAD.get_or_init(|| Some(Streamer::new(os::Thread::this()?))) else {
        return;
    };
    let (took, raised) = s.next(micros());
    if took != 0 {
        PASSES.add(took, raised);
    }
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("stream-late".into())
            .spawn(move || {
                os::watch_level();
                loop {
                    std::thread::sleep(LOOK);
                    if LIVE.load(Relaxed) {
                        s.look(micros(), LATE_MS * 1000);
                    }
                }
            });
    });
}

#[cfg(windows)]
mod os {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, GetThreadPriority, OpenThread, SetThreadPriority,
        THREAD_PRIORITY_TIME_CRITICAL, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION,
    };

    /// A handle of a thread that lives as long as the title; never closed.
    pub struct Thread(usize);

    impl Thread {
        /// The calling thread.
        pub fn this() -> Option<Thread> {
            // SAFETY: opens the calling thread by its number.
            let h = unsafe {
                OpenThread(
                    THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION,
                    0,
                    GetCurrentThreadId(),
                )
            };
            (!h.is_null()).then_some(Thread(h as usize))
        }
    }

    impl super::Level for Thread {
        fn get(&self) -> Option<i32> {
            // SAFETY: an open thread handle.
            let p = unsafe { GetThreadPriority(self.0 as _) };
            // `THREAD_PRIORITY_ERROR_RETURN`.
            (p != i32::MAX).then_some(p)
        }

        fn set(&self, level: i32) -> bool {
            // SAFETY: as above.
            unsafe { SetThreadPriority(self.0 as _, level) != 0 }
        }
    }

    /// The watching thread sleeps nearly always, and has to run when no
    /// processor is free.
    pub fn watch_level() {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    }
}

/// Elsewhere there is no title to stream.
#[cfg(not(windows))]
mod os {
    pub struct Thread;

    impl Thread {
        pub fn this() -> Option<Thread> {
            None
        }
    }

    impl super::Level for Thread {
        fn get(&self) -> Option<i32> {
            None
        }

        fn set(&self, _: i32) -> bool {
            false
        }
    }

    pub fn watch_level() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level that is only a number; `on_set` runs once inside a `set`.
    struct Fake(AtomicI32);

    impl Level for Fake {
        fn get(&self) -> Option<i32> {
            Some(self.0.load(Relaxed))
        }

        fn set(&self, level: i32) -> bool {
            self.0.store(level, Relaxed);
            true
        }
    }

    fn streamer(level: i32) -> Streamer<Fake> {
        Streamer::new(Fake(AtomicI32::new(level)))
    }

    #[test]
    fn a_late_pass_is_raised_once_and_its_end_puts_the_level_back() {
        let s = streamer(-1);
        assert!(!s.look(900_000, 60_000), "no pass yet");
        assert_eq!(s.next(1_000_000), (0, false));
        assert!(!s.look(1_059_999, 60_000));
        assert!(s.look(1_060_000, 60_000));
        assert_eq!(s.level.get(), Some(RAISED));
        assert!(!s.look(1_070_000, 60_000), "raised already");
        assert_eq!(s.next(1_100_000), (100_000, true));
        assert_eq!(s.level.get(), Some(-1));
        assert!(!s.look(1_120_000, 60_000), "a new pass");
        assert_eq!(s.next(1_130_000), (30_000, false));
    }

    #[test]
    fn a_level_the_title_sets_stays_and_a_high_thread_is_left_alone() {
        let s = streamer(-1);
        s.next(1);
        assert!(s.look(100_000, 60_000));
        s.level.set(1);
        s.next(110_000);
        assert_eq!(s.level.get(), Some(1), "the title's");
        s.next(120_000);
        assert!(s.look(200_000, 60_000));
        s.next(210_000);
        assert_eq!(s.level.get(), Some(1), "and the one it goes back to");
        let s = streamer(RAISED);
        s.next(1);
        assert!(!s.look(900_000, 60_000));
    }

    #[test]
    fn a_pass_that_ends_while_it_is_raised_leaves_no_raised_thread() {
        // The pass ends at the worst moment: inside `set`.
        struct Ends(AtomicI32, std::cell::Cell<*const Streamer<Ends>>);
        impl Level for Ends {
            fn get(&self) -> Option<i32> {
                Some(self.0.load(Relaxed))
            }
            fn set(&self, level: i32) -> bool {
                let s = self.1.replace(std::ptr::null());
                if level == RAISED && !s.is_null() {
                    // SAFETY: the streamer that holds this level, alive.
                    let _ = unsafe { &*s }.next(500_000);
                }
                self.0.store(level, Relaxed);
                true
            }
        }
        let s = Streamer::new(Ends(
            AtomicI32::new(-1),
            std::cell::Cell::new(std::ptr::null()),
        ));
        s.next(1);
        s.level.1.set(&raw const s);
        assert!(!s.look(400_000, 60_000));
        assert_eq!(s.level.get(), Some(-1));
        assert!(!s.raised.load(Relaxed));
    }

    #[test]
    fn the_figures_are_of_the_passes_since_the_last_line() {
        let p = Passes::new();
        assert_eq!(p.take(), "no pass");
        for _ in 0..9 {
            p.add(10_000, false);
        }
        p.add(910_000, true);
        // 90 ms in short passes and 910 in one: 414.5, to the even one.
        assert_eq!(
            p.take(),
            "passes=10 mean/p50/p90/max=100.0/<=16/<=16/910 ms, late and raised=1, a texture waits 414 ms"
        );
        assert_eq!(p.take(), "no pass");
    }
}
