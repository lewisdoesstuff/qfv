//! The sampler's thread: its clock, its start and its end with the process.

use super::*;

// ---------------------------------------------------------------------
// The sampler's thread.
// ---------------------------------------------------------------------

/// Asks the sampler to write its last report and end; set when it has.
pub(super) static STOP: AtomicBool = AtomicBool::new(false);
pub(super) static DONE: AtomicBool = AtomicBool::new(false);
/// The sampler's thread, as a handle: to see at exit whether it still runs.
static SAMPLER: std::sync::atomic::AtomicPtr<c_void> =
    std::sync::atomic::AtomicPtr::new(null_mut());

unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

/// At process exit (registered after the loader's own exit function, so
/// run before it ends the other threads): the last report is written.
extern "C" fn at_exit() {
    STOP.store(true, Relaxed);
    let thread = SAMPLER.load(Relaxed);
    let waiting = Instant::now();
    while !DONE.load(Relaxed) && waiting.elapsed() < Duration::from_secs(10) {
        // SAFETY: the sampler's thread handle, never closed; signalled
        // when the thread is gone, however it went.
        if thread.is_null() || unsafe { WaitForSingleObject(thread, 5) } == 0 {
            break;
        }
    }
}

/// The sampler's clock: a timer of the system's finer kind, which fires
/// every period by itself where the period is whole milliseconds (a
/// sleep of a millisecond takes one and a half).
pub(super) struct Pace {
    timer: HANDLE,
    pub(super) period: Duration,
    /// The timer fires by itself; otherwise it is set before each wait,
    /// for `next`.
    pub(super) repeats: bool,
    pub(super) next: Instant,
    /// Microseconds a tick is put off by at most, and the state of the
    /// numbers that say by how much.
    pub(super) jitter: u64,
    random: u64,
}

impl Pace {
    pub(super) fn new(hz: u32, jitter: u64) -> Pace {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, SetWaitableTimer,
        };
        let hz = hz.max(1);
        let period = Duration::from_secs_f64(1.0 / f64::from(hz));
        // SAFETY: makes a timer of ours (all access), unnamed.
        let timer = unsafe {
            CreateWaitableTimerExW(
                null(),
                null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                0x1f_0003,
            )
        };
        let mut repeats = false;
        if !timer.is_null() && hz <= 1000 && 1000 % hz == 0 {
            // First in a period from now (100 ns units, negative: from
            // now), then every period (milliseconds).
            let first = -(period.as_nanos() as i64 / 100);
            // SAFETY: our timer; no completion routine.
            repeats = unsafe {
                SetWaitableTimer(timer, &first, (1000 / hz) as i32, None, null(), 0) != 0
            };
        }
        Pace {
            timer,
            period,
            repeats,
            next: Instant::now() + period,
            // Less than the period, so ticks stay in order.
            jitter: jitter.min(period.as_micros() as u64 / 2),
            random: 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// Waits for the next tick.
    ///
    /// The timer wakes us on the system's clock, and so are woken the
    /// threads that sleep: looked at then, a thread that sleeps a
    /// millisecond at a time is always just waking (a test's sleeping
    /// thread was seen out of its wait 12 % of the time; it is 0.5 %). So
    /// the look is put off by a time that differs from tick to tick,
    /// spent spinning: no timer is that fine.
    pub(super) fn wait(&mut self) {
        self.wait_for_timer();
        if self.jitter > 0 {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            let until = Instant::now() + Duration::from_micros(self.random % (self.jitter + 1));
            while Instant::now() < until {
                std::hint::spin_loop();
            }
        }
    }

    fn wait_for_timer(&mut self) {
        use windows_sys::Win32::System::Threading::{INFINITE, SetWaitableTimer};
        if self.repeats {
            // SAFETY: our timer.
            unsafe { WaitForSingleObject(self.timer, INFINITE) };
            return;
        }
        let now = Instant::now();
        if self.next > now {
            let due = -((self.next - now).as_nanos() as i64 / 100).max(1);
            // SAFETY: our timer, set to fire once and waited for.
            let set = !self.timer.is_null()
                && unsafe { SetWaitableTimer(self.timer, &due, 0, None, null(), 0) } != 0;
            if set {
                // SAFETY: our timer.
                unsafe { WaitForSingleObject(self.timer, INFINITE) };
            } else {
                std::thread::sleep(self.next - now);
            }
        }
        // A tick that came late is not made up for: the next is a period on.
        self.next = (self.next + self.period).max(Instant::now());
    }
}

/// Starts the sampler; false if its thread could not be made.
pub(super) fn start(config: Config) -> bool {
    use std::os::windows::io::IntoRawHandle;
    let says = format!(
        "profiling (VICTORY_PROFILE=1): {} looks a second at the submitting, recording and worker \
         threads, the report in {} every {:.0} s and at exit",
        config.hz,
        config.out.display(),
        config.every
    );
    match std::thread::Builder::new()
        .name("victory-profile".into())
        .spawn(move || run(config))
    {
        Ok(thread) => {
            SAMPLER.store(thread.into_raw_handle().cast(), Relaxed);
            // SAFETY: registers a function with the host CRT's exit table.
            unsafe { atexit(at_exit) };
            tracing::info!("{says}");
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, "no thread for the profiler");
            false
        }
    }
}

pub(super) fn run(config: Config) {
    // Above the threads it looks at: a late look stretches a sample, and
    // a sampler taken off its processor between suspending a thread and
    // letting it go leaves that thread standing. It sleeps most of the time.
    // SAFETY: a plain call on our own thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    let wait = |seconds: f64| {
        let until = Instant::now() + Duration::from_secs_f64(seconds);
        while Instant::now() < until && !STOP.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    wait(config.after);
    let mut pace = Pace::new(config.hz, config.jitter);
    let (every, length) = (
        Duration::from_secs_f64(config.every),
        config.length.map(Duration::from_secs_f64),
    );
    let mut sampler = Sampler::new(config);
    sampler.rescan();
    sampler.resync();
    let began = Instant::now();
    let (mut scan, mut report) = (began + SCAN, began + every);
    while !STOP.load(Relaxed) && length.is_none_or(|length| began.elapsed() < length) {
        pace.wait();
        sampler.tick();
        let now = Instant::now();
        if now >= scan {
            sampler.rescan();
            scan = now + SCAN;
        }
        if now >= report {
            sampler.write();
            report = Instant::now() + every;
        }
    }
    sampler.write();
    DONE.store(true, Relaxed);
}

/// Between two searches for threads to follow.
const SCAN: Duration = Duration::from_secs(1);

/// r1x (run 1150: the process stood still 30 s with no device loss, and
/// nothing said where): every other thread's stack now, one look each
/// (the profiler's suspend, copy and walk: nothing between a suspension and
/// its resumption takes a lock or allocates), named through dbghelp (our
/// PDB; the title's and the driver's code as module + offset). Threads are
/// named, innermost frame first, `depth` frames at most.
pub(crate) fn all_stacks(depth: usize) -> String {
    let mut config = Config::new(1, PathBuf::new());
    config.depth = depth.clamp(1, MAX_DEPTH);
    config.stack = 512 << 10;
    config.most = 4096;
    config.inline = false;
    let mut sampler = Sampler::new(config);
    // Every thread of the process but this one.
    let mut ids = Vec::new();
    let mut previous: HANDLE = null_mut();
    loop {
        let mut next = null_mut();
        // SAFETY: our own process; `previous` is null or the last pass's
        // handle, closed once passed on.
        let status = unsafe {
            let status = NtGetNextThread(
                GetCurrentProcess(),
                previous,
                THREAD_QUERY_LIMITED_INFORMATION,
                0,
                0,
                &mut next,
            );
            if !previous.is_null() {
                CloseHandle(previous);
            }
            status
        };
        if status != 0 || next.is_null() {
            break;
        }
        previous = next;
        // SAFETY: a thread handle just opened.
        let id = unsafe { GetThreadId(next) };
        if id != 0 && id != sampler.me {
            ids.push(id);
        }
    }
    for &id in &ids {
        sampler.follow(id, Role::Busy, null_mut(), None);
    }
    let mut symbols = Symbols::new(false);
    symbols.refresh();
    let mut out = String::new();
    for at in 0..sampler.threads.len() {
        let (id, name) = (sampler.threads[at].id, sampler.threads[at].name.clone());
        let _ = write!(out, "  thread {id} {name:?}:");
        let Some((got, _)) = sampler.capture(at) else {
            out.push_str(" (could not be looked at)\n");
            continue;
        };
        let (count, _, _) = sampler.walk(at, got);
        out.push('\n');
        let frames: Vec<u64> = sampler.frames[..count].to_vec();
        for address in frames {
            let r = symbols.resolve(address) as usize;
            let resolved = &symbols.resolved[r];
            let names: Vec<&str> = resolved
                .funcs
                .iter()
                .map(|&f| symbols.funcs[f as usize].name.as_str())
                .collect();
            let line = resolved
                .line
                .map(|l| format!(" ({})", symbols.lines[l as usize]))
                .unwrap_or_default();
            let _ = writeln!(out, "    {address:#x} {}{line}", names.join(" > "));
        }
    }
    for thread in &sampler.threads {
        // SAFETY: handles `follow` opened for this look.
        unsafe { CloseHandle(thread.handle) };
    }
    out
}
