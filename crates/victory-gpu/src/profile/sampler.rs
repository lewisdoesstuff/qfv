//! The threads followed and their stacks taken at each tick.

use super::*;

// ---------------------------------------------------------------------
// Looking at a thread.
// ---------------------------------------------------------------------

/// `GetThreadContext` and `RtlVirtualUnwind` want the context 16-byte
/// aligned, and windows-sys declares it without that alignment.
#[repr(C, align(16))]
pub(super) struct Aligned(pub(super) CONTEXT);

/// Zeroed bytes kept after the room for a stack's copy: what a frame's
/// unwinding reads past the copied part (a frame cut by the limit, a
/// return address that was none) is read from here.
pub(super) const SLACK: usize = 2 << 20;
/// Copied of a stack that is not the thread's own (a fiber's) at most.
pub(super) const FOREIGN: usize = 32 << 10;
/// What a thread needs open for [`Sampler::capture`], and to be asked
/// whether it has ended (`SYNCHRONIZE`).
pub(super) const ACCESS: u32 =
    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION | 0x0010_0000;
/// Microseconds of processor time a waiting thread is taken to use at
/// most for being suspended and resumed (the kernel wakes it for both):
/// about 6 were measured. A thread that used no more since a look that
/// suspended it has not left its wait.
const SETTLING_US: f64 = 30.0;
/// The share of a suspension, as we time it (from asking for it to having
/// let go), that the thread really stands still: the rest is the kernel
/// reaching the thread and returning to us. Measured with threads whose
/// work is counted, eight of them always running: about 20 us of work
/// lost a look (1.8 to 2.1 % at 960 looks a second) for 25 to 28 us held.
const STOOD: f64 = 0.8;
/// A suspension counted as no longer than this in a thread's running
/// average (nanoseconds): the long ones are a thread that was not on a
/// processor when we asked, which costs it nothing.
const COST_MOST: f64 = 250_000.0;

pub(super) struct Thread {
    pub(super) id: u32,
    pub(super) handle: HANDLE,
    pub(super) name: String,
    /// Where it started: what a thread without a name is told by.
    pub(super) start: u64,
    pub(super) role: Role,
    /// Its stack's reservation: a stack pointer inside is the thread's own.
    pub(super) low: usize,
    pub(super) high: usize,
    /// Its cycle counter at the last look, the node of that look, and
    /// whether the thread was suspended for it.
    pub(super) cycles: u64,
    pub(super) last: Option<u32>,
    pub(super) stood: bool,
    /// It is looked at every `every` ticks ([`Config::budget`]), next in
    /// `turn` ticks; `owed` is the time since its last look
    /// (microseconds), `cost` what a suspension of it takes (nanoseconds,
    /// a running average).
    pub(super) every: u32,
    pub(super) turn: u32,
    pub(super) owed: u64,
    pub(super) cost: f64,
    /// Bytes of its stack copied at a look; 0: all of it. Less once a
    /// walk has shown how many the kept frames take.
    pub(super) want: usize,
    pub(super) tree: Tree,
    /// With [`Config::long_us`]: the samples of the frame under way (node,
    /// wall and processor microseconds), counted when it is presented.
    pub(super) pending: Vec<(u32, u64, u64)>,
    /// Still running, as of the last [`Sampler::rescan`].
    pub(super) alive: bool,
    pub(super) round: u64,
    /// Looks: all, those answered without suspending it, those that
    /// failed, and those whose stack did not reach its first frame.
    pub(super) looks: u64,
    pub(super) reused: u64,
    pub(super) missed: u64,
    pub(super) cut: u64,
}

/// A thread with no role, watched for how busy it is.
pub(super) struct Other {
    pub(super) handle: HANDLE,
    pub(super) cycles: u64,
    pub(super) name: String,
    pub(super) round: u64,
}

pub(super) struct Sampler {
    pub(super) config: Config,
    pub(super) me: u32,
    pub(super) threads: Vec<Thread>,
    others: FastMap<u32, Other>,
    pub(super) round: u64,
    scanned: Instant,
    pub(super) context: Box<Aligned>,
    /// The copy of a stack: `config.stack + 16` bytes, then [`SLACK`].
    pub(super) copy: *mut u8,
    pub(super) room: usize,
    /// How far the copy has bytes that are not zero.
    pub(super) dirty: usize,
    pub(super) frames: [u64; MAX_DEPTH],
    /// Cycles of the processor's counter per microsecond.
    cycles_per_us: f64,
    /// The cycles a waiting thread uses at most to be suspended and let
    /// go again ([`SETTLING_US`]).
    settling: u64,
    pub(super) clock: Instant,
    /// The count of frames presented ([`FRAMES`]; a test's own).
    pub(super) presents: &'static AtomicU64,
    /// The last tick, on `clock`, and the frame count then.
    pub(super) last: Duration,
    frames_then: u64,
    /// Since the start: ticks, late ones, microseconds they stand for,
    /// frames presented meanwhile.
    pub(super) ticks: u64,
    pub(super) late: u64,
    pub(super) wall: u64,
    pub(super) presented: u64,
    /// With [`Config::long_us`]: when the frame under way began (on
    /// `clock`) and the wall time of its ticks so far; the long frames
    /// presented and their wall time.
    pub(super) frame_began: Duration,
    pub(super) frame_wall: u64,
    pub(super) presented_long: u64,
    pub(super) wall_long: u64,
    /// Suspensions: how many, their time together and the longest
    /// (nanoseconds), and how many by length ([`held_class`]).
    pub(super) held: u64,
    pub(super) held_ns: u64,
    pub(super) held_longest: u64,
    pub(super) held_by: [u64; 256],
    pub(super) nodes: usize,
    pub(super) symbols: Option<Symbols>,
}
impl Sampler {
    pub(super) fn new(config: Config) -> Sampler {
        let room = config.stack + 16 + SLACK;
        // SAFETY: fresh zeroed memory of ours, kept for the process's life.
        let copy = unsafe { VirtualAlloc(null(), room, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!copy.is_null(), "no memory for the profiler's stack copy");
        let clock = Instant::now();
        let cycles_per_us = cycles_per_us();
        // SAFETY: a zeroed CONTEXT is valid.
        let context = Box::new(Aligned(unsafe { std::mem::zeroed() }));
        Sampler {
            config,
            // SAFETY: a plain query.
            me: unsafe { GetCurrentThreadId() },
            threads: Vec::new(),
            others: FastMap::default(),
            round: 0,
            scanned: clock,
            context,
            copy: copy.cast(),
            room,
            dirty: 0,
            frames: [0; MAX_DEPTH],
            cycles_per_us,
            settling: (SETTLING_US * cycles_per_us) as u64,
            clock,
            presents: &FRAMES,
            last: clock.elapsed(),
            frames_then: FRAMES.load(Relaxed),
            ticks: 0,
            late: 0,
            wall: 0,
            presented: 0,
            frame_began: clock.elapsed(),
            frame_wall: 0,
            presented_long: 0,
            wall_long: 0,
            held: 0,
            held_ns: 0,
            held_longest: 0,
            held_by: [0; 256],
            nodes: 0,
            symbols: None,
        }
    }

    /// The time under which `share` of the suspensions stayed, in
    /// microseconds (to a quarter of a power of two).
    pub(super) fn held_within(&self, share: f64) -> f64 {
        let mut left = (self.held as f64 * share) as u64;
        for (class, &count) in self.held_by.iter().enumerate() {
            if count > left {
                // The class's upper end: its lower end as [`held_class`]
                // gives it, plus its width.
                let (bits, quarter) = (class / 4, class as u64 % 4);
                let under = if bits < 2 {
                    class as u64 + 1
                } else {
                    (5 + quarter) << (bits - 2)
                };
                return under as f64 / 1000.0;
            }
            left -= count;
        }
        self.held_longest as f64 / 1000.0
    }

    /// `presents` frames were presented since the last tick (`now` on
    /// `clock`): the samples since the last one go to the long frames' counts
    /// if one frame took [`Config::long_us`] or more, else to the others'.
    /// (Several presents within a tick are short frames.)
    pub(super) fn boundary(&mut self, now: Duration, presents: u64) {
        let took = now.saturating_sub(self.frame_began).as_micros() as u64;
        self.frame_began = now;
        let long = presents == 1 && self.config.long_us.is_some_and(|at| took >= at);
        let wall = std::mem::take(&mut self.frame_wall);
        if long {
            self.presented_long += 1;
            self.wall_long += wall;
        } else {
            self.presented += presents;
            self.wall += wall;
        }
        for thread in &mut self.threads {
            for (node, wall, cpu) in thread.pending.drain(..) {
                let node = &mut thread.tree.nodes[node as usize];
                if long {
                    node.long.0 += wall;
                    node.long.1 += cpu;
                    node.long.2 += 1;
                } else {
                    node.wall += wall;
                    node.cpu += cpu;
                    node.hits += 1;
                }
            }
        }
    }

    /// Swaps the long frames' counts with the others' (a report of the
    /// long frames is written between two swaps).
    pub(super) fn swap_long(&mut self) {
        for thread in &mut self.threads {
            for node in &mut thread.tree.nodes {
                let (wall, cpu, hits) = node.long;
                node.long = (node.wall, node.cpu, node.hits);
                (node.wall, node.cpu, node.hits) = (wall, cpu, hits);
            }
        }
        std::mem::swap(&mut self.presented, &mut self.presented_long);
        std::mem::swap(&mut self.wall, &mut self.wall_long);
    }

    /// Time that passed while the sampler did something else (a report) is
    /// nobody's: the next tick counts from now.
    pub(super) fn resync(&mut self) {
        let now = self.clock.elapsed();
        let frames = self.presents.load(Relaxed);
        // A frame presented meanwhile still ends the one under way.
        let new = frames.saturating_sub(self.frames_then);
        if self.config.long_us.is_some() && new > 0 {
            self.boundary(now, new);
        }
        self.last = now;
        self.frames_then = frames;
    }

    /// One look at every followed thread.
    pub(super) fn tick(&mut self) {
        let now = self.clock.elapsed();
        let passed = now.saturating_sub(self.last).as_micros() as u64;
        self.last = now;
        let period = 1_000_000 / u64::from(self.config.hz.max(1));
        // A stall of ours is not the threads' time.
        let weight = passed.min(20 * period);
        self.late += u64::from(passed > 2 * period);
        let frames = self.presents.load(Relaxed);
        let new = frames.saturating_sub(self.frames_then);
        self.frames_then = frames;
        self.ticks += 1;
        if self.config.long_us.is_some() {
            // The ticks before this one fell in the frame just presented.
            if new > 0 {
                self.boundary(now, new);
            }
            self.frame_wall += weight;
        } else {
            self.presented += new;
            self.wall += weight;
        }
        for at in 0..self.threads.len() {
            let thread = &mut self.threads[at];
            if !thread.alive {
                continue;
            }
            // A thread looked at every few ticks: its look stands for all
            // the time since its last one.
            thread.owed += weight;
            thread.turn = thread.turn.saturating_sub(1);
            if thread.turn == 0 {
                thread.turn = thread.every;
                let weight = std::mem::take(&mut thread.owed);
                self.look(at, weight);
            }
        }
    }

    fn look(&mut self, at: usize, weight: u64) {
        let reuse = self.config.reuse;
        let thread = &mut self.threads[at];
        thread.looks += 1;
        let mut cycles = 0;
        // SAFETY: a thread handle of ours and a valid out pointer.
        if unsafe { QueryThreadCycleTime(thread.handle, &mut cycles) } == 0 {
            thread.missed += 1;
            return;
        }
        let ran = cycles.saturating_sub(thread.cycles);
        thread.cycles = cycles;
        // It has not run since the last look: it is where it was. A
        // thread that was suspended for that look ran to be suspended and
        // let go, which is not running its own code.
        let still = ran == 0 || thread.stood && ran <= self.settling;
        let last = thread.last;
        let node = match last {
            Some(node) if still && reuse => {
                thread.reused += 1;
                thread.stood = false;
                node
            }
            _ => {
                let Some((got, held)) = self.capture(at) else {
                    self.threads[at].missed += 1;
                    self.threads[at].last = None;
                    return;
                };
                let (frames, whole, used) = self.walk(at, got);
                let room = self.nodes < MOST_NODES;
                let (hz, budget) = (f64::from(self.config.hz), self.config.budget);
                let deep = frames >= self.config.depth.min(MAX_DEPTH);
                let thread = &mut self.threads[at];
                thread.stood = true;
                // The kept frames took `used` bytes: that and a quarter more
                // next time. A walk that ran out of copy first: all again.
                thread.want = if deep { used + used / 4 + 1024 } else { 0 };
                // What a look costs the thread: about [`STOOD`] of the time we
                // hold it (the rest is the kernel reaching it). Over the
                // budget, it is looked at less often.
                let held = (held as f64).min(COST_MOST);
                thread.cost = if thread.cost == 0.0 {
                    held
                } else {
                    thread.cost + (held - thread.cost) / 16.0
                };
                thread.every = if budget > 0.0 {
                    (STOOD * thread.cost * hz / 1e9 / budget)
                        .ceil()
                        .clamp(1.0, 32.0) as u32
                } else {
                    1
                };
                let before = thread.tree.nodes.len();
                let node = thread.tree.place(&self.frames[..frames], whole, room);
                self.nodes += thread.tree.nodes.len() - before;
                thread.cut += u64::from(!whole);
                node
            }
        };
        let cpu = ((ran as f64 / self.cycles_per_us) as u64).min(weight);
        let split = self.config.long_us.is_some();
        let thread = &mut self.threads[at];
        thread.last = Some(node);
        if split {
            thread.pending.push((node, weight, cpu));
            return;
        }
        let node = &mut thread.tree.nodes[node as usize];
        node.wall += weight;
        node.cpu += cpu;
        node.hits += 1;
    }

    /// Finds the threads to follow: those the hooks have seen, those with
    /// a name of ours, and the busiest of the rest; and notes the ones
    /// that ended.
    pub(super) fn rescan(&mut self) {
        let passed = self.scanned.elapsed();
        self.scanned = Instant::now();
        self.round += 1;
        let wanted = self.config.roles;
        for known in &KNOWN_THREADS {
            let id = known.thread.load(Relaxed);
            if id == 0 || id == self.me {
                continue;
            }
            let role = if known.seen[Seen::Submit as usize].load(Relaxed) >= SUBMITS {
                Role::Submit
            } else if known.seen[Seen::Record as usize].load(Relaxed) >= LIST_CALLS {
                Role::Record
            } else {
                continue;
            };
            if wanted[role as usize] {
                self.follow(id, role, null_mut(), None);
            }
        }
        // Every thread of the process: (cycles since the last scan, id) of
        // those with no role.
        let mut busy: Vec<(u64, u32)> = Vec::new();
        let mut previous: HANDLE = null_mut();
        loop {
            let mut next = null_mut();
            // SAFETY: our own process; `previous` is null or a thread
            // handle the last pass gave us, closed once passed on.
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
            if id == 0 || id == self.me {
                continue;
            }
            if let Some(thread) = self.threads.iter_mut().find(|t| t.alive && t.id == id) {
                thread.round = self.round;
                continue;
            }
            let round = self.round;
            let other = match self.others.entry(id) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    // SAFETY: opens a thread of this process by its id.
                    let handle = unsafe { OpenThread(ACCESS, 0, id) };
                    if handle.is_null() {
                        continue;
                    }
                    let mut cycles = 0;
                    // SAFETY: a thread handle of ours, a valid out pointer.
                    unsafe { QueryThreadCycleTime(handle, &mut cycles) };
                    v.insert(Other {
                        handle,
                        cycles,
                        name: String::new(),
                        round,
                    })
                }
            };
            other.round = round;
            if other.name.is_empty() {
                other.name = thread_name(other.handle);
            }
            if other.name == "victory-profile" {
                continue;
            }
            // SAFETY: a thread handle of ours, opened with `SYNCHRONIZE`.
            if unsafe { WaitForSingleObject(other.handle, 0) } == 0 {
                continue;
            }
            if let Some(role) = Role::of_name(&other.name) {
                if wanted[role as usize]
                    && let Some(other) = self.others.remove(&id)
                {
                    self.follow(id, role, other.handle, Some(other.name));
                }
                continue;
            }
            let mut cycles = 0;
            // SAFETY: a thread handle of ours and a valid out pointer.
            unsafe { QueryThreadCycleTime(other.handle, &mut cycles) };
            busy.push((cycles.saturating_sub(other.cycles), id));
            other.cycles = cycles;
        }
        // Threads that ended: no longer looked at; what was sampled stays.
        // (A thread we hold a handle to is still listed after its end.)
        let round = self.round;
        // SAFETY: a thread handle of ours, opened with `SYNCHRONIZE`.
        let ended = |handle: HANDLE| unsafe { WaitForSingleObject(handle, 0) } == 0;
        for thread in self
            .threads
            .iter_mut()
            .filter(|t| t.alive && (t.round != round || ended(t.handle)))
        {
            thread.alive = false;
            // SAFETY: ours.
            unsafe { CloseHandle(thread.handle) };
            thread.handle = null_mut();
            for known in &KNOWN_THREADS {
                let _ = known
                    .thread
                    .compare_exchange(thread.id, 0, Relaxed, Relaxed);
            }
        }
        self.others.retain(|_, other| {
            let gone = other.round != round || ended(other.handle);
            if gone {
                // SAFETY: ours.
                unsafe { CloseHandle(other.handle) };
            }
            !gone
        });
        // The busiest of the rest: a quarter of a processor or more.
        if wanted[Role::Busy as usize] {
            let least = (0.25 * passed.as_micros() as f64 * self.cycles_per_us) as u64;
            busy.sort_unstable_by(|a, b| b.cmp(a));
            for (ran, id) in busy {
                let followed = self
                    .threads
                    .iter()
                    .filter(|t| t.alive && t.role == Role::Busy)
                    .count();
                if ran < least.max(1) || followed >= self.config.busy {
                    break;
                }
                if let Some(other) = self.others.remove(&id) {
                    self.follow(id, Role::Busy, other.handle, Some(other.name));
                }
            }
        }
    }
}

/// The class of a time in nanoseconds: four to a power of two (the
/// index), and the class's lower end.
pub(super) fn held_class(ns: u64) -> (usize, u64) {
    if ns < 4 {
        return (ns as usize, ns);
    }
    let bits = 63 - ns.leading_zeros() as usize;
    let quarter = ns >> (bits - 2) & 3;
    (bits * 4 + quarter as usize, (4 + quarter) << (bits - 2))
}

/// The general register numbered `n` as unwind data numbers them.
pub(super) fn gpr(context: &CONTEXT, n: u8) -> u64 {
    match n & 15 {
        0 => context.Rax,
        1 => context.Rcx,
        2 => context.Rdx,
        3 => context.Rbx,
        4 => context.Rsp,
        5 => context.Rbp,
        6 => context.Rsi,
        7 => context.Rdi,
        8 => context.R8,
        9 => context.R9,
        10 => context.R10,
        11 => context.R11,
        12 => context.R12,
        13 => context.R13,
        14 => context.R14,
        _ => context.R15,
    }
}

/// The processor counter's cycles per microsecond, measured.
fn cycles_per_us() -> f64 {
    let began = Instant::now();
    // SAFETY: reads the processor's time stamp counter.
    let from = unsafe { std::arch::x86_64::_rdtsc() };
    std::thread::sleep(Duration::from_millis(20));
    // SAFETY: as above.
    let cycles = unsafe { std::arch::x86_64::_rdtsc() }.wrapping_sub(from);
    (cycles as f64 / began.elapsed().as_micros().max(1) as f64).max(1.0)
}

/// The reservation of a thread's stack, lowest address and end; (0, 0) if
/// it cannot be asked (the thread ended).
pub(super) fn stack_of(thread: HANDLE) -> (usize, usize) {
    /// `THREAD_BASIC_INFORMATION` (ntddk).
    #[repr(C)]
    struct Basic {
        exit_status: i32,
        teb: usize,
        client_id: [usize; 2],
        affinity: usize,
        priority: i32,
        base_priority: i32,
    }
    let mut basic = Basic {
        exit_status: 0,
        teb: 0,
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `basic`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            0,
            (&raw mut basic).cast(),
            size_of::<Basic>() as u32,
            null_mut(),
        )
    };
    if status != 0 || basic.teb == 0 {
        return (0, 0);
    }
    // The thread's block: the stack's end at +8, the start of its
    // reservation at +0x1478. Read by the kernel: the thread may end.
    let word = |at: usize| {
        let (mut value, mut got) = (0usize, 0);
        // SAFETY: reads eight bytes into `value`; fails if they are gone.
        let read = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                at as *const c_void,
                (&raw mut value).cast(),
                8,
                &mut got,
            )
        };
        if read != 0 && got == 8 { value } else { 0 }
    };
    let (high, low) = (word(basic.teb + 8), word(basic.teb + 0x1478));
    if low != 0 && low < high {
        (low, high)
    } else {
        (0, 0)
    }
}

/// The address a thread started at; 0 if it cannot be asked.
pub(super) fn start_of(thread: HANDLE) -> u64 {
    let mut start = 0u64;
    // SAFETY: writes one pointer-sized start address
    // (`ThreadQuerySetWin32StartAddress` is 9).
    unsafe {
        NtQueryInformationThread(thread, 9, (&raw mut start).cast(), 8, null_mut());
    }
    start
}

pub(super) fn thread_name(thread: HANDLE) -> String {
    let mut text: *mut u16 = null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut text) < 0 || text.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        LocalFree(text.cast());
        name
    }
}
