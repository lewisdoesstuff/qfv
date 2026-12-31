//! The longest render phases are recorded first.
//!
//! The title's render thread hands a frame's parallel render phases to five
//! recording threads through a ring of 128 tasks under one lock. They take
//! them from the front. A long phase late in the list starts late, and the
//! frame waits for it alone. This hook changes the order in which they are
//! *taken* (longest first). The render thread still waits for the tasks and
//! submits their lists in the order it pushed them, so no list and no
//! submission changes.
//!
//! Ported from ka1qux/clancy-larp (GPL-3.0-or-later),
//! 6cb4853b10b2 `apps/clancy/src/phase_order.rs` and `PhaseOrder` in
//! `crates/clancy-game/src/hooks.rs`: the queue's layout, the places, the
//! thresholds, and the rule below. Written anew here: a phase taken ahead is
//! known by its task and not by counting pops, so the switch can flip while
//! the title runs; the wakes are not held back from a nearly full ring; the
//! spans are measured.
//!
//! # The queue
//!
//! `frame_run_render_phases` ([`RUN_FN`], one caller) goes through the
//! frame's phases. For a parallel one it pushes a task and, at the first of a
//! batch, sets each recorder's start event. Before a serial phase it ends the
//! batch: one null for each recorder, then it waits for every task in order.
//! A recorder pops under the lock, waits for the phase's semaphore if it has
//! one, runs the task and sets its event. A null sends it back to sleep.
//!
//! With the order on:
//!
//! 1. The start events are held back until the batch's first null is in, so
//!    that all of the batch is there to choose from. (The title only pushes
//!    in between: microseconds.) A push into a full ring is lost, so from
//!    [`NEARLY_FULL`] tasks on the recorders start at once.
//! 2. At that point the ready phases of [`HEAVY_US`] or more go to the front,
//!    the longest first, as many as may be ahead.
//! 3. At a pop, a ready phase of [`POP_HEAVY_US`] or more that is longer than
//!    the front one goes first, or the longest ready one if the front one
//!    would have to wait.
//!
//! How long a phase takes is a running average of its own past.
//!
//! # Two lanes always take the oldest
//!
//! A phase may wait, inside the title, for lists that were queued before its
//! own (the title's ring of descriptors does). If every recorder ran a phase
//! taken ahead, none would record those lists and all of them would wait for
//! ever. So [`FIFO_LANES`] of the recorders take the oldest task, always:
//! no phase is taken ahead while as many as the others ([`AHEAD`] at most)
//! still run or stand at the front. The oldest unfinished phase is then
//! either running, with nothing before it to wait for, or the next to be
//! taken.
//!
//! Every place is a direct call that now goes to a function here, which
//! calls what the title called. With the switch off they only do that, and
//! keep the time.

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "phase-order",
    switch: "VICTORY_TITLE_PHASE_ORDER",
    class: Class::Parity,
    what: "render phases: the longest are recorded first, two recorders keep the title's order",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// `frame_run_render_phases(list)` and its one call.
const RUN_FN: usize = 0x43C_38A0;
const RUN_CALL: (usize, [u8; 5]) = (0x23C_F4ED, [0xE8, 0xAE, 0x43, 0xFF, 0x01]);
/// The ring's lock and unlock, the title's `SetEvent`, and the task runner
/// `(task, context, async context)`.
const LOCK_FN: usize = 0x4E9_B640;
const UNLOCK_FN: usize = 0x4E9_B630;
const SET_EVENT_FN: usize = 0x5930;
const EXEC_FN: usize = 0x43C_4370;
/// The lock around a push of a task.
const PUSH_LOCK: (usize, [u8; 5]) = (0x43C_3C77, [0xE8, 0xC4, 0x79, 0xAD, 0x00]);
/// The lock around a push of a null, and its unlocks (pushed; ring full).
const END_LOCK: (usize, [u8; 5]) = (0x43C_3B41, [0xE8, 0xFA, 0x7A, 0xAD, 0x00]);
const END_UNLOCKS: [(usize, [u8; 5]); 2] = [
    (0x43C_3B96, [0xE8, 0x95, 0x7A, 0xAD, 0x00]),
    (0x43C_3C08, [0xE8, 0x23, 0x7A, 0xAD, 0x00]),
];
/// `SetEvent` of a recorder's start event.
const START: (usize, [u8; 5]) = (0x43C_407A, [0xE8, 0xB1, 0x18, 0xC4, 0xFB]);
/// A recorder's pop, and its call of the runner.
const POP_LOCK: (usize, [u8; 5]) = (0x43C_42AC, [0xE8, 0x8F, 0x73, 0xAD, 0x00]);
const EXEC_CALL: (usize, [u8; 5]) = (0x43C_430F, [0xE8, 0x5C, 0x00, 0x00, 0x00]);

/// The ring; its last write and last read index and its count (32 bits each).
/// The next push goes to write + 1, the next pop comes from read + 1.
const RING_AT: usize = 0x9C3_BA30;
const READ_AT: usize = 0x9C3_BE4C;
const COUNT_AT: usize = 0x9C3_BE50;
const RING: usize = 128;
type Ring = [usize; RING];

/// The code that uses the ring's indices as this module does: the pop's
/// `mov eax, [read] ; inc eax ; mov [read], eax ; cmp eax, 80h`.
const POP: (usize, [u8; 19]) = (
    0x43C_42B1,
    [
        0x8B, 0x05, 0x95, 0x7B, 0x87, 0x05, 0xFF, 0xC0, 0x89, 0x05, 0x8D, 0x7B, 0x87, 0x05, 0x3D,
        0x80, 0x00, 0x00, 0x00,
    ],
);

/// A task's phase, and in a phase: its semaphore or 0 (negative once what it
/// waits for is done), its function, its number.
const PHASE_FUNCTION: usize = 0x08;
const PHASE_ID: usize = 0x1C;

/// The recorders that always take the oldest task.
const FIFO_LANES: usize = 2;
/// The most phases taken ahead that run at once.
const AHEAD: usize = 3;
/// What a phase takes, at least, to go ahead at a batch's start, and later.
/// Lowering `POP_HEAVY_US` from 3,000 -> 1,200 lets ready medium phases near
/// the tail of the batch (notably phase 15 @ 2.2-2.4 ms, pos 54/57) and newly
/// unblocked ~2-2.8 ms phases promote ahead of sub-ms FIFO tasks (overridable
/// via `VICTORY_PHASE_POP_HEAVY_US`).
const HEAVY_US: u32 = 1_200;
const POP_HEAVY_US: u32 = 1_200;

fn configured_pop_heavy_us() -> u32 {
    static VAL: OnceLock<u32> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("VICTORY_PHASE_POP_HEAVY_US")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(POP_HEAVY_US)
    })
}
/// Tasks in the ring from which on the recorders are not held back.
const NEARLY_FULL: usize = 100;

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    d.relies_on("phase queue's pop", POP.0, &POP.1)?;
    let mut call = |what, (at, old): (usize, [u8; 5]), hook: usize| d.retarget(what, at, old, hook);
    call("render phases", RUN_CALL, run_phases as *const () as usize)?;
    call(
        "phase push lock",
        PUSH_LOCK,
        push_lock as *const () as usize,
    )?;
    call(
        "phase batch end lock",
        END_LOCK,
        end_lock as *const () as usize,
    )?;
    for at in END_UNLOCKS {
        call(
            "phase batch end unlock",
            at,
            end_unlock as *const () as usize,
        )?;
    }
    call("recorder start", START, start as *const () as usize)?;
    call(
        "recorder pop lock",
        POP_LOCK,
        pop_lock as *const () as usize,
    )?;
    call("recorder task", EXEC_CALL, exec as *const () as usize)?;
    Ok(format!(
        "{FIFO_LANES} recorders in the title's order, at most {AHEAD} phases ahead"
    ))
}

/// The order's choices, apart from the title: a ring under its lock and the
/// phases that were taken ahead.
struct Lanes {
    /// The tasks taken ahead that have not run to their end yet. Filled only
    /// under the ring's lock; each emptied by the recorder that ran it.
    ahead: [AtomicUsize; AHEAD],
}

/// What a recorder's pop is about to take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Taken {
    /// Nothing, or a null.
    None,
    /// The oldest task, with nothing better to take.
    Oldest,
    /// The oldest task, because no more may go ahead.
    Reserved,
    /// One that went ahead: at the batch's start, or just now.
    Ahead,
    Moved,
}

impl Lanes {
    const fn new() -> Lanes {
        Lanes {
            ahead: [const { AtomicUsize::new(0) }; AHEAD],
        }
    }

    /// How many more may go ahead with this many recorders.
    fn room(&self, recorders: usize) -> usize {
        let taken = self.ahead.iter().filter(|a| a.load(Acquire) != 0).count();
        recorders
            .saturating_sub(FIFO_LANES)
            .min(AHEAD)
            .saturating_sub(taken)
    }

    fn holds(&self, task: usize) -> bool {
        self.ahead.iter().any(|a| a.load(Acquire) == task)
    }

    /// `task` goes ahead. Call under the ring's lock, with room.
    fn add(&self, task: usize) {
        let free = self.ahead.iter().find(|a| a.load(Acquire) == 0);
        debug_assert!(free.is_some() && task != 0);
        if let Some(a) = free {
            a.store(task, Release);
        }
    }

    /// `task` has run, whether it had gone ahead or not.
    fn ran(&self, task: usize) {
        if let Some(a) = self.ahead.iter().find(|a| a.load(Acquire) == task) {
            a.store(0, Release);
        }
    }

    /// Step 2: the longest ready phases of the batch go to the front, the
    /// longest first; the others keep their order. Returns how many.
    /// `weigh` gives what a task takes (us), or `None` if it is not ready.
    fn begin(
        &self,
        ring: &mut Ring,
        read: usize,
        count: usize,
        recorders: usize,
        weigh: impl Fn(usize) -> Option<u32>,
    ) -> usize {
        let at = |i: usize| (read + 1 + i) % RING;
        let room = self.room(recorders);
        let n = (0..count.min(RING))
            .take_while(|&i| ring[at(i)] != 0)
            .count();
        if room == 0 || n < 2 {
            return 0;
        }
        // The longest so far, longest first, the older first of equals.
        let mut best = [(0u32, 0usize); AHEAD];
        let mut found = 0;
        for i in 0..n {
            let Some(us) = weigh(ring[at(i)]).filter(|us| *us >= HEAVY_US) else {
                continue;
            };
            let place = best[..found].iter().take_while(|b| b.0 >= us).count();
            if place < room {
                found = (found + 1).min(room);
                best[place..found].rotate_right(1);
                best[place] = (us, i);
            }
        }
        let best = &best[..found];
        let mut old = [0usize; RING];
        for (i, task) in old.iter_mut().enumerate().take(n) {
            *task = ring[at(i)];
        }
        let rest = (0..n).filter(|i| best.iter().all(|b| b.1 != *i));
        for (to, from) in best.iter().map(|b| b.1).chain(rest).enumerate() {
            ring[at(to)] = old[from];
        }
        for b in best {
            self.add(old[b.1]);
        }
        found
    }

    /// Step 3: what the pop under way takes; it may be moved to the front.
    fn pop(
        &self,
        ring: &mut Ring,
        read: usize,
        count: usize,
        recorders: usize,
        weigh: impl Fn(usize) -> Option<u32>,
    ) -> Taken {
        let at = |i: usize| (read + 1 + i) % RING;
        let front = ring[at(0)];
        if count == 0 || front == 0 {
            return Taken::None;
        }
        if self.holds(front) {
            return Taken::Ahead;
        }
        if count == 1 || ring[at(1)] == 0 {
            return Taken::Oldest;
        }
        if self.room(recorders) == 0 {
            return Taken::Reserved;
        }
        let (mut best, mut best_us) = (0, None);
        for i in 1..count.min(RING) {
            let task = ring[at(i)];
            // A null ends the batch. A task that already went ahead is
            // another recorder's, and none passes it.
            if task == 0 || self.holds(task) {
                break;
            }
            let us = weigh(task);
            if us > best_us {
                (best, best_us) = (i, us);
            }
        }
        let pop_heavy_us = configured_pop_heavy_us();
        let better = match (best_us, weigh(front)) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(us), Some(front)) => us >= pop_heavy_us && us > front,
        };
        if !better {
            return Taken::Oldest;
        }
        let task = ring[at(best)];
        for i in (1..=best).rev() {
            ring[at(i)] = ring[at(i - 1)];
        }
        ring[at(0)] = task;
        self.add(task);
        Taken::Moved
    }
}

static LANES: Lanes = Lanes::new();

/// The state of [`LIVE`] for the frame under way: read once, at its start.
static ON: AtomicBool = AtomicBool::new(false);
/// Recorders that the batch under way starts.
static RECORDERS: AtomicUsize = AtomicUsize::new(0);
/// Start events held back. Only the render thread uses them.
static HELD: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
static HELD_LEN: AtomicUsize = AtomicUsize::new(0);

/// Calls a function of the title that takes one argument.
///
/// # Safety
/// `at` is such a function, and `arg` what the title passes there.
unsafe fn call(at: usize, arg: usize) -> usize {
    // SAFETY: the caller's promise.
    let f: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(title(at)) };
    f(arg)
}

/// The ring with its read index and count.
///
/// # Safety
/// The ring's lock is held, and the reference ends before it is given back.
unsafe fn ring() -> (&'static mut Ring, usize, usize) {
    // SAFETY: the title's own statics, which it uses under this lock.
    unsafe {
        (
            &mut *(title(RING_AT) as *mut Ring),
            (title(READ_AT) as *const u32).read_volatile() as usize,
            (title(COUNT_AT) as *const u32).read_volatile() as usize,
        )
    }
}

/// A phase's number and function (as an image offset).
///
/// # Safety
/// `task` has not run yet: it and its phase are there.
unsafe fn phase_of(task: usize) -> Option<(usize, u32, usize)> {
    // SAFETY: the caller's promise.
    unsafe {
        let phase = *(task as *const usize);
        (phase != 0).then(|| {
            let id = *((phase + PHASE_ID) as *const u32);
            let function = *((phase + PHASE_FUNCTION) as *const usize);
            (phase, id, function.wrapping_sub(title(0)))
        })
    }
}

/// What a task in the ring takes (us, 0: not known), if it is ready.
///
/// # Safety
/// As [`phase_of`].
unsafe fn weigh(task: usize) -> Option<u32> {
    // SAFETY: the caller's promise; a phase's semaphore lives as it does.
    unsafe {
        let (phase, id, function) = phase_of(task)?;
        let semaphore = *(phase as *const usize);
        if semaphore != 0 && (*(semaphore as *const AtomicI32)).load(Acquire) >= 0 {
            return None;
        }
        Some(TOOK.of(id, function))
    }
}

/// In place of the render thread's call of `frame_run_render_phases`.
extern "win64" fn run_phases(list: usize) -> usize {
    let on = LIVE.load(Relaxed);
    ON.store(on, Release);
    let begin = now_us();
    // SAFETY: the title's own call.
    let result = unsafe { call(RUN_FN, list) };
    // Every batch ends in its nulls, which start the recorders; in case one
    // did not.
    wake();
    SPANS.close();
    STATS[usize::from(on)].frame(&SPANS, now_us() - begin);
    result
}

/// Sets the start events that were held back.
fn wake() {
    for held in &HELD[..HELD_LEN.swap(0, Relaxed)] {
        // SAFETY: an event that the title was about to set.
        unsafe { call(SET_EVENT_FN, held.load(Relaxed)) };
    }
}

/// In place of `SetEvent` of a recorder's start event, at a batch's first
/// push (render thread).
extern "win64" fn start(event: usize) -> usize {
    if SPANS.open() {
        RECORDERS.store(0, Relaxed);
    }
    RECORDERS.fetch_add(1, Relaxed);
    let held = HELD_LEN.load(Relaxed);
    if ON.load(Relaxed) && held < HELD.len() {
        HELD[held].store(event, Relaxed);
        HELD_LEN.store(held + 1, Relaxed);
        return 1;
    }
    // SAFETY: the title's own call.
    unsafe { call(SET_EVENT_FN, event) }
}

/// In place of the lock around the push of a task (render thread).
extern "win64" fn push_lock(lock: usize) -> usize {
    if HELD_LEN.load(Relaxed) != 0 {
        // Only this thread pushes, and nobody pops yet: the count is still.
        // SAFETY: the title's own static.
        let count = unsafe { (title(COUNT_AT) as *const u32).read_volatile() };
        if count as usize >= NEARLY_FULL {
            wake();
        }
    }
    // SAFETY: the title's own call.
    unsafe { call(LOCK_FN, lock) }
}

/// In place of the lock around the push of a null (render thread): before the
/// first one of a batch whose recorders still wait, step 2.
extern "win64" fn end_lock(lock: usize) -> usize {
    // SAFETY: the title's own call.
    let result = unsafe { call(LOCK_FN, lock) };
    SPANS.ended.store(true, Relaxed);
    if HELD_LEN.load(Relaxed) != 0 {
        // SAFETY: the lock is held; the tasks in the ring have not run.
        let moved = unsafe {
            let (ring, read, count) = ring();
            LANES.begin(ring, read, count, RECORDERS.load(Relaxed), |t| weigh(t))
        };
        STATS[1].promoted.fetch_add(moved as u32, Relaxed);
    }
    result
}

/// In place of the unlocks after it: the recorders start.
extern "win64" fn end_unlock(lock: usize) -> usize {
    // SAFETY: the title's own call.
    let result = unsafe { call(UNLOCK_FN, lock) };
    wake();
    result
}

/// In place of the lock around a recorder's pop: step 3.
extern "win64" fn pop_lock(lock: usize) -> usize {
    // SAFETY: the title's own call.
    let result = unsafe { call(LOCK_FN, lock) };
    if ON.load(Acquire) {
        // SAFETY: the lock is held; the tasks in the ring have not run.
        let taken = unsafe {
            let (ring, read, count) = ring();
            LANES.pop(ring, read, count, RECORDERS.load(Relaxed), |t| weigh(t))
        };
        match taken {
            Taken::Moved => STATS[1].promoted.fetch_add(1, Relaxed),
            Taken::Reserved => STATS[1].reserved.fetch_add(1, Relaxed),
            _ => 0,
        };
    }
    result
}

/// In place of a recorder's call of the task runner.
extern "win64" fn exec(task: usize, context: usize, compute: usize) -> usize {
    // SAFETY: a task that is about to run.
    let phase = unsafe { phase_of(task) };
    let begin = now_us();
    // SAFETY: the title's own call.
    let result = unsafe {
        let run: extern "win64" fn(usize, usize, usize) -> usize =
            std::mem::transmute(title(EXEC_FN));
        run(task, context, compute)
    };
    let end = now_us();
    if let Some((_, id, function)) = phase {
        TOOK.note(id, function, end - begin);
        SPANS.ran(id, end);
    }
    LANES.ran(task);
    result
}

fn now_us() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

/// What each phase took: a running average by number and function.
struct Took([AtomicU64; 512]);

static TOOK: Took = Took([const { AtomicU64::new(0) }; 512]);

impl Took {
    /// The place, and the key in its upper 48 bits (the average, in us, has
    /// the lower 16). Two phases that share a place take turns: then both
    /// count as not known, and keep the title's order.
    fn place(&self, id: u32, function: usize) -> (&AtomicU64, u64) {
        let key = (function as u64 & 0xFFFF_FFFF) << 16 | u64::from(id & 0xFFFF);
        let place = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55;
        (&self.0[place as usize], key)
    }

    fn of(&self, id: u32, function: usize) -> u32 {
        let (place, key) = self.place(id, function);
        let v = place.load(Relaxed);
        if v >> 16 == key { v as u32 & 0xFFFF } else { 0 }
    }

    /// Seven eighths of what it was, one of `us` (50 ms at most).
    fn note(&self, id: u32, function: usize, us: u64) {
        let us = us.min(50_000);
        let (place, key) = self.place(id, function);
        let average = match self.of(id, function) {
            0 => us,
            old => (u64::from(old) * 7 + us) / 8,
        };
        place.store(key << 16 | average, Relaxed);
    }

    /// The longest `n`: number and us.
    fn longest(&self, n: usize) -> Vec<(u32, u32)> {
        let mut all: Vec<_> = self
            .0
            .iter()
            .map(|v| v.load(Relaxed))
            .map(|v| (v as u32 & 0xFFFF, (v >> 16) as u32 & 0xFFFF))
            .collect();
        all.sort_unstable_by(|a, b| b.cmp(a));
        all.iter()
            .take(n)
            .filter(|p| p.0 != 0)
            .map(|&(us, id)| (id, us))
            .collect()
    }
}

/// The frame's batches: from the first start event to the end of the last
/// task. All but `last_end` belong to the render thread, which has waited for
/// every task of a batch before it goes on to the next.
struct Spans {
    open: AtomicBool,
    /// The batch has its nulls: the next start event is another's.
    ended: AtomicBool,
    begin: AtomicU64,
    /// The end of the task that ended last (us) and its phase's number.
    last_end: AtomicU64,
    /// So far in this frame: all batches, the longest, and its last phase.
    total: AtomicU64,
    longest: AtomicU64,
    last_phase: AtomicU32,
    tasks: AtomicU32,
}

static SPANS: Spans = Spans::new();

impl Spans {
    const fn new() -> Spans {
        Spans {
            open: AtomicBool::new(false),
            ended: AtomicBool::new(false),
            begin: AtomicU64::new(0),
            last_end: AtomicU64::new(0),
            total: AtomicU64::new(0),
            longest: AtomicU64::new(0),
            last_phase: AtomicU32::new(0),
            tasks: AtomicU32::new(0),
        }
    }

    /// A start event is set. Whether it is the first of its batch.
    fn open(&self) -> bool {
        if self.open.load(Relaxed) && !self.ended.load(Relaxed) {
            return false;
        }
        self.close();
        self.ended.store(false, Relaxed);
        self.begin.store(now_us(), Relaxed);
        self.open.store(true, Relaxed);
        true
    }

    fn ran(&self, id: u32, end: u64) {
        self.tasks.fetch_add(1, Relaxed);
        self.last_end
            .fetch_max(end.max(1) << 16 | u64::from(id & 0xFFFF), AcqRel);
    }

    /// The batch, if any, is over.
    fn close(&self) {
        let last = self.last_end.swap(0, AcqRel);
        if !self.open.swap(false, Relaxed) || last == 0 {
            return;
        }
        let us = (last >> 16).saturating_sub(self.begin.load(Relaxed));
        self.total.fetch_add(us, Relaxed);
        if us > self.longest.load(Relaxed) {
            self.longest.store(us, Relaxed);
            self.last_phase.store(last as u32 & 0xFFFF, Relaxed);
        }
    }
}

/// Buckets of a tenth of a millisecond.
struct Histogram([AtomicU32; 512]);

impl Histogram {
    const fn new() -> Histogram {
        Histogram([const { AtomicU32::new(0) }; 512])
    }

    fn add(&self, us: u64) {
        self.0[(us / 100).min(511) as usize].fetch_add(1, Relaxed);
    }

    /// The median and the 90th percentile (ms) since the last call.
    fn take(&self) -> [f64; 2] {
        let counts: Vec<u32> = self.0.iter().map(|b| b.swap(0, Relaxed)).collect();
        let all: u32 = counts.iter().sum();
        [50, 90].map(|percent| {
            let mut left = u64::from(all) * percent / 100;
            let bucket = counts.iter().position(|&c| {
                let here = left < u64::from(c);
                left = left.saturating_sub(u64::from(c));
                here
            });
            bucket.unwrap_or(0) as f64 / 10.0
        })
    }
}

/// What the log says, apart for the order off and on.
struct Stats {
    frames: AtomicU32,
    tasks: AtomicU32,
    promoted: AtomicU32,
    reserved: AtomicU32,
    /// The batches of a frame together; all of `frame_run_render_phases`.
    span: Histogram,
    run: Histogram,
    /// By a phase's number: how often it was the last of a frame's longest
    /// batch.
    last: [AtomicU32; 256],
}

static STATS: [Stats; 2] = [const { Stats::new() }; 2];

impl Stats {
    const fn new() -> Stats {
        Stats {
            frames: AtomicU32::new(0),
            tasks: AtomicU32::new(0),
            promoted: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            span: Histogram::new(),
            run: Histogram::new(),
            last: [const { AtomicU32::new(0) }; 256],
        }
    }

    /// A frame is over (render thread). One without parallel phases, as in a
    /// loading screen, does not count.
    fn frame(&self, spans: &Spans, run_us: u64) {
        let span = spans.total.swap(0, Relaxed);
        let tasks = spans.tasks.swap(0, Relaxed);
        spans.longest.store(0, Relaxed);
        if tasks == 0 {
            return;
        }
        self.frames.fetch_add(1, Relaxed);
        self.tasks.fetch_add(tasks, Relaxed);
        self.span.add(span);
        self.run.add(run_us);
        let last = spans.last_phase.load(Relaxed) as usize;
        self.last[last.min(255)].fetch_add(1, Relaxed);
    }

    fn line(&self, state: &str) -> Option<String> {
        let frames = self.frames.swap(0, Relaxed);
        let [tasks, promoted, reserved] =
            [&self.tasks, &self.promoted, &self.reserved].map(|c| c.swap(0, Relaxed));
        let ([span_50, span_90], [run_50, run_90]) = (self.span.take(), self.run.take());
        let last = self.last.iter().map(|c| c.swap(0, Relaxed)).enumerate();
        let (last, times) = last.max_by_key(|l| l.1).unwrap_or_default();
        (frames != 0).then(|| {
            format!(
                "{state} frames={frames} promoted={promoted} fifo_reserved={reserved} \
                 span_p50_ms={span_50:.1} span_p90_ms={span_90:.1} \
                 last_phase={last} ({}%) run_p50_ms={run_50:.1} run_p90_ms={run_90:.1} \
                 tasks_a_frame={}",
                times * 100 / frames,
                tasks / frames
            )
        })
    }
}

fn report() -> String {
    let lines = [STATS[1].line("on"), STATS[0].line("off")];
    let lines: Vec<String> = lines.into_iter().flatten().collect();
    let longest: Vec<String> = TOOK
        .longest(6)
        .iter()
        .map(|(id, us)| format!("{id}:{:.1}", f64::from(*us) / 1000.0))
        .collect();
    format!(
        "phase_order: {}; longest phases (ms) [{}]",
        if lines.is_empty() {
            "frames=0".to_owned()
        } else {
            lines.join("; ")
        },
        longest.join(" ")
    )
}

#[cfg(test)]
mod tests;
