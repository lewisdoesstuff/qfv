//! `VICTORY_ECL_ASYNC` (toggled!, on by default, only together with
//! `VICTORY_RESET_DEFER`: either `=0` turns both off): ExecuteCommandLists
//! returns at once, as on the console. Run 728 (house, release, in-run A/B
//! at matched draws): the bundle against neither, wall 68.7 against 68.6,
//! p90 80.8 against 93.2 (-12), frames over 125 ms 0.1% against 0.2%, the
//! title's waits in ExecuteCommandLists 51 -> 0.7 ms and in resets 48 -> 0
//! a frame; ECL_ASYNC alone was +3 wall (its wait moved to the resets). Without it the title's submitting
//! thread waits inside the call, list by list, for our threads to finish
//! recording the lists (`crate::list_defer::wait`); only then are the lists
//! taken apart into the parts the queue's line holds (`crate::queue`'s
//! `submit_cut`). Reaudit §6 (run 711, release): the four recording threads
//! are saturated while the title is in those waits, and partly idle for
//! ~8.6 ms of a 51 ms frame while it is outside them, doing its own work and
//! closing the next lists only as fast as it records them.
//!
//! With the switch a submission is put in its queue's line at once, as one
//! mark ([`crate::queue`]'s `Held::Pending`), in the title's order: what
//! the title gives any queue afterwards (signals, waits, presents, more
//! submissions) is behind it, as it is behind anything a queue holds. Our
//! thread `victory-ecl` takes the submissions in the order they were made,
//! waits for each one's recordings, and puts its parts in the line where
//! its mark is, as `submit_cut` would have; victory-submit runs the line as
//! before. The line stops at a mark that is not taken apart yet.
//!
//! What must still see a submission as made:
//! - **a reset or release of one of its lists** waits until the
//!   submission is taken apart ([`wait_list`]): its host side and parts are
//!   taken from the list then;
//! - **the title's blocking fence wait** (no event), **page mapping
//!   copies**, **a queue's release** and **a forced run of the lines** (at a
//!   present that runs the old way) wait for every submission made so far
//!   ([`drain`]);
//! - a fence wait with an event, and a fence's value, see the signal when
//!   victory-submit gets to it, behind the submission, as without the
//!   switch.
//!
//! Not waited for: our own submissions that sync (`crate::queue`'s
//! `before_sync`) go ahead of a mark not taken apart, as they go ahead of
//! a wait the line stands at. They are made on the binding threads too,
//! which may be what the mark waits for.
//!
//! What it assumes: title memory that a recording reads when it runs, later
//! now than the title's submit call, is not rewritten by the title in
//! between. On the console the card reads it later still, when it runs the
//! list. Diagnostics: `VICTORY_ECL_HASH=1` hashes what the recordings read
//! of title memory and hashes it again when the submission is prepared
//! ([`hash`]).
//!
//! A live flip (A/B) off sends the next submissions the old way; they go
//! behind any mark still in their queue's line.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::list_defer::Recorded;
use crate::object::This;

/// Whether a submission returns at once (needs `crate::queue::behind`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return false,
        2 => return crate::queue::behind(),
        _ => {}
    }
    crate::toggled!("VICTORY_ECL_ASYNC", on)
        && crate::toggled!("VICTORY_RESET_DEFER", on)
        && crate::queue::behind()
}

/// Tests: 0 as the switch says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A submission made and not taken apart yet.
struct Item {
    id: u64,
    queue: usize,
    lists: Vec<usize>,
    recorded: Vec<Recorded>,
    /// The lists' upload memory (`allocate_upload`), taken when made: after
    /// a deferred reset (`VICTORY_RESET_DEFER`) the title fills the lists'
    /// next uploads before this is taken apart.
    uploads: Vec<crate::list::Upload>,
    made: Instant,
    /// `crate::list_defer::now_us` when made ([`split`]).
    made_us: u64,
}

#[derive(Default)]
struct State {
    /// In the order made, not yet taken up by `victory-ecl`.
    fifo: VecDeque<Item>,
    /// Per list: the submissions naming it not taken apart yet (taken up
    /// or not).
    pending: HashMap<usize, BTreeSet<u64>>,
    /// Every submission not taken apart yet.
    open: BTreeSet<u64>,
    /// The next submission's number.
    next: u64,
}

impl State {
    /// Whether item `i` of the fifo may be taken apart now: its
    /// recordings have run and no earlier submission naming one of its
    /// lists is still open (a list's submissions are taken apart in order;
    /// others in any order: each is spliced where its own mark is).
    fn ready(&self, i: usize) -> bool {
        let item = &self.fifo[i];
        item.recorded.iter().all(Recorded::done)
            && item.lists.iter().all(|l| {
                self.pending
                    .get(l)
                    .and_then(|ids| ids.first())
                    .is_none_or(|&first| first == item.id)
            })
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A submission was made ([`STATE`]'s `fifo`).
static WORK: Condvar = Condvar::new();
/// A submission was taken apart.
static DONE: Condvar = Condvar::new();
/// A recording has run ([`wait_recorded`]).
static RECORDED: Condvar = Condvar::new();
/// Submissions made and not taken apart yet (looked at without the lock).
static PENDING: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// This thread is `victory-ecl`.
    static EXPANDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last frame line: submissions made, their lists, those with a
/// recording still running when made, the most not taken apart at once,
/// µs `victory-ecl` waited for recordings, µs from made to taken apart;
/// resets and releases that waited and their µs; drains that waited and
/// their µs.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The title's submission of `lists` to `queue`: `put(id)` puts its mark in
/// the queue's line (and nothing else of it), and it is taken apart later.
pub(crate) fn submit(queue: This, lists: &[This], put: impl FnOnce(u64)) {
    start();
    let recorded: Vec<Recorded> = lists
        .iter()
        .filter_map(|&l| crate::list_defer::take_recorded(l))
        .collect();
    let running = recorded.iter().any(|r| !r.done());
    let uploads: Vec<crate::list::Upload> = lists
        .iter()
        .flat_map(|&l| crate::list::take_uploads(l))
        .collect();
    let mut s = state();
    let s = s.get_or_insert_with(State::default);
    let id = s.next;
    s.next += 1;
    for &l in lists {
        s.pending.entry(l as usize).or_default().insert(id);
    }
    s.open.insert(id);
    let n = PENDING.fetch_add(1, Relaxed) + 1;
    // The mark first: `victory-ecl` looks for it in the line.
    put(id);
    s.fifo.push_back(Item {
        id,
        queue: queue as usize,
        lists: lists.iter().map(|&l| l as usize).collect(),
        recorded,
        uploads,
        made: Instant::now(),
        made_us: crate::list_defer::now_us(),
    });
    WORK.notify_one();
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(lists.len() as u64, Relaxed);
    COUNTS[2].fetch_add(u64::from(running), Relaxed);
    COUNTS[3].fetch_max(n as u64, Relaxed);
}

fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        tracing::info!(
            "submissions return at once; our thread gives each to its queue's line once its recordings have run (VICTORY_ECL_ASYNC=1)"
        );
        let spawned = std::thread::Builder::new()
            .name("victory-ecl".into())
            .spawn(expander);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "victory-ecl could not start");
        }
    });
}

/// `victory-ecl`: takes each submission apart once its recordings have run
/// (a list's submissions in the order made).
fn expander() {
    EXPANDER.set(true);
    crate::framelog::keep_on_fast_cores("victory-ecl");
    loop {
        let item = {
            let mut s = state();
            let mut idle: Option<Instant> = None;
            let item = loop {
                if let Some(st) = s.as_mut()
                    && let Some(i) = (0..st.fifo.len()).find(|&i| st.ready(i))
                    && let Some(item) = st.fifo.remove(i)
                {
                    break item;
                }
                if s.as_ref().is_some_and(|st| !st.fifo.is_empty()) {
                    idle.get_or_insert_with(Instant::now);
                }
                // Woken when a submission is made and when a recording
                // ends (`recording_done`); the timeout is a safety net.
                s = WORK
                    .wait_timeout(s, std::time::Duration::from_millis(5))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            };
            if let Some(idle) = idle {
                COUNTS[4].fetch_add(idle.elapsed().as_micros() as u64, Relaxed);
            }
            item
        };
        crate::gating_priority::apply();
        #[cfg(windows)]
        crate::signal_times::picked(item.id);
        split(&item);
        let lists: Vec<This> = item.lists.iter().map(|&l| l as This).collect();
        crate::queue::expand(item.queue as This, item.id, &lists, item.uploads);
        {
            let mut s = state();
            if let Some(s) = s.as_mut() {
                for l in &item.lists {
                    if let Some(ids) = s.pending.get_mut(l) {
                        ids.remove(&item.id);
                        if ids.is_empty() {
                            s.pending.remove(l);
                        }
                    }
                }
                s.open.remove(&item.id);
            }
            PENDING.fetch_sub(1, Relaxed);
        }
        DONE.notify_all();
        // Recordings held behind a deferred reset of these lists.
        crate::list_defer::recheck();
        COUNTS[5].fetch_add(item.made.elapsed().as_micros() as u64, Relaxed);
        // Its parts may be free to run.
        crate::queue::release_held(false);
    }
}

/// Since the last line (main 11-30: the 29 ms "until recorded and picked by
/// victory-ecl" of `VICTORY_SIGNAL_TIMES`): submissions picked; and of the
/// time from made to picked, by the recording of each that ran last, µs
/// summed: held at its gate (`VICTORY_RESET_DEFER`), waiting for a pool
/// thread, running, and from its end to the pick (victory-ecl's order and
/// wake); then submissions whose recordings had all run when made, and
/// those whose last recording was held at its gate at all; and the
/// slowest made-to-picked.
static SPLIT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// [`SPLIT`] for `item`, picked now: the made-to-picked time cut along the
/// stamps of its recording that ran last (each piece clipped to the wait,
/// so the four add up to it).
fn split(item: &Item) {
    let picked = crate::list_defer::now_us();
    let made = item.made_us;
    let last = item
        .recorded
        .iter()
        .map(crate::list_defer::Recorded::stamps)
        .max_by_key(|s| s[3]);
    let [held, queued, run, after] = pieces(made, picked, last);
    SPLIT[0].fetch_add(1, Relaxed);
    SPLIT[1].fetch_add(picked.saturating_sub(made), Relaxed);
    SPLIT[2].fetch_add(held, Relaxed);
    SPLIT[3].fetch_add(queued, Relaxed);
    SPLIT[4].fetch_add(run, Relaxed);
    SPLIT[5].fetch_add(after, Relaxed);
    SPLIT[6].fetch_add(u64::from(last.is_none_or(|s| s[3] <= made)), Relaxed);
    SPLIT[7].fetch_add(u64::from(held > 0), Relaxed);
    SPLIT[8].fetch_max(picked.saturating_sub(made), Relaxed);
}

/// A submission made at `made` and picked at `picked` (µs), whose recording
/// that ran last has the stamps `last` (closed, given to the pool, began,
/// ended): the wait as held at the gate, waiting for a thread, running, and
/// after it ran. Each piece is clipped to `[made, picked]`; they add up to
/// the wait.
fn pieces(made: u64, picked: u64, last: Option<[u64; 4]>) -> [u64; 4] {
    let clip = |a: u64, b: u64| {
        if a == 0 || b == 0 {
            return 0;
        }
        b.min(picked).saturating_sub(a.max(made))
    };
    match last {
        Some([closed, given, started, done]) if done > made => [
            clip(closed, given),
            clip(given, started),
            clip(started, done),
            picked.saturating_sub(done.min(picked)),
        ],
        _ => [0, 0, 0, picked.saturating_sub(made)],
    }
}

#[cfg(test)]
mod split_tests {
    /// The pieces add up to the wait, each where its stamps put it.
    #[test]
    fn a_submissions_wait_is_cut_along_its_last_recording() {
        // Closed before made, held past it, queued, run, picked later.
        assert_eq!(
            super::pieces(100, 200, Some([50, 120, 150, 190])),
            [20, 30, 40, 10]
        );
        // Every recording ran before it was made: all after.
        assert_eq!(
            super::pieces(100, 130, Some([10, 20, 30, 90])),
            [0, 0, 0, 30]
        );
        assert_eq!(super::pieces(100, 130, None), [0, 0, 0, 30]);
        // Given before made: only the queue and the run count.
        assert_eq!(
            super::pieces(100, 180, Some([40, 60, 110, 170])),
            [0, 10, 60, 10]
        );
        for (made, picked, last) in [
            (5u64, 99u64, [1u64, 7, 40, 98]),
            (5, 99, [1, 2, 3, 60]),
            (50, 51, [1, 2, 3, 51]),
        ] {
            let p = super::pieces(made, picked, Some(last));
            assert_eq!(
                p.iter().sum::<u64>(),
                picked - made,
                "{made} {picked} {last:?}"
            );
        }
    }
}

/// [`SPLIT`]'s line.
fn split_line() {
    let c: [u64; 9] = std::array::from_fn(|i| SPLIT[i].swap(0, Relaxed));
    if c[0] == 0 {
        return;
    }
    let each = |us: u64| us as f64 / 1000.0 / c[0] as f64;
    tracing::info!(
        "a submission's wait from made to picked by victory-ecl, ms each (by its recording that ran last): {:.2} = held at its gate {:.2} + waiting for a pool thread {:.2} + running {:.2} + after it ran {:.2}; {} submissions, {} with every recording run when made, {} whose last was held at its gate; slowest {:.1} ms",
        each(c[1]),
        each(c[2]),
        each(c[3]),
        each(c[4]),
        each(c[5]),
        c[0],
        c[6],
        c[7],
        c[8] as f64 / 1000.0,
    );
}

/// Whether submissions made are not taken apart yet.
pub(crate) fn pending() -> bool {
    PENDING.load(Relaxed) != 0
}

/// The number the next submission gets.
pub(crate) fn next() -> u64 {
    state().as_ref().map_or(0, |s| s.next)
}

/// A recording ended (`crate::list_defer`'s pool): a submission may be
/// ready to take apart. The lock first, so that `victory-ecl`, which looks
/// and then waits under it, cannot miss the wake.
pub(crate) fn recording_done() {
    if pending() {
        drop(state());
        WORK.notify_one();
        RECORDED.notify_all();
    }
}

/// `VICTORY_PAGES_NARROW` (toggled!, on by default; `=0` off):
/// CopyPageMappings waits only until the recordings of every submission
/// made before have run (they read title memory through the old mappings),
/// not until each submission is taken apart as well ([`drain`]): what is
/// left of taking apart reads no title memory. Run 745 (house, release,
/// in-run A/B, 9 clean cycles): wall -1.6 +-1.0 ms (t -3.1, 8 of 9), median
/// -1.5, the recording pool's run -3.7 thread-ms.
pub(crate) fn pages_narrow() -> bool {
    crate::toggled!("VICTORY_PAGES_NARROW", on)
}

/// [`drain`] for a page mapping: [`wait_recorded`] with
/// [`pages_narrow`], counted by the calling thread ([`PAGE_THREADS`]).
pub(crate) fn page_drain(inside: bool) {
    #[cfg(windows)]
    let began = Instant::now();
    if pages_narrow() {
        wait_recorded(inside);
    } else {
        drain(inside);
    }
    #[cfg(windows)]
    {
        let us = began.elapsed().as_micros() as u64;
        // SAFETY: a plain query.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mut t = PAGE_THREADS.lock().unwrap_or_else(|e| e.into_inner());
        let e = t.get_or_insert_with(HashMap::new).entry(tid).or_default();
        e[0] += 1;
        e[1] += u64::from(us > 50);
        e[2] += us;
    }
}

/// Since the last frame line, by thread: page mappings, those that waited
/// (over 50 µs), their µs.
static PAGE_THREADS: Mutex<Option<HashMap<u32, [u64; 3]>>> = Mutex::new(None);

/// Every recording of the submissions made so far has run (`inside`: the
/// caller is inside a run of the lines, and does not wait). Counted with
/// the drains.
pub(crate) fn wait_recorded(inside: bool) {
    if !pending() || !may_wait(inside) {
        return;
    }
    let began = Instant::now();
    let mut s = state();
    let Some(upto) = s.as_ref().map(|s| s.next) else {
        return;
    };
    let mut waited = false;
    while s.as_ref().is_some_and(|s| {
        s.fifo
            .iter()
            .any(|i| i.id < upto && i.recorded.iter().any(|r| !r.done()))
    }) {
        waited = true;
        s = RECORDED
            .wait_timeout(s, std::time::Duration::from_millis(5))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    if waited {
        COUNTS[8].fetch_add(1, Relaxed);
        COUNTS[9].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Whether every submission naming `list` numbered below `upto` is taken
/// apart.
pub(crate) fn list_clear_below(list: This, upto: u64) -> bool {
    state().as_ref().is_none_or(|s| {
        s.pending
            .get(&(list as usize))
            .and_then(|ids| ids.first())
            .is_none_or(|&first| first >= upto)
    })
}

/// Waits until [`list_clear_below`].
pub(crate) fn wait_list_clear_below(list: This, upto: u64) {
    let mut s = state();
    while s.as_ref().is_some_and(|s| {
        s.pending
            .get(&(list as usize))
            .and_then(|ids| ids.first())
            .is_some_and(|&first| first < upto)
    }) {
        s = DONE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

/// The first of `lists` (title list addresses) that a submission not taken
/// apart yet names, under one lock (`crate::list_defer`'s pool order).
pub(crate) fn first_named(lists: &[usize]) -> Option<usize> {
    if !pending() {
        return None;
    }
    let s = state();
    let s = s.as_ref()?;
    lists
        .iter()
        .position(|l| *l != 0 && s.pending.contains_key(l))
}

/// Whether a submission naming `list` is not taken apart yet.
pub(crate) fn names(list: This) -> bool {
    pending()
        && state()
            .as_ref()
            .is_some_and(|s| s.pending.contains_key(&(list as usize)))
}

/// Whether this thread may wait for `victory-ecl`: not `victory-ecl`, not
/// a recording thread (which it may be waiting for), not inside a run of
/// the lines (`inside`).
fn may_wait(inside: bool) -> bool {
    !EXPANDER.get() && !crate::list_defer::running_here() && !inside
}

/// Before a reset or release of `list`: every submission naming it is
/// taken apart.
pub(crate) fn wait_list(list: This) {
    if !pending() || !may_wait(false) {
        return;
    }
    let began = Instant::now();
    let mut s = state();
    let mut waited = false;
    while s
        .as_ref()
        .is_some_and(|s| s.pending.contains_key(&(list as usize)))
    {
        waited = true;
        s = DONE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    if waited {
        COUNTS[6].fetch_add(1, Relaxed);
        COUNTS[7].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Every submission made so far is taken apart (`inside`: the caller is
/// inside a run of the lines, and does not wait).
pub(crate) fn drain(inside: bool) {
    if !pending() || !may_wait(inside) {
        return;
    }
    let began = Instant::now();
    let mut s = state();
    let Some(upto) = s.as_ref().map(|s| s.next) else {
        return;
    };
    let mut waited = false;
    while s
        .as_ref()
        .is_some_and(|s| s.open.first().is_some_and(|&first| first < upto))
    {
        waited = true;
        s = DONE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    if waited {
        COUNTS[8].fetch_add(1, Relaxed);
        COUNTS[9].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// With the frame line: [`COUNTS`] per frame. Nothing while no submission
/// went this way.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    hash::line(frames);
    let c: [u64; 10] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let [presents, present_us, timed_out, anyway] =
        [0, 1, 2, 3].map(|i| crate::queue::PRESENT_WAITS[i].swap(0, Relaxed));
    if presents > 0 {
        tracing::info!(
            "presents that waited for the last to be shown (VICTORY_ECL_ASYNC) per frame: {:.2}, {:.2} ms; {timed_out} waited 250 ms: {anyway} went behind the last anyway, {} ran the old way",
            presents as f64 / frames,
            present_us as f64 / 1000.0 / frames,
            timed_out.saturating_sub(anyway),
        );
    }
    split_line();
    if c[0] == 0 {
        return;
    }
    let ms = |us: u64| us as f64 / 1000.0 / frames;
    tracing::info!(
        "submissions returned at once (VICTORY_ECL_ASYNC) per frame: {:.1}, {:.1} lists, {:.1} with a recording still running; at most {} not taken apart; victory-ecl stood {:.2} ms with submissions not ready; made to taken apart {:.2} ms summed ({:.2} ms each); {:.2} resets or releases waited {:.2} ms; {:.2} drains waited {:.2} ms",
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        c[2] as f64 / frames,
        c[3],
        ms(c[4]),
        ms(c[5]),
        c[5] as f64 / 1000.0 / c[0] as f64,
        c[6] as f64 / frames,
        ms(c[7]),
        c[8] as f64 / frames,
        ms(c[9]),
    );
    // Page mappings by thread: the four that waited longest, and whether
    // each presents (`crate::queue::present_thread`).
    if let Some(t) = PAGE_THREADS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        && !t.is_empty()
    {
        let presents = crate::queue::present_thread();
        let mut v: Vec<(u32, [u64; 3])> = t.into_iter().collect();
        v.sort_by(|a, b| b.1[2].cmp(&a.1[2]));
        let text: Vec<String> = v
            .iter()
            .take(4)
            .map(|(tid, c)| {
                format!(
                    "thread {tid}{}: {:.1} calls, {:.1} waited, {:.2} ms",
                    if *tid == presents { " (presents)" } else { "" },
                    c[0] as f64 / frames,
                    c[1] as f64 / frames,
                    c[2] as f64 / 1000.0 / frames
                )
            })
            .collect();
        tracing::info!(
            "page mappings per frame by thread (VICTORY_PAGES_NARROW={}), of {} threads: {}",
            u8::from(pages_narrow()),
            v.len(),
            text.join("; ")
        );
    }
}

/// Diagnostics (`VICTORY_ECL_HASH=1`): what the recordings read of title
/// memory, hashed when read and again when the submission is prepared
/// (`crate::host`'s submit). A difference is title memory rewritten in
/// between: harmless where the bytes are only copied at the submission
/// (fills and constants read in place copy then), a wrong picture where the
/// recording used them (descriptor records of tables). Counted with the
/// switch on and off, so an A/B shows what the switch adds.
#[cfg(feature = "diagnostics")]
pub(crate) mod hash {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::host::HostList;

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        #[cfg(test)]
        if FORCE.load(Relaxed) {
            return true;
        }
        *ON.get_or_init(|| std::env::var_os("VICTORY_ECL_HASH").is_some_and(|v| v != "0"))
    }

    #[cfg(test)]
    pub(crate) static FORCE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// What was read.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        /// Bytes copied at the submission (a fill).
        Fill,
        /// A constant buffer read in place (refreshed at the submission).
        Place,
        /// Descriptor records of a table: their first 12 bytes, 32 apart.
        Records,
    }

    /// A read: kind, address, length (bytes, or records), hash.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Read {
        kind: Kind,
        at: u64,
        len: u32,
        hash: u64,
    }

    fn hash_of(kind: Kind, at: u64, len: u32) -> Option<u64> {
        match kind {
            Kind::Fill | Kind::Place => {
                let p = at as *const u8;
                if !crate::texture::committed(p, len as usize) {
                    return None;
                }
                // SAFETY: committed title memory.
                let bytes = unsafe { std::slice::from_raw_parts(p, len as usize) };
                Some(crate::bytes::content_hash(bytes) as u64)
            }
            Kind::Records => {
                let words: Vec<[u32; 3]> = (0..u64::from(len))
                    .map(|k| {
                        // SAFETY: descriptor slots in title memory, as the
                        // recording read them.
                        unsafe { ((at + k * 32) as *const [u32; 3]).read_unaligned() }
                    })
                    .collect();
                // SAFETY: `[u32; 3]` has no padding.
                let bytes = unsafe {
                    std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 12)
                };
                Some(crate::bytes::content_hash(bytes) as u64)
            }
        }
    }

    /// The recording of `list` read `len` of `kind` at `at`.
    pub(crate) fn read(list: &HostList, kind: Kind, at: u64, len: u32) {
        if !on() || at == 0 || len == 0 {
            return;
        }
        if let Some(hash) = hash_of(kind, at, len) {
            list.ecl_reads().push(Read {
                kind,
                at,
                len,
                hash,
            });
            COUNTS[0].fetch_add(1, Relaxed);
        }
    }

    /// Since the last line: reads noted, checked, then differing by kind
    /// (fill, place, records), and gone (decommitted).
    static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static SAID: AtomicU64 = AtomicU64::new(0);

    /// At a submission's preparation: what its lists' recordings read,
    /// hashed again; differences counted (and the first ones said).
    /// Returns the differences.
    pub(crate) fn check(runs: &[&HostList]) -> u64 {
        if !on() {
            return 0;
        }
        let mut differ = 0;
        for list in runs {
            let reads = std::mem::take(&mut *list.ecl_reads());
            for r in reads {
                COUNTS[1].fetch_add(1, Relaxed);
                match hash_of(r.kind, r.at, r.len) {
                    None => {
                        COUNTS[5].fetch_add(1, Relaxed);
                    }
                    Some(h) if h != r.hash => {
                        differ += 1;
                        COUNTS[2 + r.kind as usize].fetch_add(1, Relaxed);
                        if SAID.fetch_add(1, Relaxed) < 16 {
                            tracing::warn!(
                                kind = ?r.kind,
                                at = format_args!("{:#x}", r.at),
                                len = r.len,
                                switch = super::on(),
                                "title memory a recording read differs at its submission (VICTORY_ECL_HASH)"
                            );
                        }
                    }
                    Some(_) => {}
                }
            }
        }
        differ
    }

    pub(super) fn line(frames: f64) {
        let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
        if c[0] == 0 && c[1] == 0 {
            return;
        }
        tracing::info!(
            "title memory recordings read, hashed again at the submission (VICTORY_ECL_HASH; VICTORY_ECL_ASYNC={}) per frame: {:.0} noted, {:.0} checked; differing: {} fills, {} constants in place, {} descriptor records (counts, not per frame); {} gone",
            u8::from(super::on()),
            c[0] as f64 / frames,
            c[1] as f64 / frames,
            c[2],
            c[3],
            c[4],
            c[5],
        );
    }
}
