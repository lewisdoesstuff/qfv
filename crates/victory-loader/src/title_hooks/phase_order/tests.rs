use std::collections::HashSet;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

use super::*;

/// A ring of `tasks` (0: a null) from `read + 1` on.
fn ring_of(read: usize, tasks: &[usize]) -> Ring {
    let mut ring = [0; RING];
    for (i, t) in tasks.iter().enumerate() {
        ring[(read + 1 + i) % RING] = *t;
    }
    ring
}

fn tasks_of(ring: &Ring, read: usize, n: usize) -> Vec<usize> {
    (0..n).map(|i| ring[(read + 1 + i) % RING]).collect()
}

/// Task `t` takes `t` tenths of a millisecond; it is ready below 1000.
fn weight(t: usize) -> Option<u32> {
    (t < 1000).then_some(t as u32 * 100)
}

/// A small generator of test numbers.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

#[test]
fn the_places_call_what_they_are_said_to_call() {
    let to = |(at, code): (usize, [u8; 5])| {
        assert_eq!(code[0], 0xE8);
        let d = i32::from_le_bytes(code[1..].try_into().unwrap());
        (at + 5).wrapping_add_signed(d as isize)
    };
    assert_eq!(to(RUN_CALL), RUN_FN);
    assert_eq!(to(START), SET_EVENT_FN);
    assert_eq!(to(EXEC_CALL), EXEC_FN);
    for lock in [PUSH_LOCK, END_LOCK, POP_LOCK] {
        assert_eq!(to(lock), LOCK_FN);
    }
    for unlock in END_UNLOCKS {
        assert_eq!(to(unlock), UNLOCK_FN);
    }
    // The pop's two operands are the read index.
    for (operand, end) in [(2, 6), (10, 14)] {
        let d = i32::from_le_bytes(POP.1[operand..operand + 4].try_into().unwrap());
        assert_eq!((POP.0 + end).wrapping_add_signed(d as isize), READ_AT);
    }
    assert_eq!(READ_AT, RING_AT + RING * 8 + 0x1C);
    assert_eq!(COUNT_AT, READ_AT + 4);
}

#[test]
fn the_longest_phases_of_a_batch_go_first_and_the_others_keep_their_order() {
    for read in [0, 60, 120, 127] {
        let lanes = Lanes::new();
        let tasks = [3, 20, 5, 40, 1040, 13, 30, 2, 25, 12, 0, 50];
        let mut ring = ring_of(read, &tasks);
        assert_eq!(lanes.begin(&mut ring, read, tasks.len(), 5, weight), 3);
        assert_eq!(
            tasks_of(&ring, read, tasks.len()),
            [40, 30, 25, 3, 20, 5, 1040, 13, 2, 12, 0, 50],
            "read {read}"
        );
        assert!([40, 30, 25].iter().all(|t| lanes.holds(*t)));
        assert_eq!(lanes.room(5), 0);
    }
    // Short ones stay, and equals keep the title's order.
    let lanes = Lanes::new();
    let mut ring = ring_of(0, &[3, 5, 11, 2]);
    assert_eq!(lanes.begin(&mut ring, 0, 4, 5, weight), 0);
    assert_eq!(tasks_of(&ring, 0, 4), [3, 5, 11, 2]);
    assert_eq!(lanes.begin(&mut ring, 0, 4, 5, |_| Some(2_000)), 3);
    assert_eq!(tasks_of(&ring, 0, 4), [3, 5, 11, 2]);
}

#[test]
fn a_pop_takes_a_longer_ready_phase_first() {
    let pop = |tasks: &[usize]| {
        let lanes = Lanes::new();
        let mut ring = ring_of(126, tasks);
        let taken = lanes.pop(&mut ring, 126, tasks.len(), 5, weight);
        let after = tasks_of(&ring, 126, tasks.len());
        assert_eq!(lanes.room(5) == 2, taken == Taken::Moved);
        assert!(taken != Taken::Moved || lanes.holds(after[0]));
        (taken, after)
    };
    assert_eq!(
        pop(&[10, 2, 40, 3, 0]),
        (Taken::Moved, vec![40, 10, 2, 3, 0])
    );
    // Under 1.2 ms, not longer than the front one, not ready, past a null.
    for left in [
        &[10, 2, 11, 0][..],
        &[45, 40, 0],
        &[10, 1040, 0],
        &[10, 2, 0, 60],
        &[10],
    ] {
        assert_eq!(pop(left), (Taken::Oldest, left.to_vec()));
    }
    // A front one that would have to wait lets any ready one by.
    assert_eq!(pop(&[1051, 3, 2, 0]), (Taken::Moved, vec![3, 1051, 2, 0]));
    assert_eq!(pop(&[1051, 1052]), (Taken::Oldest, vec![1051, 1052]));
    assert_eq!(pop(&[0, 40]), (Taken::None, vec![0, 40]));
}

#[test]
fn two_recorders_always_take_the_oldest() {
    for recorders in 0..=8usize {
        let lanes = Lanes::new();
        let most = recorders.saturating_sub(2).min(3);
        assert_eq!(lanes.room(recorders), most);
        let mut ring = ring_of(0, &[1, 2, 3, 50, 51, 52, 53, 54, 0]);
        let moved = lanes.begin(&mut ring, 0, 9, recorders, weight);
        assert_eq!(moved, most);
        let (mut read, mut count) = (0, 9);
        let mut next = || {
            let taken = lanes.pop(&mut ring, read, count, recorders, weight);
            read += 1;
            count -= 1;
            (taken, ring[read])
        };
        for i in 0..most {
            assert_eq!(next(), (Taken::Ahead, 54 - i));
        }
        // While they run every other pop takes the oldest.
        assert_eq!(next(), (Taken::Reserved, 1));
        assert_eq!(next(), (Taken::Reserved, 2));
        if most > 0 {
            // One is done: one may go ahead, and no more.
            lanes.ran(54);
            assert_eq!(next(), (Taken::Moved, 54 - most));
            assert_eq!(next(), (Taken::Reserved, 3));
        }
    }
}

/// Every reorder is the same tasks: the ones taken ahead are the longest, and
/// the others are in the title's order.
#[test]
fn no_order_loses_or_doubles_a_task() {
    let mut random = Random(0x1234_5678);
    for _ in 0..3_000 {
        let n = random.below(RING - 1) + 1;
        let read = random.below(RING);
        // Each a number of its own, its weight in the low digits.
        let tasks: Vec<usize> = (1..=n).map(|i| i * 1000 + random.below(60)).collect();
        let weigh = |t: usize| Some((t % 1000) as u32 * 100);
        let mut ring = ring_of(read, &tasks);
        let lanes = Lanes::new();
        let moved = lanes.begin(&mut ring, read, n, 5, weigh);
        let mut got = Vec::new();
        let mut running = Vec::new();
        for i in 0..n {
            let taken = lanes.pop(&mut ring, (read + i) % RING, n - i, 5, weigh);
            let task = ring[(read + i + 1) % RING];
            assert_eq!(taken == Taken::Ahead, i < moved);
            if !matches!(taken, Taken::Ahead | Taken::Moved) {
                let oldest = tasks.iter().find(|t| !got.contains(*t)).unwrap();
                assert_eq!(task, *oldest);
            }
            got.push(task);
            running.push(task);
            if running.len() == 5 {
                lanes.ran(running.swap_remove(random.below(5)));
            }
        }
        for t in running {
            lanes.ran(t);
        }
        assert_eq!(lanes.room(5), 3);
        got.sort_unstable();
        assert_eq!(got, tasks);
    }
}

/// Five recorders with every phase waiting for all that were queued before
/// it, the longest last: the most that phases can depend on one another.
/// Returns whether every one of them got to run, with `reserved` recorders
/// that take the oldest.
fn all_run(reserved: usize) -> bool {
    let n = 40;
    let mut waiting: Vec<usize> = (0..n).collect();
    let mut running: Vec<(usize, bool)> = Vec::new();
    let mut done = HashSet::new();
    while done.len() < n {
        while running.len() < 5 && !waiting.is_empty() {
            let ahead = running.iter().filter(|r| r.1).count() < 5 - reserved;
            let at = if ahead { waiting.len() - 1 } else { 0 };
            running.push((waiting.remove(at), ahead));
        }
        let Some(i) = running
            .iter()
            .position(|r| (0..r.0).all(|b| done.contains(&b)))
        else {
            return false;
        };
        done.insert(running.swap_remove(i).0);
    }
    true
}

#[test]
fn without_a_recorder_for_the_oldest_every_one_can_wait_for_ever() {
    assert!(!all_run(0));
    assert!(all_run(1) && all_run(FIFO_LANES));
}

/// The title's queue, with this module's choices in it.
struct Queue {
    ring: Mutex<(Ring, usize, usize, usize)>,
    pushed: Condvar,
    /// Which tasks of the batch are done, by their place in it.
    done: Mutex<HashSet<usize>>,
    finished: Condvar,
    lanes: Lanes,
    on: AtomicBool,
    moved: AtomicUsize,
    /// How often each task ran; the most that ran ahead at once.
    runs: Mutex<Vec<usize>>,
}

/// A task: its place in the batch times 1000, plus its weight. (Never 0.)
fn recorder(q: &Queue) {
    let weigh = |t: usize| Some((t % 1000) as u32 * 100);
    loop {
        let mut g = q.ring.lock().unwrap();
        while g.3 == 0 {
            g = q.pushed.wait(g).unwrap();
        }
        let (ring, _, read, count) = &mut *g;
        if q.on.load(Acquire) && q.lanes.pop(ring, *read, *count, 5, weigh) == Taken::Moved {
            q.moved.fetch_add(1, Relaxed);
        }
        *read = (*read + 1) % RING;
        *count -= 1;
        let task = ring[*read];
        drop(g);
        if task == 0 {
            return;
        }
        // The phase waits for all that were queued before it.
        let place = task / 1000 - 1;
        let mut done = q.done.lock().unwrap();
        while done.len() < place || !(0..place).all(|b| done.contains(&b)) {
            done = q.finished.wait(done).unwrap();
        }
        drop(done);
        q.runs.lock().unwrap().push(task);
        q.lanes.ran(task);
        q.done.lock().unwrap().insert(place);
        q.finished.notify_all();
    }
}

/// Real threads, the switch flipping between batches and in the middle of
/// them: every task runs once, and nothing hangs.
#[test]
fn five_threads_run_every_phase_once_while_the_switch_flips() {
    let (said, end) = mpsc::channel();
    std::thread::spawn(move || {
        let mut random = Random(0x9E37_79B9);
        let q = Arc::new(Queue {
            ring: Mutex::new(([0; RING], 0, 0, 0)),
            pushed: Condvar::new(),
            done: Mutex::default(),
            finished: Condvar::new(),
            lanes: Lanes::new(),
            on: AtomicBool::new(true),
            moved: AtomicUsize::new(0),
            runs: Mutex::default(),
        });
        for batch in 0..400 {
            let on = batch % 3 != 0;
            q.on.store(on, Release);
            let n = random.below(100) + 1;
            // Longer the later they are queued, roughly.
            let tasks: Vec<usize> = (0..n)
                .map(|i| (i + 1) * 1000 + random.below(40) + i / 2)
                .collect();
            let threads: Vec<_> = (0..5)
                .map(|_| {
                    let q = q.clone();
                    std::thread::spawn(move || recorder(&q))
                })
                .collect();
            let mut g = q.ring.lock().unwrap();
            let (ring, write, read, count) = &mut *g;
            for t in &tasks {
                *write = (*write + 1) % RING;
                ring[*write] = *t;
                *count += 1;
            }
            if on {
                let weigh = |t: usize| Some((t % 1000) as u32 * 100);
                let moved = q.lanes.begin(ring, *read, *count, 5, weigh);
                assert!(moved <= AHEAD);
                q.moved.fetch_add(moved, Relaxed);
            }
            for _ in 0..5 {
                *write = (*write + 1) % RING;
                ring[*write] = 0;
                *count += 1;
            }
            drop(g);
            q.pushed.notify_all();
            if batch % 5 == 0 {
                q.on.store(!on, Release);
            }
            for t in threads {
                t.join().unwrap();
            }
            let mut runs = std::mem::take(&mut *q.runs.lock().unwrap());
            runs.sort_unstable();
            assert_eq!(runs, tasks, "batch {batch}");
            // Nothing is left behind that would take a lane from the next.
            assert_eq!(q.lanes.room(5), AHEAD);
            q.done.lock().unwrap().clear();
        }
        said.send(q.moved.load(Relaxed)).unwrap();
    });
    let moved = end
        .recv_timeout(Duration::from_secs(120))
        .expect("the recorders wait for one another, or a task was lost");
    assert!(moved > 400, "{moved} went ahead");
}

#[test]
fn off_is_the_titles_order() {
    let lanes = Lanes::new();
    let mut ring = ring_of(0, &[1, 60, 2, 50, 3, 0]);
    // What was taken ahead before the switch went off gives its lane back
    // when it has run.
    assert_eq!(lanes.begin(&mut ring, 0, 6, 5, weight), 2);
    lanes.ran(60);
    lanes.ran(50);
    lanes.ran(1);
    assert_eq!(lanes.room(5), AHEAD);
}

#[test]
fn what_a_phase_takes_is_averaged_and_kept_apart() {
    let took = Took([const { AtomicU64::new(0) }; 512]);
    assert_eq!(took.of(25, 0x111_C540), 0);
    took.note(25, 0x111_C540, 8_000);
    assert_eq!(took.of(25, 0x111_C540), 8_000);
    took.note(25, 0x111_C540, 0);
    assert_eq!(took.of(25, 0x111_C540), 7_000);
    assert_eq!(took.of(24, 0x111_C540), 0);
    took.note(1, 0x15B_4AA0, 1_000_000);
    assert_eq!(took.longest(6), [(1, 50_000), (25, 7_000)]);
}

#[test]
fn a_frames_batches_add_up_and_the_longest_names_its_last_phase() {
    let s = Spans::new();
    let batch = |ends: &[(u32, u64)]| {
        assert!(s.open());
        assert!(!s.open());
        let begin = s.begin.load(Relaxed);
        for (id, after) in ends {
            s.ran(*id, begin + after);
        }
        s.ended.store(true, Relaxed);
    };
    batch(&[(7, 4_000), (9, 9_000), (8, 6_000)]);
    batch(&[(3, 2_000)]);
    s.close();
    assert_eq!(s.total.load(Relaxed), 11_000);
    let stats = Stats::new();
    stats.frame(&s, 12_000);
    // One without parallel phases.
    stats.frame(&s, 1_000);
    let line = stats.line("on").unwrap();
    assert!(line.contains("frames=1 "), "{line}");
    assert!(line.contains("span_p50_ms=11.0 span_p90_ms=11.0"), "{line}");
    assert!(line.contains("last_phase=9 (100%)"), "{line}");
    assert!(line.contains("tasks_a_frame=4"), "{line}");
    assert_eq!(stats.line("on"), None);
}
