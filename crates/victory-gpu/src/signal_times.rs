//! `VICTORY_SIGNAL_TIMES=1` (launch time, off; release builds too): how long
//! the title's queue `Signal`s take to reach its fence (cpath, main 11-30,
//! after run 861's trace: the title's render thread spins ~18 ms a frame
//! in its frame-latency limiter on one of these fences, read straight from
//! memory, `fence::gpu_address`).
//!
//! Each signal is stamped when the title calls it ([`called`]), when it goes
//! into the line behind the flights sent ahead ([`sent`], with the newest
//! flight's host fence value it stands behind), and when the fence is set
//! ([`set`]). A watcher thread stamps the host fence's completions, so the
//! time from the call to the set splits into: held in the queue until our
//! submitting thread sends it; sent until the card has run the flight it
//! stands behind; card done until the value is set (landing: read-backs,
//! merges, the relay's turn). One line every 2 s, means and p90s.

#![cfg(windows)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether signals are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SIGNAL_TIMES").is_some_and(|v| v == "1"))
}

struct Stamp {
    called: Instant,
    sent: Option<(Instant, u64)>,
    /// The newest submission ahead of it still being taken apart and
    /// recorded (`VICTORY_ECL_ASYNC`'s mark), if any.
    pending: Option<u64>,
    /// The queue it was called on.
    queue: usize,
}

#[derive(Default)]
struct State {
    pending: HashMap<(usize, u64), Stamp>,
    /// Per finished signal since the line: µs held, sent → card done,
    /// card done → set, call → set.
    held: Vec<u64>,
    to_card: Vec<u64>,
    landing: Vec<u64>,
    total: Vec<u64>,
    /// Of `held`: until the newest submission ahead was picked by the
    /// expander (its recordings done), expanded (its mark resolved), and
    /// from there until sent (the submitting thread's serial release).
    recording: Vec<u64>,
    expanding: Vec<u64>,
    after: Vec<u64>,
    /// When each submission was picked and when its mark was resolved.
    picked: HashMap<u64, Instant>,
    resolved: HashMap<u64, Instant>,
    /// Of `after` (main 11-30, S0): the send that carried the signal's own
    /// parts, the sends before it, its queue standing at an unmet wait for
    /// another queue's fence or a memory value (where no send ran), and
    /// the rest (our thread doing other things, or not running).
    own: Vec<u64>,
    earlier: Vec<u64>,
    fenced: Vec<u64>,
    other: Vec<u64>,
    /// The submitting thread's sends (`Host::execute_late`), recent first
    /// at the back.
    sends: VecDeque<(Instant, Instant)>,
    /// Per queue: since when its line stands at an unmet wait, and the
    /// stretches it stood.
    blocked: HashMap<usize, (Option<Instant>, VecDeque<(Instant, Instant)>)>,
    /// Set with no `sent` (not behind any flight) and not called through
    /// the queue (CPU `Signal`s).
    direct: u64,
    line_at: Option<Instant>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Host fence completions seen by the watcher: (value, when).
static DONE: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
static WATCHING: std::sync::Once = std::sync::Once::new();
static LATEST: AtomicU64 = AtomicU64::new(0);

fn state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// The title called `Signal(fence, value)` on a queue, behind the
/// submission marked `pending` still being recorded, if any.
pub(crate) fn called(fence: usize, value: u64, pending: Option<u64>, queue: usize) {
    if !on() {
        return;
    }
    let now = Instant::now();
    state(|s| {
        if s.pending.len() < 4096 {
            s.pending.insert(
                (fence, value),
                Stamp {
                    called: now,
                    sent: None,
                    pending,
                    queue,
                },
            );
        }
    });
}

/// The submitting thread sent a part (`Host::execute_late`) from `began`
/// until now.
pub(crate) fn sent_part(began: Instant) {
    let now = Instant::now();
    state(|s| {
        s.sends.push_back((began, now));
        if s.sends.len() > 4096 {
            s.sends.pop_front();
        }
    });
}

/// `queue`'s line stands at a wait not met (looked at by our thread).
pub(crate) fn blocked(queue: usize) {
    if !on() {
        return;
    }
    let now = Instant::now();
    state(|s| {
        let b = s.blocked.entry(queue).or_default();
        b.0.get_or_insert(now);
    });
}

/// `queue`'s line passed a wait.
pub(crate) fn unblocked(queue: usize) {
    if !on() {
        return;
    }
    let now = Instant::now();
    state(|s| {
        if let Some(b) = s.blocked.get_mut(&queue)
            && let Some(since) = b.0.take()
        {
            b.1.push_back((since, now));
            if b.1.len() > 1024 {
                b.1.pop_front();
            }
        }
    });
}

/// µs of `[a, b)` inside `[from, to)`.
fn overlap(a: Instant, b: Instant, from: Instant, to: Instant) -> u64 {
    let (lo, hi) = (a.max(from), b.min(to));
    hi.saturating_duration_since(lo).as_micros() as u64
}

/// `[from, to)` of a signal of `queue` sent at `to`, split: the send
/// that carried it (the last one ending by `to`), the sends before it,
/// its queue standing at an unmet wait while no send ran, the rest.
fn split_after(s: &State, queue: usize, from: Instant, to: Instant) -> [u64; 4] {
    let all = to.saturating_duration_since(from).as_micros() as u64;
    let sends: Vec<(Instant, Instant)> = s
        .sends
        .iter()
        .rev()
        .take_while(|&&(_, e)| e >= from)
        .filter(|&&(b, _)| b < to)
        .copied()
        .collect();
    // (Newest first: the first ending by `to` carried it.)
    let own_at = sends.iter().position(|&(_, e)| e <= to);
    let mut own = 0;
    let mut earlier = 0;
    for (k, &(b, e)) in sends.iter().enumerate() {
        let o = overlap(b, e, from, to);
        if Some(k) == own_at {
            own += o;
        } else {
            earlier += o;
        }
    }
    let mut fenced = 0;
    if let Some((open, stretches)) = s.blocked.get(&queue) {
        let mut parts: Vec<(Instant, Instant)> = stretches
            .iter()
            .filter(|&&(_, e)| e >= from)
            .copied()
            .collect();
        if let Some(since) = open {
            parts.push((*since, to));
        }
        for (b, e) in parts {
            let o = overlap(b, e, from, to);
            let under_sends: u64 = sends
                .iter()
                .map(|&(sb, se)| overlap(sb, se, b.max(from), e.min(to)))
                .sum();
            fenced += o.saturating_sub(under_sends);
        }
    }
    let other = all.saturating_sub(own + earlier + fenced);
    [own, earlier, fenced, other]
}

/// `victory-ecl` picked the submission marked `id`: its recordings are
/// done ([`resolved`] when its parts are in the line).
pub(crate) fn picked(id: u64) {
    stamp(id, true);
}

/// The submission marked `id` has been taken apart, its parts in its line.
pub(crate) fn resolved(id: u64) {
    stamp(id, false);
}

fn stamp(id: u64, picked: bool) {
    if !on() {
        return;
    }
    let now = Instant::now();
    state(|s| {
        let map = if picked {
            &mut s.picked
        } else {
            &mut s.resolved
        };
        if map.len() > 8192 {
            map.clear();
        }
        map.insert(id, now);
    });
}

/// The signal went into the line behind the flight with host fence value
/// `behind` (0: none).
pub(crate) fn sent(fence: usize, value: u64, behind: u64) {
    if !on() {
        return;
    }
    watch();
    let now = Instant::now();
    state(|s| {
        if let Some(p) = s.pending.get_mut(&(fence, value)) {
            p.sent = Some((now, behind));
        }
    });
}

/// The fence was set to `value`.
pub(crate) fn set(fence: usize, value: u64) {
    if !on() {
        return;
    }
    let now = Instant::now();
    let us = |a: Instant, b: Instant| b.saturating_duration_since(a).as_micros() as u64;
    let line = state(|s| {
        match s.pending.remove(&(fence, value)) {
            Some(Stamp {
                called,
                sent: Some((sent, behind)),
                pending,
                queue,
            }) => {
                let done = card_done(behind).unwrap_or(now).max(sent).min(now);
                let at = |m: &HashMap<u64, Instant>| {
                    pending
                        .and_then(|id| m.get(&id).copied())
                        .unwrap_or(called)
                        .clamp(called, sent)
                };
                let picked = at(&s.picked);
                let resolved = at(&s.resolved).max(picked);
                s.recording.push(us(called, picked));
                s.expanding.push(us(picked, resolved));
                s.after.push(us(resolved, sent));
                let [own, earlier, fenced, other] = split_after(s, queue, resolved, sent);
                s.own.push(own);
                s.earlier.push(earlier);
                s.fenced.push(fenced);
                s.other.push(other);
                s.held.push(us(called, sent));
                s.to_card.push(us(sent, done));
                s.landing.push(us(done, now));
                s.total.push(us(called, now));
            }
            Some(Stamp {
                called, sent: None, ..
            }) => {
                s.held.push(us(called, now));
                s.to_card.push(0);
                s.landing.push(0);
                s.total.push(us(called, now));
            }
            None => s.direct += 1,
        }
        let at = *s.line_at.get_or_insert(now);
        if now.duration_since(at).as_secs_f64() < 2.0 {
            return None;
        }
        s.line_at = Some(now);
        let secs = now.duration_since(at).as_secs_f64();
        let out = (
            s.total.len() as f64 / secs,
            stat(&mut s.held),
            stat(&mut s.to_card),
            stat(&mut s.landing),
            stat(&mut s.total),
            s.direct as f64 / secs,
            s.pending.len(),
            [
                stat(&mut s.recording),
                stat(&mut s.expanding),
                stat(&mut s.after),
            ],
            [
                stat(&mut s.own),
                stat(&mut s.earlier),
                stat(&mut s.fenced),
                stat(&mut s.other),
            ],
        );
        s.own.clear();
        s.earlier.clear();
        s.fenced.clear();
        s.other.clear();
        s.recording.clear();
        s.expanding.clear();
        s.after.clear();
        s.held.clear();
        s.to_card.clear();
        s.landing.clear();
        s.total.clear();
        s.direct = 0;
        Some(out)
    });
    if let Some((
        rate,
        held,
        to_card,
        landing,
        total,
        direct,
        pending,
        [rec, exp, after],
        [own, earlier, fenced, other],
    )) = line
    {
        tracing::info!(
            "signal times (VICTORY_SIGNAL_TIMES): of the wait for our submitting thread {:.1} ms mean: the send carrying the signal's own parts {:.1} ({:.1} p90), sends before it {:.1} ({:.1}), its queue standing at an unmet wait for another queue's fence or a memory value {:.1} ({:.1}), the rest (our thread elsewhere or not running) {:.1} ({:.1})",
            after.0,
            own.0,
            own.1,
            earlier.0,
            earlier.1,
            fenced.0,
            fenced.1,
            other.0,
            other.1,
        );
        let [picks, inversions, inverted_us] = crate::list_defer::order_counts();
        tracing::info!(
            "signal times (VICTORY_SIGNAL_TIMES): the list pool took {picks} recordings, {inversions} of them while one further back was named by a submission ({:.1} ms of recording run ahead of a named one; VICTORY_DEFER_SUBMITTED_FIRST takes the named one)",
            inverted_us as f64 / 1000.0
        );
        tracing::info!(
            "signal times (VICTORY_SIGNAL_TIMES): {rate:.1} queue signals/s; ms mean (p90): held in the queue until sent {:.1} ({:.1}) [until the submission ahead was recorded and picked by victory-ecl {:.1} ({:.1}), taken apart {:.1} ({:.1}), then until our submitting thread sent it {:.1} ({:.1})], sent until the card ran its flight {:.1} ({:.1}), card done until the fence is set {:.1} ({:.1}), call to set {:.1} ({:.1}); {direct:.1}/s set with no queue call; {pending} pending",
            held.0,
            held.1,
            rec.0,
            rec.1,
            exp.0,
            exp.1,
            after.0,
            after.1,
            to_card.0,
            to_card.1,
            landing.0,
            landing.1,
            total.0,
            total.1,
        );
    }
}

/// Mean and p90 in ms of µs samples.
fn stat(v: &mut [u64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_unstable();
    let mean = v.iter().sum::<u64>() as f64 / v.len() as f64 / 1000.0;
    let p90 = v[(v.len() * 9 / 10).min(v.len() - 1)] as f64 / 1000.0;
    (mean, p90)
}

/// When the watcher saw the host fence reach `value`.
fn card_done(value: u64) -> Option<Instant> {
    if value == 0 {
        return None;
    }
    let d = DONE.lock().unwrap_or_else(|e| e.into_inner());
    d.iter().find(|&&(v, _)| v >= value).map(|&(_, t)| t)
}

/// Starts the watcher once: it waits for each next value of the host fence
/// and notes when it came.
fn watch() {
    WATCHING.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-signal-times".into())
            .spawn(|| {
                use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
                let Some(host) = crate::host::host() else {
                    return;
                };
                // SAFETY: a plain event of our own.
                let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
                    return;
                };
                loop {
                    // At the relay's priority (`VICTORY_GATING_RELAY`): the
                    // watcher at 8 behind a relay at 10 notes fences late
                    // (Neon, reviews/neon-relay-fence-gap-2026-12-01.md).
                    crate::gating_priority::apply_relay();
                    // SAFETY: a plain query.
                    let c = unsafe { host.host_fence().GetCompletedValue() };
                    if c > LATEST.load(Relaxed) && c != u64::MAX {
                        LATEST.store(c, Relaxed);
                        let mut d = DONE.lock().unwrap_or_else(|e| e.into_inner());
                        d.push_back((c, Instant::now()));
                        if d.len() > 8192 {
                            d.pop_front();
                        }
                    }
                    // SAFETY: the host's fence and our event; a timeout so
                    // that a stopped card does not hold the thread.
                    unsafe {
                        if host
                            .host_fence()
                            .SetEventOnCompletion(c.saturating_add(1), event)
                            .is_ok()
                        {
                            WaitForSingleObject(event, 50);
                        } else {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
            });
    });
}
