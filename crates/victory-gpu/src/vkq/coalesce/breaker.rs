//! The stall breaker: a thread that flushes what is parked when it is too
//! old, when a queue runs dry, or when a poll of the title's asks for it.

use super::*;

/// The stall breaker: started with the first parked call. F3 (T3.3 §6,
/// `VICTORY_VK_POLL_KICK`): it also runs the flushes a fence poll asks
/// for ([`kick`]), so they leave the polling title thread.
pub(super) fn start_breaker() {
    let stall = env().stall_ns;
    if stall == 0 || BREAKER.swap(true, Ordering::AcqRel) {
        return;
    }
    let tick = Duration::from_nanos((stall / 4).clamp(1_000_000, 10_000_000));
    let spawned = std::thread::Builder::new()
            .name("vk-ecl-stall".into())
            .spawn(move || {
                loop {
                    // Wave 18B: with lists parked, a short poll for a dry
                    // card (the first park wakes this one from its tick).
                    let dry_poll = crate::w18b_opt();
                    let wait = if dry_poll && PENDING.load(Ordering::Acquire) > 0 {
                        W18B_DRY_POLL.min(tick)
                    } else {
                        tick
                    };
                    // Woken early by a kick (`unpark`; a kick that comes
                    // before this park makes it return at once).
                    // vk-record-idle: the breaker flushes parked lists to a
                    // dry card; at normal priority it waited ready a median
                    // 42 us, p90 1.6 ms, p99 9.9 ms after each wake
                    // (`VICTORY_VK_FEED_PRIO`).
                    victory_vk::feed_prio::apply(victory_vk::feed_prio::NORMAL);
                    std::thread::park_timeout(wait);
                    let kicked = KICKED.swap(false, Ordering::AcqRel);
                    let dry_woken = DRY_WOKEN.swap(false, Ordering::AcqRel);
                    let n = PENDING.load(Ordering::Acquire);
                    let (reason, limit) = if kicked {
                        (FlushReason::Poll, env().cfg.max_age_ns)
                    } else {
                        (FlushReason::Stall, stall)
                    };
                    if n == 0 {
                        continue;
                    }
                    let aged = clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) >= limit;
                    // Wave 18B: a lock-free look first (graphics or compute
                    // dry, the pipe empty); the batches' own queues are
                    // looked at again under `CO`.
                    let dry = !aged
                        && dry_poll
                        && backend().is_some_and(|b| {
                            starving(b, QueueKind::Graphics) || starving(b, QueueKind::Compute)
                        });
                    if !aged && !dry {
                        continue;
                    }
                    // A title thread holding `CO` is flushing or parking:
                    // it publishes; look again next tick (or next kick).
                    let Ok(mut g) = CO.try_lock() else {
                        continue;
                    };
                    // T2.3 v2 (C2): with the pipe full, nothing is taken
                    // (no wait for room while holding `CO`); next tick.
                    if !pipe::room() {
                        pipe::refused(false);
                        continue;
                    }
                    let c = co(&mut g);
                    let flushes = if aged {
                        c.core.flush_if_older(reason, limit, clock())
                    } else if backend().is_some_and(|b| {
                        (0..3).any(|qi| {
                            c.core.pending_calls_on(qi) > 0 && starving(b, kind_of(qi))
                        })
                    }) {
                        W18B_DRY_TICK.fetch_add(1, Ordering::Relaxed);
                        if dry_woken {
                            W39_DRY_WAKE_FLUSH.fetch_add(1, Ordering::Relaxed);
                        }
                        c.core.flush(FlushReason::Idle)
                    } else {
                        Vec::new()
                    };
                    for f in flushes {
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if aged && !kicked && SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                lists = f.lists,
                                queue = f.qi,
                                stall_ms = stall / 1_000_000,
                                "vk: parked ExecuteCommandLists flushed by the stall breaker                                  (no title call flushed them; said 8 times)"
                            );
                        }
                        if aged && kicked {
                            KICK_FLUSHES.fetch_add(1, Ordering::Relaxed);
                        }
                        run(&mut c.flush_tids, f, Push::Block);
                    }
                    publish(c);
                }
            });
    if let Ok(h) = spawned {
        let _ = BREAKER_THREAD.set(h.thread().clone());
        // W39-3: the watcher wakes it when a queue runs dry.
        victory_vk::submit::set_queue_dry_hook(on_queue_dry);
    }
}

/// The breaker's thread, once it runs.
pub(super) static BREAKER_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();

// ---- W39-3 (12-13): a queue that runs dry wakes the breaker ----------
//
// Run 2339 (m1 intro cutscene), checked against the code: Wave 18B
// already flushes a call at its park when its queue is starving
// (`w18b_dry_park`), and the breaker polls every [`W18B_DRY_POLL`] (1 ms)
// while anything is parked and flushes on a dry card (`w18b_dry_tick`).
// Both are counted as `idle=` in the 10 s line: `idle=209/259` were those
// flushes working (+68 park and +100 tick in the 23:21:04 split; one tick
// can flush several queues' batches). The `stall=` flushes (8 warnings,
// 7 a split at most) came with the card 95-100% busy (the `host` line:
// "nothing of ours queued 0.1-1.9 ms") at cuts where the title made no
// call for 20 ms (first binds, a budget reclaim at 23:19:08 and
// 23:19:32): not dry, so neither 18B check could fire, and an earlier
// flush would only have queued behind busy work. No fence poll was
// waiting on them either (a poll past the age kicks the breaker:
// `poll=`). Those flushes cost nothing and stay.
//
// The gap left: a batch parked while its queue was busy waits up to the
// 1 ms poll after the queue drains (`w18b_dry_tick` grew 100-1200 a
// split). With `VICTORY_VK_COALESCE_DRY_FLUSH` (toggled!, on; `=0`: the
// poll alone), the submitter's watcher, which wakes on every
// completion, reports a graphics or compute queue the moment it has
// completed everything handed to Vulkan
// (`victory_vk::submit::set_queue_dry_hook`), and with lists parked
// that unparks the breaker, whose 18B check then flushes at once.
// `w39_dry_wake=` / `w39_dry_wake_flush=` in the 10 s line (since the
// start): the wakes, and the breaker passes after one that flushed.

/// `VICTORY_VK_COALESCE_DRY_FLUSH` (on; `=0` off).
pub(in crate::vkq) fn dry_flush_on() -> bool {
    crate::toggled!("VICTORY_VK_COALESCE_DRY_FLUSH", on)
}

/// The breaker was unparked by a queue going dry ([`on_queue_dry`]).
static DRY_WOKEN: AtomicBool = AtomicBool::new(false);
pub(in crate::vkq) static W39_DRY_WAKE: AtomicU64 = AtomicU64::new(0);
pub(in crate::vkq) static W39_DRY_WAKE_FLUSH: AtomicU64 = AtomicU64::new(0);

/// Whether queue `qi` going dry wakes the breaker: the switch and 18B
/// on, lists parked, and graphics or compute (nothing parks on
/// transfer).
pub(in crate::vkq) fn dry_wake_wanted(on: bool, w18b: bool, pending: usize, qi: usize) -> bool {
    on && w18b && pending > 0 && qi < 2
}

/// The watcher's hook (on its thread: no lock, no wait).
fn on_queue_dry(qi: usize) {
    if !dry_wake_wanted(
        dry_flush_on(),
        crate::w18b_opt(),
        PENDING.load(Ordering::Acquire),
        qi,
    ) {
        return;
    }
    let Some(t) = BREAKER_THREAD.get() else {
        return;
    };
    DRY_WOKEN.store(true, Ordering::Release);
    W39_DRY_WAKE.fetch_add(1, Ordering::Relaxed);
    t.unpark();
}

// ---- Wave 18B: flush when the card has run dry ----------------------
//
// Run 2072 (house-fast, async compute): the card had nothing of ours
// queued 6-8 ms a frame while the pure card time was ~30 ms. A parked
// batch goes at the next ECL past the age limit, a fence poll past it
// (kick), a present or wait, or the 20 ms stall breaker; nothing looked
// at the card. With `crate::w18b_opt` (lap-flippable; off: the code
// above as it was), a batch also goes when nothing feeds its queue:
// the queue's timeline has reached all that was handed to Vulkan and no
// flush job is queued or running on `vk-pipe-submit`. Checked at the
// park (the call's own batch flushes at once, `Idle`) and by the
// breaker every [`W18B_DRY_POLL`] while anything is parked (all
// batches go, oldest first, `Idle`). Coalescing is unchanged while the
// card has work: a dry card gains nothing from a fuller batch.

/// The backend the parked calls were made against (set at the first).
pub(super) static BACKEND: std::sync::atomic::AtomicPtr<Backend> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
/// The breaker's poll for a dry card while lists are parked.
const W18B_DRY_POLL: Duration = Duration::from_millis(1);
/// Calls whose batch flushed at the park on a dry card, and breaker
/// polls that flushed for one (since the start).
pub(in crate::vkq) static W18B_DRY_PARK: AtomicU64 = AtomicU64::new(0);
pub(in crate::vkq) static W18B_DRY_TICK: AtomicU64 = AtomicU64::new(0);

pub(super) fn backend() -> Option<&'static Backend> {
    let p = BACKEND.load(Ordering::Acquire);
    // SAFETY: only ever a `&'static Backend` ([`execute`]).
    (!p.is_null()).then(|| unsafe { &*p })
}

/// Nothing feeds `kind`'s queue: no flush job is queued or running on
/// the pipe (none without it) and the queue has completed everything
/// handed to Vulkan (nothing held in the submitter's line).
pub(super) fn starving(b: &Backend, kind: QueueKind) -> bool {
    pipe::q().is_none_or(|p| p.heavy_out() == 0) && b.submit.handle().queue_idle(kind)
}
/// A fence poll asked the breaker for an age flush ([`kick`]).
static KICKED: AtomicBool = AtomicBool::new(false);
/// Kicks given and flushes the breaker ran for them (cumulative).
pub(in crate::vkq) static KICKS: AtomicU64 = AtomicU64::new(0);
pub(in crate::vkq) static KICK_FLUSHES: AtomicU64 = AtomicU64::new(0);

/// F3 (T3.3 §6; `VICTORY_VK_POLL_KICK`, toggled!, on; `=0` off): a fence
/// poll that finds parked lists past the age limit, on a fence with no
/// parked signal, does not flush them itself: it wakes the breaker,
/// which does (WPR 1684: `GetCompletedValue` from the title's bump
/// allocator ran whole flushes, `sync_heaps` included, on the render
/// workers, 1.8 thread-ms a frame). False when there is no breaker
/// (`VICTORY_VK_ECL_COALESCE_STALL_MS=0`): the caller polls as before.
pub(in crate::vkq) fn kick() -> bool {
    if !crate::toggled!("VICTORY_VK_POLL_KICK", on) {
        return false;
    }
    if PENDING.load(Ordering::Acquire) == 0 || IN_FLUSH.with(Cell::get) {
        return true;
    }
    if clock().saturating_sub(SINCE_NS.load(Ordering::Acquire)) < env().cfg.max_age_ns {
        return true;
    }
    let Some(t) = BREAKER_THREAD.get() else {
        return false;
    };
    if !KICKED.swap(true, Ordering::AcqRel) {
        KICKS.fetch_add(1, Ordering::Relaxed);
        t.unpark();
    }
    true
}
