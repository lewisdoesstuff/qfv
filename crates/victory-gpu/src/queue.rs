//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<Vec<Held>>,
    /// `VICTORY_BACKEND=vk`: the queue's side in the backend (`crate::vkq`).
    /// `None` on D3D12.
    #[cfg(feature = "vk")]
    vk: Option<crate::vkq::QueueVk>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(crate::fence::Kept, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's, due after what it holds before it.
    Signal(crate::fence::Kept, u64),
    /// With [`behind`]: the submission at the head of the line is being
    /// prepared and sent by our thread, with the line unlocked, so the
    /// title can add to its end meanwhile; whatever is added stays behind
    /// this (the line is not empty), signals too.
    Running,
    /// With [`present_behind`]: the title's present of a frame, due after
    /// what the queue holds before it: the host texture shown, the state
    /// the title's lists leave it in, and the frame's number.
    Present(
        windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        u32,
        u64,
    ),
    /// With `VICTORY_ECL_ASYNC` (`crate::ecl_async`): a submission made
    /// and not taken apart yet (its number). `victory-ecl` puts its parts
    /// here when its recordings have run; the line stops at it until then.
    Pending(u64),
}

/// Presents that are in a queue's line and have not run ([`Held::Present`]).
#[cfg(windows)]
static PRESENTS_HELD: AtomicU64 = AtomicU64::new(0);

/// Notified when a present held in a line has been shown.
#[cfg(windows)]
static PRESENT_SHOWN: (std::sync::Mutex<()>, std::sync::Condvar) =
    (std::sync::Mutex::new(()), std::sync::Condvar::new());

/// Since the start: presents that waited for the last to be shown, their
/// µs, and those that waited the most (250 ms) and ran the old way.
#[cfg(windows)]
pub(crate) static PRESENT_WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `VICTORY_ECL_ASYNC`: waits (at most 250 ms) until no present is held in
/// a line. The most: a line standing at a wait the title meets only after
/// this present would never show the last; then this present runs the old
/// way, as before.
#[cfg(windows)]
fn await_presents_shown() -> bool {
    if PRESENTS_HELD.load(Ordering::Acquire) == 0 {
        return true;
    }
    let began = std::time::Instant::now();
    let most = std::time::Duration::from_millis(250);
    let mut guard = lock(&PRESENT_SHOWN.0);
    while PRESENTS_HELD.load(Ordering::Acquire) != 0 {
        let left = most.saturating_sub(began.elapsed());
        if left.is_zero() {
            PRESENT_WAITS[2].fetch_add(1, Ordering::Relaxed);
            PRESENT_WAITS[0].fetch_add(1, Ordering::Relaxed);
            PRESENT_WAITS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            drop(guard);
            #[cfg(feature = "diagnostics")]
            dump_held();
            return false;
        }
        // A short slice too: the count may fall between the look and the wait.
        guard = PRESENT_SHOWN
            .1
            .wait_timeout(guard, left.min(std::time::Duration::from_millis(2)))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    PRESENT_WAITS[0].fetch_add(1, Ordering::Relaxed);
    PRESENT_WAITS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    true
}

/// What each queue's line holds when a present has waited the most for
/// the last to be shown (the first 4 times; diagnostics builds): run 917
/// (3 title frames in flight) had presents wait 250 ms before the card
/// hung. For a wait: the title's fence, the value, where the fence is now,
/// and the title's own `Signal`s for it not reached yet, so a fence the
/// title signals only after a later present tells itself apart from one
/// whose signal we hold or never forward.
#[cfg(all(windows, feature = "diagnostics"))]
fn dump_held() {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let said = SAID.fetch_add(1, Ordering::Relaxed);
    if said >= 4 {
        return;
    }
    let queues = lock(&WAITING).clone();
    // Signals held in any line, by fence: (value, queue).
    let mut held_signals: Vec<(usize, u64, usize)> = Vec::new();
    let mut lines: Vec<(usize, u32, Vec<String>, usize)> = Vec::new();
    for &q in &queues {
        let this = q as This;
        let held = lock(&queue(this).held);
        let mut items = Vec::new();
        for h in held.iter() {
            if let Held::Signal(fence, value) = h {
                held_signals.push((fence.at(), *value, q));
            }
        }
        for h in held.iter().take(32) {
            items.push(match h {
                Held::Wait(fence, value) => {
                    let now = crate::fence::completed(fence.at() as This);
                    let (asked, highest) = crate::fence::pace::asked_for(fence.at());
                    format!(
                        "WAIT fence {:#x} for {value} (now {now}{}); the title's Signals not reached: {asked}{}",
                        fence.at(),
                        if now >= *value { ", met" } else { "" },
                        highest.map_or(String::new(), |(v, frame)| format!(
                            ", highest {v} asked in frame {frame}"
                        )),
                    )
                }
                Held::Value(wait) => format!(
                    "VALUE {wait:?} (met now: {}){}",
                    value_met(wait),
                    value_owner(wait.address())
                ),
                Held::Run(lists, _) => format!("RUN {} lists", lists.len()),
                Held::Signal(fence, value) => format!(
                    "SIGNAL fence {:#x} to {value} (now {})",
                    fence.at(),
                    crate::fence::completed(fence.at() as This)
                ),
                Held::Running => "RUNNING".to_string(),
                Held::Pending(id) => format!("PENDING submission {id}"),
                Held::Present(_, _, frame) => format!("PRESENT frame {frame}"),
            });
        }
        lines.push((q, queue(this).kind, items, held.len()));
    }
    tracing::warn!(
        dump = said + 1,
        frame = presented(),
        queues = lines.len(),
        "a present waited 250 ms for the last to be shown: what the queues hold (VICTORY_ECL_ASYNC)"
    );
    for (q, kind, items, len) in &lines {
        tracing::warn!(
            queue = format_args!("{q:#x}"),
            kind,
            held = len,
            "a queue's line, from its head (at most 32):\n  {}",
            items.join("\n  ")
        );
    }
    // A wait whose fence a line further on signals: the line order decides.
    for &(fence, value, q) in &held_signals {
        tracing::warn!(
            fence = format_args!("{fence:#x}"),
            value,
            queue = format_args!("{q:#x}"),
            "a signal held in a line"
        );
    }
}

/// A value wait's address by owner (reaudit/limiter-slots §3.5): an upload
/// block, the 2-slot arena, or an object of the 48-byte entry pools with
/// its sequence (+8) and "retired up to" (+0xC).
#[cfg(all(windows, feature = "diagnostics"))]
fn value_owner(address: u64) -> String {
    #[cfg(not(test))]
    {
        let (owner, i, slot, frame) = crate::limiter::owner_of(address);
        let pool = crate::limiter::pool_object_of(address)
            .map_or(String::new(), |(obj, seq, retired)| {
                format!(", pool object {obj:#x}: +8 {seq}, +0xC {retired}")
            });
        let what = match owner {
            1 => format!("upload block {i}"),
            2 => format!("arena slot {i} (index now {slot})"),
            _ => "other".to_string(),
        };
        format!(" [{what}; title frame {frame}{pool}]")
    }
    #[cfg(test)]
    {
        let _ = address;
        String::new()
    }
}

/// `VICTORY_ECL_ASYNC`: presents in a row that waited the most for the
/// last to be shown and went behind it anyway ([`present_now`]).
static PRESENTS_BEHIND_ANYWAY: AtomicU64 = AtomicU64::new(0);

/// How many presents in a row may go behind a last one not shown (each
/// after 250 ms) before one runs the old way, by force: a line held for
/// good (a wait never met) is not kept across frames.
const BEHIND_ANYWAY_MOST: u64 = 4;

/// Whether a present goes behind the queue's line and returns at once
/// (`VICTORY_ASYNC_PRESENT`, on by default since base29, `0` off; needs [`behind`] and presents that do not
/// settle the flights, `crate::host::late_free_present`).
///
/// Why: with [`behind`] our thread prepares and sends the submissions, but
/// the title's present still ran the line itself first, that is: it stood
/// until our thread had prepared every submission of the frame. Run 225's
/// frame log (the cell, 136 ms a frame): the title's render thread is 77 ms
/// of every frame inside the present waiting for that, using 3 ms of
/// processor itself, and only then begins to record the next frame (about
/// 57 ms), during which our thread has nothing to prepare. The two phases
/// ran one after the other.
///
/// With the switch the present is one more thing in the line
/// ([`Held::Present`]): our thread shows the frame when it gets there, in
/// order, and the title records the next frame meanwhile.
///
/// The title is one frame ahead at most: a present that finds the one
/// before it still in a line runs the old way (the lines first, then
/// itself), and so does a frame that is saved or listed, and a present
/// that finds its queue's line empty. A wait nothing ever meets is
/// therefore still forced, by the present after it.
///
/// What it assumes, beyond what [`behind`] does: title memory a submission
/// reads stays as it was until the submission's fence is signalled, also
/// across the title's present. On the console the card reads that memory
/// when it runs the list, after the present call has returned.
///
/// `VICTORY_ASYNC_PRESENT=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log, for measuring it in one scene.
#[cfg(windows)]
fn present_behind() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        // On by default since base29 (run 215); `0` off.
        let asked = crate::switches::mode_unless_0(std::env::var("VICTORY_ASYNC_PRESENT").ok().as_deref());
        let mode = if asked != 0 && behind() && crate::host::late_free_present() { asked } else { 0 };
        if mode != 0 {
            tracing::info!("presents go behind the queue's line and return at once (VICTORY_ASYNC_PRESENT=1; alt: in turn)");
        }
        mode
    });
    match mode {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "presents behind the line from now (VICTORY_ASYNC_PRESENT=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// With [`present_behind`]: puts the present of the next frame behind what
/// the queue `this` holds. False if it has to run the old way.
#[cfg(windows)]
fn send_behind(this: This, planes: u32, plane_parameters: *const Plane, anyway: bool) -> bool {
    if this.is_null() || planes == 0 || (!anyway && PRESENTS_HELD.load(Ordering::Relaxed) != 0) {
        return false;
    }
    let frame = FRAMES.load(Ordering::Relaxed) + 1;
    // A frame that is saved or listed is read back at once.
    #[cfg(feature = "diagnostics")]
    if crate::capture::wanted(frame) || crate::capture::listed(frame) {
        return false;
    }
    #[cfg(not(feature = "diagnostics"))]
    if crate::capture::wanted(frame) {
        return false;
    }
    // SAFETY: the title passes `planes` plane descriptions.
    let Some(plane) = (unsafe { plane_parameters.as_ref() }) else {
        return false;
    };
    if plane.count == 0 || plane.resources.is_null() {
        return false;
    }
    // SAFETY: the plane lists `count` resources.
    let resource = unsafe { *plane.resources };
    let Some(texture) = crate::resource::host_resource(resource) else {
        return false;
    };
    // The state the lists recorded so far leave the texture in: what our
    // copy finds it in when it runs behind them (looked at, not changed).
    const COPY_SOURCE: u32 = 0x800;
    let state = crate::resource::host_transition(resource, COPY_SOURCE)
        .map_or(COPY_SOURCE, |(_, before)| before);
    crate::resource::host_transition(resource, state);
    let texture = texture.clone();
    let sent = hold(this, || {
        PRESENTS_HELD.fetch_add(1, Ordering::Relaxed);
        Held::Present(texture, state, frame)
    });
    if sent {
        PRESENTS_BEHIND.fetch_add(1, Ordering::Relaxed);
        wake();
    }
    sent
}

/// Presents sent behind their queue's line since the start
/// ([`send_behind`]), for the line every 512 of them.
#[cfg(windows)]
static PRESENTS_BEHIND: AtomicU64 = AtomicU64::new(0);

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits()
        && split()
        && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if !behind() && lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    // A frame shot learns that its frame's lists are being submitted.
    #[cfg(feature = "diagnostics")]
    if crate::shot::recording() {
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                crate::shot::submitted(h);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    // A frame shot learns that its frame's lists are being submitted.
    #[cfg(feature = "diagnostics")]
    if crate::shot::recording() {
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                crate::shot::submitted(h);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their tables' slots are free again, as in
        // `submit_cut` (fxceless af23c652, #1320: without it, with
        // `VICTORY_CUT_WAITS=0` every submission's slots stayed taken until
        // the title's reset).
        crate::list::tables_done(&lists[..cut]);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if !all && behind() {
        // A thread of ours runs what is free to run ([`behind`]).
        wake();
        return;
    }
    release_held_now(all);
}

/// Whether a submission is only put in its queue's line by the thread
/// that submits it, and prepared and sent by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT`, on by default since base29, `0` off; needs
/// flights and lists cut at their waits, both defaults).
///
/// Why: the profile of run 213 (292 ms a frame) has the title's render
/// thread inside `queue::execute` for 202 ms of every frame: 155 ms in
/// `Host::submit` (preparing: the copies of title memory, the write
/// watch, descriptors, textures; and waiting for flights), while its five
/// recording threads stand idle 78 % of the time and the card 43 %. The
/// title's thread does nothing with the result of that work: it only has
/// to be done before the lists run, in order.
///
/// With the switch a submission's lists are taken from the title's lists
/// (as they already are when the queue holds anything) and put behind
/// the queue's line; one thread of ours ([`worker`]) runs the line in
/// order. A signal of the queue goes behind them, as it does behind
/// anything held. Everything that must see earlier submissions done runs
/// the line itself first: a present, and every submission of ours that
/// is waited for ([`before_sync`]).
///
/// What it assumes: title memory a submission reads is not rewritten by
/// the title between its submit call and the moment our thread prepares
/// it, some milliseconds later. On the console the card reads that
/// memory when it runs the list, later still, so a title that rewrote it
/// earlier would be wrong there too.
#[cfg(windows)]
pub(crate) fn behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // On by default since base29 (run 215); `0` off.
        let on = crate::switches::on_unless_0(std::env::var_os("VICTORY_ASYNC_SUBMIT").as_deref())
            && crate::host::late()
            && cuts();
        if on {
            tracing::info!("submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)");
            let _ = std::thread::Builder::new().name("victory-submit".into()).spawn(worker);
        }
        on
    })
}

/// Whether there is something for [`worker`] to look at.
#[cfg(windows)]
static WORK: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

#[cfg(windows)]
fn wake() {
    *lock(&WORK.0) = true;
    WORK.1.notify_one();
}

/// The thread of [`behind`]: runs what queues hold as far as it is free
/// to run, each time something was added or a fence moved.
#[cfg(windows)]
fn worker() {
    crate::framelog::keep_on_fast_cores("victory-submit");
    crate::list_defer::note_submit_thread();
    loop {
        {
            let mut work = lock(&WORK.0);
            while !*work {
                work = WORK.1.wait(work).unwrap_or_else(|e| e.into_inner());
            }
            *work = false;
        }
        crate::gating_priority::apply();
        let started = std::time::Instant::now();
        let (user, kernel) = crate::framelog::thread_times();
        if crate::framelog::on() {
            crate::framelog::add(crate::framelog::T::WorkerLooks, 1);
            if crate::framelog::on_slow_core() {
                crate::framelog::add(crate::framelog::T::WorkerSlow, 1);
            }
        }
        release_held_now(false);
        let (user_now, kernel_now) = crate::framelog::thread_times();
        crate::framelog::add(
            crate::framelog::T::WorkerUs,
            started.elapsed().as_micros() as u64,
        );
        crate::framelog::add(
            crate::framelog::T::WorkerUserUs,
            user_now.saturating_sub(user),
        );
        crate::framelog::add(
            crate::framelog::T::WorkerKernelUs,
            kernel_now.saturating_sub(kernel),
        );
    }
}

#[cfg(windows)]
thread_local! {
    /// This thread is inside [`release_held_now`].
    static RELEASING_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether parts that follow one another in the queues' lines go to the
/// host as one submission (`VICTORY_JOIN_PARTS`: on by default since
/// base27, `=0` off; `alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log). Needs [`behind`]. Runs 176/177 (base26):
/// with it and `VICTORY_BACK_OWN_VIEW` 190 -> 179 ms a frame, preparing
/// 152 -> 128 ms.
///
/// Why: the title's lists wait for memory values (19 to 20 waits a frame
/// in the first rooms, each met by the bottom-of-pipe write of the part
/// before it), and every wait cuts a submission into parts: 29 host
/// submissions a frame from about 15 of the title's (run 238). Each part
/// is prepared on its own: 82 askings of the write watch, 666 refresh
/// steps, a heap sync, a merge under the flights in the air, and on the
/// card one list of ours that sends changed bytes and one that compares.
/// The title hands a frame over in one burst at the end of its recording,
/// then stands still until the line has finished it (its fence wait of
/// the next frame: run 238), so the parts are all in the lines when our
/// thread gets to them.
///
/// With the switch the thread that runs the lines takes parts off them
/// in the order they would have run and gives them to the host together:
/// the same host lists in the same order, prepared once. Between two
/// parts a wait passes if memory meets it, if a write of a flight in the
/// air is known to meet it, or if a bottom-of-pipe write of a part taken
/// before it meets it (that part is ahead of it in the joined
/// submission, which is the order the wait asks for). A signal met
/// behind parts not sent yet is delivered right behind the joined
/// submission: never before the part it followed has run. Anything else
/// (a wait not known to be met, a present, the end of what is free to
/// run) sends what was taken first. At most [`join_most`] parts or
/// [`join_lists`] lists are joined, so that the card has work while the
/// next ones are prepared. Each queue with a part taken keeps the mark
/// [`Held::Running`] at the head of its line until the part is sent:
/// what the title gives the queue meanwhile, signals too, stays behind.
#[cfg(windows)]
fn join_parts() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = join_mode(std::env::var("VICTORY_JOIN_PARTS").ok().as_deref());
        if mode != 0 {
            tracing::info!(
                "parts that follow one another in the queues' lines go to the host as one submission, at most {} parts or {} lists (VICTORY_JOIN_PARTS=1; alt: in turn)",
                join_most(),
                join_lists()
            );
        }
        mode
    });
    match mode {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_secs()
                / 20)
                % 2
                == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "parts joined into one host submission from now (VICTORY_JOIN_PARTS=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// [`join_parts`]'s mode for the value of `VICTORY_JOIN_PARTS`: 0 off
/// (`0`), 2 in turn (`alt`), else 1 (on, also when unset).
#[cfg(windows)]
fn join_mode(value: Option<&str>) -> u8 {
    match value {
        Some("0") => 0,
        Some("alt") => 2,
        _ => 1,
    }
}

#[cfg(all(windows, test))]
mod join_mode_tests {
    /// Joined parts are on unless `VICTORY_JOIN_PARTS=0`.
    #[test]
    fn parts_are_joined_unless_told_not_to() {
        assert_eq!(super::join_mode(None), 1);
        assert_eq!(super::join_mode(Some("1")), 1);
        assert_eq!(super::join_mode(Some("0")), 0);
        assert_eq!(super::join_mode(Some("alt")), 2);
    }
}

/// Whether [`join_parts`] joins more at a time: [`join_most`] and
/// [`join_lists`] become `VICTORY_JOIN_WIDE_MOST` (16) parts and
/// `VICTORY_JOIN_WIDE_LISTS` (192) lists (`VICTORY_JOIN_WIDE`; on by
/// default since run 540, `=0` off; flips with the in-run A/B).
///
/// Why: in m1 (run 468) a host submission took 3.6 parts on average against
/// the cap of 4, 11-18 host submissions a frame. Peppa's
/// VICTORY_MERGE_SUBMISSIONS (9cbc10100; LooperSalty/AnyXboxX #337 by
/// Skyfrye), the same joining of consecutive title submissions with no part
/// cap, took about 41 a frame to 8 there: -1.9 ms in 10 of 11 cycles. The
/// fixed work of a host submission (the write-watch asking, the card
/// copies' passes, the heaps' records, a relay flight) is paid once per
/// submission. The card has less work queued meanwhile, so it is measured.
#[cfg(windows)]
fn join_wide() -> bool {
    crate::toggled!("VICTORY_JOIN_WIDE", on)
}

#[cfg(windows)]
fn wide_value(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(default)
}

/// The most parts joined into one host submission (`VICTORY_JOIN_MOST`, 4;
/// [`join_wide`]: `VICTORY_JOIN_WIDE_MOST`, 16).
#[cfg(windows)]
fn join_most() -> usize {
    if join_wide() {
        static WIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        return *WIDE.get_or_init(|| wide_value("VICTORY_JOIN_WIDE_MOST", 16));
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_JOIN_MOST")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(4)
    })
}

/// The most host lists joined into one host submission (`VICTORY_JOIN_LISTS`, 48;
/// [`join_wide`]: `VICTORY_JOIN_WIDE_LISTS`, 192).
#[cfg(windows)]
fn join_lists() -> usize {
    if join_wide() {
        static WIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        return *WIDE.get_or_init(|| wide_value("VICTORY_JOIN_WIDE_LISTS", 192));
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_JOIN_LISTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(48)
    })
}

/// With [`join_parts`]: parts taken off the queues' lines and not yet
/// given to the host, in the order they run.
#[cfg(windows)]
#[derive(Default)]
struct Joined {
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    parts: usize,
    /// Signals met behind those parts: delivered when the parts are sent.
    signals: Vec<(crate::fence::Kept, u64)>,
    /// The queues with a part here: each has [`Held::Running`] at the
    /// head of its line.
    marked: Vec<usize>,
}

#[cfg(windows)]
impl Joined {
    fn is_empty(&self) -> bool {
        self.parts == 0
    }

    /// One more part behind those taken: its lists keep their order.
    fn add(&mut self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        let (lists, order) = join(
            std::mem::take(&mut self.lists),
            std::mem::take(&mut self.order),
            lists,
            order,
        );
        self.lists = lists;
        self.order = order;
        self.parts += 1;
    }

    fn full(&self) -> bool {
        self.parts >= join_most() || self.order.len() >= join_lists()
    }

    /// Whether a bottom-of-pipe write of a part taken meets `wait`.
    fn meets(&self, wait: &crate::list::ValueWait) -> bool {
        let (address, bytes) = wait.place();
        self.order.iter().any(|&i| {
            self.lists[i]
                .host()
                .will_write(address, bytes, |v| wait.holds_for(v))
        })
    }
}

#[cfg(windows)]
/// The things of one part behind those of another: `order` names places in
/// `lists`, so the second part's places move up by the first's count.
fn join<T>(
    mut lists: Vec<T>,
    mut order: Vec<usize>,
    more: Vec<T>,
    more_order: Vec<usize>,
) -> (Vec<T>, Vec<usize>) {
    let base = lists.len();
    lists.extend(more);
    order.extend(more_order.into_iter().map(|i| i + base));
    (lists, order)
}

/// Parts joined, host submissions they went in, their lists, signals
/// delivered behind them, and waits passed for a write of a part taken.
#[cfg(windows)]
static JOINED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Gives the host what [`Joined`] holds, as one submission, delivers the
/// signals met behind it, and takes the marks off the lines. Called with
/// no line locked.
#[cfg(windows)]
fn send_joined(joined: &mut Joined) {
    if joined.parts > 0 {
        let (lists, order) = (
            std::mem::take(&mut joined.lists),
            std::mem::take(&mut joined.order),
        );
        JOINED[0].fetch_add(joined.parts as u64, Ordering::Relaxed);
        let sent = JOINED[1].fetch_add(1, Ordering::Relaxed) + 1;
        JOINED[2].fetch_add(order.len() as u64, Ordering::Relaxed);
        JOINED[3].fetch_add(joined.signals.len() as u64, Ordering::Relaxed);
        if sent % 2048 == 0 {
            let n: Vec<u64> = JOINED
                .iter()
                .map(|n| n.swap(0, Ordering::Relaxed))
                .collect();
            tracing::info!(
                "parts joined (VICTORY_JOIN_PARTS=1): {} parts went to the host in {} submissions ({:.1} parts, {:.1} lists each), {} signals delivered behind them, {} waits passed for a write of a part not sent yet",
                n[0],
                n[1],
                n[0] as f64 / n[1].max(1) as f64,
                n[2] as f64 / n[1].max(1) as f64,
                n[3],
                n[4]
            );
        }
        match crate::host::host() {
            Some(host) => host.execute_late(lists, order),
            // (Not reached: parts are only taken with a host.)
            None => crate::list::recycle(lists, &order),
        }
        joined.parts = 0;
    }
    // Behind what was just sent, in the order they were met.
    for (fence, value) in joined.signals.drain(..) {
        if !crate::host::late_signal(fence.at(), value) {
            crate::fence::set(fence.at() as This, value);
        }
    }
    for q in joined.marked.drain(..) {
        // SAFETY: a live queue, as in the loop that marked it.
        let line = unsafe { &(*(q as *const Queue)).held };
        let mut held = lock(line);
        if matches!(held.first(), Some(Held::Running)) {
            held.remove(0);
        }
        if held.is_empty() {
            lock(&WAITING).retain(|&w| w != q);
        }
    }
}

/// Before a submission of ours that is waited for, with [`behind`]: what
/// the queues hold and is free to run runs first, on this thread, so the
/// submission keeps its place behind them.
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind() && !RELEASING_HERE.get() {
        release_held_now(false);
    }
}

/// Before the title's blocking fence wait (`crate::fence`): with
/// `VICTORY_ECL_ASYNC`, the submissions made so far are taken apart and
/// what is free to run runs, so the signal it waits for is where settling
/// the flights sets it.
#[cfg(windows)]
pub(crate) fn before_cpu_wait() {
    if !crate::ecl_async::pending() {
        return;
    }
    crate::ecl_async::drain(RELEASING_HERE.get());
    if behind() && !RELEASING_HERE.get() {
        release_held_now(false);
    }
}

/// `victory-ecl` (`crate::ecl_async`): submission `id` of `lists` to queue
/// `this`, whose recordings have run, is taken apart into parts, as
/// [`submit_cut`] does with [`behind`], in the place of its mark.
#[cfg(windows)]
pub(crate) fn expand(this: This, id: u64, lists: &[This], uploads: Vec<crate::list::Upload>) {
    // A frame shot learns that its frame's lists are being submitted.
    #[cfg(feature = "diagnostics")]
    if crate::shot::recording() {
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                crate::shot::submitted(h);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} lists {named:?} (made earlier, taken apart now: VICTORY_ECL_ASYNC)",
            Some(queue(this).kind),
        )
    });
    let parts = crate::list::detach_parts_with(lists, Some(uploads));
    let mut pieces = Vec::with_capacity(2 * parts.len());
    for (waits, taken, order) in parts {
        pieces.extend(waits.into_iter().map(Held::Value));
        pieces.push(Held::Run(taken, order));
    }
    let mut held = lock(&queue(this).held);
    match held
        .iter()
        .position(|h| matches!(h, Held::Pending(p) if *p == id))
    {
        Some(at) => {
            held.splice(at..=at, pieces);
            #[cfg(windows)]
            crate::signal_times::resolved(id);
        }
        None => {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    id,
                    "a submission's mark is not in its queue's line (VICTORY_ECL_ASYNC); its parts go at the end"
                );
            }
            held.extend(pieces);
        }
    }
    let empty = held.is_empty();
    drop(held);
    if !empty {
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
}

#[cfg(windows)]
/// Held by [`release_held_now`]: one caller at a time, so a queue's
/// submissions keep their order.
#[cfg(windows)]
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
fn release_held_now(all: bool) {
    // Forced: the submissions made so far are taken apart first, before
    // the lock (`victory-ecl` waits for recordings, which may want it). A
    // mark still found behind them was made since: the line stops there.
    if all {
        crate::ecl_async::drain(RELEASING_HERE.get());
    }
    if lock(&WAITING).is_empty() {
        return;
    }
    let _one = lock(&RELEASING);
    let was_here = RELEASING_HERE.replace(true);
    struct Leave(bool);
    impl Drop for Leave {
        fn drop(&mut self) {
            RELEASING_HERE.set(self.0);
        }
    }
    let _leave = Leave(was_here);
    // Parts taken and not sent yet ([`join_parts`]): none when the lines
    // are forced, and none is left when this returns.
    let joining =
        !all && behind() && crate::host::late() && crate::host::host().is_some() && join_parts();
    let mut joined = Joined::default();
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let line = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(line);
            loop {
                // A queue with a part in `joined` has our mark at the head
                // of its line: what is looked at is behind the mark.
                let base = usize::from(joined.marked.contains(&q));
                match held.get(base) {
                    None | Some(Held::Running | Held::Pending(_)) => break,
                    Some(Held::Wait(fence, value))
                        if !all && crate::fence::completed(fence.at() as This) < *value =>
                    {
                        #[cfg(windows)]
                        crate::signal_times::blocked(q);
                        cross_blocked(q, false);
                        break;
                    }
                    // With parts taken and not sent: only what is known
                    // without a wait for the card. A wait that stays is
                    // looked at again when the parts have been sent.
                    Some(Held::Value(wait)) if !all && !joined.is_empty() => {
                        if !wait.met() && !crate::host::late_met_known(wait) {
                            if !joined.meets(wait) {
                                #[cfg(windows)]
                                crate::signal_times::blocked(q);
                                cross_blocked(q, true);
                                break;
                            }
                            JOINED[4].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Some(Held::Value(wait)) if !all && !value_met(wait) => {
                        #[cfg(windows)]
                        crate::signal_times::blocked(q);
                        cross_blocked(q, true);
                        break;
                    }
                    // The frame is shown behind the parts taken: they are
                    // sent first.
                    Some(Held::Present(..)) if !joined.is_empty() => break,
                    Some(_) => {}
                }
                let removed = held.remove(base);
                #[cfg(windows)]
                if matches!(removed, Held::Wait(..) | Held::Value(_)) {
                    crate::signal_times::unblocked(q);
                    cross_unblocked(q);
                }
                match removed {
                    Held::Wait(..) | Held::Running | Held::Pending(_) => {}
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held
                                .iter()
                                .take_while(|h| matches!(h, Held::Value(_)))
                                .count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits]
                                    .iter()
                                    .all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if joining {
                            // Taken, to go with the parts that follow it.
                            // The line stays open behind our mark.
                            if !joined.marked.contains(&q) {
                                held.insert(0, Held::Running);
                                joined.marked.push(q);
                            }
                            joined.add(lists, order);
                            if joined.full() {
                                drop(held);
                                send_joined(&mut joined);
                                held = lock(line);
                            }
                            moved = true;
                            continue;
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            if behind() && !all {
                                // The line is open while this part is
                                // prepared and sent: only this thread takes
                                // from its head (one releaser at a time).
                                held.insert(0, Held::Running);
                                drop(held);
                                host.execute_late(lists, order);
                                held = lock(line);
                                if matches!(held.first(), Some(Held::Running)) {
                                    held.remove(0);
                                }
                            } else {
                                host.execute_late(lists, order);
                            }
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    Held::Present(texture, state, frame) => {
                        let show = || {
                            if let Some(host) = crate::host::host() {
                                let _ = host.present(&texture, state, frame);
                            }
                        };
                        if all {
                            show();
                        } else {
                            // The line is open while the frame is shown,
                            // as it is while a submission is prepared.
                            held.insert(0, Held::Running);
                            drop(held);
                            show();
                            held = lock(line);
                            if matches!(held.first(), Some(Held::Running)) {
                                held.remove(0);
                            }
                        }
                        PRESENTS_HELD.fetch_sub(1, Ordering::Release);
                        drop(lock(&PRESENT_SHOWN.0));
                        PRESENT_SHOWN.1.notify_all();
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        if !joined.is_empty() {
                            // Behind parts not sent yet: with them.
                            joined.signals.push((fence, value));
                        } else if !crate::host::late_signal(fence.at(), value) {
                            crate::fence::set(fence.at() as This, value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            if joined.is_empty() {
                break;
            }
            // Nothing more is free to run behind the parts taken: they go
            // to the host, and what stood at a wait is looked at again.
            send_joined(&mut joined);
        }
    }
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
        #[cfg(feature = "vk")]
        vk: crate::vkq::new_queue(desc.kind),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn release(this: This) -> u32 {
    // Under vk the backend owns the queues: nothing is held here.
    #[cfg(feature = "vk")]
    if queue(this).vk.is_some() {
        // B1: a queue's last reference: what is parked goes first.
        if object::last_reference(this) {
            crate::vkq::coalesce_flush(victory_vk::submit::FlushReason::Release);
        }
        return object::release_boxed::<Queue>(this);
    }
    // The last reference: submissions made on the queue are in its line
    // (`VICTORY_ECL_ASYNC`), what the line holds runs, and the queue leaves
    // the waiting list; then a run of the lines that took the list before
    // that is waited for (the lock), so that none looks at the queue once
    // it is gone.
    #[cfg(windows)]
    if object::last_reference(this) && !RELEASING_HERE.get() {
        crate::ecl_async::drain(false);
        if !lock(&queue(this).held).is_empty() {
            release_held_now(true);
        }
        lock(&WAITING).retain(|&q| q != this as usize);
        drop(lock(&RELEASING));
    }
    let left = object::release_boxed::<Queue>(this);
    #[cfg(windows)]
    if left == 0 {
        lock(&WAITING).retain(|&q| q != this as usize);
    }
    left
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
#[cfg(all(windows, feature = "vk"))]
pub(crate) fn record_vk_ecl(entry_ns: u64, sync_ns: u64, submit_ns: u64) {
    ecl_meter::add(entry_ns, sync_ns, submit_ns);
}

pub(crate) extern "system" fn execute(this: This, count: u32, lists: *const This) {
    // `VICTORY_VK_FRAME_TRACE=1`: the title's time in its submit calls.
    #[cfg(windows)]
    let _trace = {
        crate::frame_trace::add(crate::frame_trace::G::TitleEcls, 1);
        crate::frame_trace::Timer::new(crate::frame_trace::G::TitleEclNs)
    };
    // T3.6: the submitting thread and the core it runs on (placement).
    #[cfg(windows)]
    crate::placement::note_submit();
    #[cfg(all(windows, feature = "vk"))]
    if !this.is_null()
        && let Some(vk) = &queue(this).vk
        && crate::vkq::async_submit_on()
    {
        crate::vkq::enqueue_execute(vk, count, lists);
        return;
    }
    // B1 (`VICTORY_VK_ECL_COALESCE=1`): the recordings are taken now and
    // parked; the pipeline below runs once per flush (`vkq::coalesce`,
    // which also feeds `ecl_meter`, so its calls are then flushes).
    #[cfg(all(windows, feature = "vk"))]
    if !this.is_null()
        && let Some(vk) = &queue(this).vk
        && crate::vkq::coalesce_on()
    {
        crate::vkq::coalesce_execute(vk, count, lists);
        return;
    }
    #[cfg(all(windows, feature = "vk"))]
    let t_entry = std::time::Instant::now();
    // Under vk a title-thread entry point: retire the textures that died.
    #[cfg(all(windows, feature = "vk"))]
    crate::vk_tex::title_entry();
    // And the CPU's writes to the title heap's texture memory reach the
    // engine's texture index (WP-M18).
    #[cfg(all(windows, feature = "vk"))]
    if crate::vk_tex::active() {
        crate::vk_heap::harvest_writes();
    }
    #[cfg(all(windows, feature = "vk"))]
    let entry_ns = t_entry.elapsed().as_nanos() as u64;
    // Under vk, before the relay, the deferred lists and the host: the
    // lists' recordings go to the submitter (P5).
    #[cfg(feature = "vk")]
    if !this.is_null()
        && let Some(vk) = &queue(this).vk
    {
        // The descriptor records the title wrote into its heaps as bytes,
        // before the lists that index them are submitted (H08). The D3D12
        // host does this in its submission, which vk never reaches (run 1119:
        // the CPU watch faulted 9,696 times and was never taken).
        #[cfg(windows)]
        let t_sync = std::time::Instant::now();
        #[cfg(windows)]
        crate::descriptor::sync_heaps();
        #[cfg(windows)]
        let sync_ns = t_sync.elapsed().as_nanos() as u64;
        let t_submit = std::time::Instant::now();
        crate::vkq::execute_on(vk, count, lists);
        #[cfg(windows)]
        crate::vram_home::clear_vk_ring_ww_cache();
        #[cfg(windows)]
        ecl_meter::add(entry_ns, sync_ns, t_submit.elapsed().as_nanos() as u64);
        return;
    }
    #[cfg(windows)]
    let started = std::time::Instant::now();
    execute_now(this, count, lists);
    #[cfg(windows)]
    {
        let us = started.elapsed().as_micros() as u64;
        crate::framelog::add(crate::framelog::T::ExecuteUs, us);
        crate::framelog::here(crate::framelog::H::ExecuteUs, us);
    }
}

fn execute_now(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    // The card meter: which of the title's queues each list was sent on.
    #[cfg(windows)]
    if !this.is_null() && crate::cardmeter::on() {
        let compute = queue(this).kind == 2;
        // SAFETY: the title passes `count` lists.
        for &l in unsafe { std::slice::from_raw_parts(lists, count as usize) } {
            if let Some(h) = crate::list::host_list(l) {
                h.sent_on(compute);
            }
        }
    }
    // `VICTORY_ECL_ASYNC`: a mark in the line now, the parts later.
    #[cfg(windows)]
    if !this.is_null() && crate::host::host().is_some() && crate::ecl_async::on() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        crate::ecl_async::submit(this, lists, |id| {
            lock(&queue(this).held).push(Held::Pending(id));
            let mut waiting = lock(&WAITING);
            if !waiting.contains(&(this as usize)) {
                waiting.push(this as usize);
            }
        });
        return;
    }
    // `VICTORY_DEFER_LISTS`: the lists' recorded calls have run.
    #[cfg(windows)]
    {
        // SAFETY: the title passes `count` lists.
        for &l in unsafe { std::slice::from_raw_parts(lists, count as usize) } {
            crate::list_defer::wait(l);
        }
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        kind = queue(this).kind,
                        ?unmet,
                        "a submission is held for a memory value"
                    );
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// Async-compute step 0 (gpu 12-01): how long the title's queues stand
/// in our line at a wait another queue must meet, which a host compute
/// queue would move onto the card. Per queue: [direct, compute] x [holds at
/// a memory value, their microseconds, holds at a fence, their
/// microseconds], since the last line.
static CROSS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Queues standing at a wait now: since when, and whether at a memory value.
static CROSS_SINCE: std::sync::Mutex<Vec<(usize, std::time::Instant, bool)>> =
    std::sync::Mutex::new(Vec::new());

/// Queue `q`'s line stands at a wait (`value`: a memory value, else a
/// fence); counted from the first time it is found there.
fn cross_blocked(q: usize, value: bool) {
    let mut since = lock(&CROSS_SINCE);
    if !since.iter().any(|&(at, ..)| at == q) {
        since.push((q, std::time::Instant::now(), value));
    }
}

/// Queue `q`'s line passed a wait.
fn cross_unblocked(q: usize) {
    let mut since = lock(&CROSS_SINCE);
    if let Some(i) = since.iter().position(|&(at, ..)| at == q) {
        let (_, began, value) = since.swap_remove(i);
        drop(since);
        let compute = queue(q as This).kind == 2;
        let at = usize::from(compute) * 4 + if value { 0 } else { 2 };
        CROSS[at].fetch_add(1, Ordering::Relaxed);
        CROSS[at + 1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The frame-rate line's part for [`CROSS`], per frame.
pub(crate) fn cross_line(frames: f64) -> String {
    let c = CROSS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "the title's queues standing in our line at a wait for another queue, per frame: direct queue {:.1} at a memory value ({:.2} ms), {:.1} at a fence ({:.2} ms); compute queue {:.1} at a memory value ({:.2} ms), {:.1} at a fence ({:.2} ms)",
        c[0],
        c[1] / 1e3,
        c[2],
        c[3] / 1e3,
        c[4],
        c[5] / 1e3,
        c[6],
        c[7] / 1e3
    )
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Plane 0's first resource, as the D3D12 path decodes it (P8); `None` when
/// the title lists none.
#[cfg(all(windows, feature = "vk"))]
fn first_resource(planes: u32, plane_parameters: *const Plane) -> Option<This> {
    if planes == 0 {
        return None;
    }
    // SAFETY: the title passes `planes` plane descriptions.
    let plane = unsafe { plane_parameters.as_ref() }?;
    if plane.count == 0 || plane.resources.is_null() {
        return None;
    }
    // SAFETY: the plane lists `count` resources.
    Some(unsafe { *plane.resources })
}

/// Says once for each count of planes a present carries how many there
/// are and how many resources each lists, with the first plane's first
/// resource's size: whether the title lays an interface plane over the
/// game (fxceless PR #1189 found one on a Series S profile; the host shows
/// plane 0 alone).
fn planes_seen(planes: u32, plane_parameters: *const Plane) {
    static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&planes) || seen.len() >= 8 {
        return;
    }
    seen.push(planes);
    drop(seen);
    let counts: Vec<u32> = (0..planes as usize)
        .filter(|_| !plane_parameters.is_null())
        // SAFETY: the title passes `planes` plane descriptions.
        .map(|i| unsafe { (*plane_parameters.add(i)).count })
        .collect();
    tracing::info!(planes, resources = ?counts, "a present with this many planes (the host shows plane 0)");
}

/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
pub(crate) extern "system" fn execute_x(
    this: This,
    count: u32,
    lists: *const This,
    _token: u64,
    _flags: u32,
) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
pub(crate) extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
pub(crate) extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // Under vk this comes before every D3D12 line below: the signal is
    // ordered behind the queue's work on the card, never set at the call.
    #[cfg(feature = "vk")]
    if !this.is_null() {
        if let Some(vk) = &queue(this).vk {
            return crate::vkq::signal(vk, fence, value);
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::fence::pace::signal_called(fence as usize, value);
    #[cfg(windows)]
    if crate::signal_times::on() && !this.is_null() {
        let pending = lock(&queue(this).held).iter().rev().find_map(|h| match h {
            Held::Pending(id) => Some(*id),
            _ => None,
        });
        crate::signal_times::called(fence as usize, value, pending, this as usize);
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(crate::fence::Kept::new(fence), value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// Tests: a queue's `Signal`, whatever its table's layout (newer layouts
/// have it two slots later).
#[cfg(test)]
pub(crate) fn signal_for_test(this: This, fence: This, value: u64) -> HRESULT {
    signal(this, fence, value)
}

/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
pub(crate) extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    // Under vk the queue holds what it is given next on the card.
    #[cfg(feature = "vk")]
    if !this.is_null() {
        if let Some(vk) = &queue(this).vk {
            return crate::vkq::wait(vk, fence, value);
        }
    }
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    "a queue is told to wait for a fence"
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            format!(
                "WAIT queue kind {} for fence {fence:?} value {value} (now {now})",
                queue(this).kind
            )
        });
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(crate::fence::Kept::new(fence), value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // Under vk the timestamps are the card's raw ticks (P7): its frequency.
    #[cfg(all(windows, feature = "vk"))]
    let frequency = crate::vklist::values::timestamp_frequency().unwrap_or(TIMESTAMP_FREQUENCY);
    #[cfg(not(all(windows, feature = "vk")))]
    let frequency = TIMESTAMP_FREQUENCY;
    // SAFETY: checked non-null.
    unsafe { out.write(frequency) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// The thread that presented last (its id), for lines that name threads.
static PRESENT_THREAD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn present_thread() -> u32 {
    PRESENT_THREAD.load(Ordering::Relaxed)
}

/// Frames presented so far (the runtime's DirectStorage summary gives its
/// rates per frame).
pub fn frames_presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
pub(crate) extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    let hr = present_now(this, planes, plane_parameters);
    #[cfg(windows)]
    {
        crate::framelog::add(
            crate::framelog::T::PresentUs,
            presenting.elapsed().as_micros() as u64,
        );
        crate::framelog::frame();
        crate::frame_trace::presented(presenting.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        crate::fence::pace::frame();
        // `VICTORY_AB`: the next phase may begin (switches flip here); in
        // release builds too (run 712: release A/Bs never began).
        crate::ab::presented(|switch, was, will| {
            if switch == "VICTORY_HEAP_WORKER" && was && !will {
                let (ready, busy) = crate::heap_worker::backlog();
                tracing::info!(
                    "A/B: heap worker off; {ready} upload lists still to run, worker in a pass: {busy}"
                );
            }
        });
        // `VICTORY_BENCH`: the bench route's segments (one OnceLock read
        // without it).
        crate::bench::presented();
        crate::samestores::follow();
    }
    hr
}

fn present_now(this: This, planes: u32, plane_parameters: *const Plane) -> HRESULT {
    #[cfg(windows)]
    let presenting = std::time::Instant::now();
    #[cfg(windows)]
    // SAFETY: a plain query.
    PRESENT_THREAD.store(
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
        Ordering::Relaxed,
    );
    planes_seen(planes, plane_parameters);
    // Under vk none of the D3D12 host runs below (no held-work release, no
    // `Host::present`, no shot, renderdoc, dump or reload): the flip and the
    // capture are `vklist::flip`'s (P8).
    #[cfg(all(windows, feature = "vk"))]
    let on_vk = !this.is_null() && queue(this).vk.is_some();
    #[cfg(all(windows, not(feature = "vk")))]
    let on_vk = false;
    // B1 (`VICTORY_VK_ECL_COALESCE=1`): nothing parked crosses a frame; the
    // frame's lists go before its present and its counters.
    #[cfg(all(windows, feature = "vk"))]
    if on_vk {
        crate::vkq::coalesce_flush(victory_vk::submit::FlushReason::Present);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::profile::frame();
    // `VICTORY_ECL_ASYNC`: the title is not held back by its recordings, so
    // it reaches its next present while the last is still in a line; that
    // present waits for the last to be shown and then goes behind too,
    // instead of running the old way, which drains every submission made
    // and runs the lines by force (run 723: 30-60 ms a frame in drains,
    // the pool empty behind them, frames long and short in turn).
    //
    // A last present still not shown after 250 ms: this one goes behind it
    // anyway, in order, and nothing is forced (the old way passes the
    // queues' waits for fences and memory values unmet, and shows this
    // frame before the one still held). Run 732 (cpath, mission1's
    // cinematic at ~6 fps): 34 presents ran the old way. Only after
    // `BEHIND_ANYWAY_MOST` in a row does one run the old way.
    #[cfg(windows)]
    let anyway = !on_vk
        && present_behind()
        && crate::ecl_async::on()
        && !await_presents_shown()
        && (PRESENTS_BEHIND_ANYWAY.fetch_add(1, Ordering::Relaxed) < BEHIND_ANYWAY_MOST || {
            PRESENTS_BEHIND_ANYWAY.store(0, Ordering::Relaxed);
            false
        });
    #[cfg(windows)]
    if !anyway {
        PRESENTS_BEHIND_ANYWAY.store(0, Ordering::Relaxed);
    }
    // With `present_behind`: the frame is shown by our thread, behind what
    // the queue holds, and nothing is run or waited for here.
    #[cfg(windows)]
    let sent_behind =
        !on_vk && present_behind() && send_behind(this, planes, plane_parameters, anyway);
    #[cfg(windows)]
    if anyway && sent_behind {
        PRESENT_WAITS[3].fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    let _ = this;
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if sent_behind || on_vk {
    } else if crate::host::late() && !crate::host::late_free_present() {
        // (With `behind`: what the queues hold runs here first, and what
        // it sent is settled with the rest.)
        if behind() {
            release_held_now(false);
        }
        crate::host::settle_for_present();
        release_held_now(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held_now(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    if !sent_behind && !on_vk {
        release_held(forces());
    }
    #[cfg(windows)]
    crate::framelog::add(
        crate::framelog::T::PresentLineUs,
        presenting.elapsed().as_micros() as u64,
    );
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    if sent_behind && PRESENTS_BEHIND.load(Ordering::Relaxed).is_multiple_of(512) {
        tracing::info!(
            frame,
            behind = PRESENTS_BEHIND.load(Ordering::Relaxed),
            "presents sent behind their queue's line so far (VICTORY_ASYNC_PRESENT=1); the others ran the old way"
        );
    }
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            // Under vk the draws and dispatches recorded (P8), not those run
            // on a host.
            #[cfg(feature = "vk")]
            let (now_drawn, now_dispatched) = if on_vk {
                crate::vklist::flip::run_counts()
            } else {
                (crate::draw::drawn(), crate::draw::dispatched())
            };
            #[cfg(not(feature = "vk"))]
            let (now_drawn, now_dispatched) = (crate::draw::drawn(), crate::draw::dispatched());
            (since(&DRAWN, now_drawn), since(&DISPATCHED, now_dispatched))
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        // (Under vk only the `capture-now` trigger runs: P8.)
        if !on_vk {
            crate::capture::frame_drew(frame, crate::draw::drawn());
            crate::renderdoc::frame_drew(frame, crate::draw::drawn());
            crate::shot::present(frame, crate::draw::drawn());
            if crate::capture::listed(frame) {
                crate::capture::dump_targets(frame);
            }
        }
        crate::capture::poll_trigger(frame);
        if !on_vk {
            crate::reload::poll(frame);
        }
    }
    // Release builds: `capture-now` alone (a picture after a timed run).
    #[cfg(all(windows, not(feature = "diagnostics")))]
    crate::capture::poll_trigger(frame);
    // Under vk: plane 0's first resource is flipped into the title's window
    // behind the queue's held work, and saved if the frame is captured (P8).
    #[cfg(all(windows, feature = "vk"))]
    if on_vk {
        let graphics = queue(this).kind == 0;
        let res = first_resource(planes, plane_parameters);
        if crate::vkq::async_submit_on() {
            crate::vkq::enqueue_present(graphics, frame, res);
        } else if crate::vkq::pipe_present_on() {
            // T2.3 v2 phase B (`VICTORY_VK_PIPE_PRESENT=1`): the flip goes
            // behind the frame's flushes on `vk-pipe-submit` (the present's
            // flush above did not drain); one present in flight at most.
            crate::vkq::pipe_present(graphics, frame, res);
        } else {
            crate::vklist::flip::present(graphics, frame, res);
        }
    }
    #[cfg(windows)]
    if !sent_behind
        && !on_vk
        && planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let shown = host.present(texture, state, frame);
        crate::resource::host_transition(resource, state);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run.
pub(crate) extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    // `VICTORY_ECL_ASYNC`: the recordings of every submission made before
    // have read through the old mappings (`VICTORY_PAGES_NARROW`: those
    // only, not their taking apart).
    #[cfg(windows)]
    crate::ecl_async::page_drain(RELEASING_HERE.get());
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    // Under vk, before the map work: does the queue hold work the map
    // would reach (Q09: the page table changes at the call, the binds at
    // the next release)? Counted, not ordered differently.
    #[cfg(feature = "vk")]
    note_vk_pages(this, batches, pool_pages);
    #[cfg(not(feature = "vk"))]
    let _ = this;
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    S_OK
}

/// P2c: a page-mapping call on a vk queue, counted ([`crate::vk_pages`]).
#[cfg(feature = "vk")]
fn note_vk_pages(this: This, batches: Option<&[PageBatch]>, pool_pages: u32) {
    if this.is_null() {
        return;
    }
    let Some(vk) = &queue(this).vk else {
        return;
    };
    let mut pages = crate::vk_pages::Pages::default();
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        for r in ranges {
            pages.add(r.kind, r.start, r.count, pool_pages);
        }
    }
    crate::vkq::note_page_call(vk, pages);
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

pub(crate) static FUNCTIONS: Table<36> = Table(queue_table(false));
pub(crate) static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(all(windows, test))]
#[path = "ecl_async_tests.rs"]
mod ecl_async_tests;

/// The title's queue calls, for other modules' tests.
#[cfg(all(test, windows))]
pub(crate) mod for_tests {
    use super::*;

    /// A queue of `kind` (0 direct, 2 compute).
    pub(crate) fn queue(kind: u32) -> This {
        let desc = QueueDesc {
            kind,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q),
            S_OK
        );
        q
    }

    pub(crate) fn execute_lists(q: This, lists: &[This]) {
        execute(q, lists.len() as u32, lists.as_ptr());
    }

    pub(crate) fn signal_fence(q: This, fence: This, value: u64) -> HRESULT {
        signal(q, fence, value)
    }

    /// `CopyPageMappingsBatchX` with batches of `(destination, ranges as
    /// (kind, start, count))`.
    #[cfg(feature = "vk")]
    pub(crate) fn copy_pages(
        q: This,
        batches: &[(u64, &[(u32, u32, u32)])],
        pool: u64,
        pool_pages: u32,
    ) -> HRESULT {
        let ranges: Vec<Vec<PageRange>> = batches
            .iter()
            .map(|(_, rs)| {
                rs.iter()
                    .map(|&(kind, start, count)| PageRange { kind, start, count })
                    .collect()
            })
            .collect();
        let list: Vec<PageBatch> = batches
            .iter()
            .zip(&ranges)
            .map(|((destination, _), rs)| PageBatch {
                destination: *destination,
                count: rs.len() as u32,
                ranges: rs.as_ptr(),
            })
            .collect();
        copy_page_mappings(q, list.len() as u32, list.as_ptr(), pool, pool_pages, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn joined_parts_keep_their_lists_and_their_order() {
        // a part of three lists run as 2, 0, 1; then one of two run as 1, 0; then one of one
        let (lists, order) = join(
            vec!["a0", "a1", "a2"],
            vec![2, 0, 1],
            vec!["b0", "b1"],
            vec![1, 0],
        );
        let (lists, order) = join(lists, order, vec!["c0"], vec![0]);
        assert_eq!(lists, ["a0", "a1", "a2", "b0", "b1", "c0"]);
        let run: Vec<&str> = order.iter().map(|&i| lists[i]).collect();
        assert_eq!(
            run,
            ["a2", "a0", "a1", "b1", "b0", "c0"],
            "each part's lists in its own order, the parts one after the other"
        );
        // a part with a list named twice, and an empty one
        let (lists, order) = join(vec!["a0"], vec![0, 0], Vec::new(), Vec::new());
        let (lists, order) = join(lists, order, vec!["b0"], vec![0, 0]);
        assert_eq!(
            order.iter().map(|&i| lists[i]).collect::<Vec<_>>(),
            ["a0", "a0", "b0", "b0"]
        );
    }
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// A queue standing at a wait is counted once, from the first time it
    /// is found there, by its kind and the wait's: a compute queue's
    /// memory-value hold lands in the compute queue's value cells.
    #[test]
    fn a_queue_standing_at_a_wait_is_counted_by_its_kind() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        let before = [
            CROSS[4].load(Ordering::Relaxed),
            CROSS[5].load(Ordering::Relaxed),
        ];
        cross_blocked(q as usize, true);
        std::thread::sleep(std::time::Duration::from_millis(3));
        cross_blocked(q as usize, true); // found there again: still one hold
        cross_unblocked(q as usize);
        cross_unblocked(q as usize); // passed already: nothing more
        assert_eq!(CROSS[4].load(Ordering::Relaxed) - before[0], 1);
        assert!(CROSS[5].load(Ordering::Relaxed) - before[1] >= 3000);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}

/// Main 12-04: wall ms per frame inside `ExecuteCommandLists` under vk
/// (title entry and residency, descriptor sync, submission with
/// `MemRelease::before` and its `begin_submission`), logged every 10 s.
#[cfg(all(windows, feature = "vk"))]
mod ecl_meter {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering::Relaxed;

    #[derive(Default)]
    struct M {
        calls: u64,
        entry: u64,
        sync: u64,
        submit: u64,
        since: Option<(std::time::Instant, u64, u64, u64)>,
    }

    static M_: Mutex<M> = Mutex::new(M {
        calls: 0,
        entry: 0,
        sync: 0,
        submit: 0,
        since: None,
    });

    pub(super) fn add(entry: u64, sync: u64, submit: u64) {
        // The frame line's and the stats overlay's PREP: what the title's
        // thread spent in the call (atomic adds; before the meter's lock).
        crate::frame_line::vk_submission_us(
            0,
            entry.saturating_add(sync).saturating_add(submit) / 1000,
        );
        let mut m = M_.lock().unwrap_or_else(|e| e.into_inner());
        m.calls += 1;
        m.entry += entry;
        m.sync += sync;
        m.submit += submit;
        let frame = crate::frame::current();
        let before = victory_vk::mem::release::BEFORE_NS.load(Relaxed);
        let begin = victory_vk::mem::release::BEGIN_NS.load(Relaxed);
        let Some((t0, f0, b0, g0)) = m.since else {
            m.since = Some((std::time::Instant::now(), frame, before, begin));
            return;
        };
        if t0.elapsed().as_secs() < 10 {
            return;
        }
        let frames = frame.saturating_sub(f0).max(1) as f64;
        let per = |ns: u64| ns as f64 / 1e6 / frames;
        tracing::info!(
            frames = frames as u64,
            calls_per_frame = format!("{:.1}", m.calls as f64 / frames),
            entry_ms = format!("{:.1}", per(m.entry)),
            sync_ms = format!("{:.1}", per(m.sync)),
            submit_ms = format!("{:.1}", per(m.submit)),
            release_before_ms = format!("{:.1}", per(before - b0)),
            begin_submission_ms = format!("{:.1}", per(begin - g0)),
            "vk ECL meter: wall ms per frame inside ExecuteCommandLists"
        );
        *m = M::default();
        m.since = Some((std::time::Instant::now(), frame, before, begin));
    }
}
