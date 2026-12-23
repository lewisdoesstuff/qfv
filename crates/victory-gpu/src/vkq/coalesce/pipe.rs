
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_vk::lockrank::Rank;
use victory_vk::pipe::{Hang, JobKind, PipeJob, PipeQueue, PipeStats};
use victory_vk::submit::FlushReason;

use super::Push;

pub(super) fn q() -> Option<&'static PipeQueue> {
    static Q: OnceLock<Option<PipeQueue>> = OnceLock::new();
    Q.get_or_init(|| {
        // On (Stage 0 cleanup, runs 2072..2089).
        if !super::on() {
            return None;
        }
        let depth = super::env_u64("VICTORY_VK_PIPE_DEPTH", 8).clamp(1, 32) as usize;
        match PipeQueue::new("vk-pipe-submit", depth, || {
            super::IN_FLUSH.with(|c| c.set(true));
            // The gating chain's priority (`VICTORY_VK_SUBMIT_PRIO`,
            // default HIGHEST), before cores notes it.
            victory_vk::raise_gating_thread();
            // Wave 29: its kept core and priority from the start.
            crate::cores::place_current();
        }) {
            Ok(q) => {
                // v2: the rank checker is on by default in
                // diagnostics builds (`VICTORY_LOCK_RANK` wins).
                victory_vk::lockrank::set_default(cfg!(feature = "diagnostics"));
                let hang_ms = super::env_u64("VICTORY_VK_PIPE_HANG_MS", 3000);
                if hang_ms > 0 {
                    q.set_hang(Duration::from_millis(hang_ms), Box::new(on_hang));
                    start_watch(Duration::from_millis(hang_ms));
                }
                tracing::info!(
                    depth,
                    hang_ms,
                    submit_prio = victory_vk::submit_thread_priority(),
                    lock_rank = victory_vk::lockrank::checking(),
                    "vk: pipelined submit v2 on: coalesced \
                             flushes are submitted on vk-pipe-submit; queue and CPU waits do \
                             not drain"
                );
                Some(q)
            }
            Err(e) => {
                tracing::error!(error = %e, "vk: no vk-pipe-submit thread; submitting inline");
                None
            }
        }
    })
    .as_ref()
}

/// Phase B (always on since the Stage 0 cleanup, runs 2072..2089):
/// needs the pipe.
pub(super) fn present_on() -> bool {
    if q().is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!("vk: the pipelined present is ignored without the pipe");
        }
        return false;
    }
    true
}

/// Pushes `work` as a job of `kind` (a flush waits for room unless
/// `how` is `Try`), logs an earlier job's failure. Its sequence
/// number (0: a `Try` push, or run inline on the worker).
pub(super) fn push(
    p: &PipeQueue,
    kind: JobKind,
    how: Push,
    work: impl FnOnce() + Send + 'static,
) -> u64 {
    let job: PipeJob = Box::new(move || {
        work();
        // vk-pipe-submit's priority for its next wait
        // (`VICTORY_VK_FEED_PRIO`, vk-record-idle).
        victory_vk::feed_prio::apply(victory_vk::submit_thread_priority());
        Ok(())
    });
    let (seq, failed) = if kind.heavy() && how == Push::Try {
        match p.try_push_flush(job) {
            Ok(failed) => (0, failed),
            // A second per-queue flush of one poll: it waits after
            // all (counted; the worker never waits on a title
            // thread, so this is one job's time at most).
            Err(job) => {
                refused(true);
                let r = p.push(job, kind);
                (r.seq, r.failed)
            }
        }
    } else {
        let r = p.push(job, kind);
        (r.seq, r.failed)
    };
    report(failed);
    line(p);
    seq
}

/// Why a drain ran (the 10 s line's `drain_by`).
#[derive(Clone, Copy)]
pub(super) enum DrainWhy {
    Wait = 0,
    CpuWait,
    Present,
    Pages,
    Release,
    /// The title entry's starvation bound (I1).
    Entry,
    Other,
}

impl DrainWhy {
    const COUNT: usize = 7;
    const NAMES: [&'static str; Self::COUNT] = [
        "wait", "cpuwait", "present", "pages", "release", "entry", "other",
    ];

    pub(super) fn of(r: FlushReason) -> DrainWhy {
        match r {
            FlushReason::Wait => DrainWhy::Wait,
            FlushReason::CpuWait => DrainWhy::CpuWait,
            FlushReason::Present => DrainWhy::Present,
            FlushReason::Pages => DrainWhy::Pages,
            FlushReason::Release => DrainWhy::Release,
            _ => DrainWhy::Other,
        }
    }
}

/// ns spent in drains, by why (since the start).
static DRAIN_NS: [AtomicU64; DrainWhy::COUNT] = [const { AtomicU64::new(0) }; DrainWhy::COUNT];

/// The barrier: every job pushed so far has run (nothing when off).
pub(super) fn drain(why: DrainWhy) {
    if let Some(p) = q() {
        let t = Instant::now();
        report(p.drain());
        DRAIN_NS[why as usize].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Room for a flush now (always without the pipe). Under `CO` a
/// `true` stays true until this thread pushes: flush jobs are pushed
/// only under `CO`.
pub(super) fn room() -> bool {
    q().is_none_or(|p| p.heavy_out() < p.depth())
}

/// A poll or the breaker found no room, or a `Try` push was refused.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// `waited`: the push then waited for room (a title thread stood);
/// else the lists stayed parked and the caller went on (H35a split).
pub(super) fn refused(waited: bool) {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    let i = if waited {
        super::super::RS_WAITED
    } else {
        super::super::RS_SKIPPED
    };
    super::super::REFUSED_SPLIT[i].fetch_add(1, Ordering::Relaxed);
}

/// The pipe's running totals (`None` with the pipe off).
pub(super) fn stats() -> Option<PipeStats> {
    q().map(PipeQueue::stats)
}

/// Phase B: the last present job's sequence number (0: none yet).
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);

/// A present job is queued or running.
pub(super) fn present_in_flight(p: &PipeQueue) -> bool {
    let s = LAST_PRESENT.load(Ordering::Acquire);
    s != 0 && !p.is_done(s)
}

/// Phase B's bound: the last present job has run (one in flight).
pub(super) fn wait_present(p: &PipeQueue) {
    let s = LAST_PRESENT.load(Ordering::Acquire);
    if s != 0 {
        report(p.wait_done(s));
    }
}

pub(super) fn presented(seq: u64) {
    if seq != 0 {
        LAST_PRESENT.store(seq, Ordering::Release);
    }
}

fn report(failed: Option<String>) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if let Some(e) = failed
        && SAID.fetch_add(1, Ordering::Relaxed) < 16
    {
        tracing::error!(error = %e, "vk: a pipelined submit job failed (said 16 times)");
    }
}

/// Run 1670 fix's watchdog (`vk-pipe-watch`, with the hang limit
/// on): in 1670 no thread waited on the pipe, so its waits' hang
/// check never ran. Every tick it looks, without blocking, for
/// - the worker in one job past the limit (`worker_job`);
/// - `CO` taken at every look for that long (`co_held`: title
///   threads block on it in ECL, `Signal`, `Wait` and `Present`);
/// - a CPU fence waiter (`SetEventOnCompletion`) unmet for that long
///   with the card idle (`fence_waiter`: its signal never reached
///   the submitter).
///
/// The first one found runs the queue's hang hook (`on_hang`: the
/// state and a minidump), once; then the watchdog stops.
fn start_watch(after: Duration) {
    let tick = (after / 4).clamp(Duration::from_millis(50), Duration::from_millis(500));
    let after_ms = after.as_millis() as u64;
    let _ = std::thread::Builder::new()
        .name("vk-pipe-watch".into())
        .spawn(move || {
            let mut co_busy: Option<Instant> = None;
            loop {
                std::thread::sleep(tick);
                let Some(p) = q() else {
                    return;
                };
                if let Some((_, ms)) = p.running()
                    && ms >= after_ms
                {
                    p.report_hang("worker_job", ms);
                    return;
                }
                match super::CO.try_lock() {
                    Ok(g) => {
                        drop(g);
                        co_busy = None;
                    }
                    Err(_) => {
                        let since = *co_busy.get_or_insert_with(Instant::now);
                        let ms = since.elapsed().as_millis() as u64;
                        if ms >= after_ms {
                            p.report_hang("co_held", ms);
                            return;
                        }
                    }
                }
                if let Some(b) = crate::backend::vk()
                    && let Some(w) = b.submit.stuck_waiter(after_ms)
                {
                    tracing::error!(
                        slot = w.slot,
                        generation = w.generation,
                        value = w.value,
                        now = w.now,
                        waited_ms = w.waited_ms,
                        waiters = w.waiters,
                        handed = ?w.handed,
                        "vk pipe_submit: a CPU fence wait has waited past \
                         VICTORY_VK_PIPE_HANG_MS with the card idle (its signal is \
                         not in the submitter)"
                    );
                    p.report_hang("fence_waiter", w.waited_ms);
                    return;
                }
            }
        });
}

/// The hang hook (`VICTORY_VK_PIPE_HANG_MS`): once, on the thread
/// whose wait ran long (or the watchdog). Reads atomics and
/// `try_lock`s only.
fn on_hang(h: &Hang) {
    use victory_vk::lockrank::owner;
    let submitter = crate::backend::vk().map(|b| b.submit.hang_summary());
    let (pool_waited, pool_inline, pool_nested) = victory_vk::mem::release::pool_stats();
    tracing::error!(
        waiter = h.waiter,
        waiter_tid = h.waiter_tid,
        waited_ms = h.waited_ms,
        waiter_holds = ?victory_vk::lockrank::held(),
        pushed = h.pushed,
        done = h.done,
        heavy_out = h.heavy_out,
        queued = h.queued,
        running = ?h.running,
        phase = h.phase.name(),
        worker_tid = h.worker_tid,
        st_owner = owner(Rank::St),
        co_owner = owner(Rank::Co),
        hub_owner = owner(Rank::Hub),
        gfx_queue_owner = owner(Rank::GfxQueue),
        pool_owner = victory_vk::mem::release::pool_owner(),
        pool_waited,
        pool_inline,
        pool_nested,
        submitter = submitter.as_deref().unwrap_or("-"),
        lockrank_violations = victory_vk::lockrank::violations(),
        "vk pipe_submit: HANG: a wait on vk-pipe-submit, or the watchdog, passed \
         VICTORY_VK_PIPE_HANG_MS (said once; a minidump follows; tids are OS thread \
         ids; pool = the vk-par pool's caller)"
    );
    if let Some(path) = dump::write() {
        tracing::error!(
            path = %path.display(),
            "vk pipe_submit: hang minidump written (cdb -z <dump> -c \"~*k\" with the exe's PDB)"
        );
    }
}

/// The hang's minidump.
mod dump {
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};

    /// AGENTS.md "Disk": D: keeps 20 GB free.
    const MIN_FREE: u64 = 20 << 30;

    /// `VICTORY_VK_PIPE_HANG_DUMP` (a directory; unset or `0`: none)
    /// `/pipe-hang-<pid>.dmp`: the threads, their stacks and the
    /// modules (a few MB), unless the volume has under 20 GB free.
    pub(super) fn write() -> Option<PathBuf> {
        let dir = match std::env::var("VICTORY_VK_PIPE_HANG_DUMP") {
            Ok(v) if !v.trim().is_empty() && v.trim() != "0" => PathBuf::from(v.trim()),
            _ => return None,
        };
        let free = free_bytes(&dir);
        if free.is_none_or(|f| f < MIN_FREE) {
            tracing::warn!(
                dir = %dir.display(),
                free_gb = ?free.map(|f| f >> 30),
                "vk pipe_submit: no hang minidump (under 20 GB free there)"
            );
            return None;
        }
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!(error = %e, dir = %dir.display(), "vk pipe_submit: no hang minidump");
            return None;
        }
        let path = dir.join(format!("pipe-hang-{}.dmp", std::process::id()));
        let file = match std::fs::File::create(&path) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(error = %e, path = %path.display(), "vk pipe_submit: no hang minidump");
                return None;
            }
        };
        // From a thread of its own, so the waiting thread's stack is
        // in the dump as it stands.
        let ok = std::thread::Builder::new()
            .name("vk-pipe-dump".into())
            .spawn(move || minidump(&file))
            .ok()?
            .join()
            .unwrap_or(false);
        if ok {
            Some(path)
        } else {
            tracing::warn!(path = %path.display(), "vk pipe_submit: MiniDumpWriteDump failed");
            None
        }
    }

    fn free_bytes(dir: &Path) -> Option<u64> {
        use std::os::windows::ffi::OsStrExt;
        let at = dir.ancestors().find(|a| a.exists())?;
        let wide: Vec<u16> = at.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free = 0u64;
        // SAFETY: a NUL-terminated path; the out pointer is ours,
        // the other two are optional.
        let ok = unsafe {
            windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(free)
    }

    /// `MiniDumpWriteDump` of this process into `file`, from the
    /// system's own dbghelp.dll (looked up by name, as
    /// `profile::DbgHelp` does: no import, nothing from beside the
    /// exe).
    fn minidump(file: &std::fs::File) -> bool {
        use std::os::windows::io::AsRawHandle;

        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
        };
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId};
        type WriteDump = unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut c_void,
            i32,
            *const c_void,
            *const c_void,
            *const c_void,
        ) -> i32;
        const WITH_UNLOADED_MODULES: i32 = 0x20;
        const WITH_THREAD_INFO: i32 = 0x1000;
        // SAFETY: loads the system's dbghelp.dll and calls
        // `MiniDumpWriteDump` with its documented signature: our own
        // process, an open file handle that outlives the call, no
        // exception, user stream or callback.
        unsafe {
            let lib = LoadLibraryExA(
                c"dbghelp.dll".as_ptr().cast(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            );
            if lib.is_null() {
                return false;
            }
            let Some(f) = GetProcAddress(lib, c"MiniDumpWriteDump".as_ptr().cast()) else {
                return false;
            };
            let f: WriteDump = std::mem::transmute(f);
            f(
                GetCurrentProcess(),
                GetCurrentProcessId(),
                file.as_raw_handle(),
                WITH_THREAD_INFO | WITH_UNLOADED_MODULES,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ) != 0
        }
    }
}

/// The glue's counters (since the start) for the 10 s line.
#[derive(Clone, Copy, Default)]
struct Glue {
    drain_ns: [u64; DrainWhy::COUNT],
    deferred: u64,
    entry_drains: u64,
    entry_piped: u64,
    entry_coalesced: u64,
    refused: u64,
    /// H35a: [`super::super::REFUSED_SPLIT`].
    refused_split: [u64; 2],
    violations: u64,
    /// The vk-par pool's `(waited, inline, nested)` (run 1670 fix).
    pool: (u64, u64, u64),
}

fn glue() -> Glue {
    Glue {
        drain_ns: std::array::from_fn(|i| DRAIN_NS[i].load(Ordering::Relaxed)),
        deferred: super::ENTRY_DEFERRED.load(Ordering::Relaxed),
        entry_drains: super::ENTRY_DRAINS.load(Ordering::Relaxed),
        entry_piped: super::ENTRY_PIPED.load(Ordering::Relaxed),
        entry_coalesced: super::ENTRY_COALESCED.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
        refused_split: std::array::from_fn(|i| {
            super::super::REFUSED_SPLIT[i].load(Ordering::Relaxed)
        }),
        violations: victory_vk::lockrank::violations(),
        pool: victory_vk::mem::release::pool_stats(),
    }
}

/// The 10 s line: ms per frame.
fn line(p: &PipeQueue) {
    static LINE: Mutex<Option<(Instant, u64, PipeStats, Glue)>> = Mutex::new(None);
    let Ok(mut g) = LINE.try_lock() else {
        return;
    };
    let frame = crate::frame::current();
    let (s, n) = (p.stats(), glue());
    let Some((t0, f0, s0, n0)) = *g else {
        *g = Some((Instant::now(), frame, s, n));
        return;
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if t0.elapsed() < Duration::from_secs(10) && !victory_vk::stats_due(&SEEN) {
        return;
    }
    let frames = frame.saturating_sub(f0).max(1) as f64;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let wait = s.wait_ns - s0.wait_ns;
    let drain = s.drain_ns - s0.drain_ns;
    let worker = s.worker_ns - s0.worker_ns;
    let drain_by: Vec<String> = DrainWhy::NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{name}={:.2}", ms(n.drain_ns[i] - n0.drain_ns[i])))
        .collect();
    let light_by: Vec<String> = [
        JobKind::Signal,
        JobKind::Wait,
        JobKind::Present,
        JobKind::Light,
    ]
    .iter()
    .map(|&k| {
        format!(
            "{}={}",
            k.name(),
            s.light_by[k as usize] - s0.light_by[k as usize]
        )
    })
    .collect();
    tracing::info!(
        frames = frames as u64,
        flushes = s.flushes - s0.flushes,
        queued = s.light - s0.light,
        waited = s.waited - s0.waited,
        drains = s.drains - s0.drains,
        drained = s.drained - s0.drained,
        wait_ms = format!("{:.2}", ms(wait)),
        drain_ms = format!("{:.2}", ms(drain)),
        drain_by = format!("[{}]", drain_by.join(" ")),
        worker_ms = format!("{:.2}", ms(worker)),
        overlap_ms = format!(
            "{:.2}",
            ms(worker.saturating_sub(wait).saturating_sub(drain))
        ),
        light_by = format!("[{}]", light_by.join(" ")),
        present_wait_ms = format!("{:.2}", ms(s.done_wait_ns - s0.done_wait_ns)),
        entry_deferred = n.deferred - n0.deferred,
        entry_drains = n.entry_drains - n0.entry_drains,
        entry_piped = n.entry_piped - n0.entry_piped,
        entry_coalesced = n.entry_coalesced - n0.entry_coalesced,
        try_push_refused = n.refused - n0.refused,
        // H35a: of them, polls/breaker ticks that left the lists
        // parked (no wait) and pushes that then waited for room.
        try_push_split = format!(
            "skipped={} waited={}",
            n.refused_split[super::super::RS_SKIPPED] - n0.refused_split[super::super::RS_SKIPPED],
            n.refused_split[super::super::RS_WAITED] - n0.refused_split[super::super::RS_WAITED]
        ),
        lockrank = n.violations - n0.violations,
        errors = s.errors - s0.errors,
        inline = s.inline - s0.inline,
        pool_waited = n.pool.0 - n0.pool.0,
        pool_inline = n.pool.1 - n0.pool.1,
        pool_nested = n.pool.2 - n0.pool.2,
        "vk pipe_submit: flushes on vk-pipe-submit (10 s; *_ms per frame; overlap = \
                 worker - wait - drain; drain_by = time in drains by why; light_by = light \
                 jobs by kind; entry_piped/coalesced = title-entry mutator jobs pushed / \
                 entries a queued one covered (VICTORY_VK_ENTRY_ON_PIPE); pool_* = vk-par \
                 pool calls that waited for it, ran inline \
                 past VICTORY_VK_POOL_WAIT_US, or ran inline nested)"
    );
    *g = Some((Instant::now(), frame, s, n));
}
