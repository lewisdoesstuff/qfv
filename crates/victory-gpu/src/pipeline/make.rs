//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline, TargetFormats};
use super::slot::Slot;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    pub(crate) shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: Slot<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// The formats its state declares for what a draw draws into (zeros
    /// without a graphics state).
    pub(crate) formats: TargetFormats,
    /// The same shaders and state for other formats, bound at a draw
    /// ([`for_formats`]): a chain from the title's pipeline, one link per
    /// set of formats met, never shortened.
    variant: OnceLock<Arc<Pending>>,
    /// How long draws have waited for it so far, in microseconds
    /// ([`wait_once`]).
    waited_us: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(
            graphics
                .as_ref()
                .map(|g| g.describe())
                .unwrap_or_default()
                .as_bytes(),
        );
        Pending {
            formats: graphics.as_ref().map_or([0; 9], |g| g.formats()),
            variant: OnceLock::new(),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: Slot::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            waited_us: AtomicU64::new(0),
        }
    }

    fn make(&self) {
        self.make_with(|| {
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            crate::reload::note_pipeline(made.is_some());
            made
        });
    }

    /// Makes it with `build`; a panic there leaves it refused (none), so
    /// the worker goes on and the threads waiting for it are woken.
    /// Adapted from rorodev6/victory-nvidia-megafork b5fc03002 (fxceless
    /// #1353, 46da5eec).
    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        self.made
            .get_or_init(|| match catch_unwind(AssertUnwindSafe(build)) {
                Ok(pipeline) => pipeline,
                Err(_) => {
                    tracing::warn!(key = self.key, "host pipeline build panicked; refused");
                    None
                }
            });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Every pipeline created (diagnostics), for [`invalidate`]; the dead are
/// dropped as the list grows.
#[cfg(feature = "diagnostics")]
static ALL: Mutex<(Vec<std::sync::Weak<Pending>>, usize)> = Mutex::new((Vec::new(), 0));

/// Lists a new pipeline for [`invalidate`] (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn register(p: &Arc<Pending>) {
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let (list, live) = &mut *all;
    // Pruned when it doubles since the last count: amortised constant.
    if list.len() >= 2 * (*live).max(1024) {
        list.retain(|p| p.strong_count() > 0);
        *live = list.len();
    }
    list.push(Arc::downgrade(p));
}

/// Forgets every live pipeline's host pipeline (diagnostics, after the
/// translator is reloaded): each is made again on its next use (and one an
/// earlier run drew with is started at once, as at creation). Host
/// pipelines already handed out stay valid (leaked). How many were made or
/// refused.
#[cfg(feature = "diagnostics")]
pub(crate) fn invalidate() -> usize {
    let live = live();
    // Under the queue's lock, so no worker takes a pipeline between its
    // queue entry going and its reset.
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let again = Requeue::run(&mut queue, &live, workers());
    let _ = WAITING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |w| {
        Some(w.saturating_sub(again.dropped) + again.queued)
    });
    if again.queued > 0 {
        PEAK.fetch_max(WAITING.load(Ordering::Relaxed), Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
    again.forgotten
}

/// The pipelines still alive among those [`register`]ed; the dead leave the
/// list.
#[cfg(feature = "diagnostics")]
fn live() -> Vec<Arc<Pending>> {
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let (list, count) = &mut *all;
    list.retain(|p| p.strong_count() > 0);
    *count = list.len();
    list.iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// What [`invalidate`] did to the queue and the pipelines.
#[cfg(feature = "diagnostics")]
#[derive(Debug, PartialEq, Eq)]
struct Requeue {
    /// Host pipelines (or refusals) forgotten.
    forgotten: usize,
    /// Pipelines that were queued and no longer are: each was counted in
    /// [`WAITING`] once, and only a worker's make takes that back off.
    dropped: u64,
    /// Pipelines queued again (counted in [`WAITING`] again).
    queued: u64,
}

#[cfg(feature = "diagnostics")]
impl Requeue {
    /// Empties `queue`, resets every pipeline of `live`, and queues the
    /// ones drawn with so far again (with `workers` to make them), as an
    /// earlier run's are at creation, so the scene comes back sooner.
    fn run(queue: &mut Queue, live: &[Arc<Pending>], workers: bool) -> Requeue {
        let (early, requested) = (
            std::mem::take(&mut queue.early),
            std::mem::take(&mut queue.requested),
        );
        let mut dropped: Vec<*const Pending> = early
            .into_iter()
            .chain(requested)
            .filter(|p| matches!(p.queue_state.load(Ordering::Relaxed), EARLY | REQUESTED))
            .map(|p| Arc::as_ptr(&p))
            .collect();
        dropped.sort_unstable();
        dropped.dedup();
        let forgotten = live.iter().filter(|p| p.reset()).count();
        let queued = live
            .iter()
            .filter(|p| workers && p.used.load(Ordering::Relaxed) && !p.shaders.is_empty())
            .filter(|p| queue.push(p, EARLY) == Some(true))
            .count();
        Requeue {
            forgotten,
            dropped: dropped.len() as u64,
            queued: queued as u64,
        }
    }
}

#[cfg(feature = "diagnostics")]
impl Pending {
    /// Empties the host pipeline and lets the next use queue it again;
    /// whether there was one (or a refusal). One still queued or being made
    /// fills the old cell; its next use queues it again.
    fn reset(&self) -> bool {
        let had = self.made.reset();
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        had
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        // What `victory warm` makes it from (also one that never gets made).
        super::warm::note(p);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Pipelines made again for the formats bound at a draw, since the start.
static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares
/// gets a host pipeline for those formats ([`for_formats`]). On by
/// default; `VICTORY_TARGET_VARIANTS=0` sends such a draw to the host with
/// the title's pipeline, as before.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats
/// `bound`, which `p` does not declare (`host::formats_differ`): that of
/// the same shaders and state for those formats. It is a pipeline like the
/// title's own: queued at its first draw, made by a worker, waited for
/// within the frame's budget, and the draw is dropped while it is not
/// there ([`ready`]).
#[cold]
pub(crate) fn for_formats<'a>(
    p: &'a Arc<Pending>,
    bound: &TargetFormats,
) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => {
            ready(variant(p, g, &super::host::formats_for(&p.formats, bound)))
        }
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and its state `g` for the formats
/// `bound`: found in the chain that starts at `p`, or added to it (logged
/// then: once per pipeline and set of formats).
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    // (`bound` is what `host::formats_for` gives, and a state made for it
    // declares exactly it, so the walk ends at the link made for it; the
    // count is a bound all the same: past it the title's own pipeline.)
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = ?p.shaders,
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (eight render targets, then depth; VICTORY_TARGET_VARIANTS=0: the draw goes out with the title's pipeline)"
            );
            Arc::new(Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound)))))
        });
        // (A state made for `bound` declares exactly `bound`.)
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` has budget left.
/// Whether one pipeline is waited for at most one budget over the whole
/// run, not one budget every frame: a pipeline whose make takes longer
/// than the budget (a long driver compile, or one that never ends) cost
/// the whole budget in every frame a draw asked for it. After its budget
/// its draws are dropped until it is made. On unless
/// `VICTORY_PIPELINE_WAIT_ONCE=0`. From rorodev6/victory-nvidia-megafork
/// 77e13a974 (the problem of fxceless issue #1181).
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

/// What is left of `p`'s own budget ([`wait_once`]): `None` once spent.
fn own_left(p: &Pending, budget: Duration) -> Option<Duration> {
    if !wait_once() {
        return Some(Duration::MAX);
    }
    let own = budget.saturating_sub(Duration::from_micros(p.waited_us.load(Ordering::Relaxed)));
    (!own.is_zero()).then_some(own)
}

fn wait(p: &Pending, frame: u64) {
    let budget = wait_budget();
    if budget.is_zero() {
        return;
    }
    let Some(own) = own_left(p, budget) else {
        return;
    };
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let shared = shared_budget();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1).min(own);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    if wait_once() && p.made.get().is_none() {
        let before = p
            .waited_us
            .fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        if Duration::from_micros(before) < budget
            && Duration::from_micros(before) + waited >= budget
        {
            tracing::info!(
                key = p.key,
                ms = budget.as_millis() as u64,
                "a pipeline not made within its wait: its draws are dropped until it is (VICTORY_PIPELINE_WAIT_ONCE=0: waited for every frame)"
            );
        }
    }
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    crate::framelog::add(
        crate::framelog::T::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        let p = self.requested.pop_front().or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| self.early.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(
                WAITING.fetch_add(1, Ordering::Relaxed) + 1,
                Ordering::Relaxed,
            );
        }
        AVAILABLE.notify_one();
    }
}

fn next() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Starts the workers (half the logical processors, 2 to 8) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8));
        for i in 0..workers {
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .spawn(|| {
                    // Below the title's own threads (loading, recording).
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        next().make();
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved only if VICTORY_LIBRARY_SAVE_EVERY=1 (else at the world and at exit).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let failed = Arc::new(Pending::new(Vec::new(), None));
        let next = Arc::new(Pending::new(Vec::new(), None));
        let (failed_job, next_job) = (failed.clone(), next.clone());
        std::thread::spawn(move || {
            failed_job.make_with(|| panic!("synthetic pipeline build panic"));
            next_job.make_with(|| None);
        })
        .join()
        .expect("the pipeline worker survives");
        assert!(matches!(failed.made.get(), Some(None)));
        assert!(matches!(next.made.get(), Some(None)));
        // Made once: not built again.
        failed.make_with(|| panic!("a finished pipeline is not built again"));
    }

    #[test]
    fn a_pipeline_waited_its_budget_is_not_waited_again() {
        let p = Pending::new(Vec::new(), None);
        let budget = Duration::from_millis(10);
        assert_eq!(own_left(&p, budget), Some(budget));
        p.waited_us.store(4_000, Ordering::Relaxed);
        assert_eq!(own_left(&p, budget), Some(Duration::from_millis(6)));
        p.waited_us.store(10_000, Ordering::Relaxed);
        assert_eq!(own_left(&p, budget), None);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A draw into other formats than its pipeline declares finds the
    /// pipeline for them, which exists once per set of formats and is
    /// queued by its first draw like any other.
    #[test]
    fn a_pipeline_for_bound_formats_is_made_once() {
        // The title's pipeline declares one render target, format 24.
        let p = Arc::new(Pending::new(
            Vec::new(),
            Some(Box::new(GraphicsState::declaring(24))),
        ));
        assert_eq!(p.formats, [24, 0, 0, 0, 0, 0, 0, 0, 0]);
        let g = p.graphics.as_deref().unwrap();
        let (a, b) = ([26, 0, 0, 0, 0, 0, 0, 0, 0], [28, 0, 0, 0, 0, 0, 0, 0, 0]);
        let first = variant(&p, g, &a);
        assert_eq!(first.formats, a);
        assert_ne!(first.key, p.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        let second = variant(&p, g, &b);
        assert_eq!(second.formats, b);
        assert!(!Arc::ptr_eq(first, second));
        assert_ne!(second.key, first.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        assert!(Arc::ptr_eq(second, variant(&p, g, &b)));
        assert_eq!(first.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &earlier));
        assert!(queue.pop().is_none());
    }

    /// A shader of the given stage with fake container bytes (never
    /// translated here).
    #[cfg(feature = "diagnostics")]
    fn shaders(bytes: &[u8]) -> Vec<Arc<Shader>> {
        vec![super::super::shader("compute", bytes)]
    }

    /// After a reload: queued pipelines leave the queue (and the count of
    /// waiting ones) once, every pipeline's host pipeline is forgotten, and
    /// the ones drawn with are queued again; a released one is no longer
    /// listed.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn invalidation_requeues_drawn_pipelines_and_keeps_the_count() {
        let drawn = Arc::new(Pending::new(shaders(b"reload test: drawn"), None));
        let queued = Arc::new(Pending::new(shaders(b"reload test: queued"), None));
        let idle = Arc::new(Pending::new(shaders(b"reload test: idle"), None));
        drawn.used.store(true, Ordering::Relaxed);
        // Made before the reload (here: refused).
        drawn.made.get_or_init(|| None);
        idle.made.get_or_init(|| None);
        let old = drawn.made.get().unwrap() as *const Option<HostPipeline>;

        let mut queue = Queue::new();
        // Queued at creation, then promoted by a draw: two entries, one count.
        assert_eq!(queue.push(&queued, EARLY), Some(true));
        assert_eq!(queue.push(&queued, REQUESTED), Some(false));
        // An entry a worker already claimed counts no more.
        let claimed = Arc::new(Pending::new(Vec::new(), None));
        queue.push(&claimed, EARLY);
        claimed.queue_state.store(MAKING, Ordering::Relaxed);

        let live = [drawn.clone(), queued.clone(), idle.clone()];
        let again = Requeue::run(&mut queue, &live, true);
        assert_eq!(
            again,
            Requeue {
                forgotten: 2,
                dropped: 1,
                queued: 1
            }
        );
        assert!(drawn.made.get().is_none() && idle.made.get().is_none());
        // The old answer is still readable where it was.
        // SAFETY: a reset leaks the old cell.
        assert!(unsafe { &*old }.is_none());
        assert_eq!(queued.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(idle.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(Arc::ptr_eq(&queue.pop().unwrap(), &drawn));
        assert!(queue.pop().is_none());

        // Without workers nothing is queued again.
        drawn.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        let again = Requeue::run(&mut Queue::new(), &live, false);
        assert_eq!(again.queued, 0);
    }

    /// Released pipelines leave the list [`invalidate`] walks.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn released_pipelines_are_not_listed() {
        let gone = Arc::new(Pending::new(Vec::new(), None));
        register(&gone);
        let kept = Arc::new(Pending::new(Vec::new(), None));
        register(&kept);
        let weak = Arc::downgrade(&gone);
        drop(gone);
        let live = live();
        assert!(live.iter().any(|p| Arc::ptr_eq(p, &kept)));
        assert!(!ALL.lock().unwrap().0.iter().any(|w| w.ptr_eq(&weak)));
    }
}
