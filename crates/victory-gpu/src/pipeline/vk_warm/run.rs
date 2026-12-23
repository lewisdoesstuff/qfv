//! The warm itself ([`run`]): the list's pipelines made on as many threads
//! as the PC has, each translated and compiled by the thread that took it.
//!
//! - **One thread, one pipeline, start to end.** Translating on one set of
//!   threads and compiling on another had two threads a processor, and the
//!   compiles starved for the first half minute of every process. The threads
//!   run below normal priority: the PC stays usable.
//! - **Nothing is held.** A pipeline is let go as soon as it is made
//!   (`CompilePool::warm_compute`): the driver's cache has it. A program is
//!   read when a pipeline needs it and dropped with the last one that does.
//! - **No long tail.** The costly third of the list (by container size) is
//!   spread over its first part ([`order`]): a compute program can take 200
//!   times the median one's time, and one that starts last is waited for alone.
//! - **One pair, one thread.** The graphics records with the same programs go
//!   to one thread: the first compiles, the others find it in the cache.
//!   (Side by side they compiled the same programs again.)
//! - **Saved as it goes.** NVIDIA's driver writes each pipeline as it is made
//!   (`victory_vk::shader::driver_cache`); another's blob is written every
//!   minute or so ([`checkpoint_due`]). [`Journal`] tells a parent process
//!   which records are safe on disk, and which are being made.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use victory_decode::pso::PsoState;
use victory_vk::shader::pipeline::{PrimeReport, Primed, Warmed};

use super::super::Shader;
use super::super::vk_list::{self, CONTAINERS};
use crate::vkpipe::{NotWarmed, VkPso};

/// Shader libraries primed by a warm ([`Report`]).
#[derive(Default)]
struct PrimeCounts {
    made: AtomicUsize,
    hits: AtomicUsize,
    seen: AtomicUsize,
    failed: AtomicUsize,
}

impl PrimeCounts {
    fn add(&self, r: &PrimeReport) {
        for p in [&r.pre, &r.frag] {
            match p {
                Primed::Seen => self.seen.fetch_add(1, Relaxed),
                Primed::Made { hit, .. } => {
                    self.hits.fetch_add(usize::from(*hit), Relaxed);
                    self.made.fetch_add(1, Relaxed)
                }
                Primed::Failed(e) => {
                    let n = self.failed.fetch_add(1, Relaxed) + 1;
                    if n <= 16 {
                        tracing::warn!(error = %e, failed = n, "vk warm: a shader library was not primed (logged for the first 16)");
                    }
                    n
                }
            };
        }
    }
}

/// What [`run`] did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub records: usize,
    pub broken: usize,
    pub compute: usize,
    pub graphics: usize,
    /// PSO-book records (`p`) whose libraries were asked for.
    pub created: usize,
    /// Shader libraries made into the driver's cache (`hits` of them were
    /// there already), shared with an earlier PSO (`seen`), refused.
    pub primed: usize,
    pub prime_hits: usize,
    pub prime_seen: usize,
    pub prime_failed: usize,
    pub refused: usize,
    pub failed: usize,
    /// Of `compute` and `graphics`: in the driver's cache before.
    pub cached: usize,
    /// What the pipelines take on disk.
    pub blob_bytes: usize,
    pub threads: usize,
    pub elapsed: Duration,
    /// Thread time by kind of work (`victory_vk::shader::times`).
    pub times: String,
    /// Stopped on request before every pipeline was made (what was made is
    /// on disk).
    pub stopped: bool,
    /// Records made (or refused) when it ended, of `records`.
    pub made: usize,
}

/// How far a warm is, in records (a record is one pipeline of the list;
/// a graphics record per bound-format variant).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    pub made: usize,
    pub total: usize,
    pub core_made: usize,
    pub core: usize,
    /// The core's records are all made (`core > 0`).
    pub core_ready: bool,
    /// Set once, with the call that first has `core_ready`: the bytes of
    /// the blob saved at that moment, so playing on from here loses nothing
    /// even if the warm is killed.
    pub saved_blob: Option<usize>,
}

/// What a warm tells a parent process as it happens, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Journal {
    /// Thread `worker` starts on `record`, or on nothing: what it was on
    /// before is made (or refused, or broken).
    At {
        worker: usize,
        record: Option<usize>,
    },
    /// The first `n` records that ended, in the order they were told, are on
    /// disk.
    Saved(usize),
}

/// What a caller can ask of [`run`] and hear from it.
pub struct Control<'a> {
    /// Polled about every 200 ms; `true` asks the warm to stop where it is:
    /// no more pipelines are started, those being compiled finish, and the
    /// blob is saved.
    pub stop: &'a dyn Fn() -> bool,
    /// The first `core` records of the list (its order is the priority) are
    /// the ones worth playing on; 0: none named.
    pub core: usize,
    /// Where each further part of the list ends (ascending, from `core` up): a
    /// part is started after the one before it. Empty: the core, then the rest.
    pub parts: &'a [usize],
    /// About every two seconds, and once more when the core is made.
    pub made: &'a dyn Fn(Made),
    /// Every start and end of a record, as it happens (a child warm's
    /// parent finds the record a crash or hang was on).
    pub journal: Option<&'a (dyn Fn(Journal) + Sync)>,
}

impl Control<'_> {
    /// No stop, no core: [`run`] as it was.
    pub fn none() -> Control<'static> {
        Control {
            stop: &|| false,
            core: 0,
            parts: &[],
            made: &|_| {},
            journal: None,
        }
    }
}

/// Records one thread makes one after another: a compute record, or every
/// graphics record of one set of programs.
#[derive(Debug, PartialEq, Eq)]
struct Item {
    /// By their place in the list.
    records: Vec<usize>,
    /// The part of the list it is in: 0 is the core.
    part: usize,
    /// The size of its containers, in bytes.
    cost: u64,
}

/// A record's stages field.
fn stages_of(line: &str) -> &str {
    line.split('\t').nth(1).unwrap_or_default()
}

/// A graphics record's PSO: its stages and state fields (`<stages>\t<state
/// hex>`), the same for a `g` record and a `p` one, so the records of one
/// PSO share one `vkpipe::make`.
fn pso_of(line: &str) -> &str {
    let mut at = line.match_indices('\t').map(|(i, _)| i);
    match (at.next(), at.nth(1)) {
        (Some(a), Some(b)) => &line[a + 1..b],
        (Some(a), None) => &line[a + 1..],
        _ => line,
    }
}

/// The items of `lines`, in the list's order (an item stands where its
/// first record does). `ends`: where the core and each further part of the
/// list end. `size`: a container's bytes, by its hash.
fn items(lines: &[&str], ends: &[usize], size: &dyn Fn(&str) -> u64) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    let mut of: HashMap<(usize, &str), usize> = HashMap::new();
    for (at, line) in lines.iter().enumerate() {
        let stages = stages_of(line);
        let part = ends.iter().filter(|&&end| end <= at).count();
        if let Some(&i) = of.get(&(part, stages)) {
            out[i].records.push(at);
            continue;
        }
        of.insert((part, stages), out.len());
        let cost = stages
            .split(',')
            .filter_map(|s| s.split_once(':'))
            .map(|(_, hash)| size(hash))
            .sum();
        out.push(Item {
            records: vec![at],
            part,
            cost,
        });
    }
    out
}

/// The order `items` are started in: part by part, the core first; within
/// a part, the costliest 3 in 10 are dealt out evenly over the first
/// 6 in 10 (the costliest of them first) and the others keep the list's
/// order. So nothing long starts near the end, the long ones do not all run
/// at once (a big compile takes hundreds of MB), and the count of records
/// made grows evenly.
fn order(items: &[Item]) -> Vec<usize> {
    let mut out = Vec::with_capacity(items.len());
    let parts = items.iter().map(|i| i.part + 1).max().unwrap_or(0);
    for p in 0..parts {
        let part: Vec<usize> = (0..items.len()).filter(|&i| items[i].part == p).collect();
        let mut big = part.clone();
        big.sort_by_key(|&i| (std::cmp::Reverse(items[i].cost), i));
        big.truncate(part.len() * 3 / 10);
        let is_big: std::collections::HashSet<usize> = big.iter().copied().collect();
        let mut small = part.iter().copied().filter(|i| !is_big.contains(i));
        // Of the first 6 in 10, every other one is a big one.
        for i in big {
            out.push(i);
            out.extend(small.next());
        }
        out.extend(small);
    }
    out
}

/// Whether what was made is saved now (and a parent told): `since` the last
/// save (or the start), with the last save having taken `cost`. A blob's save
/// copies and hashes the whole cache (1-2 GB at the end of a full warm), so
/// it stays under a thirtieth of the time; a driver that writes them itself
/// has only the parent's news to give.
fn checkpoint_due(since: Duration, cost: Duration, by_driver: bool) -> bool {
    let least = Duration::from_secs(if by_driver { 10 } else { 60 });
    since >= least.max(cost * 30)
}

/// The containers of a warm, read when a record needs one and dropped with
/// the last record that has it.
struct Containers {
    dir: PathBuf,
    live: Mutex<HashMap<String, Weak<Shader>>>,
}

impl Containers {
    fn shaders(&self, stages: &[(&'static str, &str)]) -> Option<Vec<Arc<Shader>>> {
        stages
            .iter()
            .map(|&(stage, hash)| self.shader(stage, hash))
            .collect()
    }

    fn shader(&self, stage: &'static str, hash: &str) -> Option<Arc<Shader>> {
        let lock = || self.live.lock().unwrap_or_else(|e| e.into_inner());
        let key = format!("{stage}:{hash}");
        if let Some(s) = lock().get(&key).and_then(Weak::upgrade) {
            return Some(s);
        }
        let s = super::super::shader(stage, &read_container(&self.dir, hash)?);
        lock().insert(key, Arc::downgrade(&s));
        Some(s)
    }
}

/// A container by its hash, if the file holds that one.
pub(super) fn read_container(dir: &Path, hash: &str) -> Option<Vec<u8>> {
    std::fs::read(dir.join(format!("{hash}.cdxil")))
        .ok()
        .filter(|b| super::super::cache_dir::container_hash(b) == hash)
}

/// How a record ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Compute,
    Graphics,
    Created,
    /// Not readable, or a container is missing.
    Broken,
    /// It has no pipeline (a program that does not translate, ...).
    Refused,
    /// The driver would not make it.
    Failed,
}

impl Outcome {
    const ALL: usize = 6;
}

/// The state of a running warm the threads share.
struct Warm<'a> {
    lines: &'a [&'a str],
    items: &'a [Item],
    order: &'a [usize],
    containers: Containers,
    next: AtomicUsize,
    stopping: AtomicBool,
    /// By record: ended.
    ended: Vec<AtomicBool>,
    outcomes: [AtomicUsize; Outcome::ALL],
    cached: AtomicUsize,
    primes: PrimeCounts,
    workers_left: AtomicUsize,
    memory: Room,
    /// Records ended so far, as the journal was told them.
    journaled: Mutex<usize>,
    journal: Option<&'a (dyn Fn(Journal) + Sync)>,
}

impl Warm<'_> {
    /// Thread `worker` goes from `done` to `record`.
    fn at(&self, worker: usize, done: Option<(usize, Outcome)>, record: Option<usize>) {
        let mut n = self.journaled.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((r, how)) = done {
            self.outcomes[how as usize].fetch_add(1, Relaxed);
            self.ended[r].store(true, Relaxed);
            *n += 1;
        }
        if let Some(tell) = self.journal {
            tell(Journal::At { worker, record });
        }
    }

    fn work(&self, worker: usize) {
        while !self.stopping.load(Relaxed) {
            let i = self.next.fetch_add(1, Relaxed);
            let Some(&item) = self.order.get(i) else {
                break;
            };
            self.memory.enter(&self.stopping);
            self.item(worker, &self.items[item]);
            self.memory.leave();
        }
    }

    fn item(&self, worker: usize, item: &Item) {
        // The PSO the records before made, with its fields: a graphics
        // record per bound-format variant shares it, and its programs stay
        // for the item's other states.
        let mut pso: Option<(&str, Arc<VkPso>)> = None;
        let mut done = None;
        for &at in &item.records {
            if self.stopping.load(Relaxed) {
                break;
            }
            self.at(worker, done, Some(at));
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.record(self.lines[at], &mut pso)
            }));
            let how = made.unwrap_or_else(|_| {
                tracing::warn!(record = at, "vk warm: a record panicked");
                Outcome::Failed
            });
            done = Some((at, how));
        }
        if done.is_some() {
            self.at(worker, done, None);
        }
    }

    fn record<'l>(&self, line: &'l str, pso: &mut Option<(&'l str, Arc<VkPso>)>) -> Outcome {
        let Some(parsed) = vk_list::parse(line) else {
            return Outcome::Broken;
        };
        let mut make = |stages: &[(&'static str, &str)], state: PsoState| {
            let key = pso_of(line);
            if let Some((k, p)) = &*pso
                && *k == key
            {
                return Ok(p.clone());
            }
            let shaders = self.containers.shaders(stages).ok_or(Outcome::Broken)?;
            let made = crate::vkpipe::make(&shaders, Some(state)).ok_or(Outcome::Refused)?;
            let made = Arc::new(made);
            // The one before goes only now: they mostly share programs.
            *pso = Some((key, made.clone()));
            Ok(made)
        };
        let made = |outcome: Outcome| {
            move |how: Warmed| {
                self.cached
                    .fetch_add(usize::from(how == Warmed::Cached), Relaxed);
                outcome
            }
        };
        let not = |e: NotWarmed| match e {
            NotWarmed::Refused(why) => {
                tracing::debug!(%why, "vk warm: a record has no pipeline");
                Outcome::Refused
            }
            NotWarmed::Failed(e) => {
                tracing::warn!(error = %e, "vk warm: a pipeline was not made");
                Outcome::Failed
            }
        };
        match parsed {
            vk_list::Line::Compute(stages) => match self.containers.shaders(&stages) {
                Some(shaders) => {
                    crate::vkpipe::warm_compute(&shaders).map_or_else(not, made(Outcome::Compute))
                }
                None => Outcome::Broken,
            },
            vk_list::Line::Graphics {
                stages,
                state,
                colors,
                depth,
                samples,
                ia_rects,
            } => match make(&stages, state) {
                Ok(p) => crate::vkpipe::warm_graphics(&p, &colors, depth, samples, ia_rects)
                    .map_or_else(not, made(Outcome::Graphics)),
                Err(e) => e,
            },
            vk_list::Line::Created { stages, state } => match make(&stages, state) {
                Ok(p) => match crate::vkpipe::prime_declared(&p) {
                    Ok(r) => {
                        self.primes.add(&r);
                        Outcome::Created
                    }
                    Err(_) => Outcome::Refused,
                },
                Err(e) => e,
            },
        }
    }

    fn made(&self, core: usize) -> Made {
        let count = |r: &[AtomicBool]| r.iter().filter(|e| e.load(Relaxed)).count();
        let core_made = count(&self.ended[..core]);
        Made {
            made: core_made + count(&self.ended[core..]),
            total: self.ended.len(),
            core_made,
            core,
            core_ready: core > 0 && core_made == core,
            saved_blob: None,
        }
    }
}

/// Keeps a warm from running the PC out of memory: a compile of a large
/// program takes several hundred MB, and a 16 GB PC has as many threads as a
/// 64 GB one. While little RAM is free a thread that has ended an item waits
/// for others to end before it takes another; one always works.
struct Room {
    active: AtomicUsize,
    waits: AtomicUsize,
    low: u64,
    free: fn() -> Option<u64>,
}

/// Free RAM a warm leaves alone: a sixteenth of the PC's, 1 GB at least and
/// 2 GB at most.
fn room_low(total: u64) -> u64 {
    (total / 16).clamp(1 << 30, 2 << 30)
}

impl Room {
    fn new() -> Room {
        Room {
            active: AtomicUsize::new(0),
            waits: AtomicUsize::new(0),
            low: room_low(ram().map_or(0, |(_, total)| total)),
            free: || ram().map(|(free, _)| free),
        }
    }

    fn enter(&self, stopping: &AtomicBool) {
        let mut waited = false;
        loop {
            let low = (self.free)().is_some_and(|free| free < self.low);
            let others = self.active.fetch_add(1, Relaxed);
            if !low || others == 0 || stopping.load(Relaxed) {
                return;
            }
            self.active.fetch_sub(1, Relaxed);
            if !waited {
                waited = true;
                self.waits.fetch_add(1, Relaxed);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn leave(&self) {
        self.active.fetch_sub(1, Relaxed);
    }
}

/// The PC's free RAM and all of it, in bytes.
fn ram() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a plain query into a structure of the size it says.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut m) != 0).then_some((m.ullAvailPhys, m.ullTotalPhys))
    }
}

/// Makes every pipeline of `text` (a list, [`vk_list`]: the runs' record or
/// a preset) into the driver's cache and sees it saved. The containers come
/// from the library's `containers/` folder (the caller fills in any the list
/// names that it lacks). The list's core records are started before the
/// rest, and that part by part ([`order`]). `progress` is called about every two seconds with
/// (ended, total, being made); `ctl` can stop the warm early and hears of the
/// core records ([`Control`]). Needs `VICTORY_BACKEND=vk` and the library
/// folder set.
pub fn run(
    text: &str,
    progress: &dyn Fn(usize, usize, usize),
    ctl: &Control,
) -> std::io::Result<Report> {
    let started = Instant::now();
    let dir = super::super::cache_dir::dir()
        .ok_or_else(|| std::io::Error::other("no pipeline folder set (use_pipeline_cache)"))?
        .join(CONTAINERS);
    let b = crate::backend::vk().ok_or_else(|| {
        std::io::Error::other("no vk backend (VICTORY_BACKEND=vk, and a card that makes it)")
    })?;
    let lines: Vec<&str> = vk_list::records(text).collect();
    let core = ctl.core.min(lines.len());
    let sizes = std::cell::RefCell::new(HashMap::<String, u64>::new());
    let size = |hash: &str| {
        *sizes
            .borrow_mut()
            .entry(hash.to_owned())
            .or_insert_with(|| vk_list::container_bytes(&dir, hash))
    };
    let ends: Vec<usize> = std::iter::once(core)
        .chain(ctl.parts.iter().copied())
        .collect();
    let items = items(&lines, &ends, &size);
    let order = order(&items);
    // `VICTORY_VK_COMPILE_THREADS` (`victory warm --jobs` sets it), else one
    // a logical processor, 4 to 24 (`victory_mem::cpu`); never more than the
    // work.
    let threads =
        crate::cores::threads(victory_mem::cpu::Pool::WarmCompile).clamp(1, items.len().max(1));
    let warm = Warm {
        lines: &lines,
        items: &items,
        order: &order,
        containers: Containers {
            dir: dir.clone(),
            live: Mutex::default(),
        },
        next: AtomicUsize::new(0),
        stopping: AtomicBool::new(false),
        ended: lines.iter().map(|_| AtomicBool::new(false)).collect(),
        outcomes: std::array::from_fn(|_| AtomicUsize::new(0)),
        cached: AtomicUsize::new(0),
        primes: PrimeCounts::default(),
        workers_left: AtomicUsize::new(threads),
        memory: Room::new(),
        journaled: Mutex::new(0),
        journal: ctl.journal,
    };
    let mut rep = Report {
        records: lines.len(),
        threads,
        ..Report::default()
    };
    let before = std::cell::Cell::new(0);
    let save = |rep: &mut Report, last: bool| -> std::io::Result<usize> {
        let ended = *warm.journaled.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = b
            .compile
            .save_blob()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        rep.blob_bytes = bytes;
        // What the driver writes itself is under way for a moment: it is said
        // to be there one save later.
        let sure = match b.compile.driver_keeps() && !last {
            true => before.replace(ended),
            false => ended,
        };
        if let Some(tell) = ctl.journal {
            tell(Journal::Saved(sure));
        }
        Ok(bytes)
    };
    (ctl.made)(warm.made(core));
    std::thread::scope(|s| {
        for w in 0..threads {
            let warm = &warm;
            let spawned = std::thread::Builder::new()
                .name(format!("vk-warm-{w}"))
                .spawn_scoped(s, move || {
                    victory_vk::warm_thread();
                    warm.work(w);
                    warm.workers_left
                        .fetch_sub(1, std::sync::atomic::Ordering::Release);
                });
            if spawned.is_err() {
                warm.workers_left.fetch_sub(1, Relaxed);
            }
        }
        let (mut last_save, mut save_cost) = (Instant::now(), Duration::ZERO);
        let (mut last_said, mut core_said) = (Instant::now(), false);
        while warm.workers_left.load(std::sync::atomic::Ordering::Acquire) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            if !warm.stopping.load(Relaxed) && (ctl.stop)() {
                warm.stopping.store(true, Relaxed);
                rep.stopped = true;
            }
            let mut m = warm.made(core);
            let first_core = m.core_ready && !core_said;
            let by_driver = b.compile.driver_keeps();
            if first_core || checkpoint_due(last_save.elapsed(), save_cost, by_driver) {
                let t = Instant::now();
                let saved = save(&mut rep, false);
                save_cost = t.elapsed();
                last_save = Instant::now();
                if first_core {
                    core_said = true;
                    m.saved_blob = saved.ok();
                }
            }
            if first_core || last_said.elapsed() >= Duration::from_secs(2) {
                last_said = Instant::now();
                progress(m.made, m.total, warm.memory.active.load(Relaxed));
                (ctl.made)(m);
            }
        }
    });
    let end = warm.made(core);
    // A stop asked for as the last record ended stopped nothing.
    rep.stopped &= end.made < end.total;
    rep.made = end.made;
    // Whatever was made, however the warm ended, is saved.
    save(&mut rep, true)?;
    (ctl.made)(end);
    let n = |o: Outcome| warm.outcomes[o as usize].load(Relaxed);
    rep.compute = n(Outcome::Compute);
    rep.graphics = n(Outcome::Graphics);
    rep.created = n(Outcome::Created);
    rep.broken = n(Outcome::Broken);
    rep.refused = n(Outcome::Refused);
    rep.failed = n(Outcome::Failed);
    rep.cached = warm.cached.load(Relaxed);
    rep.primed = warm.primes.made.load(Relaxed);
    rep.prime_hits = warm.primes.hits.load(Relaxed);
    rep.prime_seen = warm.primes.seen.load(Relaxed);
    rep.prime_failed = warm.primes.failed.load(Relaxed);
    let waits = warm.memory.waits.load(Relaxed);
    if waits > 0 {
        tracing::info!(waits, "vk warm: threads waited for RAM");
    }
    rep.elapsed = started.elapsed();
    rep.times = victory_vk::shader::times::said();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(hash: &str) -> u64 {
        u64::from_str_radix(hash, 16).unwrap_or(0)
    }

    /// Compute records that cost what `costs` says.
    fn computes(costs: &[u64]) -> Vec<String> {
        costs
            .iter()
            .map(|c| format!("c\tcompute:{c:016x}"))
            .collect()
    }

    #[test]
    fn the_records_of_one_set_of_programs_are_one_item() {
        let lines = [
            "g\tvertex:0000000000000001,pixel:0000000000000002\tAA\t28\t0\t1\t0",
            "c\tcompute:0000000000000003",
            "p\tvertex:0000000000000001,pixel:0000000000000002\tBB",
            "g\tvertex:0000000000000001\tAA\t28\t0\t1\t0",
        ];
        let got = items(&lines, &[0], &cost);
        let what: Vec<_> = got.iter().map(|i| (i.records.clone(), i.cost)).collect();
        assert_eq!(what, [(vec![0, 2], 3), (vec![1], 3), (vec![3], 1)]);
        // Not across the core's end: the core waits for nothing else.
        let got = items(&lines, &[2], &cost);
        let what: Vec<_> = got.iter().map(|i| (i.records.clone(), i.part)).collect();
        assert_eq!(
            what,
            [(vec![0], 0), (vec![1], 0), (vec![2], 1), (vec![3], 1)]
        );
    }

    #[test]
    fn costly_items_start_early_and_not_together() {
        let costs: Vec<u64> = (0..100)
            .map(|i| if i % 10 == 9 { 1000 + i } else { i })
            .collect();
        let lines = computes(&costs);
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let items = items(&lines, &[0], &cost);
        let o = order(&items);
        // Each once.
        let mut sorted = o.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
        // The costliest first, none of the ten in the last 4 in 10.
        assert_eq!(items[o[0]].cost, 1099);
        let last = o.iter().rposition(|&i| items[i].cost >= 1000).unwrap();
        assert!(last < 60, "{last}");
        // With others between them.
        assert!(
            o.windows(2)
                .all(|w| w.iter().any(|&i| items[i].cost < 1000))
        );
        // The core is started before the rest, whatever it costs.
        let items = super::items(&lines, &[30], &cost);
        let o = order(&items);
        assert!(o[..30].iter().all(|&i| items[i].part == 0));
        // And so is each further part, before the next.
        let items = super::items(&lines, &[30, 50, 70], &cost);
        let parts: Vec<usize> = order(&items).iter().map(|&i| items[i].part).collect();
        assert!(parts.is_sorted());
        let of = |p| parts.iter().filter(|&&x| x == p).count();
        assert_eq!([of(0), of(1), of(2), of(3)], [30, 20, 20, 30]);
        assert!(order(&[]).is_empty());
    }

    #[test]
    fn a_checkpoint_costs_little_of_the_time() {
        let s = Duration::from_secs;
        assert!(!checkpoint_due(s(59), Duration::ZERO, false));
        assert!(checkpoint_due(s(60), s(1), false));
        assert!(!checkpoint_due(s(100), s(5), false));
        assert!(checkpoint_due(s(150), s(5), false));
        assert!(!checkpoint_due(s(9), Duration::ZERO, true));
        assert!(checkpoint_due(s(10), Duration::ZERO, true));
    }

    #[test]
    fn a_warm_waits_for_ram_but_never_alone() {
        assert_eq!(room_low(16 << 30), 1 << 30);
        assert_eq!(room_low(24 << 30), 3 << 29);
        assert_eq!(room_low(128 << 30), 2 << 30);
        let room = |free| Room {
            active: AtomicUsize::new(0),
            waits: AtomicUsize::new(0),
            low: 1000,
            free,
        };
        let stopping = AtomicBool::new(false);
        // Little free: the first enters, the next waits until it leaves.
        let r = room(|| Some(10));
        r.enter(&stopping);
        std::thread::scope(|s| {
            let t = s.spawn(|| r.enter(&stopping));
            while r.waits.load(Relaxed) == 0 {
                std::thread::yield_now();
            }
            assert!(!t.is_finished());
            r.leave();
            t.join().unwrap();
        });
        assert_eq!(r.active.load(Relaxed), 1);
        // Enough free, or no answer: nobody waits.
        for r in [room(|| Some(1000)), room(|| None)] {
            r.enter(&stopping);
            r.enter(&stopping);
            assert_eq!(r.waits.load(Relaxed), 0);
        }
    }
}
