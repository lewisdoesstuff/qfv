//! Host pipelines compiled ahead of a run (`victory warm`), with the title
//! not running.
//!
//! On reaching the world the title wants about 1,650 new
//! pipelines, and the host driver's compile dominates: a median of 4.5 s
//! and up to 25-33 s for the biggest compute programs (fork run 13). The
//! six runtime workers then take about an hour to settle. The library keeps
//! what a run compiled, but only what that run got round to.
//!
//! So each title pipeline a run draws or dispatches with is recorded the
//! first time ([`note`]): its stages, by the hash the logs name them with,
//! and its graphics state ([`GraphicsState::encode`]), in
//! `warm-pipelines.txt` beside the early list, with its shader containers
//! in `containers/` (written by the library's periodic save, off the
//! title's threads). `victory warm` reads the early list and these records
//! ([`plan`]), makes each listed host pipeline with the runtime's own code
//! ([`HostPipeline::new`]: the same root signatures, state and library
//! names) on every core, and saves the library the next run loads.
//! Pipelines already in the library are loaded, not compiled ([`run`]); with
//! `library_skip_known` (`victory warm`'s default), those the library's
//! index knows to be there are not even loaded (`library::names`).
//!
//! An early key with no record (a run of a build before this one): its
//! compute pipelines can still be found, since a compute key is a hash of
//! the container's hash alone ([`compute_key`]); `victory warm` looks for
//! them in the game's shader archive. A graphics key also hashes the
//! graphics state, which only the record has.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::host::{GraphicsState, HostPipeline};
use super::make::Pending;

pub(crate) const RECORD_FILE: &str = "warm-pipelines.txt";
const CONTAINERS: &str = "containers";

/// The records on disk (by key, the whole line) and those not written yet.
struct Records {
    lines: BTreeMap<String, String>,
    new: Vec<Arc<Pending>>,
}

static RECORDS: Mutex<Option<Records>> = Mutex::new(None);

fn records() -> std::sync::MutexGuard<'static, Option<Records>> {
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    if records.is_none() {
        let text = super::library::dir()
            .and_then(|d| std::fs::read_to_string(d.join(RECORD_FILE)).ok())
            .unwrap_or_default();
        let lines = text
            .lines()
            .filter_map(|l| {
                Some((
                    l.split('\t').next().filter(|k| !k.is_empty())?.to_owned(),
                    l.to_owned(),
                ))
            })
            .collect();
        *records = Some(Records {
            lines,
            new: Vec::new(),
        });
    }
    records
}

/// At a title pipeline's first draw or dispatch: recorded for `victory
/// warm` if it is not yet (written by the next save).
pub(crate) fn note(p: &Arc<Pending>) {
    if p.shaders.is_empty() || super::library::dir().is_none() {
        return;
    }
    let mut records = records();
    let Some(r) = records.as_mut() else { return };
    if r.lines.len() + r.new.len() < super::library::EARLY_MAX
        && !r.lines.contains_key(&p.key)
        && !r.new.iter().any(|n| n.key == p.key)
    {
        r.new.push(p.clone());
    }
}

/// Whether records wait to be written.
pub(crate) fn changed() -> bool {
    RECORDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|r| !r.new.is_empty())
}

/// Writes the records waiting, and their containers, into `dir`.
pub(crate) fn save(dir: &Path) -> std::io::Result<()> {
    let new = {
        let mut records = records();
        let Some(r) = records.as_mut() else {
            return Ok(());
        };
        std::mem::take(&mut r.new)
    };
    if new.is_empty() {
        return Ok(());
    }
    let containers = dir.join(CONTAINERS);
    std::fs::create_dir_all(&containers)?;
    let mut lines = Vec::with_capacity(new.len());
    for p in &new {
        for s in &p.shaders {
            let path = containers.join(format!("{}.cdxil", s.hash));
            if !path.exists() {
                super::library::write_atomically(&path, &s.container)?;
            }
        }
        lines.push((p.key.clone(), line(p)));
    }
    let mut records = records();
    let Some(r) = records.as_mut() else {
        return Ok(());
    };
    r.lines.extend(lines);
    let mut text = r.lines.values().cloned().collect::<Vec<_>>().join("\n");
    text.push('\n');
    super::library::write_atomically(&dir.join(RECORD_FILE), text.as_bytes())
}

/// `key<TAB>stage:hash,stage:hash<TAB>state words in hex, or -`.
fn line(p: &Pending) -> String {
    use std::fmt::Write;
    let shaders: Vec<String> = p
        .shaders
        .iter()
        .map(|s| format!("{}:{}", s.stage, s.hash))
        .collect();
    let state = match &p.graphics {
        Some(g) => g.encode().iter().fold(String::new(), |mut s, w| {
            let _ = write!(s, "{w:08x}");
            s
        }),
        None => "-".to_owned(),
    };
    format!("{}\t{}\t{state}", p.key, shaders.join(","))
}

/// The stage names pipelines use (`Shader::stage`).
fn stage(name: &str) -> Option<&'static str> {
    [
        "vertex",
        "pixel",
        "domain",
        "hull",
        "geometry",
        "mesh",
        "amplification",
        "compute",
    ]
    .into_iter()
    .find(|s| *s == name)
}

/// The early key of a compute pipeline whose one container hashes to
/// `hash` (the 16 hex digits the logs name shaders by): what the title's
/// creation of it computes ([`Pending::new`]).
pub fn compute_key(hash: &str) -> String {
    let mut key = blake3::Hasher::new();
    key.update(b"compute");
    key.update(hash.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The 16 hex digits a container is named by in the logs and records.
pub fn container_hash(container: &[u8]) -> String {
    blake3::hash(container).to_hex()[..16].to_owned()
}

/// What `victory warm` will make.
pub struct Plan {
    /// Early keys in the list.
    pub listed: usize,
    jobs: Vec<Arc<Pending>>,
    /// Early keys with no record yet, and so not in `jobs`.
    pub unrecorded: HashSet<String>,
    /// Records whose containers are missing, or whose remade key differs
    /// from the recorded one (a record of an older format).
    pub broken: Vec<String>,
}

/// What [`Plan::check_roots`] found.
#[derive(Debug, Default)]
pub struct RootCheck {
    /// Pipelines whose shaders all translated.
    pub checked: usize,
    /// Pipelines with a shader that does not translate.
    pub untranslated: usize,
    /// The most root dwords of a pipeline.
    pub most: u32,
    /// Pipelines past D3D12's 64 root dwords: their shaders and dwords.
    pub over: Vec<(String, u32)>,
}

impl Plan {
    /// Translates every planned pipeline's shaders (into the shader cache,
    /// as the warm-up would) and counts the root dwords its host root
    /// signature would have (`HostShader::root_dwords`, which the host
    /// checks against the parameters it makes): no card, nothing compiled.
    pub fn check_roots(&self, jobs: usize) -> RootCheck {
        let bounded = super::host::bounded_root_srvs();
        let next = AtomicUsize::new(0);
        let out = Mutex::new(RootCheck::default());
        std::thread::scope(|s| {
            for _ in 0..jobs.clamp(1, self.jobs.len().max(1)) {
                s.spawn(|| {
                    while let Some(p) = self.jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let dwords: Option<u32> = p
                            .shaders
                            .iter()
                            .map(|sh| sh.translated().map(|t| t.host.root_dwords(bounded)))
                            .sum();
                        let mut o = out.lock().unwrap_or_else(|e| e.into_inner());
                        match dwords {
                            None => o.untranslated += 1,
                            Some(d) => {
                                o.checked += 1;
                                o.most = o.most.max(d);
                                if d > victory_shader::emit::ROOT_SIGNATURE_DWORDS {
                                    o.over.push((format!("{:?}", p.shaders), d));
                                }
                            }
                        }
                    }
                });
            }
        });
        out.into_inner().unwrap_or_else(|e| e.into_inner())
    }

    /// Pipelines to make: compute and graphics.
    pub fn counts(&self) -> (usize, usize) {
        let compute = self.jobs.iter().filter(|p| p.graphics.is_none()).count();
        (compute, self.jobs.len() - compute)
    }

    /// Adds the compute pipeline of `container` if its key is one of
    /// [`Plan::unrecorded`]; whether it was.
    pub fn add_compute(&mut self, container: &[u8]) -> bool {
        let key = compute_key(&container_hash(container));
        if !self.unrecorded.remove(&key) {
            return false;
        }
        let p = Arc::new(Pending::new(
            vec![super::shader("compute", container)],
            None,
        ));
        debug_assert_eq!(p.key, key);
        self.jobs.push(p);
        true
    }

    /// Keeps the first `n` pipelines (compute first).
    pub fn limit(&mut self, n: usize) {
        self.order();
        self.jobs.truncate(n);
    }

    /// Drops the graphics pipelines.
    pub fn compute_only(&mut self) {
        self.jobs.retain(|p| p.graphics.is_none());
    }

    /// Compute first (most of the slowest compiles), then mesh, then the
    /// rest; by key within each, so two runs go in the same order.
    fn order(&mut self) {
        self.jobs.sort_by_cached_key(|p| {
            let kind = match &p.graphics {
                None => 0,
                Some(_) if p.shaders.iter().any(|s| s.stage == "mesh") => 1,
                Some(_) => 2,
            };
            (kind, p.key.clone())
        });
    }
}

/// Reads the early list and the records of the pipeline folder set with
/// `use_pipeline_cache`.
pub fn plan() -> std::io::Result<Plan> {
    let dir = super::library::dir()
        .ok_or_else(|| std::io::Error::other("no pipeline folder set (use_pipeline_cache)"))?
        .to_path_buf();
    let early = super::library::early_keys();
    let mut plan = Plan {
        listed: early.len(),
        jobs: Vec::new(),
        unrecorded: HashSet::new(),
        broken: Vec::new(),
    };
    let lines: BTreeMap<String, String> = records()
        .as_ref()
        .map(|r| r.lines.clone())
        .unwrap_or_default();
    let mut containers: HashMap<String, Option<Vec<u8>>> = HashMap::new();
    for key in early {
        let Some(line) = lines.get(&key) else {
            plan.unrecorded.insert(key);
            continue;
        };
        match from_line(&dir, line, &mut containers) {
            Some(p) if p.key == key => plan.jobs.push(Arc::new(p)),
            _ => plan.broken.push(key),
        }
    }
    Ok(plan)
}

/// The pipeline a record line describes, its containers read from `dir`.
fn from_line(
    dir: &Path,
    line: &str,
    containers: &mut HashMap<String, Option<Vec<u8>>>,
) -> Option<Pending> {
    let mut fields = line.split('\t');
    let (_key, stages, state) = (fields.next()?, fields.next()?, fields.next()?);
    let mut shaders = Vec::new();
    for part in stages.split(',') {
        let (name, hash) = part.split_once(':')?;
        let bytes = containers
            .entry(hash.to_owned())
            .or_insert_with(|| {
                std::fs::read(dir.join(CONTAINERS).join(format!("{hash}.cdxil")))
                    .ok()
                    .filter(|b| container_hash(b) == hash)
            })
            .as_deref()?;
        shaders.push(super::shader(stage(name)?, bytes));
    }
    let graphics = match state {
        "-" => None,
        hex => {
            let words: Option<Vec<u32>> = (0..hex.len())
                .step_by(8)
                .map(|i| u32::from_str_radix(hex.get(i..i + 8)?, 16).ok())
                .collect();
            Some(Box::new(GraphicsState::decode(&words?)?))
        }
    };
    Some(Pending::new(shaders, graphics))
}

/// Progress, for the caller to show.
#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    /// Compiled by the driver, loaded from the library, and not made (a
    /// shader that does not translate, a pipeline the host refused).
    pub made: usize,
    pub loaded: usize,
    pub failed: usize,
    /// Known to be in the library by its index, and so not loaded
    /// (`library_skip_known`).
    pub known: usize,
    pub elapsed: Duration,
}

/// One pipeline's outcome.
#[derive(Clone, Debug)]
pub struct Made {
    /// Its shaders as the logs name them (`[compute 077869cd9b1456ee]`).
    pub name: String,
    pub compute: bool,
    /// Compiled, loaded from the library, or not made.
    pub outcome: Outcome,
    /// Translation (from the shader cache when there) and creation.
    pub time: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Compiled,
    Loaded,
    Failed,
    /// In no library, and not compiled (`victory library split`).
    Missing,
    /// Known to be in the library (its index), and not loaded.
    Known,
}

/// Makes every pipeline of `plan` on `jobs` threads, saving the library
/// every `save_every` and at the end. `progress` is called about every two
/// seconds from the calling thread.
pub fn run(
    plan: Plan,
    jobs: usize,
    save_every: Duration,
    progress: &dyn Fn(Progress),
) -> Vec<Made> {
    let mut plan = plan;
    plan.order();
    let total = plan.jobs.len();
    let next = AtomicUsize::new(0);
    let counts = [const { AtomicUsize::new(0) }; 5];
    let made = Mutex::new(Vec::with_capacity(total));
    let started = Instant::now();
    let snapshot = || Progress {
        done: counts[0].load(Ordering::Relaxed),
        total,
        made: counts[1].load(Ordering::Relaxed),
        loaded: counts[2].load(Ordering::Relaxed),
        failed: counts[3].load(Ordering::Relaxed),
        known: counts[4].load(Ordering::Relaxed),
        elapsed: started.elapsed(),
    };
    // Workers still running: a worker that panicked ends the wait too
    // (the scope then reports its panic).
    let alive = AtomicUsize::new(0);
    struct Alive<'a>(&'a AtomicUsize);
    impl Drop for Alive<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    std::thread::scope(|s| {
        for i in 0..jobs.clamp(1, total.max(1)) {
            let (next, counts, made, plan, alive) = (&next, &counts, &made, &plan, &alive);
            alive.fetch_add(1, Ordering::Relaxed);
            let work = move || {
                let _alive = Alive(alive);
                // At normal priority (11-30): the run queue waits on the
                // warm-up, which is CPU-bound on every core, and other
                // agents' work at normal priority took the cores from it.
                // `VICTORY_WARM_LOW_PRIORITY=1`: below normal, as before.
                if std::env::var_os("VICTORY_WARM_LOW_PRIORITY").is_some_and(|v| v == "1") {
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                }
                while let Some(p) = plan.jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let began = Instant::now();
                    super::library::take_outcome();
                    let host = HostPipeline::new(&p.shaders, p.graphics.as_deref());
                    let outcome = match (host, super::library::take_outcome()) {
                        (None, super::library::MISSING_HERE) => Outcome::Missing,
                        (None, super::library::KNOWN_HERE) => Outcome::Known,
                        (None, _) => Outcome::Failed,
                        (Some(_), super::library::LOADED_HERE) => Outcome::Loaded,
                        (Some(_), _) => Outcome::Compiled,
                    };
                    counts[match outcome {
                        Outcome::Compiled => 1,
                        Outcome::Loaded => 2,
                        Outcome::Failed | Outcome::Missing => 3,
                        Outcome::Known => 4,
                    }]
                    .fetch_add(1, Ordering::Relaxed);
                    made.lock().unwrap_or_else(|e| e.into_inner()).push(Made {
                        name: format!("{:?}", p.shaders),
                        compute: p.graphics.is_none(),
                        outcome,
                        time: began.elapsed(),
                    });
                    counts[0].fetch_add(1, Ordering::Relaxed);
                }
            };
            std::thread::Builder::new()
                .name(format!("victory-warm-{i}"))
                .spawn_scoped(s, work)
                .expect("a warm-up thread");
        }
        let (mut saved, mut shown) = (Instant::now(), Instant::now());
        while counts[0].load(Ordering::Relaxed) < total && alive.load(Ordering::Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            if shown.elapsed() >= Duration::from_secs(2) {
                progress(snapshot());
                shown = Instant::now();
            }
            if saved.elapsed() >= save_every {
                super::library::save(true);
                saved = Instant::now();
            }
        }
    });
    super::library::save(true);
    progress(snapshot());
    made.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// The pipeline folder set with `use_pipeline_cache`, if any.
pub fn folder() -> Option<PathBuf> {
    super::library::dir().map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A compute pipeline's early key is known from its container alone.
    #[test]
    fn compute_keys_are_the_runtime_keys() {
        let container = b"a compute container".as_slice();
        let p = Pending::new(vec![super::super::shader("compute", container)], None);
        assert_eq!(compute_key(&container_hash(container)), p.key);
    }

    /// A record line gives back the pipeline it was written for, with the
    /// same key (so the same library name once translated), and a record
    /// whose container is missing or changed gives none.
    #[test]
    fn records_give_back_their_pipelines() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(CONTAINERS)).unwrap();
        let (vs, ps) = (
            b"vertex container".as_slice(),
            b"pixel container".as_slice(),
        );
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.topology = windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shaders = vec![
            super::super::shader("vertex", vs),
            super::super::shader("pixel", ps),
        ];
        let graphics = Pending::new(shaders.clone(), Some(Box::new(g)));
        let compute = Pending::new(vec![super::super::shader("compute", b"cs")], None);
        for (bytes, s) in [(vs, &shaders[0]), (ps, &shaders[1])] {
            std::fs::write(
                dir.path()
                    .join(CONTAINERS)
                    .join(format!("{}.cdxil", s.hash)),
                bytes,
            )
            .unwrap();
        }
        std::fs::write(
            dir.path()
                .join(CONTAINERS)
                .join(format!("{}.cdxil", container_hash(b"cs"))),
            b"cs",
        )
        .unwrap();

        let mut cache = HashMap::new();
        for p in [&graphics, &compute] {
            let back = from_line(dir.path(), &line(p), &mut cache).expect("read back");
            assert_eq!(back.key, p.key);
            assert_eq!(format!("{:?}", back.shaders), format!("{:?}", p.shaders));
            assert_eq!(
                back.graphics.as_ref().map(|g| g.describe()),
                p.graphics.as_ref().map(|g| g.describe())
            );
        }
        assert!(line(&compute).ends_with("\t-"));

        // A container that is gone or differs: no pipeline.
        std::fs::write(
            dir.path()
                .join(CONTAINERS)
                .join(format!("{}.cdxil", shaders[1].hash)),
            b"other",
        )
        .unwrap();
        assert!(from_line(dir.path(), &line(&graphics), &mut HashMap::new()).is_none());
        std::fs::remove_file(
            dir.path()
                .join(CONTAINERS)
                .join(format!("{}.cdxil", shaders[0].hash)),
        )
        .unwrap();
        assert!(from_line(dir.path(), &line(&graphics), &mut HashMap::new()).is_none());
        // A damaged state: none either.
        let mut damaged = line(&graphics);
        damaged.truncate(damaged.len() - 8);
        assert!(from_line(dir.path(), &damaged, &mut cache).is_none());
    }
}
