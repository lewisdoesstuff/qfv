//! vk pipelines compiled ahead of a run (`victory warm --vk`), with the title
//! not running: the vk side of [`super::warm`].
//!
//! Main 12-03 (runs 1236-1239): a cold vk cache crashes the title. At the
//! world load the title asks for a few hundred pipelines at once; the big
//! compute ones take 2-3.5 s each in the driver, title threads wait on them,
//! and the title's own watchdog fires at 10 s without a frame. Dropping a
//! list whose pipeline is late (a shorter wait) drops its fence writes too,
//! and the title then waits on a value that never comes (run 1239). Any
//! change to the root layout or the converter's options makes every
//! pipeline new again.
//!
//! So a vk run records each pipeline it asks the compile pool for the first
//! time ([`note_compute`], [`note_graphics`]): its stages (by the hash the
//! logs name them with), and for graphics the title's state
//! ([`PsoState::encode`]) and the formats bound at the draw
//! ([`crate::vkpipe::Bound`]), one line each in `vk/vk-warm.txt` beside the
//! pipeline library, the containers in the library's `containers/` (shared
//! with the D3D12 records, same names). The lines are written by a thread
//! of their own, never on the title's.
//!
//! [`run`] reads them back and asks the backend's compile pool for every
//! one through the run's own code (`vkpipe::make`, `vkpipe::graphics`: the
//! same translation, root layouts and keys), waits until the pool is idle
//! (the optimised pipelines too) and saves the driver's blob, which the next
//! run loads.
//!
//! The PSO book (full precompile, 12-13): a run also records every graphics
//! PSO the title creates, drawn or not ([`note_created`]: `p` lines in
//! `vk/vk-created.txt`, [`vk_list::CREATED_FILE`]; the title creates ~50-84k
//! at boot and draws with a few thousand). `victory warm --all-graphics`
//! reads them back and primes each PSO's format-free shader libraries
//! (`vkpipe::prime_declared`), so a pipeline first drawn in play links from
//! cached libraries instead of compiling them (~1 s each, run 18:48's 296).
//! A `g` record's libraries are primed too (`VICTORY_VK_WARM_PRIME=0`: not).
//! The book's lines are made, deduplicated (by a digest) and written on the
//! recorder's thread: the title's thread only sends the state.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_decode::pso::PsoState;

use victory_vk::shader::pipeline::{PrimeReport, Primed, Ticket};

use super::Shader;

use super::vk_list::{self, CONTAINERS, CREATED_FILE, RECORD_FILE};

/// What a note asks the writer to write.
#[allow(clippy::large_enum_variant)]
enum Body {
    /// A line of the record (`vk-warm.txt`), deduplicated by the sender.
    Line(String),
    /// A PSO the title created: its `p` line for the book, made and
    /// deduplicated on the writer's thread.
    Created(PsoState),
}

/// A record to write and the containers it names.
struct Note {
    body: Body,
    shaders: Vec<Arc<Shader>>,
}

/// Lines already on disk or sent to the writer.
struct Recorder {
    seen: HashSet<String>,
    tx: Sender<Note>,
}

static RECORDER: OnceLock<Option<Mutex<Recorder>>> = OnceLock::new();

/// Whether runs record (on unless `VICTORY_VK_WARM_RECORD=0`), and the
/// folders: the library's.
fn dirs() -> Option<(PathBuf, PathBuf)> {
    if std::env::var("VICTORY_VK_WARM_RECORD").is_ok_and(|v| v == "0") {
        return None;
    }
    let dir = super::cache_dir::dir()?;
    Some((dir.join("vk"), dir.join(CONTAINERS)))
}

/// A book line's digest: what the writer keeps of each line (the book is
/// tens of MB of text; 16 bytes a line in memory).
fn digest(line: &str) -> u128 {
    let h = blake3::hash(line.as_bytes());
    let mut b = [0u8; 16];
    b.copy_from_slice(&h.as_bytes()[..16]);
    u128::from_le_bytes(b)
}

/// The digests of the book's lines on disk.
fn book_digests(file: &Path) -> HashSet<u128> {
    use std::io::BufRead as _;
    let Ok(f) = std::fs::File::open(file) else {
        return HashSet::new();
    };
    std::io::BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .map(|l| digest(l.trim_end()))
        .collect()
}

/// Appends `line` to `path`, opening it once (`file`); one write a line.
fn append(file: &mut Option<std::fs::File>, path: &Path, line: &str) -> std::io::Result<()> {
    if file.is_none() {
        *file = Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?,
        );
    }
    let mut text = String::with_capacity(line.len() + 1);
    text.push_str(line);
    text.push('\n');
    file.as_mut()
        .map_or(Ok(()), |f| f.write_all(text.as_bytes()))
}

fn recorder() -> Option<&'static Mutex<Recorder>> {
    RECORDER
        .get_or_init(|| {
            let (vk_dir, containers) = dirs()?;
            let file = vk_dir.join(RECORD_FILE);
            let book = vk_dir.join(CREATED_FILE);
            let seen: HashSet<String> = std::fs::read_to_string(&file)
                .unwrap_or_default()
                .lines()
                .map(str::to_owned)
                .collect();
            let (tx, rx) = channel::<Note>();
            let spawned = std::thread::Builder::new()
                .name("vk-warm-record".into())
                .spawn(move || {
                    let _ = std::fs::create_dir_all(&vk_dir);
                    let _ = std::fs::create_dir_all(&containers);
                    let (mut written, mut booked) = (0u64, 0u64);
                    // Containers known to be on disk.
                    let mut saved: HashSet<String> = HashSet::new();
                    // The book's line digests, read at the first created PSO.
                    let mut in_book: Option<HashSet<u128>> = None;
                    let (mut record_out, mut book_out) = (None, None);
                    while let Ok(note) = rx.recv() {
                        let (line, created) = match note.body {
                            Body::Line(line) => (line, false),
                            Body::Created(state) => {
                                let line = format!(
                                    "p\t{}\t{}",
                                    stages(&note.shaders),
                                    hex(&state.encode())
                                );
                                if !in_book
                                    .get_or_insert_with(|| book_digests(&book))
                                    .insert(digest(&line))
                                {
                                    continue;
                                }
                                (line, true)
                            }
                        };
                        // The containers first: a line never names one not there.
                        for s in &note.shaders {
                            if saved.contains(&s.hash) {
                                continue;
                            }
                            let path = containers.join(format!("{}.cdxil", s.hash));
                            if path.exists()
                                || super::cache_dir::write_atomically(&path, &s.container).is_ok()
                            {
                                saved.insert(s.hash.clone());
                            }
                        }
                        let ok = if created {
                            append(&mut book_out, &book, &line)
                        } else {
                            append(&mut record_out, &file, &line)
                        };
                        if ok.is_err() {
                            continue;
                        }
                        let n = if created { &mut booked } else { &mut written };
                        *n += 1;
                        if n.is_power_of_two() && *n >= 64 {
                            if created {
                                tracing::info!(
                                    created = booked,
                                    "vk: PSOs booked for victory warm --all-graphics"
                                );
                            } else {
                                tracing::info!(
                                    written,
                                    "vk: pipelines recorded for victory warm --vk"
                                );
                            }
                        }
                    }
                });
            if spawned.is_err() {
                return None;
            }
            Some(Mutex::new(Recorder { seen, tx }))
        })
        .as_ref()
}

fn send(line: String, shaders: &[Arc<Shader>]) {
    let Some(r) = recorder() else { return };
    let mut r = r.lock().unwrap_or_else(|e| e.into_inner());
    if r.seen.insert(line.clone()) {
        let _ = r.tx.send(Note {
            body: Body::Line(line),
            shaders: shaders.to_vec(),
        });
    }
}

/// A graphics PSO the title created (`vkpipe::make`), for the PSO book.
/// The caller's cost is a clone of the state and a send: the line is made
/// and deduplicated on the writer's thread.
pub(crate) fn note_created(shaders: &[Arc<Shader>], state: &PsoState) {
    let Some(r) = recorder() else { return };
    let r = r.lock().unwrap_or_else(|e| e.into_inner());
    let _ = r.tx.send(Note {
        body: Body::Created(state.clone()),
        shaders: shaders.to_vec(),
    });
}

fn stages(shaders: &[Arc<Shader>]) -> String {
    shaders
        .iter()
        .map(|s| format!("{}:{}", s.stage, s.hash))
        .collect::<Vec<_>>()
        .join(",")
}

fn hex(words: &[u32]) -> String {
    words.iter().map(|w| format!("{w:08x}")).collect()
}

/// A compute pipeline asked of the pool at create.
pub(crate) fn note_compute(shaders: &[Arc<Shader>]) {
    send(format!("c\t{}", stages(shaders)), shaders);
}

/// A graphics pipeline asked of the pool at a draw, with the formats bound.
pub(crate) fn note_graphics(
    shaders: &[Arc<Shader>],
    state: &PsoState,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) {
    let colors: Vec<String> = colors.iter().map(|c| c.to_string()).collect();
    send(
        format!(
            "g\t{}\t{}\t{}\t{depth}\t{samples}\t{}",
            stages(shaders),
            hex(&state.encode()),
            colors.join(","),
            u8::from(ia_rects)
        ),
        shaders,
    );
}

/// One record read back, with its containers.
enum Record {
    Compute(Vec<Arc<Shader>>),
    Graphics {
        shaders: Vec<Arc<Shader>>,
        state: PsoState,
        colors: Vec<u32>,
        depth: u32,
        samples: u32,
        ia_rects: bool,
    },
    /// A PSO-book record: its shader libraries are primed.
    Created {
        shaders: Vec<Arc<Shader>>,
        state: PsoState,
    },
}

fn read_shaders(
    dir: &Path,
    stages: &[(&'static str, &str)],
    containers: &mut HashMap<String, Option<Vec<u8>>>,
) -> Option<Vec<Arc<Shader>>> {
    let mut out = Vec::new();
    for &(stage, hash) in stages {
        let bytes = containers
            .entry(hash.to_owned())
            .or_insert_with(|| {
                std::fs::read(dir.join(format!("{hash}.cdxil")))
                    .ok()
                    .filter(|b| super::cache_dir::container_hash(b) == hash)
            })
            .as_deref()?;
        out.push(super::shader(stage, bytes));
    }
    Some(out)
}

fn parse(
    dir: &Path,
    line: &str,
    containers: &mut HashMap<String, Option<Vec<u8>>>,
) -> Option<Record> {
    match vk_list::parse(line)? {
        vk_list::Line::Compute(stages) => {
            Some(Record::Compute(read_shaders(dir, &stages, containers)?))
        }
        vk_list::Line::Graphics {
            stages,
            state,
            colors,
            depth,
            samples,
            ia_rects,
        } => Some(Record::Graphics {
            shaders: read_shaders(dir, &stages, containers)?,
            state,
            colors,
            depth,
            samples,
            ia_rects,
        }),
        vk_list::Line::Created { stages, state } => Some(Record::Created {
            shaders: read_shaders(dir, &stages, containers)?,
            state,
        }),
    }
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

/// Whether a warm primes the shader libraries of its `g` records too (on
/// unless `VICTORY_VK_WARM_PRIME=0`; `p` records always are).
fn prime_lists() -> bool {
    std::env::var("VICTORY_VK_WARM_PRIME").map_or(true, |v| v.trim() != "0")
}

/// Shader libraries primed by a warm ([`Report`]).
#[derive(Default)]
struct PrimeCounts {
    made: std::sync::atomic::AtomicUsize,
    hits: std::sync::atomic::AtomicUsize,
    seen: std::sync::atomic::AtomicUsize,
    failed: std::sync::atomic::AtomicUsize,
}

impl PrimeCounts {
    fn add(&self, r: &Result<PrimeReport, String>) {
        use std::sync::atomic::Ordering::Relaxed;
        let Ok(r) = r else { return };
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
    pub blob_bytes: usize,
    pub elapsed: Duration,
    /// Stopped on request before every pipeline was made (what was made is
    /// in the blob).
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

/// What a caller can ask of [`run`] and hear from it.
pub struct Control<'a> {
    /// Polled about every 200 ms; `true` asks the warm to stop where it is:
    /// no more pipelines are asked for, those queued are dropped, those
    /// being compiled finish, and the blob is saved.
    pub stop: &'a dyn Fn() -> bool,
    /// The first `core` records of the list (its order is the priority) are
    /// the ones worth playing on; 0: none named.
    pub core: usize,
    /// About every two seconds, and once more when the core is made.
    pub made: &'a dyn Fn(Made),
}

impl Control<'_> {
    /// No stop, no core: [`run`] as it was.
    pub fn none() -> Control<'static> {
        Control {
            stop: &|| false,
            core: 0,
            made: &|_| {},
        }
    }
}

fn is_cancelled(e: &impl std::fmt::Display) -> bool {
    e.to_string() == "cancelled"
}

/// Whether the pool has made (or failed to make) `t`'s pipeline; a ticket
/// dropped by a stop is not made.
fn is_made(b: &victory_vk::backend::Backend, t: Ticket) -> bool {
    match b.compile.get(t) {
        None => false,
        Some(Err(e)) => !is_cancelled(&e),
        Some(Ok(_)) => true,
    }
}

/// Watches a running warm: how many of the list's records are made, and
/// whether it is asked to stop.
struct Monitor<'a> {
    b: &'a victory_vk::backend::Backend,
    ctl: &'a Control<'a>,
    resolved: &'a [std::sync::atomic::AtomicBool],
    tickets: &'a Mutex<Vec<(usize, Ticket)>>,
    core: usize,
    last_check: Instant,
    last_said: Instant,
    core_said: bool,
}

impl Monitor<'_> {
    fn made(&self) -> Made {
        use std::sync::atomic::Ordering::Relaxed;
        let total = self.resolved.len();
        let mut made = 0;
        let mut core_made = 0;
        for (i, r) in self.resolved.iter().enumerate() {
            if r.load(Relaxed) {
                made += 1;
                core_made += usize::from(i < self.core);
            }
        }
        let tickets = self
            .tickets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (i, t) in tickets {
            if is_made(self.b, t) {
                made += 1;
                core_made += usize::from(i < self.core);
            }
        }
        Made {
            made,
            total,
            core_made,
            core: self.core,
            core_ready: self.core > 0 && core_made >= self.core,
            saved_blob: None,
        }
    }

    /// Called as often as the caller likes: reports every second or so, and
    /// saves the blob when the core is first made. `true`: stop asked.
    fn poll(&mut self) -> bool {
        if (self.ctl.stop)() {
            return true;
        }
        if self.last_check.elapsed() < Duration::from_secs(1) {
            return false;
        }
        self.last_check = Instant::now();
        let mut m = self.made();
        let first_core = m.core_ready && !self.core_said;
        if first_core {
            self.core_said = true;
            m.saved_blob = self.b.compile.save_blob().ok();
        }
        if first_core || self.last_said.elapsed() >= Duration::from_secs(2) {
            self.last_said = Instant::now();
            (self.ctl.made)(m);
        }
        false
    }
}

/// Asks the vk backend's compile pool for every pipeline of `text` (a list,
/// [`vk_list`]: the runs' record or a preset), waits for all of it, and
/// saves the driver's blob. The containers come from the library's
/// `containers/` folder (the caller fills in any the list names that it
/// lacks). Pipelines are asked for in list order and the pool makes them
/// in that order, so a list's first records are made first. `progress` is
/// called about every two seconds with (asked, total, pool busy); `ctl`
/// can stop the warm early and hears of the core records ([`Control`]).
/// Needs `VICTORY_BACKEND=vk` and the library folder set.
pub fn run(
    text: &str,
    progress: &dyn Fn(usize, usize, usize),
    ctl: &Control,
) -> std::io::Result<Report> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    let started = Instant::now();
    let dir = super::cache_dir::dir()
        .ok_or_else(|| std::io::Error::other("no pipeline folder set (use_pipeline_cache)"))?
        .to_path_buf();
    let b = crate::backend::vk().ok_or_else(|| {
        std::io::Error::other("no vk backend (VICTORY_BACKEND=vk, and a card that makes it)")
    })?;
    let containers_dir = dir.join(CONTAINERS);
    let mut containers = HashMap::new();
    let mut rep = Report::default();
    let lines: Vec<&str> = vk_list::records(text).collect();
    rep.records = lines.len();
    // `resolved[i]`: record i is done without a ticket (broken or refused).
    let resolved: Vec<AtomicBool> = lines.iter().map(|_| AtomicBool::new(false)).collect();
    // Parse all records up front and group graphics records by PSO key so
    // multiple bound-format variants share one `vkpipe::make` translation,
    // then translate & submit across multiple worker threads in parallel.
    // Each record keeps its place in the list.
    #[allow(clippy::large_enum_variant)]
    enum Work {
        Compute(usize, Vec<Arc<Shader>>),
        Graphics {
            shaders: Vec<Arc<Shader>>,
            state: PsoState,
            variants: Vec<(usize, Vec<u32>, u32, u32, bool)>,
            /// PSO-book records of this PSO: primed.
            created: Vec<usize>,
        },
    }
    let mut work: Vec<Work> = Vec::new();
    let mut gfx_idx: HashMap<String, usize> = HashMap::new();
    for (at, line) in lines.iter().enumerate() {
        let Some(rec) = parse(&containers_dir, line, &mut containers) else {
            rep.broken += 1;
            resolved[at].store(true, Relaxed);
            continue;
        };
        let (shaders, state, variant) = match rec {
            Record::Compute(shaders) => {
                work.push(Work::Compute(at, shaders));
                continue;
            }
            Record::Graphics {
                shaders,
                state,
                colors,
                depth,
                samples,
                ia_rects,
            } => (shaders, state, Some((at, colors, depth, samples, ia_rects))),
            Record::Created { shaders, state } => (shaders, state, None),
        };
        let key = pso_of(line).to_owned();
        let idx = *gfx_idx.entry(key).or_insert_with(|| {
            work.push(Work::Graphics {
                shaders,
                state,
                variants: Vec::new(),
                created: Vec::new(),
            });
            work.len() - 1
        });
        if let Work::Graphics {
            variants, created, ..
        } = &mut work[idx]
        {
            match variant {
                Some(v) => variants.push(v),
                None => created.push(at),
            }
        }
    }
    drop(containers);
    drop(gfx_idx);

    // `VICTORY_VK_COMPILE_THREADS` (`victory warm --jobs` sets it), else one
    // a logical processor, 4 to 24 (`victory_mem::cpu`); never more than the
    // work.
    let threads =
        crate::cores::threads(victory_mem::cpu::Pool::WarmCompile).clamp(1, work.len().max(1));

    let next_idx = AtomicUsize::new(0);
    let done_records = AtomicUsize::new(0);
    let compute_n = AtomicUsize::new(0);
    let graphics_n = AtomicUsize::new(0);
    let created_n = AtomicUsize::new(0);
    let primes = PrimeCounts::default();
    let prime_g = prime_lists();
    let refused_n = AtomicUsize::new(0);
    let workers_left = AtomicUsize::new(threads);
    let stopping = AtomicBool::new(false);
    // (record, ticket) of every pipeline asked for, as it is asked for.
    let tickets_m: Mutex<Vec<(usize, Ticket)>> = Mutex::new(Vec::new());
    let mut shown = Instant::now();
    let mut mon = Monitor {
        b,
        ctl,
        resolved: &resolved,
        tickets: &tickets_m,
        core: ctl.core.min(lines.len()),
        last_check: Instant::now(),
        last_said: Instant::now(),
        core_said: false,
    };
    let mut stop = false;
    (ctl.made)(mon.made());

    std::thread::scope(|s| {
        for _ in 0..threads {
            let work = &work;
            let next_idx = &next_idx;
            let done_records = &done_records;
            let compute_n = &compute_n;
            let graphics_n = &graphics_n;
            let created_n = &created_n;
            let primes = &primes;
            let refused_n = &refused_n;
            let workers_left = &workers_left;
            let tickets_m = &tickets_m;
            let resolved = &resolved;
            let stopping = &stopping;
            s.spawn(move || {
                struct DoneGuard<'a>(&'a AtomicUsize);
                impl Drop for DoneGuard<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, std::sync::atomic::Ordering::Release);
                    }
                }
                let _done_guard = DoneGuard(workers_left);
                let push = |at: usize, t| {
                    tickets_m
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((at, t));
                };
                loop {
                    if stopping.load(Relaxed) {
                        break;
                    }
                    let i = next_idx.fetch_add(1, Relaxed);
                    let Some(item) = work.get(i) else {
                        break;
                    };
                    match item {
                        Work::Compute(at, shaders) => {
                            match crate::vkpipe::make(shaders, None) {
                                Some(pso) => match pso.compute_ticket() {
                                    Some(t) => {
                                        push(*at, t);
                                        compute_n.fetch_add(1, Relaxed);
                                    }
                                    None => {
                                        resolved[*at].store(true, Relaxed);
                                        refused_n.fetch_add(1, Relaxed);
                                    }
                                },
                                None => {
                                    resolved[*at].store(true, Relaxed);
                                    refused_n.fetch_add(1, Relaxed);
                                }
                            }
                            done_records.fetch_add(1, Relaxed);
                        }
                        Work::Graphics {
                            shaders,
                            state,
                            variants,
                            created,
                        } => {
                            match crate::vkpipe::make(shaders, Some(state.clone())) {
                                Some(pso) => {
                                    let pso = Arc::new(pso);
                                    for (at, colors, depth, samples, ia_rects) in variants {
                                        match crate::vkpipe::graphics(
                                            &pso, colors, *depth, *samples, *ia_rects,
                                        ) {
                                            Ok(t) => {
                                                push(*at, t);
                                                graphics_n.fetch_add(1, Relaxed);
                                                // The pool makes the monolithic one
                                                // meanwhile; its libraries here.
                                                if prime_g {
                                                    primes.add(&crate::vkpipe::prime(
                                                        &pso, colors, *depth, *samples, *ia_rects,
                                                    ));
                                                }
                                            }
                                            Err(_) => {
                                                resolved[*at].store(true, Relaxed);
                                                refused_n.fetch_add(1, Relaxed);
                                            }
                                        }
                                    }
                                    for &at in created {
                                        let r = crate::vkpipe::prime_declared(&pso);
                                        if r.is_ok() {
                                            created_n.fetch_add(1, Relaxed);
                                        } else {
                                            refused_n.fetch_add(1, Relaxed);
                                        }
                                        primes.add(&r);
                                        resolved[at].store(true, Relaxed);
                                    }
                                }
                                None => {
                                    for (at, ..) in variants {
                                        resolved[*at].store(true, Relaxed);
                                    }
                                    for &at in created {
                                        resolved[at].store(true, Relaxed);
                                    }
                                    refused_n.fetch_add(variants.len() + created.len(), Relaxed);
                                }
                            }
                            done_records.fetch_add(variants.len() + created.len(), Relaxed);
                        }
                    }
                }
            });
        }
        while workers_left.load(std::sync::atomic::Ordering::Acquire) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            if !stop && mon.poll() {
                stop = true;
                stopping.store(true, Relaxed);
            }
            if shown.elapsed() >= Duration::from_secs(2) {
                progress(done_records.load(Relaxed), lines.len(), b.compile.busy());
                shown = Instant::now();
            }
        }
    });

    rep.compute = compute_n.into_inner();
    rep.graphics = graphics_n.into_inner();
    rep.created = created_n.into_inner();
    rep.primed = primes.made.into_inner();
    rep.prime_hits = primes.hits.into_inner();
    rep.prime_seen = primes.seen.into_inner();
    rep.prime_failed = primes.failed.into_inner();
    rep.refused = refused_n.into_inner();
    let mut tickets = tickets_m.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // The pool makes them in the order they were asked for, which is not
    // the list's (threads race): wait in list order, so what is made first
    // is what the list put first.
    tickets.sort_by_key(|&(at, _)| at);
    let total = tickets.len();
    if !stop {
        for (i, &(_, t)) in tickets.iter().enumerate() {
            // Not `wait`: it would not hear a stop or the core being made.
            while b.compile.get(t).is_none() {
                if mon.poll() {
                    stop = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if stop {
                break;
            }
            if shown.elapsed() >= Duration::from_secs(2) {
                progress(i, total, b.compile.busy());
                shown = Instant::now();
            }
        }
    }
    if stop {
        // Nothing more is started; what is being compiled finishes.
        b.compile.cancel_queued();
    }
    // The optimised pipelines (queued behind the fast ones) too.
    while b.compile.busy() > 0 {
        std::thread::sleep(Duration::from_millis(200));
        if !stop && mon.poll() {
            stop = true;
        }
        if stop {
            // A compile that finishes may queue its optimising link: not
            // wanted any more.
            b.compile.cancel_queued();
        }
        if shown.elapsed() >= Duration::from_secs(2) {
            progress(total, total, b.compile.busy());
            shown = Instant::now();
        }
    }
    rep.failed = tickets
        .iter()
        .filter(|&&(_, t)| matches!(b.compile.get(t), Some(Err(e)) if !is_cancelled(&e)))
        .count();
    rep.stopped = stop;
    let end = mon.made();
    rep.made = end.made;
    // Whatever was made, however the warm ended, is saved.
    (ctl.made)(Made {
        saved_blob: None,
        ..end
    });
    rep.blob_bytes = b
        .compile
        .save_blob()
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    rep.elapsed = started.elapsed();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A graphics record's state and formats read back as written.
    #[test]
    fn graphics_records_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let (vs, ps) = (b"vertex".as_slice(), b"pixel".as_slice());
        let shaders = vec![
            super::super::shader("vertex", vs),
            super::super::shader("pixel", ps),
        ];
        for (bytes, s) in [(vs, &shaders[0]), (ps, &shaders[1])] {
            std::fs::write(dir.path().join(format!("{}.cdxil", s.hash)), bytes).unwrap();
        }
        let state = PsoState::default();
        let line = format!(
            "g\t{}\t{}\t{}\t{}\t{}\t{}",
            stages(&shaders),
            hex(&state.encode()),
            "28,0,10",
            45,
            1,
            1
        );
        match parse(dir.path(), &line, &mut HashMap::new()) {
            Some(Record::Graphics {
                shaders: s,
                state: st,
                colors,
                depth,
                samples,
                ia_rects,
            }) => {
                assert_eq!(format!("{s:?}"), format!("{shaders:?}"));
                assert_eq!(st, state);
                assert_eq!(colors, vec![28, 0, 10]);
                assert_eq!((depth, samples, ia_rects), (45, 1, true));
            }
            _ => panic!("no graphics record"),
        }
        assert!(
            parse(
                dir.path(),
                "c\tcompute:0000000000000000",
                &mut HashMap::new()
            )
            .is_none()
        );
        // The PSO book's record of the same PSO, which groups with it.
        let created = format!("p\t{}\t{}", stages(&shaders), hex(&state.encode()));
        match parse(dir.path(), &created, &mut HashMap::new()) {
            Some(Record::Created {
                shaders: s,
                state: st,
            }) => {
                assert_eq!(format!("{s:?}"), format!("{shaders:?}"));
                assert_eq!(st, state);
            }
            _ => panic!("no book record"),
        }
        assert_eq!(pso_of(&line), pso_of(&created));
        assert_eq!(
            pso_of(&created),
            format!("{}\t{}", stages(&shaders), hex(&state.encode()))
        );
    }

    #[test]
    fn book_lines_are_kept_as_digests() {
        let dir = tempfile::tempdir().unwrap();
        let book = dir.path().join(CREATED_FILE);
        assert!(book_digests(&book).is_empty());
        let mut out = None;
        append(&mut out, &book, "p\ta\tb").unwrap();
        append(&mut out, &book, "p\tc\td").unwrap();
        drop(out);
        assert_eq!(
            std::fs::read_to_string(&book).unwrap(),
            "p\ta\tb\np\tc\td\n"
        );
        let d = book_digests(&book);
        assert_eq!(d.len(), 2);
        assert!(d.contains(&digest("p\ta\tb")));
        assert!(!d.contains(&digest("p\ta\tc")));
    }
}
