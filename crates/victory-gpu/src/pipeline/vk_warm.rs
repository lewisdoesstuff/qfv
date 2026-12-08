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

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_decode::pso::PsoState;

use super::Shader;

/// The record file, in the library's `vk` folder.
pub(crate) const RECORD_FILE: &str = "vk-warm.txt";
/// The containers' folder, in the library's folder (as `warm`'s).
const CONTAINERS: &str = "containers";

/// A record to write: its line and the containers it names.
struct Note {
    line: String,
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
    let dir = super::library::dir()?;
    Some((dir.join("vk"), dir.join(CONTAINERS)))
}

fn recorder() -> Option<&'static Mutex<Recorder>> {
    RECORDER
        .get_or_init(|| {
            let (vk_dir, containers) = dirs()?;
            let file = vk_dir.join(RECORD_FILE);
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
                    let mut written = 0u64;
                    while let Ok(note) = rx.recv() {
                        for s in &note.shaders {
                            let path = containers.join(format!("{}.cdxil", s.hash));
                            if !path.exists() {
                                let _ = super::library::write_atomically(&path, &s.container);
                            }
                        }
                        let ok = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&file)
                            .and_then(|mut f| writeln!(f, "{}", note.line));
                        if ok.is_ok() {
                            written += 1;
                            if written.is_power_of_two() && written >= 64 {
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
            line,
            shaders: shaders.to_vec(),
        });
    }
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

/// One record read back.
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
}

fn stage_name(name: &str) -> Option<&'static str> {
    [
        "compute",
        "vertex",
        "pixel",
        "geometry",
        "mesh",
        "hull",
        "domain",
        "amplification",
    ]
    .into_iter()
    .find(|s| *s == name)
}

fn read_shaders(
    dir: &Path,
    list: &str,
    containers: &mut HashMap<String, Option<Vec<u8>>>,
) -> Option<Vec<Arc<Shader>>> {
    let mut out = Vec::new();
    for part in list.split(',') {
        let (name, hash) = part.split_once(':')?;
        let bytes = containers
            .entry(hash.to_owned())
            .or_insert_with(|| {
                std::fs::read(dir.join(format!("{hash}.cdxil")))
                    .ok()
                    .filter(|b| super::warm::container_hash(b) == hash)
            })
            .as_deref()?;
        out.push(super::shader(stage_name(name)?, bytes));
    }
    Some(out)
}

fn parse(
    dir: &Path,
    line: &str,
    containers: &mut HashMap<String, Option<Vec<u8>>>,
) -> Option<Record> {
    let f: Vec<&str> = line.split('\t').collect();
    match f.as_slice() {
        ["c", list] => Some(Record::Compute(read_shaders(dir, list, containers)?)),
        ["g", list, state, colors, depth, samples, rects] => {
            let words: Option<Vec<u32>> = (0..state.len())
                .step_by(8)
                .map(|i| u32::from_str_radix(state.get(i..i + 8)?, 16).ok())
                .collect();
            let colors: Option<Vec<u32>> = if colors.is_empty() {
                Some(Vec::new())
            } else {
                colors.split(',').map(|c| c.parse().ok()).collect()
            };
            Some(Record::Graphics {
                shaders: read_shaders(dir, list, containers)?,
                state: PsoState::decode(&words?)?,
                colors: colors?,
                depth: depth.parse().ok()?,
                samples: samples.parse().ok()?,
                ia_rects: *rects == "1",
            })
        }
        _ => None,
    }
}

/// What [`run`] did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub records: usize,
    pub broken: usize,
    pub compute: usize,
    pub graphics: usize,
    pub refused: usize,
    pub failed: usize,
    pub blob_bytes: usize,
    pub elapsed: Duration,
}

/// Asks the vk backend's compile pool for every recorded pipeline, waits
/// for all of it, and saves the driver's blob. `progress` is called about
/// every two seconds with (asked, total, pool busy). Needs
/// `VICTORY_BACKEND=vk` and the library folder set.
pub fn run(progress: &dyn Fn(usize, usize, usize)) -> std::io::Result<Report> {
    let started = Instant::now();
    let dir = super::library::dir()
        .ok_or_else(|| std::io::Error::other("no pipeline folder set (use_pipeline_cache)"))?
        .to_path_buf();
    let text = std::fs::read_to_string(dir.join("vk").join(RECORD_FILE))?;
    let b = crate::backend::vk().ok_or_else(|| {
        std::io::Error::other("no vk backend (VICTORY_BACKEND=vk, and a card that makes it)")
    })?;
    let containers_dir = dir.join(CONTAINERS);
    let mut containers = HashMap::new();
    let mut rep = Report::default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    rep.records = lines.len();
    // Parse all records up front and group graphics records by PSO key so
    // multiple bound-format variants share one `vkpipe::make` translation,
    // then translate & submit across multiple worker threads in parallel.
    enum Work {
        Compute(Vec<Arc<Shader>>),
        Graphics {
            shaders: Vec<Arc<Shader>>,
            state: PsoState,
            variants: Vec<(Vec<u32>, u32, u32, bool)>,
        },
    }
    let mut work: Vec<Work> = Vec::new();
    let mut gfx_idx: HashMap<String, usize> = HashMap::new();
    for line in &lines {
        let Some(rec) = parse(&containers_dir, line, &mut containers) else {
            rep.broken += 1;
            continue;
        };
        match rec {
            Record::Compute(shaders) => work.push(Work::Compute(shaders)),
            Record::Graphics {
                shaders,
                state,
                colors,
                depth,
                samples,
                ia_rects,
            } => {
                let key = line.rsplitn(5, '\t').last().unwrap_or(line).to_owned();
                if let Some(&idx) = gfx_idx.get(&key) {
                    if let Work::Graphics { variants, .. } = &mut work[idx] {
                        variants.push((colors, depth, samples, ia_rects));
                    }
                } else {
                    let idx = work.len();
                    gfx_idx.insert(key, idx);
                    work.push(Work::Graphics {
                        shaders,
                        state,
                        variants: vec![(colors, depth, samples, ia_rects)],
                    });
                }
            }
        }
    }
    drop(containers);
    drop(gfx_idx);

    let threads = std::env::var("VICTORY_VK_COMPILE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
        .clamp(1, work.len().max(1));

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_records = std::sync::atomic::AtomicUsize::new(0);
    let compute_n = std::sync::atomic::AtomicUsize::new(0);
    let graphics_n = std::sync::atomic::AtomicUsize::new(0);
    let refused_n = std::sync::atomic::AtomicUsize::new(0);
    let workers_left = std::sync::atomic::AtomicUsize::new(threads);
    let tickets_m = Mutex::new(Vec::new());
    let mut shown = Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            let work = &work;
            let next_idx = &next_idx;
            let done_records = &done_records;
            let compute_n = &compute_n;
            let graphics_n = &graphics_n;
            let refused_n = &refused_n;
            let workers_left = &workers_left;
            let tickets_m = &tickets_m;
            s.spawn(move || {
                let mut local_tickets = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(item) = work.get(i) else {
                        break;
                    };
                    match item {
                        Work::Compute(shaders) => {
                            match crate::vkpipe::make(shaders, None) {
                                Some(pso) => match pso.compute_ticket() {
                                    Some(t) => {
                                        local_tickets.push(t);
                                        compute_n
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    None => {
                                        refused_n
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                },
                                None => {
                                    refused_n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            done_records.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        Work::Graphics {
                            shaders,
                            state,
                            variants,
                        } => {
                            match crate::vkpipe::make(shaders, Some(state.clone())) {
                                Some(pso) => {
                                    let pso = Arc::new(pso);
                                    for (colors, depth, samples, ia_rects) in variants {
                                        match crate::vkpipe::graphics(
                                            &pso, colors, *depth, *samples, *ia_rects,
                                        ) {
                                            Ok(t) => {
                                                local_tickets.push(t);
                                                graphics_n.fetch_add(
                                                    1,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                            }
                                            Err(_) => {
                                                refused_n.fetch_add(
                                                    1,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                            }
                                        }
                                    }
                                }
                                None => {
                                    refused_n.fetch_add(
                                        variants.len(),
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                            }
                            done_records
                                .fetch_add(variants.len(), std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                tickets_m
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(local_tickets);
                workers_left.fetch_sub(1, std::sync::atomic::Ordering::Release);
            });
        }
        while workers_left.load(std::sync::atomic::Ordering::Acquire) > 0 {
            std::thread::sleep(Duration::from_millis(200));
            if shown.elapsed() >= Duration::from_secs(2) {
                progress(
                    done_records.load(std::sync::atomic::Ordering::Relaxed),
                    lines.len(),
                    b.compile.busy(),
                );
                shown = Instant::now();
            }
        }
    });

    rep.compute = compute_n.into_inner();
    rep.graphics = graphics_n.into_inner();
    rep.refused = refused_n.into_inner();
    let tickets = tickets_m.into_inner().unwrap_or_else(|e| e.into_inner());
    let total = tickets.len();
    for (i, t) in tickets.into_iter().enumerate() {
        if b.compile.wait(t).is_err() {
            rep.failed += 1;
        }
        if shown.elapsed() >= Duration::from_secs(2) {
            progress(i, total, b.compile.busy());
            shown = Instant::now();
        }
    }
    // The optimised pipelines (queued behind the fast ones) too.
    while b.compile.busy() > 0 {
        std::thread::sleep(Duration::from_millis(200));
        if shown.elapsed() >= Duration::from_secs(2) {
            progress(total, total, b.compile.busy());
            shown = Instant::now();
        }
    }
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
    }
}
