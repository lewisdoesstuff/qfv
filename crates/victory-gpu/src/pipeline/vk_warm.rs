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
//! [`run()`] reads them back and makes every one through the run's own code
//! (`vkpipe::warm_compute`, `vkpipe::make`, `vkpipe::warm_graphics`: the same
//! translation, root layouts and keys) into the driver's cache, and saves its
//! blob, which the next run loads.
//!
//! A compute pipeline is asked for when the title creates it, and it creates
//! all 2,734 at its start: the record does not tell which ones it needs. So
//! the first dispatch of each is noted too ([`note_dispatched`],
//! `vk/vk-used.txt`), and that the game was played ([`note_world_frame`]):
//! `victory warm --all-compute` makes those first.
//!
//! The PSO book (full precompile, 12-13): a run also records every graphics
//! PSO the title creates, drawn or not ([`note_created`]: `p` lines in
//! `vk/vk-created.txt`, [`vk_list::CREATED_FILE`]; the title creates ~50-84k
//! at boot and draws with a few thousand). `victory warm --all-graphics`
//! reads them back and primes each PSO's format-free shader libraries
//! (`vkpipe::prime_declared`), so a pipeline first drawn in play links from
//! cached libraries instead of compiling them (~1 s each, run 18:48's 296).
//! The book's lines are made, deduplicated (by a digest) and written on the
//! recorder's thread: the title's thread only sends the state.

use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use victory_decode::pso::PsoState;

use super::Shader;

use super::vk_list::{CONTAINERS, CREATED_FILE, PLAYED, RECORD_FILE, USED_FILE};

mod run;
pub use run::{Control, Journal, Made, Report, run};

/// What a note asks the writer to write.
#[allow(clippy::large_enum_variant)]
enum Body {
    /// A line of the record (`vk-warm.txt`), deduplicated by the sender.
    Line(String),
    /// A PSO the title created: its `p` line for the book, made and
    /// deduplicated on the writer's thread.
    Created(PsoState),
    /// A compute pipeline's first dispatch: its line for the used list,
    /// deduplicated by the writer.
    Used(String),
    /// The game has been played for a while.
    Played,
}

/// The used list ([`USED_FILE`]) as the writer has it.
struct Used {
    path: PathBuf,
    /// Its lines, read at the first note.
    seen: Option<HashSet<String>>,
    out: Option<std::fs::File>,
}

impl Used {
    fn new(path: PathBuf) -> Used {
        Used {
            path,
            seen: None,
            out: None,
        }
    }

    /// Adds `line` if the list lacks it.
    fn add(&mut self, line: &str) {
        let seen = self.seen.get_or_insert_with(|| {
            let text = std::fs::read_to_string(&self.path).unwrap_or_default();
            text.lines().map(str::to_owned).collect()
        });
        if !seen.contains(line) && append(&mut self.out, &self.path, line).is_ok() {
            seen.insert(line.to_owned());
        }
    }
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
            let mut used = Used::new(vk_dir.join(USED_FILE));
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
                            Body::Used(line) => {
                                used.add(&line);
                                continue;
                            }
                            Body::Played => {
                                used.add(PLAYED);
                                continue;
                            }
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

/// Compute shader `cs` is dispatched for the first time (the caller asks once
/// a pipeline).
pub(crate) fn note_dispatched(cs: &Shader) {
    let Some(r) = recorder() else { return };
    let r = r.lock().unwrap_or_else(|e| e.into_inner());
    let _ = r.tx.send(Note {
        body: Body::Used(format!("c\t{}:{}", cs.stage, cs.hash)),
        shaders: Vec::new(),
    });
}

/// World frames after which a run's dispatches say what playing needs: some
/// ten seconds or more, so not a run that ended as the world came up.
const PLAYED_FRAMES: u64 = 600;

/// A frame of the world (500 draws or more) was presented.
pub(crate) fn note_world_frame() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    if FRAMES.load(Relaxed) >= PLAYED_FRAMES || FRAMES.fetch_add(1, Relaxed) + 1 != PLAYED_FRAMES {
        return;
    }
    let Some(r) = recorder() else { return };
    let r = r.lock().unwrap_or_else(|e| e.into_inner());
    let _ = r.tx.send(Note {
        body: Body::Played,
        shaders: Vec::new(),
    });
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

#[cfg(test)]
mod tests {
    use super::super::vk_list;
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
        let read = |list: &[(&'static str, &str)]| -> Vec<Arc<Shader>> {
            list.iter()
                .map(|(stage, hash)| {
                    let bytes = run::read_container(dir.path(), hash).unwrap();
                    super::super::shader(stage, &bytes)
                })
                .collect()
        };
        match vk_list::parse(&line) {
            Some(vk_list::Line::Graphics {
                stages: s,
                state: st,
                colors,
                depth,
                samples,
                ia_rects,
            }) => {
                assert_eq!(format!("{:?}", read(&s)), format!("{shaders:?}"));
                assert_eq!(st, state);
                assert_eq!(colors, vec![28, 0, 10]);
                assert_eq!((depth, samples, ia_rects), (45, 1, true));
            }
            _ => panic!("no graphics record"),
        }
        assert!(run::read_container(dir.path(), "0000000000000000").is_none());
        // The PSO book's record of the same PSO.
        let created = format!("p\t{}\t{}", stages(&shaders), hex(&state.encode()));
        match vk_list::parse(&created) {
            Some(vk_list::Line::Created {
                stages: s,
                state: st,
            }) => {
                assert_eq!(format!("{:?}", read(&s)), format!("{shaders:?}"));
                assert_eq!(st, state);
            }
            _ => panic!("no book record"),
        }
    }

    #[test]
    fn the_used_list_has_each_dispatch_once_and_says_when_it_counts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(USED_FILE);
        let read = || std::fs::read_to_string(&path).unwrap();
        let mut run = Used::new(path.clone());
        run.add("c\tcompute:01");
        run.add("c\tcompute:01");
        // Only the menus so far.
        assert!(!vk_list::proves_use(&read()));
        drop(run);
        // The next run goes on with the same list.
        let mut run = Used::new(path.clone());
        for line in ["c\tcompute:01", PLAYED, "c\tcompute:02", PLAYED] {
            run.add(line);
        }
        assert_eq!(read(), "c\tcompute:01\n# played\nc\tcompute:02\n");
        assert!(vk_list::proves_use(&read()));
        assert_eq!(vk_list::records(&read()).count(), 2);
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
