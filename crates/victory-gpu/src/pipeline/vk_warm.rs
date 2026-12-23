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

use super::vk_list::{CONTAINERS, CREATED_FILE, RECORD_FILE};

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
