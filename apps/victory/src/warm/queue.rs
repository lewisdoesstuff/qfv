//! What a `victory warm` compiles, in order: the lists' records and, with
//! `--all-compute`, a record for every compute shader in the game's
//! archive, made into one queue without repeats or the records known to
//! break the driver (`warm-bad.txt`).
//!
//! A compute pipeline is named by its container alone: the root layout
//! comes from the translation (`RootLayout::for_title`), with no title root
//! signature or state, so `vkpipe::make(&[cs], None)` (what `vk_warm::run`
//! does for a `c` record) is the call the title's create makes. Graphics
//! pipelines need their pairing, state and bound formats, so they only come
//! from lists.
//!
//! **What the game uses comes first** (`--all-compute`, [`build`]). The
//! archive has 2,734 compute shaders, and the title creates every one at its
//! start, so a run's record and a preset name them all; many are ray tracing
//! and quality variants that a PC's settings never dispatch. The runs note
//! what they do dispatch (`vk_list::USED_FILE`), and that is the core.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, mpsc};

use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderKind, native_programs};

/// The file of records a child warm crashed or hung on, in the pipeline
/// folder's `vk` folder: left out of every later queue.
pub const BAD_FILE: &str = "warm-bad.txt";

/// Whether a whole shader container holds a compute program: its DXIL
/// bitcode says so, or (bitcode stripped) every native program in it is a
/// compute one.
pub fn is_compute(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return false;
    };
    if let Ok(p) = DxilProgram::parse(dxil.data) {
        return p.kind == ShaderKind::Compute;
    }
    matches!(native_programs(dxil.data), Ok(ps) if !ps.is_empty() && ps.iter().all(|n| n.stage == HwStage::Cs))
}

/// The record that warms compute container `hash`.
pub fn compute_record(hash: &str) -> String {
    format!("c\tcompute:{hash}")
}

/// One list read in: its records and its own core (header or half).
pub struct List {
    pub name: String,
    pub records: Vec<String>,
    pub core: usize,
    /// Its compute records are those the game was seen to need
    /// (`vk_list::proves_use`).
    pub used: bool,
}

/// The queue a warm works through.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Queue {
    pub records: Vec<String>,
    /// Its first `core` records are the ones worth playing on.
    pub core: usize,
    /// Where the parts after the core end ([`build`]); what is left is the last.
    pub parts: Vec<usize>,
    /// The compute the game is known to use, and whether a run saw it
    /// dispatched.
    pub used_compute: usize,
    pub seen_used: bool,
    /// Compute records added from the archive (not on any list).
    pub extra_compute: usize,
    /// Records left out as known bad.
    pub bad: usize,
    /// Records left out as repeats.
    pub repeats: usize,
    /// Every compute record of the queue is in its core.
    pub compute_in_core: bool,
    /// Every one the game is known to use is.
    pub used_in_core: bool,
    /// Book records left out: a `g` record's pipeline serves them
    /// (`vk_cover::drop_covered`).
    pub covered: usize,
    /// Records added for the libraries of the `g` records' programs
    /// (`vk_cover::leftovers`: a queue without the book).
    pub libraries: usize,
}

impl Queue {
    pub fn text(&self) -> String {
        let mut t = String::with_capacity(self.records.iter().map(|r| r.len() + 1).sum());
        for r in &self.records {
            t.push_str(r);
            t.push('\n');
        }
        t
    }

    /// What each record costs to make, by the bytes of the containers (`size`)
    /// it is the first to need: nearly all the time goes into compiling, a
    /// compile takes about as long as its program is long, and the driver
    /// has what an earlier record compiled. A drawn PSO's whole pipeline is
    /// a compile of its programs together, a created one's libraries one of
    /// each program.
    pub fn work(&self, size: &dyn Fn(&str) -> u64) -> Vec<f64> {
        let mut seen: HashSet<(&str, &str)> = HashSet::new();
        let mut size_of: HashMap<&str, f64> = HashMap::new();
        // (looking it up and asking the driver)
        const ASKED: f64 = 100.0;
        let records = self.records.iter().map(|r| {
            let mut fields = r.split('\t');
            let kind = fields.next().unwrap_or_default();
            let stages = fields.next().unwrap_or_default();
            let whole = kind != "p" && seen.insert((kind, stages));
            let programs = stages.split(',').filter(|s| match kind {
                "p" => seen.insert((kind, s)),
                _ => whole,
            });
            let bytes = programs.filter_map(|s| {
                let hash = s.split_once(':')?.1;
                Some(*size_of.entry(hash).or_insert_with(|| size(hash) as f64))
            });
            ASKED + bytes.sum::<f64>()
        });
        records.collect()
    }

    /// Settles which shader libraries are made beside the `g` records' whole
    /// pipelines: with the PSO book in the queue, those of its records no `g`
    /// record covers; else (`book`: its text, where there is one) those a run
    /// may still ask for of the programs the `g` records draw with, last in
    /// the queue and never in its core.
    pub fn plan_libraries(&mut self, book: &dyn Fn() -> Option<String>, bad: &HashSet<String>) {
        use victory_gpu::pipeline::{vk_cover, vk_list};
        if self.records.iter().any(|r| vk_list::is_created(r)) {
            self.covered = vk_cover::drop_covered(&mut self.records, self.core);
        } else if self.records.iter().any(|r| r.starts_with("g\t")) {
            let mut more = vk_cover::leftovers(&self.records, book().as_deref());
            more.retain(|r| !bad.contains(r));
            self.libraries = more.len();
            self.records.extend(more);
        }
    }
}

/// Builds the queue. Without `all_compute` the lists keep their order. With
/// it the queue has four parts, each made after the one before it:
///
/// 1. the core: the compute the game uses, then the graphics of the first
///    list's core. Used is what a run saw dispatched ([`List::used`]); with no
///    such list, what the lists name; with no compute on them, all of it (the
///    compute pipelines are what the title cannot wait for at a world load;
///    main 12-03);
/// 2. the lists' other graphics, in their order;
/// 3. the other compute: the lists' and the archive's (`compute`);
/// 4. the PSO book's records.
///
/// Compute goes by its container's bytes (`size`), the largest first: a
/// compile takes about as long as its program is long. `core_flag` (`--core`)
/// overrides the core. Records in `bad` are left out, and so are repeats.
pub fn build(
    lists: &[List],
    compute: &BTreeSet<String>,
    all_compute: bool,
    bad: &HashSet<String>,
    core_flag: Option<usize>,
    size: &dyn Fn(&str) -> u64,
) -> Queue {
    use victory_gpu::pipeline::vk_list::is_created;
    let mut q = Queue::default();
    let is_compute = |r: &&str| r.starts_with("c\t");
    let archive: Vec<String> = compute.iter().map(|h| compute_record(h)).collect();
    let archive = || archive.iter().map(String::as_str);
    let listed = || {
        let all = lists.iter().flat_map(|l| &l.records);
        all.map(String::as_str)
    };
    let first = lists.first().into_iter();
    let first = first.flat_map(|l| l.records.iter().take(l.core).map(String::as_str));
    let parts: Vec<Vec<&str>> = if all_compute {
        let largest_first = |records: &mut Vec<&str>| {
            records.sort_by_cached_key(|r| {
                let hash = r.split_once(':').map_or("", |(_, hash)| hash);
                (std::cmp::Reverse(size(hash)), *r)
            });
        };
        let seen = lists.iter().filter(|l| l.used).flat_map(|l| &l.records);
        let mut used: Vec<&str> = seen.map(String::as_str).filter(is_compute).collect();
        q.seen_used = !used.is_empty();
        if used.is_empty() {
            used = listed().filter(is_compute).collect();
        }
        if used.is_empty() {
            used = archive().collect();
        }
        let mut other: Vec<&str> = listed().filter(is_compute).chain(archive()).collect();
        largest_first(&mut used);
        largest_first(&mut other);
        used.extend(first.filter(|r| !is_compute(r)));
        let drawn = listed().filter(|r| !is_compute(r) && !is_created(r));
        let book = listed().filter(|r| is_created(r));
        vec![used, drawn.collect(), other, book.collect()]
    } else {
        vec![first.collect(), listed().collect()]
    };
    let mut seen: HashSet<&str> = HashSet::new();
    let mut ends = Vec::new();
    for part in &parts {
        for &r in part {
            if !seen.insert(r) {
                continue;
            }
            if bad.contains(r) {
                q.bad += 1;
            } else {
                q.records.push(r.to_owned());
            }
        }
        ends.push(q.records.len());
    }
    let on_lists: HashSet<&str> = listed().collect();
    let added = archive().filter(|r| !on_lists.contains(r) && !bad.contains(*r));
    q.extra_compute = added.count();
    // (the used list repeats the record by its nature)
    let once: Vec<&String> = (lists.iter().filter(|l| !l.used))
        .flat_map(|l| &l.records)
        .collect();
    q.repeats = once.len() - once.iter().collect::<HashSet<_>>().len();
    let computes = |records: &[String]| records.iter().filter(|r| r.starts_with("c\t")).count();
    q.used_compute = computes(&q.records[..ends[0]]);
    q.core = core_flag.unwrap_or(ends[0]).min(q.records.len());
    q.used_in_core = computes(&q.records[..q.core]) >= q.used_compute;
    q.compute_in_core = computes(&q.records[q.core..]) == 0;
    ends.pop();
    ends.retain(|&end| end > q.core);
    q.parts = ends;
    q
}

/// The records of `warm-bad.txt` in pipeline folder `dir`.
pub fn read_bad(dir: &Path) -> HashSet<String> {
    std::fs::read_to_string(bad_path(dir))
        .unwrap_or_default()
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

pub fn bad_path(dir: &Path) -> std::path::PathBuf {
    dir.join("vk").join(BAD_FILE)
}

/// Adds `record` to `warm-bad.txt`.
pub fn add_bad(dir: &Path, record: &str, why: &str) -> std::io::Result<()> {
    use std::io::Write as _;
    let path = bad_path(dir);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let new = !path.exists();
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    if new {
        writeln!(
            f,
            "# Records a child `victory warm` crashed or hung on; every later warm leaves them out.\n\
             # Delete this file to try them again (after a driver update, say)."
        )?;
    }
    writeln!(f, "# {why}")?;
    writeln!(f, "{record}")
}

/// Every whole container in `files` (`scan`: one file's containers) whose
/// hash is in `wanted`, or that holds compute when `all_compute`: saved into
/// `containers` when it lacks them, on `savers` threads (`save`: whole or not
/// at all; a file of its own a call). Returns the compute hashes found and
/// the hashes of `wanted` found.
#[allow(clippy::too_many_arguments)]
pub fn scan_sources(
    files: &[std::path::PathBuf],
    all_compute: bool,
    wanted: &BTreeSet<String>,
    containers: &Path,
    savers: usize,
    scan: &mut dyn FnMut(&Path, &mut dyn FnMut(&[u8])) -> anyhow::Result<()>,
    save: &(dyn Fn(&Path, &[u8]) -> std::io::Result<()> + Sync),
    said: &dyn Fn(&str),
) -> anyhow::Result<Scanned> {
    use anyhow::Context as _;
    let mut out = Scanned::default();
    // Read once: a look at each of ~19,000 files would wait for the folder's
    // lock behind the threads that write into it.
    let there: HashSet<std::ffi::OsString> = std::fs::read_dir(containers)
        .map(|entries| entries.flatten().map(|e| e.file_name()).collect())
        .unwrap_or_default();
    for file in files {
        if !all_compute && wanted.iter().all(|h| out.found.contains(h)) {
            break;
        }
        said(&format!("vk archive   reading {}", file.display()));
        let started = std::time::Instant::now();
        let (mut compute_here, mut found_here) = (0usize, 0usize);
        saving(savers, save, &mut out.saved, |queue| {
            scan(file, &mut |bytes| {
                let hash = victory_gpu::pipeline::cache_dir::container_hash(bytes);
                let want = wanted.contains(&hash) && !out.found.contains(&hash);
                let compute = all_compute && !out.compute.contains(&hash) && is_compute(bytes);
                if !want && !compute {
                    return;
                }
                // Each hash gets here once, so no two threads have one file.
                let name = format!("{hash}.cdxil");
                if !there.contains(std::ffi::OsStr::new(&name)) {
                    queue(containers.join(name), bytes);
                }
                if want {
                    found_here += 1;
                    out.found.insert(hash.clone());
                }
                if compute {
                    compute_here += 1;
                    out.compute.insert(hash);
                }
            })
        })?
        .with_context(|| format!("saving shaders into {}", containers.display()))?;
        said(&format!(
            "vk archive   {} of {} wanted shaders and {compute_here} compute shaders found in {} ({:.1} s)",
            found_here,
            wanted.len(),
            file.display(),
            started.elapsed().as_secs_f64()
        ));
    }
    Ok(out)
}

/// Runs `scan` with a function that hands a file to `threads` threads, which
/// write them with `save`, and waits until all are written (counted in
/// `saved`). Holds a few files a thread at most. After a failed write nothing
/// more is written: the first error is the inner result.
fn saving(
    threads: usize,
    save: &(dyn Fn(&Path, &[u8]) -> std::io::Result<()> + Sync),
    saved: &mut usize,
    scan: impl FnOnce(&mut dyn FnMut(PathBuf, &[u8])) -> anyhow::Result<()>,
) -> anyhow::Result<std::io::Result<()>> {
    let threads = threads.max(1);
    let (tx, rx) = mpsc::sync_channel::<(PathBuf, Vec<u8>)>(threads * 4);
    let rx = Mutex::new(rx);
    let (written, failed) = (AtomicUsize::new(0), Mutex::new(None));
    let scanned = std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let next = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok((path, bytes)) = next else { break };
                    let first_error = || failed.lock().unwrap_or_else(|e| e.into_inner());
                    if first_error().is_some() {
                        continue;
                    }
                    match save(&path, &bytes) {
                        Ok(()) => {
                            written.fetch_add(1, Relaxed);
                        }
                        Err(e) => {
                            first_error().get_or_insert(e);
                        }
                    }
                }
            });
        }
        let scanned = scan(&mut |path, bytes| {
            let _ = tx.send((path, bytes.to_vec()));
        });
        drop(tx);
        scanned
    });
    scanned?;
    *saved += written.into_inner();
    Ok(failed
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .map_or(Ok(()), Err))
}

/// What [`scan_sources`] found.
#[derive(Default)]
pub struct Scanned {
    pub compute: BTreeSet<String>,
    pub found: BTreeSet<String>,
    /// Containers newly saved to the cache.
    pub saved: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(n: u32) -> String {
        format!("c\tcompute:{n:016x}")
    }
    fn g(n: u32) -> String {
        format!("g\tvertex:{n:016x},pixel:{n:016x}\t00\t28\t45\t1\t0")
    }
    fn hash(n: u32) -> String {
        format!("{n:016x}")
    }
    fn list(name: &str, records: Vec<String>, core: usize) -> List {
        List {
            name: name.into(),
            records,
            core,
            used: false,
        }
    }
    /// The list of what a run dispatched.
    fn used(records: Vec<String>) -> List {
        List {
            used: true,
            ..list("vk-used.txt", records, 0)
        }
    }
    /// The size of `hash(n)` is `n`.
    fn size(hash: &str) -> u64 {
        u64::from_str_radix(hash, 16).unwrap()
    }

    #[test]
    fn compute_alone_is_all_core() {
        let compute: BTreeSet<String> = [3, 1, 2].into_iter().map(hash).collect();
        let q = build(&[], &compute, true, &HashSet::new(), None, &size);
        // Nothing says which are used: the largest first, and all the core.
        assert_eq!(q.records, vec![c(3), c(2), c(1)]);
        assert_eq!((q.core, q.extra_compute, q.compute_in_core), (3, 3, true));
        assert!(q.used_in_core && !q.seen_used);
    }

    #[test]
    fn the_compute_the_game_dispatched_is_made_first() {
        // As on a real PC: the record names every compute shader (the title
        // creates them all), the used list a few of them.
        let p = |n: u32| format!("p\tvertex:{n:016x},pixel:{n:016x}\t00");
        let all: Vec<String> = (1..=6).map(c).collect();
        let drawn = [g(1), g(2), g(3), g(4)];
        let record = list("vk-warm.txt", [all, drawn.to_vec()].concat(), 7);
        let book = list("vk-created.txt", vec![p(1), p(9)], 0);
        let compute: BTreeSet<String> = (1..=8).map(hash).collect();
        let lists = [record, used(vec![c(2), c(5)]), book];
        let q = build(&lists, &compute, true, &HashSet::new(), None, &size);
        let want = [
            // The core: what is used, largest first, and the core's graphics.
            vec![c(5), c(2), g(1)],
            // The other graphics the game drew with.
            vec![g(2), g(3), g(4)],
            // The compute it only created, and what only the archive has.
            vec![c(8), c(7), c(6), c(4), c(3), c(1)],
            vec![p(1), p(9)],
        ];
        assert_eq!(q.records, want.concat());
        assert_eq!((q.core, q.parts.as_slice()), (3, &[6, 12][..]));
        assert_eq!((q.used_compute, q.extra_compute, q.repeats), (2, 2, 0));
        assert!(q.seen_used && q.used_in_core && !q.compute_in_core);

        // `--core` over it: the parts it swallows are no parts.
        let q = build(&lists, &compute, true, &HashSet::new(), Some(1), &size);
        assert_eq!((q.core, q.parts.as_slice()), (1, &[3, 6, 12][..]));
        assert!(!q.used_in_core);
        let q = build(&lists, &compute, true, &HashSet::new(), Some(7), &size);
        assert_eq!((q.core, q.parts.as_slice()), (7, &[12][..]));
        assert!(q.used_in_core);

        // No run was seen in the world yet: the lists' compute is the core,
        // and the archive's other compute comes after the graphics.
        let q = build(&lists[..1], &compute, true, &HashSet::new(), None, &size);
        let listed: Vec<String> = (1..=6).rev().map(c).chain([g(1)]).collect();
        assert_eq!(q.records[..q.core], listed);
        assert_eq!(q.records[10..], [c(8), c(7)]);
        assert!(!q.seen_used && q.used_in_core);

        // A known bad one is left out and holds nothing up.
        let bad: HashSet<String> = [c(5)].into_iter().collect();
        let q = build(&lists, &compute, true, &bad, None, &size);
        assert_eq!(q.records[..q.core], [c(2), g(1)]);
        assert_eq!((q.bad, q.used_compute, q.used_in_core), (1, 1, true));
    }

    #[test]
    fn the_lists_compute_and_core_then_the_rest_then_new_compute() {
        let preset = list("p", vec![c(1), g(1), g(2), c(9)], 2);
        let record = list("r", vec![g(2), g(3), c(1)], 1);
        let compute: BTreeSet<String> = [1, 5, 4].into_iter().map(hash).collect();
        let q = build(
            &[preset, record],
            &compute,
            true,
            &HashSet::new(),
            None,
            &size,
        );
        // The lists' compute and the preset's core, the lists' graphics, then
        // the compute they lack.
        assert_eq!(q.records, vec![c(9), c(1), g(1), g(2), g(3), c(5), c(4)]);
        assert_eq!((q.core, q.parts.as_slice()), (3, &[5, 7][..]));
        assert_eq!(q.extra_compute, 2);
        assert!(q.used_in_core && !q.compute_in_core);
        // c(1) and g(2) again in the record.
        assert_eq!(q.repeats, 2);
        assert_eq!(q.text().lines().count(), 7);
        // Without --all-compute the list stays as it is.
        let preset = list("p", vec![c(1), g(1), g(2), c(9)], 2);
        let q = build(
            &[preset],
            &BTreeSet::new(),
            false,
            &HashSet::new(),
            None,
            &size,
        );
        assert_eq!(q.records, vec![c(1), g(1), g(2), c(9)]);
        assert_eq!(q.core, 2);
        assert!(q.parts.is_empty() && !q.compute_in_core);
    }

    #[test]
    fn bad_records_are_left_out_and_the_flag_wins() {
        let preset = list("p", vec![c(1), c(2), g(1)], 2);
        let bad: HashSet<String> = [c(2), c(7)].into_iter().collect();
        let compute: BTreeSet<String> = [7, 8].into_iter().map(hash).collect();
        let q = build(&[preset], &compute, true, &bad, None, &size);
        assert_eq!(q.records, vec![c(1), g(1), c(8)]);
        assert_eq!((q.core, q.bad, q.extra_compute), (1, 2, 1));
        assert!(q.used_in_core && !q.compute_in_core);
        let q = build(
            &[list("p", vec![c(1), g(1)], 1)],
            &BTreeSet::new(),
            false,
            &HashSet::new(),
            Some(9),
            &size,
        );
        assert_eq!(q.core, 2);
    }

    #[test]
    fn the_work_is_what_a_record_is_first_to_compile() {
        let q = Queue {
            records: [
                "c\tcompute:aa",
                "g\tvertex:bb,pixel:cc\t00\t28\t0\t1\t0",
                "g\tvertex:bb,pixel:cc\t01\t28\t0\t1\t0",
                "p\tvertex:bb,pixel:cc\t00",
                "p\tvertex:bb,pixel:dd\t00",
            ]
            .map(str::to_owned)
            .to_vec(),
            ..Queue::default()
        };
        let size = |h: &str| u64::from_str_radix(h, 16).unwrap() * 1000;
        let got = q.work(&size);
        let (b, c) = (0xbb as f64 * 1000.0, 0xcc as f64 * 1000.0);
        let want = [
            0xaa as f64 * 1000.0,
            b + c,
            0.0,
            b + c,
            0xdd as f64 * 1000.0,
        ];
        assert_eq!(got, want.map(|w| w + 100.0));
    }

    #[test]
    fn a_queue_without_the_book_ends_with_its_libraries() {
        // Which records are covered is `vk_cover`'s to test: these have no
        // state it reads, so none is.
        let p = |n: u32| format!("p\tvertex:{n:016x},pixel:{n:016x}\t00");
        let made = |records: Vec<String>, book: Option<String>, bad: &HashSet<String>| {
            let mut q = build(
                &[list("p", records, 1)],
                &BTreeSet::new(),
                false,
                bad,
                None,
                &size,
            );
            q.plan_libraries(&|| book.clone(), bad);
            (q.records, q.core, q.libraries)
        };
        let none = HashSet::new();
        let one = || vec![g(1), c(1)];
        assert_eq!(made(one(), None, &none), (vec![g(1), c(1), p(1)], 1, 1));
        // The book's records of the programs drawn with, not of another.
        let book = format!("{}\n{}\n", p(2), p(1));
        let got = made(one(), Some(book.clone()), &none);
        assert_eq!(got, (vec![g(1), c(1), p(1)], 1, 1));
        // Not one known to break the driver.
        let bad: HashSet<String> = [p(1)].into_iter().collect();
        assert_eq!(made(one(), Some(book), &bad), (one(), 1, 0));
        // None for compute alone, or with the book in the queue.
        assert_eq!(made(vec![c(1)], None, &none), (vec![c(1)], 1, 0));
        let with_book = || vec![g(1), p(2)];
        assert_eq!(made(with_book(), None, &none), (with_book(), 1, 0));
    }

    #[test]
    fn a_single_list_stays_as_it_was() {
        let preset = list("p", vec![c(1), g(1), g(2)], 1);
        let q = build(
            &[preset],
            &BTreeSet::new(),
            false,
            &HashSet::new(),
            None,
            &size,
        );
        assert_eq!(q.records, vec![c(1), g(1), g(2)]);
        assert_eq!((q.core, q.extra_compute, q.repeats, q.bad), (1, 0, 0, 0));
    }

    #[test]
    fn the_bad_file_round_trips() {
        let dir = crate::warm::test_dir("bad");
        assert!(read_bad(dir.path()).is_empty());
        add_bad(dir.path(), &c(1), "a child crashed").unwrap();
        add_bad(dir.path(), &g(2), "a child hung").unwrap();
        let bad = read_bad(dir.path());
        assert_eq!(bad, [c(1), g(2)].into_iter().collect());
    }

    #[test]
    fn scanning_saves_compute_and_wanted_containers() {
        let dir = crate::warm::test_dir("scan");
        // Stand-ins: "is compute" is decided by the container parser, which
        // these are not, so only the wanted one is taken.
        let a = b"DXBC not a real container a".to_vec();
        let b = b"DXBC not a real container b".to_vec();
        let ha = victory_gpu::pipeline::cache_dir::container_hash(&a);
        let wanted: BTreeSet<String> = [ha.clone()].into_iter().collect();
        let files = vec![dir.path().join("one.rpf")];
        let mut scan = |_: &Path, each: &mut dyn FnMut(&[u8])| {
            each(&a);
            each(&b);
            each(&a);
            Ok(())
        };
        let save = |p: &Path, bytes: &[u8]| std::fs::write(p, bytes);
        let s = scan_sources(
            &files,
            true,
            &wanted,
            dir.path(),
            4,
            &mut scan,
            &save,
            &|_| {},
        )
        .unwrap();
        assert_eq!(s.found, wanted);
        assert!(s.compute.is_empty());
        assert_eq!(s.saved, 1);
        assert!(dir.path().join(format!("{ha}.cdxil")).is_file());
        assert!(!is_compute(&b));
    }

    #[test]
    fn containers_saved_side_by_side_are_the_ones_scanned() {
        let dir = crate::warm::test_dir("scan-many");
        let all: Vec<Vec<u8>> = (0..500u32)
            .map(|n| n.to_le_bytes().repeat(1 + n as usize * 7 % 900))
            .collect();
        let name = |b: &[u8]| victory_gpu::pipeline::cache_dir::container_hash(b);
        let wanted: BTreeSet<String> = all.iter().map(|b| name(b)).collect();
        let files = vec![dir.path().join("one.rpf")];
        // Each twice: a file is written once.
        let mut scan = |_: &Path, each: &mut dyn FnMut(&[u8])| {
            all.iter().chain(&all).for_each(|b| each(b));
            Ok(())
        };
        let save = |p: &Path, bytes: &[u8]| crate::warm::save_atomically(p, bytes);
        let mut run = |savers| {
            let at = dir.path();
            scan_sources(
                &files,
                false,
                &wanted,
                at,
                savers,
                &mut scan,
                &save,
                &|_| {},
            )
            .unwrap()
        };
        let s = run(8);
        assert_eq!((s.found.len(), s.saved), (500, 500));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 500);
        for b in &all {
            let path = dir.path().join(format!("{}.cdxil", name(b)));
            assert_eq!(&std::fs::read(path).unwrap(), b);
        }
        // All there: nothing is written again.
        assert_eq!(run(8).saved, 0);
        assert_eq!(run(0).found.len(), 500);
    }

    #[test]
    fn a_failed_save_ends_the_scan_with_its_error() {
        let dir = crate::warm::test_dir("scan-full");
        let all: Vec<Vec<u8>> = (0..200u32).map(|n| n.to_le_bytes().to_vec()).collect();
        let name = |b: &[u8]| victory_gpu::pipeline::cache_dir::container_hash(b);
        let wanted: BTreeSet<String> = all.iter().map(|b| name(b)).collect();
        let files = vec![dir.path().join("one.rpf")];
        let mut scan = |_: &Path, each: &mut dyn FnMut(&[u8])| {
            all.iter().for_each(|b| each(b));
            Ok(())
        };
        let save = |_: &Path, _: &[u8]| Err(std::io::Error::other("the disk is full"));
        let at = dir.path();
        let e = scan_sources(&files, false, &wanted, at, 4, &mut scan, &save, &|_| {});
        let e = format!("{:#}", e.err().unwrap());
        assert!(
            e.contains("saving shaders into") && e.contains("the disk is full"),
            "{e}"
        );
    }
}
