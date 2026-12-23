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

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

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
}

/// The queue a warm works through.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Queue {
    pub records: Vec<String>,
    /// Its first `core` records are the ones worth playing on.
    pub core: usize,
    /// Compute records added from the archive (not on any list).
    pub extra_compute: usize,
    /// Records left out as known bad.
    pub bad: usize,
    /// Records left out as repeats.
    pub repeats: usize,
    /// Every compute record of the queue is in its core.
    pub compute_in_core: bool,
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

/// Builds the queue: the first list's core, then every archive compute
/// record not on a list (`compute`, sorted, so the order is the same on
/// every run and a stopped warm resumes in place), then the rest of the
/// lists in their order. The core is the first list's core and the added
/// compute (the compute pipelines are what the title cannot wait for at a
/// world load; main 12-03). With `all_compute` the lists' other compute
/// records (one the archive lacks, a DLL's) join the core too, so a warm
/// stopped at its core has every compute pipeline (the stamp's `compute`).
/// `core_flag` (`--core`) overrides it. Records in `bad` are left out, and
/// so are repeats.
pub fn build(
    lists: &[List],
    compute: &BTreeSet<String>,
    all_compute: bool,
    bad: &HashSet<String>,
    core_flag: Option<usize>,
) -> Queue {
    let mut q = Queue::default();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |q: &mut Queue, r: &str| {
        if bad.contains(r) {
            q.bad += 1;
        } else if !seen.insert(r.to_owned()) {
            q.repeats += 1;
        } else {
            q.records.push(r.to_owned());
        }
    };
    let on_lists: HashSet<&str> = lists
        .iter()
        .flat_map(|l| l.records.iter().map(String::as_str))
        .collect();
    let first_core = lists.first().map_or(0, |l| l.core.min(l.records.len()));
    if let Some(first) = lists.first() {
        for r in &first.records[..first_core] {
            push(&mut q, r);
        }
    }
    for h in compute {
        let r = compute_record(h);
        if !on_lists.contains(r.as_str()) {
            let before = q.records.len();
            push(&mut q, &r);
            q.extra_compute += q.records.len() - before;
        }
    }
    let is_compute = |r: &str| r.starts_with("c\t");
    // The lists' records after the first list's core, in order.
    let rest = || {
        lists.iter().enumerate().flat_map(move |(i, l)| {
            let from = if i == 0 { first_core } else { 0 };
            l.records[from..].iter().map(String::as_str)
        })
    };
    if all_compute {
        for r in rest().filter(|r| is_compute(r)) {
            push(&mut q, r);
        }
    }
    let core = q.records.len();
    for r in rest().filter(|r| !(all_compute && is_compute(r))) {
        push(&mut q, r);
    }
    q.core = core_flag.unwrap_or(core).min(q.records.len());
    q.compute_in_core = q.records[q.core..].iter().all(|r| !r.starts_with("c\t"));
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
/// `containers` when it lacks them. Returns the compute hashes found and
/// the hashes of `wanted` found.
pub fn scan_sources(
    files: &[std::path::PathBuf],
    all_compute: bool,
    wanted: &BTreeSet<String>,
    containers: &Path,
    scan: &mut dyn FnMut(&Path, &mut dyn FnMut(&[u8])) -> anyhow::Result<()>,
    save: &dyn Fn(&Path, &[u8]) -> std::io::Result<()>,
    said: &dyn Fn(&str),
) -> anyhow::Result<Scanned> {
    use anyhow::Context as _;
    let mut out = Scanned::default();
    for file in files {
        if !all_compute && wanted.iter().all(|h| out.found.contains(h)) {
            break;
        }
        said(&format!("vk archive   reading {}", file.display()));
        let started = std::time::Instant::now();
        let mut failed = None;
        let (mut compute_here, mut found_here) = (0usize, 0usize);
        scan(file, &mut |bytes| {
            let hash = victory_gpu::pipeline::cache_dir::container_hash(bytes);
            let want = wanted.contains(&hash) && !out.found.contains(&hash);
            let compute = all_compute && !out.compute.contains(&hash) && is_compute(bytes);
            if !want && !compute {
                return;
            }
            let path = containers.join(format!("{hash}.cdxil"));
            if !path.is_file() {
                match save(&path, bytes) {
                    Ok(()) => out.saved += 1,
                    Err(e) => {
                        failed = Some(e);
                        return;
                    }
                }
            }
            if want {
                found_here += 1;
                out.found.insert(hash.clone());
            }
            if compute {
                compute_here += 1;
                out.compute.insert(hash);
            }
        })?;
        if let Some(e) = failed {
            return Err(e).with_context(|| format!("saving shaders into {}", containers.display()));
        }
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
        }
    }

    #[test]
    fn compute_alone_is_all_core() {
        let compute: BTreeSet<String> = [3, 1, 2].into_iter().map(hash).collect();
        let q = build(&[], &compute, true, &HashSet::new(), None);
        assert_eq!(q.records, vec![c(1), c(2), c(3)]);
        assert_eq!((q.core, q.extra_compute, q.compute_in_core), (3, 3, true));
    }

    #[test]
    fn the_lists_core_then_new_compute_then_the_rest() {
        let preset = list("p", vec![c(1), g(1), g(2), c(9)], 2);
        let record = list("r", vec![g(2), g(3), c(1)], 1);
        let compute: BTreeSet<String> = [1, 5, 4].into_iter().map(hash).collect();
        let q = build(&[preset, record], &compute, true, &HashSet::new(), None);
        // The preset's core, the compute it lacked, the lists' other compute
        // (c(9), after the preset's core), then the graphics.
        assert_eq!(q.records, vec![c(1), g(1), c(4), c(5), c(9), g(2), g(3)]);
        assert_eq!(q.core, 5);
        assert_eq!(q.extra_compute, 2);
        assert!(q.compute_in_core);
        // c(1) and g(2) again in the record.
        assert_eq!(q.repeats, 2);
        assert_eq!(q.text().lines().count(), 7);
        // Without --all-compute the list stays as it is.
        let preset = list("p", vec![c(1), g(1), g(2), c(9)], 2);
        let q = build(&[preset], &BTreeSet::new(), false, &HashSet::new(), None);
        assert_eq!(q.records, vec![c(1), g(1), g(2), c(9)]);
        assert_eq!(q.core, 2);
        assert!(!q.compute_in_core);
    }

    #[test]
    fn bad_records_are_left_out_and_the_flag_wins() {
        let preset = list("p", vec![c(1), c(2), g(1)], 2);
        let bad: HashSet<String> = [c(2), c(7)].into_iter().collect();
        let compute: BTreeSet<String> = [7, 8].into_iter().map(hash).collect();
        let q = build(&[preset], &compute, true, &bad, None);
        assert_eq!(q.records, vec![c(1), c(8), g(1)]);
        assert_eq!((q.core, q.bad, q.extra_compute), (2, 2, 1));
        assert!(q.compute_in_core);
        let q = build(
            &[list("p", vec![c(1), g(1)], 1)],
            &BTreeSet::new(),
            false,
            &HashSet::new(),
            Some(9),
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
            let mut q = build(&[list("p", records, 1)], &BTreeSet::new(), false, bad, None);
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
        let q = build(&[preset], &BTreeSet::new(), false, &HashSet::new(), None);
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
        let s = scan_sources(&files, true, &wanted, dir.path(), &mut scan, &save, &|_| {}).unwrap();
        assert_eq!(s.found, wanted);
        assert!(s.compute.is_empty());
        assert_eq!(s.saved, 1);
        assert!(dir.path().join(format!("{ha}.cdxil")).is_file());
        assert!(!is_compute(&b));
    }
}
