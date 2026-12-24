//! `victory warm`: compiles the Vulkan pipelines the last runs recorded
//! (`vk/vk-warm.txt`, or `--list`s), and with `--all-compute` every compute
//! shader of the game's archive too (those the game uses first), into the
//! driver's pipeline cache, with the title not running
//! (`victory_gpu::pipeline::warm_vk`); in a child process ([`batch`]), so a
//! driver crash or hang cannot end it. When it is done (or its core is) it
//! writes the stamp `vk/warm-stamp.txt`, which `--status` compares with now
//! (`warm_stamp`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::warm_stamp::{self, Done, Require};

mod batch;
pub(crate) mod queue;

pub struct Options {
    /// The pipeline folder to fill instead of the configured one.
    pub out: Option<PathBuf>,
    /// The shader archive containers the list names are looked for in
    /// (default: `shaders.rpf` in the game folder); `None` with `no_rpf`.
    pub rpf: Option<PathBuf>,
    pub no_rpf: bool,
    pub jobs: Option<usize>,
    pub dry_run: bool,
    /// Skip the running-game refusal (the caller checked).
    pub force: bool,
    /// The pipeline lists to compile (presets, `.txt` or `.txt.gz`, or a
    /// run's record), in order; none: the runs' record. With `all_compute` the
    /// record is read too where there is one.
    pub lists: Vec<PathBuf>,
    /// A file whose appearance asks the warm to stop where it is: what is
    /// made is saved, and the command ends normally (`victory-launcher`'s
    /// "Stop Warm & Play Now").
    pub stop_file: Option<PathBuf>,
    /// The number of records at the queue's start that are its core
    /// (default: the first list's core, and with `all_compute` the compute the
    /// game uses: `queue::build`).
    pub core: Option<usize>,
    /// Where the queue's parts after the core end (a child warm: its parent
    /// ordered the queue).
    pub parts: Vec<usize>,
    /// Every compute shader of the archive too (`--all-compute`).
    pub all_compute: bool,
    /// Every graphics PSO of the PSO book too (`--all-graphics`,
    /// `vk/vk-created.txt`): their shader libraries are primed.
    pub all_graphics: bool,
    /// Records a child process warms at most (0: everything in this
    /// process). Default: the whole queue in one child with `--all-compute`
    /// or `--all-graphics`, else 0.
    pub batch: Option<usize>,
    /// A child whose every record has been in the making for this long is
    /// ended, and the one that hangs is found and left out.
    pub hang: Duration,
    /// Writes no stamp (a child warm: its parent does).
    pub no_stamp: bool,
    /// Says what every thread is on (a child warm: its parent reads it).
    pub journal: bool,
    /// Only says whether the cache is warm for this exe, environment and card
    /// (`--status`), with `require`.
    pub status: bool,
    pub require: Require,
}

/// Prints one line and flushes it: a launcher reading our piped stdout
/// must see each progress line as it is written. Rust's stdout is line
/// buffered today even into a pipe, but that is not promised (rust-lang
/// issue 60673 proposes block buffering off a console), so say it.
macro_rules! say {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, $($t)*);
        let _ = out.flush();
    }};
}

/// `victory warm --status`: `Ok(true)` if the cache is warm for now.
pub fn status(o: &Options) -> Result<bool> {
    let cfg = victory_core::Config::load()?;
    let dir = match &o.out {
        Some(d) => d.clone(),
        None => cfg.cache_subdir("pipelines")?,
    };
    let exe = std::env::current_exe().context("finding this program")?;
    let now = warm_stamp::identity(&exe);
    let stamp = warm_stamp::read(&dir);
    let st = warm_stamp::status_in(&dir, stamp.as_ref(), &now, o.require);
    say!("status       {}", if st.fresh { "fresh" } else { "stale" });
    for r in &st.reasons {
        say!("reason       {r}");
    }
    match &stamp {
        Some(s) => {
            let age = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
                .saturating_sub(s.written);
            say!(
                "stamp        {} (written {age} s ago; compute {}, core {}, lists {}, graphics {})",
                warm_stamp::path(&dir).display(),
                compute_said(&s.done),
                yes(s.done.core),
                yes(s.done.lists),
                graphics(s.done.graphics)
            );
        }
        None => say!("stamp        none at {}", warm_stamp::path(&dir).display()),
    }
    say!(
        "identity     {} (stamp {})",
        now.fingerprint(),
        stamp
            .as_ref()
            .map_or_else(|| "none".to_owned(), |s| s.identity.fingerprint())
    );
    for p in warm_stamp::PARTS {
        say!("now          {p} {}", now.get(p));
    }
    Ok(st.fresh)
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

/// The stamp's compute as said: all of it, what the game uses, or not.
fn compute_said(d: &Done) -> &'static str {
    match (d.compute, d.used) {
        (true, _) => "yes",
        (_, true) => "what is used",
        _ => "no",
    }
}

/// The stamp's `graphics` as said: `no`, or the book records primed.
fn graphics(g: Option<u32>) -> String {
    g.map_or_else(|| "no".to_owned(), |n| format!("{n} PSOs"))
}

pub fn run(o: Options) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let configured = cfg.cache_subdir("pipelines")?;
    let dir = o.out.clone().unwrap_or_else(|| configured.clone());
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // A running game saves its own pipeline records and cache beside ours.
    let games = running_games();
    if !games.is_empty() {
        if same_dir(&dir, &configured) && !o.force {
            bail!(
                "a game seems to be running ({}): it saves its own pipeline caches in {} beside ours. \
                 Stop it first, or warm another folder with --out",
                games.join(", "),
                dir.display()
            );
        }
        println!(
            "note         a game is running ({}); warming {} only",
            games.join(", "),
            dir.display()
        );
    }

    victory_gpu::shader_cache::use_shader_cache(cfg.cache_subdir("shaders")?);
    victory_gpu::pipeline::use_pipeline_cache(dir.clone());
    println!("pipelines    {}", dir.display());
    println!("translator   {}", victory_shader::TRANSLATOR_FINGERPRINT);

    run_vk(&o, &cfg, &dir)
}

/// The shipped graphics PSO book in `presets/shaders/` beside the exe: read by
/// `--all-graphics` (and library priming) beside the cache's own recorded
/// `vk-created.txt`, which holds only what this PC's runs created.
pub const SHIPPED_BOOK: &str = "pso-book-vk.txt.gz";

/// The shipped graphics PSO book beside `exe_dir` (`presets/shaders/`,
/// packed or unpacked), when present and non-empty.
pub fn shipped_book(exe_dir: &Path) -> Option<PathBuf> {
    let dir = exe_dir.join("presets").join("shaders");
    [SHIPPED_BOOK, SHIPPED_BOOK.trim_end_matches(".gz")]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// The lists to read: the `--list`s, else the runs' record. With
/// `--all-compute` the record and the list of what the game dispatched too,
/// where there are such (it needs neither). Then, with `--all-graphics`, the
/// PSO books ([`books_for`]) there are.
#[cfg(test)]
fn list_files(o: &Options, dir: &Path) -> Vec<PathBuf> {
    list_files_in(o, dir, None)
}

fn list_files_in(o: &Options, dir: &Path, exe_dir: Option<&Path>) -> Vec<PathBuf> {
    use victory_gpu::pipeline::vk_list;
    let ours = |name: &str| dir.join("vk").join(name);
    let mut files = o.lists.clone();
    let mut add = |file: PathBuf| {
        if file.is_file() && !files.iter().any(|f| same_dir(f, &file)) {
            files.push(file);
        }
    };
    if o.all_compute {
        add(ours(vk_list::RECORD_FILE));
        add(ours(vk_list::USED_FILE));
    }
    if o.all_graphics {
        books_for(dir, exe_dir).into_iter().for_each(&mut add);
    }
    if o.lists.is_empty() && !o.all_compute {
        // Named even where it is missing: the warm says so.
        files.insert(0, ours(vk_list::RECORD_FILE));
    }
    files
}

/// The PSO book in pipeline folder `dir`.
fn book_path(dir: &Path) -> PathBuf {
    dir.join("vk")
        .join(victory_gpu::pipeline::vk_list::CREATED_FILE)
}

/// The PSO books to read: the cache's own `vk-created.txt`, then the shipped
/// book beside `exe_dir`, each where it is and not empty (the queue takes a
/// record of both once). The cache path if there is neither.
///
/// Both, not the first there is: a short run records a short book, and with
/// that one alone a warm of "everything" left most of the game out.
fn books_for(dir: &Path, exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let recorded = book_path(dir);
    let own = std::fs::metadata(&recorded).is_ok_and(|m| m.is_file() && m.len() > 0);
    let mut books: Vec<PathBuf> = own.then(|| recorded.clone()).into_iter().collect();
    books.extend(exe_dir.and_then(shipped_book));
    if books.is_empty() {
        books.push(recorded);
    }
    books
}

/// The text of every one of `books` that reads, one after the other.
fn read_books(books: &[PathBuf]) -> Option<String> {
    let texts: Vec<String> = books
        .iter()
        .filter_map(|b| victory_gpu::pipeline::vk_list::read(b).ok())
        .collect();
    (!texts.is_empty()).then(|| texts.join("\n"))
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(
        || p.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// `victory warm --vk`: the queue (the lists, and with `--all-compute`
/// every compute shader of the archive), any containers it names that the
/// cache lacks taken from the shader archive, then every pipeline compiled
/// into the driver's cache, here or in child processes.
fn run_vk(o: &Options, cfg: &victory_core::Config, dir: &Path) -> Result<()> {
    use victory_gpu::pipeline::vk_list;
    let containers = dir.join(vk_list::CONTAINERS);
    std::fs::create_dir_all(&containers)
        .with_context(|| format!("creating {}", containers.display()))?;
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let books = books_for(dir, exe_dir.as_deref());
    let mut stock = vk_list::Stock::new(&containers);
    let mut lists = Vec::new();
    let mut wanted = std::collections::BTreeSet::new();
    for file in list_files_in(o, dir, exe_dir.as_deref()) {
        let text = vk_list::read(&file).with_context(|| format!("reading {}", file.display()))?;
        let records: Vec<String> = vk_list::records(&text).map(str::to_owned).collect();
        let hashes = vk_list::hashes(vk_list::records(&text));
        let missing = stock.missing(&hashes);
        say!(
            "vk list      {}: {} records, {} shaders, {} not in {}",
            file.display(),
            records.len(),
            hashes.len(),
            missing.len(),
            containers.display()
        );
        wanted.extend(missing);
        // Neither the book (the rest of the game's PSOs) nor the used list
        // (whose records are all in the core as they are) has a core.
        let used = vk_list::proves_use(&text);
        let named = |name: &str| same_dir(&file, &dir.join("vk").join(name));
        let is_book = books.iter().any(|b| same_dir(&file, b)) || named(vk_list::CREATED_FILE);
        let core = if is_book || named(vk_list::USED_FILE) {
            0
        } else {
            core_records(None, vk_list::core_marker(&text), records.len())
        };
        lists.push(queue::List {
            name: file_name(&file),
            records,
            core,
            used,
        });
    }
    let jobs = o.jobs.unwrap_or_else(cores);
    let mut compute = std::collections::BTreeSet::new();
    if !wanted.is_empty() || o.all_compute {
        let sources = shader_sources(o, cfg);
        if sources.is_empty() {
            if o.all_compute {
                bail!(
                    "--all-compute needs the game's shaders.rpf: set the game folder, or --rpf (and not --no-rpf)"
                );
            }
            say!(
                "vk archive   none found (set the game folder, or --rpf): {} shaders stay missing",
                wanted.len()
            );
        } else {
            let mut scan = |file: &Path, each: &mut dyn FnMut(&[u8])| scan_rpf(file, jobs, each);
            let found = queue::scan_sources(
                &sources,
                o.all_compute,
                &wanted,
                &containers,
                jobs.min(SAVERS),
                &mut scan,
                &|p, b| save_atomically(p, b),
                &|l| say!("{l}"),
            )?;
            if o.all_compute {
                say!(
                    "vk compute   {} compute shaders in the archive ({} new to {})",
                    found.compute.len(),
                    found.saved,
                    containers.display()
                );
            }
            let lacking = wanted.difference(&found.found).count();
            if lacking > 0 {
                say!("vk archive   {lacking} shaders found nowhere: their pipelines are skipped");
            }
            stock.added(&found.found);
            stock.added(&found.compute);
            compute = found.compute;
        }
    }
    let bad = queue::read_bad(dir);
    let size = |hash: &str| vk_list::container_bytes(&containers, hash);
    let mut q = queue::build(&lists, &compute, o.all_compute, &bad, o.core, &size);
    if o.journal {
        q.parts = o.parts.clone();
    }
    // A child's list is a queue already.
    if !o.journal && std::env::var("VICTORY_VK_WARM_PRIME").map_or(true, |v| v.trim() != "0") {
        q.plan_libraries(&|| read_books(&books), &bad);
    }
    if q.bad > 0 {
        say!(
            "vk bad       {} records left out: a child warm crashed or hung on them ({})",
            q.bad,
            queue::bad_path(dir).display()
        );
    }
    let records = q.records.iter().map(String::as_str);
    if o.all_compute || lists.len() > 1 {
        say!(
            "vk list      queue: {} records, {} shaders, {} compute added from the archive, {} repeats left out",
            q.records.len(),
            vk_list::hashes(records.clone()).len(),
            q.extra_compute,
            q.repeats
        );
    }
    if o.all_compute {
        let all = q.records.iter().filter(|r| r.starts_with("c\t")).count();
        say!(
            "vk compute   {} of {all} come first: {}",
            q.used_compute,
            if q.seen_used {
                "the game has dispatched them"
            } else {
                "no run has said yet which ones the game dispatches"
            }
        );
    }
    let check = vk_list::check(records, &mut stock);
    say!(
        "vk check     {} records: {} compute, {} graphics, {} created PSOs; {} unreadable, {} without a shader",
        check.records,
        check.compute,
        check.graphics,
        check.created,
        check.unreadable,
        check.without_container
    );
    if q.covered + q.libraries > 0 {
        say!(
            "vk libraries {} created PSOs left out (a drawn one's pipeline serves them); {} added for the drawn ones' programs",
            q.covered,
            q.libraries
        );
    }
    if o.all_graphics && check.created == 0 {
        say!(
            "vk book      no created PSOs recorded yet ({}): a run fills it",
            book_path(dir).display()
        );
    }
    if o.dry_run {
        return Ok(());
    }
    // Before the backend: its card query makes an instance of its own, and
    // the converter's revision is read without the device's part.
    let identity = (!o.no_stamp).then(|| {
        let exe = std::env::current_exe().unwrap_or_default();
        let now = warm_stamp::identity(&exe);
        warm_stamp::clear_of_another_driver(dir, &now);
        now
    });
    let names: Vec<String> = lists.iter().map(|l| l.name.clone()).collect();
    let stamp = |done: Done| {
        if let Some(id) = &identity {
            match warm_stamp::record(dir, id, &done, &names) {
                Ok(_) => say!(
                    "vk stamp     {} (compute {}, core {}, lists {}, graphics {})",
                    warm_stamp::path(dir).display(),
                    compute_said(&done),
                    yes(done.core),
                    yes(done.lists),
                    graphics(done.graphics)
                ),
                Err(e) => say!("vk stamp     not written: {e}"),
            }
        }
    };
    let has_lists = !lists.is_empty();
    // What the stamp may say once the core, or all, is made.
    let at_core = Done {
        compute: o.all_compute && q.compute_in_core,
        used: o.all_compute && q.used_in_core,
        core: has_lists,
        lists: false,
        graphics: None,
    };
    // `--all-graphics`: every book record (`p`) of the queue primed, or served
    // by a drawn one's pipeline.
    let created = q.records.iter().filter(|r| vk_list::is_created(r)).count();
    let book_records = created + q.covered;
    let at_end = Done {
        compute: o.all_compute,
        used: o.all_compute,
        core: has_lists,
        lists: has_lists,
        graphics: o
            .all_graphics
            .then(|| u32::try_from(book_records).unwrap_or(u32::MAX)),
    };
    let in_child = o.batch.map_or(o.all_compute || o.all_graphics, |n| n > 0);
    if in_child {
        return run_in_children(o, dir, &q, identity.as_ref(), &stamp, &at_core, &at_end);
    }
    let made = run_here(o, &q, &stamp, &at_core)?;
    if !made.stopped {
        stamp(at_end);
    }
    Ok(())
}

/// What [`run_here`] did.
struct Here {
    stopped: bool,
}

/// The queue warmed in this process (`--batch 0`).
fn run_here(o: &Options, q: &queue::Queue, stamp: &dyn Fn(Done), at_core: &Done) -> Result<Here> {
    let text = q.text();
    if let Some(j) = o.jobs {
        // SAFETY: set before any thread of ours reads the environment (the
        // backend is made on its first use, below).
        unsafe { std::env::set_var("VICTORY_VK_COMPILE_THREADS", j.to_string()) };
    } else if std::env::var_os("VICTORY_VK_COMPILE_THREADS").is_none() {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_VK_COMPILE_THREADS", cores().to_string()) };
    }
    let started = std::time::Instant::now();
    let total = q.records.len();
    let core = q.core;
    if core > 0 {
        say!(
            "vk core      the first {core} of {total} pipelines are the core: when they are made, the game can start"
        );
    }
    // The caller makes the file when it wants the warm to stop (and clears
    // any older one before it starts us).
    let stop_file = o.stop_file.clone();
    let stop = || stop_file.as_ref().is_some_and(|f| f.exists());
    let tell = |j| say!("{}", batch::journal_line(j));
    let ctl = victory_gpu::pipeline::WarmControl {
        journal: o.journal.then_some(&tell),
        stop: &stop,
        core,
        parts: &q.parts,
        made: &|m| {
            say!("{}", made_line(&m));
            if m.core_ready && m.saved_blob.is_some() {
                say!(
                    "vk core      ready: the first {} pipelines are made and saved ({:.1} s)",
                    m.core,
                    started.elapsed().as_secs_f64()
                );
                stamp(at_core.clone());
            }
        },
    };
    let said = victory_gpu::pipeline::warm_vk(
        &text,
        &|done, total, busy| {
            let elapsed = started.elapsed().as_secs_f64();
            let rate = done as f64 / elapsed.max(0.001);
            let left = total.saturating_sub(done) as f64 / rate.max(1e-9);
            say!(
                "vk warm      {done}/{total} asked or made, pool busy {busy} ({elapsed:.1} s, {rate:.1}/s, ~{left:.0} s left)"
            );
        },
        &ctl,
    )
    .context("victory warm --vk")?;
    say!("vk warm      {said}");
    Ok(Here {
        stopped: said.contains("stopped early"),
    })
}

/// The queue warmed in child processes ([`batch`]).
fn run_in_children(
    o: &Options,
    dir: &Path,
    q: &queue::Queue,
    identity: Option<&warm_stamp::Identity>,
    stamp: &dyn Fn(Done),
    at_core: &Done,
    at_end: &Done,
) -> Result<()> {
    use victory_gpu::pipeline::vk_list;
    let started = std::time::Instant::now();
    let total = q.records.len();
    if q.core > 0 {
        say!(
            "vk core      the first {} of {total} pipelines are the core: when they are made, the game can start",
            q.core
        );
    }
    let print = identity.map_or_else(String::new, warm_stamp::Identity::fingerprint);
    let containers = dir.join(vk_list::CONTAINERS);
    let work = q.work(&|hash| vk_list::container_bytes(&containers, hash));
    let plan = batch::Plan {
        queue: q,
        work: &work,
        dir,
        identity: &print,
        batch: o.batch.unwrap_or(0),
        hang: o.hang,
        jobs: o.jobs.unwrap_or_else(cores),
        stop_file: o.stop_file.as_deref(),
        out: o.out.as_deref(),
    };
    let last_said = std::cell::Cell::new(None::<std::time::Instant>);
    let last_made = std::cell::Cell::new(usize::MAX);
    let high_water = std::cell::Cell::new((0usize, 0usize));
    let start_from = std::cell::Cell::new(None::<usize>);
    let made = |n: usize, core: usize, share: f64| {
        let from = start_from.get().unwrap_or(n);
        start_from.set(Some(from));
        // Never go backwards if a child ended badly and its last records are
        // made again.
        let (n, core) = (n.max(high_water.get().0), core.max(high_water.get().1));
        high_water.set((n, core));
        // Every two seconds or so, and the end at once.
        let due = last_said
            .get()
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(2));
        let ended = n == total && last_made.get() != total;
        if !due && !ended {
            return;
        }
        last_made.set(n);
        last_said.set(Some(std::time::Instant::now()));
        let elapsed = started.elapsed().as_secs_f64();
        let made_here = n.saturating_sub(from);
        let rate = if made_here > 0 {
            made_here as f64 / elapsed.max(0.001)
        } else {
            0.0
        };
        // By the work, not the count: the costly pipelines come first.
        let left = if share > 0.0 {
            elapsed * (1.0 - share) / share
        } else {
            0.0
        };
        say!(
            "vk warm      {n}/{total} asked or made, pool busy 0 ({elapsed:.1} s, {rate:.1}/s, ~{left:.0} s left)"
        );
        say!(
            "{}",
            made_line(&victory_gpu::pipeline::WarmMade {
                made: n,
                total,
                core_made: core,
                core: q.core,
                core_ready: q.core > 0 && core >= q.core,
                saved_blob: None,
            })
        );
    };
    let core = || {
        say!(
            "vk core      ready: the first {} pipelines are made and saved ({:.1} s)",
            q.core,
            started.elapsed().as_secs_f64()
        );
        stamp(at_core.clone());
    };
    let end = batch::run(
        &plan,
        &batch::Hears {
            say: &|l| say!("{l}"),
            made: &made,
            core: &core,
        },
    )?;
    let stopped = if end.stopped {
        format!(
            "; stopped early at {}/{total} (what was made is kept)",
            end.done
        )
    } else {
        String::new()
    };
    say!(
        "vk warm      records {total} (broken 0), children {}, bad {}; {:.1} s{stopped}",
        end.children,
        end.bad,
        started.elapsed().as_secs_f64()
    );
    if !end.stopped && end.done >= total {
        stamp(at_end.clone());
    }
    Ok(())
}

/// The line the launcher reads the warm's real progress from: records made
/// (or refused) in the order of the list, and how many of the core.
pub fn made_line(m: &victory_gpu::pipeline::WarmMade) -> String {
    format!(
        "vk made      {}/{} made, core {}/{}",
        m.made, m.total, m.core_made, m.core
    )
}

/// The core's size: the flag, else the list's header, else half the list;
/// never more than the list.
pub fn core_records(flag: Option<usize>, header: Option<usize>, total: usize) -> usize {
    flag.or(header).unwrap_or(total / 2).min(total)
}

/// Where `victory warm --vk` looks for shaders its list names and the cache
/// lacks, in order: `--rpf` (default `shaders.rpf` in the game folder),
/// then the game folder's own programs (`*.exe`, `*.dll`: the title and
/// its libraries carry a few shaders of their own, e.g. the BVH builder's
/// compute shaders), small next to the archive. None with `--no-rpf`.
fn shader_sources(o: &Options, cfg: &victory_core::Config) -> Vec<PathBuf> {
    if o.no_rpf {
        return Vec::new();
    }
    let game = cfg.game_dir.as_deref();
    let mut out: Vec<PathBuf> = o
        .rpf
        .clone()
        .or_else(|| game.map(|d| d.join("shaders.rpf")))
        .into_iter()
        .collect();
    if let Some(dir) = game
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        let mut programs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe") || e.eq_ignore_ascii_case("dll"))
            })
            .filter(|p| {
                p.metadata()
                    .is_ok_and(|m| m.len() <= crate::shader::MAX_FILE)
            })
            .collect();
        programs.sort();
        out.extend(programs);
    }
    out.retain(|p| p.is_file());
    out
}

/// Threads that save an archive's containers. More are slower: the file
/// system makes and renames the files of one folder one after another.
const SAVERS: usize = 4;

/// Writes `bytes` to `path` through a temporary file beside it, so a
/// cancelled warm never leaves half a container.
pub(crate) fn save_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Calls `each` with every whole shader container in `rpf` (unpacked on
/// `jobs` threads, handed over on this one).
fn scan_rpf(rpf: &Path, jobs: usize, each: &mut dyn FnMut(&[u8])) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let data = std::fs::read(rpf).with_context(|| format!("reading {}", rpf.display()))?;
    let sources = crate::shader::sources(&data);
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(256);
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, sources.len().max(1)) {
            let tx = tx.clone();
            let (sources, next) = (&sources, &next);
            s.spawn(move || {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(bytes) = source.bytes() else {
                        continue;
                    };
                    if tx.send(whole_container(&bytes).to_vec()).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for bytes in rx {
            each(&bytes);
        }
    });
    Ok(())
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// A container found as is in a file runs to the file's end
/// (`shader::Source::Raw`): cut to the size its header gives.
fn whole_container(bytes: &[u8]) -> &[u8] {
    let size = bytes
        .get(24..28)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .unwrap_or(bytes.len());
    &bytes[..size.clamp(1, bytes.len())]
}

pub fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Processes that look like a running game: `*-diag.exe` builds and
/// `victory*.exe`, other than this one.
pub fn running_games() -> Vec<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    let me = std::process::id();
    let mut out = Vec::new();
    // SAFETY: a snapshot we close, read with an entry of the right size.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(snap, &mut entry) != 0;
        while more {
            let len = entry
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExeFile.len());
            let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
            let lower = name.to_ascii_lowercase();
            if entry.th32ProcessID != me
                && (lower.ends_with("-diag.exe") || lower.starts_with("victory"))
                && !lower.starts_with("victory-launcher")
            {
                out.push(format!("{name} ({})", entry.th32ProcessID));
            }
            more = Process32NextW(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }
    out
}

/// A folder of its own for a test, removed when dropped.
#[cfg(test)]
pub(crate) struct TestDir(PathBuf);

#[cfg(test)]
impl TestDir {
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(test)]
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
pub(crate) fn test_dir(tag: &str) -> TestDir {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "victory-warm-test-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    TestDir(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::pipeline::WarmMade;

    #[test]
    fn the_core_is_the_flag_then_the_header_then_half() {
        assert_eq!(core_records(Some(10), Some(20), 100), 10);
        assert_eq!(core_records(None, Some(20), 100), 20);
        assert_eq!(core_records(None, None, 101), 50);
        // Never past the list.
        assert_eq!(core_records(Some(500), None, 100), 100);
        assert_eq!(core_records(None, Some(500), 100), 100);
        assert_eq!(core_records(None, None, 0), 0);
    }

    fn options(all_compute: bool, all_graphics: bool, lists: &[&Path]) -> Options {
        Options {
            out: None,
            rpf: None,
            no_rpf: false,
            jobs: None,
            dry_run: false,
            force: false,
            lists: lists.iter().map(|l| l.to_path_buf()).collect(),
            stop_file: None,
            core: None,
            parts: Vec::new(),
            all_compute,
            all_graphics,
            batch: None,
            hang: Duration::from_secs(180),
            no_stamp: false,
            journal: false,
            status: false,
            require: Require::Compute,
        }
    }

    #[test]
    fn all_compute_reads_the_runs_lists_where_there_are_any() {
        let dir = test_dir("lists");
        let vk = dir.path().join("vk");
        std::fs::create_dir_all(&vk).unwrap();
        let [record, used, book, preset] =
            ["vk-warm.txt", "vk-used.txt", "vk-created.txt", "p.txt"].map(|n| vk.join(n));
        let files = |c, g, lists: &[&Path]| list_files(&options(c, g, lists), dir.path());
        // Nothing recorded yet: compute needs no list, a plain warm its record.
        assert!(files(true, true, &[]).is_empty());
        assert_eq!(files(false, false, &[]), std::slice::from_ref(&record));
        for f in [&record, &used, &book, &preset] {
            std::fs::write(f, "").unwrap();
        }
        let all = [record.clone(), used.clone()];
        assert_eq!(files(true, false, &[]), all);
        // After the lists asked for, and each once.
        let want = [preset.clone(), record.clone(), used.clone(), book.clone()];
        assert_eq!(files(true, true, &[&preset, &record]), want);
        assert_eq!(files(true, true, &[&preset]), want);
        // Without --all-compute only what is asked for.
        assert_eq!(
            files(false, false, &[&preset]),
            std::slice::from_ref(&preset)
        );
        assert_eq!(files(false, true, &[]), [record, book]);
    }

    #[test]
    fn all_graphics_reads_the_recorded_and_the_shipped_pso_book() {
        let cache = test_dir("book-cache");
        let exe = test_dir("book-exe");
        let vk = cache.path().join("vk");
        let presets = exe.path().join("presets").join("shaders");
        std::fs::create_dir_all(&vk).unwrap();
        std::fs::create_dir_all(&presets).unwrap();

        assert_eq!(shipped_book(exe.path()), None);
        assert!(
            list_files_in(&options(true, true, &[]), cache.path(), Some(exe.path())).is_empty()
        );

        let shipped = presets.join(SHIPPED_BOOK);
        std::fs::write(&shipped, b"p\tvertex:0123456789abcdef\n").unwrap();
        assert_eq!(shipped_book(exe.path()), Some(shipped.clone()));
        assert_eq!(
            list_files_in(&options(true, true, &[]), cache.path(), Some(exe.path())),
            vec![shipped.clone()]
        );

        // An empty record adds nothing; one of a short run comes first and
        // hides nothing of the shipped book.
        let recorded = vk.join("vk-created.txt");
        std::fs::write(&recorded, b"").unwrap();
        assert_eq!(
            list_files_in(&options(true, true, &[]), cache.path(), Some(exe.path())),
            vec![shipped.clone()]
        );
        std::fs::write(&recorded, b"p\tvertex:fedcba9876543210\n").unwrap();
        assert_eq!(
            list_files_in(&options(true, true, &[]), cache.path(), Some(exe.path())),
            vec![recorded.clone(), shipped.clone()]
        );
        // Without a shipped book, or `--all-graphics`, as ever.
        assert_eq!(
            list_files_in(&options(true, true, &[]), cache.path(), None),
            vec![recorded]
        );
        assert!(
            list_files_in(&options(true, false, &[]), cache.path(), Some(exe.path())).is_empty()
        );
    }

    /// The queue of a short recorded book and the shipped one: every record of
    /// both, each once.
    #[test]
    fn a_short_recorded_book_and_the_shipped_one_make_one_queue() {
        use victory_gpu::pipeline::vk_list;
        let cache = test_dir("books-cache");
        let exe = test_dir("books-exe");
        let vk = cache.path().join("vk");
        let presets = exe.path().join("presets").join("shaders");
        std::fs::create_dir_all(&vk).unwrap();
        std::fs::create_dir_all(&presets).unwrap();
        let p = |n: u32| format!("p\tvertex:{n:016x},pixel:{n:016x}\t00");
        let text = |ns: &[u32]| ns.iter().map(|&n| p(n) + "\n").collect::<String>();
        // (The unpacked name; no newline at its end.)
        let shipped = presets.join(SHIPPED_BOOK.trim_end_matches(".gz"));
        std::fs::write(shipped, text(&[1, 2, 3, 4]).trim_end()).unwrap();
        std::fs::write(vk.join(vk_list::CREATED_FILE), text(&[9, 3])).unwrap();

        let books = books_for(cache.path(), Some(exe.path()));
        let lists: Vec<queue::List> = books
            .iter()
            .map(|b| queue::List {
                name: file_name(b),
                records: vk_list::records(&vk_list::read(b).unwrap())
                    .map(str::to_owned)
                    .collect(),
                core: 0,
                used: false,
            })
            .collect();
        let none = std::collections::HashSet::new();
        let q = queue::build(&lists, &Default::default(), true, &none, None, &|_| 0);
        assert_eq!(q.records, [9, 3, 1, 2, 4].map(p));
        assert_eq!((q.core, q.repeats), (0, 1));
        // The libraries' source has both too.
        let both = read_books(&books).unwrap();
        assert_eq!(vk_list::records(&both).count(), 6);
        assert_eq!(read_books(&[vk.join("none.txt")]), None);
    }

    #[test]
    fn the_stamp_says_how_many_psos() {
        assert_eq!(graphics(None), "no");
        assert_eq!(graphics(Some(12)), "12 PSOs");
    }

    #[test]
    fn the_made_line_is_what_the_launcher_reads() {
        let m = WarmMade {
            made: 2840,
            total: 5585,
            core_made: 2793,
            core: 2793,
            core_ready: true,
            saved_blob: None,
        };
        assert_eq!(made_line(&m), "vk made      2840/5585 made, core 2793/2793");
    }
}
