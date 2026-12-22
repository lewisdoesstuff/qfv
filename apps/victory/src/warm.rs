//! `victory warm`: compiles the Vulkan pipelines the last runs recorded
//! (`vk/vk-warm.txt`, or `--list`s), and with `--all-compute` every compute
//! shader of the game's archive, into the driver's pipeline blob, with the
//! title not running (`victory_gpu::pipeline::warm_vk`); in child batches
//! (`--batch`, [`batch`]) that a driver crash or hang cannot end. When it
//! is done (or its core is) it writes the stamp `vk/warm-stamp.txt`, which
//! `--status` compares with now (`warm_stamp`).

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
    /// run's record), in order; none: the runs' record, unless
    /// `all_compute`.
    pub lists: Vec<PathBuf>,
    /// A file whose appearance asks the warm to stop where it is: what is
    /// made is saved, and the command ends normally (`victory-launcher`'s
    /// "Stop Warm & Play Now").
    pub stop_file: Option<PathBuf>,
    /// The number of records at the queue's start that are its core
    /// (default: the first list's core, and every compute pipeline the
    /// archive adds).
    pub core: Option<usize>,
    /// Every compute shader of the archive too (`--all-compute`).
    pub all_compute: bool,
    /// Every graphics PSO of the PSO book too (`--all-graphics`,
    /// `vk/vk-created.txt`): their shader libraries are primed.
    pub all_graphics: bool,
    /// Records a child process warms (0: all in this one). Default: 512
    /// with `--all-compute` or `--all-graphics` ([`book_batch`] for the
    /// book's records), else 0.
    pub batch: Option<usize>,
    /// A child that makes nothing for this long is ended, and its batch cut
    /// down to the record that hangs.
    pub hang: Duration,
    /// Writes no stamp (the children of a batched warm: their parent does).
    pub no_stamp: bool,
    /// Only says whether the blob is warm for this exe, environment and card
    /// (`--status`), with `require`.
    pub status: bool,
    pub require: Require,
}

/// Records a child warms by default with `--all-compute`.
pub const DEFAULT_BATCH: usize = 512;

/// PSO-book records (`p`) a child warms by default: each primes two shader
/// libraries (most of them shared, so quick), and every child loads the
/// driver's blob (1.5 GB) again, so a batch of 512 would reload it ~100
/// times over a book of 50-84k PSOs.
pub const DEFAULT_BOOK_BATCH: usize = 2000;

/// [`DEFAULT_BOOK_BATCH`], or `VICTORY_WARM_BOOK_BATCH` (at least 1).
pub fn book_batch(get: &dyn Fn(&str) -> Option<String>) -> usize {
    get("VICTORY_WARM_BOOK_BATCH")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_BOOK_BATCH)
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

/// `victory warm --status`: `Ok(true)` if the blob is warm for now.
pub fn status(o: &Options) -> Result<bool> {
    let cfg = victory_core::Config::load()?;
    let dir = match &o.out {
        Some(d) => d.clone(),
        None => cfg.cache_subdir("pipelines")?,
    };
    let exe = std::env::current_exe().context("finding this program")?;
    let now = warm_stamp::identity(&exe);
    let stamp = warm_stamp::read(&dir);
    let st = warm_stamp::status(stamp.as_ref(), &now, o.require);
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
                yes(s.done.compute),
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

/// The stamp's `graphics` as said: `no`, or the book records primed.
fn graphics(g: Option<u32>) -> String {
    g.map_or_else(|| "no".to_owned(), |n| format!("{n} PSOs"))
}

pub fn run(o: Options) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let configured = cfg.cache_subdir("pipelines")?;
    let dir = o.out.clone().unwrap_or_else(|| configured.clone());
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // A running game saves its own pipeline records and blob beside ours.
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

/// The lists to read: `--list`s, else the runs' record unless
/// `--all-compute` (which needs none); then, with `--all-graphics`, the PSO
/// book when there is one.
fn list_files(o: &Options, dir: &Path) -> Vec<PathBuf> {
    use victory_gpu::pipeline::vk_list;
    let mut files = if !o.lists.is_empty() || o.all_compute {
        o.lists.clone()
    } else {
        vec![dir.join("vk").join(vk_list::RECORD_FILE)]
    };
    let book = book_path(dir);
    if o.all_graphics && book.is_file() && !files.iter().any(|f| same_dir(f, &book)) {
        files.push(book);
    }
    files
}

/// The PSO book in pipeline folder `dir`.
fn book_path(dir: &Path) -> PathBuf {
    dir.join("vk")
        .join(victory_gpu::pipeline::vk_list::CREATED_FILE)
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
/// into the driver's blob, here or in child batches.
fn run_vk(o: &Options, cfg: &victory_core::Config, dir: &Path) -> Result<()> {
    use victory_gpu::pipeline::vk_list;
    let containers = dir.join(vk_list::CONTAINERS);
    std::fs::create_dir_all(&containers)
        .with_context(|| format!("creating {}", containers.display()))?;
    let mut lists = Vec::new();
    let mut wanted = std::collections::BTreeSet::new();
    for file in list_files(o, dir) {
        let text = vk_list::read(&file).with_context(|| format!("reading {}", file.display()))?;
        let records: Vec<String> = vk_list::records(&text).map(str::to_owned).collect();
        let missing = vk_list::missing(&text, &containers);
        say!(
            "vk list      {}: {} records, {} shaders, {} not in {}",
            file.display(),
            records.len(),
            vk_list::hashes(&text).len(),
            missing.len(),
            containers.display()
        );
        wanted.extend(missing);
        // The book is never a core: it is the rest of the game's PSOs.
        let core = if same_dir(&file, &book_path(dir)) {
            0
        } else {
            core_records(None, vk_list::core_marker(&text), records.len())
        };
        lists.push(queue::List {
            name: file_name(&file),
            records,
            core,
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
            compute = found.compute;
        }
    }
    let bad = queue::read_bad(dir);
    let q = queue::build(&lists, &compute, o.all_compute, &bad, o.core);
    if q.bad > 0 {
        say!(
            "vk bad       {} records left out: a child warm crashed or hung on them ({})",
            q.bad,
            queue::bad_path(dir).display()
        );
    }
    let text = q.text();
    if o.all_compute || lists.len() > 1 {
        say!(
            "vk list      queue: {} records, {} shaders, {} compute added from the archive, {} repeats left out",
            q.records.len(),
            vk_list::hashes(&text).len(),
            q.extra_compute,
            q.repeats
        );
    }
    let check = vk_list::check(&text, &containers);
    say!(
        "vk check     {} records: {} compute, {} graphics, {} created PSOs; {} unreadable, {} without a shader",
        check.records,
        check.compute,
        check.graphics,
        check.created,
        check.unreadable,
        check.without_container
    );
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
        warm_stamp::identity(&exe)
    });
    let names: Vec<String> = lists.iter().map(|l| l.name.clone()).collect();
    let stamp = |done: Done| {
        if let Some(id) = &identity {
            match warm_stamp::record(dir, id, &done, &names) {
                Ok(_) => say!(
                    "vk stamp     {} (compute {}, core {}, lists {}, graphics {})",
                    warm_stamp::path(dir).display(),
                    yes(done.compute),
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
        core: has_lists,
        lists: false,
        graphics: None,
    };
    // `--all-graphics`: every book record (`p`) of the queue primed.
    let book_records = q.records.iter().filter(|r| vk_list::is_created(r)).count();
    let at_end = Done {
        compute: o.all_compute,
        core: has_lists,
        lists: has_lists,
        graphics: o
            .all_graphics
            .then(|| u32::try_from(book_records).unwrap_or(u32::MAX)),
    };
    let batch = o.batch.unwrap_or(if o.all_compute || o.all_graphics {
        DEFAULT_BATCH
    } else {
        0
    });
    if batch > 0 {
        return run_batched(
            o,
            dir,
            &q,
            batch,
            identity.as_ref(),
            &stamp,
            &at_core,
            &at_end,
        );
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
    // SAFETY: set before any thread of ours reads the environment (the
    // backend is chosen on its first use, below).
    unsafe { std::env::set_var("VICTORY_BACKEND", "vk") };
    if std::env::var_os("VICTORY_VK_MONOLITHIC").is_none() {
        // SAFETY: as above; monolithic warm avoids GPL library retention
        // in VRAM and makes all warmed graphics pipelines LRU-evictable.
        unsafe { std::env::set_var("VICTORY_VK_MONOLITHIC", "1") };
    }
    if let Some(j) = o.jobs {
        // SAFETY: as above.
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
    let ctl = victory_gpu::pipeline::WarmControl {
        stop: &stop,
        core,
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

/// The queue warmed in child processes, `batch` records each ([`batch`]).
#[allow(clippy::too_many_arguments)]
fn run_batched(
    o: &Options,
    dir: &Path,
    q: &queue::Queue,
    batch: usize,
    identity: Option<&warm_stamp::Identity>,
    stamp: &dyn Fn(Done),
    at_core: &Done,
    at_end: &Done,
) -> Result<()> {
    let started = std::time::Instant::now();
    let total = q.records.len();
    if q.core > 0 {
        say!(
            "vk core      the first {} of {total} pipelines are the core: when they are made, the game can start",
            q.core
        );
    }
    let print = identity.map_or_else(String::new, warm_stamp::Identity::fingerprint);
    let plan = batch::Plan {
        queue: q,
        dir,
        identity: &print,
        batch,
        // An explicit --batch is for every record.
        book_batch: if o.batch.is_some() {
            batch
        } else {
            book_batch(&|k| std::env::var(k).ok())
        },
        hang: o.hang,
        jobs: o.jobs,
        stop_file: o.stop_file.as_deref(),
        out: o.out.as_deref(),
    };
    let last_said = std::cell::Cell::new(None::<std::time::Instant>);
    let last_made = std::cell::Cell::new(usize::MAX);
    let high_water = std::cell::Cell::new(0usize);
    let start_from = std::cell::Cell::new(None::<usize>);
    let made = |n: usize| {
        let clamped = n.min(total);
        let from = match start_from.get() {
            Some(f) => f,
            None => {
                start_from.set(Some(clamped));
                clamped
            }
        };
        // Never go backwards if a failed/hung batch is split and retried.
        let n = clamped.max(high_water.get());
        high_water.set(n);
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
        let left = if rate > 0.0 {
            total.saturating_sub(n) as f64 / rate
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
                core_made: n.min(q.core),
                core: q.core,
                core_ready: q.core > 0 && n >= q.core,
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
    let end = batch::run(&plan, &|l| say!("{l}"), &made, &core)?;
    let stopped = if end.stopped {
        format!(
            "; stopped early at {}/{total} (what was made is kept)",
            end.done
        )
    } else {
        String::new()
    };
    say!(
        "vk warm      records {total} (broken 0), batches {} of up to {batch}, bad {}; {:.1} s{stopped}",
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

/// Writes `bytes` to `path` through a temporary file beside it, so a
/// cancelled warm never leaves half a container.
fn save_atomically(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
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

    #[test]
    fn book_records_batch_bigger() {
        assert_eq!(book_batch(&|_| None), DEFAULT_BOOK_BATCH);
        assert_eq!(
            book_batch(&|k| (k == "VICTORY_WARM_BOOK_BATCH").then(|| " 500 ".into())),
            500
        );
        assert_eq!(
            book_batch(&|_| Some("0".into())),
            DEFAULT_BOOK_BATCH,
            "0 is no batch"
        );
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
