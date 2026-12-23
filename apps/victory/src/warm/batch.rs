//! A warm in a child process (the default with `--all-compute` and
//! `--all-graphics`): the queue is made by a `victory warm` of its own, so a
//! driver that crashes or hangs on one pipeline costs that child, not the
//! warm (trustno1 `warm.rs`: a hang limit and a skip list).
//!
//! **One child for the whole queue** (`--batch N`: at most N records each).
//! Every child makes the device and has its own slow end, where a few threads
//! finish the last long compiles: a child per 512 records spent a third of a
//! full warm on that.
//!
//! **The journal.** The child says which record each of its threads is on
//! and which are saved ([`Journal`], [`journal_line`]). When it crashes or
//! hangs, what it had saved is kept, and only the records being made at that
//! moment are suspects: a child of one thread makes them again, one by one.
//! One that fails alone goes into `warm-bad.txt` and is left out from then on;
//! then the queue goes on. If all of them pass, the crash was not a
//! pipeline's (memory, most likely), and the next child gets half the threads.
//!
//! **Hung** is a child whose every record has been in the making for the
//! hang limit, or for four times the longest one so far where that is
//! longer: a slow PC is no hang ([`Watch::hung`]). A suspect gets twice that.
//!
//! **It resumes.** `warm-progress.txt` names every record made, for one exe,
//! card and environment (the stamp's identity), so a later warm makes what is
//! new on its lists and nothing else.
//!
//! This process opens no device: only the children do.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::WarmJournal as Journal;
use victory_gpu::pipeline::warm_stamp;

use super::queue::Queue;

/// The progress file, in the pipeline folder's `vk` folder.
pub const PROGRESS_FILE: &str = "warm-progress.txt";

/// Children in a row that may end badly with nothing saved and no record
/// being made (a device that cannot be made, a full disk) before the warm
/// gives up.
const BARREN: usize = 3;

/// What a warm in child processes is asked.
pub struct Plan<'a> {
    pub queue: &'a Queue,
    /// What each of its records costs, in any unit ([`Queue::work`]).
    pub work: &'a [f64],
    /// The pipeline folder (`--out` or the configured one).
    pub dir: &'a Path,
    /// The stamp identity's print: a warm for another exe or card starts
    /// over.
    pub identity: &'a str,
    /// Records a child makes at most (0: the whole queue).
    pub batch: usize,
    pub hang: Duration,
    pub jobs: usize,
    pub stop_file: Option<&'a Path>,
    /// `--out`, passed on to the children.
    pub out: Option<&'a Path>,
}

/// How the warm ended.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Ended {
    /// Records made (or refused, or found bad).
    pub done: usize,
    pub stopped: bool,
    pub bad: usize,
    pub children: usize,
}

/// What the caller hears.
pub struct Hears<'a> {
    pub say: &'a dyn Fn(&str),
    /// Records made of the queue, and of its core; and how much of the work
    /// there was at the start is done (0 to 1).
    pub made: &'a dyn Fn(usize, usize, f64),
    /// The core is made and saved.
    pub core: &'a dyn Fn(),
}

/// The records made for one identity, in `warm-progress.txt`: a line naming
/// the identity, then a digest a line, added as they are saved.
struct Progress {
    path: PathBuf,
    head: String,
    made: HashSet<u64>,
    /// The file holds this identity's records.
    ours: bool,
}

/// A record's name in the progress file.
fn digest(record: &str) -> u64 {
    let h = blake3::hash(record.as_bytes());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
}

impl Progress {
    /// Reads `dir`'s; nothing is made if the driver's cache is gone.
    fn read(dir: &Path, identity: &str) -> Progress {
        let path = dir.join("vk").join(PROGRESS_FILE);
        let name = blake3::hash(identity.as_bytes()).to_hex();
        let head = format!("made {}", &name[..16]);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut lines = text.lines();
        let ours = lines.next() == Some(head.as_str()) && warm_stamp::on_disk(dir).is_some();
        let made = lines
            .filter(|l| ours && l.len() == 16)
            .filter_map(|l| u64::from_str_radix(l, 16).ok())
            .collect();
        Progress {
            path,
            head,
            made,
            ours,
        }
    }

    fn has(&self, record: &str) -> bool {
        self.made.contains(&digest(record))
    }

    fn add<'r>(&mut self, records: impl Iterator<Item = &'r str>) -> std::io::Result<()> {
        // The line a killed warm left half written is ended first.
        let mut text = if self.ours {
            "\n".to_owned()
        } else {
            format!("{}\n", self.head)
        };
        for r in records {
            let d = digest(r);
            if self.made.insert(d) {
                text.push_str(&format!("{d:016x}\n"));
            }
        }
        let mut open = std::fs::OpenOptions::new();
        open.create(true);
        if self.ours {
            open.append(true);
        } else {
            open.write(true).truncate(true);
        }
        let mut f = open.open(&self.path)?;
        self.ours = true;
        f.write_all(text.as_bytes())
    }
}

/// How a child ended.
#[derive(Clone, Debug, PartialEq, Eq)]
enum How {
    /// Well: every record made, or stopped before (`stopped`).
    Ok { stopped: bool },
    /// With an error, or crashed.
    Failed(String),
    /// Every record it was on took past the hang limit; it was ended.
    Hung(Duration),
}

/// The records of one child.
#[derive(Debug, PartialEq, Eq)]
struct Batch {
    /// By their place in the queue.
    records: Vec<usize>,
    /// Suspects, made one by one.
    alone: bool,
}

impl Batch {
    /// How many of its records are of the queue's first `end`.
    fn before(&self, end: usize) -> usize {
        self.records.iter().filter(|&&r| r < end).count()
    }
}

/// What a child said it did, by place in its batch.
#[derive(Debug, PartialEq, Eq)]
struct Ran {
    how: How,
    /// In the order they ended; the first `saved` are on disk.
    ended: Vec<usize>,
    saved: usize,
    /// Being made when it ended.
    on: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Todo,
    /// Being made when a child crashed or hung.
    Suspect,
    /// Made (or refused) and saved, or left out as bad.
    Done,
}

fn done(state: &[State]) -> usize {
    state.iter().filter(|s| **s == State::Done).count()
}

/// The queue's state between children.
struct Todo {
    state: Vec<State>,
    batch: usize,
    jobs: usize,
    /// The suspects are those of a crash, and none has failed alone.
    crashed: bool,
    barren: usize,
}

impl Todo {
    fn new(state: Vec<State>, batch: usize, jobs: usize) -> Todo {
        Todo {
            state,
            batch: if batch == 0 { usize::MAX } else { batch },
            jobs: jobs.max(1),
            crashed: false,
            barren: 0,
        }
    }

    /// The next child's records: the suspects by themselves, then the rest
    /// in the queue's order.
    fn next(&self) -> Option<Batch> {
        let of = |state: State| -> Vec<usize> {
            let all = self.state.iter().enumerate();
            all.filter(|(_, s)| **s == state)
                .map(|(i, _)| i)
                .take(self.batch)
                .collect()
        };
        let suspects = of(State::Suspect);
        let alone = !suspects.is_empty();
        let records = if alone { suspects } else { of(State::Todo) };
        (!records.is_empty()).then_some(Batch { records, alone })
    }

    /// Takes in what a child did; the records it proved bad.
    fn settle(&mut self, batch: &Batch, ran: &Ran) -> Result<Vec<usize>> {
        let good = matches!(ran.how, How::Ok { .. });
        let kept = if good { ran.ended.len() } else { ran.saved };
        for &r in &ran.ended[..kept] {
            self.state[batch.records[r]] = State::Done;
        }
        if kept == 0 && ran.on.is_empty() {
            self.barren += 1;
            if self.barren >= BARREN {
                bail!(
                    "{BARREN} child warms in a row ended before they made anything (the last {})",
                    match &ran.how {
                        How::Ok { .. } => "with no error",
                        How::Failed(why) => why,
                        How::Hung(_) => "hung",
                    }
                );
            }
        } else {
            self.barren = 0;
        }
        if good {
            if batch.alone && self.crashed {
                // Each of them passed: it was not a pipeline's crash.
                self.crashed = false;
                self.jobs = (self.jobs / 2).max(1);
            }
            return Ok(Vec::new());
        }
        let on = ran.on.iter().map(|&r| batch.records[r]);
        if batch.alone {
            let bad: Vec<usize> = on.collect();
            for &r in &bad {
                self.state[r] = State::Done;
                self.crashed = false;
            }
            return Ok(bad);
        }
        for r in on {
            self.state[r] = State::Suspect;
        }
        self.crashed = matches!(ran.how, How::Failed(_));
        Ok(Vec::new())
    }
}

/// Makes the queue's records that no earlier warm made, in child processes.
pub fn run(p: &Plan, hears: &Hears) -> Result<Ended> {
    let vk_dir = p.dir.join("vk");
    std::fs::create_dir_all(&vk_dir).with_context(|| format!("creating {}", vk_dir.display()))?;
    let exe = std::env::current_exe().context("finding this program")?;
    let list = vk_dir.join(format!("warm-batch-{}.txt", std::process::id()));
    let ended = run_with(p, hears, &mut |batch, jobs, tell| {
        let records = || batch.records.iter().copied();
        let text: String = records()
            .flat_map(|r| [p.queue.records[r].as_str(), "\n"])
            .collect();
        std::fs::write(&list, text).with_context(|| format!("writing {}", list.display()))?;
        // The queue's core and parts, as this child's records have them.
        let core = batch.before(p.queue.core);
        let parts: Vec<usize> = p.queue.parts.iter().map(|&end| batch.before(end)).collect();
        run_child(p, &exe, &list, batch, (core, &parts), jobs, tell)
    });
    let _ = std::fs::remove_file(&list);
    ended
}

/// What a child tells as it runs: a record (by its place in the batch) that
/// ended, or that the first `n` that ended are saved now.
enum Told {
    Ended(usize),
    Saved(usize),
}

/// A child: what it is asked to make, on how many threads, and who hears.
type RunChild<'a> = dyn FnMut(&Batch, usize, &mut dyn FnMut(Told)) -> Result<Ran> + 'a;

fn run_with(p: &Plan, hears: &Hears, child: &mut RunChild) -> Result<Ended> {
    let (records, core_n) = (&p.queue.records, p.queue.core);
    let total = records.len();
    let mut progress = Progress::read(p.dir, p.identity);
    let state = records.iter().map(|r| match progress.has(r) {
        true => State::Done,
        false => State::Todo,
    });
    let mut todo = Todo::new(state.collect(), p.batch, p.jobs);
    let mut end = Ended::default();
    let from = done(&todo.state);
    if from > 0 {
        // The launcher reads this line ("made its first").
        (hears.say)(&format!(
            "vk resume    an earlier warm of this queue made its first {from} of {total} records: going on from there"
        ));
    }
    let mut core_said = core_n == 0;
    let mut say_core = |state: &[State]| {
        if !core_said && done(&state[..core_n]) == core_n {
            core_said = true;
            (hears.core)();
        }
    };
    say_core(&todo.state);
    let work = |state: &[State]| -> f64 {
        let all = state.iter().zip(p.work);
        all.filter(|(s, _)| **s == State::Done).map(|w| w.1).sum()
    };
    let work_from = work(&todo.state);
    let work_all = (p.work.iter().sum::<f64>() - work_from).max(f64::MIN_POSITIVE);
    let share = |work: f64| ((work - work_from) / work_all).clamp(0.0, 1.0);
    (hears.made)(from, done(&todo.state[..core_n]), 0.0);
    while let Some(batch) = todo.next() {
        if p.stop_file.is_some_and(Path::exists) {
            end.stopped = true;
            break;
        }
        end.children += 1;
        let jobs = if batch.alone { 1 } else { todo.jobs };
        (hears.say)(&format!(
            "vk batch     {} of {total} records in this child, {}",
            batch.records.len(),
            if batch.alone {
                "one by one: the last child ended on one of them".to_owned()
            } else {
                format!("{jobs} at a time")
            }
        ));
        let mut state = todo.state.clone();
        let (mut made, mut core) = (done(&state), done(&state[..core_n]));
        let mut worked = work(&state);
        let (mut ended, mut written) = (Vec::new(), 0);
        let ran = child(&batch, jobs, &mut |told| match told {
            Told::Ended(r) => {
                let r = batch.records[r];
                ended.push(r);
                made += 1;
                core += usize::from(r < core_n);
                worked += p.work.get(r).copied().unwrap_or(0.0);
                (hears.made)(made, core, share(worked));
            }
            // What is on disk is made, whatever comes after.
            Told::Saved(n) => {
                let new = &ended[written.min(n)..n];
                written = n;
                let _ = progress.add(new.iter().map(|&r| records[r].as_str()));
                for &r in new {
                    state[r] = State::Done;
                }
                say_core(&state);
            }
        })?;
        let bad = todo.settle(&batch, &ran)?;
        let batch_done = batch.records.iter().copied();
        let batch_done = batch_done.filter(|&r| todo.state[r] == State::Done);
        let _ = progress.add(batch_done.map(|r| records[r].as_str()));
        let why = match &ran.how {
            How::Ok { stopped } => {
                end.stopped = *stopped;
                None
            }
            How::Failed(why) => Some(why.clone()),
            How::Hung(limit) => Some(format!("hung past {} s", limit.as_secs())),
        };
        if let Some(why) = why {
            (hears.say)(&format!(
                "vk batch     the child {why}: {} records saved, {} were being made",
                ran.saved,
                ran.on.len()
            ));
            for &r in &bad {
                (hears.say)(&format!(
                    "vk bad       record {} ({why}) is left out from now on: {}",
                    r + 1,
                    super::queue::bad_path(p.dir).display()
                ));
                let _ = super::queue::add_bad(p.dir, &records[r], &format!("a child warm {why}"));
                end.bad += 1;
            }
        }
        (hears.made)(
            done(&todo.state),
            done(&todo.state[..core_n]),
            share(work(&todo.state)),
        );
        say_core(&todo.state);
        if end.stopped {
            break;
        }
    }
    end.done = done(&todo.state);
    // Stopped as the last record was saved: nothing was left out.
    end.stopped &= end.done < total;
    Ok(end)
}

/// A child as its lines tell it.
struct Watch {
    /// By thread: the record it is on, since when.
    on: HashMap<usize, (usize, Instant)>,
    ended: Vec<usize>,
    saved: usize,
    /// The longest a record took.
    longest: Duration,
    last_line: Instant,
    limit: Duration,
}

impl Watch {
    fn new(limit: Duration, now: Instant) -> Watch {
        Watch {
            on: HashMap::new(),
            ended: Vec::new(),
            saved: 0,
            longest: Duration::ZERO,
            last_line: now,
            limit,
        }
    }

    fn feed(&mut self, j: Journal, now: Instant) -> Option<Told> {
        self.last_line = now;
        match j {
            Journal::At { worker, record } => {
                let before = match record {
                    Some(r) => self.on.insert(worker, (r, now)),
                    None => self.on.remove(&worker),
                };
                let (r, since) = before?;
                self.longest = self.longest.max(now.duration_since(since));
                self.ended.push(r);
                Some(Told::Ended(r))
            }
            Journal::Saved(n) => {
                self.saved = n.min(self.ended.len());
                Some(Told::Saved(self.saved))
            }
        }
    }

    /// The hang limit, if the child is past it: every record it is on has
    /// been in the making for longer (none on one: it says nothing), and
    /// what it ended is saved, unless it says nothing about that either.
    fn hung(&self, now: Instant) -> Option<Duration> {
        let limit = self.limit.max(self.longest * 4);
        let quiet = now.duration_since(self.last_line);
        let ages = self
            .on
            .values()
            .map(|(_, since)| now.duration_since(*since));
        let stuck = ages.min().unwrap_or(quiet) > limit;
        (stuck && (self.saved == self.ended.len() || quiet > limit)).then_some(limit)
    }

    fn ran(self, how: How) -> Ran {
        let mut on: Vec<usize> = self.on.into_values().map(|(r, _)| r).collect();
        on.sort_unstable();
        Ran {
            how,
            ended: self.ended,
            saved: self.saved,
            on,
        }
    }
}

/// One child warm of `list` (`batch`'s records, the first `core` of them the
/// queue's core, and where its further `parts` end) on `jobs` threads. Ended
/// when it hangs.
fn run_child(
    p: &Plan,
    exe: &Path,
    list: &Path,
    batch: &Batch,
    (core, parts): (usize, &[usize]),
    jobs: usize,
    tell: &mut dyn FnMut(Told),
) -> Result<Ran> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "warm".into(),
        "--force".into(),
        "--no-rpf".into(),
        "--no-stamp".into(),
        "--journal".into(),
        "--batch".into(),
        "0".into(),
        "--core".into(),
        core.to_string().into(),
        "--jobs".into(),
        jobs.to_string().into(),
        "--list".into(),
        list.into(),
    ];
    if !parts.is_empty() {
        let ends: Vec<String> = parts.iter().map(usize::to_string).collect();
        args.push("--parts".into());
        args.push(ends.join(",").into());
    }
    if let Some(f) = p.stop_file {
        args.push("--stop-file".into());
        args.push(f.into());
    }
    if let Some(o) = p.out {
        args.push("--out".into());
        args.push(o.into());
    }
    let mut child = Command::new(exe)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("starting {}", exe.display()))?;
    let stdout = child.stdout.take().context("the child's output")?;
    let (tx, rx) = std::sync::mpsc::channel::<Journal>();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if parse_journal(&line).is_some_and(|j| tx.send(j).is_err()) {
                break;
            }
        }
    });
    let limit = if batch.alone { p.hang * 2 } else { p.hang };
    let mut watch = Watch::new(limit, Instant::now());
    let how = loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(j) => {
                if let Some(told) = watch.feed(j, Instant::now()) {
                    tell(told);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                // Its output ended: it is ending.
                let status = child.wait().context("waiting for the child warm")?;
                break if status.success() {
                    How::Ok {
                        stopped: watch.ended.len() < batch.records.len()
                            && p.stop_file.is_some_and(Path::exists),
                    }
                } else {
                    How::Failed(format!("ended with {status}"))
                };
            }
        }
        if let Some(limit) = watch.hung(Instant::now()) {
            let _ = child.kill();
            let _ = child.wait();
            break How::Hung(limit);
        }
    };
    let _ = reader.join();
    Ok(watch.ran(how))
}

/// A journal entry as the child prints it: `vk at <thread> <record or ->`,
/// `vk saved <n>`.
pub fn journal_line(j: Journal) -> String {
    match j {
        Journal::At {
            worker,
            record: Some(r),
        } => format!("vk at {worker} {r}"),
        Journal::At {
            worker,
            record: None,
        } => format!("vk at {worker} -"),
        Journal::Saved(n) => format!("vk saved {n}"),
    }
}

fn parse_journal(line: &str) -> Option<Journal> {
    if let Some(n) = line.strip_prefix("vk saved ") {
        return Some(Journal::Saved(n.parse().ok()?));
    }
    let (worker, record) = line.strip_prefix("vk at ")?.split_once(' ')?;
    Some(Journal::At {
        worker: worker.parse().ok()?,
        record: match record {
            "-" => None,
            r => Some(r.parse().ok()?),
        },
    })
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::super::queue::read_bad;
    use super::super::test_dir;
    use super::*;

    const LIMIT: Duration = Duration::from_secs(180);

    fn queue(n: usize, core: usize) -> Queue {
        Queue {
            records: (0..n).map(|i| format!("c\tcompute:{i:016x}")).collect(),
            core,
            ..Queue::default()
        }
    }

    /// A plan over `dir`, which gets a blob (the pipelines' file).
    fn plan<'a>(q: &'a Queue, dir: &'a Path) -> Plan<'a> {
        let vk = dir.join("vk");
        std::fs::create_dir_all(&vk).unwrap();
        std::fs::write(vk.join(warm_stamp::BLOB_FILE), b"blob").unwrap();
        Plan {
            queue: q,
            work: &[],
            dir,
            identity: "this exe",
            batch: 0,
            hang: LIMIT,
            jobs: 4,
            stop_file: None,
            out: None,
        }
    }

    /// What the fake driver does with a record.
    #[derive(Clone, Copy, PartialEq)]
    enum Does {
        Well,
        Crash,
        Hang,
        /// Only beside another.
        CrashInCompany,
    }

    #[test]
    fn a_resumed_child_has_the_queues_parts() {
        let batch = Batch {
            records: vec![1, 4, 5, 8, 20],
            alone: false,
        };
        // Core 0..5, then parts to 8, to 9 and the rest.
        assert_eq!([5, 8, 9].map(|end| batch.before(end)), [2, 3, 4]);
        assert_eq!((batch.before(0), batch.before(99)), (0, 5));
    }

    /// A child of the fake driver: `jobs` threads that start and end their
    /// records together, a save every 10 records.
    fn fake(
        batch: &Batch,
        jobs: usize,
        does: &dyn Fn(usize) -> Does,
        tell: &mut dyn FnMut(Told),
    ) -> Ran {
        let now = Instant::now();
        let mut w = Watch::new(LIMIT, now);
        let mut feed = |w: &mut Watch, j| {
            if let Some(told) = w.feed(j, now) {
                tell(told);
            }
        };
        for (group, chunk) in batch.records.chunks(jobs).enumerate() {
            for worker in 0..chunk.len() {
                let record = Some(group * jobs + worker);
                feed(&mut w, Journal::At { worker, record });
            }
            for &r in chunk {
                match does(r) {
                    Does::Crash => return w.ran(How::Failed("crashed".into())),
                    Does::Hang => return w.ran(How::Hung(LIMIT)),
                    Does::CrashInCompany if chunk.len() > 1 => {
                        return w.ran(How::Failed("crashed".into()));
                    }
                    _ => {}
                }
            }
            if w.ended.len() >= w.saved + 10 {
                let n = w.ended.len();
                feed(&mut w, Journal::Saved(n));
            }
        }
        for worker in 0..jobs {
            let record = None;
            feed(&mut w, Journal::At { worker, record });
        }
        let n = w.ended.len();
        feed(&mut w, Journal::Saved(n));
        w.ran(How::Ok { stopped: false })
    }

    /// The queue on the fake driver: how it ended, each child's record count
    /// and threads, and what was said.
    fn warm(p: &Plan, does: &dyn Fn(usize) -> Does) -> (Ended, Vec<(usize, usize)>, Vec<String>) {
        let children = RefCell::new(Vec::new());
        let said = RefCell::new(Vec::new());
        let last = RefCell::new((0, 0));
        let end = run_with(
            p,
            &Hears {
                say: &|l| said.borrow_mut().push(l.to_owned()),
                made: &|made, core, share| {
                    assert!(made <= p.queue.records.len() && core <= p.queue.core);
                    assert!((0.0..=1.0).contains(&share));
                    *last.borrow_mut() = (made, core);
                },
                core: &|| said.borrow_mut().push("core".into()),
            },
            &mut |batch, jobs, tell| {
                children.borrow_mut().push((batch.records.len(), jobs));
                Ok(fake(batch, jobs, does, tell))
            },
        )
        .unwrap();
        assert_eq!(*last.borrow(), (p.queue.records.len(), p.queue.core));
        (end, children.into_inner(), said.into_inner())
    }

    fn cores(said: &[String]) -> usize {
        said.iter().filter(|l| *l == "core").count()
    }

    #[test]
    fn one_child_makes_the_queue_and_a_later_warm_only_what_is_new() {
        let dir = test_dir("batch-one");
        let q = queue(100, 30);
        let (end, children, said) = warm(&plan(&q, dir.path()), &|_| Does::Well);
        assert_eq!((end.done, end.bad, end.stopped), (100, 0, false));
        assert_eq!(children, [(100, 4)]);
        assert_eq!(cores(&said), 1);
        // The same again: no child, and the core is ready at once.
        let (end, children, said) = warm(&plan(&q, dir.path()), &|_| Does::Well);
        assert_eq!((end.done, end.children), (100, 0));
        assert!(children.is_empty());
        assert_eq!(cores(&said), 1);
        assert!(said[0].contains("made its first 100 of 100 records"));
        // The lists grew: only the new records.
        let q = queue(107, 30);
        assert_eq!(warm(&plan(&q, dir.path()), &|_| Does::Well).1, [(7, 4)]);
        // Another exe, or none of them left: everything.
        let mut p = plan(&q, dir.path());
        p.identity = "that exe";
        assert_eq!(warm(&p, &|_| Does::Well).1, [(107, 4)]);
        std::fs::remove_file(dir.path().join("vk").join(warm_stamp::BLOB_FILE)).unwrap();
        assert_eq!(warm(&p, &|_| Does::Well).1, [(107, 4)]);
    }

    #[test]
    fn the_share_done_goes_by_the_work_not_the_count() {
        let dir = test_dir("batch-work");
        let q = queue(4, 0);
        let mut p = plan(&q, dir.path());
        // The first was made before: it counts for nothing.
        Progress::read(p.dir, p.identity)
            .add(q.records[..1].iter().map(String::as_str))
            .unwrap();
        (p.work, p.jobs) = (&[100.0, 6.0, 1.0, 1.0], 1);
        let shares = RefCell::new(Vec::new());
        let hears = Hears {
            say: &|_| {},
            made: &|n, _, share| shares.borrow_mut().push((n, share)),
            core: &|| {},
        };
        run_with(&p, &hears, &mut |batch, jobs, tell| {
            Ok(fake(batch, jobs, &|_| Does::Well, tell))
        })
        .unwrap();
        let said = shares.into_inner();
        assert_eq!(said, [(1, 0.0), (2, 0.75), (3, 0.875), (4, 1.0), (4, 1.0)]);
    }

    #[test]
    fn an_asked_batch_size_is_kept() {
        let dir = test_dir("batch-size");
        let q = queue(100, 0);
        let mut p = plan(&q, dir.path());
        p.batch = 40;
        let (end, children, _) = warm(&p, &|_| Does::Well);
        assert_eq!(children, [(40, 4), (40, 4), (20, 4)]);
        assert_eq!((end.done, end.children), (100, 3));
    }

    #[test]
    fn a_record_that_crashes_or_hangs_alone_is_left_out() {
        for does in [Does::Crash, Does::Hang] {
            let dir = test_dir("batch-bad");
            let q = queue(100, 50);
            let bad = |r| if r == 42 { does } else { Does::Well };
            let (end, children, said) = warm(&plan(&q, dir.path()), &bad);
            assert_eq!((end.done, end.bad), (100, 1));
            // 36 were saved. The four being made with it, one by one: two
            // pass unsaved, it fails; those two and the fourth pass. Then
            // the rest, on as many threads as before.
            assert_eq!(children, [(100, 4), (4, 1), (3, 1), (60, 4)]);
            assert_eq!(cores(&said), 1);
            let known = read_bad(dir.path());
            assert_eq!(known.len(), 1);
            assert!(known.contains(&q.records[42]));
        }
    }

    #[test]
    fn a_crash_no_record_causes_alone_costs_threads() {
        let dir = test_dir("batch-company");
        let q = queue(64, 0);
        let does = |r| match r {
            20 | 40 => Does::CrashInCompany,
            _ => Does::Well,
        };
        let (end, children, _) = warm(&plan(&q, dir.path()), &does);
        assert_eq!((end.done, end.bad), (64, 0));
        let jobs: Vec<usize> = children.iter().map(|c| c.1).collect();
        // 4 threads, its suspects alone, 2 threads, its suspects, 1 thread.
        assert_eq!(jobs, [4, 1, 2, 1, 1], "{children:?}");
        assert!(read_bad(dir.path()).is_empty());
    }

    #[test]
    fn children_that_make_nothing_end_the_warm() {
        let dir = test_dir("batch-barren");
        let q = queue(10, 0);
        let p = plan(&q, dir.path());
        let mut n = 0;
        let hears = Hears {
            say: &|_| {},
            made: &|_, _, _| {},
            core: &|| {},
        };
        let r = run_with(&p, &hears, &mut |_, _, _| {
            n += 1;
            Ok(Watch::new(LIMIT, Instant::now()).ran(How::Failed("no device".into())))
        });
        assert_eq!(n, BARREN);
        assert!(r.unwrap_err().to_string().contains("no device"));
        assert!(read_bad(dir.path()).is_empty());
    }

    #[test]
    fn a_slow_child_is_not_a_hung_one() {
        let t = Instant::now();
        let s = |n| t + Duration::from_secs(n);
        let at = |worker, record| Journal::At { worker, record };
        let mut w = Watch::new(LIMIT, t);
        // Nothing said since the start.
        assert_eq!(w.hung(s(180)), None);
        assert_eq!(w.hung(s(181)), Some(LIMIT));
        // One record long in the making while another thread goes on.
        w.feed(at(0, Some(0)), s(1));
        w.feed(at(1, Some(1)), s(1));
        w.feed(at(1, Some(2)), s(100));
        w.feed(Journal::Saved(1), s(280));
        // The one that ended took 99 s: four times that is the limit now.
        assert_eq!(w.hung(s(300)), None);
        assert_eq!(w.hung(s(497)), Some(Duration::from_secs(396)));
        // The other thread ends its last record: the first is alone, and the
        // child is ended as soon as what it made is saved.
        w.feed(at(1, None), s(140));
        assert_eq!(w.hung(s(398)), None);
        w.feed(Journal::Saved(2), s(390));
        assert_eq!(w.hung(s(398)), Some(Duration::from_secs(396)));
        let ran = w.ran(How::Hung(LIMIT));
        assert_eq!((ran.ended, ran.saved, ran.on), (vec![1, 2], 2, vec![0]));
    }

    #[test]
    fn the_journal_reads_back() {
        for j in [
            Journal::At {
                worker: 11,
                record: Some(89446),
            },
            Journal::At {
                worker: 0,
                record: None,
            },
            Journal::Saved(512),
        ] {
            assert_eq!(parse_journal(&journal_line(j)), Some(j));
        }
        assert_eq!(parse_journal("vk made      40/400 made, core 0/0"), None);
        assert_eq!(parse_journal("vk at x 3"), None);
    }

    #[test]
    fn a_half_written_progress_line_is_not_a_record() {
        let dir = test_dir("batch-progress");
        let q = queue(3, 0);
        let p = plan(&q, dir.path());
        let mut made = Progress::read(p.dir, p.identity);
        made.add(q.records[..1].iter().map(String::as_str)).unwrap();
        let path = dir.path().join("vk").join(PROGRESS_FILE);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str(&format!("{:016x}", digest(&q.records[1]))[..9]);
        std::fs::write(&path, text).unwrap();
        let mut made = Progress::read(p.dir, p.identity);
        assert_eq!(q.records.iter().filter(|r| made.has(r)).count(), 1);
        made.add(q.records[2..].iter().map(String::as_str)).unwrap();
        let made = Progress::read(p.dir, p.identity);
        assert!(made.has(&q.records[0]) && !made.has(&q.records[1]) && made.has(&q.records[2]));
    }
}
