//! A warm in child processes (`victory warm --batch N`, the default with
//! `--all-compute`): the queue is cut into batches of N records, and each
//! batch is warmed by a `victory warm` of its own, so a driver that crashes
//! or hangs on one pipeline costs that child, not the warm (trustno1
//! `warm.rs`: 40 pipelines a process, a 180 s hang limit and a skip list).
//!
//! A batch whose child fails (ends with an error, or makes nothing for the
//! hang limit) is cut in two and each half warmed again, down to the one
//! record that fails, which goes into `warm-bad.txt` and is left out from
//! then on. Each child saves the driver's blob when it ends, so what the
//! batches before made is kept whatever a later one does.
//!
//! The warm resumes: `warm-progress.txt` names the queue (the hash of its
//! records and of the stamp's identity) and how far into it the batches
//! have got, and a warm of the same queue starts there.
//!
//! This process opens no device: only the children do.

use std::collections::VecDeque;
use std::io::BufRead as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use super::queue::Queue;

/// The progress file, in the pipeline folder's `vk` folder.
pub const PROGRESS_FILE: &str = "warm-progress.txt";

/// What a batched warm is asked.
pub struct Plan<'a> {
    pub queue: &'a Queue,
    /// The pipeline folder (`--out` or the configured one).
    pub dir: &'a Path,
    /// The stamp identity's print: part of the queue's name, so a warm for
    /// another exe or card starts over.
    pub identity: &'a str,
    pub batch: usize,
    pub hang: Duration,
    pub jobs: Option<usize>,
    pub stop_file: Option<&'a Path>,
    /// `--out`, passed on to the children.
    pub out: Option<&'a Path>,
}

/// How a batched warm ended.
#[derive(Debug, Default)]
pub struct Ended {
    /// Records made (or refused, or found bad), from the queue's start.
    pub done: usize,
    pub stopped: bool,
    pub bad: usize,
    pub children: usize,
    pub core_ready: bool,
}

/// The queue's name in the progress file.
pub fn queue_hash(queue: &Queue, identity: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(identity.as_bytes());
    h.update(b"\n");
    h.update(&(queue.core as u64).to_le_bytes());
    for r in &queue.records {
        h.update(r.as_bytes());
        h.update(b"\n");
    }
    h.finalize().to_hex()[..16].to_owned()
}

/// How far a warm of the queue named `hash` got, from the progress file's
/// `text`; 0 for another queue.
pub fn resume_at(text: &str, hash: &str) -> usize {
    let mut queue = None;
    let mut done = 0;
    for line in text.lines() {
        match line.trim().split_once(' ') {
            Some(("queue", q)) => queue = Some(q.trim()),
            Some(("done", d)) => done = d.trim().parse().unwrap_or(0),
            _ => {}
        }
    }
    if queue == Some(hash) { done } else { 0 }
}

fn progress_path(dir: &Path) -> PathBuf {
    dir.join("vk").join(PROGRESS_FILE)
}

fn save_progress(dir: &Path, hash: &str, done: usize) {
    let _ = std::fs::write(progress_path(dir), format!("queue {hash}\ndone {done}\n"));
}

/// The batches still to warm from `from`, of `batch` records each.
pub fn batches(from: usize, total: usize, batch: usize) -> VecDeque<(usize, usize)> {
    let batch = batch.max(1);
    (from..total)
        .step_by(batch)
        .map(|a| (a, (a + batch).min(total)))
        .collect()
}

/// What became of one child.
#[derive(Debug, PartialEq, Eq)]
pub enum Child {
    /// It ended well: every record made, or stopped before (`stopped`).
    Ok { stopped: bool },
    /// It ended with an error or crashed.
    Failed(String),
    /// It made nothing for the hang limit and was ended.
    Hung,
}

/// Warms the queue's records from where an earlier warm of it got to, one
/// child per batch. `made` hears of every change (records made of the
/// queue, as `vk made` counts them); `core` once the queue's core is made
/// and saved.
pub fn run(p: &Plan, say: &dyn Fn(&str), made: &dyn Fn(usize), core: &dyn Fn()) -> Result<Ended> {
    let total = p.queue.records.len();
    let hash = queue_hash(p.queue, p.identity);
    let from = std::fs::read_to_string(progress_path(p.dir))
        .map(|t| resume_at(&t, &hash))
        .unwrap_or(0)
        .min(total);
    let mut end = Ended {
        done: from,
        ..Ended::default()
    };
    if from > 0 {
        say(&format!(
            "vk resume    an earlier warm of this queue made its first {from} of {total} records: going on from there"
        ));
    }
    let core_n = p.queue.core;
    let mut core_said = false;
    let mut check_core = |done: usize, end: &mut Ended| {
        if core_n > 0 && done >= core_n && !core_said {
            core_said = true;
            end.core_ready = true;
            core();
        }
    };
    check_core(from, &mut end);
    made(from);
    let exe = std::env::current_exe().context("finding this program")?;
    let list = p
        .dir
        .join("vk")
        .join(format!("warm-batch-{}.txt", std::process::id()));
    let mut todo = batches(from, total, p.batch);
    let n_batches = todo.len();
    let stop = || p.stop_file.is_some_and(Path::exists);
    while let Some((a, b)) = todo.pop_front() {
        if stop() {
            end.stopped = true;
            break;
        }
        end.children += 1;
        say(&format!(
            "vk batch     records {}..{} of {total} ({} in this child; {} batches of {} at the start)",
            a + 1,
            b,
            b - a,
            n_batches,
            p.batch
        ));
        let text: String = p.queue.records[a..b]
            .iter()
            .flat_map(|r| [r.as_str(), "\n"])
            .collect();
        std::fs::write(&list, text).with_context(|| format!("writing {}", list.display()))?;
        let child = run_child(p, &exe, &list, b - a, &mut |child_made| {
            made(a + child_made.min(b - a))
        })?;
        match child {
            Child::Ok { stopped } => {
                if stopped {
                    end.stopped = true;
                    break;
                }
                end.done = b;
            }
            Child::Failed(_) | Child::Hung if b - a > 1 => {
                let why = match &child {
                    Child::Hung => "hung".to_owned(),
                    Child::Failed(w) => w.clone(),
                    Child::Ok { .. } => unreachable!(),
                };
                let mid = a + (b - a) / 2;
                say(&format!(
                    "vk batch     the child for records {}..{b} {why}: warming each half again to find the record",
                    a + 1
                ));
                todo.push_front((mid, b));
                todo.push_front((a, mid));
                continue;
            }
            Child::Failed(why) => {
                let record = &p.queue.records[a];
                say(&format!(
                    "vk bad       record {} ({why}) is left out from now on: {}",
                    a + 1,
                    super::queue::bad_path(p.dir).display()
                ));
                let _ = super::queue::add_bad(p.dir, record, &format!("a child warm {why}"));
                end.bad += 1;
                end.done = b;
            }
            Child::Hung => {
                let record = &p.queue.records[a];
                say(&format!(
                    "vk bad       record {} (hung past {} s) is left out from now on: {}",
                    a + 1,
                    p.hang.as_secs(),
                    super::queue::bad_path(p.dir).display()
                ));
                let _ = super::queue::add_bad(
                    p.dir,
                    record,
                    &format!("a child warm made nothing for {} s", p.hang.as_secs()),
                );
                end.bad += 1;
                end.done = b;
            }
        }
        save_progress(p.dir, &hash, end.done);
        made(end.done);
        check_core(end.done, &mut end);
    }
    let _ = std::fs::remove_file(&list);
    Ok(end)
}

/// One child warm of `list`: its `vk made` counts go to `made`. Ended when
/// it makes nothing for the hang limit.
fn run_child(
    p: &Plan,
    exe: &Path,
    list: &Path,
    batch_len: usize,
    made: &mut dyn FnMut(usize),
) -> Result<Child> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "warm".into(),
        "--force".into(),
        "--no-rpf".into(),
        "--no-stamp".into(),
        "--batch".into(),
        "0".into(),
        "--core".into(),
        "0".into(),
        "--list".into(),
        list.into(),
    ];
    if let Some(j) = p.jobs {
        args.push("--jobs".into());
        args.push(j.to_string().into());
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
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    // Progress is a new made count, a new count of pipelines asked for (the
    // first pass translates before anything is made), or the pool's queue
    // moving (the optimised pipelines after the last is made).
    let mut last_made = None;
    let mut last_asked = None;
    let mut last_busy = None;
    let mut progress_at = Instant::now();
    let mut stopped = false;
    let outcome = loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(line) => {
                if let Some(m) = parse_made(&line) {
                    if last_made != Some(m) {
                        last_made = Some(m);
                        progress_at = Instant::now();
                        made(m);
                    }
                } else if let Some((a, busy)) = parse_asked(&line) {
                    if last_asked != Some(a) || last_busy != Some(busy) {
                        last_asked = Some(a);
                        last_busy = Some(busy);
                        progress_at = Instant::now();
                    }
                } else if line.starts_with("vk warm") && line.contains("stopped early") {
                    stopped = true;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                // Its output ended: it is ending.
                let status = child.wait().context("waiting for the child warm")?;
                // Everything made: done, whatever was asked after.
                let all = last_made.is_some_and(|m| m >= batch_len);
                break if status.success() {
                    Child::Ok {
                        stopped: !all && (stopped || p.stop_file.is_some_and(Path::exists)),
                    }
                } else {
                    Child::Failed(format!("ended with {status}"))
                };
            }
        }
        if progress_at.elapsed() > p.hang {
            let _ = child.kill();
            let _ = child.wait();
            break Child::Hung;
        }
    };
    let _ = reader.join();
    Ok(outcome)
}

/// The made count of a `vk made` line (`warm::made_line`).
pub fn parse_made(line: &str) -> Option<usize> {
    let rest = line.strip_prefix("vk made")?.trim_start();
    rest.split_once('/')?.0.trim().parse().ok()
}

/// The count and the pool's queue of a `vk warm <n>/<m> asked or made,
/// pool busy <b> (...)` tick.
pub fn parse_asked(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix("vk warm")?.trim_start();
    let (counts, rest) = rest.split_once(" asked or made, pool busy ")?;
    let n = counts.split_once('/')?.0.trim().parse().ok()?;
    let busy = rest
        .split_once(' ')
        .map_or(rest, |(b, _)| b)
        .trim()
        .parse()
        .ok()?;
    Some((n, busy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_cover_the_rest_of_the_queue() {
        assert_eq!(
            batches(0, 10, 4).into_iter().collect::<Vec<_>>(),
            vec![(0, 4), (4, 8), (8, 10)]
        );
        assert_eq!(
            batches(5, 10, 4).into_iter().collect::<Vec<_>>(),
            vec![(5, 9), (9, 10)]
        );
        assert!(batches(10, 10, 4).is_empty());
        // A batch of 0 is taken as 1.
        assert_eq!(batches(0, 2, 0).len(), 2);
    }

    #[test]
    fn a_warm_resumes_only_its_own_queue() {
        let q = Queue {
            records: vec!["c\tcompute:0000000000000001".into()],
            core: 1,
            ..Queue::default()
        };
        let h = queue_hash(&q, "id");
        assert_eq!(h.len(), 16);
        assert_ne!(h, queue_hash(&q, "another card"));
        let text = format!("queue {h}\ndone 1\n");
        assert_eq!(resume_at(&text, &h), 1);
        assert_eq!(resume_at(&text, "0000000000000000"), 0);
        assert_eq!(resume_at("", &h), 0);
    }

    #[test]
    fn made_lines_parse() {
        assert_eq!(parse_made("vk made      40/400 made, core 0/0"), Some(40));
        assert_eq!(parse_made("vk warm      40/400 asked or made"), None);
        assert_eq!(
            parse_asked("vk warm      40/400 asked or made, pool busy 3 (1.0 s, 1.0/s, ~1 s left)"),
            Some((40, 3))
        );
        assert_eq!(parse_asked("vk warm      records 4 (broken 0)"), None);
    }
}
