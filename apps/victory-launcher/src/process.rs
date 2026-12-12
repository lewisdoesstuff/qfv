//! `victory.exe` as a child: started without a console window, its output
//! streamed line by line to the window (and to a log file), stopped on
//! request.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// No console window for the child (`CREATE_NO_WINDOW`).
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// A started `victory.exe`.
pub struct Running {
    child: Child,
    /// Its output lines (stdout and stderr), as they come.
    pub lines: Receiver<String>,
    pub started: Instant,
    pub log: PathBuf,
    /// Tells a log-tailing thread to stop.
    done: Arc<AtomicBool>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
    }
}

/// Where the child's output goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Through pipes to the launcher (which copies it to the log). The
    /// child dies with the launcher's pipes: for a warm, stopped on exit.
    Pipe,
    /// Straight into the log file, which the launcher tails: a game keeps
    /// running, and logging, if the launcher closes.
    File,
}

/// What a child is started with.
pub struct Spec<'a> {
    pub exe: &'a Path,
    pub args: &'a [String],
    pub env: &'a [(String, String)],
    /// Its working folder (where `victory.toml` is).
    pub cwd: &'a Path,
    /// Every output line is also written here (replaced).
    pub log: PathBuf,
    pub output: Output,
}

/// Removes ANSI colour codes (the logger's, when it thinks it has a
/// terminal) and the line's trailing `\r`.
pub fn clean(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out.trim_end_matches('\r').to_owned()
}

/// `exe` with `args` in `cwd`, with only the switches of `env` (none left
/// over from the environment the launcher was started in), no console
/// window and no input.
fn command(exe: &Path, args: &[String], env: &[(String, String)], cwd: &Path) -> Command {
    let mut cmd = Command::new(exe);
    cmd.args(args).current_dir(cwd).stdin(Stdio::null());
    for (name, _) in std::env::vars_os() {
        if name
            .to_string_lossy()
            .to_ascii_uppercase()
            .starts_with("VICTORY_")
        {
            cmd.env_remove(name);
        }
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Runs `exe` as [`spawn`] would start it and waits for it, at most
/// `limit` (then it is ended): its exit code (None if it had none) and
/// its standard output. For short checks (`victory warm --status`).
pub fn run_captured(
    exe: &Path,
    args: &[String],
    env: &[(String, String)],
    cwd: &Path,
    limit: Duration,
) -> std::io::Result<(Option<i32>, String)> {
    let mut cmd = command(exe, args, env, cwd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = cmd.spawn()?;
    let mut out = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(o) = out.as_mut() {
            let _ = o.read_to_string(&mut text);
        }
        text
    });
    let started = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break Some(s);
        }
        if started.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let text = reader.join().unwrap_or_default();
    match status {
        Some(s) => Ok((s.code(), text)),
        None => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("{} did not answer in {} s", exe.display(), limit.as_secs()),
        )),
    }
}

/// Starts `spec`; `notify` is called after each line (to repaint).
pub fn spawn(spec: &Spec, notify: Arc<dyn Fn() + Send + Sync>) -> std::io::Result<Running> {
    if let Some(dir) = spec.log.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // The previous log stays one run (`*-previous.log`).
    if spec.log.is_file() {
        let name = spec
            .log
            .file_stem()
            .map(|s| s.to_string_lossy().replace("-latest", ""))
            .unwrap_or_default();
        let _ = std::fs::rename(
            &spec.log,
            spec.log.with_file_name(format!("{name}-previous.log")),
        );
    }
    let mut file = std::fs::File::create(&spec.log)?;
    let _ = writeln!(file, "# {} {}", spec.exe.display(), spec.args.join(" "));
    let mut cmd = command(spec.exe, spec.args, spec.env, spec.cwd);
    match spec.output {
        Output::Pipe => {
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        }
        Output::File => {
            cmd.stdout(file.try_clone()?).stderr(file.try_clone()?);
        }
    }
    let mut child = cmd.spawn()?;
    let (tx, rx) = channel();
    let done = Arc::new(AtomicBool::new(false));
    match spec.output {
        Output::Pipe => {
            let log = Arc::new(Mutex::new(file));
            if let Some(out) = child.stdout.take() {
                pump(out, tx.clone(), log.clone(), notify.clone());
            }
            if let Some(err) = child.stderr.take() {
                pump(err, tx, log, notify);
            }
        }
        Output::File => {
            drop(file);
            tail(spec.log.clone(), tx, done.clone(), notify);
        }
    }
    Ok(Running {
        child,
        lines: rx,
        started: Instant::now(),
        log: spec.log.clone(),
        done,
    })
}

/// Sends the lines appended to `path` until `done`.
fn tail(
    path: PathBuf,
    tx: Sender<String>,
    done: Arc<AtomicBool>,
    notify: Arc<dyn Fn() + Send + Sync>,
) {
    std::thread::spawn(move || {
        let Ok(mut f) = std::fs::File::open(&path) else {
            return;
        };
        let mut partial: Vec<u8> = Vec::new();
        let mut chunk = vec![0u8; 64 << 10];
        loop {
            let n = f.read(&mut chunk).unwrap_or(0);
            if n == 0 {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }
            partial.extend_from_slice(&chunk[..n]);
            let mut sent = false;
            while let Some(at) = partial.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = partial.drain(..=at).collect();
                if tx
                    .send(clean(&String::from_utf8_lossy(&line[..at])))
                    .is_err()
                {
                    return;
                }
                sent = true;
            }
            if sent {
                notify();
            }
        }
    });
}

fn pump(
    from: impl Read + Send + 'static,
    tx: Sender<String>,
    log: Arc<Mutex<std::fs::File>>,
    notify: Arc<dyn Fn() + Send + Sync>,
) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(from);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let line = clean(&String::from_utf8_lossy(&buf));
            if let Ok(mut f) = log.lock() {
                let _ = writeln!(f, "{line}");
            }
            if tx.send(line).is_err() {
                // The window stopped listening: keep draining into the log,
                // so the child never blocks on a full pipe.
                continue;
            }
            notify();
        }
    });
}

impl Running {
    /// Its exit status, once it has ended.
    pub fn finished(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    /// Ends it (TerminateProcess) and waits for it.
    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_colour_codes() {
        assert_eq!(
            clean("\u{1b}[2m2026\u{1b}[0m \u{1b}[32m INFO\u{1b}[0m vk: ok\r"),
            "2026  INFO vk: ok"
        );
        assert_eq!(clean("vk warm      1/2"), "vk warm      1/2");
    }

    /// A real child's lines arrive, in order, and land in the log.
    #[cfg(windows)]
    #[test]
    fn streams_a_childs_lines() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("logs").join("x-latest.log");
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(&log, "old\n").unwrap();
        let cmd = std::env::var_os("ComSpec")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows\System32\cmd.exe"));
        let args: Vec<String> = vec![
            "/d".into(),
            "/c".into(),
            "echo one& echo %VICTORY_T%& echo three 1>&2".into(),
        ];
        let env = vec![("VICTORY_T".to_owned(), "two".to_owned())];
        let mut r = spawn(
            &Spec {
                exe: &cmd,
                args: &args,
                env: &env,
                cwd: dir.path(),
                log: log.clone(),
                output: Output::Pipe,
            },
            Arc::new(|| {}),
        )
        .unwrap();
        let mut got: Vec<String> = Vec::new();
        while let Ok(l) = r.lines.recv() {
            got.push(l.trim().to_owned());
        }
        while r.finished().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        got.sort();
        assert_eq!(got, ["one", "three", "two"]);
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.contains("one") && text.contains("two"), "{text}");
        assert_eq!(
            std::fs::read_to_string(log.with_file_name("x-previous.log")).unwrap(),
            "old\n"
        );
    }

    /// A child writing to its log file: the launcher reads the lines back.
    #[cfg(windows)]
    #[test]
    fn tails_a_childs_log_file() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("game-latest.log");
        let cmd = std::env::var_os("ComSpec")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows\System32\cmd.exe"));
        let args: Vec<String> = vec![
            "/d".into(),
            "/c".into(),
            "echo alpha& echo beta 1>&2".into(),
        ];
        let mut r = spawn(
            &Spec {
                exe: &cmd,
                args: &args,
                env: &[],
                cwd: dir.path(),
                log: log.clone(),
                output: Output::File,
            },
            Arc::new(|| {}),
        )
        .unwrap();
        while r.finished().is_none() {
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut got: Vec<String> = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while got.len() < 3 && Instant::now() < deadline {
            if let Ok(l) = r.lines.recv_timeout(Duration::from_millis(100)) {
                got.push(l.trim().to_owned());
            }
        }
        assert!(got[0].starts_with("# "), "{got:?}");
        let mut rest = got[1..].to_vec();
        rest.sort();
        assert_eq!(rest, ["alpha", "beta"]);
    }
}
