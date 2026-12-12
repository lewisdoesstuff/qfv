//! Whether the shader cache is warm for the game as it will be started:
//! `victory warm --status` run with the very exe and environment Play uses
//! (the driver keys its cache by the exe's path, the translation by the
//! switches), on a thread of its own. Replaces "the blob file exists".

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// What the check found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Warm for this exe, these settings and this card.
    Fresh,
    /// Not: each reason in words.
    Stale(Vec<String>),
    /// The check could not say (an older victory.exe without `--status`,
    /// or it failed): treated as "not known", never as stale.
    Unknown(String),
}

impl Status {
    /// One line for the window.
    pub fn line(&self) -> String {
        match self {
            Status::Fresh => {
                "Shader cache: up to date for this victory.exe, these settings and this card".into()
            }
            Status::Stale(r) if r.is_empty() => "Shader cache: needs preparing".into(),
            Status::Stale(r) => format!("Shader cache: needs preparing: {}", r.join("; ")),
            Status::Unknown(why) => format!("Shader cache: not checked ({why})"),
        }
    }

    pub fn stale(&self) -> bool {
        matches!(self, Status::Stale(_))
    }
}

/// Reads `victory warm --status`'s answer: exit 0 fresh, 2 stale (its
/// `reason` lines), anything else unknown.
pub fn parse(code: Option<i32>, stdout: &str) -> Status {
    let first = stdout
        .lines()
        .find_map(|l| l.strip_prefix("status"))
        .map(str::trim);
    let reasons: Vec<String> = stdout
        .lines()
        .filter_map(|l| l.strip_prefix("reason"))
        .map(|r| r.trim().to_owned())
        .collect();
    match (code, first) {
        (Some(0), Some("fresh")) => Status::Fresh,
        (Some(2), Some("stale")) => Status::Stale(reasons),
        (Some(c), _) => Status::Unknown(format!("victory.exe answered {c}")),
        (None, _) => Status::Unknown("victory.exe ended without an answer".into()),
    }
}

/// What a check is for: the exe, its arguments and environment. A new key
/// asks for a new check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
}

/// The checks, one at a time on a thread: the last answer and the key it
/// was for.
#[derive(Default)]
pub struct Checker {
    last: Option<(Key, Status)>,
    running: Option<(Key, Receiver<Status>)>,
    /// A key seen changing, and since when (checks wait for settings to
    /// settle).
    pending: Option<(Key, Instant)>,
}

/// How long a key must stay before it is checked.
const SETTLE: Duration = Duration::from_millis(800);
/// The longest a check may take.
const LIMIT: Duration = Duration::from_secs(30);

impl Checker {
    /// The answer for `key`, if the last check was for it.
    pub fn status(&self, key: &Key) -> Option<&Status> {
        self.last.as_ref().filter(|(k, _)| k == key).map(|(_, s)| s)
    }

    /// The last answer, whatever it was for.
    pub fn last(&self) -> Option<&Status> {
        self.last.as_ref().map(|(_, s)| s)
    }

    pub fn running(&self) -> bool {
        self.running.is_some()
    }

    /// Forgets the answer (after a warm: the stamp changed).
    pub fn invalidate(&mut self) {
        self.last = None;
    }

    /// Takes a finished check's answer; starts one for `key` when it has
    /// none and has settled (`now`), or at once with `now_please`. `true`
    /// when an answer came in.
    pub fn tick(&mut self, key: &Key, now: Instant, now_please: bool) -> bool {
        let mut came = false;
        if let Some((k, rx)) = &self.running
            && let Ok(s) = rx.try_recv()
        {
            self.last = Some((k.clone(), s));
            self.running = None;
            came = true;
        }
        if self.running.is_some() || self.status(key).is_some() {
            return came;
        }
        let settled = match &self.pending {
            Some((k, at)) if k == key => now.duration_since(*at) >= SETTLE,
            _ => {
                self.pending = Some((key.clone(), now));
                false
            }
        };
        if settled || now_please {
            self.start(key.clone());
        }
        came
    }

    fn start(&mut self, key: Key) {
        let (tx, rx) = channel();
        let k = key.clone();
        let spawned = std::thread::Builder::new()
            .name("cache-check".into())
            .spawn(move || {
                let s = match crate::process::run_captured(&k.exe, &k.args, &k.env, &k.cwd, LIMIT) {
                    Ok((code, out)) => parse(code, &out),
                    Err(e) => Status::Unknown(e.to_string()),
                };
                let _ = tx.send(s);
            });
        match spawned {
            Ok(_) => self.running = Some((key, rx)),
            Err(e) => self.last = Some((key, Status::Unknown(e.to_string()))),
        }
    }
}

/// The key for `exe` run in its folder with `args` and `env`.
pub fn key(exe: &Path, args: Vec<String>, env: Vec<(String, String)>) -> Key {
    Key {
        cwd: exe.parent().map(Path::to_path_buf).unwrap_or_default(),
        exe: exe.to_path_buf(),
        args,
        env,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_parse() {
        assert_eq!(
            parse(Some(0), "status       fresh\nstamp        x\n"),
            Status::Fresh
        );
        let s = parse(
            Some(2),
            "status       stale\nreason       card changed (warmed for 'a', now 'b')\nreason       not every compute pipeline is warmed yet\nstamp        none\n",
        );
        assert_eq!(
            s,
            Status::Stale(vec![
                "card changed (warmed for 'a', now 'b')".into(),
                "not every compute pipeline is warmed yet".into()
            ])
        );
        assert!(s.stale());
        assert!(s.line().contains("card changed"));
        // An older exe: clap refuses --status (exit 2, no status line).
        assert!(matches!(
            parse(Some(2), "error: unexpected argument '--status'"),
            Status::Unknown(_)
        ));
        assert!(matches!(parse(Some(1), ""), Status::Unknown(_)));
        assert!(matches!(parse(None, ""), Status::Unknown(_)));
        assert!(!Status::Unknown("x".into()).stale());
        assert!(Status::Fresh.line().contains("up to date"));
    }

    #[test]
    fn a_check_waits_for_settings_to_settle() {
        let mut c = Checker::default();
        // A key whose exe does not exist: the check answers Unknown.
        let k = key(
            Path::new(r"Z:\no\such\victory.exe"),
            vec!["warm".into()],
            vec![],
        );
        let t0 = Instant::now();
        assert!(!c.tick(&k, t0, false));
        assert!(!c.running());
        // Still within the settle time: nothing started.
        assert!(!c.tick(&k, t0 + Duration::from_millis(100), false));
        assert!(!c.running());
        assert!(!c.tick(&k, t0 + SETTLE, false));
        assert!(c.running());
        let mut got = false;
        for _ in 0..500 {
            if c.tick(&k, Instant::now(), false) {
                got = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(got);
        assert!(matches!(c.status(&k), Some(Status::Unknown(_))));
        // Another key has no answer; the old one is still the last.
        let other = key(Path::new(r"Z:\other.exe"), vec![], vec![]);
        assert_eq!(c.status(&other), None);
        assert!(c.last().is_some());
        c.invalidate();
        assert_eq!(c.status(&k), None);
        // Asked at once: no settling.
        assert!(!c.tick(&k, Instant::now(), true));
        assert!(c.running());
    }
}
