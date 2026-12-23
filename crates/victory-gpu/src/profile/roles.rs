//! The kinds of thread followed, and the profiler's switches.

use super::*;

// ---------------------------------------------------------------------
// The switches.
// ---------------------------------------------------------------------

/// The kinds of thread followed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    Submit,
    Record,
    Late,
    Wide,
    Pipelines,
    TitleMain,
    Busy,
}

impl Role {
    pub(super) const ALL: [Role; 7] = [
        Role::Submit,
        Role::Record,
        Role::Late,
        Role::Wide,
        Role::Pipelines,
        Role::TitleMain,
        Role::Busy,
    ];

    /// As `VICTORY_PROFILE_THREADS` and the stacks file name it.
    pub(super) fn name(self) -> &'static str {
        match self {
            Role::Submit => "submit",
            Role::Record => "record",
            Role::Late => "late-wait",
            Role::Wide => "wide",
            Role::Pipelines => "pipelines",
            Role::TitleMain => "title-main",
            Role::Busy => "busy",
        }
    }

    pub(super) fn says(self) -> &'static str {
        match self {
            Role::Submit => "SUBMITTING (threads that send lists to the card: Host::submit)",
            Role::Record => "RECORDING (threads that make list calls and do not submit)",
            Role::Late => "LATE WAIT (victory-late-wait: settles submissions sent ahead)",
            Role::Wide => "WIDE WORKERS (victory-wide-N: copies and compares of title memory)",
            Role::Pipelines => "PIPELINE WORKERS (victory-pipelines-N)",
            Role::TitleMain => "TITLE MAIN (title-main)",
            Role::Busy => "OTHER BUSY THREADS (the busiest threads with none of the roles above)",
        }
    }

    /// The role of a thread we named.
    pub(super) fn of_name(name: &str) -> Option<Role> {
        if name.starts_with("victory-pipelines-") {
            Some(Role::Pipelines)
        } else if name.starts_with("victory-wide-") {
            Some(Role::Wide)
        } else if name == "victory-late-wait" {
            Some(Role::Late)
        } else if name == "title-main" {
            Some(Role::TitleMain)
        } else {
            None
        }
    }
}

/// Frames kept of a stack at most (`VICTORY_PROFILE_DEPTH` asks for fewer).
pub(super) const MAX_DEPTH: usize = 96;

#[derive(Clone)]
pub(super) struct Config {
    /// Looks per second.
    pub(super) hz: u32,
    /// The report.
    pub(super) out: PathBuf,
    /// Seconds between reports.
    pub(super) every: f64,
    /// Seconds before the first look, and after how many more the last.
    pub(super) after: f64,
    pub(super) length: Option<f64>,
    /// Frames kept of a stack, from the innermost.
    pub(super) depth: usize,
    /// Bytes copied of a stack at most.
    pub(super) stack: usize,
    /// Threads followed at most, and of those the busy ones with no role.
    pub(super) most: usize,
    pub(super) busy: usize,
    /// The roles followed, by `Role as usize`.
    pub(super) roles: [bool; 7],
    /// Whether calls the compiler inlined are shown as frames of their own.
    pub(super) inline: bool,
    /// Whether a thread that used no cycles since the last look is taken
    /// to be where it was.
    pub(super) reuse: bool,
    /// The share of a thread's time it may stand still for our looks
    /// (0: no limit): a thread whose looks cost more is looked at less
    /// often.
    pub(super) budget: f64,
    /// Microseconds a tick is put off by at most, a different time each
    /// tick ([`Pace::wait`]).
    pub(super) jitter: u64,
    /// Frames at least this long (microseconds) go to the long report
    /// (`VICTORY_PROFILE_LONG_MS`; `None`: no split).
    pub(super) long_us: Option<u64>,
}

pub(super) fn env_number(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

impl Config {
    pub(super) fn new(hz: u32, out: PathBuf) -> Config {
        Config {
            hz,
            out,
            every: 30.0,
            after: 0.0,
            length: None,
            depth: 48,
            stack: 128 << 10,
            most: 24,
            busy: 6,
            roles: [true; 7],
            inline: true,
            reuse: true,
            budget: 0.03,
            jitter: 250,
            long_us: None,
        }
    }

    /// `VICTORY_PROFILE=1` and the switches beside it; `None` without it.
    pub(super) fn from_env() -> Option<Config> {
        if !std::env::var_os("VICTORY_PROFILE").is_some_and(|v| v == "1") {
            return None;
        }
        let out = std::env::var_os("VICTORY_PROFILE_OUT").map_or_else(
            || std::env::temp_dir().join(format!("victory_profile_{}.txt", std::process::id())),
            PathBuf::from,
        );
        let hz = env_number("VICTORY_PROFILE_HZ").map_or(1000.0, |v| v.clamp(1.0, 4000.0));
        let mut config = Config::new(hz as u32, out);
        let seconds = |name: &str, least: f64| env_number(name).map(|v| v.max(least));
        config.every = seconds("VICTORY_PROFILE_EVERY", 1.0).unwrap_or(config.every);
        config.after = seconds("VICTORY_PROFILE_AFTER", 0.0).unwrap_or(0.0);
        config.length = seconds("VICTORY_PROFILE_FOR", 1.0);
        let count = |name: &str, usual: usize, most: usize| {
            env_number(name).map_or(usual, |v| (v.max(0.0) as usize).min(most))
        };
        config.depth = count("VICTORY_PROFILE_DEPTH", config.depth, MAX_DEPTH).max(4);
        config.stack = count("VICTORY_PROFILE_STACK_KB", 128, 1024).max(4) << 10;
        config.most = count("VICTORY_PROFILE_MAX_THREADS", config.most, 64).max(1);
        config.busy = count("VICTORY_PROFILE_BUSY", config.busy, 32);
        config.inline = std::env::var_os("VICTORY_PROFILE_INLINE").is_none_or(|v| v != "0");
        config.reuse = std::env::var_os("VICTORY_PROFILE_REUSE").is_none_or(|v| v != "0");
        config.budget = env_number("VICTORY_PROFILE_BUDGET")
            .map_or(config.budget, |v| v.clamp(0.0, 100.0) / 100.0);
        config.jitter = count("VICTORY_PROFILE_JITTER_US", 250, 2000) as u64;
        config.long_us = env_number("VICTORY_PROFILE_LONG_MS")
            .filter(|&ms| ms > 0.0)
            .map(|ms| (ms * 1000.0) as u64);
        if let Ok(list) = std::env::var("VICTORY_PROFILE_THREADS") {
            let named: Vec<&str> = list.split(',').map(str::trim).collect();
            for role in Role::ALL {
                config.roles[role as usize] = named.contains(&role.name());
            }
        }
        Some(config)
    }
}
