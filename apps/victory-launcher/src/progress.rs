//! Reads `victory warm --vk`'s output lines into what the window shows.
//!
//! The lines (apps/victory/src/warm.rs):
//! - `vk list      <file>: <n> records, <n> shaders, <n> not in <dir>`
//! - `vk archive   reading <rpf>` / `vk archive   <n> of <n> shaders found ...`
//! - `vk check     <n> records: <c> compute, <g> graphics; <u> unreadable, <w> without a shader`
//! - `vk warm      <done>/<total> asked or made, pool busy <b> (<t> s, <r>/s, ~<eta> s left)`
//!   (every ~2 s; a first pass asks for every pipeline, a second waits for
//!   each to be made, so `done` starts again from 0)
//! - `vk made      <made>/<total> made, core <core made>/<core>` (every ~2 s: the
//!   pipelines really made, in the list's order; the first `core` of them are
//!   the ones worth playing on)
//! - `vk core      ready: ...` (once, when the core is made and saved)
//! - `vk warm      records ...` (the summary, last)
//!
//! and `victory translate --warm all` (apps/victory/src/translate.rs):
//! - `translate    found <n> shaders in <m> files...`
//! - `translate    <c> of the <n> shaders in <file> are the core (...)`
//! - `translate    <done>/<total> shaders (<n> new, <c> in the cache already, <f> do
//!   not translate) (<t> s, <r>/s, ~<eta> s left)` (every ~2 s)
//! - `translate    core ready: ...` (once, when the shaders most areas use are done)
//! - `warm-up      <asked> hashes asked, ...` (the summary, last)

/// One `asked or made` line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tick {
    pub done: usize,
    pub total: usize,
    pub busy: usize,
    pub elapsed_s: f64,
    pub rate: f64,
    pub eta_s: f64,
}

/// What a line said.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Tick(Tick),
    /// The list's record count.
    Listed(usize),
    /// Reading the shader archive.
    Archive,
    Checked {
        records: usize,
        usable: usize,
        compute: usize,
        graphics: usize,
        created: usize,
    },
    /// `vk book      no created PSOs recorded yet`
    NoPsoBook,
    /// `vk resume    an earlier warm of this queue made its first <from> of <total> records`
    Resumed {
        from: usize,
        total: usize,
    },
    /// The closing summary.
    Summary(String),
    /// `vk made`: pipelines made, of the list, and of its core.
    Made {
        made: usize,
        total: usize,
        core_made: usize,
        core: usize,
    },
    /// `vk core ... ready`.
    CoreReady,
    /// `translate <done>/<total> shaders`.
    Translated(TranslateTick),
    /// `translate <n> of the <m> shaders ... are the core`.
    TranslateCore(usize),
    /// `translate found <n> shaders`.
    TranslateFound(usize),
    /// `translate core ready`.
    TranslateCoreReady,
}

/// One `translate` progress line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TranslateTick {
    pub done: usize,
    pub total: usize,
    pub new: usize,
    pub cached: usize,
    pub failed: usize,
    pub elapsed_s: f64,
    pub rate: f64,
    pub eta_s: f64,
}

fn num<T: std::str::FromStr>(s: &str) -> Option<T> {
    s.trim().parse().ok()
}

/// Parses one line of the warm's output; `None` for any other line.
pub fn parse(line: &str) -> Option<Event> {
    let line = line.trim_end();
    if let Some(rest) = line.strip_prefix("vk made") {
        // `2840/5585 made, core 2793/2793`
        let (counts, core) = rest.trim_start().split_once(" made, core ")?;
        let (made, total) = counts.split_once('/')?;
        let (core_made, core) = core.split_once('/')?;
        return Some(Event::Made {
            made: num(made)?,
            total: num(total)?,
            core_made: num(core_made)?,
            core: num(core)?,
        });
    }
    if let Some(rest) = line.strip_prefix("vk core") {
        return rest
            .trim_start()
            .starts_with("ready:")
            .then_some(Event::CoreReady);
    }
    if let Some(rest) = line.strip_prefix("translate") {
        return parse_translate(rest.trim_start());
    }
    if let Some(rest) = line.strip_prefix("warm-up") {
        // The summary; the "<n> shaders so far" lines are no summary.
        let rest = rest.trim_start();
        return rest
            .contains(" hashes asked")
            .then(|| Event::Summary(rest.to_owned()));
    }
    if let Some(rest) = line.strip_prefix("vk warm") {
        let rest = rest.trim_start();
        if rest.starts_with("records ") {
            return Some(Event::Summary(rest.to_owned()));
        }
        let (counts, rest) = rest.split_once(" asked or made, pool busy ")?;
        let (done, total) = counts.split_once('/')?;
        let (busy, rest) = rest.split_once(" (")?;
        let rest = rest.strip_suffix(" s left)")?;
        let mut parts = rest.split(", ");
        let elapsed = parts.next()?.strip_suffix(" s")?;
        let rate = parts.next()?.strip_suffix("/s")?;
        let eta = parts.next()?.strip_prefix('~')?;
        return Some(Event::Tick(Tick {
            done: num(done)?,
            total: num(total)?,
            busy: num(busy)?,
            elapsed_s: num(elapsed)?,
            rate: num(rate)?,
            eta_s: num(eta)?,
        }));
    }
    if let Some(rest) = line.strip_prefix("vk list") {
        let (_, rest) = rest.rsplit_once(": ")?;
        let n = rest.split_once(" records")?.0;
        return Some(Event::Listed(num(n)?));
    }
    if line.starts_with("vk archive") {
        return Some(Event::Archive);
    }
    if let Some(rest) = line.strip_prefix("vk resume") {
        let (_, rest) = rest.split_once("made its first ")?;
        let (from, rest) = rest.split_once(" of ")?;
        let (total, _) = rest.split_once(" records")?;
        return Some(Event::Resumed {
            from: num(from)?,
            total: num(total)?,
        });
    }
    if let Some(rest) = line.strip_prefix("vk book") {
        return rest
            .contains("no created PSOs recorded yet")
            .then_some(Event::NoPsoBook);
    }
    if let Some(rest) = line.strip_prefix("vk check") {
        let (records, rest) = rest.trim_start().split_once(" records: ")?;
        let (compute, rest) = rest.split_once(" compute, ")?;
        let (graphics, after_g) = rest.split_once(" graphics")?;
        let created = after_g
            .strip_prefix(", ")
            .and_then(|s| s.split_once(" created PSOs"))
            .and_then(|(c, _)| num::<usize>(c))
            .unwrap_or(0);
        let (records, compute, graphics): (usize, usize, usize) =
            (num(records)?, num(compute)?, num(graphics)?);
        return Some(Event::Checked {
            records,
            usable: compute + graphics + created,
            compute,
            graphics,
            created,
        });
    }
    None
}

/// The part of a `translate` line after its label.
fn parse_translate(rest: &str) -> Option<Event> {
    if rest.starts_with("core ready:") {
        return Some(Event::TranslateCoreReady);
    }
    if let Some(n) = rest.strip_prefix("found ") {
        return Some(Event::TranslateFound(num(n.split_once(' ')?.0)?));
    }
    if rest.starts_with("stopping") {
        return None;
    }
    // `1000/26503 shaders (900 new, 80 in the cache already, 20 do not
    // translate) (50.0 s, 20.0/s, ~1275 s left)`
    if let Some((counts, rest)) = rest.split_once(" shaders (") {
        let (done, total) = counts.split_once('/')?;
        let (new, rest) = rest.split_once(" new, ")?;
        let (cached, rest) = rest.split_once(" in the cache already, ")?;
        let (failed, rest) = rest.split_once(" do not translate) (")?;
        let rest = rest.strip_suffix(" s left)")?;
        let mut parts = rest.split(", ");
        let elapsed = parts.next()?.strip_suffix(" s")?;
        let rate = parts.next()?.strip_suffix("/s")?;
        let eta = parts.next()?.strip_prefix('~')?;
        return Some(Event::Translated(TranslateTick {
            done: num(done)?,
            total: num(total)?,
            new: num(new)?,
            cached: num(cached)?,
            failed: num(failed)?,
            elapsed_s: num(elapsed)?,
            rate: num(rate)?,
            eta_s: num(eta)?,
        }));
    }
    // `5173 of the 26503 shaders in shaders.rpf are the core (...)`
    let (n, rest) = rest.split_once(" of the ")?;
    rest.contains(" are the core")
        .then(|| num(n).map(Event::TranslateCore))?
}

/// A warm's state as its lines arrive.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Warm {
    /// 1: asking for pipelines, 2: waiting for them to be made.
    pub pass: u8,
    pub last: Option<Tick>,
    pub listed: Option<usize>,
    pub usable: Option<usize>,
    pub reading_archive: bool,
    pub summary: Option<String>,
    /// The latest `vk made` line.
    pub made: Option<Made>,
    /// `vk core ... ready` was said.
    pub core_said: bool,
    /// Counts from `vk check`.
    pub checked: bool,
    pub compute: usize,
    pub graphics: usize,
    pub created: usize,
    /// `vk book      no created PSOs recorded yet` was printed.
    pub no_pso_book: bool,
    /// Records already completed before this resumed run started (`vk resume`).
    pub resumed_from: usize,
}

/// How many pipelines are made, of the list and of its core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    pub made: usize,
    pub total: usize,
    pub core_made: usize,
    pub core: usize,
}

impl Warm {
    pub fn feed(&mut self, line: &str) {
        match parse(line) {
            Some(Event::Made {
                made,
                total,
                core_made,
                core,
            }) => {
                // Keep counts monotonic if a child batch splits and retries.
                let (made, core_made) = match self.made {
                    Some(prev) if prev.total == total => {
                        (made.max(prev.made), core_made.max(prev.core_made))
                    }
                    _ => (made, core_made),
                };
                self.made = Some(Made {
                    made: made.min(total),
                    total,
                    core_made: core_made.min(core),
                    core,
                });
            }
            Some(Event::Resumed { from, .. }) => {
                self.resumed_from = from;
            }
            Some(Event::CoreReady) => self.core_said = true,
            Some(Event::Tick(t)) => {
                let restarted = self
                    .last
                    .is_some_and(|p| t.done < p.done || t.total != p.total);
                if self.pass == 0 {
                    self.pass = 1;
                } else if restarted && self.pass == 1 {
                    self.pass = 2;
                }
                self.reading_archive = false;
                self.last = Some(t);
            }
            Some(Event::Listed(n)) => self.listed = Some(n),
            Some(Event::Archive) => self.reading_archive = true,
            Some(Event::Checked {
                usable,
                compute,
                graphics,
                created,
                ..
            }) => {
                self.reading_archive = false;
                self.usable = Some(usable);
                self.checked = true;
                self.compute = compute;
                self.graphics = graphics;
                self.created = created;
            }
            Some(Event::NoPsoBook) => self.no_pso_book = true,
            Some(Event::Summary(s)) => self.summary = Some(s),
            _ => {}
        }
    }

    /// The core is made: the game can start with what is in the cache,
    /// and the rest of the warm only adds to it. (The warm saves its blob at
    /// that moment, so stopping it then loses nothing.)
    pub fn core_ready(&self) -> bool {
        self.summary.is_none()
            && (self.core_said
                || self
                    .made
                    .is_some_and(|m| m.core > 0 && m.core_made >= m.core))
    }

    /// Where the core ends on the bar, 0..1 (none before the first
    /// `vk made` line, or for a list without a core).
    pub fn core_mark(&self) -> Option<f32> {
        let m = self.made?;
        (m.core > 0 && m.total > 0).then(|| (m.core as f32 / m.total as f32).clamp(0.0, 1.0))
    }

    /// The bar's fill, 0..=1: the pipelines made, in the list's order (the
    /// first pass is the first half until the first `vk made` line).
    pub fn fraction(&self) -> f32 {
        if self.summary.is_some() {
            return 1.0;
        }
        if let Some(m) = self.made.filter(|m| m.total > 0) {
            return (m.made as f32 / m.total as f32).clamp(0.0, 1.0);
        }
        let Some(t) = self.last else { return 0.0 };
        let f = if t.total == 0 {
            1.0
        } else {
            (t.done as f32 / t.total as f32).clamp(0.0, 1.0)
        };
        match self.pass {
            2 => 0.5 + f * 0.5,
            _ => f * 0.5,
        }
    }

    /// Compile rate (pipelines/s) and estimated seconds remaining, measured
    /// from pipelines actually completed during this run (excluding any
    /// `resumed_from` records already finished before resume).
    pub fn rate_and_eta(&self) -> (Option<f64>, Option<f64>) {
        if let (Some(m), Some(t)) = (self.made, self.last) {
            let made_here = m.made.saturating_sub(self.resumed_from);
            if t.elapsed_s > 0.0 && made_here > 0 {
                let rate = made_here as f64 / t.elapsed_s;
                let left = m.total.saturating_sub(m.made) as f64 / rate;
                return (Some(rate), Some(left));
            }
            return (None, None);
        }
        match self.last {
            Some(t) if t.rate > 0.0 => (Some(t.rate), Some(t.eta_s)),
            _ => (None, None),
        }
    }

    /// One line for under the bar.
    pub fn status(&self) -> String {
        if let Some(s) = &self.summary {
            return format!("Done: {s}");
        }
        if self.reading_archive {
            return "Reading shaders.rpf...".into();
        }
        if let Some(m) = self.made {
            let left = self
                .rate_and_eta()
                .1
                .map(|s| format!(", ~{} left", eta(s)))
                .unwrap_or_default();
            if self.core_ready() {
                return format!(
                    "{} / {} — Core ready (you can launch now){left}",
                    group(m.made),
                    group(m.total)
                );
            }
            return format!(
                "Core: {} / {}  ·  Total: {} / {}{left}",
                group(m.core_made),
                group(m.core),
                group(m.made),
                group(m.total)
            );
        }
        match self.last {
            Some(t) => {
                let step = if self.pass == 2 {
                    "Step 2/2: compiling"
                } else {
                    "Step 1/2: translating & queueing"
                };
                format!(
                    "{step}  {} / {}  ({:.1}/s, ~{} left)",
                    t.done,
                    t.total,
                    t.rate,
                    eta(t.eta_s),
                )
            }
            None => match self.listed {
                Some(n) => format!("Preparing {n} pipelines..."),
                None => "Starting...".into(),
            },
        }
    }
}

/// A `victory translate --warm` run's state as its lines arrive.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Translate {
    pub found: Option<usize>,
    /// The shaders most areas use: translated first.
    pub core: Option<usize>,
    pub last: Option<TranslateTick>,
    pub core_ready: bool,
    pub summary: Option<String>,
}

impl Translate {
    pub fn feed(&mut self, line: &str) {
        match parse(line) {
            Some(Event::Translated(t)) => self.last = Some(t),
            Some(Event::TranslateFound(n)) => self.found = Some(n),
            Some(Event::TranslateCore(n)) => self.core = Some(n),
            Some(Event::TranslateCoreReady) => self.core_ready = true,
            Some(Event::Summary(s)) => self.summary = Some(s),
            _ => {}
        }
    }

    /// The most-used shaders are translated: the game can start, and the rest
    /// only spares it a hitch later.
    pub fn core_ready(&self) -> bool {
        self.summary.is_none() && self.core_ready
    }

    /// Where the core ends on the bar.
    pub fn core_mark(&self) -> Option<f32> {
        let total = self.last.map(|t| t.total).or(self.found)?;
        let core = self.core.filter(|&c| c > 0)?;
        (total > 0).then(|| (core as f32 / total as f32).clamp(0.0, 1.0))
    }

    pub fn fraction(&self) -> f32 {
        if self.summary.is_some() {
            return 1.0;
        }
        match self.last {
            Some(t) if t.total > 0 => (t.done as f32 / t.total as f32).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    pub fn status(&self) -> String {
        if let Some(s) = &self.summary {
            return format!("Done: {s}");
        }
        match self.last {
            Some(t) => {
                let ready = if self.core_ready {
                    " — Core ready (Play Now available)"
                } else {
                    ""
                };
                format!(
                    "Translated {} / {} ({} new, {} cached, {}/s, ~{} left){ready}",
                    group(t.done),
                    group(t.total),
                    group(t.new),
                    group(t.cached),
                    t.rate.round(),
                    eta(t.eta_s)
                )
            }
            None => match self.found {
                Some(n) => format!("Preparing {} shaders (most common first)...", group(n)),
                None => "Reading shaders.rpf...".into(),
            },
        }
    }
}

/// What the Shaders card is running or ran last.
#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    Warm(Warm),
    Translate(Translate),
}

impl Job {
    pub fn new(mode: crate::config::ShaderMode) -> Self {
        match mode {
            crate::config::ShaderMode::Warm | crate::config::ShaderMode::Full => {
                Job::Warm(Warm::default())
            }
            crate::config::ShaderMode::Translate => Job::Translate(Translate::default()),
        }
    }
    pub fn feed(&mut self, line: &str) {
        match self {
            Job::Warm(w) => w.feed(line),
            Job::Translate(t) => t.feed(line),
        }
    }
    pub fn fraction(&self) -> f32 {
        match self {
            Job::Warm(w) => w.fraction(),
            Job::Translate(t) => t.fraction(),
        }
    }
    pub fn status(&self) -> String {
        match self {
            Job::Warm(w) => w.status(),
            Job::Translate(t) => t.status(),
        }
    }
    pub fn core_ready(&self) -> bool {
        match self {
            Job::Warm(w) => w.core_ready(),
            Job::Translate(t) => t.core_ready(),
        }
    }
    pub fn core_mark(&self) -> Option<f32> {
        match self {
            Job::Warm(w) => w.core_mark(),
            Job::Translate(t) => t.core_mark(),
        }
    }
    pub fn summary(&self) -> Option<&str> {
        match self {
            Job::Warm(w) => w.summary.as_deref(),
            Job::Translate(t) => t.summary.as_deref(),
        }
    }
    /// True when a warm checked its queue and found only compute pipelines
    /// (zero graphics records and zero saved PSO book entries).
    pub fn compute_only_no_psos(&self) -> bool {
        match self {
            Job::Warm(w) => {
                (w.checked && w.compute > 0 && w.graphics == 0 && w.created == 0)
                    || (w.no_pso_book && w.graphics == 0 && w.created == 0)
            }
            Job::Translate(_) => false,
        }
    }

    /// Whether it has begun (its bar is not just starting up).
    pub fn started(&self) -> bool {
        match self {
            Job::Warm(w) => w.last.is_some() || w.made.is_some(),
            Job::Translate(t) => t.last.is_some(),
        }
    }
}

/// `5,173`-style thousands.
pub fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// `~3 min 20 s`.
pub fn eta(s: f64) -> String {
    if !s.is_finite() || s > 360_000.0 {
        return "?".into();
    }
    let s = s.round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} min", s / 3600, (s % 3600) / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_progress_line() {
        assert_eq!(
            parse(
                "vk warm      1234/5173 asked or made, pool busy 37 (61.5 s, 20.1/s, ~196 s left)"
            ),
            Some(Event::Tick(Tick {
                done: 1234,
                total: 5173,
                busy: 37,
                elapsed_s: 61.5,
                rate: 20.1,
                eta_s: 196.0,
            }))
        );
        assert!(matches!(
            parse("vk warm      records 5173 (broken 0), asked: compute 1 graphics 2"),
            Some(Event::Summary(s)) if s.starts_with("records 5173")
        ));
        assert_eq!(
            parse(
                r"vk list      C:\p\intro canal.txt.gz: 5173 records, 4910 shaders, 0 not in D:\c"
            ),
            Some(Event::Listed(5173))
        );
        assert_eq!(
            parse(
                "vk check     5173 records: 1500 compute, 3673 graphics; 0 unreadable, 0 without a shader"
            ),
            Some(Event::Checked {
                records: 5173,
                usable: 5173,
                compute: 1500,
                graphics: 3673,
                created: 0,
            })
        );
        assert_eq!(
            parse(
                "vk check     2400 records: 2400 compute, 0 graphics, 0 created PSOs; 0 unreadable, 0 without a shader"
            ),
            Some(Event::Checked {
                records: 2400,
                usable: 2400,
                compute: 2400,
                graphics: 0,
                created: 0,
            })
        );
        assert_eq!(
            parse(
                "vk book      no created PSOs recorded yet (C:\\cache\\vk-created.txt): a run fills it"
            ),
            Some(Event::NoPsoBook)
        );
        let mut compute_only = Job::new(crate::config::ShaderMode::Full);
        compute_only.feed(
            "vk check     2400 records: 2400 compute, 0 graphics, 0 created PSOs; 0 unreadable, 0 without a shader",
        );
        assert!(compute_only.compute_only_no_psos());
        let mut with_psos = Job::new(crate::config::ShaderMode::Full);
        with_psos.feed(
            "vk check     52400 records: 2400 compute, 0 graphics, 50000 created PSOs; 0 unreadable, 0 without a shader",
        );
        assert!(!with_psos.compute_only_no_psos());
        assert_eq!(
            parse("vk archive   reading D:\\g\\shaders.rpf"),
            Some(Event::Archive)
        );
        for other in [
            "",
            "pipelines    D:\\cache\\pipelines",
            "vk warm      12/x asked or made, pool busy 1 (1 s, 1/s, ~1 s left)",
            "2026-12-09T10:00:00Z INFO vk: something",
        ] {
            assert_eq!(parse(other), None, "{other:?}");
        }
    }

    #[test]
    fn follows_both_passes() {
        let mut w = Warm::default();
        assert_eq!(w.fraction(), 0.0);
        w.feed("vk list      l.txt: 100 records, 80 shaders, 80 not in c");
        assert_eq!(w.listed, Some(100));
        w.feed("vk archive   reading g/shaders.rpf");
        assert!(w.status().contains("shaders.rpf"));
        w.feed(
            "vk check     100 records: 40 compute, 58 graphics; 1 unreadable, 1 without a shader",
        );
        assert_eq!(w.usable, Some(98));
        w.feed("vk warm      50/100 asked or made, pool busy 3 (5.0 s, 10.0/s, ~5 s left)");
        assert_eq!(w.pass, 1);
        assert!((w.fraction() - 0.25).abs() < 1e-6);
        w.feed("vk warm      100/100 asked or made, pool busy 30 (10.0 s, 10.0/s, ~0 s left)");
        assert_eq!(w.pass, 1);
        // The second pass counts made pipelines out of those asked.
        w.feed("vk warm      10/98 asked or made, pool busy 20 (12.0 s, 0.8/s, ~110 s left)");
        assert_eq!(w.pass, 2);
        assert!(w.fraction() > 0.5 && w.fraction() < 0.6);
        assert!(w.status().starts_with("Step 2/2"));
        w.feed("vk warm      98/98 asked or made, pool busy 0 (20.0 s, 4.9/s, ~0 s left)");
        assert_eq!(w.pass, 2);
        assert_eq!(w.fraction(), 1.0);
        w.feed("vk warm      records 100 (broken 2), asked: compute 40 graphics 58, refused 0, failed 0; blob 120 MB; 21.0 s");
        assert!(w.status().starts_with("Done: records 100"));
    }

    #[test]
    fn eta_reads_well() {
        assert_eq!(eta(4.4), "4 s");
        assert_eq!(eta(200.0), "3 min 20 s");
        assert_eq!(eta(3725.0), "1 h 02 min");
        assert_eq!(eta(f64::INFINITY), "?");
    }

    #[test]
    fn reads_the_real_progress_and_the_core() {
        assert_eq!(
            parse("vk made      2840/5585 made, core 2793/2793"),
            Some(Event::Made {
                made: 2840,
                total: 5585,
                core_made: 2793,
                core: 2793
            })
        );
        assert_eq!(
            parse("vk core      ready: the first 2793 pipelines are made and saved (310.2 s)"),
            Some(Event::CoreReady)
        );
        // The announcement before the warm starts is no event.
        assert_eq!(
            parse(
                "vk core      the first 2793 of 5585 pipelines are the core: when they are made, the game can start"
            ),
            None
        );
        assert_eq!(parse("vk made      x/5585 made, core 1/2"), None);
    }

    #[test]
    fn the_core_threshold_enables_launch_now() {
        let mut w = Warm::default();
        assert!(!w.core_ready());
        assert_eq!(w.core_mark(), None);
        w.feed("vk list      l.txt: 5585 records, 4000 shaders, 0 not in c");
        w.feed("vk warm      100/5585 asked or made, pool busy 3 (5.0 s, 10.0/s, ~5 s left)");
        w.feed("vk made      1000/5585 made, core 1000/2793");
        assert!(!w.core_ready());
        assert!((w.fraction() - 1000.0 / 5585.0).abs() < 1e-6);
        assert!((w.core_mark().unwrap() - 2793.0 / 5585.0).abs() < 1e-6);
        assert!(w.status().starts_with("Core: 1,000 / 2,793"));
        // One short of the core: not yet.
        w.feed("vk made      2792/5585 made, core 2792/2793");
        assert!(!w.core_ready());
        // The core is made: the milestone message, and the rest still counts.
        w.feed("vk made      2840/5585 made, core 2793/2793");
        assert!(w.core_ready());
        assert!(
            w.status()
                .starts_with("2,840 / 5,585 — Core ready (you can launch now)"),
            "{}",
            w.status()
        );
        // The warm's own announcement counts too (the line may come first).
        let mut v = Warm::default();
        v.feed("vk core      ready: the first 2793 pipelines are made and saved (310.2 s)");
        assert!(v.core_ready());
        // Done: nothing left to stop.
        w.feed("vk warm      records 5585 (broken 0), asked: compute 2734 graphics 2851, refused 0, failed 0; blob 120 MB; 21.0 s");
        assert!(!w.core_ready());
        assert_eq!(w.fraction(), 1.0);
        // A list with no core never offers it.
        let mut n = Warm::default();
        n.feed("vk made      10/100 made, core 0/0");
        assert!(!n.core_ready());
        assert_eq!(n.core_mark(), None);
        // Batch retry / bisection cannot move the made count backwards.
        n.feed("vk made      40/100 made, core 0/0");
        n.feed("vk made      12/100 made, core 0/0");
        assert_eq!(n.made.unwrap().made, 40);
        // Resumed runs compute rate and ETA from work done in this run, not prior progress.
        let mut r = Warm::default();
        r.feed("vk resume    an earlier warm of this queue made its first 1000 of 2000 records: going on from there");
        r.feed("vk warm      1000/2000 asked or made, pool busy 0 (0.0 s, 0.0/s, ~0 s left)");
        r.feed("vk made      1000/2000 made, core 1000/1000");
        assert_eq!(r.rate_and_eta(), (None, None));
        r.feed("vk warm      1100/2000 asked or made, pool busy 0 (10.0 s, 10.0/s, ~90 s left)");
        r.feed("vk made      1100/2000 made, core 1000/1000");
        let (rate, left) = r.rate_and_eta();
        assert!((rate.unwrap() - 10.0).abs() < 1e-6);
        assert!((left.unwrap() - 90.0).abs() < 1e-6);
    }

    #[test]
    fn reads_translate_progress() {
        let line = "translate    1000/26503 shaders (900 new, 80 in the cache already, 20 do not translate) (50.0 s, 20.0/s, ~1275 s left)";
        assert_eq!(
            parse(line),
            Some(Event::Translated(TranslateTick {
                done: 1000,
                total: 26503,
                new: 900,
                cached: 80,
                failed: 20,
                elapsed_s: 50.0,
                rate: 20.0,
                eta_s: 1275.0
            }))
        );
        assert_eq!(
            parse("translate    found 26503 shaders in 1 files; 5585 are on your pipeline lists"),
            Some(Event::TranslateFound(26503))
        );
        assert_eq!(
            parse(
                "translate    9000 of the 26503 shaders in shaders.rpf are the core (on your lists, compute, or the systems every area draws)"
            ),
            Some(Event::TranslateCore(9000))
        );
        assert_eq!(
            parse("translate    core ready: the first 9000 shaders are translated (210.0 s)"),
            Some(Event::TranslateCoreReady)
        );
        assert_eq!(
            parse("translate    stopping: what is translated is kept"),
            None
        );
        assert_eq!(parse("warm-up      4000 shaders so far"), None);
        assert!(matches!(
            parse(
                "warm-up      all hashes asked, 26503 found: 900 translated now, 25000 in the cache already, 3 do not translate; 80.0 s on 8 threads"
            ),
            Some(Event::Summary(_))
        ));
    }

    #[test]
    fn follows_a_translate_run() {
        let mut t = Translate::default();
        assert_eq!(t.fraction(), 0.0);
        assert!(t.status().starts_with("Reading shaders.rpf"));
        t.feed("translate    found 100 shaders in 1 files; 10 are on your pipeline lists");
        assert!(t.status().starts_with("Preparing 100 shaders"));
        t.feed("translate    40 of the 100 shaders in shaders.rpf are the core (x)");
        assert_eq!(t.core, Some(40));
        t.feed("translate    20/100 shaders (20 new, 0 in the cache already, 0 do not translate) (10.0 s, 2.0/s, ~40 s left)");
        assert!((t.fraction() - 0.2).abs() < 1e-6);
        assert!((t.core_mark().unwrap() - 0.4).abs() < 1e-6);
        assert!(!t.core_ready());
        assert!(t.status().starts_with("Translated 20 / 100 (20 new"));
        t.feed("translate    core ready: the first 40 shaders are translated (20.0 s)");
        assert!(t.core_ready());
        assert!(t.status().contains("Play Now"));
        t.feed("translate    100/100 shaders (90 new, 5 in the cache already, 5 do not translate) (50.0 s, 2.0/s, ~0 s left)");
        t.feed("warm-up      all hashes asked, 100 found: 90 translated now, 5 in the cache already, 5 do not translate; 50.0 s on 4 threads");
        assert!(!t.core_ready());
        assert_eq!(t.fraction(), 1.0);
        assert!(t.status().starts_with("Done: all hashes asked"));
    }

    #[test]
    fn a_job_follows_its_mode() {
        use crate::config::ShaderMode;
        let mut j = Job::new(ShaderMode::Translate);
        j.feed("translate    core ready: the first 4 shaders are translated (2.0 s)");
        assert!(j.core_ready());
        let mut j = Job::new(ShaderMode::Warm);
        // A warm ignores a translate line, and the other way round.
        j.feed("translate    core ready: the first 4 shaders are translated (2.0 s)");
        assert!(!j.core_ready());
        assert!(!j.started());
    }

    #[test]
    fn thousands_are_grouped() {
        assert_eq!(group(5), "5");
        assert_eq!(group(5173), "5,173");
        assert_eq!(group(1_234_567), "1,234,567");
    }
}
