//! Reads `victory warm --vk`'s output lines into what the window shows.
//!
//! The lines (apps/victory/src/warm.rs):
//! - `vk list      <file>: <n> records, <n> shaders, <n> not in <dir>`
//! - `vk archive   reading <rpf>` / `vk archive   <n> of <n> shaders found ...`
//! - `vk check     <n> records: <c> compute, <g> graphics; <u> unreadable, <w> without a shader`
//! - `vk warm      <done>/<total> asked or made, pool busy <b> (<t> s, <r>/s, ~<eta> s left)`
//!   (every ~2 s; a first pass asks for every pipeline, a second waits for
//!   each to be made, so `done` starts again from 0)
//! - `vk warm      records ...` (the summary, last)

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
    },
    /// The closing summary.
    Summary(String),
}

fn num<T: std::str::FromStr>(s: &str) -> Option<T> {
    s.trim().parse().ok()
}

/// Parses one line of the warm's output; `None` for any other line.
pub fn parse(line: &str) -> Option<Event> {
    let line = line.trim_end();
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
    if let Some(rest) = line.strip_prefix("vk check") {
        let (records, rest) = rest.trim_start().split_once(" records: ")?;
        let (compute, rest) = rest.split_once(" compute, ")?;
        let graphics = rest.split_once(" graphics")?.0;
        let (records, compute, graphics): (usize, usize, usize) =
            (num(records)?, num(compute)?, num(graphics)?);
        return Some(Event::Checked {
            records,
            usable: compute + graphics,
        });
    }
    None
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
}

impl Warm {
    pub fn feed(&mut self, line: &str) {
        match parse(line) {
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
            Some(Event::Checked { usable, .. }) => {
                self.reading_archive = false;
                self.usable = Some(usable);
            }
            Some(Event::Summary(s)) => self.summary = Some(s),
            None => {}
        }
    }

    /// The bar's fill, 0..=1: the first pass is the first half.
    pub fn fraction(&self) -> f32 {
        if self.summary.is_some() {
            return 1.0;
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

    /// One line for under the bar.
    pub fn status(&self) -> String {
        if let Some(s) = &self.summary {
            return format!("Done: {s}");
        }
        if self.reading_archive {
            return "Reading shaders from your shaders.rpf...".into();
        }
        match self.last {
            Some(t) => {
                let step = if self.pass == 2 {
                    "Step 2/2: compiling"
                } else {
                    "Step 1/2: translating & queueing"
                };
                format!(
                    "{step}  {} / {}  ({:.1}/s, about {} left, {} in the compile pool)",
                    t.done,
                    t.total,
                    t.rate,
                    eta(t.eta_s),
                    t.busy
                )
            }
            None => match self.listed {
                Some(n) => format!("Preparing {n} pipelines..."),
                None => "Starting...".into(),
            },
        }
    }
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
                usable: 5173
            })
        );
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
}
