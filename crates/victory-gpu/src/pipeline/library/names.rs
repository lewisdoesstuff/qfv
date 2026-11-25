//! The names known to be in the library's shard files (`library-names.txt`
//! beside them), so that `victory warm` can tell a pipeline is in the
//! library without loading it.
//!
//! Loading is what a warm-up of a new build spent its time on: the host's
//! driver does a first-load step for every pipeline of every new
//! executable, kept per executable in its own shader cache
//! (`%LOCALAPPDATA%\D3DSCache`), about 60 ms of CPU each. 3,000 pipelines
//! loaded from the library took a new build 30-100 s on 12 threads and the
//! same build 3-7 s again (runq, 11-25; the same at another path, under
//! another name or with other contents at the same path). The run loads its
//! early pipelines itself anyway, during loading.
//!
//! The file is only ever appended to, one line each:
//! - `driver <id>`: the adapter and driver ([`crate::host::Host::driver_id`])
//!   the names after it hold for. A library saved under another is refused
//!   by the host, so a line for another driver forgets every name before it;
//! - a name (32 hex digits): in its shard's file. Added once a load from the
//!   shard found it, or once a save wrote the shard it was stored into
//!   (a stored pipeline is only in memory until then);
//! - `reset <shard>` (a hex digit): that shard was opened from nothing, or
//!   from an older generation than its newest: the names of that shard
//!   before this line may not be in the file the run opened.
//!
//! So a name in the index is in its shard, as far as builds with this file
//! saw. Builds without it keep the library as before and never write here,
//! and the shards only ever gain pipelines; the one case not caught is such
//! a build opening a shard from nothing (a damaged file), which leaves a
//! name here that a warm-up then skips, and the run compiles it. A name
//! missing here is just loaded, as before, and then added.

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

use super::disk;

pub(super) const FILE: &str = "library-names.txt";

/// What the file says for `driver`: the names in force after its last
/// `driver` line, if that line is `driver`'s (else none), and whether it
/// is.
pub(super) fn parse(text: &str, driver: &str) -> (HashSet<String>, bool) {
    let mut known: HashSet<String> = HashSet::new();
    let mut ours = false;
    for line in text.lines() {
        let line = line.trim_end();
        if let Some(id) = line.strip_prefix("driver ") {
            known.clear();
            ours = id == driver;
        } else if let Some(shard) = line.strip_prefix("reset ") {
            if let Ok(shard) = usize::from_str_radix(shard, 16) {
                known.retain(|n| disk::shard_of(n) != shard);
            }
        } else if ours && line.len() == 32 && line.bytes().all(|b| b.is_ascii_hexdigit()) {
            known.insert(line.to_owned());
        }
    }
    (known, ours)
}

/// The index of one folder for one driver, and the lines not written yet.
pub(super) struct Index {
    known: HashSet<String>,
    pending: Vec<String>,
}

impl Index {
    /// From the file's `text` (empty when there is none).
    pub(super) fn new(text: &str, driver: &str) -> Index {
        let (known, ours) = parse(text, driver);
        Index {
            known,
            pending: if ours {
                Vec::new()
            } else {
                vec![format!("driver {driver}")]
            },
        }
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.known.contains(name)
    }

    pub(super) fn len(&self) -> usize {
        self.known.len()
    }

    /// `name` is in its shard's file.
    pub(super) fn add(&mut self, name: &str) {
        if self.known.insert(name.to_owned()) {
            self.pending.push(name.to_owned());
        }
    }

    /// Shard `shard` holds none of the names known before.
    pub(super) fn reset(&mut self, shard: usize) {
        let before = self.known.len();
        self.known.retain(|n| disk::shard_of(n) != shard);
        if self.known.len() != before {
            self.pending.push(format!("reset {shard:x}"));
        }
    }

    /// Appends the lines not written yet to the file in `dir`.
    pub(super) fn flush(&mut self, dir: &Path) -> std::io::Result<()> {
        if self.pending.len()
            <= usize::from(
                self.pending
                    .first()
                    .is_some_and(|l| l.starts_with("driver ")),
            )
        {
            // Nothing, or only the driver line: written with the first name.
            return Ok(());
        }
        let mut text = self.pending.join("\n");
        text.push('\n');
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(FILE))?;
        file.write_all(text.as_bytes())?;
        self.pending.clear();
        Ok(())
    }
}

/// This process's index, read at the first question asked once there is a
/// folder and a host device (nothing is known, and nothing written,
/// before).
static INDEX: Mutex<Option<Index>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Index) -> R) -> Option<R> {
    let mut index = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    if index.is_none() {
        let dir = super::dir()?;
        let driver = crate::host::host()?.driver_id()?;
        let text = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
        let read = Index::new(&text, &driver);
        tracing::info!(
            names = read.len(),
            driver,
            "pipeline library index: names known to be in the shard files"
        );
        *index = Some(read);
    }
    index.as_mut().map(f)
}

/// Whether `name` is known to be in its shard's file.
pub(super) fn contains(name: &str) -> bool {
    with(|i| i.contains(name)).unwrap_or(false)
}

pub(super) fn add(name: &str) {
    with(|i| i.add(name));
}

pub(super) fn add_all(names: &[String]) {
    with(|i| names.iter().for_each(|n| i.add(n)));
}

pub(super) fn reset(shard: usize) {
    with(|i| i.reset(shard));
}

/// Writes what was learnt since the last flush.
pub(super) fn flush() {
    let Some(dir) = super::dir() else { return };
    if let Some(Err(e)) = with(|i| i.flush(dir)) {
        tracing::warn!(error = %e, "pipeline library index not written; kept for the next save");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(first: char, n: u32) -> String {
        format!("{first}{n:031x}")
    }

    /// Names hold for the driver they were written under, until a line
    /// for another driver; a reset forgets one shard's names before it.
    #[test]
    fn the_file_holds_names_per_driver_and_shard() {
        let (a, b, c) = (name('a', 1), name('a', 2), name('5', 3));
        let text = format!("driver one\n{a}\n{c}\nreset a\n{b}\n");
        let (known, ours) = parse(&text, "one");
        assert!(ours);
        assert_eq!(known, HashSet::from([b.clone(), c.clone()]));
        // Another driver knows nothing from this file.
        let (known, ours) = parse(&text, "two");
        assert!(!ours && known.is_empty());
        // A later line for another driver forgets everything before it.
        let (known, _) = parse(&format!("{text}driver two\n{a}\ndriver one\n{c}\n"), "one");
        assert_eq!(known, HashSet::from([c]));
        // Lines that are not names are ignored.
        let (known, _) = parse("driver one\nnot a name\n\nreset zz\n", "one");
        assert!(known.is_empty());
    }

    /// The index appends only what it learnt, starting with the driver
    /// line when the file is not its driver's, and reads back the same.
    #[test]
    fn appends_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (name('3', 1), name('f', 2));
        let mut index = Index::new("", "one");
        index.flush(dir.path()).unwrap();
        assert!(
            !dir.path().join(FILE).exists(),
            "nothing learnt, nothing written"
        );
        index.add(&a);
        index.add(&a);
        index.add(&b);
        index.flush(dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join(FILE)).unwrap();
        assert_eq!(text, format!("driver one\n{a}\n{b}\n"));

        let mut again = Index::new(&text, "one");
        assert!(again.contains(&a) && again.contains(&b));
        again.reset(0xf);
        again.reset(0xf);
        again.flush(dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join(FILE)).unwrap();
        assert!(text.ends_with(&format!("{b}\nreset f\n")), "{text}");
        assert_eq!(parse(&text, "one").0, HashSet::from([a.clone()]));

        // Under a new driver: its line, then its names, after the old ones.
        let mut other = Index::new(&text, "two");
        assert!(!other.contains(&a));
        other.add(&b);
        other.flush(dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join(FILE)).unwrap();
        assert_eq!(parse(&text, "two").0, HashSet::from([b.clone()]));
        assert!(parse(&text, "one").0.is_empty());
    }
}
