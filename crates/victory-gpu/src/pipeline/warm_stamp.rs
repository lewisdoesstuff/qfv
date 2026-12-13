//! `victory warm`'s stamp (`pipelines/vk/warm-stamp.txt`): what the driver's
//! pipeline blob was warmed for, so a launcher or `victory run` can tell
//! whether a warm is needed without opening the card (`victory warm
//! --status`).
//!
//! A warmed pipeline is only of use to a run that asks the driver for the
//! same pipeline: the same translation (the translator, the converter's
//! revision, the switches that change what is emitted or how pipelines are
//! laid out), the same driver and card (the blob is keyed by the card's
//! `pipelineCacheUUID`), and, as the driver keys its own cache by the
//! program's path (fxceless: the same pipelines loaded in 11 s from the
//! path they were made from, ~1,100 s from another), the same exe at the
//! same place. The stamp keeps each of those as one line, and what the warm
//! did (every compute pipeline of the archive, a list's core, a whole list),
//! and [`status`] compares it with now, saying which part changed.
//!
//! Everything in the identity is read without a backend: the converter's
//! options part of the revision is not (its float controls come from the
//! device; `vkpipe::revision_base`), the card's line stands for it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The stamp's file, in the pipeline folder's `vk` folder.
pub const STAMP_FILE: &str = "warm-stamp.txt";

/// The runtime switches, beyond the translator's own
/// (`victory_shader::emit::translation_switches`), that change the pipelines
/// a run asks for: the root layouts (W30 BDA roots, W33 one layout), ray
/// tracing, early depth, the converter's options, forced anisotropy (the
/// samplers baked into a pipeline), and the backend.
pub const KEY_SWITCHES: &[&str] = &[
    "VICTORY_BACKEND",
    "VICTORY_VK_W30_BDA_ROOTS",
    "VICTORY_VK_W33_ONE_LAYOUT",
    "VICTORY_VK_HW_RT",
    "VICTORY_HW_RT_LIFT",
    "VICTORY_HWRT_MIN_T",
    "VICTORY_EARLY_DEPTH",
    "VICTORY_EARLY_DEPTH_COVERAGE_LATE",
    "VICTORY_EARLY_DEPTH_KILL_LATE",
    "VICTORY_SHADER_W19C_OPT",
    "VICTORY_SHADER_NAN_SCRUB",
    "VICTORY_SHADER_OPT",
    "VICTORY_SHADER_LOOP_LIMIT",
    "VICTORY_SHADER_OVERRIDES",
    "VICTORY_VK_FORCE_AF",
    "VICTORY_VK_ROBUST_NARROW",
    "VICTORY_SHADER_F16_NATIVE",
    "VICTORY_HOST_WAVE",
    "VICTORY_VIEW_LIMIT",
    "VICTORY_MEMORY_VIEW_LIMIT",
];

/// The identity's parts, in the order the stamp writes them.
pub const PARTS: [&str; 6] = ["exe", "build", "translator", "revision", "switches", "card"];

/// What the blob is warmed for: one value for each of [`PARTS`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub parts: BTreeMap<String, String>,
}

impl Identity {
    /// From `(part, value)` pairs (tests, and [`Stamp::parse`]).
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, String)>) -> Identity {
        Identity {
            parts: pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
        }
    }

    pub fn get(&self, part: &str) -> &str {
        self.parts.get(part).map_or("", String::as_str)
    }

    /// 16 hex digits of the parts' hash: equal identities, equal prints.
    pub fn fingerprint(&self) -> String {
        let mut h = blake3::Hasher::new();
        for p in PARTS {
            h.update(p.as_bytes());
            h.update(b"=");
            h.update(self.get(p).as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex()[..16].to_owned()
    }

    /// Each part that differs from `then`'s, in words.
    pub fn changes_since(&self, then: &Identity) -> Vec<String> {
        PARTS
            .iter()
            .filter(|p| self.get(p) != then.get(p))
            .map(|p| {
                format!(
                    "{p} changed (warmed for {}, now {})",
                    shown(then.get(p)),
                    shown(self.get(p))
                )
            })
            .collect()
    }
}

fn shown(v: &str) -> String {
    if v.is_empty() {
        "nothing".into()
    } else {
        format!("'{v}'")
    }
}

/// The switches' part: every name of `names` set (not empty) in `get`, as
/// `NAME=value`, sorted, space separated.
pub fn switches_line(names: &[&str], get: &dyn Fn(&str) -> Option<String>) -> String {
    let mut set: Vec<String> = names
        .iter()
        .filter_map(|n| {
            let v = get(n)?;
            let v = v.trim();
            (!v.is_empty()).then(|| format!("{n}={v}"))
        })
        .collect();
    set.sort();
    set.dedup();
    set.join(" ")
}

/// This process's identity: `exe` (normally `current_exe`) and its size and
/// time, the translator, the converter's revision, the key switches from the
/// environment and the card. Opens no device (only an instance, for the
/// card's line).
pub fn identity(exe: &Path) -> Identity {
    let exe_path = exe.canonicalize().unwrap_or_else(|_| exe.to_path_buf());
    let build = std::fs::metadata(&exe_path)
        .map(|m| {
            let secs = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!("{} bytes, modified {secs}", m.len())
        })
        .unwrap_or_else(|e| format!("unreadable ({e})"));
    let mut names: Vec<&str> = KEY_SWITCHES.to_vec();
    names.extend_from_slice(victory_shader::emit::translation_switches());
    let switches = switches_line(&names, &|n| std::env::var(n).ok());
    Identity::from_pairs([
        ("exe", display(&exe_path)),
        ("build", build),
        (
            "translator",
            victory_shader::TRANSLATOR_FINGERPRINT.to_owned(),
        ),
        ("revision", revision()),
        ("switches", switches),
        ("card", card()),
    ])
}

/// A path as the stamp writes it: without Windows' `\\?\` prefix.
fn display(p: &Path) -> String {
    let s = p.display().to_string();
    s.strip_prefix(r"\\?\").map(str::to_owned).unwrap_or(s)
}

fn revision() -> String {
    #[cfg(feature = "vk")]
    {
        crate::vkpipe::revision_base()
    }
    #[cfg(not(feature = "vk"))]
    {
        "no vk backend in this build".into()
    }
}

fn card() -> String {
    #[cfg(feature = "vk")]
    {
        match victory_vk::identity::card() {
            Ok(c) => c.line(),
            Err(e) => format!("unknown ({e})"),
        }
    }
    #[cfg(not(feature = "vk"))]
    {
        "unknown (no vk backend in this build)".into()
    }
}

/// What a warm did, beyond whom it was for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Done {
    /// Every compute pipeline of the shader archive (`warm --all-compute`)
    /// is made.
    pub compute: bool,
    /// The core of a list (the records worth playing on) is made.
    pub core: bool,
    /// Every record of the lists is made.
    pub lists: bool,
}

impl Done {
    /// Both: what either did.
    pub fn and(&self, o: &Done) -> Done {
        Done {
            compute: self.compute || o.compute,
            core: self.core || o.core,
            lists: self.lists || o.lists,
        }
    }
}

/// The stamp as written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    pub identity: Identity,
    pub done: Done,
    /// The lists warmed (file names), for the reader.
    pub lists: Vec<String>,
    /// When it was written, seconds since 1970.
    pub written: u64,
}

impl Stamp {
    pub fn render(&self) -> String {
        let mut out = String::from(
            "# victory warm stamp: what pipelines/vk/pipeline.blob was warmed for (victory warm --status)\n",
        );
        out.push_str("version 1\n");
        for p in PARTS {
            out.push_str(&format!("{p} {}\n", self.identity.get(p)));
        }
        out.push_str(&format!("fingerprint {}\n", self.identity.fingerprint()));
        let yes = |b: bool| if b { "yes" } else { "no" };
        out.push_str(&format!("compute {}\n", yes(self.done.compute)));
        out.push_str(&format!("core {}\n", yes(self.done.core)));
        out.push_str(&format!("lists-done {}\n", yes(self.done.lists)));
        out.push_str(&format!("lists {}\n", self.lists.join(", ")));
        out.push_str(&format!("written {}\n", self.written));
        out
    }

    /// `None` if it is no stamp this build writes (another version, or
    /// damaged).
    pub fn parse(text: &str) -> Option<Stamp> {
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let (k, v) = line.split_once(' ').unwrap_or((line, ""));
            fields.insert(k, v);
        }
        if fields.get("version") != Some(&"1") {
            return None;
        }
        let identity = Identity::from_pairs(
            PARTS
                .iter()
                .map(|p| (*p, fields.get(p).copied().unwrap_or("").to_owned())),
        );
        // A stamp whose print is not its parts' was edited or cut short.
        if fields.get("fingerprint").copied() != Some(identity.fingerprint().as_str()) {
            return None;
        }
        let yes = |k: &str| fields.get(k) == Some(&"yes");
        Some(Stamp {
            identity,
            done: Done {
                compute: yes("compute"),
                core: yes("core"),
                lists: yes("lists-done"),
            },
            lists: fields
                .get("lists")
                .map(|l| {
                    l.split(", ")
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
            written: fields
                .get("written")
                .and_then(|w| w.parse().ok())
                .unwrap_or(0),
        })
    }
}

/// What a run needs warmed (`victory warm --status --require`,
/// `VICTORY_PREWARM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Require {
    /// Only that the stamp is for this exe, translation and card.
    Any,
    /// And every compute pipeline of the archive made.
    Compute,
    /// And a list's core made too.
    Full,
}

impl Require {
    pub fn parse(s: &str) -> Option<Require> {
        match s.trim().to_ascii_lowercase().as_str() {
            "any" => Some(Require::Any),
            "compute" => Some(Require::Compute),
            "full" => Some(Require::Full),
            _ => None,
        }
    }
}

/// Whether the blob is warm for now, and if not why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub fresh: bool,
    pub reasons: Vec<String>,
}

/// Compares the stamp (`None`: there is none) with `now`.
pub fn status(stamp: Option<&Stamp>, now: &Identity, require: Require) -> Status {
    let Some(stamp) = stamp else {
        return Status {
            fresh: false,
            reasons: vec!["never warmed (no stamp)".into()],
        };
    };
    let mut reasons = now.changes_since(&stamp.identity);
    if matches!(require, Require::Compute | Require::Full) && !stamp.done.compute {
        reasons
            .push("not every compute pipeline is warmed yet (victory warm --all-compute)".into());
    }
    if require == Require::Full && !stamp.done.core && !stamp.done.lists {
        reasons.push("no list's core is warmed yet (victory warm --list)".into());
    }
    Status {
        fresh: reasons.is_empty(),
        reasons,
    }
}

/// The stamp's path in pipeline folder `dir`.
pub fn path(dir: &Path) -> PathBuf {
    dir.join("vk").join(STAMP_FILE)
}

/// The stamp in `dir`, if there is a readable one.
pub fn read(dir: &Path) -> Option<Stamp> {
    Stamp::parse(&std::fs::read_to_string(path(dir)).ok()?)
}

/// What to write after a warm for `now` that did `done`: what an earlier
/// stamp for the same identity had done is kept (a list warmed after a
/// compute warm keeps `compute`); one for another identity is forgotten.
pub fn merged(
    old: Option<&Stamp>,
    now: &Identity,
    done: &Done,
    lists: &[String],
    written: u64,
) -> Stamp {
    let same = old.filter(|o| o.identity == *now);
    let mut all_lists: Vec<String> = same.map(|o| o.lists.clone()).unwrap_or_default();
    for l in lists {
        if !all_lists.contains(l) {
            all_lists.push(l.clone());
        }
    }
    Stamp {
        identity: now.clone(),
        done: same.map_or_else(|| done.clone(), |o| o.done.and(done)),
        lists: all_lists,
        written,
    }
}

/// Writes the stamp for a warm into pipeline folder `dir` ([`merged`] with
/// the one there).
pub fn record(dir: &Path, now: &Identity, done: &Done, lists: &[String]) -> std::io::Result<Stamp> {
    let written = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let stamp = merged(read(dir).as_ref(), now, done, lists, written);
    let file = path(dir);
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    super::cache_dir::write_atomically(&file, stamp.render().as_bytes())?;
    Ok(stamp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(card: &str) -> Identity {
        Identity::from_pairs([
            ("exe", r"C:\v\victory.exe".to_owned()),
            ("build", "100 bytes, modified 5".to_owned()),
            ("translator", "t1".to_owned()),
            ("revision", "rev".to_owned()),
            ("switches", "VICTORY_VK_HW_RT=1".to_owned()),
            ("card", card.to_owned()),
        ])
    }

    #[test]
    fn a_stamp_reads_back_and_rejects_edits() {
        let s = Stamp {
            identity: id("rtx driver 1"),
            done: Done {
                compute: true,
                core: false,
                lists: false,
            },
            lists: vec!["a.txt.gz".into(), "vk-warm.txt".into()],
            written: 42,
        };
        let text = s.render();
        assert_eq!(Stamp::parse(&text), Some(s.clone()));
        // CRLF (a stamp copied around by hand) reads the same.
        assert_eq!(Stamp::parse(&text.replace('\n', "\r\n")), Some(s));
        // An edited part no longer matches the print.
        assert_eq!(Stamp::parse(&text.replace("driver 1", "driver 2")), None);
        assert_eq!(Stamp::parse(&text.replace("version 1", "version 9")), None);
        assert_eq!(Stamp::parse(""), None);
    }

    #[test]
    fn the_print_follows_every_part() {
        let a = id("x");
        for p in PARTS {
            let mut b = a.clone();
            b.parts.insert(p.into(), "other".into());
            assert_ne!(a.fingerprint(), b.fingerprint(), "{p}");
        }
        assert_eq!(a.fingerprint(), id("x").fingerprint());
        assert_eq!(a.fingerprint().len(), 16);
    }

    #[test]
    fn status_says_what_changed() {
        let warmed = Stamp {
            identity: id("driver 1"),
            done: Done {
                compute: true,
                core: false,
                lists: false,
            },
            ..Stamp::default()
        };
        let now = id("driver 1");
        assert!(status(Some(&warmed), &now, Require::Compute).fresh);
        assert!(status(Some(&warmed), &now, Require::Any).fresh);
        let full = status(Some(&warmed), &now, Require::Full);
        assert!(!full.fresh);
        assert_eq!(full.reasons.len(), 1);
        assert!(full.reasons[0].contains("core"), "{:?}", full.reasons);
        // A new driver.
        let s = status(Some(&warmed), &id("driver 2"), Require::Any);
        assert!(!s.fresh);
        assert_eq!(
            s.reasons,
            vec!["card changed (warmed for 'driver 1', now 'driver 2')".to_owned()]
        );
        // None at all.
        let none = status(None, &now, Require::Any);
        assert!(!none.fresh && none.reasons[0].contains("never warmed"));
        // Compute never warmed.
        let bare = Stamp {
            identity: now.clone(),
            ..Stamp::default()
        };
        let s = status(Some(&bare), &now, Require::Compute);
        assert!(!s.fresh && s.reasons[0].contains("compute"));
    }

    #[test]
    fn merging_keeps_what_the_same_identity_did() {
        let now = id("d");
        let old = Stamp {
            identity: now.clone(),
            done: Done {
                compute: true,
                ..Done::default()
            },
            lists: vec!["a".into()],
            written: 1,
        };
        let core = Done {
            core: true,
            ..Done::default()
        };
        let m = merged(Some(&old), &now, &core, &["b".into(), "a".into()], 2);
        assert_eq!(
            m.done,
            Done {
                compute: true,
                core: true,
                lists: false
            }
        );
        assert_eq!(m.lists, vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(m.written, 2);
        // Another identity: only what this warm did.
        let m = merged(Some(&old), &id("other"), &core, &[], 3);
        assert_eq!(m.done, core);
        assert!(m.lists.is_empty());
    }

    #[test]
    fn switches_are_sorted_and_unset_ones_left_out() {
        let env = |n: &str| match n {
            "B" => Some("1".to_owned()),
            "A" => Some(" 2 ".to_owned()),
            "C" => Some(String::new()),
            _ => None,
        };
        assert_eq!(switches_line(&["B", "C", "A", "D", "B"], &env), "A=2 B=1");
        assert_eq!(switches_line(&[], &env), "");
    }

    #[test]
    fn requirements_parse() {
        assert_eq!(Require::parse("compute"), Some(Require::Compute));
        assert_eq!(Require::parse(" FULL "), Some(Require::Full));
        assert_eq!(Require::parse("any"), Some(Require::Any));
        assert_eq!(Require::parse("0"), None);
    }

    #[test]
    fn records_and_reads_from_a_folder() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read(dir.path()), None);
        let now = id("d");
        let done = Done {
            compute: true,
            ..Done::default()
        };
        let s = record(dir.path(), &now, &done, &["x".into()]).unwrap();
        assert_eq!(read(dir.path()), Some(s));
        assert!(path(dir.path()).ends_with(Path::new("vk").join(STAMP_FILE)));
    }
}
