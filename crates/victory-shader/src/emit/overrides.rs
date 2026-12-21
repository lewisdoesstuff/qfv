//! T3.4 P4 (`VICTORY_SHADER_OVERRIDES=<path.toml>`, default unset): translation choices per
//! program, keyed by the container's title hash (the first 16 hex digits of its BLAKE3, as the
//! logs print it; a prefix of at least 8 digits matches too):
//!
//! ```toml
//! # CS_ProjDecalResolve_Scalarized
//! [e4a9f58e3acfcf7b]
//! mul_legacy = "plain"     # "exact" | "plain" | "auto" (VICTORY_MUL_LEGACY's values)
//! f16_native = true        # P2 for this program (VICTORY_SHADER_F16_NATIVE)
//! waterfall_local = true   # P1 for this program (VICTORY_WAVE_WATERFALL_LOCAL)
//! ```
//!
//! An override wins over the switch for its program only. The file's content hash is part of
//! [`super::translation_settings`] ([`settings_key`]), so a changed file is a new cache key.
//! Unknown keys and unreadable lines are said once on stderr and left out.

use std::cell::Cell;
use std::sync::OnceLock;

/// One program's choices (`None`: as the switches say).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Override {
    /// `VICTORY_MUL_LEGACY` for this program: 0 by the program (`auto`), 1 exact, 2 plain.
    pub mul_legacy: Option<u8>,
    pub f16_native: Option<bool>,
    pub waterfall_local: Option<bool>,
}

/// The file as read: its content hash, and the overrides by hash prefix.
struct Loaded {
    key: String,
    programs: Vec<(String, Override)>,
}

fn loaded() -> Option<&'static Loaded> {
    static FILE: OnceLock<Option<Loaded>> = OnceLock::new();
    FILE.get_or_init(|| {
        let path = std::env::var_os("VICTORY_SHADER_OVERRIDES")?;
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!(
                "victory-shader: VICTORY_SHADER_OVERRIDES {} unreadable: no overrides",
                std::path::Path::new(&path).display()
            );
            return Some(Loaded {
                key: "unreadable".into(),
                programs: Vec::new(),
            });
        };
        let (programs, problems) = parse(&String::from_utf8_lossy(&bytes));
        for p in &problems {
            eprintln!("victory-shader: VICTORY_SHADER_OVERRIDES: {p}");
        }
        Some(Loaded {
            key: blake3::hash(&bytes).to_hex()[..16].to_owned(),
            programs,
        })
    })
    .as_ref()
}

/// The overrides of a file's text, and what was left out of it. Pure, for testing.
pub(crate) fn parse(text: &str) -> (Vec<(String, Override)>, Vec<String>) {
    let mut out: Vec<(String, Override)> = Vec::new();
    let mut problems = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(h) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let h = h.trim().trim_matches('"').to_ascii_lowercase();
            if h.len() >= 8 && h.len() <= 64 && h.chars().all(|c| c.is_ascii_hexdigit()) {
                out.push((h, Override::default()));
            } else {
                problems.push(format!("line {}: not a container hash: [{h}]", n + 1));
                out.push((String::new(), Override::default()));
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            problems.push(format!("line {}: not `key = value`", n + 1));
            continue;
        };
        let (key, value) = (key.trim(), value.trim().trim_matches('"'));
        let Some((hash, o)) = out.last_mut() else {
            problems.push(format!("line {}: `{key}` before any [hash]", n + 1));
            continue;
        };
        if hash.is_empty() {
            continue; // under a bad header (said above)
        }
        let flag = |v: &str| match v {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        };
        let ok = match key {
            "mul_legacy" => {
                o.mul_legacy = match value {
                    "auto" => Some(0),
                    "exact" => Some(1),
                    "plain" => Some(2),
                    _ => None,
                };
                o.mul_legacy.is_some()
            }
            "f16_native" => {
                o.f16_native = flag(value);
                o.f16_native.is_some()
            }
            "waterfall_local" => {
                o.waterfall_local = flag(value);
                o.waterfall_local.is_some()
            }
            _ => false,
        };
        if !ok {
            problems.push(format!("line {}: `{key} = {value}` left out", n + 1));
        }
    }
    out.retain(|(h, _)| !h.is_empty());
    (out, problems)
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..i],
            _ => {}
        }
    }
    line
}

/// ` overrides=<16 hex of the file's BLAKE3>` when the switch is set, else nothing (every
/// other key unchanged).
pub fn settings_key() -> String {
    loaded().map_or(String::new(), |l| format!(" overrides={}", l.key))
}

thread_local! {
    static CURRENT: Cell<Option<&'static Override>> = const { Cell::new(None) };
}

/// The override of the program being translated on this thread, if any.
pub(crate) fn current() -> Option<&'static Override> {
    CURRENT.get()
}

/// The override of `programs` for title hash `hash` (16 hex digits): the longest prefix.
fn find<'a>(programs: &'a [(String, Override)], hash: &str) -> Option<&'a Override> {
    programs
        .iter()
        .filter(|(h, _)| hash.starts_with(h.as_str()) || h.starts_with(hash))
        .max_by_key(|(h, _)| h.len())
        .map(|(_, o)| o)
}

/// `f` with `container`'s override (if the file names it) current on this thread.
pub(crate) fn with_program<R>(container: &[u8], f: impl FnOnce() -> R) -> R {
    let Some(l) = loaded().filter(|l| !l.programs.is_empty()) else {
        return f();
    };
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    let was = CURRENT.replace(find(&l.programs, &hash));
    struct Restore(Option<&'static Override>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.set(self.0);
        }
    }
    let _restore = Restore(was);
    f()
}

/// `f` with `o` as the current program's override (tests: the file is process-wide).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_override<R>(o: Override, f: impl FnOnce() -> R) -> R {
    let o: &'static Override = Box::leak(Box::new(o));
    let was = CURRENT.replace(Some(o));
    let r = f();
    CURRENT.set(was);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_parse_per_program_choices() {
        let (p, problems) = parse(
            "# hot programs\n[e4a9f58e3acfcf7b]\nmul_legacy = \"plain\" # A/B'd\n\
             f16_native = true\n\n[191ECAED]\nwaterfall_local = 1\nwave = 32\n[nothex]\nx = 1\n",
        );
        assert_eq!(p.len(), 2, "{p:?}");
        assert_eq!(p[0].0, "e4a9f58e3acfcf7b");
        assert_eq!(p[0].1.mul_legacy, Some(2));
        assert_eq!(p[0].1.f16_native, Some(true));
        assert_eq!(p[1].0, "191ecaed");
        assert_eq!(p[1].1.waterfall_local, Some(true));
        // `wave` is not a choice here, and a bad header is said
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(find(&p, "191ecaed66eea3b1").is_some());
        assert!(find(&p, "0000000000000000").is_none());
    }

    #[test]
    fn overrides_with_program_sets_and_restores_the_current_one() {
        assert!(current().is_none());
        // (no file in tests: `f` runs as is)
        let seen = with_program(b"DXBC", || current().is_some());
        assert!(!seen);
        assert!(current().is_none());
    }
}
