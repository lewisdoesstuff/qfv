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
//! robust_narrow = true     # P3 for this program (VICTORY_VK_ROBUST_NARROW)
//! ```
//!
//! An override wins over the switch for its program only. Cache keys mix in
//! [`program_key`] / [`container_key`] per program (empty when that program has no
//! override), so editing one entry leaves every other shader's cache key bit-identical.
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
    pub robust_narrow: Option<bool>,
}

impl Override {
    /// Deterministic per-program cache-key suffix (empty when no field is set).
    fn cache_key(&self) -> String {
        let mut parts = Vec::new();
        if let Some(m) = self.mul_legacy {
            parts.push(format!("mul_legacy={m}"));
        }
        if let Some(f) = self.f16_native {
            parts.push(format!("f16_native={}", u8::from(f)));
        }
        if let Some(w) = self.waterfall_local {
            parts.push(format!("waterfall_local={}", u8::from(w)));
        }
        if let Some(r) = self.robust_narrow {
            parts.push(format!("robust_narrow={}", u8::from(r)));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!(" override:{}", parts.join(","))
        }
    }
}

/// The override applied to every hash in [`HOT_SHADER_HASHES`] when
/// `VICTORY_VK_HOT_SHADER_OPT` is on (`mul_legacy = "plain"`, `f16_native = true`,
/// `robust_narrow = true`).
const HOT_SHADER_OVERRIDE: Override = Override {
    mul_legacy: Some(2),
    f16_native: Some(true),
    waterfall_local: None,
    robust_narrow: Some(true),
};

/// Curated top-173 hot shader hashes promoted from verified driving/dense-city A/B runs
/// (`VICTORY_VK_HOT_SHADER_OPT`, default ON; `=0` off).
const HOT_SHADER_HASHES: &[&str] = &[
    "19acd330dacc8f32",
    "2af15279e972b948",
    "a6e15c9b7799fbf5",
    "4b3d2c8f7a15e7a1",
    "b3d05023ed08e15e",
    "8866d7d19733564c",
    "99bdcd7c5640452d",
    "d42a2d8a9d2c954a",
    "d4f7cbbbf181e452",
    "7bdefdfde461f6e3",
    "43e24028d4a1faef",
    "d9fcb8a4425fc59b",
    "1b76a3859a228436",
    "6590393ed93ff071",
    "271a87c54ac648a5",
    "6318f669e4f17d65",
    "191ecaed66eea3b1",
    "f133e35efed2a48a",
    "20b78ee12ecdb57d",
    "ce79e9eba7ae0348",
    "348e1e8c414c7eca",
    "fd46520032208bed",
    "e30970f1727063fd",
    "2dc364df5d3278b8",
    "940c2635dc1312f4",
    "982f3cccd5c04294",
    "c7feccae4e01e454",
    "e07a678d3f79d4cd",
    "34fb51b8a0312e82",
    "71883e40620a567a",
    "60aa3af524b8e3d4",
    "48e74d16cbfa45e3",
    "c98d45f9c0757861",
    "3ae25b11290cadde",
    "3cf39f4495b908d0",
    "9f017d9011377efa",
    "87bf9e3f2bf2f052",
    "65de113e23fa4fdd",
    "b2ff2ef0d6c98dd7",
    "149cb3508b989d0e",
    "ede59e0c382bd4d9",
    "35b805a042cf5b81",
    "c18e21e30faad154",
    "655606bde02cfb00",
    "b37565055f2f7d3b",
    "741447eb077ae6d3",
    "cf7a9d328289d2a8",
    "53b1f64ee07ecce4",
    "f0c91b4d2578f5bf",
    "573d1857e903fab5",
    "5b6eed17c131f881",
    "196bf6114ff3a131",
    "4a1a6cda9de2974b",
    "b1317a69b11072be",
    "84cab312955c0693",
    "17af15c4015cb4b6",
    "07f451a14b13fecb",
    "3a79195f06d3ed85",
    "130103b0f409c622",
    "76cf21306691cd0c",
    "66d8f8f6a74feddb",
    "0452fc2d2e2fc4c3",
    "cc6def9058a4bc0a",
    "8cb27ccf2d50c606",
    "8ba01719b71d1d35",
    "b0e293b1b8fa5a77",
    "577248728544d74b",
    "81e79f687ae84943",
    "2f03a2df10503cef",
    "6cf64d35bc433830",
    "93cbd0fbe56c13e3",
    "969c1cef8b783b39",
    "bd768869e6a9bbb9",
    "488b12f581b37bfc",
    "17e736204a05a105",
    "0908c3a85098c08c",
    "8463df89f38deca1",
    "53bf43a0abccda0e",
    "9aa3629668b8e7ab",
    "a25ed0e3d4d521ba",
    "545138fdb1d94e1b",
    "43fc2af1f70920f1",
    "57a27c5e2e1d62a9",
    "2fd87e3bf6ca992f",
    "ffdb43445541c981",
    "b83629b90cd2b7bc",
    "c2f4fb280d0f7055",
    "5460ce5f3b925eee",
    "9146291b38ea9ce1",
    "34d88edf583f3778",
    "5964b734c70b91eb",
    "c47e03e0e3946741",
    "0a5ecfee6b79e13b",
    "7ddd1b511732d145",
    "39f0e9aeb156a61c",
    "da1656ad2910e4c7",
    "a64f464c720ebaed",
    "15c34c906ac8b908",
    "629743ca412296d4",
    "bad01f53f53248e5",
    "b7953a05b189dfc1",
    "f1eff11f31566a6e",
    "3811b0734e389cd6",
    "3d002bca51069e01",
    "cb6adcc6da2613ff",
    "51e19585b4753814",
    "f753697c1c03772b",
    "f1bebc473f4923fc",
    "055dd1a8f7b02013",
    "6bb493a39685ddcc",
    "26b8bbb2e7ae4dc6",
    "e070816c3b889df0",
    "c89f7bd38af4f529",
    "11bbed94ee7a3243",
    "63051e97862e7dad",
    "c1488f485ad606fb",
    "cabb87599722e59a",
    "b611cae927f41d36",
    "c599b17a8137cf75",
    "24da8a76ee9d2bda",
    "93fb87bdc7295d2b",
    "c7d7a6283fad3cd6",
    "50e8544533433879",
    "9faf21803c0d8eea",
    "17218ee0955e2a1f",
    "0f4693d56bb63abc",
    "a3d1a26ad0c8c2cd",
    "c9da71da40af2e28",
    "27eda70a9b51b1b7",
    "04be1ad677ff1627",
    "84fa3f0e36ec63f4",
    "ff6fdf23ce0b9048",
    "2da4beb386509b77",
    "b8e4a3f98d0d271e",
    "10efcf59eb60cca7",
    "8a4336adc37735ab",
    "5c6224a6bc3a4066",
    "68029c67dca01425",
    "31430354dd5c259c",
    "98bd9f9ae5f9c7e3",
    "cb4f0bf6d720abbc",
    "23d507cbb6a22e86",
    "2567ef6bc3625832",
    "d2f4f8e0e2610d8c",
    "b6df66af105d8b2d",
    "32ed072b9f845048",
    "bfad8c6743ac5977",
    "8dd8d739047fe557",
    "e6d8226a6870f577",
    "cc7b23cc0b6a8eba",
    "cc6c9f45e334afb7",
    "fea2b7d3f17b504f",
    "dede4add85d1b300",
    "68cf7088c42fc83f",
    "142dd782c6bed4ac",
    "139ebdf08050bc7c",
    "b774c4cd8f38d36a",
    "c19a0b6c544d5e78",
    "5d113aa6830760b6",
    "5ad3a82b1c3cc63a",
    "407e2119439e40e1",
    "f76d0645aef65f3a",
    "00167d58cc5a78d7",
    "df93b9fe80e2b9c2",
    "914e86141fa3b37f",
    "4edee813f2d43b22",
    "aa234683ca380edb",
    "422b8982321f5205",
    "e080e6a7cfb63a5b",
    "a5a79f925460d149",
    "78f54f95839e3adf",
    "3ae51cc2b30eae9f",
    "4e65e4280be47b4b",
];

/// `VICTORY_VK_HOT_SHADER_OPT`: built-in curated top-173 hot shader overrides, on unless `0`.
pub fn hot_shader_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        hot_shader_opt_on(std::env::var("VICTORY_VK_HOT_SHADER_OPT").ok().as_deref())
    })
}

fn hot_shader_opt_on(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

/// Build the merged override table: optional built-in [`HOT_SHADER_HASHES`] followed by
/// explicit file entries (explicit entries override matching hashes field-by-field).
fn build_programs(hot_on: bool, explicit: Vec<(String, Override)>) -> Vec<(String, Override)> {
    let mut programs: Vec<(String, Override)> = if hot_on {
        HOT_SHADER_HASHES
            .iter()
            .map(|h| ((*h).to_owned(), HOT_SHADER_OVERRIDE))
            .collect()
    } else {
        Vec::new()
    };
    for (hash, ov) in explicit {
        if let Some((_, existing)) = programs.iter_mut().find(|(h, _)| h == &hash) {
            if ov.mul_legacy.is_some() {
                existing.mul_legacy = ov.mul_legacy;
            }
            if ov.f16_native.is_some() {
                existing.f16_native = ov.f16_native;
            }
            if ov.waterfall_local.is_some() {
                existing.waterfall_local = ov.waterfall_local;
            }
            if ov.robust_narrow.is_some() {
                existing.robust_narrow = ov.robust_narrow;
            }
        } else {
            programs.push((hash, ov));
        }
    }
    programs
}

/// The file as read: the overrides by hash prefix.
struct Loaded {
    programs: Vec<(String, Override)>,
}

fn loaded() -> Option<&'static Loaded> {
    static FILE: OnceLock<Option<Loaded>> = OnceLock::new();
    FILE.get_or_init(|| {
        let explicit = match std::env::var_os("VICTORY_SHADER_OVERRIDES") {
            Some(path) => match std::fs::read(&path) {
                Ok(bytes) => {
                    let (programs, problems) = parse(&String::from_utf8_lossy(&bytes));
                    for p in &problems {
                        eprintln!("victory-shader: VICTORY_SHADER_OVERRIDES: {p}");
                    }
                    programs
                }
                Err(_) => {
                    eprintln!(
                        "victory-shader: VICTORY_SHADER_OVERRIDES {} unreadable: no file overrides",
                        std::path::Path::new(&path).display()
                    );
                    Vec::new()
                }
            },
            None => Vec::new(),
        };
        let programs = build_programs(hot_shader_opt(), explicit);
        if programs.is_empty() {
            None
        } else {
            Some(Loaded { programs })
        }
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
            "robust_narrow" => {
                o.robust_narrow = flag(value);
                o.robust_narrow.is_some()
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

/// Per-program cache-key suffix for title hash `hash` (empty string `""` when that program
/// has no override in `VICTORY_SHADER_OVERRIDES`, so untouched shaders keep their exact key).
pub fn program_key(hash: &str) -> String {
    let Some(l) = loaded().filter(|l| !l.programs.is_empty()) else {
        return String::new();
    };
    program_key_in(&l.programs, hash)
}

/// Per-program cache-key suffix for raw console `container` bytes (empty string `""` when
/// that program has no override in `VICTORY_SHADER_OVERRIDES`).
pub fn container_key(container: &[u8]) -> String {
    let Some(l) = loaded().filter(|l| !l.programs.is_empty()) else {
        return String::new();
    };
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    program_key_in(&l.programs, &hash)
}

/// Pure helper for [`program_key`] / [`container_key`] (used in unit tests).
fn program_key_in(programs: &[(String, Override)], hash: &str) -> String {
    let hash = hash.to_ascii_lowercase();
    find(programs, &hash).map_or(String::new(), Override::cache_key)
}

/// Whether any loaded override enables `f16_native`.
pub(crate) fn any_f16_native() -> bool {
    loaded().is_some_and(|l| l.programs.iter().any(|(_, o)| o.f16_native == Some(true)))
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
             f16_native = true\nrobust_narrow = true\n\n[191ECAED]\nwaterfall_local = 1\nwave = 32\n[nothex]\nx = 1\n",
        );
        assert_eq!(p.len(), 2, "{p:?}");
        assert_eq!(p[0].0, "e4a9f58e3acfcf7b");
        assert_eq!(p[0].1.mul_legacy, Some(2));
        assert_eq!(p[0].1.f16_native, Some(true));
        assert_eq!(p[0].1.robust_narrow, Some(true));
        assert_eq!(p[1].0, "191ecaed");
        assert_eq!(p[1].1.waterfall_local, Some(true));
        assert_eq!(p[1].1.robust_narrow, None);
        // `wave` is not a choice here, and a bad header is said
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(find(&p, "191ecaed66eea3b1").is_some());
        assert!(find(&p, "0000000000000000").is_none());
    }

    #[test]
    fn overrides_program_key_is_empty_for_untouched_and_distinct_for_overridden() {
        let (p, problems) = parse(
            "[e4a9f58e3acfcf7b]\nmul_legacy = \"plain\"\nf16_native = true\n\n\
             [191ecaed]\nrobust_narrow = true\n\n\
             [deadbeef]\n",
        );
        assert!(problems.is_empty(), "{problems:?}");
        // Untouched program: exact empty string, identical to no overrides file.
        assert_eq!(program_key_in(&p, "0000000000000000"), "");
        assert_eq!(
            program_key_in(&p, "0000000000000000"),
            program_key_in(&[], "0000000000000000")
        );
        // Empty section: also empty string.
        assert_eq!(program_key_in(&p, "deadbeef01234567"), "");
        // Overridden programs: distinct non-empty keys.
        let k1 = program_key_in(&p, "e4a9f58e3acfcf7b");
        let k2 = program_key_in(&p, "191ecaed66eea3b1");
        assert!(!k1.is_empty());
        assert!(!k2.is_empty());
        assert_ne!(k1, k2);
        // Changing one field changes only that program's key.
        let (p2, _) = parse("[e4a9f58e3acfcf7b]\nmul_legacy = \"exact\"\nf16_native = true\n");
        assert_ne!(program_key_in(&p2, "e4a9f58e3acfcf7b"), k1);
        assert_eq!(program_key_in(&p2, "0000000000000000"), "");
    }

    #[test]
    fn overrides_with_program_sets_and_restores_the_current_one() {
        assert!(current().is_none());
        // (b"DXBC" is not in the built-in table or any file: `f` runs as is)
        let seen = with_program(b"DXBC", || current().is_some());
        assert!(!seen);
        assert!(current().is_none());
    }

    #[test]
    fn hot_shader_table_and_switch_behave_as_specified() {
        assert!(hot_shader_opt_on(None));
        assert!(hot_shader_opt_on(Some("1")));
        assert!(hot_shader_opt_on(Some("")));
        assert!(!hot_shader_opt_on(Some("0")));
        assert!(!hot_shader_opt_on(Some(" 0 ")));

        assert_eq!(HOT_SHADER_HASHES.len(), 173);
        let mut seen = std::collections::HashSet::new();
        for h in HOT_SHADER_HASHES {
            assert_eq!(h.len(), 16, "hash must be 16 hex digits: {h}");
            assert!(
                h.chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "hash must be lowercase hex: {h}"
            );
            assert!(seen.insert(*h), "duplicate hash in HOT_SHADER_HASHES: {h}");
        }

        // Built-in enabled, no explicit file: hot hashes get the exact override key,
        // untouched hashes stay bit-identically empty.
        let p = build_programs(true, Vec::new());
        assert_eq!(p.len(), 173);
        assert_eq!(program_key_in(&p, "0000000000000000"), "");
        assert_eq!(program_key_in(&p, "deadbeef01234567"), "");
        let expected_key = " override:mul_legacy=2,f16_native=1,robust_narrow=1";
        for h in HOT_SHADER_HASHES {
            assert_eq!(program_key_in(&p, h), expected_key);
        }

        // Explicit env entry overrides matching built-in entry field-by-field and can add new ones.
        let (explicit, problems) = parse(
            "[19acd330dacc8f32]\nmul_legacy = \"exact\"\n\n[deadbeef01234567]\nf16_native = true\n",
        );
        assert!(problems.is_empty(), "{problems:?}");
        let merged = build_programs(true, explicit);
        assert_eq!(merged.len(), 174);
        assert_eq!(
            program_key_in(&merged, "19acd330dacc8f32"),
            " override:mul_legacy=1,f16_native=1,robust_narrow=1"
        );
        assert_eq!(
            program_key_in(&merged, "deadbeef01234567"),
            " override:f16_native=1"
        );
        assert_eq!(program_key_in(&merged, "0000000000000000"), "");

        // With hot_shader_opt off, only explicit entries remain.
        let (explicit_only, _) = parse("[deadbeef01234567]\nf16_native = true\n");
        let off = build_programs(false, explicit_only);
        assert_eq!(off.len(), 1);
        assert_eq!(program_key_in(&off, "19acd330dacc8f32"), "");
        assert_eq!(
            program_key_in(&off, "deadbeef01234567"),
            " override:f16_native=1"
        );
    }
}
