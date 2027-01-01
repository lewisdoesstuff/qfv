//! `victory warm`'s stamp (`pipelines/vk/warm-stamp.txt`): what the driver's
//! pipeline blob was warmed for, so a launcher or `victory run` can tell
//! whether a warm is needed without opening the card (`victory warm
//! --status`).
//!
//! A warmed pipeline is only of use to a run that asks the driver for the
//! same pipeline: the same build (its size and time), the same translation
//! (the translator, the converter's revision, the switches that change what
//! is emitted or how pipelines are laid out), the same driver and card (the
//! driver's cache is keyed by the card's `pipelineCacheUUID`). Where the exe
//! is does not matter: NVIDIA's driver would key its cache by that (fxceless:
//! the same pipelines loaded in 11 s from the path they were made from,
//! ~1,100 s from another), but is told a name of ours
//! (`victory_vk::shader::driver_cache`). The stamp keeps each of those as one
//! line, and what the warm did (every compute pipeline of the archive, a
//! list's core, a whole list), and [`status`] compares it with now, saying
//! which part changed.
//!
//! Everything in the identity is read without a backend: the converter's
//! options part of the revision is not (its float controls come from the
//! device; `vkpipe::revision_base`), the card's line stands for it.
//!
//! Version 2 (12-13): the switches part is made of **effective** values
//! ([`effective_switches`]), not the raw environment: a switch set to what
//! is also its default (`VICTORY_EARLY_DEPTH=1`, `VICTORY_SHADER_LOOP_LIMIT=
//! 1048576`, `VICTORY_WAVE_SELECTIVE_SKIPS=1`, ...) no longer makes a stamp
//! stale. And a warm says whether it primed every created PSO's shader
//! libraries (`--all-graphics`: [`Done::graphics`], [`Require::All`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The stamp's file, in the pipeline folder's `vk` folder.
pub const STAMP_FILE: &str = "warm-stamp.txt";

/// The driver's pipeline cache beside it (`victory_vk::shader::cache`), of a
/// driver that keeps none itself.
pub const BLOB_FILE: &str = "pipeline.blob";

/// The bytes the made pipelines take in pipeline folder `dir`: the blob, or
/// what the driver keeps itself. `None`: there are none.
pub fn on_disk(dir: &Path) -> Option<u64> {
    use victory_vk::shader::driver_cache;
    let vk = dir.join("vk");
    if let Some((bytes, _)) = driver_cache::kept_in(&driver_cache::folder(&vk)) {
        return Some(bytes);
    }
    std::fs::metadata(vk.join(BLOB_FILE)).ok().map(|m| m.len())
}

/// Removes what the driver kept in `dir` if it was made for another card or
/// another version of the driver than `now` (the stamp says for which): it
/// is never read again, and nobody else would clear it away.
pub fn clear_of_another_driver(dir: &Path, now: &Identity) {
    let known = |i: &Identity| Some(i.get("card").to_owned()).filter(|c| c.contains(" driver "));
    let was = read(dir).and_then(|s| known(&s.identity));
    if let (Some(was), Some(now)) = (was, known(now))
        && was != now
    {
        // (ours, not a folder the user has set)
        let _ = std::fs::remove_dir_all(
            dir.join("vk")
                .join(victory_vk::shader::driver_cache::FOLDER),
        );
    }
}

/// The stamp's format; a stamp of another is read as none (stale once).
pub const VERSION: u32 = 2;

/// The runtime switches, beyond the translator's own
/// (`victory_shader::emit::translation_switches`), that change the pipelines
/// a run asks for: the root layouts (W30 BDA roots, W33 one layout), ray
/// tracing, early depth, the converter's options, forced anisotropy (the
/// samplers baked into a pipeline), and the backend. Version 1 stamped them
/// raw; [`effective_switches`] reads each through its effective value (the
/// host's wave and view limits stay raw, [`RAW_SWITCHES`]).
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
    "VICTORY_VK_FORCE_AF",
    "VICTORY_VK_MESH_TRIM",
    "VICTORY_VK_W30_BDA_GROUP",
    "VICTORY_VK_ROBUST_NARROW",
    "VICTORY_SHADER_F16_NATIVE",
    "VICTORY_SHADER_LDS_BARRIER_OPT",
    "VICTORY_SHADER_WAVE64_PER_LANE",
    "VICTORY_SHADER_SLOT_BASE_PUSH",
    "VICTORY_SHADER_VEC_BDA",
    "VICTORY_SHADER_BARRIER_UAV_REACH",
    "VICTORY_SHADER_RO_SSBO",
    "VICTORY_SHADER_QUAD_SWIZZLE_FAST",
    "VICTORY_SHADER_VEC_SSBO",
    "VICTORY_SHADER_LDS_GUARD_COALESCE",
    "VICTORY_HOST_WAVE",
    "VICTORY_VIEW_LIMIT",
    "VICTORY_MEMORY_VIEW_LIMIT",
];

/// The identity's parts, in the order the stamp writes them.
pub const PARTS: [&str; 5] = ["build", "translator", "revision", "switches", "card"];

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

/// The key switches whose raw value the stamp keeps: the host's wave and
/// view limits (the translation settings name them as the backend sets
/// them, which `--status` cannot know without a device).
pub const RAW_SWITCHES: &[&str] = &[
    "VICTORY_HOST_WAVE",
    "VICTORY_VIEW_LIMIT",
    "VICTORY_MEMORY_VIEW_LIMIT",
];

/// Translation switches on unless `=0` (each read as `is_none_or(v != "0")`
/// in victory-shader: `sel_skips.rs`, `lower/exchange.rs`,
/// `lower/dpp_rev.rs`, `water_tile_slots.rs`, `ray_tile_rows.rs`): `=1` translates as unset
/// does, so the stamp drops it. (The translation cache still keys the raw
/// string: `VICTORY_WAVE_SELECTIVE_SKIPS=1` stays in the launcher's profile.)
pub const ON_UNLESS_ZERO: &[&str] = &[
    "VICTORY_WAVE_SELECTIVE_SKIPS",
    "VICTORY_WAVE_LDS_SYNC",
    "VICTORY_WAVE_EXCHANGE_OPT",
    "VICTORY_DPP_REV_SRC1",
    "VICTORY_HALF_STRADDLE",
    "VICTORY_WATER_TILE_SLOTS",
    "VICTORY_RAY_TILE_ROWS",
    // Wave H19 (`emit_spirv::options::skip_edges`, `victory_vk::desc::cbv_vec4`).
    "VICTORY_SHADER_SKIP_EDGES",
    "VICTORY_SHADER_VEC_BDA",
    "VICTORY_SHADER_BARRIER_UAV_REACH",
    "VICTORY_SHADER_RO_SSBO",
    "VICTORY_SHADER_QUAD_SWIZZLE_FAST",
    "VICTORY_SHADER_VEC_SSBO",
    "VICTORY_SHADER_LDS_GUARD_COALESCE",
    "VICTORY_VK_ROOT_CBV_A16",
    "VICTORY_VK_HEAP_CBV_VEC4",
];

/// The translation settings' parts the backend sets (`--status` has none):
/// left out of the stamp ([`RAW_SWITCHES`] stand for them).
const HOST_PARTS: &[&str] = &["host-wave=", "host-nvidia=", "view-limit=", "memory-limit="];

/// The stamp's switches part from the translation settings
/// (`victory_shader::emit::translation_settings`: the loop limit, early
/// depth rule, W19C bits, ray tracing, overrides... by value), the vk
/// pipeline switches by value (`w30=`, `w33=`, `af=`), the backend, and
/// [`RAW_SWITCHES`] raw. Leaves out what the backend sets, a W19C value
/// (`w19c-opt=` keys it), and the [`ON_UNLESS_ZERO`] switches at `1`.
pub fn effective_switches(
    settings: &str,
    w30: u32,
    w33: bool,
    force_af: u32,
    backend: &str,
    get: &dyn Fn(&str) -> Option<String>,
) -> String {
    let mut parts: Vec<String> = settings
        .split_whitespace()
        .filter(|t| !HOST_PARTS.iter().any(|p| t.starts_with(p)))
        .filter(|t| !t.starts_with("VICTORY_SHADER_W19C_OPT="))
        .filter(|t| {
            !ON_UNLESS_ZERO
                .iter()
                .any(|n| t.strip_prefix(n).and_then(|r| r.strip_prefix('=')) == Some("1"))
        })
        .map(str::to_owned)
        .collect();
    parts.push(format!("w30={w30}"));
    parts.push(format!("w33={}", u8::from(w33)));
    parts.push(format!("af={force_af}"));
    parts.push(format!("backend={backend}"));
    // `VICTORY_SHADER_MESH_HOIST` (on by default) re-keys mesh stages: only
    // its off value is stamped, so a default stamp stays as it was.
    if !victory_vk::shader::mesh_hoist::switch_on(get("VICTORY_SHADER_MESH_HOIST").as_deref()) {
        parts.push("mesh-hoist=0".into());
    }
    // `VICTORY_SHADER_GUARD_SIMPLIFY` (on by default) re-keys the stages it
    // rewrites: stamped the same way, only when off.
    if !victory_vk::shader::guard_simplify::switch_on(
        get("VICTORY_SHADER_GUARD_SIMPLIFY").as_deref(),
    ) {
        parts.push("guard-simplify=0".into());
    }
    // `VICTORY_VK_MESH_TRIM` re-keys the mesh stages it trims: stamped when it
    // is not the default.
    if let Some(part) = crate::vkpipe::mesh_trim_stamp(get("VICTORY_VK_MESH_TRIM").as_deref()) {
        parts.push(part.into());
    }
    // `VICTORY_VK_W30_BDA_GROUP` re-keys the stages whose loads it groups:
    // the same.
    if let Some(part) = crate::vkpipe::bda_group_stamp(get("VICTORY_VK_W30_BDA_GROUP").as_deref()) {
        parts.push(part.into());
    }
    let raw = switches_line(RAW_SWITCHES, get);
    if !raw.is_empty() {
        parts.push(raw);
    }
    parts.join(" ")
}

/// `VICTORY_VK_FORCE_AF`'s level as victory-vk reads it (`desc/cache.rs`
/// `force_af_override`): 2..=16, else 0 (off).
pub fn force_af(v: Option<&str>) -> u32 {
    v.and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v >= 2)
        .map_or(0, |v| v.min(16))
}

/// The backend, as the stamps name it (part of their identity).
const BACKEND: &str = "vk";

/// This process's [`effective_switches`].
fn switches_now() -> String {
    let get = |n: &str| std::env::var(n).ok();
    let (w30, w33) = (
        victory_vk::shader::layout::w30_bda_roots(),
        victory_vk::shader::pipeline::one_layout(),
    );
    effective_switches(
        &victory_shader::emit::translation_settings(),
        w30,
        w33,
        force_af(get("VICTORY_VK_FORCE_AF").as_deref()),
        BACKEND,
        &get,
    )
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

/// This process's identity: the size and time of `exe` (normally
/// `current_exe`), the translator, the converter's revision, the effective switches
/// ([`effective_switches`]) and the card. Opens no device (only an instance,
/// for the card's line). Call it after `vk_env`'s defaults are exported:
/// the translation settings it reads are kept for the process.
pub fn identity(exe: &Path) -> Identity {
    let build = std::fs::metadata(exe)
        .map(|m| {
            let secs = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!("{} bytes, modified {secs}", m.len())
        })
        .unwrap_or_else(|e| format!("unreadable ({e})"));
    let switches = switches_now();
    Identity::from_pairs([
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

fn revision() -> String {
    crate::vkpipe::revision_base()
}

/// The card's line, which has its driver's version.
pub(super) fn card() -> String {
    match victory_vk::identity::card() {
        Ok(c) => c.line(),
        Err(e) => format!("unknown ({e})"),
    }
}

/// What a warm did, beyond whom it was for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Done {
    /// Every compute pipeline of the shader archive (`warm --all-compute`)
    /// is made.
    pub compute: bool,
    /// Those of them the game is known to use are (`warm --all-compute`'s
    /// core): a start waits for no other.
    pub used: bool,
    /// The core of a list (the records worth playing on) is made.
    pub core: bool,
    /// Every record of the lists is made.
    pub lists: bool,
    /// `--all-graphics` ended: the shader libraries of every PSO the book
    /// held (this many `p` records, 0 for an empty book) are primed. `None`:
    /// never.
    pub graphics: Option<u32>,
}

impl Done {
    /// Both: what either did.
    pub fn and(&self, o: &Done) -> Done {
        Done {
            compute: self.compute || o.compute,
            used: self.used || o.used,
            core: self.core || o.core,
            lists: self.lists || o.lists,
            graphics: self.graphics.max(o.graphics),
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
            "# victory warm stamp: what the pipelines here were warmed for (victory warm --status)\n",
        );
        out.push_str(&format!("version {VERSION}\n"));
        for p in PARTS {
            out.push_str(&format!("{p} {}\n", self.identity.get(p)));
        }
        out.push_str(&format!("fingerprint {}\n", self.identity.fingerprint()));
        let yes = |b: bool| if b { "yes" } else { "no" };
        out.push_str(&format!("compute {}\n", yes(self.done.compute)));
        out.push_str(&format!("compute-used {}\n", yes(self.done.used)));
        out.push_str(&format!("core {}\n", yes(self.done.core)));
        out.push_str(&format!("lists-done {}\n", yes(self.done.lists)));
        out.push_str(&format!(
            "graphics {}\n",
            self.done
                .graphics
                .map_or_else(|| "no".to_owned(), |n| n.to_string())
        ));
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
        if fields.get("version").copied() != Some(VERSION.to_string().as_str()) {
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
                used: yes("compute-used"),
                core: yes("core"),
                lists: yes("lists-done"),
                graphics: fields.get("graphics").and_then(|g| g.trim().parse().ok()),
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
    /// And the compute pipelines the game uses made (or every one).
    Compute,
    /// And a list's core made too.
    Full,
    /// And an `--all-graphics` warm ended: its lists made and every created
    /// PSO's shader libraries primed.
    All,
}

impl Require {
    pub fn parse(s: &str) -> Option<Require> {
        match s.trim().to_ascii_lowercase().as_str() {
            "any" => Some(Require::Any),
            "compute" => Some(Require::Compute),
            "full" => Some(Require::Full),
            "all" => Some(Require::All),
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

/// [`status`] of pipeline folder `dir`, whose stamp is `stamp`: what it says
/// was warmed must still be there ([`on_disk`]).
pub fn status_in(dir: &Path, stamp: Option<&Stamp>, now: &Identity, require: Require) -> Status {
    let mut s = status(stamp, now, require);
    if stamp.is_some() && on_disk(dir).is_none() {
        s.fresh = false;
        s.reasons
            .push("the pipelines are gone from the cache folder".into());
    }
    s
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
    if require != Require::Any && !stamp.done.compute && !stamp.done.used {
        reasons.push(
            "the compute pipelines the game uses are not all warmed yet (victory warm --all-compute)"
                .into(),
        );
    }
    if require == Require::Full && !stamp.done.core && !stamp.done.lists {
        reasons.push("no list's core is warmed yet (victory warm --list)".into());
    }
    // An `--all-graphics` warm that ended has made its lists whole too.
    if require == Require::All && stamp.done.graphics.is_none() {
        reasons.push(
            "the created PSOs' shader libraries are not primed yet (victory warm --all-graphics)"
                .into(),
        );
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
                used: true,
                core: false,
                lists: false,
                graphics: None,
            },
            lists: vec!["a.txt.gz".into(), "vk-warm.txt".into()],
            written: 42,
        };
        let text = s.render();
        assert!(text.contains("\nversion 2\n"), "{text}");
        assert!(text.contains("\ngraphics no\n"), "{text}");
        // A stamp from before `compute-used` still reads.
        let old = Stamp::parse(&text.replace("compute-used yes\n", "")).unwrap();
        assert!(old.done.compute && !old.done.used);
        assert_eq!(Stamp::parse(&text), Some(s.clone()));
        // CRLF (a stamp copied around by hand) reads the same.
        assert_eq!(Stamp::parse(&text.replace('\n', "\r\n")), Some(s.clone()));
        // An edited part no longer matches the print.
        assert_eq!(Stamp::parse(&text.replace("driver 1", "driver 2")), None);
        assert_eq!(Stamp::parse(&text.replace("version 2", "version 9")), None);
        // A version 1 stamp (raw switches) is none: stale once.
        assert_eq!(Stamp::parse(&text.replace("version 2", "version 1")), None);
        assert_eq!(Stamp::parse(""), None);
        // An all-graphics warm's count reads back, an empty book's too.
        for n in [0, 51_234] {
            let g = Stamp {
                done: Done {
                    graphics: Some(n),
                    ..s.done.clone()
                },
                ..s.clone()
            };
            assert_eq!(Stamp::parse(&g.render()), Some(g));
        }
    }

    #[test]
    fn switches_are_effective_values() {
        // Version 2: a switch set to its default stamps as unset. A run's
        // settings with the launcher's old profile (W19C, selective skips
        // explicit; early depth and the loop limit are keyed by value in the
        // settings, never raw) and a bare run's are one stamp.
        let explicit = "loop-limit=1048576 group-sync=2 host-wave=32 host-nvidia=1 view-limit=0 shader-opt=63 opt=0 VICTORY_WAVE_SELECTIVE_SKIPS=1 VICTORY_SHADER_W19C_OPT=3 w19c-opt=3 early-depth=3 hw-rt=1 rq-miss-guard=1";
        let bare = "loop-limit=1048576 group-sync=2 host-wave=64 host-nvidia=0 view-limit=7 shader-opt=63 opt=0 w19c-opt=3 early-depth=3 hw-rt=1 rq-miss-guard=1";
        let none = |_: &str| None;
        let a = effective_switches(explicit, 1, true, 0, "vk", &none);
        let b = effective_switches(bare, 1, true, 0, "vk", &none);
        assert_eq!(a, b);
        assert_eq!(
            a,
            "loop-limit=1048576 group-sync=2 shader-opt=63 opt=0 w19c-opt=3 early-depth=3 hw-rt=1 rq-miss-guard=1 w30=1 w33=1 af=0 backend=vk"
        );
        // Those switches only reach the settings by value, never raw.
        let keyed = victory_shader::emit::translation_switches();
        for raw in [
            "VICTORY_EARLY_DEPTH",
            "VICTORY_EARLY_DEPTH_COVERAGE_LATE",
            "VICTORY_EARLY_DEPTH_KILL_LATE",
            "VICTORY_SHADER_LOOP_LIMIT",
        ] {
            assert!(!keyed.contains(&raw), "{raw} is keyed raw");
        }
        for n in ON_UNLESS_ZERO {
            assert!(keyed.contains(n), "{n} is not a translation switch");
        }
        // What changes a pipeline still changes the stamp: =0, another
        // layout, anisotropy, the backend, a host limit.
        let off = explicit.replace("SELECTIVE_SKIPS=1", "SELECTIVE_SKIPS=0");
        assert_ne!(effective_switches(&off, 1, true, 0, "vk", &none), a);
        assert_ne!(effective_switches(bare, 0, true, 0, "vk", &none), a);
        assert_ne!(effective_switches(bare, 1, false, 0, "vk", &none), a);
        assert_ne!(effective_switches(bare, 1, true, 16, "vk", &none), a);
        assert_ne!(effective_switches(bare, 1, true, 0, "other", &none), a);
        let wave = |n: &str| (n == "VICTORY_HOST_WAVE").then(|| "32".to_owned());
        assert_ne!(effective_switches(bare, 1, true, 0, "vk", &wave), a);
        let trim = |v: &str| {
            let get = |n: &str| (n == "VICTORY_VK_MESH_TRIM").then(|| v.to_string());
            effective_switches(bare, 1, true, 0, "vk", &get)
        };
        assert_eq!(trim("1"), a, "the default by name");
        assert_ne!(trim("0"), a);
        assert_ne!(trim("all"), a);
        assert_ne!(trim("all"), trim("0"));
        let bda = |v: &str| {
            let get = |n: &str| (n == "VICTORY_VK_W30_BDA_GROUP").then(|| v.to_string());
            effective_switches(bare, 1, true, 0, "vk", &get)
        };
        assert_eq!(bda("1"), a, "the default by name");
        assert_ne!(bda("0"), a);
        assert_ne!(bda("0"), trim("0"));
        // The anisotropy as its reader takes it.
        assert_eq!(force_af(None), 0);
        assert_eq!(force_af(Some("1")), 0);
        assert_eq!(force_af(Some(" 8 ")), 8);
        assert_eq!(force_af(Some("64")), 16);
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
                ..Done::default()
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
        // All: an --all-graphics warm that ended (an empty book counts).
        let all = status(Some(&warmed), &now, Require::All);
        assert!(!all.fresh);
        assert!(all.reasons[0].contains("all-graphics"), "{:?}", all.reasons);
        for n in [0, 9] {
            let primed = Stamp {
                done: Done {
                    graphics: Some(n),
                    core: true,
                    lists: true,
                    ..warmed.done.clone()
                },
                ..warmed.clone()
            };
            assert!(status(Some(&primed), &now, Require::All).fresh);
            assert!(status(Some(&primed), &now, Require::Full).fresh);
        }
        // ... and every compute pipeline.
        let no_compute = Stamp {
            done: Done {
                graphics: Some(1),
                ..Done::default()
            },
            ..warmed.clone()
        };
        assert!(!status(Some(&no_compute), &now, Require::All).fresh);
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
        // A warm stopped at its core: the compute the game uses is enough.
        let core = Stamp {
            done: Done {
                used: true,
                core: true,
                ..Done::default()
            },
            ..warmed.clone()
        };
        assert!(status(Some(&core), &now, Require::Compute).fresh);
        assert!(status(Some(&core), &now, Require::Full).fresh);
        assert!(!status(Some(&core), &now, Require::All).fresh);
        // The stamp is there, the pipelines are not.
        let dir = std::env::temp_dir().join(format!("victory-stamp-gone-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("vk")).unwrap();
        let s = status_in(&dir, Some(&warmed), &now, Require::Any);
        assert!(!s.fresh && s.reasons[0].contains("gone"), "{:?}", s.reasons);
        std::fs::write(dir.join("vk").join(BLOB_FILE), b"blob").unwrap();
        assert_eq!(on_disk(&dir), Some(4));
        assert!(status_in(&dir, Some(&warmed), &now, Require::Any).fresh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn another_drivers_pipelines_are_cleared_away() {
        let dir = std::env::temp_dir().join(format!("victory-stamp-drv-{}", std::process::id()));
        let kept = dir.join("vk").join("driver").join("GLCache");
        std::fs::create_dir_all(&kept).unwrap();
        let of = |n: u32| id(&format!("rtx 10de:2c05 driver {n:#x} device 0 cache 1"));
        // No stamp, the same driver, or one that is not known: they stay.
        clear_of_another_driver(&dir, &of(1));
        record(&dir, &of(1), &Done::default(), &[]).unwrap();
        clear_of_another_driver(&dir, &of(1));
        clear_of_another_driver(&dir, &id("unknown (no Vulkan loader)"));
        assert!(kept.is_dir());
        clear_of_another_driver(&dir, &of(2));
        assert!(!kept.is_dir());
        assert!(path(&dir).is_file());
        let _ = std::fs::remove_dir_all(dir);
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
                ..Done::default()
            }
        );
        // A later warm without --all-graphics keeps an earlier one's count.
        let primed = Done {
            graphics: Some(7),
            ..Done::default()
        };
        assert_eq!(primed.and(&core).graphics, Some(7));
        assert_eq!(core.and(&primed).graphics, Some(7));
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
        assert_eq!(Require::parse("all"), Some(Require::All));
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
