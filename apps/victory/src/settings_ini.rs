//! `settings.ini` into the title's `settings.xml`, for a run that was given
//! one (the actiVIty bench kit's console profiles).
//!
//! The kit writes `<data>/7952987A/settings.ini` into its save copy: `key =
//! value` lines in the snake_case names the larp-family builds read. This
//! build keeps those graphics settings in the title's own
//! `<data>/7952987A/storage/settings/settings.xml` (the title reads it at
//! start), so before the title starts the values of [`KEYS`] are written
//! there, and nothing else is: a file that is not there is not made (the
//! title writes its own), a tag the file does not have is not added, and a
//! key with no tag in [`KEYS`] (the quality words such as `tree_quality`,
//! `taa`, `scaling_mode`) is left out and named as left out.
//!
//! Without a `settings.ini` nothing here runs.
//!
//! The line the kit's check reads (`readback #N: key=value ...`) is made
//! from the patched `settings.xml` as it stands on disk, read again, and
//! lists only keys that were applied. It is the settings the title is given
//! at start, not a read of the title's live memory (the title's own
//! `applying()` settings code is not in this tree). A key whose value an
//! environment switch replaces after the title read the file
//! (`VICTORY_OUTPUT` for the output size, `VICTORY_FPS` or
//! `VICTORY_FRAME_RATE` for the frame rate) is left out of the line when
//! that switch asks for something else than the file holds.

use std::ops::Range;
use std::path::{Path, PathBuf};

/// How a key's value is written and read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `on`/`off` in the ini, `true`/`false` in the file.
    Flag,
    /// A whole number.
    Int,
    /// A real number, written to the file with six decimals.
    Real,
    /// `WxH` in the ini; `width` and `height` of the tag's element.
    Size,
}

/// One ini key: its tag in the file (`section/tag`, or `section/element` for
/// [`Kind::Size`]) and its kind.
struct Key {
    ini: &'static str,
    tag: &'static str,
    kind: Kind,
}

const fn key(ini: &'static str, tag: &'static str, kind: Kind) -> Key {
    Key { ini, tag, kind }
}

/// The keys this build can apply: the ones whose tag in `settings.xml` is
/// known. The names of the tags are the title's own (its file as the title
/// writes it); a few ini names differ from the tag's (the texture distances
/// are `texLodScale_*`, `texture_level_bias` is `manualMipBias`,
/// `object_detail_distance` is `lodScale`, `decoration_texture_shift` is
/// `decorationResolutionShift`, `frame_rate` is the video section's
/// `frameRateLimit`, `sync_interval` its `vSync`).
const KEYS: &[Key] = &[
    key("resolution", "video/resolutionFullscreen", Kind::Size),
    key("frame_rate", "video/frameRateLimit", Kind::Int),
    key("sync_interval", "video/vSync", Kind::Int),
    key("gamma", "graphics/gamma", Kind::Int),
    key("desired_fps", "graphics/desiredFPS", Kind::Int),
    key(
        "graphics_quality_preset",
        "graphics/graphicsQualityPreset",
        Kind::Real,
    ),
    key("motion_blur", "advancedGraphics/motionBlur", Kind::Flag),
    key(
        "motion_blur_limit",
        "advancedGraphics/motionBlurLimit",
        Kind::Real,
    ),
    key(
        "motion_blur_scale",
        "advancedGraphics/motionBlurScale",
        Kind::Real,
    ),
    key(
        "async_compute_enabled",
        "advancedGraphics/asyncComputeEnabled",
        Kind::Flag,
    ),
    key(
        "damage_models_enabled",
        "advancedGraphics/damageModelsEnabled",
        Kind::Flag,
    ),
    key(
        "decoration_texture_shift",
        "advancedGraphics/decorationResolutionShift",
        Kind::Int,
    ),
    key(
        "directional_screen_space_shadow_quality",
        "advancedGraphics/directionalScreenSpaceShadowQuality",
        Kind::Real,
    ),
    key("grass_lod", "advancedGraphics/grassLod", Kind::Real),
    key(
        "object_detail_distance",
        "advancedGraphics/lodScale",
        Kind::Real,
    ),
    key(
        "texture_distance_all",
        "advancedGraphics/texLodScale_Global",
        Kind::Real,
    ),
    key(
        "texture_distance_high_mat",
        "advancedGraphics/texLodScale_Mat_High",
        Kind::Real,
    ),
    key(
        "texture_distance_medium_mat",
        "advancedGraphics/texLodScale_Mat_Med",
        Kind::Real,
    ),
    key(
        "texture_distance_low_mat",
        "advancedGraphics/texLodScale_Mat_Low",
        Kind::Real,
    ),
    key(
        "texture_distance_buildings",
        "advancedGraphics/texLodScale_Buildings",
        Kind::Real,
    ),
    key(
        "texture_distance_objects",
        "advancedGraphics/texLodScale_Objects",
        Kind::Real,
    ),
    key(
        "texture_distance_hd_models",
        "advancedGraphics/texLodScale_HD",
        Kind::Real,
    ),
    key(
        "texture_distance_lone_hd",
        "advancedGraphics/texLodScale_OrphanHD",
        Kind::Real,
    ),
    key(
        "texture_distance_distant",
        "advancedGraphics/texLodScale_LOD",
        Kind::Real,
    ),
    key(
        "texture_distance_far_1",
        "advancedGraphics/texLodScale_SLOD1",
        Kind::Real,
    ),
    key(
        "texture_distance_far_2",
        "advancedGraphics/texLodScale_SLOD2",
        Kind::Real,
    ),
    key(
        "texture_distance_far_3",
        "advancedGraphics/texLodScale_SLOD3",
        Kind::Real,
    ),
    key(
        "texture_distance_far_4",
        "advancedGraphics/texLodScale_SLOD4",
        Kind::Real,
    ),
    key(
        "small_cull_threshold",
        "advancedGraphics/smallCullThreshold",
        Kind::Real,
    ),
    key(
        "texture_upgrades_a_frame",
        "advancedGraphics/maxTexUpgradesPerFrame",
        Kind::Int,
    ),
    key(
        "lens_flares_screen_res_div_exponent",
        "advancedGraphics/lensFlaresScreenResDivExponent",
        Kind::Int,
    ),
    key(
        "rt_lod_light_shadows",
        "advancedGraphics/rtLODLightShadows",
        Kind::Flag,
    ),
    key(
        "rt_dynamic_shadows",
        "advancedGraphics/rtDynamicShadows",
        Kind::Flag,
    ),
    key(
        "shadow_alpha_tinted_shadows",
        "advancedGraphics/shadowAlphaTintedShadows",
        Kind::Flag,
    ),
    key(
        "shadow_long_shadows",
        "advancedGraphics/shadowLongShadows",
        Kind::Flag,
    ),
    key(
        "shadow_particle_shadows",
        "advancedGraphics/shadowParticleShadows",
        Kind::Flag,
    ),
    key(
        "sharpen_intensity",
        "advancedGraphics/sharpenIntensity",
        Kind::Real,
    ),
    key(
        "ssro_sample_count",
        "advancedGraphics/ssroSampleCount",
        Kind::Int,
    ),
    key(
        "transfer_queues_enabled",
        "advancedGraphics/transferQueuesEnabled",
        Kind::Flag,
    ),
    key(
        "tree_tessellation_enabled",
        "advancedGraphics/treeTessellationEnabled",
        Kind::Flag,
    ),
    key(
        "vehicle_lod_bias",
        "advancedGraphics/vehicleLodBias",
        Kind::Real,
    ),
    key(
        "vehicle_hd_count",
        "advancedGraphics/vehicleHDCount",
        Kind::Int,
    ),
    key(
        "volumetrics_raymarch_resolution_unclamped",
        "advancedGraphics/volumetricsRaymarchResolutionUnclamped",
        Kind::Flag,
    ),
    key(
        "water_reflection_res_x",
        "advancedGraphics/waterReflectionResX",
        Kind::Int,
    ),
    key(
        "water_reflection_res_y",
        "advancedGraphics/waterReflectionResY",
        Kind::Int,
    ),
    key(
        "water_reflection_ssr",
        "advancedGraphics/waterReflectionSSR",
        Kind::Flag,
    ),
    key(
        "world_height_shadow_quality",
        "advancedGraphics/worldHeightShadowQuality",
        Kind::Real,
    ),
    key("map_msaa", "advancedGraphics/mapMSAA", Kind::Flag),
    key("vrs_enabled", "advancedGraphics/vrsEnabled", Kind::Flag),
    key(
        "texture_level_bias",
        "advancedGraphics/manualMipBias",
        Kind::Real,
    ),
];

/// The title's storage folder name under the data folder (and so the kit's
/// `7952987A`), for the tests; a run uses the title's own id.
#[cfg(test)]
const TITLE_ID: &str = "7952987A";

/// `key = value` lines of an ini, keys lower case, in file order, the last
/// of a repeated key winning. `[sections]` and `;`/`#` comment lines are
/// skipped and ` ; text` after a value is cut.
pub fn parse_ini(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in text.trim_start_matches('\u{feff}').lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with([';', '#', '[']) {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim().to_ascii_lowercase();
        let v = v.split(';').next().unwrap_or("").trim().to_owned();
        if k.is_empty() {
            continue;
        }
        match out.iter_mut().find(|(have, _)| *have == k) {
            Some(slot) => slot.1 = v,
            None => out.push((k, v)),
        }
    }
    out
}

/// What to write for one key: `(tag, text)` pairs (two for a size).
type Writes = Vec<(String, String)>;

/// `value` as the file wants it for `key`, or why not.
fn file_values(key: &Key, value: &str) -> Result<Writes, String> {
    let bad = |what: &str| format!("{what} expected, got `{value}`");
    match key.kind {
        Kind::Flag => match value.to_ascii_lowercase().as_str() {
            "on" | "true" | "1" | "yes" => Ok(vec![(key.tag.to_owned(), "true".to_owned())]),
            "off" | "false" | "0" | "no" => Ok(vec![(key.tag.to_owned(), "false".to_owned())]),
            _ => Err(bad("on or off")),
        },
        Kind::Int => value
            .parse::<i64>()
            .map(|n| vec![(key.tag.to_owned(), n.to_string())])
            .map_err(|_| bad("a whole number")),
        Kind::Real => value
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| vec![(key.tag.to_owned(), format!("{v:.6}"))])
            .ok_or_else(|| bad("a number")),
        Kind::Size => victory_loader::resolution::parse_output(value)
            .map(|(w, h)| {
                vec![
                    (format!("{}/width", key.tag), w.to_string()),
                    (format!("{}/height", key.tag), h.to_string()),
                ]
            })
            .ok_or_else(|| bad("one of the title's sizes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160)")),
    }
}

/// `xml` with comments and CDATA blanked byte for byte: searches skip them,
/// offsets still fit `xml`.
fn mask(xml: &str) -> String {
    let mut bytes = xml.as_bytes().to_vec();
    for (open, close) in [("<!--", "-->"), ("<![CDATA[", "]]>")] {
        let mut from = 0;
        while let Some(at) = xml[from..].find(open) {
            let start = from + at;
            let end = xml[start..]
                .find(close)
                .map_or(xml.len(), |e| start + e + close.len());
            bytes[start..end].fill(b' ');
            from = end;
        }
    }
    // Only ASCII was written over whole characters.
    String::from_utf8(bytes).unwrap_or_default()
}

/// An element found in a range: its start tag, whether it has content, and
/// the range of that content.
struct Element {
    open: Range<usize>,
    content: Range<usize>,
}

/// The first `<tag ...>` in `range` of `masked` (`<tag ... />` has an empty
/// content).
fn find(masked: &str, range: Range<usize>, tag: &str) -> Option<Element> {
    let needle = format!("<{tag}");
    let mut from = range.start;
    while let Some(at) = masked[from..range.end].find(&needle) {
        let start = from + at;
        let after = start + needle.len();
        from = after;
        let next = masked.as_bytes().get(after).copied()?;
        if !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>') {
            continue; // `<tagX`: another element
        }
        let gt = after + masked[after..range.end].find('>')?;
        let open = start..gt + 1;
        if masked.as_bytes()[gt - 1] == b'/' {
            return Some(Element {
                content: open.end..open.end,
                open,
            });
        }
        let close = format!("</{tag}>");
        let end = open.end + masked[open.end..range.end].find(&close)?;
        return Some(Element {
            content: open.end..end,
            open,
        });
    }
    None
}

const ROOT: &str = "rage__fwSystemSettingsCollection";

/// The start tag of the element at `path` (`a/b/c`, from the root), if the
/// file has it.
fn locate(masked: &str, path: &str) -> Option<Range<usize>> {
    let root = find(masked, 0..masked.len(), ROOT)?;
    let mut content = root.content;
    let mut tags = path.split('/').peekable();
    while let Some(tag) = tags.next() {
        let el = find(masked, content.clone(), tag)?;
        if tags.peek().is_none() {
            return Some(el.open);
        }
        content = el.content;
    }
    None
}

/// The start tag's `value="..."` text range.
fn value_range(xml: &str, tag: Range<usize>) -> Option<Range<usize>> {
    let text = &xml[tag.clone()];
    for quote in ['"', '\''] {
        let key = format!("value={quote}");
        if let Some(at) = text.find(&key) {
            let from = at + key.len();
            let len = text[from..].find(quote)?;
            return Some(tag.start + from..tag.start + from + len);
        }
    }
    None
}

/// The value of the tag at `path`, if the file has it with one.
fn read_tag<'a>(xml: &'a str, masked: &str, path: &str) -> Option<&'a str> {
    let open = locate(masked, path)?;
    let at = value_range(xml, open)?;
    Some(&xml[at])
}

/// `xml` with each `(tag path, value)` set. A tag the file does not have
/// (or has without a `value`) is not added: it is returned in the second
/// list. Everything else stays byte for byte. `Err` if `xml` is not a
/// settings collection.
pub fn patch(xml: &str, writes: &[(String, String)]) -> Result<(String, Vec<String>), String> {
    let mut xml = xml.to_owned();
    if find(&mask(&xml), 0..xml.len(), ROOT).is_none() {
        return Err(format!("no <{ROOT}> element"));
    }
    let mut missing = Vec::new();
    for (path, value) in writes {
        // Offsets move after a change, so the mask is made again each time
        // (the file is a few KB).
        let masked = mask(&xml);
        let at = locate(&masked, path).and_then(|open| value_range(&xml, open));
        match at {
            Some(at) => xml.replace_range(at, value),
            None => missing.push(path.clone()),
        }
    }
    Ok((xml, missing))
}

/// What became of the ini.
#[derive(Debug, Default, PartialEq)]
pub struct Report {
    /// The ini keys written into the file, in the ini's order.
    pub applied: Vec<String>,
    /// Keys with no tag known here (named, not applied).
    pub no_tag: Vec<String>,
    /// Keys not applied, and why (a bad value; a tag the file lacks).
    pub refused: Vec<(String, String)>,
    /// Whether the file's text changed.
    pub changed: bool,
    /// `key=value` of the applied keys, read back from the file.
    pub readback: Vec<(String, String)>,
}

/// What the environment replaces after the title has read the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overrides {
    /// `VICTORY_OUTPUT` (a size the title has a mode for).
    pub output: Option<(u32, u32)>,
    /// `VICTORY_FPS`, `VICTORY_FRAME_RATE` (`Some(0)`: unlimited).
    pub frame_rate: Option<u32>,
}

impl Overrides {
    /// From the environment, as the loader reads it.
    pub fn from_env() -> Overrides {
        Overrides {
            output: std::env::var("VICTORY_OUTPUT")
                .ok()
                .and_then(|s| victory_loader::resolution::parse_output(&s)),
            frame_rate: victory_loader::frame_rate::asked_rate(),
        }
    }
}

/// A key's value as the readback line spells it, from the file's text, or
/// `None` when the file holds something this cannot spell.
fn spell(kind: Kind, text: &str) -> Option<String> {
    match kind {
        Kind::Flag => match text.trim() {
            "true" => Some("on".to_owned()),
            "false" => Some("off".to_owned()),
            _ => None,
        },
        Kind::Int => text.trim().parse::<i64>().ok().map(|n| n.to_string()),
        Kind::Real => text
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| {
                if v == 0.0 {
                    "0".to_owned()
                } else {
                    v.to_string()
                }
            }),
        Kind::Size => None,
    }
}

/// Applies `ini` to `xml`: the patched text and the report. `Err` if `xml`
/// is not a settings collection.
pub fn apply_text(
    ini: &[(String, String)],
    xml: &str,
    overrides: Overrides,
) -> Result<(String, Report), String> {
    let mut report = Report::default();
    let mut writes: Vec<(String, String)> = Vec::new();
    let mut wrote: Vec<&Key> = Vec::new();
    for (name, value) in ini {
        let Some(key) = KEYS.iter().find(|k| k.ini == name) else {
            report.no_tag.push(name.clone());
            continue;
        };
        match file_values(key, value) {
            Ok(w) => {
                writes.extend(w);
                wrote.push(key);
            }
            Err(why) => report.refused.push((name.clone(), why)),
        }
    }
    let (new, missing) = patch(xml, &writes)?;
    // A key is applied when every tag it writes is in the file.
    let mut applied: Vec<&Key> = Vec::new();
    for key in wrote {
        // (A size writes `<tag>/width` and `<tag>/height`; one tag's name
        // may start another's, as `motionBlur` does `motionBlurLimit`.)
        let lacks = missing
            .iter()
            .any(|m| m == key.tag || m.strip_prefix(key.tag).is_some_and(|r| r.starts_with('/')));
        if lacks {
            report.refused.push((
                key.ini.to_owned(),
                format!("{} is not in settings.xml", key.tag),
            ));
        } else {
            applied.push(key);
        }
    }
    report.changed = new != xml;
    report.applied = applied.iter().map(|k| k.ini.to_owned()).collect();
    // Read the new text again for the line; a key whose value the file
    // does not hold as written is not listed.
    let masked = mask(&new);
    for key in applied {
        let line = match key.kind {
            Kind::Size => {
                let w = read_tag(&new, &masked, &format!("{}/width", key.tag));
                let h = read_tag(&new, &masked, &format!("{}/height", key.tag));
                match (
                    w.and_then(|w| w.trim().parse::<u32>().ok()),
                    h.and_then(|h| h.trim().parse::<u32>().ok()),
                ) {
                    (Some(w), Some(h)) if overrides.output.is_none_or(|o| o == (w, h)) => {
                        Some(format!("{w}x{h}"))
                    }
                    _ => None,
                }
            }
            kind => read_tag(&new, &masked, key.tag)
                .and_then(|t| spell(kind, t))
                .filter(|v| {
                    // The loader replaces the rate after the file is read.
                    key.ini != "frame_rate"
                        || overrides
                            .frame_rate
                            .is_none_or(|r| v.parse::<u32>().ok() == Some(r))
                }),
        };
        if let Some(v) = line {
            report.readback.push((key.ini.to_owned(), v));
        }
    }
    Ok((new, report))
}

/// `readback #n: key=value key=value ...` (the line the kit's check reads).
pub fn readback_line(n: u32, pairs: &[(String, String)]) -> String {
    let mut line = format!("readback #{n}:");
    for (k, v) in pairs {
        line.push(' ');
        line.push_str(k);
        line.push('=');
        line.push_str(v);
    }
    line
}

/// The `settings.ini` beside the title's `storage` folder, and the
/// `settings.xml` in it.
pub fn paths(storage: &Path) -> (PathBuf, PathBuf) {
    let ini = storage.parent().unwrap_or(storage).join("settings.ini");
    let xml = storage.join("settings").join("settings.xml");
    (ini, xml)
}

/// What [`run`] did, for the caller to print.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    /// No `settings.ini`: nothing was done.
    NoIni,
    /// The ini is there, nothing could be applied (said why).
    Skipped(String),
    Done(Report),
}

/// Applies a `settings.ini` beside `storage` to its `settings.xml`, when
/// there is one. The file is written (through a temporary one) only if its
/// text changes; the first time it does, its old text is kept beside it as
/// `settings.xml.pre-ini`.
pub fn run(storage: &Path, overrides: Overrides) -> Outcome {
    let (ini, xml) = paths(storage);
    let ini_text = match std::fs::read(&ini) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Outcome::NoIni,
        Err(e) => return Outcome::Skipped(format!("{}: {e}", ini.display())),
    };
    let old = match std::fs::read_to_string(&xml) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Outcome::Skipped(format!(
                "{} is not there (the title writes its own); nothing applied",
                xml.display()
            ));
        }
        Err(e) => return Outcome::Skipped(format!("{}: {e}", xml.display())),
    };
    let (new, report) = match apply_text(&parse_ini(&ini_text), &old, overrides) {
        Ok(done) => done,
        Err(why) => return Outcome::Skipped(format!("{}: {why}; nothing applied", xml.display())),
    };
    if report.changed {
        let keep = xml.with_extension("xml.pre-ini");
        let written = (|| {
            if !keep.exists() {
                std::fs::write(&keep, &old)?;
            }
            let tmp = xml.with_extension("xml.tmp");
            std::fs::write(&tmp, new.as_bytes())?;
            std::fs::rename(&tmp, &xml)
        })();
        if let Err(e) = written {
            return Outcome::Skipped(format!("{}: {e}; nothing applied", xml.display()));
        }
    }
    Outcome::Done(report)
}

/// Prints what [`run`] did: a summary line and, when keys were applied, the
/// `readback #1:` line. (One apply per run: the number is 1.)
pub fn say(outcome: &Outcome) {
    match outcome {
        Outcome::NoIni => {}
        Outcome::Skipped(why) => println!("settings.ini   not applied: {why}"),
        Outcome::Done(r) => {
            println!(
                "settings.ini   {} keys written to settings.xml ({}); {} not applied",
                r.applied.len(),
                if r.changed {
                    "file changed"
                } else {
                    "file already so"
                },
                r.no_tag.len() + r.refused.len()
            );
            if !r.no_tag.is_empty() {
                println!(
                    "settings.ini   no such setting in settings.xml, the title keeps its own: {}",
                    r.no_tag.join(" ")
                );
            }
            for (k, why) in &r.refused {
                println!("settings.ini   {k} not applied: {why}");
            }
            if !r.readback.is_empty() {
                println!("{}", readback_line(1, &r.readback));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A settings file as the title writes it (reduced), CRLF like the real one.
    fn xml() -> String {
        let text = r#"<?xml version="1.0" encoding="UTF-8"?>

<rage__fwSystemSettingsCollection>
  <versionMajor value="6" />
  <graphics>
    <gamma value="15" />
    <anisotropicFiltering value="0" />
    <desiredFPS value="30" />
    <graphicsQualityPreset value="0.000000" />
  </graphics>
  <advancedGraphics>
    <motionBlur value="true" />
    <grassLod value="1.000000" />
    <lodScale value="1.000000" />
    <texLodScale_Global value="1.000000" />
    <texLodScale_LOD value="2.000000" />
    <texLodScale_SLOD1 value="4.000000" />
    <maxTexUpgradesPerFrame value="5" />
    <shadowAlphaTintedShadows value="true" />
    <vehicleHDCount value="2" />
    <manualMipBias value="0.000000" />
    <!-- <grassLod value="9.000000" /> -->
  </advancedGraphics>
  <video>
    <uiResolution>
      <width value="3840" />
      <height value="2160" />
    </uiResolution>
    <resolutionFullscreen>
      <width value="3840" />
      <height value="2160" />
    </resolutionFullscreen>
    <frameRateLimit value="30" />
    <vSync value="2" />
  </video>
  <videoCardDescription>Xbox Series X</videoCardDescription>
</rage__fwSystemSettingsCollection>
"#;
        text.replace('\n', "\r\n")
    }

    fn ini(text: &str) -> Vec<(String, String)> {
        parse_ini(text)
    }

    fn get<'a>(r: &'a Report, key: &str) -> Option<&'a str> {
        r.readback
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn the_ini_is_read_as_the_kit_writes_it() {
        let text = "; Fair-test console profile: series-s.\r\n[picture]\r\nresolution = 1920x1080\r\nframe_rate = 60 ; console 30\r\n\r\n[untested]\r\nMotion_Blur = on\r\n# a note\r\nnot a line\r\nframe_rate = 61\r\n";
        assert_eq!(
            parse_ini(text),
            vec![
                ("resolution".to_owned(), "1920x1080".to_owned()),
                // The last line of a key wins; the comment after the value is cut.
                ("frame_rate".to_owned(), "61".to_owned()),
                ("motion_blur".to_owned(), "on".to_owned()),
            ]
        );
        // A byte order mark in front does not hide the first key.
        assert_eq!(parse_ini("\u{feff}gamma=15\n")[0].0, "gamma");
    }

    #[test]
    fn values_are_written_in_the_files_formats() {
        let text = "gamma = 12\nmotion_blur = off\ngrass_lod = 0.8\ntexture_distance_far_1 = 4\ndesired_fps = 60\nresolution = 1920x1080\nframe_rate = 60\nsync_interval = 1\ntexture_level_bias = -1.5\nvehicle_hd_count = 0\nshadow_alpha_tinted_shadows = off\ntexture_upgrades_a_frame = 7\n";
        let (new, r) = apply_text(&ini(text), &xml(), Overrides::default()).unwrap();
        assert!(new.contains("<gamma value=\"12\" />"));
        assert!(new.contains("<motionBlur value=\"false\" />"));
        assert!(new.contains("<grassLod value=\"0.800000\" />"));
        assert!(new.contains("<texLodScale_SLOD1 value=\"4.000000\" />"));
        assert!(new.contains("<desiredFPS value=\"60\" />"));
        assert!(new.contains("<frameRateLimit value=\"60\" />"));
        assert!(new.contains("<vSync value=\"1\" />"));
        assert!(new.contains("<manualMipBias value=\"-1.500000\" />"));
        assert!(new.contains("<vehicleHDCount value=\"0\" />"));
        assert!(new.contains("<shadowAlphaTintedShadows value=\"false\" />"));
        assert!(new.contains("<maxTexUpgradesPerFrame value=\"7\" />"));
        assert!(r.changed);
        assert!(r.no_tag.is_empty() && r.refused.is_empty(), "{r:?}");
    }

    #[test]
    fn the_output_size_goes_to_the_fullscreen_element_only() {
        let (new, r) =
            apply_text(&ini("resolution = 1920x1080"), &xml(), Overrides::default()).unwrap();
        let ui = new.find("<uiResolution>").unwrap();
        let full = new.find("<resolutionFullscreen>").unwrap();
        // The ui resolution keeps its size, the fullscreen one is changed.
        assert!(new[ui..full].contains("<width value=\"3840\" />"));
        assert!(new[full..].contains("<width value=\"1920\" />"));
        assert!(new[full..].contains("<height value=\"1080\" />"));
        assert_eq!(get(&r, "resolution"), Some("1920x1080"));
    }

    #[test]
    fn everything_else_stays_byte_for_byte() {
        let before = xml();
        let (after, _) = apply_text(
            &ini("gamma = 15\nmotion_blur = on"),
            &before,
            Overrides::default(),
        )
        .unwrap();
        // The values asked for are the ones already there: no change at all.
        assert_eq!(before, after);
        let (after, r) = apply_text(&ini("gamma = 14"), &before, Overrides::default()).unwrap();
        assert_eq!(
            after,
            before.replace("<gamma value=\"15\" />", "<gamma value=\"14\" />")
        );
        // The file's line ends are as they were.
        assert_eq!(after.matches('\n').count(), after.matches("\r\n").count());
        assert!(r.changed);
        // A tag inside a comment is not the tag.
        assert!(after.contains("<!-- <grassLod value=\"9.000000\" /> -->"));
        let (after, _) =
            apply_text(&ini("grass_lod = 0.5"), &before, Overrides::default()).unwrap();
        assert!(after.contains("<!-- <grassLod value=\"9.000000\" /> -->"));
        assert!(after.contains("<grassLod value=\"0.500000\" />"));
    }

    #[test]
    fn the_readback_has_only_what_was_applied() {
        let text = "gamma = 15\ngrass_lod = 0.8\nmotion_blur = on\ntexture_quality = medium\ntaa = 2\nscaling_mode = 1/1\nresolution = 1920x1080\nfrequent_thing = 1\n";
        let (_, r) = apply_text(&ini(text), &xml(), Overrides::default()).unwrap();
        assert_eq!(
            r.readback,
            vec![
                ("gamma".to_owned(), "15".to_owned()),
                ("grass_lod".to_owned(), "0.8".to_owned()),
                ("motion_blur".to_owned(), "on".to_owned()),
                ("resolution".to_owned(), "1920x1080".to_owned()),
            ]
        );
        // The quality words and unknown keys are named, not read back.
        assert_eq!(
            r.no_tag,
            vec!["texture_quality", "taa", "scaling_mode", "frequent_thing"]
        );
        assert_eq!(
            readback_line(1, &r.readback),
            "readback #1: gamma=15 grass_lod=0.8 motion_blur=on resolution=1920x1080"
        );
        // The numbers are spelled as the profile's expectations spell them.
        let (_, r) = apply_text(
            &ini("graphics_quality_preset = 0\ntexture_distance_all = 1.0\ntexture_level_bias = -1.5\ntexture_distance_high_mat = 0.25\nmotion_blur_limit = 16"),
            &xml(),
            Overrides::default(),
        )
        .unwrap();
        // (motion_blur_limit has no tag in this reduced file: not applied.)
        assert_eq!(get(&r, "graphics_quality_preset"), Some("0"));
        assert_eq!(get(&r, "texture_distance_all"), Some("1"));
        assert_eq!(get(&r, "texture_level_bias"), Some("-1.5"));
        assert_eq!(get(&r, "motion_blur_limit"), None);
        assert!(
            r.refused
                .iter()
                .any(|(k, why)| k == "motion_blur_limit" && why.contains("not in settings.xml"))
        );
        // And is named by the line the kit reads, which never lists it.
        assert!(!readback_line(1, &r.readback).contains("motion_blur_limit"));
    }

    #[test]
    fn a_bad_value_is_refused_and_not_read_back() {
        let text = "motion_blur = maybe\ngamma = loud\ngrass_lod = inf\nresolution = 1234x567\nframe_rate = 60";
        let (new, r) = apply_text(&ini(text), &xml(), Overrides::default()).unwrap();
        let refused: Vec<&str> = r.refused.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(refused, ["motion_blur", "gamma", "grass_lod", "resolution"]);
        assert_eq!(r.applied, ["frame_rate"]);
        assert_eq!(r.readback, vec![("frame_rate".to_owned(), "60".to_owned())]);
        assert!(new.contains("<gamma value=\"15\" />"));
        assert!(new.contains("<motionBlur value=\"true\" />"));
    }

    #[test]
    fn a_switch_that_replaces_a_value_later_keeps_that_key_out_of_the_line() {
        let text = "resolution = 1920x1080\nframe_rate = 60\ngamma = 15";
        // Same as the file holds: the line has it.
        let same = Overrides {
            output: Some((1920, 1080)),
            frame_rate: Some(60),
        };
        let (_, r) = apply_text(&ini(text), &xml(), same).unwrap();
        assert_eq!(get(&r, "resolution"), Some("1920x1080"));
        assert_eq!(get(&r, "frame_rate"), Some("60"));
        // Something else: the file's value is not what runs, so it is left out
        // (but it was written, and says so).
        let other = Overrides {
            output: Some((2560, 1440)),
            frame_rate: Some(0),
        };
        let (new, r) = apply_text(&ini(text), &xml(), other).unwrap();
        assert_eq!(get(&r, "resolution"), None);
        assert_eq!(get(&r, "frame_rate"), None);
        assert_eq!(get(&r, "gamma"), Some("15"));
        assert!(r.applied.contains(&"resolution".to_owned()));
        assert!(new.contains("<frameRateLimit value=\"60\" />"));
    }

    #[test]
    fn a_file_that_is_not_settings_is_left_alone() {
        assert!(apply_text(&ini("gamma = 15"), "<other />", Overrides::default()).is_err());
        assert!(apply_text(&ini("gamma = 15"), "", Overrides::default()).is_err());
    }

    #[test]
    fn a_tag_the_file_lacks_is_not_added() {
        let small = "<rage__fwSystemSettingsCollection>\n<graphics>\n<gamma value=\"15\" />\n</graphics>\n</rage__fwSystemSettingsCollection>\n";
        let (new, r) = apply_text(
            &ini("gamma = 14\ndesired_fps = 60"),
            small,
            Overrides::default(),
        )
        .unwrap();
        assert_eq!(new, small.replace("\"15\"", "\"14\""));
        assert_eq!(r.applied, ["gamma"]);
        assert_eq!(r.refused.len(), 1);
        assert_eq!(r.refused[0].0, "desired_fps");
    }

    #[test]
    fn every_key_names_one_tag_and_no_key_repeats() {
        let mut seen = std::collections::HashSet::new();
        let mut tags = std::collections::HashSet::new();
        for k in KEYS {
            assert!(seen.insert(k.ini), "{} twice", k.ini);
            assert!(tags.insert(k.tag), "{} twice", k.tag);
            assert_eq!(k.ini, k.ini.to_ascii_lowercase());
            assert!(k.tag.contains('/'));
        }
    }

    /// The files on disk: made under a temporary folder.
    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "victory-settings-ini-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn run_patches_the_file_once_and_keeps_the_old_text() {
        let data = temp("run");
        let storage = data.join(TITLE_ID).join("storage");
        let (ini_path, xml_path) = paths(&storage);
        assert_eq!(ini_path, data.join(TITLE_ID).join("settings.ini"));
        std::fs::create_dir_all(xml_path.parent().unwrap()).unwrap();
        std::fs::write(&xml_path, xml()).unwrap();
        // No ini: nothing happens.
        assert_eq!(run(&storage, Overrides::default()), Outcome::NoIni);
        assert_eq!(std::fs::read_to_string(&xml_path).unwrap(), xml());
        std::fs::write(&ini_path, "gamma = 12\nresolution = 1920x1080\ntaa = 2\n").unwrap();
        let Outcome::Done(r) = run(&storage, Overrides::default()) else {
            panic!("not done")
        };
        assert!(r.changed);
        assert_eq!(r.applied, ["gamma", "resolution"]);
        assert_eq!(r.no_tag, ["taa"]);
        let now = std::fs::read_to_string(&xml_path).unwrap();
        assert!(now.contains("<gamma value=\"12\" />"));
        // The old text is kept, once.
        let keep = xml_path.with_extension("xml.pre-ini");
        assert_eq!(std::fs::read_to_string(&keep).unwrap(), xml());
        // Again: already so, the file and the kept copy do not change.
        let Outcome::Done(again) = run(&storage, Overrides::default()) else {
            panic!("not done")
        };
        assert!(!again.changed);
        assert_eq!(again.readback, r.readback);
        assert_eq!(std::fs::read_to_string(&xml_path).unwrap(), now);
        assert_eq!(std::fs::read_to_string(&keep).unwrap(), xml());
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn run_without_a_settings_file_makes_none() {
        let data = temp("none");
        let storage = data.join(TITLE_ID).join("storage");
        let (ini_path, xml_path) = paths(&storage);
        std::fs::create_dir_all(ini_path.parent().unwrap()).unwrap();
        std::fs::write(&ini_path, "gamma = 12\n").unwrap();
        assert!(matches!(
            run(&storage, Overrides::default()),
            Outcome::Skipped(_)
        ));
        assert!(!xml_path.exists());
        // A file that is not settings is not replaced either.
        std::fs::create_dir_all(xml_path.parent().unwrap()).unwrap();
        std::fs::write(&xml_path, "<html/>").unwrap();
        assert!(matches!(
            run(&storage, Overrides::default()),
            Outcome::Skipped(_)
        ));
        assert_eq!(std::fs::read_to_string(&xml_path).unwrap(), "<html/>");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn what_is_printed_does_not_read_as_a_shortcut_to_the_kits_check() {
        // fair/cuts.json looks in the log for these (case ignored).
        let report = Report {
            applied: vec!["gamma".into()],
            no_tag: vec!["tree_quality".into(), "taa".into()],
            refused: vec![("grass_lod".into(), "a number expected, got `x`".into())],
            changed: true,
            readback: vec![("gamma".into(), "15".into())],
        };
        let mut lines = vec![readback_line(1, &report.readback)];
        lines.push(format!(
            "settings.ini   no such setting in settings.xml, the title keeps its own: {}",
            report.no_tag.join(" ")
        ));
        for k in KEYS {
            lines.push(format!("settings.ini   {} not applied", k.ini));
            lines.push(readback_line(1, &[(k.ini.to_owned(), "on".to_owned())]));
        }
        for l in lines {
            let l = l.to_ascii_lowercase();
            for bad in [
                "strips",
                "leave_out",
                "left out of",
                "16-bit",
                "native 16",
                "shader_opt=",
                "rt_fast_build",
                "dropped without a wait",
                "no dof",
                "no lens flare",
                "half precision",
            ] {
                assert!(!l.contains(bad), "{l} has {bad}");
            }
        }
    }
}
