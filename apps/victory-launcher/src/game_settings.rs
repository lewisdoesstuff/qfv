//! The game's `settings.xml`: the graphics switches the launcher sets, written
//! before a launch.
//!
//! The file is `<data_dir>/7952987A/storage/settings/settings.xml`, a
//! `<rage__fwSystemSettingsCollection>` of `<tag value="..." />` elements in
//! sections (`graphics`, `advancedGraphics`, `video`, ...). The title writes
//! it itself (Series X's values) when it is missing, and reads the output
//! size and the switches from it. Only the elements named in [`entries`] are
//! set; everything else in an existing file (other sections, other tags,
//! comments, layout) stays byte for byte, so the settings the title keeps
//! there for audio, HDR, population and the rest are not touched. The
//! first time an existing file is changed, its old text is kept beside it
//! as `settings.xml.launcher-bak`.

use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::config::{Settings, write_atomically};
use crate::graphics::{DECORATION_SHIFTS, GRASS_LOD, LOD_SCALE, MIP_BIAS, VEHICLE_HD};

/// The title's storage folder under the data folder.
pub const TITLE_ID: &str = "7952987A";

const ROOT: &str = "rage__fwSystemSettingsCollection";

/// `settings.xml` under the data folder `data_dir`.
pub fn path(data_dir: &Path) -> PathBuf {
    data_dir
        .join(TITLE_ID)
        .join("storage")
        .join("settings")
        .join("settings.xml")
}

/// What [`apply`] did to the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// There was no file (or an unreadable one, kept as `.bak`): made new.
    Created,
    Updated,
    /// Already as asked: not written.
    Unchanged,
}

fn flag(on: bool) -> String {
    on.to_string()
}

fn real(v: f64) -> String {
    format!("{v:.6}")
}

/// The elements to set: path from the root (`section/tag`) and the value.
pub fn entries(s: &Settings) -> Vec<(&'static str, String)> {
    let g = &s.graphics;
    let (wx, wy) = g.water_reflection_res.size();
    let mut out = vec![
        (
            "graphics/anisotropicFiltering",
            g.anisotropic_filtering.level().to_string(),
        ),
        (
            "advancedGraphics/damageModelsEnabled",
            flag(g.damage_models_enabled),
        ),
        (
            "advancedGraphics/decorationResolutionShift",
            g.decoration_resolution_shift
                .clamp(*DECORATION_SHIFTS.start(), *DECORATION_SHIFTS.end())
                .to_string(),
        ),
        (
            "advancedGraphics/grassLod",
            real(g.grass_lod.clamp(*GRASS_LOD.start(), *GRASS_LOD.end())),
        ),
        (
            "advancedGraphics/lodScale",
            real(g.lod_scale.clamp(*LOD_SCALE.start(), *LOD_SCALE.end())),
        ),
        ("advancedGraphics/motionBlur", flag(g.motion_blur)),
        (
            "advancedGraphics/rtLODLightShadows",
            flag(g.rt_lod_light_shadows),
        ),
        (
            "advancedGraphics/rtDynamicShadows",
            flag(g.rt_dynamic_shadows),
        ),
        (
            "advancedGraphics/shadowAlphaTintedShadows",
            flag(g.shadow_alpha_tinted_shadows),
        ),
        (
            "advancedGraphics/shadowLongShadows",
            flag(g.shadow_long_shadows),
        ),
        (
            "advancedGraphics/shadowParticleShadows",
            flag(g.shadow_particle_shadows),
        ),
        (
            "advancedGraphics/ssroSampleCount",
            g.ssro_sample_count.min(4).to_string(),
        ),
        (
            "advancedGraphics/treeTessellationEnabled",
            flag(g.tree_tessellation_enabled),
        ),
        (
            "advancedGraphics/vehicleHDCount",
            g.vehicle_hd_count
                .clamp(*VEHICLE_HD.start(), *VEHICLE_HD.end())
                .to_string(),
        ),
        (
            "advancedGraphics/volumetricsRaymarchResolutionUnclamped",
            flag(g.volumetrics_raymarch_resolution_unclamped),
        ),
        ("advancedGraphics/waterReflectionResX", wx.to_string()),
        ("advancedGraphics/waterReflectionResY", wy.to_string()),
        (
            "advancedGraphics/waterReflectionSSR",
            flag(g.water_reflection_ssr),
        ),
        ("advancedGraphics/mapMSAA", flag(g.map_msaa)),
        (
            "advancedGraphics/manualMipBias",
            real(g.manual_mip_bias.clamp(*MIP_BIAS.start(), *MIP_BIAS.end())),
        ),
    ];
    // The title's display modes only: another size is left as the file has it.
    if let Some((w, h)) = s.output_mode() {
        out.push(("video/resolutionFullscreen/width", w.to_string()));
        out.push(("video/resolutionFullscreen/height", h.to_string()));
    }
    out
}

/// Writes `s`'s switches into the file under `data_dir`: made from
/// [`template`] if there is none, patched in place otherwise. A file that is
/// not a settings collection is kept as `settings.xml.bak` and replaced.
pub fn apply(s: &Settings, data_dir: &Path) -> Result<Outcome, String> {
    let file = path(data_dir);
    let entries = entries(s);
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| fail(&e))?;
    }
    let (text, outcome) = match std::fs::read_to_string(&file) {
        Ok(old) => match patch(&old, &entries) {
            Ok(new) if new == old => return Ok(Outcome::Unchanged),
            Ok(new) => {
                let keep = file.with_extension("xml.launcher-bak");
                if !keep.exists() {
                    std::fs::write(&keep, &old).map_err(|e| fail(&e))?;
                }
                (new, Outcome::Updated)
            }
            Err(_) => {
                let _ = std::fs::copy(&file, file.with_extension("xml.bak"));
                (fresh(&entries)?, Outcome::Created)
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (fresh(&entries)?, Outcome::Created),
        // Not UTF-8: not ours to read, kept aside like any other bad file.
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            let _ = std::fs::copy(&file, file.with_extension("xml.bak"));
            (fresh(&entries)?, Outcome::Created)
        }
        Err(e) => return Err(fail(&e)),
    };
    write_atomically(&file, text.as_bytes()).map_err(|e| fail(&e))?;
    Ok(outcome)
}

fn fresh(entries: &[(&str, String)]) -> Result<String, String> {
    patch(TEMPLATE, entries)
}

/// `xml` with each entry set; everything else as it was. `Err` if `xml` has
/// no `<rage__fwSystemSettingsCollection>`.
pub fn patch(xml: &str, entries: &[(&str, String)]) -> Result<String, String> {
    let mut xml = xml.to_owned();
    for (path, value) in entries {
        let path: Vec<&str> = path.split('/').collect();
        set(&mut xml, &path, value)?;
    }
    Ok(xml)
}

/// `xml` with the contents of comments (and CDATA) blanked, byte for byte,
/// so searches skip them and offsets still fit `xml`.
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

/// One element found in a range.
struct Element {
    /// The start tag: `<tag ...>` or `<tag ... />`.
    open: Range<usize>,
    self_closing: bool,
    /// The content's end: where `</tag>` starts (self-closing: `open.end`).
    content_end: usize,
}

/// The first `<tag ...>` in `range` of `masked`.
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
                content_end: open.end,
                open,
                self_closing: true,
            });
        }
        let close = format!("</{tag}>");
        let content_end = open.end + masked[open.end..range.end].find(&close)?;
        return Some(Element {
            open,
            self_closing: false,
            content_end,
        });
    }
    None
}

/// The text of the line a position is on, up to the position, when that is
/// only whitespace (the indent of a tag that starts its line).
fn line_indent(xml: &str, at: usize) -> Option<(usize, &str)> {
    let line = xml[..at].rfind('\n').map_or(0, |n| n + 1);
    let before = &xml[line..at];
    before
        .chars()
        .all(|c| c == ' ' || c == '\t')
        .then_some((line, before))
}

/// `<tag value="v" />` lines for the path's missing tail, each ending in `nl`
/// and indented `indent` (plus `step` per level).
fn build(path: &[&str], value: &str, layout: &Layout, indent: &str, top_level: bool) -> String {
    let Layout { step, nl } = layout;
    match path {
        [leaf] => format!("{indent}<{leaf} value=\"{value}\" />{nl}"),
        [section, rest @ ..] => {
            let inner = format!("{indent}{step}");
            let mut out = format!("{indent}<{section}>{nl}");
            if top_level {
                out.push_str(&format!("{inner}<versionMajor value=\"6\" />{nl}"));
                out.push_str(&format!("{inner}<versionMinor value=\"0\" />{nl}"));
            }
            out.push_str(&build(rest, value, layout, &inner, false));
            out.push_str(&format!("{indent}</{section}>{nl}"));
            out
        }
        [] => String::new(),
    }
}

/// How new lines are laid out.
struct Layout {
    step: &'static str,
    nl: &'static str,
}

fn set(xml: &mut String, path: &[&str], value: &str) -> Result<(), String> {
    // Down to the parent: its content range, and whether a step is missing.
    let masked = mask(xml);
    let root = find(&masked, 0..masked.len(), ROOT)
        .filter(|r| !r.self_closing)
        .ok_or_else(|| format!("no <{ROOT}> element"))?;
    let mut content = root.open.end..root.content_end;
    for (depth, tag) in path[..path.len() - 1].iter().enumerate() {
        match find(&masked, content.clone(), tag) {
            Some(el) if el.self_closing => {
                // `<audio />`: opened up, then searched again.
                xml.replace_range(el.open.clone(), &format!("<{tag}></{tag}>"));
                return set(xml, path, value);
            }
            Some(el) => content = el.open.end..el.content_end,
            None => {
                insert_at_end(xml, content, &path[depth..], value, depth == 0);
                return Ok(());
            }
        }
    }
    let leaf = path[path.len() - 1];
    match find(&masked, content.clone(), leaf) {
        Some(el) => {
            let tag = &xml[el.open.clone()];
            let new = with_value(tag, value);
            xml.replace_range(el.open, &new);
        }
        None => insert_at_end(xml, content, &[leaf], value, false),
    }
    Ok(())
}

/// Adds the lines for `path` at the end of an element's `content`, laid out
/// like the file's own (its line ends and the indent of the tags there).
fn insert_at_end(
    xml: &mut String,
    content: Range<usize>,
    path: &[&str],
    value: &str,
    top_level: bool,
) {
    let close = content.end;
    match line_indent(xml, close) {
        // `</tag>` starts its line: the new lines go above it, at the indent
        // of the element's first child (one step in from the closing tag
        // when it has none).
        Some((line, closing)) => {
            let child = xml[content.clone()]
                .match_indices('\n')
                .find_map(|(i, _)| {
                    let rest = &xml[content.start + i + 1..close];
                    let ws = rest.len() - rest.trim_start_matches([' ', '\t']).len();
                    (!rest[ws..].starts_with(['\r', '\n']) && ws < rest.len())
                        .then(|| rest[..ws].to_owned())
                })
                .filter(|c| c.len() > closing.len());
            let step = if closing.contains('\t') { "\t" } else { "  " };
            let nl = if xml.contains("\r\n") { "\r\n" } else { "\n" };
            let indent = child.unwrap_or_else(|| format!("{closing}{step}"));
            let step = if indent.contains('\t') { "\t" } else { "  " };
            let block = build(path, value, &Layout { step, nl }, &indent, top_level);
            xml.insert_str(line, &block);
        }
        // `<a><b/></a>` on one line: inline.
        None => {
            let block = build(path, value, &Layout { step: "", nl: "" }, "", top_level);
            xml.insert_str(close, &block);
        }
    }
}

/// A start tag with its `value` attribute set (added if it has none).
fn with_value(tag: &str, value: &str) -> String {
    for quote in ['"', '\''] {
        let key = format!("value={quote}");
        if let Some(at) = tag.find(&key) {
            let from = at + key.len();
            if let Some(len) = tag[from..].find(quote) {
                return format!("{}{value}{}", &tag[..from], &tag[from + len..]);
            }
        }
    }
    // No value attribute: before `/>` or `>`.
    let end = if tag.ends_with("/>") {
        tag.len() - 2
    } else {
        tag.len() - 1
    };
    let head = tag[..end].trim_end();
    let tail = &tag[end..];
    let gap = if tail.starts_with('/') { " " } else { "" };
    format!("{head} value=\"{value}\"{gap}{tail}")
}

/// A settings file as the title writes it for Series X, to patch when there
/// is none (the title reads what it needs from it and fills in the rest).
pub const TEMPLATE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>

<rage__fwSystemSettingsCollection>
  <versionMajor value="6" />
  <versionMinor value="0" />
  <graphics>
    <versionMajor value="6" />
    <versionMinor value="0" />
    <hdr value="false" />
    <hdrIntensity value="50" />
    <hdrPeakBrightnessUIDefaultNits value="600" />
    <hdrPeakBrightnessGameDefaultNits value="1000" />
    <hdrPeakBrightnessManuallyChanged value="false" />
    <hdrPeakBrightness value="1000" />
    <hdrBlackLevels value="50" />
    <hdrFilmicMode value="true" />
    <gamma value="15" />
    <anisotropicFiltering value="16" />
    <desiredFPS value="30" />
    <fsrQuality value="2" />
    <graphicsQualityPreset value="0.000000" />
  </graphics>
  <advancedGraphics>
    <versionMajor value="6" />
    <versionMinor value="0" />
    <asyncComputeEnabled value="true" />
    <damageModelsEnabled value="true" />
    <decorationResolutionShift value="0" />
    <directionalScreenSpaceShadowQuality value="0.000000" />
    <fsrSharpen value="0.200000" />
    <grassLod value="1.000000" />
    <lodScale value="1.000000" />
    <texLodScale_Global value="1.000000" />
    <texLodScale_Mat_High value="0.250000" />
    <texLodScale_Mat_Med value="0.500000" />
    <texLodScale_Mat_Low value="1.000000" />
    <texLodScale_Buildings value="1.000000" />
    <texLodScale_Objects value="1.000000" />
    <texLodScale_HD value="1.000000" />
    <texLodScale_OrphanHD value="1.000000" />
    <texLodScale_LOD value="2.000000" />
    <texLodScale_SLOD1 value="4.000000" />
    <texLodScale_SLOD2 value="8.000000" />
    <texLodScale_SLOD3 value="16.000000" />
    <texLodScale_SLOD4 value="32.000000" />
    <smallCullThreshold value="1.000000" />
    <maxTexUpgradesPerFrame value="5" />
    <lensFlaresScreenResDivExponent value="2" />
    <motionBlur value="true" />
    <motionBlurLimit value="16.000000" />
    <motionBlurScale value="1.000000" />
    <rtLODLightShadows value="false" />
    <rtDynamicShadows value="true" />
    <shadowAlphaTintedShadows value="true" />
    <shadowLongShadows value="false" />
    <shadowParticleShadows value="true" />
    <sharpenEnabled value="true" />
    <sharpenIntensity value="1.000000" />
    <ssroSampleCount value="2" />
    <transferQueuesEnabled value="true" />
    <treeTessellationEnabled value="false" />
    <vehicleLodBias value="0.000000" />
    <vehicleHDCount value="2" />
    <volumetricsRaymarchResolutionUnclamped value="false" />
    <waterReflectionResX value="512" />
    <waterReflectionResY value="256" />
    <waterReflectionSSR value="true" />
    <worldHeightShadowQuality value="0.000000" />
    <mapMSAA value="false" />
    <vrsEnabled value="false" />
    <manualMipBias value="0.000000" />
  </advancedGraphics>
  <video>
    <versionMajor value="6" />
    <versionMinor value="0" />
    <uiOverlay value="false" />
    <uiResolution>
      <width value="0" />
      <height value="0" />
    </uiResolution>
    <adapterIndex value="0" />
    <outputIndex value="0" />
    <refreshRate>
      <numerator value="60" />
      <denominator value="1" />
    </refreshRate>
    <resolutionFullscreen>
      <width value="3840" />
      <height value="2160" />
    </resolutionFullscreen>
    <tripleBuffered value="false" />
    <frameRateLimit value="30" />
    <vSync value="2" />
  </video>
  <videoCardDescription>Xbox Series X</videoCardDescription>
  <ai>
    <versionMajor value="6" />
    <versionMinor value="0" />
  </ai>
  <audio>
    <versionMajor value="6" />
    <versionMinor value="0" />
    <lowFrequencySoundUpdate value="false" />
  </audio>
  <population>
    <versionMajor value="6" />
    <versionMinor value="0" />
  </population>
  <physics>
    <versionMajor value="6" />
    <versionMinor value="0" />
  </physics>
</rage__fwSystemSettingsCollection>
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Resolution;
    use crate::graphics::GraphicsPreset;

    fn settings(p: GraphicsPreset) -> Settings {
        let mut s = Settings::default();
        p.apply(&mut s);
        s
    }

    /// `<tag value="..." />`'s value, first occurrence in `section`.
    fn value<'a>(xml: &'a str, section: &str, tag: &str) -> Option<&'a str> {
        let masked = mask(xml);
        let root = find(&masked, 0..masked.len(), ROOT)?;
        let sec = find(&masked, root.open.end..root.content_end, section)?;
        let el = find(&masked, sec.open.end..sec.content_end, tag)?;
        let text = &xml[el.open];
        let from = text.find("value=\"")? + 7;
        Some(&text[from..from + text[from..].find('"')?])
    }

    fn adv<'a>(xml: &'a str, tag: &str) -> &'a str {
        value(xml, "advancedGraphics", tag).unwrap_or_else(|| panic!("{tag} missing"))
    }

    #[test]
    fn the_path_is_the_titles_storage() {
        let p = path(Path::new(r"D:\victory-data\data"));
        assert!(
            p.ends_with("7952987A/storage/settings/settings.xml"),
            "{p:?}"
        );
    }

    /// The template is what the title writes: Series X's own values.
    #[test]
    fn the_template_already_holds_series_xs_values() {
        let s = settings(GraphicsPreset::SeriesX);
        let same = patch(TEMPLATE, &entries(&s)).unwrap();
        assert_eq!(same, TEMPLATE, "Series X changes nothing in the template");
    }

    #[test]
    fn entries_are_written_in_the_files_formats() {
        let s = settings(GraphicsPreset::Ultra);
        let xml = patch(TEMPLATE, &entries(&s)).unwrap();
        assert_eq!(value(&xml, "graphics", "anisotropicFiltering"), Some("16"));
        assert_eq!(adv(&xml, "grassLod"), "1.500000");
        assert_eq!(adv(&xml, "lodScale"), "1.300000");
        assert_eq!(adv(&xml, "manualMipBias"), "0.000000");
        assert_eq!(adv(&xml, "rtLODLightShadows"), "true");
        assert_eq!(adv(&xml, "shadowLongShadows"), "true");
        assert_eq!(adv(&xml, "ssroSampleCount"), "4");
        assert_eq!(adv(&xml, "treeTessellationEnabled"), "true");
        assert_eq!(adv(&xml, "vehicleHDCount"), "4");
        assert_eq!(adv(&xml, "waterReflectionResX"), "1024");
        assert_eq!(adv(&xml, "waterReflectionResY"), "512");
        assert_eq!(adv(&xml, "volumetricsRaymarchResolutionUnclamped"), "true");
        assert_eq!(adv(&xml, "motionBlur"), "false");
        assert_eq!(adv(&xml, "mapMSAA"), "true");
        assert!(xml.contains("<width value=\"3840\" />"));
    }

    #[test]
    fn every_preset_is_written_as_asked() {
        for p in GraphicsPreset::ALL {
            let s = settings(p);
            let xml = patch(TEMPLATE, &entries(&s)).unwrap();
            let g = s.graphics;
            assert_eq!(
                adv(&xml, "rtDynamicShadows"),
                g.rt_dynamic_shadows.to_string()
            );
            assert_eq!(
                adv(&xml, "shadowParticleShadows"),
                g.shadow_particle_shadows.to_string()
            );
            assert_eq!(
                adv(&xml, "damageModelsEnabled"),
                g.damage_models_enabled.to_string()
            );
            assert_eq!(
                adv(&xml, "waterReflectionSSR"),
                g.water_reflection_ssr.to_string()
            );
            assert_eq!(
                adv(&xml, "decorationResolutionShift"),
                g.decoration_resolution_shift.to_string()
            );
            assert_eq!(adv(&xml, "vehicleHDCount"), g.vehicle_hd_count.to_string());
            assert_eq!(adv(&xml, "grassLod"), format!("{:.6}", g.grass_lod));
            assert_eq!(
                adv(&xml, "manualMipBias"),
                format!("{:.6}", g.manual_mip_bias)
            );
            // Output size: video/resolutionFullscreen.
            let (w, h) = s.output_mode().unwrap();
            assert!(xml.contains(&format!(
                "<resolutionFullscreen>\n      <width value=\"{w}\" />\n      <height value=\"{h}\" />"
            )));
            // The uiResolution beside it is not the output size.
            assert!(xml.contains("<uiResolution>\n      <width value=\"0\" />"));
            // Patching again changes nothing.
            assert_eq!(patch(&xml, &entries(&s)).unwrap(), xml);
        }
    }

    #[test]
    fn lowest_and_series_s_differ_from_the_template_where_expected() {
        let xml = patch(TEMPLATE, &entries(&settings(GraphicsPreset::Lowest))).unwrap();
        assert_eq!(adv(&xml, "grassLod"), "0.500000");
        assert_eq!(adv(&xml, "lodScale"), "0.700000");
        assert_eq!(adv(&xml, "manualMipBias"), "-2.000000");
        assert_eq!(adv(&xml, "ssroSampleCount"), "0");
        assert_eq!(adv(&xml, "waterReflectionResX"), "256");
        assert_eq!(adv(&xml, "waterReflectionResY"), "128");
        assert_eq!(adv(&xml, "decorationResolutionShift"), "2");
        assert!(xml.contains("<width value=\"1280\" />"));
        let xml = patch(TEMPLATE, &entries(&settings(GraphicsPreset::SeriesS))).unwrap();
        assert_eq!(adv(&xml, "grassLod"), "0.800000");
        assert_eq!(adv(&xml, "manualMipBias"), "-1.500000");
        assert_eq!(adv(&xml, "shadowAlphaTintedShadows"), "false");
        assert!(xml.contains("<height value=\"1080\" />"));
    }

    /// Everything the entries do not name stays, byte for byte.
    #[test]
    fn an_existing_file_keeps_its_other_tags_comments_and_layout() {
        let old = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n\
<!-- hand notes <grassLod value=\"9.000000\" /> -->\r\n\
<rage__fwSystemSettingsCollection>\r\n\
\t<versionMajor value=\"6\"/>\r\n\
\t<graphics>\r\n\
\t\t<gamma value=\"22\" />\r\n\
\t\t<customTag   value = 'x'  extra=\"1\"/>\r\n\
\t</graphics>\r\n\
\t<advancedGraphics>\r\n\
\t\t<grassLod value=\"0.250000\" />\r\n\
\t\t<!-- <lodScale value=\"7\" /> -->\r\n\
\t\t<lodScale\r\n\t\t\tvalue=\"0.500000\"\r\n\t\t/>\r\n\
\t\t<grassLodExtra value=\"keep\" />\r\n\
\t\t<texLodScale_Global value=\"3.000000\" />\r\n\
\t\t<unknownFutureTag value=\"42\" />\r\n\
\t</advancedGraphics>\r\n\
\t<audio>\r\n\t\t<masterVolume value=\"80\" />\r\n\t</audio>\r\n\
</rage__fwSystemSettingsCollection>\r\n";
        let s = settings(GraphicsPreset::Medium);
        let new = patch(old, &entries(&s)).unwrap();
        // Set.
        assert_eq!(adv(&new, "grassLod"), "0.900000");
        assert_eq!(adv(&new, "lodScale"), "1.000000");
        // Kept: other sections, other tags (even one with a name that
        // starts like one set), comments, the file's own spelling.
        for keep in [
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n",
            "<!-- hand notes <grassLod value=\"9.000000\" /> -->",
            "<versionMajor value=\"6\"/>",
            "<gamma value=\"22\" />",
            "<customTag   value = 'x'  extra=\"1\"/>",
            "<grassLodExtra value=\"keep\" />",
            "<texLodScale_Global value=\"3.000000\" />",
            "<unknownFutureTag value=\"42\" />",
            "<!-- <lodScale value=\"7\" /> -->",
            "<masterVolume value=\"80\" />",
        ] {
            assert!(new.contains(keep), "lost {keep:?} in\n{new}");
        }
        // The attribute spread over lines: only its value changed.
        assert!(new.contains("<lodScale\r\n\t\t\tvalue=\"1.000000\"\r\n\t\t/>"));
        // Missing tags were added inside their section, indented like the
        // tags there, before its closing tag.
        assert!(
            new.contains("\t\t<motionBlur value=\"true\" />\r\n"),
            "{new}"
        );
        assert!(new.find("<motionBlur").unwrap() < new.find("</advancedGraphics>").unwrap());
        assert_eq!(adv(&new, "vehicleHDCount"), "1");
        // `video` was missing altogether: added with its version lines.
        assert_eq!(value(&new, "video", "versionMajor"), Some("6"), "{new}");
        assert!(new.contains("<resolutionFullscreen>"));
        assert!(new.contains("<width value=\"3840\" />"));
        assert!(new.contains("<height value=\"2160\" />"));
        // Stable.
        assert_eq!(patch(&new, &entries(&s)).unwrap(), new);
    }

    #[test]
    fn empty_and_single_line_sections_are_filled() {
        let old = "<rage__fwSystemSettingsCollection><advancedGraphics /><video><refreshRate></refreshRate></video></rage__fwSystemSettingsCollection>";
        let new = patch(old, &entries(&settings(GraphicsPreset::SeriesX))).unwrap();
        assert_eq!(adv(&new, "grassLod"), "1.000000");
        assert!(new.contains("<refreshRate></refreshRate>"));
        let masked = mask(&new);
        assert_eq!(masked.matches("<advancedGraphics>").count(), 1);
        assert_eq!(masked.matches("</advancedGraphics>").count(), 1);
        assert_eq!(masked.matches("<resolutionFullscreen>").count(), 1);
    }

    #[test]
    fn a_tag_without_a_value_gets_one() {
        assert_eq!(
            with_value("<grassLod />", "1.000000"),
            "<grassLod value=\"1.000000\" />"
        );
        assert_eq!(with_value("<grassLod>", "1"), "<grassLod value=\"1\">");
        assert_eq!(
            with_value("<a value=\"2\" b=\"3\"/>", "9"),
            "<a value=\"9\" b=\"3\"/>"
        );
        assert_eq!(with_value("<a value=''/>", "9"), "<a value='9'/>");
    }

    #[test]
    fn not_a_settings_collection_is_refused() {
        assert!(patch("", &entries(&Settings::default())).is_err());
        assert!(patch("<other/>", &entries(&Settings::default())).is_err());
        assert!(
            patch(
                "<rage__fwSystemSettingsCollection/>",
                &entries(&Settings::default())
            )
            .is_err()
        );
    }

    #[test]
    fn another_output_size_leaves_the_files_alone() {
        let s = Settings {
            resolution: Resolution::Custom,
            custom_width: 3440,
            custom_height: 1440,
            ..Settings::default()
        };
        assert!(entries(&s).iter().all(|(k, _)| !k.starts_with("video/")));
        let xml = patch(TEMPLATE, &entries(&s)).unwrap();
        assert!(
            xml.contains("<width value=\"3840\" />"),
            "kept the file's size"
        );
    }

    #[test]
    fn out_of_range_values_are_kept_in_range() {
        let mut s = Settings::default();
        s.graphics.grass_lod = 50.0;
        s.graphics.manual_mip_bias = -50.0;
        s.graphics.vehicle_hd_count = 99;
        s.graphics.decoration_resolution_shift = 9;
        s.graphics.ssro_sample_count = 99;
        let xml = patch(TEMPLATE, &entries(&s)).unwrap();
        assert_eq!(value(&xml, "graphics", "anisotropicFiltering"), Some("16"));
        assert_eq!(adv(&xml, "grassLod"), "1.500000");
        assert_eq!(adv(&xml, "manualMipBias"), "-2.000000");
        assert_eq!(adv(&xml, "vehicleHDCount"), "4");
        assert_eq!(adv(&xml, "decorationResolutionShift"), "2");
        assert_eq!(adv(&xml, "ssroSampleCount"), "4");
    }

    #[test]
    fn apply_makes_patches_and_backs_up() {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let file = path(&data);

        // No file (and no folders): made from the template.
        let s = settings(GraphicsPreset::Lowest);
        assert_eq!(apply(&s, &data), Ok(Outcome::Created));
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.starts_with("<?xml"));
        assert_eq!(adv(&text, "grassLod"), "0.500000");
        assert!(text.contains("<audio>"), "the template's other sections");
        // Nothing to back up when it was made.
        assert!(!file.with_extension("xml.launcher-bak").exists());
        // Same settings again: not written.
        assert_eq!(apply(&s, &data), Ok(Outcome::Unchanged));

        // The user's file, with a tag of its own: patched, the first old
        // text kept once.
        let mine = text.replace("<ai>", "<mine value=\"1\" />\n  <ai>");
        std::fs::write(&file, &mine).unwrap();
        let s2 = settings(GraphicsPreset::Ultra);
        assert_eq!(apply(&s2, &data), Ok(Outcome::Updated));
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("<mine value=\"1\" />"));
        assert_eq!(adv(&text, "grassLod"), "1.500000");
        let keep = file.with_extension("xml.launcher-bak");
        assert_eq!(std::fs::read_to_string(&keep).unwrap(), mine);
        assert_eq!(
            apply(&settings(GraphicsPreset::Medium), &data),
            Ok(Outcome::Updated)
        );
        assert_eq!(
            std::fs::read_to_string(&keep).unwrap(),
            mine,
            "the first backup stays"
        );
        // No temporary file is left.
        let leftovers: Vec<_> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            leftovers.iter().all(|n| !n.contains("tmp")),
            "{leftovers:?}"
        );
    }

    #[test]
    fn apply_replaces_a_file_that_is_not_settings() {
        let dir = tempfile::tempdir().unwrap();
        let file = path(dir.path());
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, "this is not xml").unwrap();
        assert_eq!(
            apply(&Settings::default(), dir.path()),
            Ok(Outcome::Created)
        );
        assert_eq!(
            std::fs::read_to_string(file.with_extension("xml.bak")).unwrap(),
            "this is not xml"
        );
        assert!(std::fs::read_to_string(&file).unwrap().contains(ROOT));
        // Bytes that are not UTF-8: the same.
        std::fs::write(&file, [0xff, 0xfe, 0x00]).unwrap();
        assert_eq!(
            apply(&settings(GraphicsPreset::Ultra), dir.path()),
            Ok(Outcome::Created)
        );
        assert_eq!(
            std::fs::read(file.with_extension("xml.bak")).unwrap(),
            [0xff, 0xfe, 0x00]
        );
    }
}
