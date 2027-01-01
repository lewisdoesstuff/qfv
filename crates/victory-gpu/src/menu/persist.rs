//! Persistence for the in-game menu: keeps `victory-launcher.toml` (beside
//! `victory.exe`) and the title's `settings.xml` (`<data_dir>/7952987A/storage/
//! settings/settings.xml`) in sync when settings change in game.
//!
//! Both patchers preserve all unknown keys, comments, and layout byte-for-byte
//! and write atomically through a temp file beside the target.

use std::ops::Range;
use std::path::{Path, PathBuf};

const TITLE_ID: &str = "7952987A";
const XML_ROOT: &str = "rage__fwSystemSettingsCollection";

/// Path to `victory-launcher.toml` for F1 menu persistence:
/// 1. `VICTORY_LAUNCHER_CONFIG` (passed by `victory-launcher.exe`, even when
///    `victory.exe` lives in another directory);
/// 2. `<exe_dir>/victory-launcher.toml` (if it already exists or
///    `victory-launcher.exe` lives beside `victory.exe`);
/// 3. `<data_dir>/victory-launcher.toml` fallback for standalone launches.
pub(crate) fn launcher_toml_path() -> Option<PathBuf> {
    launcher_toml_path_from(
        std::env::var_os("VICTORY_LAUNCHER_CONFIG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
        resolve_data_dir(),
    )
}

pub(crate) fn launcher_toml_path_from(
    explicit: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if let Some(dir) = exe_dir {
        let p = dir.join("victory-launcher.toml");
        if p.is_file() || dir.join("victory-launcher.exe").is_file() {
            return Some(p);
        }
    }
    data_dir.map(|d| d.join("victory-launcher.toml"))
}

/// Resolves `<data_dir>/7952987A/storage/settings/settings.xml` from
/// `VICTORY_DATA_DIR`, `victory-launcher.toml`, `VICTORY_CONFIG` /
/// `victory.toml`, `VICTORY_HOME`, or `%LOCALAPPDATA%\victory\data`.
pub(crate) fn settings_xml_path() -> Option<PathBuf> {
    let data_dir = resolve_data_dir()?;
    Some(
        data_dir
            .join(TITLE_ID)
            .join("storage")
            .join("settings")
            .join("settings.xml"),
    )
}

fn explicit_or_exe_launcher_toml() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("VICTORY_LAUNCHER_CONFIG").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let p = dir.join("victory-launcher.toml");
    p.is_file().then_some(p)
}

pub(crate) fn resolve_data_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("VICTORY_DATA_DIR")
        && !d.is_empty()
    {
        return Some(PathBuf::from(d));
    }
    if let Some(toml_path) = explicit_or_exe_launcher_toml()
        && let Ok(text) = std::fs::read_to_string(&toml_path)
        && let Some(val) = read_toml_string(&text, None, "data_dir")
        && !val.trim().is_empty()
    {
        return Some(PathBuf::from(val.trim()));
    }
    // `VICTORY_CONFIG` -> `<exe_dir>/victory.toml` -> `./victory.toml`
    let mut victory_tomls = Vec::new();
    if let Some(cfg) = std::env::var_os("VICTORY_CONFIG").filter(|v| !v.is_empty()) {
        victory_tomls.push(PathBuf::from(cfg));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        victory_tomls.push(dir.join("victory.toml"));
    }
    victory_tomls.push(PathBuf::from("victory.toml"));
    for path in victory_tomls {
        if let Ok(text) = std::fs::read_to_string(&path)
            && let Some(val) = read_toml_string(&text, Some("paths"), "data_dir")
            && !val.trim().is_empty()
        {
            return Some(PathBuf::from(val.trim()));
        }
    }
    if let Some(home) = std::env::var_os("VICTORY_HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join("data"));
    }
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .map(|d| d.join("victory").join("data"))
}

/// Reads a simple `key = "value"` or `key = value` entry from TOML text,
/// optionally inside `[section]`.
pub(crate) fn read_toml_raw(text: &str, section: Option<&str>, key: &str) -> Option<String> {
    let mut cur_sec: Option<&str> = None;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[')
            && let Some(end) = rest.find(']')
        {
            cur_sec = Some(rest[..end].trim());
            continue;
        }
        if cur_sec != section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            let v = strip_toml_comment(v).trim();
            return Some(v.to_owned());
        }
    }
    None
}

pub(crate) fn read_toml_string(text: &str, section: Option<&str>, key: &str) -> Option<String> {
    let raw = read_toml_raw(text, section, key)?;
    let unquoted = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"'))?;
    Some(unquoted.replace("\\\\", "\\").replace("\\\"", "\""))
}

fn strip_toml_comment(s: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &s[..i];
        }
    }
    s
}

/// Patches or inserts `key = value_literal` inside `section` (`None` = root)
/// of a TOML document, preserving every other line, comment, and newline style.
pub(crate) fn patch_toml(
    text: &str,
    section: Option<&str>,
    key: &str,
    value_literal: &str,
) -> String {
    let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = text.lines().map(ToOwned::to_owned).collect();
    let had_trailing_nl = text.ends_with('\n');

    let mut cur_sec: Option<String> = None;
    let mut section_header_idx: Option<usize> = None;
    let mut section_last_nonblank: Option<usize> = None;
    let mut root_last_nonblank: Option<usize> = None;
    let mut first_section_idx: Option<usize> = None;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('[')
            && !trimmed.starts_with("[[")
            && let Some(end) = rest.find(']')
        {
            if first_section_idx.is_none() {
                first_section_idx = Some(idx);
            }
            let name = rest[..end].trim().to_owned();
            if section.is_some_and(|s| s == name) {
                section_header_idx = Some(idx);
                section_last_nonblank = Some(idx);
            }
            cur_sec = Some(name);
            continue;
        }
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            if cur_sec.is_none() {
                root_last_nonblank = Some(idx);
            } else if cur_sec.as_deref() == section {
                section_last_nonblank = Some(idx);
            }
        }
        if cur_sec.as_deref() == section
            && let Some((k, _)) = trimmed.split_once('=')
            && k.trim() == key
        {
            lines[idx] = format!("{key} = {value_literal}");
            let mut out = lines.join(nl);
            if had_trailing_nl || !out.is_empty() {
                out.push_str(nl);
            }
            return out;
        }
    }

    let entry = format!("{key} = {value_literal}");
    match section {
        None => {
            let insert_at = root_last_nonblank
                .map(|i| i + 1)
                .or(first_section_idx)
                .unwrap_or(lines.len());
            lines.insert(insert_at, entry);
        }
        Some(sec) => {
            if let Some(at) = section_last_nonblank.or(section_header_idx) {
                lines.insert(at + 1, entry);
            } else {
                if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push(format!("[{sec}]"));
                lines.push(entry);
            }
        }
    }
    let mut out = lines.join(nl);
    if had_trailing_nl || !out.is_empty() {
        out.push_str(nl);
    }
    out
}

/// Drops the root's `key` line, if there is one.
fn drop_toml_key(text: &str, key: &str) -> String {
    let mut root = true;
    text.split_inclusive('\n')
        .filter(|line| {
            let line = line.trim();
            root &= !line.starts_with('[');
            !(root && line.split_once('=').is_some_and(|(k, _)| k.trim() == key))
        })
        .collect()
}

/// `text` with present mode `name`. The older `vsync` key goes: `true`, it
/// would win over the mode at the launcher's next start.
fn with_present_mode(text: &str, name: &str) -> String {
    patch_toml(
        &drop_toml_key(text, "vsync"),
        None,
        "present",
        &format!("\"{name}\""),
    )
}

/// Saves the present mode to `victory-launcher.toml` beside `victory.exe`.
pub(crate) fn save_present_mode(name: &str) -> Result<bool, String> {
    let Some(path) = launcher_toml_path() else {
        return Ok(false);
    };
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let new = with_present_mode(&old, name);
    if new == old {
        return Ok(false);
    }
    write_atomically(&path, new.as_bytes())?;
    Ok(true)
}

/// Applies one `(section, key, value_literal)` update to `victory-launcher.toml`
/// if it lives beside `victory.exe`.
pub(crate) fn save_launcher_key(
    section: Option<&str>,
    key: &str,
    value_literal: &str,
) -> Result<bool, String> {
    let Some(path) = launcher_toml_path() else {
        return Ok(false);
    };
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let new = patch_toml(&old, section, key, value_literal);
    if new == old {
        return Ok(false);
    }
    write_atomically(&path, new.as_bytes())?;
    Ok(true)
}

/// Persists both `stats_level` (`0..=3`) and legacy `fps_overlay` (`bool`)
/// to `victory-launcher.toml` in a single atomic write.
pub(crate) fn save_stats_level(level: u8) -> Result<bool, String> {
    let Some(path) = launcher_toml_path() else {
        return Ok(false);
    };
    let level = level.min(3);
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let step1 = patch_toml(&old, None, "stats_level", &level.to_string());
    let new = patch_toml(
        &step1,
        None,
        "fps_overlay",
        if level > 0 { "true" } else { "false" },
    );
    if new == old {
        return Ok(false);
    }
    write_atomically(&path, new.as_bytes())?;
    Ok(true)
}

/// Persists `borderless = true|false` to `victory-launcher.toml`.
pub(crate) fn save_borderless(borderless: bool) -> Result<bool, String> {
    save_launcher_key(
        None,
        "borderless",
        if borderless { "true" } else { "false" },
    )
}

/// Reads an existing key's value from `<section>/<tag>` in `settings.xml`.
pub(crate) fn read_settings_xml_value(section: &str, tag: &str) -> Option<String> {
    let path = settings_xml_path()?;
    let xml = std::fs::read_to_string(path).ok()?;
    extract_xml_value(&xml, &[section, tag])
}

/// Minimal valid `settings.xml` skeleton used when the user saves a graphics
/// change before the title has written `settings.xml` to disk.
const MINIMAL_SETTINGS_XML: &str = concat!(
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\n",
    "<rage__fwSystemSettingsCollection>\n",
    "  <versionMajor value=\"6\" />\n",
    "  <versionMinor value=\"0\" />\n",
    "  <graphics>\n",
    "    <versionMajor value=\"6\" />\n",
    "    <versionMinor value=\"0\" />\n",
    "  </graphics>\n",
    "  <advancedGraphics>\n",
    "    <versionMajor value=\"6\" />\n",
    "    <versionMinor value=\"0\" />\n",
    "  </advancedGraphics>\n",
    "  <video>\n",
    "    <versionMajor value=\"6\" />\n",
    "    <versionMinor value=\"0\" />\n",
    "    <resolutionFullscreen>\n",
    "      <width value=\"3840\" />\n",
    "      <height value=\"2160\" />\n",
    "    </resolutionFullscreen>\n",
    "  </video>\n",
    "</rage__fwSystemSettingsCollection>\n",
);

/// Patches `<section>/<tag value="..." />` in `settings.xml`, bootstrapping
/// from a minimal valid collection if `settings.xml` does not exist yet.
pub(crate) fn save_settings_xml(entries: &[(&str, String)]) -> Result<bool, String> {
    let Some(path) = settings_xml_path() else {
        return Ok(false);
    };
    save_settings_xml_at(&path, entries)
}

pub(crate) fn save_settings_xml_at(
    path: &Path,
    entries: &[(&str, String)],
) -> Result<bool, String> {
    let (old, created) = match std::fs::read_to_string(path) {
        Ok(text) => (text, false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            (MINIMAL_SETTINGS_XML.to_owned(), true)
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let new = patch_xml(&old, entries)?;
    if !created && new == old {
        return Ok(false);
    }
    write_atomically(path, new.as_bytes())?;
    Ok(true)
}

fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        // Windows rename fails if destination exists when using std::fs::rename
        // across certain filesystems; fall back to direct overwrite.
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, bytes).map_err(|e2| format!("{}: {e} / {e2}", path.display()))?;
    }
    Ok(())
}

// ---- Minimal comment-safe XML value patcher (matches launcher's game_settings.rs)

fn mask_xml(xml: &str) -> String {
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
    String::from_utf8(bytes).unwrap_or_default()
}

struct XmlElement {
    open: Range<usize>,
    self_closing: bool,
    content_end: usize,
}

fn find_xml(masked: &str, range: Range<usize>, tag: &str) -> Option<XmlElement> {
    let needle = format!("<{tag}");
    let mut from = range.start;
    while let Some(at) = masked[from..range.end].find(&needle) {
        let start = from + at;
        let after = start + needle.len();
        from = after;
        let next = masked.as_bytes().get(after).copied()?;
        if !matches!(next, b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>') {
            continue;
        }
        let gt = after + masked[after..range.end].find('>')?;
        let open = start..gt + 1;
        if masked.as_bytes()[gt - 1] == b'/' {
            return Some(XmlElement {
                content_end: open.end,
                open,
                self_closing: true,
            });
        }
        let close = format!("</{tag}>");
        let content_end = open.end + masked[open.end..range.end].find(&close)?;
        return Some(XmlElement {
            open,
            self_closing: false,
            content_end,
        });
    }
    None
}

pub(crate) fn extract_xml_value(xml: &str, path: &[&str]) -> Option<String> {
    let masked = mask_xml(xml);
    let root = find_xml(&masked, 0..masked.len(), XML_ROOT)?;
    let mut range = root.open.end..root.content_end;
    for &seg in &path[..path.len().saturating_sub(1)] {
        let el = find_xml(&masked, range, seg)?;
        range = el.open.end..el.content_end;
    }
    let leaf = find_xml(&masked, range, path.last()?)?;
    let tag_text = &xml[leaf.open];
    let val_start = tag_text.find("value=\"")? + "value=\"".len();
    let val_end = val_start + tag_text[val_start..].find('"')?;
    Some(tag_text[val_start..val_end].to_owned())
}

pub(crate) fn patch_xml(xml: &str, entries: &[(&str, String)]) -> Result<String, String> {
    let mut out = xml.to_owned();
    for (path, val) in entries {
        let parts: Vec<&str> = path.split('/').collect();
        set_xml_value(&mut out, &parts, val)?;
    }
    Ok(out)
}

fn set_xml_value(xml: &mut String, path: &[&str], value: &str) -> Result<(), String> {
    if path.is_empty() {
        return Ok(());
    }
    let masked = mask_xml(xml);
    let root = find_xml(&masked, 0..masked.len(), XML_ROOT)
        .filter(|r| !r.self_closing)
        .ok_or_else(|| format!("no <{XML_ROOT}>"))?;
    let mut range = root.open.end..root.content_end;
    let nl = if xml.contains("\r\n") { "\r\n" } else { "\n" };
    for (depth, &seg) in path[..path.len() - 1].iter().enumerate() {
        let Some(el) = find_xml(&masked, range.clone(), seg) else {
            // Create the missing section chain cleanly before the closing tag.
            let mut block = String::new();
            for (i, &s) in path[depth..path.len() - 1].iter().enumerate() {
                let indent = "  ".repeat(depth + i + 1);
                block.push_str(&format!("{indent}<{s}>{nl}"));
            }
            let leaf = *path.last().unwrap();
            let leaf_indent = "  ".repeat(path.len());
            block.push_str(&format!("{leaf_indent}<{leaf} value=\"{value}\" />{nl}"));
            for i in (0..(path.len() - 1 - depth)).rev() {
                let s = path[depth + i];
                let indent = "  ".repeat(depth + i + 1);
                block.push_str(&format!("{indent}</{s}>{nl}"));
            }
            xml.insert_str(range.end, &block);
            return Ok(());
        };
        if el.self_closing {
            return Ok(());
        }
        range = el.open.end..el.content_end;
    }
    let leaf_tag = *path.last().unwrap();
    if let Some(el) = find_xml(&masked, range.clone(), leaf_tag) {
        let slice = &xml[el.open.clone()];
        if let Some(vs) = slice.find("value=\"") {
            let start = el.open.start + vs + "value=\"".len();
            if let Some(ve) = xml[start..el.open.end].find('"') {
                xml.replace_range(start..start + ve, value);
                return Ok(());
            }
        }
    }
    // Missing leaf inside an existing section: insert cleanly before `</section>`.
    let nl = if xml.contains("\r\n") { "\r\n" } else { "\n" };
    let insert = format!("    <{leaf_tag} value=\"{value}\" />{nl}");
    xml.insert_str(range.end, &insert);
    Ok(())
}

/// Reads saved F1 menu settings from `victory-launcher.toml` text and returns
/// `(VAR, VALUE)` pairs for standalone `victory.exe` launches, setting ONLY
/// variables that `get` reports as unset/empty so explicit CLI/env vars always win.
pub fn saved_menu_env(
    toml: &str,
    get: &dyn Fn(&str) -> Option<String>,
) -> Vec<(&'static str, String)> {
    let unset = |k: &str| get(k).is_none_or(|v| v.trim().is_empty());
    let mut out = Vec::new();

    // Stats overlay level & corner
    if let Some(lvl) = read_toml_raw(toml, None, "stats_level")
        .and_then(|v| v.parse::<u8>().ok())
        .map(|v| v.min(3))
    {
        if unset("VICTORY_STATS") {
            out.push(("VICTORY_STATS", lvl.to_string()));
        }
        if unset("VICTORY_FPS_COUNTER") {
            out.push((
                "VICTORY_FPS_COUNTER",
                if lvl > 0 { "1" } else { "0" }.into(),
            ));
        }
    } else if read_toml_raw(toml, None, "fps_overlay")
        .is_some_and(|v| v.eq_ignore_ascii_case("false"))
    {
        if unset("VICTORY_STATS") {
            out.push(("VICTORY_STATS", "0".into()));
        }
        if unset("VICTORY_FPS_COUNTER") {
            out.push(("VICTORY_FPS_COUNTER", "0".into()));
        }
    }
    if unset("VICTORY_STATS_CORNER")
        && let Some(c) = read_toml_string(toml, None, "stats_corner")
        && matches!(c.as_str(), "tl" | "tr" | "bl" | "br")
    {
        out.push(("VICTORY_STATS_CORNER", c));
    }
    if unset("VICTORY_COMPILE_BANNER")
        && read_toml_raw(toml, None, "compile_banner")
            .is_some_and(|v| v.eq_ignore_ascii_case("false"))
    {
        out.push(("VICTORY_COMPILE_BANNER", "0".into()));
    }
    if unset("VICTORY_DISPLAY")
        && unset("VICTORY_BORDERLESS")
        && unset("VICTORY_VK_BORDERLESS")
        && read_toml_raw(toml, None, "borderless").is_some_and(|v| v.eq_ignore_ascii_case("false"))
    {
        out.push(("VICTORY_DISPLAY", "windowed".into()));
    }
    if unset("VICTORY_HDR_PAPER_WHITE")
        && let Some(nits) = read_toml_raw(toml, None, "hdr_paper_white")
            .and_then(|v| v.parse::<u32>().ok())
            .map(|n| n.clamp(80, 500))
        && nits != 150
    {
        out.push(("VICTORY_HDR_PAPER_WHITE", nits.to_string()));
    }
    if unset("VICTORY_FPS_LIMIT")
        && let Some(lim) = read_toml_string(toml, None, "fps_limit")
    {
        let fps = match lim.as_str() {
            "fps30" => Some("30"),
            "fps40" => Some("40"),
            "fps48" => Some("48"),
            "fps60" => Some("60"),
            "fps90" => Some("90"),
            "fps120" => Some("120"),
            "fps144" => Some("144"),
            _ => None,
        };
        if let Some(fps) = fps {
            out.push(("VICTORY_FPS_LIMIT", fps.into()));
        }
    }
    if unset("VICTORY_VK_PRESENT_MODE") {
        if read_toml_raw(toml, None, "vsync").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
            out.push(("VICTORY_VK_PRESENT_MODE", "fifo".into()));
        } else if let Some(p) = read_toml_string(toml, None, "present")
            && matches!(p.as_str(), "immediate" | "fifo" | "mailbox")
        {
            out.push(("VICTORY_VK_PRESENT_MODE", p));
        }
    }

    // DLSS
    let toml_dlss =
        read_toml_raw(toml, None, "dlss").is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let dlss_active = get("VICTORY_DLSS")
        .map(|v| v.trim() == "1")
        .unwrap_or(toml_dlss);
    if unset("VICTORY_DLSS") && toml_dlss {
        out.push(("VICTORY_DLSS", "1".into()));
    }
    if dlss_active {
        if unset("VICTORY_DLSS_MODE")
            && let Some(m) = read_toml_string(toml, None, "dlss_mode")
        {
            let norm = match m.trim().to_ascii_lowercase().as_str() {
                "dlaa" => Some("dlaa"),
                "quality" => Some("quality"),
                "balanced" => Some("balanced"),
                "performance" => Some("performance"),
                "ultra-performance" | "ultraperformance" => Some("ultraperformance"),
                _ => None,
            };
            if let Some(v) = norm {
                out.push(("VICTORY_DLSS_MODE", v.into()));
            }
        }
        if unset("VICTORY_DLSS_PRESET")
            && let Some(p) = read_toml_string(toml, None, "dlss_preset")
            && matches!(
                p.trim().to_ascii_lowercase().as_str(),
                "default" | "auto" | "e" | "f" | "j" | "k" | "l" | "m"
            )
        {
            out.push(("VICTORY_DLSS_PRESET", p.trim().to_ascii_lowercase()));
        }
        let toml_rr =
            read_toml_raw(toml, None, "dlss_rr").is_some_and(|v| v.eq_ignore_ascii_case("true"));
        if unset("VICTORY_DLSS_RR") && toml_rr {
            out.push(("VICTORY_DLSS_RR", "1".into()));
        }
        if (toml_rr || get("VICTORY_DLSS_RR").is_some_and(|v| v.trim() == "1"))
            && unset("VICTORY_DLSS_RR_PRESET")
            && let Some(rp) = read_toml_string(toml, None, "dlss_rr_preset")
            && matches!(rp.trim().to_ascii_lowercase().as_str(), "d" | "e" | "f")
        {
            out.push(("VICTORY_DLSS_RR_PRESET", rp.trim().to_ascii_lowercase()));
        }
        if unset("VICTORY_DLSS_G")
            && let Some(fg) = read_toml_string(toml, None, "dlss_fg")
        {
            let mult = match fg.trim().to_ascii_lowercase().as_str() {
                "2x" | "x2" => Some("2"),
                "3x" | "x3" => Some("3"),
                "4x" | "x4" => Some("4"),
                _ => None,
            };
            if let Some(m) = mult {
                out.push(("VICTORY_DLSS_G", m.into()));
            }
        }
    }

    // Input (mouse look)
    if unset("VICTORY_MNK")
        && let Some(m) = read_toml_string(toml, None, "mnk_mode")
    {
        match m.trim().to_ascii_lowercase().as_str() {
            "off" => out.push(("VICTORY_MNK", "0".into())),
            "on" => out.push(("VICTORY_MNK", "1".into())),
            _ => {}
        }
    }
    if unset("VICTORY_MOUSE_SENS")
        && let Some(s) = read_toml_raw(toml, None, "mouse_sens")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
    {
        out.push(("VICTORY_MOUSE_SENS", format!("{:.2}", s.clamp(0.2, 3.0))));
    }
    if unset("VICTORY_MOUSE_INVERT_Y")
        && read_toml_raw(toml, None, "mouse_invert_y")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        out.push(("VICTORY_MOUSE_INVERT_Y", "1".into()));
    }

    // Output resolution (only when neither VICTORY_OUTPUT nor VICTORY_RESOLUTION is set)
    if unset("VICTORY_OUTPUT")
        && unset("VICTORY_RESOLUTION")
        && let Some(r) = read_toml_string(toml, None, "resolution")
    {
        let size = match r.trim().to_ascii_lowercase().as_str() {
            "r720" => Some("1280x720"),
            "r1080" => Some("1920x1080"),
            "r1440" => Some("2560x1440"),
            "r2160" => Some("3840x2160"),
            "w2560x1080" => Some("2560x1080"),
            "w3440x1440" => Some("3440x1440"),
            "w3840x1600" => Some("3840x1600"),
            "w5120x1440" => Some("5120x1440"),
            _ => None,
        };
        if let Some(sz) = size {
            out.push(("VICTORY_OUTPUT", sz.into()));
        }
    }

    // Anisotropic filtering floor
    if unset("VICTORY_VK_FORCE_AF")
        && let Some(af) = read_toml_string(toml, Some("graphics"), "anisotropic_filtering")
    {
        let lvl = match af.trim().to_ascii_lowercase().as_str() {
            "2x" => Some("2"),
            "4x" => Some("4"),
            "8x" => Some("8"),
            "16x" => Some("16"),
            _ => None,
        };
        if let Some(lvl) = lvl {
            out.push(("VICTORY_VK_FORCE_AF", lvl.into()));
        }
    }

    out
}

/// Path to the launcher/standalone TOML file, exposed for standalone startup loading.
pub fn launcher_config_path() -> Option<PathBuf> {
    launcher_toml_path()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_patch_preserves_comments_and_sections() {
        let src = "# launcher config\ndlss = true\nfps_overlay = false\n\n[graphics]\nmotion_blur = true\n";
        let out = patch_toml(src, None, "fps_overlay", "true");
        assert!(out.contains("# launcher config"));
        assert!(out.contains("fps_overlay = true"));
        let out2 = patch_toml(&out, Some("graphics"), "motion_blur", "false");
        assert!(out2.contains("motion_blur = false"));
        let out3 = patch_toml(&out2, Some("graphics"), "lod_scale", "0.75");
        assert!(out3.contains("lod_scale = 0.75"));
        assert_eq!(
            read_toml_raw(&out3, Some("graphics"), "lod_scale").as_deref(),
            Some("0.75")
        );
    }

    #[test]
    fn the_present_mode_replaces_the_older_vsync_key() {
        let src =
            "# mine\npresent = \"fifo\"\nvsync = true\ndlss = true\n\n[graphics]\nvsync = 1\n";
        let out = with_present_mode(src, "immediate");
        assert_eq!(
            out,
            "# mine\npresent = \"immediate\"\ndlss = true\n\n[graphics]\nvsync = 1\n"
        );
        // Again, and on a file with neither key.
        assert_eq!(with_present_mode(&out, "immediate"), out);
        let out = with_present_mode("dlss = true\r\n", "mailbox");
        assert_eq!(out, "dlss = true\r\npresent = \"mailbox\"\r\n");
        assert_eq!(with_present_mode("", "fifo"), "present = \"fifo\"\n");
    }

    #[test]
    fn xml_patch_updates_and_extracts() {
        let xml = "<rage__fwSystemSettingsCollection>\n  <advancedGraphics>\n    <motionBlur value=\"true\" />\n  </advancedGraphics>\n</rage__fwSystemSettingsCollection>\n";
        assert_eq!(
            extract_xml_value(xml, &["advancedGraphics", "motionBlur"]).as_deref(),
            Some("true")
        );
        let updated = patch_xml(xml, &[("advancedGraphics/motionBlur", "false".into())]).unwrap();
        assert_eq!(
            extract_xml_value(&updated, &["advancedGraphics", "motionBlur"]).as_deref(),
            Some("false")
        );
    }

    #[test]
    fn launcher_toml_path_prefers_explicit_env_and_falls_back_to_data_dir() {
        let explicit = PathBuf::from(r"C:\launcher\victory-launcher.toml");
        let data = PathBuf::from(r"D:\victory-data\data");
        // Explicit VICTORY_LAUNCHER_CONFIG always wins even when exe is elsewhere.
        assert_eq!(
            launcher_toml_path_from(
                Some(explicit.clone()),
                Some(PathBuf::from(r"D:\other-bin")),
                Some(data.clone()),
            ),
            Some(explicit)
        );
        // Standalone exe with no launcher beside it falls back to <data_dir>/victory-launcher.toml.
        assert_eq!(
            launcher_toml_path_from(
                None,
                Some(PathBuf::from(r"D:\no-such-dir")),
                Some(data.clone())
            ),
            Some(data.join("victory-launcher.toml"))
        );
    }

    #[test]
    fn save_settings_xml_bootstraps_missing_file_and_persists_sharpen() {
        let dir = std::env::temp_dir().join(format!(
            "victory-persist-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let xml_path = dir.join("settings.xml");
        assert!(!xml_path.exists());
        let wrote = save_settings_xml_at(
            &xml_path,
            &[
                ("advancedGraphics/sharpenEnabled", "false".into()),
                ("advancedGraphics/lodScale", "0.750000".into()),
            ],
        )
        .unwrap();
        assert!(wrote);
        let text = std::fs::read_to_string(&xml_path).unwrap();
        assert_eq!(
            extract_xml_value(&text, &["advancedGraphics", "sharpenEnabled"]).as_deref(),
            Some("false")
        );
        assert_eq!(
            extract_xml_value(&text, &["advancedGraphics", "lodScale"]).as_deref(),
            Some("0.750000")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saved_menu_env_respects_explicit_env_and_legacy_aliases() {
        let toml = "\
            stats_level = 1\n\
            stats_corner = \"br\"\n\
            compile_banner = false\n\
            borderless = false\n\
            hdr_paper_white = 240\n\
            fps_limit = \"fps144\"\n\
            present = \"mailbox\"\n\
            dlss = true\n\
            dlss_mode = \"ultra-performance\"\n\
            dlss_preset = \"e\"\n\
            dlss_rr = true\n\
            dlss_rr_preset = \"f\"\n\
            dlss_fg = \"x2\"\n\
            mnk_mode = \"on\"\n\
            mouse_sens = 1.25\n\
            mouse_invert_y = true\n\
            resolution = \"w3440x1440\"\n\
            \n\
            [graphics]\n\
            anisotropic_filtering = \"8x\"\n";
        let env = saved_menu_env(toml, &|_| None);
        let get = |k: &str| env.iter().find(|(ek, _)| *ek == k).map(|(_, v)| v.as_str());
        assert_eq!(get("VICTORY_STATS"), Some("1"));
        assert_eq!(get("VICTORY_STATS_CORNER"), Some("br"));
        assert_eq!(get("VICTORY_COMPILE_BANNER"), Some("0"));
        assert_eq!(get("VICTORY_DISPLAY"), Some("windowed"));
        assert_eq!(get("VICTORY_HDR_PAPER_WHITE"), Some("240"));
        assert_eq!(get("VICTORY_FPS_LIMIT"), Some("144"));
        assert_eq!(get("VICTORY_VK_PRESENT_MODE"), Some("mailbox"));
        assert_eq!(get("VICTORY_DLSS"), Some("1"));
        assert_eq!(get("VICTORY_DLSS_MODE"), Some("ultraperformance"));
        assert_eq!(get("VICTORY_DLSS_PRESET"), Some("e"));
        assert_eq!(get("VICTORY_DLSS_RR"), Some("1"));
        assert_eq!(get("VICTORY_DLSS_RR_PRESET"), Some("f"));
        assert_eq!(get("VICTORY_DLSS_G"), Some("2"));
        assert_eq!(get("VICTORY_MNK"), Some("1"));
        assert_eq!(get("VICTORY_MOUSE_SENS"), Some("1.25"));
        assert_eq!(get("VICTORY_MOUSE_INVERT_Y"), Some("1"));
        assert_eq!(get("VICTORY_OUTPUT"), Some("3440x1440"));
        assert_eq!(get("VICTORY_VK_FORCE_AF"), Some("8"));

        // Explicit env vars ALWAYS take precedence over TOML values.
        let env2 = saved_menu_env(toml, &|k| match k {
            "VICTORY_STATS" => Some("0".into()),
            "VICTORY_STATS_CORNER" => Some("tl".into()),
            "VICTORY_FPS_LIMIT" => Some("60".into()),
            "VICTORY_OUTPUT" => Some("1920x1080".into()),
            _ => None,
        });
        assert!(!env2.iter().any(|(k, _)| *k == "VICTORY_STATS"));
        assert!(!env2.iter().any(|(k, _)| *k == "VICTORY_STATS_CORNER"));
        assert!(!env2.iter().any(|(k, _)| *k == "VICTORY_FPS_LIMIT"));
        assert!(!env2.iter().any(|(k, _)| *k == "VICTORY_OUTPUT"));
    }
}
