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

/// Path to `victory-launcher.toml` beside the running `victory.exe`.
pub(crate) fn launcher_toml_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let p = dir.join("victory-launcher.toml");
    // Write to it if it already exists, or if `victory-launcher.exe` lives here.
    if p.is_file() || dir.join("victory-launcher.exe").is_file() {
        Some(p)
    } else {
        None
    }
}

/// Resolves `<data_dir>/7952987A/storage/settings/settings.xml` from
/// `VICTORY_DATA_DIR`, `victory-launcher.toml`, `victory.toml`, or
/// `%LOCALAPPDATA%\victory\data`.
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

fn resolve_data_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("VICTORY_DATA_DIR")
        && !d.is_empty()
    {
        return Some(PathBuf::from(d));
    }
    if let Some(toml_path) = launcher_toml_path()
        && let Ok(text) = std::fs::read_to_string(&toml_path)
        && let Some(val) = read_toml_string(&text, None, "data_dir")
        && !val.is_empty()
    {
        return Some(PathBuf::from(val));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && let Ok(text) = std::fs::read_to_string(dir.join("victory.toml"))
        && let Some(val) = read_toml_string(&text, Some("paths"), "data_dir")
        && !val.is_empty()
    {
        return Some(PathBuf::from(val));
    }
    std::env::var_os("LOCALAPPDATA")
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

/// Reads an existing key's value from `<section>/<tag>` in `settings.xml`.
pub(crate) fn read_settings_xml_value(section: &str, tag: &str) -> Option<String> {
    let path = settings_xml_path()?;
    let xml = std::fs::read_to_string(path).ok()?;
    extract_xml_value(&xml, &[section, tag])
}

/// Patches `<section>/<tag value="..." />` in `settings.xml` (only if the file
/// already exists and is a valid `<rage__fwSystemSettingsCollection>`).
pub(crate) fn save_settings_xml(entries: &[(&str, String)]) -> Result<bool, String> {
    let Some(path) = settings_xml_path() else {
        return Ok(false);
    };
    let Ok(old) = std::fs::read_to_string(&path) else {
        return Ok(false);
    };
    let new = patch_xml(&old, entries)?;
    if new == old {
        return Ok(false);
    }
    write_atomically(&path, new.as_bytes())?;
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
    for &seg in &path[..path.len() - 1] {
        let Some(el) = find_xml(&masked, range.clone(), seg) else {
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
}
