//! Safe, read-only mod discovery and metadata extraction for the Mods tab.
//!
//! Scans the exact same directories as `apps/victory/src/mods.rs` relative to
//! the configured `victory.exe` directory (falling back to the launcher's own
//! directory), classifies each discovered file, and extracts metadata purely by
//! reading bytes from disk (optional `mod.json` / `manifest.json` and Windows
//! PE `VS_VERSION_INFO` resources). Never loads or executes any DLL.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// System / graphics / input proxy DLLs that QFV never loads as mods.
/// Kept in sync with `apps/victory/src/mods.rs`.
const PROXY_DLL_DENYLIST: &[&str] = &[
    "dxgi.dll",
    "d3d12.dll",
    "d3d11.dll",
    "dinput8.dll",
    "version.dll",
    "winmm.dll",
    "xinput1_3.dll",
    "xinput1_4.dll",
    "xinput9_1_0.dll",
    "vulkan-1.dll",
];

/// Post-map runtime SDK DLLs (loaded before `.asi` plugins).
/// Kept in sync with `apps/victory/src/mods.rs`.
const POST_MAP_SDKS: &[&str] = &["scripthookvi.dll", "vicehook.dll"];

/// Classification of a discovered mod file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ModKind {
    /// Loaded before the title PE is mapped (`mods/*.dll`).
    PreMapDll,
    /// Runtime SDK loaded post-map before `.asi` scripts (`ScriptHookVI.dll`, `ViceHook.dll`).
    RuntimeSdk,
    /// `.asi` script plugin loaded post-map (`mods/`, `mods/shvi/plugins/`, `scripts/`).
    AsiScript,
    /// System / graphics / input proxy DLL skipped by QFV's loader.
    ProxyBlocked,
}

impl ModKind {
    pub fn label(self) -> &'static str {
        match self {
            ModKind::PreMapDll => "Pre-map DLL",
            ModKind::RuntimeSdk => "Runtime SDK",
            ModKind::AsiScript => "ASI Script",
            ModKind::ProxyBlocked => "Blocked (system proxy)",
        }
    }

    pub fn is_blocked(self) -> bool {
        self == ModKind::ProxyBlocked
    }
}

/// Read-only metadata extracted from a companion manifest or PE `VS_VERSION_INFO`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModMeta {
    pub name: Option<String>,
    pub version: Option<String>,
    pub author: Option<String>,
    pub description: Option<String>,
}

/// One discovered mod file on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredMod {
    /// Original filename on disk (e.g. `native_input.dll`).
    pub filename: String,
    /// Lowercase filename used as the key in `Settings::disabled_mods`.
    pub filename_lower: String,
    /// Full path on disk.
    pub path: PathBuf,
    /// Relative location label (`mods/`, `mods/shvi/plugins/`, `scripts/`, or `exe folder`).
    pub location: String,
    pub kind: ModKind,
    pub size_bytes: u64,
    pub meta: ModMeta,
}

impl DiscoveredMod {
    /// Display title: manifest/PE name if present, else the filename.
    pub fn display_title(&self) -> &str {
        self.meta
            .name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.filename)
    }

    /// Whether this is `native_input.dll` (stands down built-in KB/M & prompts).
    pub fn is_native_input(&self) -> bool {
        self.filename_lower == "native_input.dll"
    }

    /// Human-readable file size (`512 B`, `14.2 KB`, `1.8 MB`).
    pub fn size_display(&self) -> String {
        format_size(self.size_bytes)
    }
}

/// Returns the lowercase filename component of `name_or_path`.
pub fn lowercase_filename(name_or_path: &str) -> String {
    Path::new(name_or_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(name_or_path)
        .to_ascii_lowercase()
}

/// Whether `filename` is a system/graphics/input proxy DLL skipped by QFV.
pub fn is_proxy_dll(filename: &str) -> bool {
    let lower = lowercase_filename(filename);
    PROXY_DLL_DENYLIST.contains(&lower.as_str())
        || lower.starts_with("sl.")
        || lower.starts_with("nvngx_")
}

/// Whether `filename` is a post-map runtime SDK (`ScriptHookVI.dll`, `ViceHook.dll`).
pub fn is_post_map_sdk(filename: &str) -> bool {
    let lower = lowercase_filename(filename);
    POST_MAP_SDKS.contains(&lower.as_str())
}

/// Classifies a discovered `.dll` or `.asi` filename.
pub fn classify(filename: &str) -> ModKind {
    if is_proxy_dll(filename) {
        ModKind::ProxyBlocked
    } else if is_post_map_sdk(filename) {
        ModKind::RuntimeSdk
    } else if Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("asi"))
    {
        ModKind::AsiScript
    } else {
        ModKind::PreMapDll
    }
}

/// Formats a byte count into a concise human-readable string.
pub fn format_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / MB)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / KB)
    } else {
        format!("{bytes} B")
    }
}

fn dedup_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}

fn list_files_with_exts(dir: &Path, exts: &[&str]) -> Vec<(String, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| exts.iter().any(|want| e.eq_ignore_ascii_case(want)))
        })
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().into_owned();
            Some((name, p))
        })
        .collect();
    found.sort_by_key(|a| a.0.to_ascii_lowercase());
    found
}

/// Scans all QFV mod directories under `exe_dir` without loading any DLLs.
pub fn scan(exe_dir: &Path) -> Vec<DiscoveredMod> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    let mut add = |name: String, path: PathBuf, location: &str| {
        if !seen.insert(dedup_key(&path)) {
            return;
        }
        let kind = classify(&name);
        let size_bytes = path.metadata().map(|m| m.len()).unwrap_or(0);
        let meta = extract_metadata(&path);
        let filename_lower = name.to_ascii_lowercase();
        out.push(DiscoveredMod {
            filename: name,
            filename_lower,
            path,
            location: location.to_owned(),
            kind,
            size_bytes,
            meta,
        });
    };

    // 1. `<exe_dir>/mods/` (`*.dll`, `*.asi`)
    let mods_dir = exe_dir.join("mods");
    for (name, path) in list_files_with_exts(&mods_dir, &["dll", "asi"]) {
        add(name, path, "mods/");
    }

    // 2. `<exe_dir>/` (ONLY runtime SDK DLLs: ScriptHookVI.dll / ViceHook.dll)
    for (name, path) in list_files_with_exts(exe_dir, &["dll"]) {
        if is_post_map_sdk(&name) {
            add(name, path, "exe folder");
        }
    }

    // 3. `<exe_dir>/mods/shvi/plugins/` (`*.asi`)
    let shvi_dir = mods_dir.join("shvi").join("plugins");
    for (name, path) in list_files_with_exts(&shvi_dir, &["asi"]) {
        add(name, path, "mods/shvi/plugins/");
    }

    // 4. `<exe_dir>/scripts/` (`*.asi`)
    let scripts_dir = exe_dir.join("scripts");
    for (name, path) in list_files_with_exts(&scripts_dir, &["asi"]) {
        add(name, path, "scripts/");
    }

    // Deterministic display order: Pre-map DLLs -> Runtime SDKs -> ASI Scripts -> Blocked Proxies,
    // then by location and lowercase filename.
    out.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.location.cmp(&b.location))
            .then_with(|| a.filename_lower.cmp(&b.filename_lower))
    });
    out
}

/// Extracts metadata from a companion `mod.json`/`manifest.json` and/or
/// Windows PE `VS_VERSION_INFO`, with manifest fields taking precedence.
pub fn extract_metadata(path: &Path) -> ModMeta {
    let manifest = read_companion_manifest(path).unwrap_or_default();
    let pe = read_pe_version_info(path).unwrap_or_default();
    merge_meta(manifest, pe)
}

fn clean_opt(s: Option<String>) -> Option<String> {
    s.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn merge_meta(primary: ModMeta, fallback: ModMeta) -> ModMeta {
    let name = clean_opt(primary.name).or_else(|| clean_opt(fallback.name));
    let version = clean_opt(primary.version).or_else(|| clean_opt(fallback.version));
    let author = clean_opt(primary.author).or_else(|| clean_opt(fallback.author));
    let mut description =
        clean_opt(primary.description).or_else(|| clean_opt(fallback.description));
    if description.as_deref() == name.as_deref() {
        description = None;
    }
    ModMeta {
        name,
        version,
        author,
        description,
    }
}

/// Looks for an optional `mod.json` or `manifest.json` in a matching companion
/// folder (`<dir>/<stem>/mod.json`, `<dir>/<stem>/manifest.json`) or beside
/// the file (`<dir>/mod.json`, `<dir>/manifest.json`).
fn read_companion_manifest(mod_path: &Path) -> Option<ModMeta> {
    let dir = mod_path.parent()?;
    let stem = mod_path.file_stem().and_then(|s| s.to_str());
    let mut candidates = Vec::with_capacity(4);
    if let Some(stem) = stem {
        candidates.push(dir.join(stem).join("mod.json"));
        candidates.push(dir.join(stem).join("manifest.json"));
    }
    candidates.push(dir.join("mod.json"));
    candidates.push(dir.join("manifest.json"));

    for cand in candidates {
        if let Ok(text) = std::fs::read_to_string(&cand)
            && let Some(meta) = parse_manifest_json(&text)
        {
            return Some(meta);
        }
    }
    None
}

// ---------------------------------------------------------------- lightweight JSON extractor

/// Minimal, allocation-light parser that extracts top-level string fields
/// (`name`, `version`, `author`, `description`) from a JSON object without
/// requiring an external JSON crate.
pub fn parse_manifest_json(text: &str) -> Option<ModMeta> {
    let mut p = JsonCursor::new(text.trim_start_matches('\u{feff}'));
    p.skip_ws();
    if !p.consume_byte(b'{') {
        return None;
    }
    let mut meta = ModMeta::default();
    let mut any = false;
    loop {
        p.skip_ws();
        if p.consume_byte(b'}') {
            break;
        }
        let key = p.parse_string()?;
        p.skip_ws();
        if !p.consume_byte(b':') {
            return None;
        }
        p.skip_ws();
        if p.peek() == Some(b'"') {
            let val = p.parse_string()?;
            match key.as_str() {
                "name" if meta.name.is_none() => {
                    meta.name = clean_opt(Some(val));
                    any = true;
                }
                "version" if meta.version.is_none() => {
                    meta.version = clean_opt(Some(val));
                    any = true;
                }
                "author" if meta.author.is_none() => {
                    meta.author = clean_opt(Some(val));
                    any = true;
                }
                "description" if meta.description.is_none() => {
                    meta.description = clean_opt(Some(val));
                    any = true;
                }
                _ => {}
            }
        } else {
            p.skip_value()?;
        }
        p.skip_ws();
        if p.consume_byte(b',') {
            continue;
        }
        if p.consume_byte(b'}') {
            break;
        }
        return None;
    }
    any.then_some(meta)
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn consume_byte(&mut self, want: u8) -> bool {
        if self.peek() == Some(want) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if !self.consume_byte(b'"') {
            return None;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Some(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos)?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.bytes.get(self.pos..self.pos + 4)?)
                                .ok()?;
                            let code = u16::from_str_radix(hex, 16).ok()?;
                            self.pos += 4;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                            {
                                let low_hex = std::str::from_utf8(
                                    self.bytes.get(self.pos + 2..self.pos + 6)?,
                                )
                                .ok()?;
                                let low = u16::from_str_radix(low_hex, 16).ok()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    self.pos += 6;
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                    }
                                    continue;
                                }
                            }
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            }
                        }
                        _ => return None,
                    }
                }
                _ => {
                    // Copy UTF-8 scalar cleanly.
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..]).ok()?;
                    let ch = s.chars().next()?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        None
    }

    fn skip_value(&mut self) -> Option<()> {
        self.skip_ws();
        match self.peek()? {
            b'"' => {
                let _ = self.parse_string()?;
                Some(())
            }
            b'{' => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.consume_byte(b'}') {
                        return Some(());
                    }
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    if !self.consume_byte(b':') {
                        return None;
                    }
                    self.skip_value()?;
                    self.skip_ws();
                    if self.consume_byte(b',') {
                        continue;
                    }
                    return self.consume_byte(b'}').then_some(());
                }
            }
            b'[' => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.consume_byte(b']') {
                        return Some(());
                    }
                    self.skip_value()?;
                    self.skip_ws();
                    if self.consume_byte(b',') {
                        continue;
                    }
                    return self.consume_byte(b']').then_some(());
                }
            }
            _ => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                        break;
                    }
                    self.pos += 1;
                }
                (self.pos > start).then_some(())
            }
        }
    }
}

// ---------------------------------------------------------------- pure-Rust PE VS_VERSION_INFO

const RT_VERSION: u32 = 16;
/// Cap on how much of a `.rsrc` section we read into memory (8 MiB).
const MAX_RSRC_BYTES: usize = 8 * 1024 * 1024;
/// Cap on how much of a single `VS_VERSION_INFO` blob we read (512 KiB).
const MAX_VERSION_BYTES: usize = 512 * 1024;

#[derive(Clone, Copy)]
struct PeSection {
    va: u32,
    vsize: u32,
    raw_size: u32,
    raw_ptr: u32,
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let b: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(b))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

fn rva_to_file_offset(sections: &[PeSection], rva: u32) -> Option<u64> {
    for s in sections {
        let span = s.vsize.max(s.raw_size);
        if rva >= s.va && rva < s.va.saturating_add(span) {
            let delta = rva - s.va;
            if delta < s.raw_size {
                return Some(u64::from(s.raw_ptr) + u64::from(delta));
            }
        }
    }
    None
}

fn read_at(f: &mut File, offset: u64, len: usize) -> Option<Vec<u8>> {
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// Pure-Rust, read-only Windows PE `RT_VERSION` (`VS_VERSION_INFO`) extractor.
/// Reads only the PE headers and `.rsrc` tree — never loads or executes the DLL.
pub fn read_pe_version_info(path: &Path) -> Option<ModMeta> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    if file_len < 64 {
        return None;
    }
    let dos = read_at(&mut f, 0, 64)?;
    if &dos[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u64::from(read_u32_le(&dos, 0x3C)?);
    if pe_off.checked_add(24)? > file_len {
        return None;
    }
    let pe_head = read_at(&mut f, pe_off, 24)?;
    if &pe_head[0..4] != b"PE\0\0" {
        return None;
    }
    let num_sections = usize::from(read_u16_le(&pe_head, 6)?);
    let opt_size = usize::from(read_u16_le(&pe_head, 20)?);
    if num_sections == 0 || num_sections > 128 || opt_size < 120 {
        return None;
    }
    let opt_off = pe_off.checked_add(24)?;
    let opt = read_at(&mut f, opt_off, opt_size)?;
    let magic = read_u16_le(&opt, 0)?;
    let (rva_count_off, data_dir_off) = match magic {
        0x010b => (92usize, 96usize),   // PE32
        0x020b => (108usize, 112usize), // PE32+
        _ => return None,
    };
    let rva_count = read_u32_le(&opt, rva_count_off)?;
    if rva_count <= 2 {
        return None;
    }
    // DataDirectory[2] = Resource Table
    let rsrc_rva = read_u32_le(&opt, data_dir_off + 16)?;
    let rsrc_size = read_u32_le(&opt, data_dir_off + 20)?;
    if rsrc_rva == 0 || rsrc_size < 16 {
        return None;
    }

    let sec_off = opt_off.checked_add(opt_size as u64)?;
    let sec_bytes = read_at(&mut f, sec_off, num_sections * 40)?;
    let mut sections = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let base = i * 40;
        sections.push(PeSection {
            vsize: read_u32_le(&sec_bytes, base + 8)?,
            va: read_u32_le(&sec_bytes, base + 12)?,
            raw_size: read_u32_le(&sec_bytes, base + 16)?,
            raw_ptr: read_u32_le(&sec_bytes, base + 20)?,
        });
    }

    let rsrc_file_off = rva_to_file_offset(&sections, rsrc_rva)?;
    let rsrc_len = (rsrc_size as usize)
        .min(MAX_RSRC_BYTES)
        .min(file_len.saturating_sub(rsrc_file_off) as usize);
    let rsrc = read_at(&mut f, rsrc_file_off, rsrc_len)?;

    let (data_rva, data_size) = find_rt_version_data_entry(&rsrc)?;
    let data_file_off = rva_to_file_offset(&sections, data_rva)?;
    let read_len = (data_size as usize)
        .min(MAX_VERSION_BYTES)
        .min(file_len.saturating_sub(data_file_off) as usize);
    let blob = read_at(&mut f, data_file_off, read_len)?;
    parse_vs_version_info(&blob)
}

/// Walks the 3-level PE resource directory (`RT_VERSION` -> first ID -> first
/// language) and returns `(data_rva, data_size)`.
fn find_rt_version_data_entry(rsrc: &[u8]) -> Option<(u32, u32)> {
    // Level 1: Type directory — look for ID == RT_VERSION (16).
    let l2_off = find_resource_dir_entry(rsrc, 0, Some(RT_VERSION))?;
    if l2_off & 0x8000_0000 == 0 {
        return None;
    }
    // Level 2: Name/ID directory — take first entry.
    let l3_off = find_resource_dir_entry(rsrc, (l2_off & 0x7FFF_FFFF) as usize, None)?;
    if l3_off & 0x8000_0000 == 0 {
        return None;
    }
    // Level 3: Language directory — take first entry.
    let data_entry_off = find_resource_dir_entry(rsrc, (l3_off & 0x7FFF_FFFF) as usize, None)?;
    if data_entry_off & 0x8000_0000 != 0 {
        return None;
    }
    let off = data_entry_off as usize;
    let data_rva = read_u32_le(rsrc, off)?;
    let data_size = read_u32_le(rsrc, off + 4)?;
    if data_rva == 0 || data_size == 0 {
        return None;
    }
    Some((data_rva, data_size))
}

fn find_resource_dir_entry(rsrc: &[u8], dir_off: usize, want_id: Option<u32>) -> Option<u32> {
    let named = usize::from(read_u16_le(rsrc, dir_off + 12)?);
    let id_count = usize::from(read_u16_le(rsrc, dir_off + 14)?);
    let total = named.checked_add(id_count)?;
    let entries_base = dir_off.checked_add(16)?;
    for i in 0..total {
        let e = entries_base.checked_add(i * 8)?;
        let name_or_id = read_u32_le(rsrc, e)?;
        let offset_to_data = read_u32_le(rsrc, e + 4)?;
        match want_id {
            Some(id) => {
                if name_or_id & 0x8000_0000 == 0 && (name_or_id & 0xFFFF) == id {
                    return Some(offset_to_data);
                }
            }
            None => return Some(offset_to_data),
        }
    }
    None
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Reads a NUL-terminated UTF-16LE string from `buf[start..limit]`, returning
/// `(decoded_string, offset_past_nul)`.
fn read_utf16_nul(buf: &[u8], start: usize, limit: usize) -> Option<(String, usize)> {
    let mut units = Vec::new();
    let mut pos = start;
    while pos + 2 <= limit {
        let u = read_u16_le(buf, pos)?;
        pos += 2;
        if u == 0 {
            return Some((String::from_utf16_lossy(&units), pos));
        }
        units.push(u);
    }
    None
}

/// Parses a `VS_VERSION_INFO` binary blob and extracts `ProductName`,
/// `FileDescription`, `FileVersion`, and `CompanyName` from `StringFileInfo`.
pub fn parse_vs_version_info(blob: &[u8]) -> Option<ModMeta> {
    let root_len = usize::from(read_u16_le(blob, 0)?).min(blob.len());
    let root_val_len = usize::from(read_u16_le(blob, 2)?);
    if root_len < 6 {
        return None;
    }
    let (root_key, after_key) = read_utf16_nul(blob, 6, root_len)?;
    if root_key != "VS_VERSION_INFO" {
        return None;
    }
    let mut pos = align4(align4(after_key).checked_add(root_val_len)?);
    let mut product_name: Option<String> = None;
    let mut file_desc: Option<String> = None;
    let mut file_version: Option<String> = None;
    let mut company_name: Option<String> = None;

    while pos + 6 <= root_len {
        let child_len = usize::from(read_u16_le(blob, pos)?);
        if child_len < 6 {
            break;
        }
        let child_end = pos.saturating_add(child_len).min(root_len);
        if let Some((key, after)) = read_utf16_nul(blob, pos + 6, child_end)
            && key == "StringFileInfo"
        {
            let mut st_pos = align4(after);
            while st_pos + 6 <= child_end {
                let st_len = usize::from(read_u16_le(blob, st_pos)?);
                if st_len < 6 {
                    break;
                }
                let st_end = st_pos.saturating_add(st_len).min(child_end);
                if let Some((_lang, st_after)) = read_utf16_nul(blob, st_pos + 6, st_end) {
                    let mut entry_pos = align4(st_after);
                    while entry_pos + 6 <= st_end {
                        let e_len = usize::from(read_u16_le(blob, entry_pos)?);
                        let e_val_len = usize::from(read_u16_le(blob, entry_pos + 2)?);
                        let e_type = read_u16_le(blob, entry_pos + 4)?;
                        if e_len < 6 {
                            break;
                        }
                        let e_end = entry_pos.saturating_add(e_len).min(st_end);
                        if let Some((k, k_after)) = read_utf16_nul(blob, entry_pos + 6, e_end) {
                            let val_start = align4(k_after);
                            let val_str = if e_type == 1 && e_val_len > 0 {
                                let max_bytes = e_val_len.saturating_mul(2);
                                let val_limit = val_start.saturating_add(max_bytes).min(e_end);
                                read_utf16_nul(blob, val_start, val_limit)
                                    .map(|(s, _)| s)
                                    .or_else(|| {
                                        let units: Vec<u16> = blob[val_start..val_limit]
                                            .as_chunks::<2>()
                                            .0
                                            .iter()
                                            .map(|&c| u16::from_le_bytes(c))
                                            .take_while(|&u| u != 0)
                                            .collect();
                                        Some(String::from_utf16_lossy(&units))
                                    })
                            } else {
                                None
                            };
                            if let Some(v) = clean_opt(val_str) {
                                match k.as_str() {
                                    "ProductName" if product_name.is_none() => {
                                        product_name = Some(v);
                                    }
                                    "FileDescription" if file_desc.is_none() => {
                                        file_desc = Some(v);
                                    }
                                    "FileVersion" if file_version.is_none() => {
                                        file_version = Some(v);
                                    }
                                    "CompanyName" if company_name.is_none() => {
                                        company_name = Some(v);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        entry_pos = align4(e_end);
                    }
                }
                st_pos = align4(st_end);
            }
        }
        pos = align4(child_end);
    }

    let name = product_name.or_else(|| file_desc.clone());
    let description = if file_desc.as_deref() == name.as_deref() {
        None
    } else {
        file_desc
    };
    if name.is_none() && file_version.is_none() && company_name.is_none() && description.is_none() {
        return None;
    }
    Some(ModMeta {
        name,
        version: file_version,
        author: company_name,
        description,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_matches_victory_mods_rules() {
        for blocked in [
            "dxgi.dll",
            "DXGI.DLL",
            "d3d12.dll",
            "d3d11.dll",
            "dinput8.dll",
            "version.dll",
            "winmm.dll",
            "xinput1_3.dll",
            "XInput1_4.dll",
            "xinput9_1_0.dll",
            "vulkan-1.dll",
            "sl.interposer.dll",
            "SL.DLSS.dll",
            "nvngx_dlss.dll",
            "NVNGX_DLSSG.dll",
        ] {
            assert_eq!(classify(blocked), ModKind::ProxyBlocked, "{blocked}");
            assert!(classify(blocked).is_blocked());
        }
        assert_eq!(classify("ScriptHookVI.dll"), ModKind::RuntimeSdk);
        assert_eq!(classify("vicehook.dll"), ModKind::RuntimeSdk);
        assert_eq!(classify("Kerosene.asi"), ModKind::AsiScript);
        assert_eq!(classify("NativeTrainerVI.ASI"), ModKind::AsiScript);
        assert_eq!(classify("native_input.dll"), ModKind::PreMapDll);
        assert_eq!(classify("custom_fix.dll"), ModKind::PreMapDll);
    }

    #[test]
    fn parse_manifest_json_handles_strings_escapes_and_nested_objects() {
        let json = r#"{
            "nested": { "name": "wrong", "items": [1, 2, true, null] },
            "name": "PC Native Controls",
            "version": "1.4.2",
            "author": "JF \"Modder\"",
            "description": "True KB/M & glyph\tsupport",
            "enabled": true
        }"#;
        let meta = parse_manifest_json(json).expect("manifest parses");
        assert_eq!(meta.name.as_deref(), Some("PC Native Controls"));
        assert_eq!(meta.version.as_deref(), Some("1.4.2"));
        assert_eq!(meta.author.as_deref(), Some("JF \"Modder\""));
        assert_eq!(
            meta.description.as_deref(),
            Some("True KB/M & glyph\tsupport")
        );

        assert_eq!(parse_manifest_json("not json"), None);
        assert_eq!(parse_manifest_json("{}"), None);
    }

    fn build_version_node(
        key: &str,
        value_bytes: &[u8],
        val_len_header: u16,
        w_type: u16,
        children: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut out = vec![0u8; 6];
        for u in key.encode_utf16().chain(std::iter::once(0)) {
            out.extend_from_slice(&u.to_le_bytes());
        }
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        out.extend_from_slice(value_bytes);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        for c in children {
            out.extend_from_slice(c);
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
        }
        let len = out.len() as u16;
        out[0..2].copy_from_slice(&len.to_le_bytes());
        out[2..4].copy_from_slice(&val_len_header.to_le_bytes());
        out[4..6].copy_from_slice(&w_type.to_le_bytes());
        out
    }

    fn build_string_entry(key: &str, val: &str) -> Vec<u8> {
        let units: Vec<u16> = val.encode_utf16().chain(std::iter::once(0)).collect();
        let mut bytes = Vec::with_capacity(units.len() * 2);
        for u in &units {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        build_version_node(key, &bytes, units.len() as u16, 1, &[])
    }

    #[test]
    fn parse_synthetic_vs_version_info_extracts_fields() {
        let entries = vec![
            build_string_entry("CompanyName", "QFV Community"),
            build_string_entry("FileDescription", "Native input and prompt driver"),
            build_string_entry("FileVersion", "2.3.0.1"),
            build_string_entry("ProductName", "Native Input"),
        ];
        let table = build_version_node("040904b0", &[], 0, 1, &entries);
        let sfi = build_version_node("StringFileInfo", &[], 0, 1, &[table]);
        let fixed = vec![0u8; 52]; // VS_FIXEDFILEINFO size
        let root = build_version_node("VS_VERSION_INFO", &fixed, 52, 0, &[sfi]);

        let meta = parse_vs_version_info(&root).expect("parses synthetic VS_VERSION_INFO");
        assert_eq!(meta.name.as_deref(), Some("Native Input"));
        assert_eq!(
            meta.description.as_deref(),
            Some("Native input and prompt driver")
        );
        assert_eq!(meta.version.as_deref(), Some("2.3.0.1"));
        assert_eq!(meta.author.as_deref(), Some("QFV Community"));
    }

    #[cfg(windows)]
    #[test]
    fn reads_vs_version_info_from_real_windows_system_dll() {
        let sys_dll = Path::new(r"C:\Windows\System32\version.dll");
        if !sys_dll.is_file() {
            return;
        }
        let meta = read_pe_version_info(sys_dll).expect("version.dll has VS_VERSION_INFO");
        assert!(meta.name.is_some(), "expected ProductName/FileDescription");
        assert!(meta.version.is_some(), "expected FileVersion");
        assert!(meta.author.is_some(), "expected CompanyName");
    }

    #[test]
    fn scan_discovers_all_directories_and_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mods_dir = root.join("mods");
        let shvi_dir = mods_dir.join("shvi").join("plugins");
        let scripts_dir = root.join("scripts");
        std::fs::create_dir_all(&shvi_dir).unwrap();
        std::fs::create_dir_all(&scripts_dir).unwrap();

        // Pre-map DLL with companion folder manifest
        std::fs::write(mods_dir.join("native_input.dll"), vec![0u8; 2048]).unwrap();
        std::fs::create_dir_all(mods_dir.join("native_input")).unwrap();
        std::fs::write(
            mods_dir.join("native_input").join("mod.json"),
            r#"{"name":"Native Controls","version":"1.2.0","author":"JF","description":"Native mouse & keyboard"}"#,
        )
        .unwrap();

        // Proxy DLL in mods/ (should be flagged ProxyBlocked)
        std::fs::write(mods_dir.join("dxgi.dll"), b"proxy").unwrap();
        // Runtime SDK in exe_dir root (should be picked up) + non-SDK DLL in root (must be ignored)
        std::fs::write(root.join("ScriptHookVI.dll"), vec![0u8; 4096]).unwrap();
        std::fs::write(root.join("unrelated.dll"), b"ignore me").unwrap();
        // ASI scripts across all three locations
        std::fs::write(mods_dir.join("root.asi"), b"a").unwrap();
        std::fs::write(shvi_dir.join("Trainer.asi"), b"bb").unwrap();
        std::fs::write(scripts_dir.join("Kerosene.asi"), b"ccc").unwrap();

        let found = scan(root);
        let summary: Vec<(&str, ModKind, &str)> = found
            .iter()
            .map(|m| (m.filename.as_str(), m.kind, m.location.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("native_input.dll", ModKind::PreMapDll, "mods/"),
                ("ScriptHookVI.dll", ModKind::RuntimeSdk, "exe folder"),
                ("root.asi", ModKind::AsiScript, "mods/"),
                ("Trainer.asi", ModKind::AsiScript, "mods/shvi/plugins/"),
                ("Kerosene.asi", ModKind::AsiScript, "scripts/"),
                ("dxgi.dll", ModKind::ProxyBlocked, "mods/"),
            ]
        );
        let ni = &found[0];
        assert!(ni.is_native_input());
        assert_eq!(ni.display_title(), "Native Controls");
        assert_eq!(ni.meta.version.as_deref(), Some("1.2.0"));
        assert_eq!(ni.meta.author.as_deref(), Some("JF"));
        assert_eq!(ni.size_display(), "2.0 KB");
    }

    #[test]
    fn format_size_scales_cleanly() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(1536), "1.5 KB");
        assert_eq!(format_size(2 * 1024 * 1024), "2.0 MB");
    }
}
