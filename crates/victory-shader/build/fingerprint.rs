//! The translator's fingerprint: a hash of everything that decides what the
//! translator emits for a container, made when the crate is built
//! (`build.rs`) and exposed as `victory_shader::TRANSLATOR_FINGERPRINT`.
//! The shader cache keys translations by it, so a rebuild that touches only
//! the GPU side, the memory code or the front end reuses every translation
//! (the same DXIL, so the same pipeline-library names), and a change to the
//! translator translates again.
//!
//! What goes in:
//! - every file of this crate's `src` and `build` folders, its `Cargo.toml`
//!   and `build.rs` (line endings made `\n`, so worktrees with different
//!   checkout settings agree);
//! - the `Cargo.lock` entries of the crates this one depends on (normal
//!   dependencies, not dev or build ones), transitively: name, version,
//!   source and checksum; a workspace crate among them adds its own files;
//! - from `build.rs`: the compiler's version, the target and its features,
//!   and this crate's enabled features except the two that leave the output
//!   alone (see `NEUTRAL_FEATURES`).
//!
//! Settings read at run time (the loop limit, the group barrier mode, the
//! host's wave width and view-heap cap, the `VICTORY_*` translation
//! switches) are not part of it: `emit::translation_settings` lists them and
//! the cache adds them to its key.
//!
//! Shared by `build.rs` and a unit test of the crate (`#[path]` includes).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// This crate's features that do not change what is emitted: `host` adds
/// D3D12 pipeline checks (`emit::host`), and `diagnostics` only lets
/// `VICTORY_SHADER_LOOP_LIMIT` be read, and the loop limit is in the
/// cache's run-time part of the key anyway.
pub const NEUTRAL_FEATURES: &[&str] = &["HOST", "DIAGNOSTICS"];

/// One input: a label (what it is) and its bytes.
pub type Part = (String, Vec<u8>);

/// The inputs of the crate at `crate_dir`, whose workspace's lock file
/// reads `lock`, in a fixed order. `workspace` is the folder that holds the
/// lock file: a workspace crate the translator depends on is looked for
/// under its `crates` folder.
pub fn inputs(crate_dir: &Path, workspace: &Path, lock: &str) -> std::io::Result<Vec<Part>> {
    let mut parts = Vec::new();
    let manifest = std::fs::read_to_string(crate_dir.join("Cargo.toml"))?;
    crate_files(crate_dir, "", &mut parts)?;
    let packages = parse_lock(lock);
    for name in closure(&packages, &normal_dependencies(&manifest)) {
        let Some(versions) = packages.get(&name) else {
            // Not in the lock (an optional dependency never enabled).
            parts.push((format!("package {name} (not locked)"), Vec::new()));
            continue;
        };
        for p in versions {
            parts.push((
                format!(
                    "package {} {} {} {}",
                    p.name,
                    p.version,
                    p.source.as_deref().unwrap_or("path"),
                    p.checksum.as_deref().unwrap_or("-")
                ),
                Vec::new(),
            ));
            if p.source.is_none() {
                let dir = workspace.join("crates").join(&p.name);
                if dir.join("Cargo.toml").is_file() {
                    crate_files(&dir, &format!("{}/", p.name), &mut parts)?;
                }
            }
        }
    }
    Ok(parts)
}

/// The fingerprint of `parts` and the build's own settings (`extra`), as
/// 64 hex digits.
pub fn fingerprint(parts: &[Part], extra: &[(&str, String)]) -> String {
    let mut h = blake3::Hasher::new();
    let mut add = |bytes: &[u8]| {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    add(b"victory translator fingerprint 1");
    for (label, bytes) in parts {
        add(label.as_bytes());
        add(bytes);
    }
    for (name, value) in extra {
        add(name.as_bytes());
        add(value.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

/// The folders and files of a crate that go in (paths relative to it).
fn crate_files(dir: &Path, prefix: &str, parts: &mut Vec<Part>) -> std::io::Result<()> {
    let mut files = Vec::new();
    for top in ["Cargo.toml", "build.rs"] {
        if dir.join(top).is_file() {
            files.push(PathBuf::from(top));
        }
    }
    for sub in ["src", "build"] {
        walk(dir, Path::new(sub), &mut files)?;
    }
    files.sort();
    for rel in files {
        let bytes = std::fs::read(dir.join(&rel))?;
        let name = rel.to_string_lossy().replace('\\', "/");
        parts.push((format!("file {prefix}{name}"), without_cr(bytes)));
    }
    Ok(())
}

fn walk(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let dir = root.join(rel);
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let rel = rel.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            walk(root, &rel, out)?;
        } else {
            out.push(rel);
        }
    }
    Ok(())
}

/// `\r\n` as `\n`.
fn without_cr(bytes: Vec<u8>) -> Vec<u8> {
    if !bytes.contains(&b'\r') {
        return bytes;
    }
    let mut out = Vec::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            continue;
        }
        out.push(b);
    }
    out
}

/// A `[[package]]` of `Cargo.lock`.
#[derive(Default, Debug)]
pub struct Package {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
    /// Dependency names (a `"name version"` entry keeps the name only).
    pub dependencies: Vec<String>,
}

/// The lock's packages by name (a crate locked at two versions has two).
pub fn parse_lock(lock: &str) -> BTreeMap<String, Vec<Package>> {
    fn finish(p: Option<Package>, out: &mut BTreeMap<String, Vec<Package>>) {
        if let Some(p) = p {
            out.entry(p.name.clone()).or_default().push(p);
        }
    }
    let mut out = BTreeMap::new();
    let mut current: Option<Package> = None;
    let mut in_deps = false;
    for line in lock.lines().map(str::trim) {
        if line == "[[package]]" {
            finish(current.take(), &mut out);
            current = Some(Package::default());
            in_deps = false;
            continue;
        }
        let Some(p) = current.as_mut() else { continue };
        if in_deps {
            if line.starts_with(']') {
                in_deps = false;
            } else if let Some(dep) = quoted(line) {
                p.dependencies
                    .push(dep.split(' ').next().unwrap_or(dep).to_owned());
            }
            continue;
        }
        if let Some((key, value)) = line.split_once(" = ") {
            match key {
                "name" => p.name = quoted(value).unwrap_or_default().to_owned(),
                "version" => p.version = quoted(value).unwrap_or_default().to_owned(),
                "source" => p.source = quoted(value).map(str::to_owned),
                "checksum" => p.checksum = quoted(value).map(str::to_owned),
                "dependencies" => {
                    in_deps = !value.contains(']');
                    if !in_deps {
                        // `dependencies = ["a", "b"]` on one line.
                        for dep in value.trim_matches(['[', ']']).split(',').filter_map(quoted) {
                            p.dependencies
                                .push(dep.split(' ').next().unwrap_or(dep).to_owned());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    finish(current, &mut out);
    out
}

/// The text between the first pair of double quotes.
fn quoted(s: &str) -> Option<&str> {
    let s = s.trim().trim_end_matches(',');
    s.strip_prefix('"')?.split('"').next()
}

/// The names under `[dependencies]` and `[target.*.dependencies]` of a
/// manifest (not dev or build dependencies), with `package = "…"` renames
/// resolved.
pub fn normal_dependencies(manifest: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut normal = false;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            let section = line.trim_matches(['[', ']']);
            normal = section == "dependencies"
                || (section.starts_with("target.") && section.ends_with(".dependencies"));
            continue;
        }
        if !normal || line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let name = key.split('.').next().unwrap_or(key).trim_matches('"');
        let renamed = value
            .split("package")
            .nth(1)
            .and_then(|rest| rest.trim_start().strip_prefix('='))
            .and_then(quoted);
        // Lines that continue a table (`"Win32_Foundation",`) have no `=`
        // and were skipped above.
        names.push(renamed.unwrap_or(name).to_owned());
    }
    names
}

/// `roots` and every package they depend on in `packages`, by name, sorted.
pub fn closure(packages: &BTreeMap<String, Vec<Package>>, roots: &[String]) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut work: Vec<String> = roots.to_vec();
    while let Some(name) = work.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        for p in packages.get(&name).into_iter().flatten() {
            work.extend(p.dependencies.iter().cloned());
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCK: &str = r#"
[[package]]
name = "thiserror"
version = "2.0.21"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aaaa"
dependencies = [
 "thiserror-impl",
]

[[package]]
name = "thiserror-impl"
version = "2.0.21"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bbbb"

[[package]]
name = "tempfile"
version = "3.27.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "cccc"

[[package]]
name = "victory-gpu"
version = "0.1.0"
dependencies = [
 "victory-shader",
 "windows 0.62.2",
]

[[package]]
name = "victory-shader"
version = "0.1.0"
dependencies = [
 "blake3",
 "tempfile",
 "thiserror",
]

[[package]]
name = "windows"
version = "0.62.2"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "dddd"
"#;

    const MANIFEST: &str = r#"[package]
name = "victory-shader"

[dependencies]
thiserror.workspace = true

[features]
host = ["dep:windows"]

[dev-dependencies]
tempfile.workspace = true

[build-dependencies]
blake3.workspace = true
"#;

    /// A workspace with the translator and the GPU crate in a folder of
    /// its own, and the fingerprint its inputs give.
    struct Fake(PathBuf);

    impl Fake {
        fn new(name: &str) -> Fake {
            let root = std::env::temp_dir()
                .join(format!("victory-fingerprint-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let fake = Fake(root);
            fake.write("Cargo.lock", LOCK);
            fake.write("crates/victory-shader/Cargo.toml", MANIFEST);
            fake.write("crates/victory-shader/src/lib.rs", "pub mod emit;\n");
            fake.write("crates/victory-shader/src/emit/lower.rs", "fn lower() {}\n");
            fake.write(
                "crates/victory-gpu/Cargo.toml",
                "[package]\nname = \"victory-gpu\"\n",
            );
            fake.write("crates/victory-gpu/src/lib.rs", "fn draw() {}\n");
            fake
        }
        fn write(&self, rel: &str, text: &str) {
            let path = self.0.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        fn edit(&self, rel: &str, from: &str, to: &str) {
            let text = std::fs::read_to_string(self.0.join(rel)).unwrap();
            assert!(text.contains(from), "{rel} has no {from:?}");
            self.write(rel, &text.replacen(from, to, 1));
        }
        fn fingerprint(&self) -> String {
            let lock = std::fs::read_to_string(self.0.join("Cargo.lock")).unwrap();
            let parts = inputs(&self.0.join("crates/victory-shader"), &self.0, &lock).unwrap();
            fingerprint(&parts, &[("target", "x86_64-pc-windows-msvc".into())])
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_gpu_change_keeps_the_fingerprint_and_a_translator_change_does_not() {
        let fake = Fake::new("change");
        let first = fake.fingerprint();
        assert_eq!(first.len(), 64);

        // Two builds that differ only in the GPU crate share it.
        fake.edit(
            "crates/victory-gpu/src/lib.rs",
            "fn draw() {}",
            "fn draw() { faster() }",
        );
        fake.write("crates/victory-gpu/src/memory.rs", "fn copy() {}\n");
        assert_eq!(fake.fingerprint(), first, "a GPU-crate change");
        // So do lock changes outside the translator's dependencies, and of
        // its dev and build dependencies.
        fake.edit("Cargo.lock", "checksum = \"dddd\"", "checksum = \"eeee\"");
        fake.edit("Cargo.lock", "version = \"3.27.0\"", "version = \"3.28.0\"");
        assert_eq!(
            fake.fingerprint(),
            first,
            "a lock change outside the translator's dependencies"
        );
        // And another checkout's line endings.
        fake.write(
            "crates/victory-shader/src/emit/lower.rs",
            "fn lower() {}\r\n",
        );
        assert_eq!(fake.fingerprint(), first, "CRLF line endings");

        // A change to the translator's code does not.
        fake.edit(
            "crates/victory-shader/src/emit/lower.rs",
            "fn lower() {}",
            "fn lower() { wider() }",
        );
        let changed = fake.fingerprint();
        assert_ne!(changed, first, "a victory-shader change");
        // Nor does a new file, its manifest, or a dependency's version
        // (also one it reaches through another).
        fake.write("crates/victory-shader/src/emit/new.rs", "\n");
        let added = fake.fingerprint();
        assert_ne!(added, changed, "a new victory-shader file");
        fake.edit(
            "crates/victory-shader/Cargo.toml",
            "[features]",
            "[features]\nmore = []",
        );
        let manifest = fake.fingerprint();
        assert_ne!(manifest, added, "the manifest");
        fake.edit("Cargo.lock", "checksum = \"bbbb\"", "checksum = \"ffff\"");
        assert_ne!(fake.fingerprint(), manifest, "a transitive dependency");
    }

    #[test]
    fn the_real_inputs_are_the_translator_alone() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace = dir.parent().unwrap().parent().unwrap();
        let lock = std::fs::read_to_string(workspace.join("Cargo.lock")).unwrap();
        let parts = inputs(dir, workspace, &lock).unwrap();
        let labels: Vec<&str> = parts.iter().map(|(l, _)| l.as_str()).collect();
        assert!(labels.contains(&"file src/lib.rs"));
        assert!(labels.contains(&"file src/emit/lower.rs"));
        assert!(labels.contains(&"file build/fingerprint.rs"));
        assert!(labels.iter().any(|l| l.starts_with("package zlib-rs ")));
        for l in &labels {
            assert!(
                (l.starts_with("file ") && !l.contains("victory-gpu")) || l.starts_with("package "),
                "unexpected input {l}"
            );
            // Dev and build dependencies stay out. (blake3 is a real dependency since
            // T3.4 P4, `emit/overrides.rs`: overrides are keyed by the title hash.)
            assert!(!l.starts_with("package tempfile "), "{l}");
        }
        assert_eq!(crate::TRANSLATOR_FINGERPRINT.len(), 64);
    }

    #[test]
    fn manifests_and_locks_parse() {
        assert_eq!(normal_dependencies(MANIFEST), ["thiserror"]);
        let real = "[dependencies]\nthiserror.workspace = true\nminiz_oxide.workspace = true\n\n\
            [target.'cfg(windows)'.dependencies]\nwindows-sys = { workspace = true, features = [\"A\"] }\n\
            windows = { workspace = true, optional = true, features = [\n    \"Win32_Foundation\",\n] }\n\
            renamed = { package = \"real-name\", version = \"1\" }\n";
        assert_eq!(
            normal_dependencies(real),
            [
                "thiserror",
                "miniz_oxide",
                "windows-sys",
                "windows",
                "real-name"
            ]
        );
        let packages = parse_lock(LOCK);
        assert_eq!(
            packages["victory-gpu"][0].dependencies,
            ["victory-shader", "windows"]
        );
        let all = closure(&packages, &["thiserror".into()]);
        assert_eq!(
            all.into_iter().collect::<Vec<_>>(),
            ["thiserror", "thiserror-impl"]
        );
    }
}
