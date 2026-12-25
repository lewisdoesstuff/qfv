//! Whether a profile (`.profdata`) is one of the build it is used for.
//!
//! LLVM finds a function's counts by its mangled name, and that name holds a
//! hash of its crate. Cargo makes the hash from the crate's version, features,
//! dependencies, build profile and `--target`. When any of them changes, the
//! compiler finds no counts for the crate and says nothing (we pass
//! `-no-pgo-warn-mismatch`): the build is good, and as slow as without a
//! profile. So the names in the profile are compared with those in the PDB.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail};

/// The app's own crate carries the release's version, so its hash changes with
/// each release. The code that takes the time is in the libraries.
const APP: &str = "victory";

/// Our crates by name, each with the hashes it was seen with.
type Crates = BTreeMap<String, BTreeSet<String>>;

pub fn check(profile: &Path, pdb: &Path) -> Result<()> {
    let read = |path: &Path| -> Result<Crates> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let found = crates(&bytes);
        if found.is_empty() {
            bail!("{} names no function of ours", path.display());
        }
        Ok(found)
    };
    let verdict = compare(&read(profile)?, &read(pdb)?);
    for name in &verdict.new {
        println!("pgo-check: {name} is not in the profile (a crate newer than the capture?)");
    }
    if !verdict.stale.is_empty() || verdict.matched.is_empty() {
        bail!(
            "the profile is of another build: {} would be compiled without it. Capture a new one \
             from this tree, or build with the same crate versions, dependencies and --target",
            verdict.stale.join(", ")
        );
    }
    println!(
        "pgo-check: the profile fits {} crates",
        verdict.matched.len()
    );
    Ok(())
}

#[derive(Debug, Default, PartialEq)]
struct Verdict {
    matched: Vec<String>,
    /// In both, under different hashes.
    stale: Vec<String>,
    /// Only in the build.
    new: Vec<String>,
}

fn compare(profile: &Crates, build: &Crates) -> Verdict {
    let mut verdict = Verdict::default();
    for (name, hashes) in build.iter().filter(|(name, _)| *name != APP) {
        let list = match profile.get(name) {
            None => &mut verdict.new,
            Some(known) if hashes.is_disjoint(known) => &mut verdict.stale,
            Some(_) => &mut verdict.matched,
        };
        list.push(name.clone());
    }
    verdict
}

/// Every `Cs<hash>_<length><name>` (a crate in Rust's v0 mangling) whose name
/// is one of ours.
fn crates(bytes: &[u8]) -> Crates {
    let mut found = Crates::new();
    let mut at = 0;
    while let Some(next) = bytes[at..].windows(2).position(|pair| pair == b"Cs") {
        at += next + 2;
        if let Some((hash, name)) = crate_at(&bytes[at..])
            && !found.get(name).is_some_and(|hashes| hashes.contains(hash))
        {
            found
                .entry(name.to_owned())
                .or_default()
                .insert(hash.to_owned());
        }
    }
    found
}

fn crate_at(rest: &[u8]) -> Option<(&str, &str)> {
    // 64 bits in base 62 are at most 11 digits.
    let end = rest.iter().take(12).position(|&byte| byte == b'_')?;
    let hash = &rest[..end];
    let rest = &rest[end + 1..];
    let digits = rest.iter().take_while(|byte| byte.is_ascii_digit()).count();
    let length: usize = std::str::from_utf8(rest.get(..digits.min(3))?)
        .ok()?
        .parse()
        .ok()?;
    let name = rest.get(digits..digits.checked_add(length)?)?;
    let ours = name.starts_with(b"victory")
        && name
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
    if hash.is_empty() || !hash.iter().all(u8::is_ascii_alphanumeric) || !ours {
        return None;
    }
    Some((
        std::str::from_utf8(hash).ok()?,
        std::str::from_utf8(name).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(text: &str) -> Crates {
        crates(text.as_bytes())
    }

    #[test]
    fn crates_are_read_from_mangled_names() {
        let found = of(
            "\0_RNvMs_NtCs57kFI2rxCEW_10victory_vk4listNtB4_4List4draw\u{1}gh\
             _RINvNtCsaaaaaaaaaaa_4core3ptr13drop_in_placeECsi7jWz0rBvQs_11victory_gpu\0\
             Cs_10victory_vk Csx_99victory_vk Cs57kFI2rxCEW_10victory_vk",
        );
        let list: Vec<_> = found
            .iter()
            .map(|(name, hashes)| (name.as_str(), hashes.len()))
            .collect();
        assert_eq!(list, [("victory_gpu", 1), ("victory_vk", 1)]);
        assert!(found["victory_vk"].contains("57kFI2rxCEW"));
    }

    #[test]
    fn a_crate_under_another_hash_is_stale() {
        let build = of("CsA1_10victory_vk CsB1_11victory_gpu CsC1_11victory_new CsD1_7victory");
        let same = of("CsA1_10victory_vk CsB1_11victory_gpu CsD2_7victory");
        let verdict = compare(&same, &build);
        assert_eq!(verdict.matched, ["victory_gpu", "victory_vk"]);
        assert_eq!(verdict.new, ["victory_new"]);
        assert!(verdict.stale.is_empty(), "the app's own crate may differ");

        let bumped = of("CsA2_10victory_vk CsB1_11victory_gpu");
        assert_eq!(compare(&bumped, &build).stale, ["victory_vk"]);
    }

    /// The libraries keep one version, or each release would lose the profile
    /// taken before it.
    #[test]
    fn library_crates_do_not_take_the_releases_version() {
        let root = crate::workspace_root().join("crates");
        for entry in std::fs::read_dir(root).unwrap() {
            let manifest = entry.unwrap().path().join("Cargo.toml");
            let text = std::fs::read_to_string(&manifest).unwrap();
            assert!(
                text.lines().any(|line| line == "version = \"0.0.0\""),
                "{}: a crate's version is part of its functions' names, so it stays 0.0.0 \
                 (see xtask/src/pgo.rs)",
                manifest.display()
            );
        }
    }
}
