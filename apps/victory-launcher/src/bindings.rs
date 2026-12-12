//! The mouse and keyboard bindings file: `%LOCALAPPDATA%\victory\bindings.ini`.
//!
//! The engine reads the first `bindings.ini` it finds (that file, then one
//! beside `victory.exe`, then the working folder), so the launcher keeps the
//! user's copy in the per-user folder, where an update of the game's folder
//! never overwrites it. The shipped file is the starting point.

use std::path::{Path, PathBuf};

/// The file's name.
pub const FILE: &str = "bindings.ini";

/// The shipped profile (the repository's `bindings.ini`), for when no copy
/// is beside the exe.
pub const TEMPLATE: &str = include_str!("../../../bindings.ini");

/// Where the user's copy lives, under a `%LOCALAPPDATA%`.
pub fn local_path_in(local_app_data: &Path) -> PathBuf {
    local_app_data.join("victory").join(FILE)
}

/// The user's copy on this PC.
pub fn local_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|d| local_path_in(Path::new(&d)))
}

/// What [`prepare`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Prepared {
    /// The user's copy was already there.
    Existing,
    /// Copied from the shipped file here.
    Copied(PathBuf),
    /// Written from the built-in template.
    Template,
}

/// Makes sure `local` exists: kept as it is if it does, else copied from the
/// first of `shipped` that is a file, else written from [`TEMPLATE`].
pub fn prepare(local: &Path, shipped: &[PathBuf]) -> std::io::Result<Prepared> {
    if local.is_file() {
        return Ok(Prepared::Existing);
    }
    if let Some(dir) = local.parent() {
        std::fs::create_dir_all(dir)?;
    }
    for from in shipped {
        if from != local && from.is_file() && std::fs::copy(from, local).is_ok() {
            return Ok(Prepared::Copied(from.clone()));
        }
    }
    std::fs::write(local, TEMPLATE)?;
    Ok(Prepared::Template)
}

/// The shipped file's usual places: beside `victory.exe`, beside the
/// launcher.
pub fn shipped_candidates(dirs: &[&Path]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for d in dirs {
        let p = d.join(FILE);
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_is_the_shipped_profile() {
        assert!(TEMPLATE.contains("Sensitivity"));
        assert!(TEMPLATE.contains("Y = F"), "F gets in a vehicle");
    }

    #[test]
    fn an_existing_copy_is_never_touched() {
        let t = tempfile::tempdir().unwrap();
        let local = t.path().join("victory").join(FILE);
        std::fs::create_dir_all(local.parent().unwrap()).unwrap();
        std::fs::write(&local, "mine").unwrap();
        let shipped = t.path().join("exe").join(FILE);
        std::fs::create_dir_all(shipped.parent().unwrap()).unwrap();
        std::fs::write(&shipped, "shipped").unwrap();
        assert_eq!(prepare(&local, &[shipped]).unwrap(), Prepared::Existing);
        assert_eq!(std::fs::read_to_string(&local).unwrap(), "mine");
    }

    #[test]
    fn the_shipped_file_beside_the_exe_is_copied_else_the_template() {
        let t = tempfile::tempdir().unwrap();
        let local = local_path_in(t.path());
        let shipped = t.path().join("exe").join(FILE);
        std::fs::create_dir_all(shipped.parent().unwrap()).unwrap();
        std::fs::write(&shipped, "Sensitivity = 0.2\n").unwrap();
        let missing = t.path().join("none").join(FILE);
        assert_eq!(
            prepare(&local, &[missing.clone(), shipped.clone()]).unwrap(),
            Prepared::Copied(shipped)
        );
        assert_eq!(
            std::fs::read_to_string(&local).unwrap(),
            "Sensitivity = 0.2\n"
        );

        let t = tempfile::tempdir().unwrap();
        let local = local_path_in(t.path());
        assert_eq!(prepare(&local, &[missing]).unwrap(), Prepared::Template);
        assert_eq!(std::fs::read_to_string(&local).unwrap(), TEMPLATE);
    }

    #[test]
    fn candidates_are_the_given_folders_once() {
        let c = shipped_candidates(&[Path::new("a"), Path::new("b"), Path::new("a")]);
        assert_eq!(c, [Path::new("a").join(FILE), Path::new("b").join(FILE)]);
    }
}
