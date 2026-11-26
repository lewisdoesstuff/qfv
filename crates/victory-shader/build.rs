//! Makes the translator's fingerprint (`build/fingerprint.rs`) and hands it
//! to the crate as `VICTORY_TRANSLATOR_FINGERPRINT`.

#[path = "build/fingerprint.rs"]
#[allow(dead_code)]
mod fingerprint;

use std::path::{Path, PathBuf};

fn main() {
    let dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let workspace = dir
        .ancestors()
        .find(|d| d.join("Cargo.lock").is_file())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let lock_path = workspace.join("Cargo.lock");
    let lock = std::fs::read_to_string(&lock_path).unwrap_or_default();
    let parts =
        fingerprint::inputs(&dir, &workspace, &lock).expect("the translator's sources read");

    // The compiler and the target decide the code too.
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let version = std::process::Command::new(&rustc)
        .arg("-vV")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    // Not the machine it runs on (`host:`): the same compiler for the same
    // target makes the same code on Windows and in a cross build from Linux
    // (tools/rbuild.sh), whose exes then share one shader cache.
    let version = version
        .lines()
        .filter(|l| !l.starts_with("host:"))
        .collect::<Vec<_>>()
        .join("\n");
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix("CARGO_FEATURE_").map(str::to_owned))
        .filter(|f| !fingerprint::NEUTRAL_FEATURES.contains(&f.as_str()))
        .collect();
    features.sort();
    let extra = [
        ("rustc", version),
        ("target", var("TARGET")),
        ("target features", var("CARGO_CFG_TARGET_FEATURE")),
        ("features", features.join(",")),
    ];
    let print = fingerprint::fingerprint(&parts, &extra);
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_FINGERPRINT={print}");

    for watched in ["src", "build", "build.rs", "Cargo.toml"] {
        println!("cargo:rerun-if-changed={}", dir.join(watched).display());
    }
    println!("cargo:rerun-if-changed={}", lock_path.display());
    // A workspace crate the translator depends on (none today) is watched too.
    for (label, _) in &parts {
        if let Some(rest) = label.strip_prefix("file ")
            && let Some((krate, _)) = rest.split_once('/')
            && !["src", "build"].contains(&krate)
        {
            println!(
                "cargo:rerun-if-changed={}",
                workspace.join("crates").join(krate).display()
            );
        }
    }
}
