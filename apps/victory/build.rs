//! Link settings for victory.exe.

fn main() {
    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if windows && msvc {
        // No high-entropy ASLR (`VICTORY_VRAM_HOME`, step 2): with it, the
        // process's bottom-up allocations start at a random base near 2 TB,
        // and the driver's first GPU_UPLOAD mapping, searched bottom-up from
        // there inside step 2's squeeze (everything else reserved up to
        // 128 TB), cost ~12.6-16 s of kernel CPU in VidMm (WPR, 11-29). Off,
        // the search starts low: 29 ms offline, 56 ms in run 715, whose
        // world came at 71 s as without step 2. Our own bottom-up memory
        // starts near 1 GB instead; nothing of ours depends on high
        // addresses (audit in victory-notes inplace/STEP2.md).
        println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
