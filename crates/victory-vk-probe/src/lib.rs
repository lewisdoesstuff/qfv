//! M0 go/no-go probes for a Vulkan backend on this PC's card
//! (redesign/major-redesign-plan-2026-12-02.md §5 Stage 0 and §8; results in
//! victory-notes/vk/M0-2026-12-02.md). No game, no title data in the repo:
//! V0.2 reads SPIR-V that was made from the local shader cache (by dxil-spirv then,
//! by the direct emitter now)
//! (`VK_PROBE_SPV_DIR`), outside the repository.
//!
//! Every probe is a `gpu_` test and opens the card, so it runs only through
//! `gpu-test.sh` (which sets `VICTORY_GPU_LOCK=1`):
//! `gpu-test.sh vk-lead -- timeout 300 env VK_PROBE_VVL=1 VK_ADD_LAYER_PATH=<vvl dir> <exe> gpu_v01 --nocapture --test-threads=1`
//! Results are lines `PROBE <key> = <value>` on stdout (and appended to
//! `VK_PROBE_OUT` if set).
//!
//! Switches: `VK_PROBE_VVL=1` (the Khronos validation layer; `VK_PROBE_VVL_SYNC=1`
//! adds synchronization validation, `VK_PROBE_VVL_GPUAV=1` GPU-assisted).

pub mod caps;
pub mod corpus;
pub mod ctx;
pub mod draws;
pub mod family;
pub mod record;
pub mod rt;
pub mod scaling;
pub mod sparse;
pub mod spv;

#[cfg(test)]
mod tests;

use std::io::Write;

/// Prints (and appends to `VK_PROBE_OUT`) one result line.
pub fn report(key: &str, value: impl std::fmt::Display) {
    let line = format!("PROBE {key} = {value}");
    println!("{line}");
    if let Ok(path) = std::env::var("VK_PROBE_OUT")
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Card tests refuse to run outside gpu-test.sh when `tools/runq` is present.
pub fn gate() {
    let ok = match std::env::var_os("VICTORY_GPU_LOCK") {
        Some(v) => v == "1",
        None => !std::path::Path::new(r"D:\src\victory-notes\tools\runq").exists(),
    };
    assert!(
        ok,
        "a gpu_ probe opens the card: run it through gpu-test.sh (VICTORY_GPU_LOCK=1)"
    );
}

/// Reports and clears validation messages; true if there were no errors.
pub fn validation(tag: &str) -> bool {
    let (errors, warnings, first) = ctx::take_messages();
    report(
        &format!("{tag}.vvl"),
        format!("{errors} errors, {warnings} warnings"),
    );
    for m in first.iter().take(12) {
        report(&format!("{tag}.vvl.msg"), m.replace('\n', " "));
    }
    errors == 0
}
