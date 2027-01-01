//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure, portable): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it); this step is Windows-only;
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`victory-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

/// A title thread after its script runs (the bench's clock and weather).
#[cfg(windows)]
pub mod after_scripts;
/// Beer RR raw RT reflections (`VICTORY_DLSS_RR_RAW`, default off).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod beer;
/// Minimal exact-prologue x86-64 entry hooks and detours (`mouselook`, `live_prompts`).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod callhook;
#[cfg(windows)]
mod console_insn;
#[cfg(windows)]
mod crash;
/// Title binary CPU/GPU hooks (SavageCore/EngineHook `a0f91fcef`, GPL-3.0-or-later).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod enginehook_cpu;
pub mod frame_rate;
pub mod heap_feed_hook;
/// Hybrid No-UMA Layer B1: pure-CPU allocations off xmem/write-watch/page pool
/// (SavageCore/EngineHook `a0f91fcef`, GPL-3.0-or-later).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod hybrid_cpu_heaps;
/// Hybrid No-UMA Layer B3: Class-A and TxdStore Class-B streamed chunks on
/// plain `VirtualAlloc` with post-upload 4 KiB `MEM_DECOMMIT`
/// (SavageCore/EngineHook `a0f91fcef`, GPL-3.0-or-later).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod hybrid_streamed_chunks;
/// Verified live RAGE9 graphics settings access (1.0.2.1 BLAKE3-anchored).
pub mod live_settings;
/// The map data store's null-loader guard and its H1/H2 diagnostics.
#[cfg_attr(not(windows), allow(dead_code))]
pub mod mapdata_guard;
pub mod mips_tex_hooks;
/// The title's fixed-size memory that the output size decides.
#[cfg_attr(not(windows), allow(dead_code))]
pub mod output_memory;
/// Title binary CPU patches (PengVIn 0.3.1 / Bedrock `420813ba`, GPL-3.0-or-later).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod peng_cpu;
pub mod prepare;
pub mod resolution;
pub mod resolve;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod save_wait;
/// Wave D: the title's lock and job-queue pop spin politely (tequila 6995186).
#[cfg_attr(not(windows), allow(dead_code))]
pub mod spin_fixes;
#[cfg(all(windows, feature = "diagnostics"))]
mod stacks;
/// The title's statements of final memory (streamed chunks, the write-combined heap).
#[cfg(windows)]
pub mod streamed_wcheap_hooks;
#[cfg(windows)]
mod threads;
#[cfg(windows)]
mod thunks;
/// Hooks in the title's own calls, for speed.
#[cfg_attr(not(windows), allow(dead_code))]
pub mod title_hooks;
#[cfg(windows)]
mod tls;
#[cfg_attr(not(windows), allow(dead_code))]
pub mod ultrawide;
pub mod uprof_spins;
#[cfg(windows)]
mod windows;

#[cfg(all(windows, feature = "diagnostics"))]
pub use crash::save_on_crash;
#[cfg(windows)]
pub use crash::{
    locate, log_crash, log_crashes_to, note_title_output, report_crashes, report_unhandled,
};
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
#[cfg(all(windows, feature = "diagnostics"))]
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
#[cfg(windows)]
pub use threads::disable_thread_calls;
#[cfg(windows)]
pub use thunks::{UnimplementedPolicy, unimplemented_call_count};
#[cfg(windows)]
pub use tls::title_tls_index;
#[cfg(windows)]
pub use windows::{
    BindReport, LoadedImage, MissingImport, WithTitleDlls, load, load_title_dll, load_title_dlls,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
