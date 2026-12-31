//! D3D12.X on Vulkan.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call. The title's GPU addresses are CPU
//! addresses (console memory is unified).
//!
//! The crate has two sides. The **title's side** is the interface it was built
//! against: objects with its layouts and method tables, its structures, and no
//! Vulkan. The **Vulkan side** is what those objects hand their calls to; it
//! builds on `victory-vk` (the device, recorder and submitter) and
//! `victory-mem` (which title pages the card has). A title object holds its
//! Vulkan side from the moment it is made, so a call never looks for it.
//!
//! | The title's side | hands to | which does |
//! |---|---|---|
//! | [`device`], [`dxgi`], [`object`], [`console`] | | make the objects, their tables and what they share |
//! | [`queue`], [`fence`] | `vkq` | submissions, coalesced and put behind one submit thread; signals and waits |
//! | [`list`], [`query`], [`signature`] | `vklist` | one recording a list: state, draws, copies, barriers, values; the flip |
//! | [`descriptor`], [`root`] | `vkdesc` | the title's records mirrored into the card's descriptor heaps |
//! | [`pipeline`], [`shader_cache`] | `vkpipe` | translations to SPIR-V, pipelines made on a pool |
//! | [`resource`], `texback` | `vk_tex`, `vk_texback` | textures made of title memory, kept as it changes, read back |
//! | [`bvh_mem`] | [`vkrt`] | the title's ray-tracing structures built on the card |
//!
//! Title memory, below all of them: `vk_arenas` homes what the title reserves
//! on the card, `vk_heap` is the heap the title allocates from, `vk_alias_own`
//! says which of the textures sharing memory owns it, `vk_mempath` serves
//! shaders that read it by address, and `watch` is where the runtime tells of
//! its own changes to it.
//!
//! Around them: [`frame`] paces frames, `frame_line`, [`framelog`] and `stats`
//! say how they went, [`trace`] and `capture` record a run, and `ab` and
//! `switches` read the `VICTORY_*` switches.

/// (`ab`) An on/off switch read at its decision point. Off unless its variable is
/// set and not `0` (`toggled!("VICTORY_X")`), or on unless it is `0`
/// (`toggled!("VICTORY_X", on)`). Read once, except in diagnostics builds when
/// `VICTORY_AB` names it: then it follows the current A/B phase (an atomic
/// load per call).
#[macro_export]
#[doc(hidden)]
macro_rules! toggled {
    ($name:literal) => {
        $crate::toggled!(@ $name, false)
    };
    ($name:literal, on) => {
        $crate::toggled!(@ $name, true)
    };
    (@ $name:literal, $default:expr) => {{
        fn from_env() -> bool {
            match std::env::var_os($name) {
                None => $default,
                Some(v) => v != "0",
            }
        }
        #[cfg(windows)]
        {
            static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
            match BIT.get_or_init(|| match $crate::ab::bit($name) {
                Some(bit) => Err(bit),
                None => Ok(from_env()),
            }) {
                Ok(on) => *on,
                Err(bit) => $crate::ab::on(*bit),
            }
        }
        #[cfg(not(windows))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(from_env)
        }
    }};
}

#[cfg(windows)]
mod ab;
#[cfg(windows)]
mod backend;
/// S6 (WP-M7): victory-hle receives the vk memory engine through this
/// (with or without the `vk` feature; never called without the vk backend).
pub use backend::{EngineHook, disable_vk_for_tests, on_vk_engine};
#[cfg(windows)]
pub use window::on_window_close;
// The in-game benchmark (`VICTORY_BENCH`); gameinput reads its route pad.
pub mod bench;
mod gate;
// Wave B: native HDR10 output (`VICTORY_HDR`); victory-hle's
// `XDisplayTryEnableHdrMode` asks it.
pub mod hdr;
// Input-to-present latency telemetry (`VICTORY_INPUT_LATENCY_LOG=1`).
pub mod input_latency;
// Native pause-drawer-styled in-game settings menu (`F1` to open/close).
#[cfg(windows)]
pub mod menu;
// Alt+Enter borderless toggle and `VICTORY_FIT_MONITOR`.
pub mod window_mode;

/// xmem's census of the title's page mappings (`VICTORY_POOL_CENSUS=1`,
/// diagnostics builds; off in others): whether it is on.
pub fn pool_census_on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    return reservations::census_on();
    #[cfg(not(all(windows, feature = "diagnostics")))]
    false
}

/// The census's class of the title's reservation at `at`
/// (`reservations::class_of`).
pub fn pool_census_class(at: usize) -> usize {
    #[cfg(all(windows, feature = "diagnostics"))]
    return reservations::class_of(at);
    #[cfg(not(all(windows, feature = "diagnostics")))]
    {
        let _ = at;
        3
    }
}

/// `VICTORY_QUIET_SYSCALLS` (reaudit 12-01, an A/B bit): fewer system calls
/// that ask what rarely changes, the device's removal
/// (`descriptor::host::device_removed`) and the keyboard (victory-hle's
/// gameinput polls only the keys it maps). Off: run 990 read it +0.8 ms
/// wall (within noise, no mechanism found).
#[cfg(windows)]
pub fn quiet_syscalls() -> bool {
    toggled!("VICTORY_QUIET_SYSCALLS")
}

/// `VICTORY_XMA_TABLES` (reaudit 12-01; on by default since run 1010:
/// decode 37.5 -> 31.0 us a frame, our other threads -4.4 +-1.4 thread-ms;
/// `=0` off): victory-hle's XMA decoder takes its transform twiddles and
/// dequantizer steps from tables (`victory_formats::xma::Decoder::set_tables`;
/// the same output, bit for bit).
#[cfg(windows)]
pub fn xma_tables() -> bool {
    toggled!("VICTORY_XMA_TABLES", on)
}

/// Wave 18B (`VICTORY_VK_W18B_OPT`, on; `=0`: f09d38d7d's behaviour; flips
/// by bench lap with `VICTORY_BENCH_AB=VICTORY_VK_W18B_OPT`): the ECL
/// coalescer flushes parked lists when the card has run dry
/// (`vkq::coalesce`), and victory-hle's DirectStorage workers decode at most
/// `VICTORY_DSTORAGE_ACTIVE_MAX` requests at once.
pub fn w18b_opt() -> bool {
    toggled!("VICTORY_VK_W18B_OPT", on)
}

/// `VICTORY_DSTORAGE_LATE` (on; `=0`: off; flips by bench lap): victory-hle
/// has DirectStorage workers above the others for reads that have waited too
/// long (`modules::dstorage::late`; their level: `VICTORY_DSTORAGE_LATE_PRIO`).
pub fn dstorage_late() -> bool {
    toggled!("VICTORY_DSTORAGE_LATE", on)
}

/// Wave 20B (`VICTORY_W20B_BGCPU_OPT`, on; `=0`: 55c2d2507's behaviour;
/// flips by bench lap with `VICTORY_BENCH_AB=VICTORY_W20B_BGCPU_OPT`):
/// victory-hle's background CPU cuts. Decoded Opus (XApu) and XMA frames
/// are kept by their stream's chain and handed out again, bit for bit
/// (`modules::audio::chain`), and DirectStorage keeps its large inflate
/// staging buffers instead of a zeroed allocation per request.
pub fn w20b_bgcpu_opt() -> bool {
    toggled!("VICTORY_W20B_BGCPU_OPT", on)
}

/// Wave 27B (`VICTORY_VK_W27B_DS_OPT`, on; `=0`: c516f87a4's behaviour;
/// flips by bench lap with `VICTORY_BENCH_AB=VICTORY_VK_W27B_DS_OPT`):
/// DirectStorage's buffers over 1 MiB (sources, zlib intermediates, raw
/// reads read beside) come from a shared pool instead of a zeroed
/// allocation per request. The kept-mips trim of the same wave reads the
/// variable once at start (`vk_tex::mips`), not by lap.
pub fn w27b_ds_opt() -> bool {
    toggled!("VICTORY_VK_W27B_DS_OPT", on)
}

/// Whether `switch` is one of those `VICTORY_AB` or `VICTORY_BENCH_AB` flips,
/// and if so whether it is on now (for crates that poll it instead of
/// `toggled!`; as there, in release builds too).
pub fn ab_switched(switch: &str) -> Option<bool> {
    #[cfg(windows)]
    {
        ab::pick(switch)
    }
    #[cfg(not(windows))]
    {
        let _ = switch;
        None
    }
}
#[cfg(all(windows, feature = "diagnostics"))]
mod aftermath_hash;
#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod budget;
#[cfg(windows)]
mod bytes;
#[cfg(windows)]
mod capture;
#[cfg(windows)]
pub use capture::photo_ask as save_next_frame;
#[cfg(not(windows))]
pub fn save_next_frame(_path: std::path::PathBuf) {}
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// Wave 29: CPU topology and thread placement (`VICTORY_VK_W29_CORES`).
#[cfg(windows)]
mod cores;
#[cfg(windows)]
mod cpu_groups;
/// Wave D: the NVIDIA driver's mapped shader caches out of the working set
/// (tequila 1faec8b).
#[cfg(windows)]
mod driver_cache;
#[cfg(feature = "mimalloc")]
mod heap;
// The graphics-heap feed (`VICTORY_VK_HEAP_FEED`, `VICTORY_VK_HEAP_CHECK`).
pub mod heap_feed;
mod hot_count;
#[cfg(windows)]
mod placement;
// That window made at process start, with a status screen until the first
// flip (`victory run`'s cold start).
#[cfg(windows)]
pub mod splash;
#[cfg(all(windows, test))]
mod test_card;
#[cfg(all(windows, test))]
mod test_child;
#[cfg(windows)]
mod vram_home;
/// The window the presents go to.
#[cfg(windows)]
mod window;
// Kernel writes into title memory under vk: the engine hears of them (WP-M20e).
#[cfg(windows)]
mod kernel_writes;
// The arena glue of the Vulkan backend (WP-M10, vk-mem).
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_arenas;
// Title memory the card can name, allocated below 2^40 under vk (WP-M18,
// vk-mem).
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_heap;
// The host-memory line of the vk memory side, once a minute (WP-M21,
// vk-mem).
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_hostmem;
/// The vk host-memory and texture-source lines, once, at a clean process end
/// (`lifecycle::end`, WP-M21): a short run shows its last numbers. Nothing
/// without the vk feature or the vk backend.
#[cfg(windows)]
pub fn log_vk_memory_at_exit() {
    vk_hostmem::log_at_exit();
    vk_mempath::log_line("exit");
}

/// The title crashed (the unhandled-exception filter): the vk memory path's
/// counters and the engine's copy-backs, once (mp3b, run 1160). Nothing
/// without the vk feature or the vk backend.
#[cfg(windows)]
pub fn log_vk_at_crash() {
    vk_mempath::log_at_crash();
    #[cfg(windows)]
    vklist::flip::log_validation();
}
// Textures of the Vulkan backend: conversion, table, retire, release hook
// (P2b, vk-mem).
#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_tex;

// DLSS Super Resolution through NVIDIA Streamline (`VICTORY_DLSS=1`, vk).
#[cfg(windows)]
pub mod streamline;

/// Streamed textures' engine hooks (`VICTORY_VK_MIPS_HOOKS`, default on for
/// the build `b99f876b74d4a77f…` under vk): the sites apps/victory has
/// victory-loader patch, and DirectStorage's notice of a request's end.
/// Ported from larpcity/larp (GPL-3.0); the layer is `vk_tex::mips`.
pub mod mips_hooks {
    /// A function replaced whole: its image offset, the bytes its entry
    /// must hold, the replacement.
    pub struct Replace {
        pub name: &'static str,
        pub rva: usize,
        pub entry: &'static [u8],
        pub hook: usize,
    }

    /// A direct call retargeted: its image offset, five bytes, the hook.
    pub struct Call {
        pub name: &'static str,
        pub rva: usize,
        pub bytes: [u8; 5],
        pub hook: usize,
    }

    /// Registers the Hybrid B3 callback invoked after a `mips::loaded`
    /// texture finishes uploading all expected subresources.
    pub fn set_on_loaded_uploaded(cb: fn(u64, u64) -> bool) {
        #[cfg(windows)]
        crate::vk_tex::mips::set_on_loaded_uploaded(cb);
        #[cfg(not(windows))]
        let _ = cb;
    }

    /// Whether the hooks are wanted for the image of this hash (under vk,
    /// the table's build, the switches not `0`).
    pub fn wanted(blake3_hex: &str) -> bool {
        #[cfg(windows)]
        {
            crate::vk_tex::mips::wanted(blake3_hex)
        }
        #[cfg(not(windows))]
        {
            let _ = blake3_hex;
            false
        }
    }

    /// The sites to patch for the build of this hash.
    pub fn sites(blake3_hex: &str) -> Option<(Vec<Replace>, Vec<Call>)> {
        #[cfg(windows)]
        {
            let (r, c) = crate::vk_tex::mips::front::sites(blake3_hex)?;
            Some((
                r.into_iter()
                    .map(|s| Replace {
                        name: s.name,
                        rva: s.rva,
                        entry: s.entry,
                        hook: s.hook,
                    })
                    .collect(),
                c.into_iter()
                    .map(|s| Call {
                        name: s.name,
                        rva: s.rva,
                        bytes: s.bytes,
                        hook: s.hook,
                    })
                    .collect(),
            ))
        }
        #[cfg(not(windows))]
        {
            let _ = blake3_hex;
            None
        }
    }

    /// Every site was patched in the image at `base` (before the title ran).
    /// `tls_index` is the slot of the thread's TLS array that holds the
    /// title's static block (`victory_loader::title_tls_index`).
    pub fn installed(blake3_hex: &str, base: usize, tls_index: u32) {
        #[cfg(windows)]
        crate::vk_tex::mips::front::installed(blake3_hex, base, tls_index);
        #[cfg(not(windows))]
        let _ = (blake3_hex, base, tls_index);
    }

    /// The install's outcome, said once.
    pub fn said(what: &str) {
        tracing::info!(outcome = what, "mips: engine hooks of streamed textures");
    }

    /// A DirectStorage request into `[at, at + len)` ended (`ok` or failed,
    /// or dropped unrun), before its status entry is written. Takes no lock
    /// while no region of the layer waits for bytes.
    #[inline]
    pub fn landed(at: usize, len: usize, ok: bool) {
        #[cfg(windows)]
        if crate::vk_tex::mips::regions_live() {
            crate::vk_tex::mips::landed(at, len, ok);
        }
        #[cfg(not(windows))]
        let _ = (at, len, ok);
    }
}
// Main 12-07: per-tile ownership of the vk alias pool and the takeover
// discard (`VICTORY_VK_ALIAS_TAKEOVER`).
#[cfg_attr(not(windows), allow(dead_code))]
mod vk_alias_own;
// Page-mapping call counters under vk (P2c, Q09's held-work trigger).
#[cfg_attr(not(test), allow(dead_code))]
mod vk_pages;
// DirectStorage's BCPack lane stage on the card (B2 Phase 2a); with or
// without the vk feature (nothing is taken without it).
mod vk_bcpack;
pub use vk_bcpack::{
    BcpackInFlight, BcpackSlot, BcpackStream, bcpack_census_note_write, bcpack_census_save,
    bcpack_gpu_direct, bcpack_gpu_early, bcpack_gpu_lane_input_bytes, bcpack_gpu_lanes,
    bcpack_gpu_lanes_slots, bcpack_gpu_raw_submit, bcpack_gpu_raw_vram, bcpack_gpu_submit,
    bcpack_gpu_takes, bcpack_produced, bcpack_produced_early, bcpack_produced_line,
    bcpack_set_title_writer,
};

/// xmem, for a placeholder reservation: the
/// inclusive address window to ask Windows for (`[2^34, 2^37)`, the
/// placeholder floor to the pool window's end: lowest raised, highest
/// capped); `None` on D3D12, or when the request lies outside it (a 32-bit
/// request stays where Windows puts it, below 4 GiB, inside the pool window
/// `[0, 2^37)` and homed there; one above 2^37 is reported and counted).
#[cfg(windows)]
pub fn vk_placeholder_window(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    if vk_arenas::active() {
        return vk_arenas::placeholder_window(lowest, highest);
    }
    let _ = (lowest, highest);
    None
}

/// xmem: Windows had no address for a placeholder (under vk: the pool
/// window is full; counted and logged).
#[cfg(windows)]
pub fn vk_placeholder_refused(len: usize) {
    if vk_arenas::active() {
        vk_arenas::placeholder_refused(len);
    }
    let _ = len;
}

/// Hybrid No-UMA Layer B3: registers a private `VirtualAlloc2` geometry slab
/// inside `[PLACEHOLDER_FLOOR, POOL_END)` with `vk_arenas` so every VB, IB,
/// meshlet, and BLAS inside it resolves through QFV's Vulkan sparse BDA pool.
#[cfg(windows)]
pub fn vk_register_hybrid_slab(at: usize, len: usize) {
    const PAGE_READWRITE: u32 = 0x04;
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
    vk_arenas::on_reserved(at, len, PAGE_READWRITE, MEM_RESERVE_PLACEHOLDER);
}

/// Latest GPU epoch submitted to Vulkan across all 3 queues (for Hybrid B3
/// post-upload `MEM_DECOMMIT` fencing). Returns `None` if the vk backend is
/// not ready.
#[cfg(windows)]
pub fn vk_submitted_epoch() -> Option<[u64; 3]> {
    if !vk_arenas::active() {
        return None;
    }
    Some(backend::vk()?.submit.handle().submitted().0)
}

/// Whether `epoch` has completed on the GPU across all 3 queues.
#[cfg(windows)]
pub fn vk_completed_reached(epoch: [u64; 3]) -> bool {
    if !vk_arenas::active() {
        return false;
    }
    backend::vk().is_some_and(|vk| vk.submit.handle().reached(victory_mem::GpuEpoch(epoch)))
}

/// Whether VRAM fill is high enough (`>= 92%` or `VramPressure::High`) to
/// pause new Hybrid B3 `finals` (`kind == 2`) host decommits that pin sparse
/// VRAM. Pure texture (`kind == 1`) decommits never pin sparse VRAM and are
/// unaffected.
#[cfg(windows)]
pub fn vk_vram_pressure_high() -> bool {
    if !vk_arenas::active() {
        return false;
    }
    victory_vk::mem::last_device_fill_permille().is_some_and(|pm| pm >= 920)
        || victory_vk::mem::vram_pressure() >= victory_vk::mem::VramPressure::High
}

/// Effective `DEVICE_LOCAL` VRAM capacity in MiB (after `VICTORY_VK_SIM_VRAM_MB`
/// ballast; `0` before Vulkan device initialization or when Vulkan is inactive).
#[cfg(windows)]
pub fn vk_effective_vram_mb() -> u64 {
    if !vk_arenas::active() {
        return 0;
    }
    victory_vk::mem::effective_vram_bytes() >> 20
}

/// xmem's `XMemAllocDefault` (the general path, not the 32-bit one) under vk
/// (WP-M18): `size` bytes aligned to `align` from the title heap, below 2^40
/// and homed for the card; `None` with no backend, or when the heap has no room
/// (then xmem allocates as before and says so: [`vk_heap_fell_back`]).
#[cfg(windows)]
pub fn vk_heap_alloc(size: usize, align: usize, attributes: u64) -> Option<usize> {
    if vk_arenas::active() {
        // Only graphics memory (or a caller that said what it is for) takes
        // the title heap; the title's CPU heap stays where it was.
        let vk_heap::Route::Region(purpose) = vk_heap::route(attributes, vk_heap::purpose_now())
        else {
            return None;
        };
        let b = vk_heap::alloc(size as u64, align as u64, purpose)?;
        vk_heap::note(
            vk_heap::Probe::XMemRegion,
            size as u64,
            b.at,
            attributes,
            true,
        );
        return Some(b.at as usize);
    }
    let _ = (size, align, attributes);
    None
}

/// xmem: `XMemAllocDefault` under vk got `at` from the Rust heap: the route
/// sent it there (the title's CPU heap) or the title heap refused it. Noted
/// for the probe, apart.
#[cfg(windows)]
pub fn vk_heap_fell_back(size: usize, at: usize, attributes: u64) {
    if vk_arenas::active() {
        let refused = matches!(
            vk_heap::route(attributes, vk_heap::purpose_now()),
            vk_heap::Route::Region(_)
        );
        vk_heap::note(
            if refused {
                vk_heap::Probe::XMemRefused
            } else {
                vk_heap::Probe::XMemRust
            },
            size as u64,
            at as u64,
            attributes,
            false,
        );
    }
    let _ = (size, at, attributes);
}

/// xmem's `XMemFreeDefault`: `true` if `at` was a block of the title heap
/// (freed here); `false`: free it as before.
#[cfg(windows)]
pub fn vk_heap_free(at: usize) -> bool {
    if vk_arenas::active() {
        return vk_heap::free(at as u64);
    }
    let _ = at;
    false
}
#[cfg(windows)]
pub mod writeback;
// The title's frame-latency limiter, replaced (VICTORY_TITLE_FRAMES; a
// measurement).
#[cfg(windows)]
pub mod limiter;
// The title's no-op flag stores, left out (VICTORY_SKIP_SAME_STORES).
#[cfg(windows)]
pub mod samestores;
#[cfg(windows)]
pub use vram_home::{
    class_c as vram_home_class_c, reserve as vram_home_reserve, ring_home_pretend,
    ring_inside as ring_home_inside, ring_on as ring_home_on, ring_place as ring_home_place,
    ring_place_bar as ring_home_place_bar, ring_place_cached as ring_home_place_cached,
};
/// Builds with the `mimalloc` feature and without diagnostics: the Rust side
/// allocates through mimalloc (per-thread caches) instead of the process
/// heap it shares with the title and the drivers, unless `VICTORY_ALLOC=system`.
/// Diagnostics builds count every block through `copystat`'s allocator, which
/// then makes the same choice.
#[cfg(all(feature = "mimalloc", not(all(windows, feature = "diagnostics"))))]
#[global_allocator]
static HEAP: heap::Chosen = heap::Chosen;
/// `VICTORY_ALLOC_PROFILE=N`: a sampled heap profile (reaudit 12-01).
#[cfg(all(windows, feature = "mimalloc", not(feature = "diagnostics")))]
mod alloc_profile;
pub mod descriptor;
// The title's ray-tracing structure memory followed: its frees evict the
// host structures in them (`VICTORY_VK_RT_FREE_HOOK`, Wave H16b; from
// ka1qux/clancy-larp, GPL-3.0).
#[cfg(windows)]
pub mod bvh_mem;
// The title's static descriptor free list kept out of its guarded heap
// (`VICTORY_OPT_DESC_FREELIST`, Track 2a, 12-15).
#[cfg(windows)]
pub mod desc_freelist;
// The title's two dynamic descriptor-table builders hooked: the ring
// overlap's written pages without `GetWriteWatch`
// (`VICTORY_VK_DESC_RING_HOOK_VERIFY`, `VICTORY_VK_DESC_RING_NO_WW`; Track
// 2a part B, 12-15).
#[cfg(windows)]
pub mod desc_ring_hook;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
// The title's fence busy-wait, replaced (`VICTORY_OPT_FENCE_WAIT`; from
// ka1qux/clancy-larp, GPL-3.0).
#[cfg(windows)]
pub mod fence_wait;
/// A short list kept on the stack.
#[cfg(windows)]
mod few;
// The title's list-recording threads raised to `THREAD_PRIORITY_HIGHEST`
// (`VICTORY_RECORD_PRIORITY`; from ka1qux/clancy-larp, GPL-3.0).
#[cfg(windows)]
mod record_priority;
// A counter many threads add to, a cache line per group of threads.
#[cfg(windows)]
mod sharded;
// The descriptor sync's fork-join (late workers skip).
#[cfg(windows)]
mod fpsbox;
pub mod frame;
#[cfg(windows)]
mod frame_line;
#[cfg(windows)]
mod sync_join;
#[cfg(windows)]
mod title_buffers;
#[cfg(windows)]
mod title_mem;
// `VICTORY_VK_FRAME_TRACE=1`: every frame's length and the long ones' parts.
#[cfg(windows)]
pub(crate) mod frame_trace;
#[cfg(windows)]
pub mod framelog;
// `VICTORY_FRONT_CACHE`: the recording front end's per-thread memos.
mod front_cache;
// Frame capture (`VICTORY_TRACE_OUT`) and `victory replay`.
#[cfg(windows)]
mod cpu_split;
mod gpu_class;
#[cfg(windows)]
mod hang;
pub mod io_meter;
pub mod list;
#[cfg(windows)]
mod memory_second;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod plaincopy;
#[cfg(windows)]
mod profile;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
mod readback_probe;
#[cfg(all(windows, feature = "diagnostics"))]
mod reload;
#[cfg(windows)]
mod res_meter;
#[cfg(all(windows, feature = "diagnostics"))]
mod reservations;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safe_copy;
#[cfg(windows)]
pub mod shader_cache;
pub mod signature;
#[cfg(windows)]
mod stats;
#[cfg(windows)]
mod stats_draw;
mod switches;
mod thread_list;
pub mod trace;
// `VICTORY_MEM_SNAPSHOT`: address-space walks and their differences (Wave 5).
#[cfg(windows)]
mod va_snapshot;
#[cfg(windows)]
mod vk_mempath;
#[cfg(windows)]
mod vkdesc;
// Arch A Step 2 (12-15): Class B views pinned once at their `Create*`
// (`VICTORY_VK_CREATE_TIME_PIN`, on unless `=0`/`off`), not per slot write.
#[cfg(windows)]
mod create_pin;
// What waits until no list can read it any more (create_pin's ranges,
// desc_freelist's slots).
mod late;
// P5: the vk side of the title's command lists (a recording per list,
// Execute's hand-over to the submitter).
#[cfg(windows)]
mod vklist;
// Fix 2's survey: root CBV binds by alignment and size (a 10 s line).
#[cfg(windows)]
mod vk_root_cbv_stats;
// Texture readback under vk: shader-written textures of `VICTORY_TEXTURE_BACK`'s
// kinds (the ocean's height and displacement maps) copied back into title
// memory after their list has run (`crate::texback`'s vk side).
#[cfg(windows)]
mod texback;
#[cfg(windows)]
pub use texback::on_landed as on_texture_landed;
pub use victory_vk::list::card_gap::title as title_timeline;
pub use victory_vk::mem::wddm::on_reading as on_card_memory;
#[cfg(windows)]
mod vk_texback;
// The title's pipeline states as Vulkan pipelines (`vkpipe::graphics` is what
// the recorder asks).
mod vkpipe;
mod vkq;
pub mod vkrt;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use resource::set_physical_pages_of;
#[cfg(windows)]
pub use watch::{
    Remapping, Writing as KernelWrite, title_memory_committed, title_memory_large,
    title_memory_large_gone, title_memory_reading, title_memory_remapped, title_memory_remapping,
    title_memory_reserved, title_memory_written, writing as kernel_will_write,
    writing_scatter as kernel_will_write_scatter, writing_vk_only as kernel_will_write_vk,
};
/// Ends the vk engine's part of the overlapped reads that have completed
/// (WP-M20e; called at every title entry point and every new kernel write).
#[cfg(windows)]
pub fn reap_kernel_writes() -> usize {
    kernel_writes::reap_done()
}

/// Publishes the host CPU topology to `victory_mem::cpu` (idempotent; call
/// before sizing a host-scaled worker pool).
#[cfg(windows)]
pub fn init_cpu_topology() {
    cores::init();
}
