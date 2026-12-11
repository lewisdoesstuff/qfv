//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

/// Diagnostics: times a step for the frame budget (`crate::budget`,
/// `VICTORY_FRAME_BUDGET=1`); the step ends with the enclosing block.
macro_rules! budget {
    ($k:ident) => {
        #[cfg(feature = "diagnostics")]
        let _budget = crate::budget::span(crate::budget::K::$k);
    };
}

/// [`budget!`] as a value, to end before its scope does (`drop`); `()`
/// without diagnostics.
macro_rules! budget_span {
    ($k:ident) => {{
        #[cfg(feature = "diagnostics")]
        let span = Some(crate::budget::span(crate::budget::K::$k));
        #[cfg(not(feature = "diagnostics"))]
        let span: Option<()> = None;
        span
    }};
}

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
/// The host backend seam (`VICTORY_BACKEND=d3d12|vk`).
#[cfg(windows)]
mod backend;
/// S6 (WP-M7): victory-hle receives the vk memory engine through this
/// (with or without the `vk` feature; never called without the vk backend).
pub use backend::{EngineHook, on_vk_engine};
#[cfg(windows)]
pub use window::on_window_close;
/// The in-game benchmark (`VICTORY_BENCH`); gameinput reads its route pad.
pub mod bench;
mod gate;
/// Input-to-present latency telemetry (`VICTORY_INPUT_LATENCY_LOG=1`).
pub mod input_latency;
/// Alt+Enter borderless toggle and `VICTORY_FIT_MONITOR`.
pub mod window_mode;

/// Whether `switch` is one of those `VICTORY_AB` flips, and if so whether it
/// is on now (for crates that poll it instead of `toggled!`). `None` outside
/// diagnostics builds.
/// U4's pool census (`VICTORY_POOL_CENSUS=1`, diagnostics builds): whether
/// it is on; the class of the title's reservation bits at `at` (0x801,
/// 0x8404, 0x2404, other); our own write of `len` bytes at `at` (0
/// DirectStorage, 1 copy-back). Off and 3 without diagnostics.
pub fn pool_census_on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    return poolcensus::on();
    #[cfg(not(all(windows, feature = "diagnostics")))]
    false
}

pub fn pool_census_class(at: usize) -> usize {
    #[cfg(all(windows, feature = "diagnostics"))]
    return poolcensus::class_of(writeback::protection_of(at));
    #[cfg(not(all(windows, feature = "diagnostics")))]
    {
        let _ = at;
        3
    }
}

pub fn pool_census_ours(kind: usize, at: usize, len: usize) {
    #[cfg(all(windows, feature = "diagnostics"))]
    poolcensus::ours(kind, at, len);
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let _ = (kind, at, len);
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

/// Wave 20B (`VICTORY_W20B_BGCPU_OPT`, on; `=0`: 55c2d2507's behaviour;
/// flips by bench lap with `VICTORY_BENCH_AB=VICTORY_W20B_BGCPU_OPT`):
/// victory-hle's background CPU cuts. Decoded Opus (XApu) and XMA frames
/// are kept by their stream's chain and handed out again, bit for bit
/// (`modules::audio::chain`), and DirectStorage keeps its large inflate
/// staging buffers instead of a zeroed allocation per request.
pub fn w20b_bgcpu_opt() -> bool {
    toggled!("VICTORY_W20B_BGCPU_OPT", on)
}

pub fn ab_switched(switch: &str) -> Option<bool> {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        ab::pick(switch)
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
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
mod backreads;
#[cfg(all(windows, feature = "diagnostics"))]
mod budget;
#[cfg(windows)]
mod bytes;
#[cfg(windows)]
mod c4push;
mod c4read;
mod hints;
mod hot_count;
pub use hints::{title_memory_alloc_hint, title_memory_physical_hint, title_memory_within_hint};
mod arg_repeats;
mod barrier_census;
#[cfg(windows)]
mod c4table;
#[cfg(windows)]
mod capture;
#[cfg(windows)]
mod card_awake;
#[cfg(all(windows, test))]
mod card_compare_tests;
#[cfg(windows)]
mod card_scatter;
#[cfg(all(windows, test))]
mod card_scatter_tests;
#[cfg(all(windows, feature = "diagnostics"))]
mod card_time;
#[cfg(windows)]
mod cardmeter;
#[cfg(all(windows, test))]
mod cast_probe_tests;
#[cfg(windows)]
mod cbv_in_place;
#[cfg(windows)]
mod clamp_ring;
#[cfg(windows)]
pub mod classhooks;
pub mod console;
#[cfg(windows)]
mod copy_queue;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod cpu_groups;
mod draw_quick;
mod ei_runs;
#[cfg(feature = "mimalloc")]
mod heap;
/// The graphics-heap feed (`VICTORY_VK_HEAP_FEED`, `VICTORY_VK_HEAP_CHECK`).
pub mod heap_feed;
#[cfg(windows)]
mod home_consts;
#[cfg(windows)]
mod home_copies;
#[cfg(windows)]
mod placement;
mod r1dirty;
#[cfg(windows)]
pub mod samestores;
#[cfg(windows)]
#[allow(dead_code)]
mod squeeze;
mod t2bind;
#[cfg(all(windows, test))]
mod test_child;
#[cfg(windows)]
mod vram_home;
/// The window the presenters flip into (re-homed out of `host.rs`).
#[cfg(windows)]
mod window;
// Kernel writes into title memory under vk: the engine hears of them (WP-M20e).
#[cfg(windows)]
mod kernel_writes;
// The arena glue of the Vulkan backend (WP-M10, vk-mem).
#[cfg(all(windows, feature = "vk"))]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_arenas;
// Title memory the card can name, allocated below 2^40 under vk (WP-M18,
// vk-mem).
#[cfg(all(windows, feature = "vk"))]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_heap;
// The host-memory line of the vk memory side, once a minute (WP-M21,
// vk-mem).
#[cfg(all(windows, feature = "vk"))]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_hostmem;
/// The vk host-memory and texture-source lines, once, at a clean process end
/// (`lifecycle::end`, WP-M21): a short run shows its last numbers. Nothing
/// without the vk feature or the vk backend.
#[cfg(windows)]
pub fn log_vk_memory_at_exit() {
    #[cfg(feature = "vk")]
    {
        vk_hostmem::log_at_exit();
        vk_mempath::log_line("exit");
    }
}

/// The title crashed (the unhandled-exception filter): the vk memory path's
/// counters and the engine's copy-backs, once (mp3b, run 1160). Nothing
/// without the vk feature or the vk backend.
#[cfg(windows)]
pub fn log_vk_at_crash() {
    #[cfg(feature = "vk")]
    vk_mempath::log_at_crash();
    #[cfg(all(windows, feature = "vk"))]
    vklist::flip::log_validation();
}
// Textures of the Vulkan backend: conversion, table, retire, release hook
// (P2b, vk-mem).
#[cfg(all(windows, feature = "vk"))]
#[cfg_attr(not(test), allow(dead_code))]
mod vk_tex;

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

    /// Whether the hooks are wanted for the image of this hash (under vk,
    /// the table's build, the switches not `0`).
    pub fn wanted(blake3_hex: &str) -> bool {
        #[cfg(all(windows, feature = "vk"))]
        {
            crate::vk_tex::mips::wanted(blake3_hex)
        }
        #[cfg(not(all(windows, feature = "vk")))]
        {
            let _ = blake3_hex;
            false
        }
    }

    /// The sites to patch for the build of this hash.
    pub fn sites(blake3_hex: &str) -> Option<(Vec<Replace>, Vec<Call>)> {
        #[cfg(all(windows, feature = "vk"))]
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
        #[cfg(not(all(windows, feature = "vk")))]
        {
            let _ = blake3_hex;
            None
        }
    }

    /// Every site was patched in the image at `base` (before the title ran).
    /// `tls_index` is the slot of the thread's TLS array that holds the
    /// title's static block (`victory_loader::title_tls_index`).
    pub fn installed(blake3_hex: &str, base: usize, tls_index: u32) {
        #[cfg(all(windows, feature = "vk"))]
        crate::vk_tex::mips::front::installed(blake3_hex, base, tls_index);
        #[cfg(not(all(windows, feature = "vk")))]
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
        #[cfg(all(windows, feature = "vk"))]
        if crate::vk_tex::mips::regions_live() {
            crate::vk_tex::mips::landed(at, len, ok);
        }
        #[cfg(not(all(windows, feature = "vk")))]
        let _ = (at, len, ok);
    }
}
// Main 12-07: per-tile ownership of the vk alias pool and the takeover
// discard (`VICTORY_VK_ALIAS_TAKEOVER`).
#[cfg(feature = "vk")]
#[cfg_attr(not(all(windows, feature = "vk")), allow(dead_code))]
mod vk_alias_own;
// Page-mapping call counters under vk (P2c, Q09's held-work trigger).
#[cfg(feature = "vk")]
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

/// xmem, for a placeholder reservation under `VICTORY_BACKEND=vk`: the
/// inclusive address window to ask Windows for (`[2^34, 2^37)`, the
/// placeholder floor to the pool window's end: lowest raised, highest
/// capped); `None` on D3D12, or when the request lies outside it (a 32-bit
/// request stays where Windows puts it, below 4 GiB, inside the pool window
/// `[0, 2^37)` and homed there; one above 2^37 is reported and counted).
#[cfg(windows)]
pub fn vk_placeholder_window(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    #[cfg(feature = "vk")]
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
    #[cfg(feature = "vk")]
    if vk_arenas::active() {
        vk_arenas::placeholder_refused(len);
    }
    let _ = len;
}

/// xmem's `XMemAllocDefault` (the general path, not the 32-bit one) under vk
/// (WP-M18): `size` bytes aligned to `align` from the title heap, below 2^40
/// and homed for the card; `None` under D3D12, or when the heap has no room
/// (then xmem allocates as before and says so: [`vk_heap_fell_back`]).
#[cfg(windows)]
pub fn vk_heap_alloc(size: usize, align: usize, attributes: u64) -> Option<usize> {
    #[cfg(feature = "vk")]
    if vk_arenas::active() {
        // Only graphics memory (or a caller that said what it is for) takes
        // the title heap; the title's CPU heap stays where it was.
        let vk_heap::Route::Region(purpose) = vk_heap::route(
            vk_heap::Path::XMemAllocDefault {
                attributes,
                purpose: vk_heap::purpose_now(),
            },
            true,
        ) else {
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
    #[cfg(feature = "vk")]
    if vk_arenas::active() {
        let refused = matches!(
            vk_heap::route(
                vk_heap::Path::XMemAllocDefault {
                    attributes,
                    purpose: vk_heap::purpose_now(),
                },
                true,
            ),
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
    #[cfg(feature = "vk")]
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
#[cfg(windows)]
pub use vram_home::{
    class_c as vram_home_class_c, query as vram_home_query, reserve as vram_home_reserve,
    ring_home_pretend, ring_inside as ring_home_inside, ring_on as ring_home_on,
    ring_place as ring_home_place, ring_place_bar as ring_home_place_bar,
    ring_place_cached as ring_home_place_cached,
};
#[cfg(feature = "diagnostics")]
mod r1probe;
mod record_roots;
#[cfg(windows)]
mod record_textures;
mod record_windows;
#[cfg(all(windows, test))]
mod slot_rewrite_tests;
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
#[cfg(windows)]
mod desc_cache;
pub mod descriptor;
// vk-sync-page-fast: the descriptor sync's fork-join (late workers skip).
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod draw_log;
#[cfg(all(windows, test))]
mod draw_log_tests;
#[cfg(windows)]
mod drvwatch;
pub mod dxgi;
#[cfg(windows)]
mod ecl_async;
/// Stage 2b's entries by content (logic only; not wired yet).
#[cfg(windows)]
#[allow(dead_code)]
mod entries2b;
pub mod fence;
#[cfg(all(windows, feature = "diagnostics"))]
mod fetch_rate;
#[cfg(windows)]
mod fill_marks;
#[cfg(all(windows, feature = "vk"))]
mod sync_join;
// `VICTORY_SIGNAL_TIMES`: the title's queue signals, call to fence set.
#[cfg(windows)]
mod fpsbox;
#[cfg(windows)]
mod frame_line;
#[cfg(windows)]
mod title_buffers;
// `VICTORY_FRONT_CACHE`: the recording front end's per-thread memos.
pub mod frame;
/// `VICTORY_VK_FRAME_TRACE=1`: every frame's length and the long ones' parts.
#[cfg(windows)]
pub(crate) mod frame_trace;
#[cfg(windows)]
pub mod framelog;
mod front_cache;
/// Frame capture (`VICTORY_TRACE_OUT`) and `victory replay`.
pub mod trace;
// `VICTORY_REPLAY_CACHE`: the replay's per-table caches.
mod replay_cache;
// A list's recorded calls in one buffer (`VICTORY_FRONT_CACHE` P3).
#[cfg(windows)]
mod call_arena;
#[cfg(windows)]
mod cpu_split;
mod gating_priority;
mod gpu_class;
// Host copies of targets share the card's memory as the title's pages do
// (`VICTORY_ALIAS_TARGETS`, aliasing stage 2).
#[cfg(windows)]
mod alias_targets;
#[cfg(windows)]
mod hang_marks;
#[cfg(windows)]
mod hang_ring;
#[cfg(windows)]
mod heap_async;
mod heap_spans;
#[cfg(windows)]
mod heap_worker;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod indirect_hoist;
#[cfg(windows)]
mod indirect_split;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod known_writes;
#[cfg(windows)]
mod signal_times;
mod thread_list;
// Stage 3's S3.2: known writers push (off; needs S3.1's side).
#[cfg(windows)]
mod large_tables;
pub mod list;
#[cfg(windows)]
pub(crate) mod list_defer;
mod lod_staging;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
mod push;
#[cfg(windows)]
mod res_meter;
#[cfg(windows)]
mod staging_prefill;
#[cfg(windows)]
mod stats;
#[cfg(windows)]
mod stats_draw;
#[cfg(all(windows, feature = "diagnostics"))]
mod upload_watch;
// S4's card side: the owners' card buffers, the fetch, the hooks.
#[cfg(windows)]
mod lazy_back;
#[cfg(windows)]
mod merge_mask;
pub mod object;
// S4, lazy copy-back by ownership (inplace/S4.md), behind
// VICTORY_LAZY_BACK.
mod alloc_free;
#[cfg(all(windows, feature = "diagnostics"))]
mod hang;
#[cfg(windows)]
mod memory_second;
#[cfg(windows)]
mod once_per_list;
#[cfg(windows)]
mod owner;
pub mod pipeline;
#[cfg(windows)]
mod plaincopy;
#[cfg(all(windows, feature = "diagnostics"))]
mod poolcensus;
#[cfg(windows)]
mod primitive;
#[cfg(all(windows, feature = "diagnostics"))]
mod profile;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod queue2;
#[cfg(all(windows, feature = "diagnostics"))]
mod read_diag;
#[cfg(windows)]
mod readable_once;
#[cfg(all(windows, feature = "diagnostics"))]
mod readback_probe;
#[cfg(windows)]
mod record_locks;
#[cfg(windows)]
mod release_later;
#[cfg(all(windows, feature = "diagnostics"))]
mod reload;
#[cfg(all(windows, feature = "diagnostics"))]
mod renderdoc;
pub mod resource;
#[cfg(windows)]
mod reuse_count;
pub mod root;
#[cfg(windows)]
mod s31;
#[cfg(windows)]
mod safe_copy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod send_list;
#[cfg(windows)]
mod sent_notes;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
#[cfg(all(windows, feature = "diagnostics"))]
mod shot;
pub mod signature;
#[cfg(windows)]
mod spread;
#[cfg(all(windows, feature = "diagnostics"))]
mod stale_diag;
mod switches;
#[cfg(all(windows, feature = "vk"))]
mod vk_mempath;
#[cfg(all(windows, feature = "vk"))]
mod vkdesc;
// P5: the vk side of the title's command lists (a recording per list,
// Execute's hand-over to the submitter).
#[cfg(all(windows, feature = "vk"))]
mod vklist;
// Texture readback under vk: shader-written textures of `VICTORY_TEXTURE_BACK`'s
// kinds (the ocean's height and displacement maps) copied back into title
// memory after their list has run (`crate::texback`'s vk side).
#[cfg(all(windows, feature = "vk"))]
mod vk_texback;
#[cfg(feature = "vk")]
mod vkq;
// P4: the vk side of pipeline states. `vkpipe::graphics` and the PSO's
// accessors are the seam the P5 recorder calls; until it does, only tests do.
#[cfg(feature = "vk")]
#[cfg_attr(not(test), allow(dead_code))]
mod vkpipe;
// Step 5c/d/e/f (`VICTORY_VK_HW_RT=1`): the title's ray-tracing structure
// builder on the Vulkan RT cores. Always built: `victory-hle`'s `xboxbvh`
// forwards to it; without the `vk` feature (or backend) it does nothing.
pub mod vkrt;
// `VICTORY_T2_CENSUS` (diagnostics): T2's census of tables, kinds and writers.
#[cfg(all(windows, feature = "diagnostics"))]
mod t2census;
// `VICTORY_EI_DIAG` (diagnostics): indirect commands' ranges at recording and release.
#[cfg(windows)]
mod buffer_pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod ei_diag;
#[cfg(windows)]
mod page_cache;
#[cfg(windows)]
mod tex_by_write;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod texheap;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod texture_present;
#[cfg(all(windows, feature = "diagnostics"))]
mod texture_survey;
#[cfg(windows)]
mod tiles;
#[cfg(windows)]
mod under_wide;
#[cfg(all(windows, feature = "diagnostics"))]
mod vram_meter;
#[cfg(windows)]
mod watch;
#[cfg(all(windows, feature = "diagnostics"))]
mod write_sites;

#[cfg(windows)]
pub use c4table::{BITS as C4_TABLE_BITS, on as c4_table_on, over_cap as c4_table_over_cap};
#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use known_writes::{
    known_writes_on, layout_copy as texture_layout_copied, title_alias_unmapped,
    title_page_unmapped,
};
#[cfg(windows)]
pub use resource::set_physical_pages_of;
#[cfg(windows)]
pub use watch::{
    Remapping, Writing as KernelWrite, lock_waits, set_title_alias_writer, title_memory_committed,
    title_memory_reading, title_memory_remap_counted, title_memory_remapped,
    title_memory_remapping, title_memory_reserved, title_memory_reserved_to, title_memory_written,
    title_pages_written, writing as kernel_will_write,
    writing_scatter as kernel_will_write_scatter, writing_vk_only as kernel_will_write_vk,
};
/// Ends the vk engine's part of the overlapped reads that have completed
/// (WP-M20e; called at every title entry point and every new kernel write).
#[cfg(windows)]
pub fn reap_kernel_writes() -> usize {
    kernel_writes::reap_done()
}
