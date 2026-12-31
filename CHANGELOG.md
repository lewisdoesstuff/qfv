# Changelog

All notable changes to QFV are documented in this file.

## v0.5.1 — 2026-12-31

Bugfix and low-spec polish release fixing `hybrid_geom` page-reuse vertex/texture corruption, 1440p DLSS Frame Generation HUD flicker, DLSS Ray Reconstruction rain puddle graininess, Series S loading screen clamping, and 8 GB / 16 GB / 6-core Ryzen performance.

### Stability & Visual Fixes
- **Fixed `hybrid_geom` page-reuse corruption (stretched car vertices, garbled vehicle-scan/UI/phone textures):** properly drops recycled slab pages from `victory_mem::Engine`, enforces GPU epoch quarantine before reuse, invalidates GPU caches, and validates `page_count_map` before recycling.
- **Fixed 1440p Series X DLSS Frame Generation HUD flicker:** picks up and blits the scaled 4K UI layer on non-native output resolutions so HUD compositing runs cleanly on top of FG frames.
- **Fixed DLSS-RR + Beer RR (`VICTORY_DLSS_RR_RAW=1`) grainy rain puddles & wet-ground reflections:** snapshots full-res `R32_SFLOAT` specular hit distance (`hit_fresh` 0 → 100% of steady frames), re-copies post-weathering G-buffer `RT0..2` right before the reflection pass (`VICTORY_RR_CAPTURE_AT_REFLECT`), and suppresses `F_LUMA` current-color bias under Beer RR raw traces (`VICTORY_RR_NO_LUMA_BIAS`).
- **Fixed Series S / tight-VRAM low-resolution loading screens:** whole-loaded textures now default unclamped (`loaded_mips_max_dim = 0`) even on 8 GB GPUs.

### Low-Spec & 6-Core / 8 GB VRAM Optimizations
- **Tight-VRAM sparse reclaim hysteresis:** adds a `256 MiB` headroom band, `128 MiB` minimum reclaim ask, scan cooldown pacing, and `128`-page chunk cap on `<=13 GiB` GPUs to stop per-frame reclaim thrashing.
- **Low-RAM audio cache trim:** trims Opus/XMA decode caches down to `64 / 32 MiB` when free system RAM drops below `1.5 GiB` (with `1.5–2.5 GiB` hysteresis).
- **6-core DirectStorage & 2-CCX placement:** caps `dstorage` workers to `6` on `<=6c/12t` CPUs and adds 2×3c CCX-aware thread placement for Ryzen 5 1600/2600/3600 systems.

> **Upgrade note:** No shader cache wipe or full rewarm required from `v0.5.0`.

## v0.5.0 — 2026-12-31

Hybrid No-UMA memory architecture cutting RAM usage by **2.7–4.4 GB** and OS hard page faults by **97–99%**, dynamic RAM-aware host cache & cushion sizing, EngineHook/PengVIn/uProf CPU optimizations, zero-rewarm Vulkan RT & hot-shader improvements, and visual/video fixes.

### Hybrid No-UMA Memory Architecture
- **Pure-CPU heaps off `xmem` (`VICTORY_HYBRID_CPU_HEAPS`, Layer B1):** routes pure-CPU allocations onto plain Windows `VirtualAlloc` instead of double-mapped write-watch sections, cutting working set by ~2.7 GB and eliminating hundreds of thousands of write-watch faults. Adapted from EngineHook v3.3.0 (GPL-3.0-or-later).
- **Streamed chunks & private `VirtualAlloc2` geometry slabs (`VICTORY_HYBRID_STREAMED_CHUNKS`, `VICTORY_HYBRID_STREAMED_GEOM`, Layers B3/B4):** serves Class-A (`Objects`) chunks from plain `VirtualAlloc` with a size-class reuse cache and Class-B streamed geometry + `TxdStore` chunks from private `VirtualAlloc2` slabs inside `[PLACEHOLDER_FLOOR, POOL_END)` with full `MEM_COMMIT`/`MEM_DECOMMIT` control, zero sparse-BDA regressions, and `homeless_uploads=0`. Cuts steady-state RAM working set by **2.6–4.4 GB** and OS hard page faults from `71–357/s` down to **`2/s`** while keeping `0` VRAM spills and `0` frames `>125 ms`.

### Dynamic RAM-Aware Host Caches & Reuse Cushions
Leverages the freed RAM headroom on 24/32/48/64 GB+ PCs while keeping conservative defaults on ≤16 GB systems; all caches monitor live free physical RAM (`GlobalMemoryStatusEx`) and automatically trim down when free RAM dips below `4 GiB` (regrowing above `5 GiB`):
- **DirectStorage inflate cache (`VICTORY_DSTORAGE_INFLATE_CACHE_MB`):** scales `192 / 768 / 2048 / 3072 / 4096 MiB` (`16 / 24 / 32 / 48 / 64+ GB`; `MAX_ENTRIES_PER_SHARD=65536`), lifting dense-city driving hit rates from `8–12%` to **`28–32%`** (`38–46%` calm) and skipping ~`5,000–8,000` unbuffered NVMe reads + `libdeflate` inflates every 10 s.
- **`hybrid_geom` hot reuse cushion + committed-first allocation (`VICTORY_HYBRID_GEOM_CACHE_MB`):** scales `64 / 256 / 512 / 1024 MiB` with a committed-first bitmap pass in `alloc_64k`, achieving **>99.8% reuse** in steady driving and eliminating thousands of `VirtualAlloc`/`VirtualFree` TLB shootdowns per 10 s (`city-drive` p99 `−3.3 ms`, `city-dense-drive` p99 `−2.6 ms`).
- **Class-A streamed-chunk reuse cache (`VICTORY_HYBRID_CHUNKS_CACHE_MB`):** scales `128 / 192 / 384 / 512 MiB` with out-of-lock `MEM_RELEASE` trimming, raising steady-state hit rates from `63.4%` to **`95.1%`**.
- **Audio decode caches (`VICTORY_APU_CACHE_MB`, `VICTORY_XMA_CACHE_MB`):** scale `1× / 1.5× / 2× / 3×` (`512 / 256 MiB` on 32 GB), reducing Opus decode CPU by ~20% and XMA by ~50%.

### CPU & Engine Optimizations
- **EngineHook v3.3.0 & PengVIn/Bedrock title binary hooks (`VICTORY_ENGINEHOOK_CPU`, `VICTORY_PENG_CPU`):** ports `recorder_priority`, `first_list`, `batch_list_fill`, `wide_clear`, `rt_gather`, `sound_commands`, `file_handles`, `job_workers` (`5 → 8`), plus 10 AMD uProf-guided title CPU hot-loop patches (prefetching, branchless distance checks, hash lookup/binary-search optimizations) and tuned `phase_order` heavy threshold (`3000 → 1200 µs`).
- **QFV host hot-path optimizations:**
  - `tex_hook` CPU cut by **94%** (`3,485 → 186–239 ms/10 s`), cutting `vk-pipe-submit` from `11–14` to `3.9–5.9 ms/f`.
  - Peak MIPS lock hold cut by **61%** (`80.4 → 31.0 ms`), descriptor/arch_a fast paths, AVX2/NT copies (`hash_unit_vaes`, `mac_chunk32`), lock-hook atomic fast path, and L1-miss reductions across `select_batches`/`drain`/`take`/`rt_gather`.

### GPU & Shader Optimizations
- **Per-program keyed shader overrides & multi-leaf `mesh_hoist` v2:** `VICTORY_SHADER_OVERRIDES` now keys per program (avoiding whole-cache invalidation), paired with multi-leaf `mesh_hoist` DAGs and a built-in top-173 hot city shader table.
- **Zero-rewarm Vulkan RT optimizations:** `uvec4` remap with liveness gating (skipping 63/64 BAR RMWs), 64-thread batched slot refresh, narrow RT barriers, and deferred compact queries.

### Visual, Video & Resolution Fixes
- **1440p Series X loading screen scaling fix:** composite projection hook now matches both `2/3840` and `-2/2160`, fixing unscaled loading videos and images at 1440p.
- **Picture-in-picture TV / phone video lag fix:** stops counting all-hash-skipped tiled subresources as uploads in `vk_tex`, eliminating severe frame-rate stutter on in-world TVs and phone video cutscenes.
- **Bedrock picture fixes & Beer raw RT reflections:** ports auto-exposure histogram compute barrier (`VICTORY_VK_EXPOSURE_SUMS_BARRIER`), `D16_S8` depth-bias scaling (`VICTORY_D16_BIAS`), double-precision cull-area far corners (`VICTORY_FIX_CULL_AREA`), and opt-in Beer raw RT reflections for DLSS RR (`VICTORY_DLSS_RR_RAW`).

### Benchmarks (4K DLSS Performance + HW RT, NO Frame Generation — Ryzen 5 5600X / RTX 5070 Ti 16 GB)
Measured on the new single-boot `baseline-pack` (`3207`, 6 scenes, 2 scored laps, **0 VRAM spills**, **0 frames >125 ms**, **`2/s` hard faults**, **`7.7–10.4 GB` free RAM** vs `6.2–6.7 GB` on `v0.4.4`):
- `city-dense-drive`: **p50 29.4 / p99 43.6 ms** (Lap 1 **28.8 / 42.9 ms**, down from `30.1 / 44.8 ms` on `v0.4.4`)
- `city-drive`: **p50 25.1 / p99 35.7 ms** (`+10.6 ms` spread, down from `+11.7 ms` on `v0.4.4`)
- `house-still`: **p50 23.3 / p99 26.4 ms** (`+3.1 ms` spread, `28 ms` max)
- `downtown-still`: **p50 25.1 / p99 30.0 ms** (Lap 2 **24.9 / 29.7 ms**)

> **Upgrade note:** Upgrading from `v0.4.x` requires **no** cache wipe or full shader rewarm. Only the newly optimized hot/mesh shaders (<1% of the ~26,000-pipeline cache) recompile automatically in a few seconds; all untouched shaders and pipelines reuse your existing cache directly.

## v0.4.4 — 2026-12-30

DirectStorage driving stall fixes, major frametime variance (`p50 → p99`) reductions across static scenes, city walking, and driving, and a separate opt-in mip cap for whole-loaded textures.

### Streaming & Driving Stability
- **Eliminated multi-second DirectStorage driving stalls:** replaced unbounded request queues with a bounded ring FIFO, added an uncompressed inflate cache (`dstorage/inflate_cache.rs`) to avoid redundant decompression during driving bursts, added urgent escalation for overdue streaming requests, and tightened read spans to 256 KiB.

### Frametime Variance (`p50 → p99`) & Smoothness
- **Cut frametime variance across static scenes, city walking, and city driving:**
  - Lock-free fast-empty `take_cpu_writes` path (`VICTORY_VK_CPU_WATCH_FAST_EMPTY=0` to disable).
  - Priority ceiling on `arch_a::img::book()` (`VICTORY_VK_IMG_BOOK_CEILING=0`) and `vk-w36-drop`, plus lock-free `Backend::residency` and a TLS-guarded scoped priority ceiling on `vk-mips` (`VICTORY_VK_MIPS_SCOPED_CEILING=0`).
  - Background-compressed 640 MiB in-RAM SPIR-V cache (`vk-spirv-zip`, `VICTORY_VK_SPIRV_MEM_MB`) and `HIGHEST` priority for urgent pipeline workers (`VICTORY_VK_PIPE_URGENT_PRIO=2`).
  - Steady `Swapchain::present_ahead` cap (`VICTORY_VK_PRESENT_AHEAD_CAP=0`), 4-slab / 256 MiB `staging_up` trim floor (`VICTORY_VK_STAGING_UP_FLOOR`) with separate physical memory pressure tracking, and 16 pre-allocated sparse spare blocks up to 950‰ VRAM (`VICTORY_VK_SPARSE_SPARES`, `VICTORY_VK_SPARSE_SPARES_SHORT_PM`).
  - Measured on 4K DLSS Performance + HW RT (RTX 5070 Ti, no Frame Generation): `house-still` **p50 22.8 / p99 26.3 ms** (`+3.5 ms` spread, down from `23.6 / 31.2 ms` on `v0.4.1`), `city-street-walk` **p50 24.4 / p99 29.0 ms** (`+4.6 ms` spread, down from `27.1 / 35.0 ms`), `city-drive` **p50 24.2 / p99 35.9 ms** (`+11.7 ms` spread), and `city-dense-drive` **p50 30.1 / p99 44.8 ms** — all with **0 VRAM spills** and **0 frames >125 ms**.

### Textures
- **Separate mip dimension cap for whole-loaded textures (`VICTORY_VK_LOADED_MIPS_MAX_DIM`):** opt-in override for textures arriving with all mip levels loaded (such as loading artwork) without affecting the streamed mip cap; inherits `VICTORY_VK_MIPS_MAX_DIM` when unset. By [@Cant-Code-ops](https://github.com/Cant-Code-ops) ([#26](https://github.com/lewisdoesstuff/QFV/pull/26)).

> **Upgrade note:** Upgrading from `v0.4.3` requires **no** shader rewarm or cache wipe — existing shader and pipeline caches are reused directly.

## v0.4.3 — 2026-12-29

Overhauled DLSS Frame Generation (quality, smooth CPU pacing, and HDR10 support), fixes for multi-second driving freezes/pop-in and crackly audio, ~1 GB VRAM / ~1.7 GB host-commit reductions, uProf CPU hotspot optimizations, a hardened PS5 Pro graphics preset with expanded launcher controls, LDS bounds-checking for GPU stability, Photo Studio PNG saving, pause-menu 3D scene fix, and full-resolution Series S focus-mode highlights.

### DLSS Frame Generation (Quality, Pacing & HDR10)
- **Fixed DLSS Frame Generation image quality and resets:** corrected direct NGX `DLSSG.MvecScaleX/Y` to render-pixel space (was 1,920×/1,080× too small at 4K, which suppressed object motion vectors and caused ghosting/smearing), passed the missing `DLSSG.MvecJittered` and `*Subrect` NGX keys, and replaced the single-slot record-to-flip input/camera handoff with bounded FIFO queues matched by target/frame order (eliminating periodic mid-drive FG resets).
- **Fixed stats overlay flicker with Frame Generation:** generated flips now receive the same stats overlay buffer (`OVERLAY_RING` bumped from 3 to 5 for up to 4× FG), eliminating the 30 Hz overlay flash.
- **Smoother default CPU frame pacing (`VICTORY_DLSS_G_METER=0` default) & launcher option:** fixed `vk-present` to wait on the blit timeline before CPU spacing (`fg::wait_turn`), made CPU spacing the default (halving missed present intervals from ~45% to ~15–26% and cutting base `p99` by ~14 ms vs `VK_NV_present_metering` under `IMMEDIATE`), and added a **Frame Generation Pacing** (`CPU (Smooth)` / `Driver (Metering)`) toggle in the launcher under *Display*.
- **HDR10 Frame Generation support:** hooks Series X HDR10's two-pass UI/output pipeline (`PS_BlitUISDRToBackbuffer` + `PS_BlitHDRACES`) via fixed GPU scratch images (eliminating CPU parallel-recording frame lag between the UI and ACES passes), extracts the title's exact PQ UI contribution in place so generated frames match the in-game HDR UI brightness slider and LUT without HUD pulsing, fixes camera world-position sign (`RrView`), view-ring backlog catch-up, and clip-space `DLSSG.JitterOffsetX/Y`, and unlocks live Frame Generation toggling in HDR10 in the F1 menu.
- **Fixed Frame Generation CPU pacing slow-down/speed-up oscillation:** `vk-present` now paces from the pre-`vkQueuePresentKHR` send timestamp (`t_khr`) instead of the post-return timestamp (preventing Windows/NVIDIA present-call blocks from compounding onto every paced sleep), asks for 8 swapchain images under 2×+ FG (`present_ahead_fg = 4`), stops halving the interval on normal 1-frame N-2 pipelining, and wakes early only when the title actually blocks in `wait_ahead`. Cuts dropped (`unshown`) frames on the display from 45–206/10 s down to 0–3/10 s and halves step-to-step display jitter (`p90` 20–41 ms → 10.5–13.6 ms).

### Streaming, Pop-In & Audio
- **Fixed multi-second driving freezes and texture pop-in (`VICTORY_DSTORAGE_IO_WAIT_PENDING`, `VICTORY_DSTORAGE_HOL_RESCUE`, both default-on):** DirectStorage workers no longer steal pending `io_batch` requests onto buffered `ReadFile` handles during streaming bursts (nor do `>1 MiB` reads fall back to buffered I/O, which collapsed unbuffered SSD throughput >10× under NTFS), and normal workers are boosted during completion settlement or head-of-line stalls (>80 ms) so prio-10 title threads cannot starve queue completions for 4–6 s. Eliminates `io_batch` misses (`missed = 0`) and cuts driving texture mip promotion latency from multi-second stalls to ~25–42 ms mean (`p50 <= 33 ms`).
- **Fixed crackly audio while driving (`VICTORY_AUDIO_PRIORITY=highest` default):** raised the APU audio decode worker pool default from `ABOVE_NORMAL` (+1) to `HIGHEST` (+2, matching the title's worker pool) so heavy driving bursts no longer starve audio decoding (`max pending age` cut from 40–248 ms spikes to 4–9 ms).

### Memory, VRAM & CPU Performance
- **VRAM and host-commit diet + WDDM spill-proofing for 16 GB cards:** fixed a pressure-bounce bug in the mip pool cap (`kept_cap`), switched `wddm` spill detection to per-process OS budget minus driver usage with active demotion triggers, trimmed `mid_vram` permanent scratch/RT-decode/staging reservations and `tic_hold` retention (`30 s / 1024 MiB` → `10 s / 320 MiB`), enabled RT BLAS slab eviction/upkeep/defrag, lowered `ImageArena` dedicated minimum to 512 KiB and sparse pressure drain/pipeline eviction thresholds on `mid_vram`, defaulted the mip pool to 512 MiB with commit-aware host pressure (`>=26 GiB`), and added unconditional 20 s idle staging trims. On 4K HDR10 + DLSS Perf + 2× FG `city-drive` (RTX 5070 Ti 16 GB), cuts peak VRAM by **~1.0 GB** (`14,785 → 13,779 MB`, WDDM headroom `724 → 1,651 MB`), cuts peak PC commit by **~1.73 GB** (`28,494 → 26,761 MB`), and lifts driving performance by **+2–3 fps** (`p50 30.7 → 27.4 ms`, `p99 63.5 → 58.0 ms`).
- **AMD uProf CPU hotspot fixes:** fixed a 64-shard hash collision bug in `Textures::lookup` where 256 B-aligned `TexKey::Resource` pointers all hashed into shard 0 (`min=0, max=63,590` → `min=992, max=997` balanced across all 64 shards), implemented native signed integer writes on `FxHasher`, switched `hash_unit_vaes` / `hot_prejudge` prefetches to non-temporal (`_MM_HINT_NTA`) with intra-unit `+512 B` lookahead and cached SIMD dispatch (+30.8% 1t / +5.0% 4t throughput with lower L3 eviction), prefetched all 4 cache lines in `dsp::convolve::mac_chunk32_avx2` (+9.4%), added a lock-free `AtomicBool` `is_aliased()` guard to skip `RwLock` + `Arc` dereferences in `twin_uses_into`/`pooled_uavs_into`, and guarded null view prefetches in `builder1_hook`. Cuts `ExecuteCommandLists` `submit_ms` (`10.16 → 9.41 ms`), `release_before_ms` (`4.55 → 3.93 ms`), and `begin_submission_ms` (`2.05 → 1.70 ms`).

### Graphics Presets, Launcher & Stability
- **Hardened PS5 Pro graphics preset (`VICTORY_GRAPHICS_PRESET=ps5-pro`, launcher *Graphics* → **PS5 Pro** pill; [#19](https://github.com/lewisdoesstuff/QFV/issues/19)):** opt-in preset that upgrades 14 verified engine tiers after preset deserialization (RT BVH Ultra; GI, reflections, sun/local/soft/alpha/grass shadows, lighting, particles, SSS, fur, POM, and weapon textures High; `textureStreamingQuality` Medium by default or High via `ps5-pro:high-stream`), keeps known-broken RT shadows clamped Low and console Ultra ped/vehicle textures intact, and automatically grows the render target heap to 3,840 MiB and alias pool to 896 MiB (disarming safely if pool growth fails). Verified on RTX 5070 Ti 16 GB with zero visual glitches and VRAM within WDDM budget. Clean-room reimplementation crediting PengVIn, Tequila, Clancy, and `mmc/PS5-Pro-Preset` (all GPL-3.0).
- **Launcher performance impact hints & exposed CPU/engine controls:** added concise, benchmark-backed CPU/GPU/VRAM/visual impact hints across the *Display* and *Graphics* tabs (presets, console model, resolution, ray tracing, upscaler/DLSS modes, and all `settings.xml` switches), and added dedicated **World & CPU** (*Population density* `25–100%`, *Series S shadow & RT LODs*, *AI update rate*) and **Engine quality** (*PS5 Pro engine tiers* toggle, *Global illumination*, *Ray tracing detail*, *Shadow map quality*, *Volumetrics & ambient*, *Light & probe distances*) cards to *Graphics*.
- **Bounds-checked dynamic LDS accesses (`VICTORY_SHADER_LDS_BOUNDS`, default-on; `=0` off; [#5](https://github.com/lewisdoesstuff/QFV/issues/5), [#9](https://github.com/lewisdoesstuff/QFV/issues/9)):** fixes hard Vulkan undefined behavior in shaders such as `CS_SortRayTiles` (`a1bf269d5b19f025`) where `SV_DispatchThreadID.x` indexes `Workgroup` shared memory past its declared size. Matches RDNA2 hardware semantics (branchless clamp + `0` select on OOB reads, guarded writes/atomics returning `0` for active OOB lanes, excluding trailing emulator scratch slots, zero overhead on statically in-bounds offsets).
- **Fixed black 3D scene in the pause menu character page on ≤17 GiB cards:** excluded `RGBA16F` (DXGI 10) targets from the zero-cleared alias pool (`VICTORY_VK_ALIAS_EXCLUDE_HDR=0` restores the old behaviour). By [@Aspect12](https://github.com/Aspect12) ([#21](https://github.com/lewisdoesstuff/QFV/pull/21)).

### Photo Studio, Series S & Tools
- **Photo Studio saves full-resolution PNGs (`VICTORY_PHOTO_DIR`, `VICTORY_PHOTO_SAVE=0`):** the title's screenshot call (`XAppCaptureTakeScreenshot`) now writes full-size PNGs to `Pictures\QFV` (HDR10 frames are tone-mapped to SDR). By [@Aspect12](https://github.com/Aspect12) ([#22](https://github.com/lewisdoesstuff/QFV/pull/22)), after Clancy and Tequila.
- **Full-resolution focus view, throw arc, vehicle scan and shop weapon highlights on Series S with the built-in upscaler (`VICTORY_FIX_HIGHLIGHT_MASKS`, on by default; `=0` off):** when upscaling on Series S with the title's own upscaler (`TAA2U`), `bind_mask_resources` bound `u17`/`u19` to the smaller scene-size scratch UAVs instead of the full-resolution output masks, leaving the composite to read unwritten memory. `TAA2U:CS_TAA2_Resolve` now writes the highlight masks directly to the full-resolution output UAVs, updates the scene-size temporal history cleanly without a scratch-UAV WAW race or 720p→1080p bilinear stretch, and transitions the output masks back to SRV state for the composite. DLSS, FidelityFX and Series X are unchanged. Initial fix by [@Aspect12](https://github.com/Aspect12) ([#25](https://github.com/lewisdoesstuff/QFV/pull/25)), upgraded to full-resolution direct output.
- **Local first-scene prewarm preset generator (`scripts/New-StartupPreset.ps1`):** opt-in PowerShell helper that builds a `VICTORY_PREWARM_LIST` file from a fresh-cache run's log and `vk-warm.txt`. By [@Cant-Code-ops](https://github.com/Cant-Code-ops) ([#23](https://github.com/lewisdoesstuff/QFV/pull/23)).

> **Upgrade note:** Upgrading from `v0.4.2` does **not** require wiping your cache or a cold driver rebuild. Because `VICTORY_SHADER_LDS_BOUNDS` updated the translator fingerprint, first launch will automatically run a short (~90 s) incremental rewarm that re-translates the SPIR-V cache on CPU while reusing the existing Vulkan driver pipeline cache for all unaffected shaders.

## v0.4.2 — 2026-12-28

Faster and smoother dense-city driving, lower memory footprint, complete ultrawide and native 4K support, PlayStation button prompts, phone camera photo copy-back, weather/rain/season fixes, and startup/driver crash fixes.

### Performance & Memory
On the dense-city drive (Ryzen 5 5600X, RTX 5070 Ti, 4K with DLSS Performance, hardware ray tracing, 16× AF, `HOOK_STREAM_LATE=1`), average frame rate rose from **31.6 → 34.7 fps** against `v0.4.1`: median frame time fell from **30.2 → 28.3 ms** (`27.9 ms` draw-adjusted), **99th-percentile frame time fell from 49.6 → 41.9 ms** (`−7.7 ms`, frames ≥40 ms cut from **77 → 31**), and peak process commit dropped by **~0.7–1.3 GB** (`27.8 → 27.1 GB`).

- **Recording & render scheduling:** longest render phases are recorded first (`VICTORY_TITLE_PHASE_ORDER`, ported from clancy), pipelines retain per-draw/dispatch facts and group equal target formats (`VICTORY_VK_STAGE_PLAN`, `VICTORY_VK_DRAW_FACTS_KEPT`, `VICTORY_VK_DISPATCH_FACTS`, `VICTORY_VK_TARGET_FORMATS`, `VICTORY_VK_TABLE_UAV_ENTRIES`), the game's graphics descriptor tables are filled in one pass (`VICTORY_DESC_RING_NATIVE`), Architecture A descriptor writes use fused AVX2 copy+sort (`VICTORY_VK_ARCH_A_AVX2`), barrier-only lists use a fast open/close path (`VICTORY_VK_BARRIER_LIST_FAST`), and first-time pipeline binds read cached SPIR-V asynchronously off the recording threads (`VICTORY_VK_PIPE_ASYNC_READ`).
- **GPU shader passes (post-cache):** depth-only mesh pipelines strip outputs unread by any pixel stage (`VICTORY_VK_MESH_TRIM`, ported from Tequila/Darner), and adjacent bounds-checked root-buffer loads coalesce into a single room check (`VICTORY_VK_W30_BDA_GROUP`).
- **Sparse memory, submission & presentation:** large bursts of new sparse pages are placed along contiguous address rows and filled in parallel with the bind (`VICTORY_VK_SPARSE_EXTENTS`, `VICTORY_VK_SPARSE_RECLAIM_EXTENTS`, `VICTORY_VK_FILL_LANE`), submissions for one queue share a call across other queues (`VICTORY_VK_QSUB_REGROUP`), consecutive signals fold into one command buffer (`VICTORY_VK_SIGNAL_FOLD`), empty preludes are skipped (`VICTORY_VK_SKIP_EMPTY_PRELUDE`), and deeper swapchain acquisition cushions present stalls (`VICTORY_VK_PRESENT_DEEP`).
- **Memory & allocation diet:** fixed a race that retained ~96 MB of unused SPIR-V in RAM, shrunk cached pipeline metadata (`2,399 → 545 B`), reused per-frame heap buffers across submit/retire/BLAS/Opus/xmem, tightened write-watch arm/claim walks (`VICTORY_MEM_ARM_WALK_ONCE`, `VICTORY_MEM_CLAIM_WALK_ONCE`), and reserved 2 MiB large pages for the title's hot pools before other allocations (`VICTORY_TITLE_LARGE_PAGES_EARLY`).
- **Waits:** descriptor reverse-map shard holders inherit priority for time-critical waiters (`VICTORY_VK_REV_SHARD_PI`), and shared descriptor table waiters sleep instead of spinning (`VICTORY_SHARED_TABLE_WAIT`).
- **Textures & streaming:** BCPack textures decode 2–2.6× faster on the CPU, small textures copy without querying page commit first (`VICTORY_VK_TEX_SAFE_COPY`), view-table indexing uses a hash index (`VICTORY_VIEW_INDEX_HASH`), and streamed texture descriptor mirroring/retirement moves off the frame-coordinating dispatcher (`VICTORY_VK_MIPS_ASYNC_RETIRE`, `VICTORY_VK_MIPS_BATCH_VIEWS`, `VICTORY_VK_MIPS_LATE_MIRROR`, `VICTORY_VK_MIPS_TSC`).
- **Audio:** long reverbs use tiered FFT partition lengths (`VICTORY_DSP_TIERED`), XMA transforms run in SIMD lanes (`VICTORY_XMA_SIMD`), and cached Opus packets answer immediately (`VICTORY_APU_QUICK`).
- **Duty-cycled, starvation-aware `VICTORY_HOOK_STREAM_LATE` + lower late DirectStorage worker priority (`VICTORY_DSTORAGE_LATE_PRIO=1`):** Moves priority changes onto the watcher thread (lock-aware with `victory_mem::ceiling`), only boosts late passes (>80 ms) whose CPU share fell below 30% in 12 ms / 24 ms bursts at `+2` (`VICTORY_HOOK_STREAM_LATE_PRIO=2`), and runs late DirectStorage workers at `+1`. Keeps roads and murals crisp on dense-city drives while gaining `+2.9 fps` (`−3.2 ms` mean, `−4.4 ms` p90, `−19%` disk I/O, `−146 MB` peak VRAM) over the `v0.4.1` tune.

All of these are on by default except `VICTORY_HOOK_STREAM_LATE`, and `=0` turns any switch off. [building-and-cli.md](docs/building-and-cli.md#diagnostics--debugging) has the full list.

### Startup & Driver Crash Fixes
- **Runtime skipping of driver-crashing compute shaders (`VICTORY_VK_SKIP_BAD`, on by default; `=0` turns it off):** When `victory warm` isolates compute shaders that crash an older NVIDIA compiler (`nvgpucomp64.dll`, `0xc0000005`) into `pipelines/vk/warm-bad.txt`, launching the game now skips compiling and dispatching those shaders instead of crashing again at startup. Entries are stamped with the build and driver version so a newer driver automatically retries them ([#10](https://github.com/lewisdoesstuff/QFV/issues/10), [#20](https://github.com/lewisdoesstuff/QFV/issues/20)). Updating to NVIDIA driver 621.40+ is still recommended.
- **Windows 10 starts:** its own Direct3D 12 refuses two root signature flags that the game sets on most of its root signatures. The game then dropped those shaders and crashed a few seconds after the start, at `image+0xb5a5f8`. The flags are now kept from Windows and written back into what it returns. Found and fixed by [@Aspect12](https://github.com/Aspect12) ([#13](https://github.com/lewisdoesstuff/QFV/pull/13)).
- **Fixed the startup crash and 1–5 fps on some RTX 50-series + Intel systems (`VICTORY_VK_CLASS_C_GPU_DETILE`, on by default; `=0` turns it off):** Tiled textures in the title's card memory (Class C) were read back over PCIe by the CPU before every upload. Where such reads run at 30–100 MB/s, one texture walk could hold the submit thread for up to 29 s, and the title's watchdog then ended the process at `+0x2215c35`. A compute shader now untiles them on the card, straight from that memory, including small mips and rows that are not whole words. The `vk h31 tex_hook` log line shows how Class C textures went (`class_c=`). Found and fixed by [@Magn-coder](https://github.com/Magn-coder) ([#7](https://github.com/lewisdoesstuff/QFV/issues/7), also reported in [#6](https://github.com/lewisdoesstuff/QFV/issues/6)).

### Output sizes
- **Series S above 1080p starts:** the title's output arena, render target heap and alias pool are sized for the output, which fixes the crash at `title+0x56a2afd`. Series X outputs above 4K, such as `5120x2160`, are sized the same way. The arena also allows for triple buffering (`VICTORY_TITLE_FRAMES`), which used to patch the same constants on its own.
- **The interface has the right size on Series X below 4K:** it was 1.5 times too large at `2560x1440` and twice too large at `1920x1080`. That includes the pause map's icons and place names ([#16](https://github.com/lewisdoesstuff/QFV/issues/16)).
- **Ultrawide is complete:** all cameras use the output's shape, and `32:9` no longer has a fisheye field of view. The HUD, pause map, pause submenus and button prompts keep their proportions, and loading art is shown whole. The safe zone setting can bring the HUD to the middle of a wide screen.
- **Black bars instead of stretching** whenever the picture and the window differ in shape. `VICTORY_FIT_BARS=0` stretches as before.
- **The output size no longer comes from the title's saved settings:** without `VICTORY_OUTPUT` it is the console's own. Any even size from `1280x720` to `7680x4320` is taken, including `16:9` sizes the title has no mode for.
- **Native 4K no longer crashes at startup:** a scene above `2560x1440` (render scale above 67% at 4K, 4K DLAA, `3440x1440` at 100%) stopped the game at `title+0x2219650`. The game's render target heap and alias pool now grow for it, by up to 1 GB of video memory reserved at the start. 24 GB of video memory or more is recommended. Scenes up to `2560x1440` use the memory they did before. `VICTORY_LARGE_RENDER_POOLS=0` keeps the scene at `2560x1440` instead.
- The ultrawide patches were rewritten from VI-Ultrawide (MIT), in place of the earlier set. `VICTORY_ULTRAWIDE_CURSOR` is gone: the pause-map cursor is part of `VICTORY_ULTRAWIDE_UI`.

### Launcher
- Added `2560x1080`, `3440x1440`, `3840x1600`, `5120x1440` and "Match monitor" to the output resolutions.
- **The Ultra preset no longer crashes without DLSS:** it renders at 67% of 4K, so that it fits a 16 GB card. The render scale goes up to 100% and DLAA works up to 4K, with a note where they need more video memory. Settings saved by an older launcher at such a scale, or with DLAA above 1440p, go back to 67% and Quality, which is what they ran at.

### Phone camera and button prompts
- **Phone photos are no longer black (`VICTORY_PHOTO_BACK`, on by default; `=0` turns it off):** the camera's picture is copied back into the game's memory, where the game reads it to save the photo and its thumbnail. By [@Aspect12](https://github.com/Aspect12) ([#15](https://github.com/lewisdoesstuff/QFV/pull/15)), with the render target found by NitricAcidDev.
- **PlayStation button prompts (`VICTORY_PROMPTS=auto|xbox|playstation`):** the game shows cross, circle, square, triangle, L1, L2, R1, R2 and the touchpad when a PlayStation controller is connected at the start (`auto`, the default). The launcher has the choice under *Controls* → *Control glyph override*. No game file is changed. By [@Aspect12](https://github.com/Aspect12) ([#17](https://github.com/lewisdoesstuff/QFV/pull/17)), from work by abilliontokens and anoyarou, with symbols by Kenney (CC0).

### Weather, rain and seasons

Four faults of the game's own weather, mended and on by default (`=0` turns one off):

- **Stuck weather (`VICTORY_FIX_WEATHER`):** A weather forced by a script goes back to the schedule on time, and one that a script left behind is let go after a few minutes of free roam. Missions, cutscenes, and story weather such as hurricanes are left alone.
- **Missing rain (`VICTORY_FIX_RAIN`):** Rain, showers, and thunderstorms of the seasons now have falling rain, not just wet ground.
- **Season stuck behind the story (`VICTORY_FIX_SEASON_SYNC`):** The weather's season moves forward to the one of the chapter you have reached, so spring rain and summer storms come when they should. Your next save keeps the new season, and turning the fix off later does not undo that. Set it to `0` before loading a save that you want left as it is.
- **Jumping ground fog (`VICTORY_FIX_RAIN_RANGE`):** In rain, the height map behind the ground fog is always read with its own frame's range.

`VICTORY_BENCH` leaves the first three out unless they are set to `1`, so benchmark routes stay comparable.

> **Upgrade note:** Upgrading from `v0.4.1` does **not** require a full shader re-translation — your existing translated SPIR-V cache is reused in full. First launch will run a quick incremental pipeline warm to update the pipelines touched by `VICTORY_VK_MESH_TRIM` and `VICTORY_VK_W30_BDA_GROUP`.

## v0.4.1 — 2026-12-26

Major frame-pacing, VRAM, shader-cache, DLSS Ray Reconstruction, AMD driver compatibility, and launcher polish release.

### Highlights

#### Frame Pacing & Stutter Reduction
- **Decoupled sparse memory binds & descriptor sync:** Moved sparse binds onto a dedicated queue/timeline (`VICTORY_VK_BIND_LANE`), split deferred zero-unmaps off graphics-critical binds (`VICTORY_VK_SPARSE_HOLD`, `VICTORY_VK_SPARSE_HOLD_SPLIT`, `VICTORY_VK_SPARSE_HOLD_BATCH_MB=32`), started binds before hashing/copying (`VICTORY_VK_BIND_EARLY`), and narrowed remap waits to exact readers (`VICTORY_VK_SPARSE_REMAP_EXACT_WAIT`, `VICTORY_VK_SPARSE_STRONG_MAX_MB=16`, `VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD`, `VICTORY_VK_SPARSE_UNMAP_STAMP`).
- **Slashed submit-thread & descriptor-sync spikes:** Split `sync_heaps` work-stealing into 8 KiB pieces (`VICTORY_VK_SYNC_PIECE_KB=8`, `VICTORY_VK_SYNC_PULL`) with priority ceiling across contending threads (`VICTORY_VK_DESC_CEILING`, `VICTORY_VK_SYNC_CALLER_CEILING`, `VICTORY_MEM_PROTECT_CEILING`, `VICTORY_DSTORAGE_CEILING`), moved ring DMA ahead of memory release work (`VICTORY_VK_RING_EARLY`), kicked ring write-watch drains before `sync_heaps` (`VICTORY_VK_RING_KICK_ECL`, `VICTORY_VK_RING_WW_UNLOCKED`, `VICTORY_VK_RING_WW_COALESCE`), pre-armed DirectStorage streamed pages on the worker thread (`VICTORY_VK_PREARM_DSTORAGE`, `VICTORY_VK_PREARM_NEW_VIEW`), avoided redundant Windows `VirtualAlloc` re-commits (`VICTORY_MAP_CUTS`, `VICTORY_ALIAS_CUTS`), carved/pre-allocated staging slabs asynchronously (`VICTORY_VK_STAGE_CARVE`, `VICTORY_VK_STAGING_SPARE`), and kept command-pool allocations across large recordings (`VICTORY_VK_ARENA_RELEASE_EVERY=64`, −85% pool resets).
- **Smoother presentation, ray-tracing upkeep & frame-rate cap:** Moved the 30/60 fps limiter off the submit thread onto the game thread (`VICTORY_PACE_TITLE`), acquired the next swapchain image early without holding the present lock (`VICTORY_VK_ACQUIRE_SLICE`, `VICTORY_VK_SPARE_IMAGE`), scheduled RT BLAS compaction/defrag after title builds and out of streaming bursts (`VICTORY_VK_RT_UPKEEP`), spread retired pipeline destruction across frames (`VICTORY_VK_PIPE_DESTROY_FRAME=8`), and reduced per-draw/dispatch recording overhead (`VICTORY_VK_REC_LEAN`, `VICTORY_VK_REC_TALLY`, `VICTORY_VK_BIND_UNKNOWN`, `VICTORY_VK_ROOT_HOMES`).
- **Fixed a rare multi-threaded page-fault crash** when two title threads wrote the same unguarded page simultaneously.

#### VRAM, Shader Cache & Streaming Fixes
- **Fixed the 4 GiB NVIDIA shader cache overflow:** Capped the driver disk cache at 3 GiB, re-enabled NVIDIA cache cleanup, and added automatic startup recovery if an existing `.bin` exceeds 3.8 GB (prevents silent cache misses and multi-second live shader compiles).
- **Warmed per-quad LOD fade pipelines:** Included masked LOD-fade fragment variants in shader warm-up and pipeline recording, eliminating live fade-shader compile hitches while driving.
- **Fixed `VICTORY_HOOK_VRAM_BUDGET` starvation lockup:** Corrected shortage accounting to measure net deficit (`demoted - free room`) instead of raw demoted bytes, fixed recovery hysteresis so the streaming pool always releases its cap once memory fits (fixing persistent low-LOD textures, bare interiors, and stalled mission loads), and trimmed ~600–980 MB of peak VRAM via async reclaim, reclaim-loop fixes, and pool sizing.

#### DLSS Ray Reconstruction
- **Fixed live Ray Reconstruction toggle lockup & log spam:** Released unused RR resources promptly when toggling RR off (preventing stuck ~10 fps / 94 ms frame times), cleared leaked RR denoise state on SR handoff, credited SR's freed VRAM headroom during live RR enable, and fixed the `R8_UNORM` Streamline format warning spam.

#### AMD Driver Compatibility
- **Fixed AMD shader compiler (LLPC) crash during warm-up and gameplay:** Disabled `MaximallyReconvergesKHR` on AMD proprietary drivers (where LLPC crashed in `Lower CFG merges`; kept on RADV, and fixed invalid `spirv-val` declarations across all vendors; override via `VICTORY_SHADER_RECONVERGE`).
- **Gated `VK_EXT_pipeline_robustness` in GPU texture detiling** so drivers without the extension (including AMD) no longer receive an unsupported `pNext` struct.

#### CLI & Launcher
- **Fixed `victory run` auto-prewarm without a configured game folder:** Automatically forwards the adjacent `shaders.rpf` via `--rpf` to `victory warm --all-compute`.
- **GPU fault dumps enabled by default (`VICTORY_VK_FAULT_DUMP`):** Both the launcher and `victory run --execute` now default to saving `logs\vk-fault.bin` on GPU crash (zero runtime overhead until a crash; disable in launcher *Advanced* settings or with `VICTORY_VK_FAULT_DUMP=0`).
- **Fixed ghost card outlines when scrolling in the launcher:** Applied Rune `SpatialNode` offsets, opacity, and viewport clipping to `rune-light` lit primitives (`stage/lit.rs`) so card bevels and highlights move and clip cleanly with scrolled pages.

### Benchmarks vs `v0.4.0`

Measured on Ryzen 5 5600X (6c/12t), 32 GB RAM, RTX 5070 Ti 16 GB (ReBAR on), 4K output (`3840×2160`), DLSS Performance (Preset M), Hardware RT, 16× AF, `release-thin` PGO (`x86-64-v3`, `mimalloc`), `DEFAULT_LOOP_LIMIT=0`:

| Route / Scenario | `v0.4.0` | `v0.4.1` | Delta |
|---|---|---|---:|
| Heavy city drive (2 scored laps, `HOOK_STREAM_LATE=1`) | **55.7 ms** p99 (282 ≥40 ms, 106 ≥50 ms, max 146 ms, 4 spills, 14,795 MB VRAM) | **43.2–46.4 ms** p99 (123–244 ≥40 ms, 15–49 ≥50 ms, max 60–112 ms, **0 spills**, **13,814–13,869 MB** VRAM) | **−9.4 to −12.5 ms p99**, **0 spills**, **−950 MB VRAM** |
| Static house scene (4 scored laps) | 23.7 / 23.3 ms (p99 **31.7 ms**), 13,503 MB VRAM | 23.9 / 23.6 ms (p99 **31.2 ms**), **12,907 MB** VRAM | **−0.5 ms p99**, **−596 MB VRAM** |
| City street walk (2 scored laps) | 26.8 / 26.5 ms (p99 **34.7 ms**), 13,754 MB VRAM | 27.4 / 27.1 ms (p99 **35.0 ms**), **13,482 MB** VRAM | p99 level (+0.3 ms), **−272 MB VRAM** |

> **Upgrade note:** If your existing NVIDIA shader cache grew past 3.8 GB on `v0.4.0`, `v0.4.1` will automatically reset it on first launch and perform a one-time shader re-warm (now including LOD fade variants).

## v0.4.0 — 2026-12-25

Major stability, VRAM management, visual quality, CPU/GPU performance, and launcher release.

### Highlights

#### Stability & Hang Fixes
- **Closed the shared descriptor-table race (`VICTORY_FIX_SHARED_TABLE_RACE`):** Replaced the flag-only check with a deadlock-safe per-table lock covering view copies, constant-block writes, and flag updates (0 torn tables in 18,000 racing builds vs 418 without the lock). Eliminates the dominant trigger of the intermittent shader-loop device loss while keeping `DEFAULT_LOOP_LIMIT=0`.
- **Six title crash/race fixes enabled by default** (`=0` to disable individually): mixer lock early-return unlock, null component read guard, frame-pool initialization race wait, reflection double-free guard, range resize lock, and full element-pool fallback.
- **Host correctness bundle:**
  - Flush pending saves cleanly on exit.
  - Propagate CPU texture `Unmap` notifications and allow shrunk write-once textures to regrow once VRAM pressure clears.
  - Fixed descriptor freelist reuse and ReBAR card-decoded descriptor race.
  - Fixed ray-tracing instance flag masking (`0xC1`) and BLAS compaction synchronization/overflow guards.
  - Fixed `pin_tree` concurrency race and increased shader compiler thread stacks.

#### VRAM & Long-Session Resilience
- **Dynamic streaming VRAM budget (`VICTORY_HOOK_VRAM_BUDGET`, on by default):** Monitors WDDM memory pressure and temporarily trims the streaming pool during spikes, then recovers smoothly once headroom returns.
- **Ray-tracing BLAS slab defragmentation (`VICTORY_VK_RT_DEFRAG`, on by default):** Fixed synchronization and slab-selection stalls and enabled automatic compaction/defragmentation, reclaiming hundreds of MB of fragmented RT slabs after heavy scenes and cutscenes.
- **Sparse pool cold-block shrinking (`VICTORY_VK_SPARSE_SHRINK`, on by default):** Removed the 13 GB card cap so 16 GB+ GPUs actively return unused 4 MB sparse blocks to the driver under pressure.

#### Visual Quality & Shader Translator (`direct-spv-v15`)
- **Fixed white foliage / tree flicker on camera motion (`VICTORY_RAY_TILE_ROWS`, on by default):** Clamps out-of-bounds tile rows in the atmosphere ray-tile pass so 1080p internal rendering no longer overflows the tile list by 70–90 tiles/frame and bleeds previous-frame sky onto foliage.
- **Per-quad LOD fade (`VICTORY_VK_LOD_FADE`, on by default):** Implements hardware per-quad fade masks so LOD cross-fades no longer pop abruptly.
- **Wave & ray correctness:** Added `MaximallyReconvergesKHR` + idle-wave loop skips (`VICTORY_WAVE_IDLE_LOOPS`), NaN/infinity/inverted ray-range guards (`VICTORY_SHADER_RAY_GUARD`), 1/256 texel point-sample rounding (`VICTORY_SHADER_POINT_ROUND`), and opt-in ray-query loop capping (default loop limit remains `0`).
- **Opt-in road/texture pop-in fix (`VICTORY_HOOK_STREAM_LATE=1`, off by default):** Boosts the starved streaming thread after a 60 ms pass so roads and world geometry stay sharp during fast drives (trades FPS on 6-core CPUs; available as a toggle in the launcher).

#### Performance
- **2 MiB large pages for title memory pools (`VICTORY_TITLE_LARGE_PAGES`, on by default):** Honors 2 MiB large-page allocation requests instead of masking them down to 4 KiB, cutting TLB misses by 4.4× (requires Windows *"Lock pages in memory"* right; cleanly falls back to 4 KiB without it).
- **Lock-free non-Class-B descriptor `create_pin`:** Cuts descriptor creation CPU cost on the command-recorder threads by ~1/3 (`−1.3 thread-ms/frame`).
- **Direct Class C texture uploads (`VICTORY_VK_CLASS_C_DIRECT`, on by default):** Uploads per-frame arena textures directly via `bufferRowLength` instead of row-by-row staging (`366 → 33 µs` at House, `407 → 167 µs` in City Walk).
- **Fixed PGO profile matching (`cargo xtask pgo-check`):** Pinned internal library crate versions to `0.0.0`, matched release `--target x86_64-pc-windows-msvc`, verified all 13 library crates against a fresh `qfv.profdata`, and gated future releases on `pgo-check`.

#### Launcher & CI
- **2 MiB Large Pages status & one-click setup:** Displayed on the Play readiness checklist, Advanced Paths badges, and startup warning banner (matching Resizable BAR), with an elevated one-click *"Enable Large Pages (Admin)"* button in *Advanced → Performance*.
- **New Advanced toggles:** Opt-in *"Boost texture and road streaming"* (`VICTORY_HOOK_STREAM_LATE`) and *"Save GPU fault dump on crash"* (`VICTORY_VK_FAULT_DUMP`, with crash dialog pointing to the dump path).
- **Faster release CI:** Parallelized runtime and launcher builds alongside CI verification and dropped the unused `diag` archive.

### Benchmarks vs `v0.3.0`

Measured on Ryzen 5 5600X (6c/12t), 32 GB RAM, RTX 5070 Ti 16 GB (ReBAR on), 4K output (`3840×2160`), Hardware RT, 16× AF, `release-thin` PGO (`x86-64-v3`, `mimalloc`), `DEFAULT_LOOP_LIMIT=0`:

| Route / Scenario | Mode | `v0.3.0` | `v0.4.0` | Delta |
|---|---|---:|---:|---:|
| Static house scene (4 laps) | 4K DLSS Perf | 23.82 / 23.45 ms (42.0 fps) | **23.7 / 23.3 ms (42.2 fps)** | −0.15 ms p50 (+0.2 fps) |
| Static house scene (4 laps) | 4K DLSS Quality | — | **28.1 / 28.1 ms (35.5 fps)** | new baseline (p99 32.6 ms, max 38 ms) |
| City street walk (2 laps) | 4K DLSS Perf | 27.6 / 26.9 ms (36.3 fps) | **26.8 / 26.5 ms (37.4 fps)** | **−0.8 ms mean / −0.45 ms p50 (+1.1 fps)** *(−1.2 ms draw-adjusted)* |
| Daytime city drive (2 laps) | 4K DLSS Perf | — | **26.6 / 24.8 ms (37.7 fps)** | new baseline (0 frames >125 ms) |
| Indoor club walk (2 laps) | 4K DLSS Perf | — | **26.9 / 26.7 ms (37.2 fps)** | new baseline (p99 38.0 ms) |
| Cutscene under 2.5 GB VRAM pressure (heaviest 30 s) | 4K DLSS Perf | 98 ms (1,998 MB demoted) | **28 ms (573 MB demoted)** | **−70 ms (−71%, 3.5× faster)** |
| City under 3.5 GB VRAM spike (from 40 s in) | 4K DLSS Perf | 311 ms (2,424 MB demoted) | **177 ms (1,315 MB demoted)** | **−134 ms (−43%)** |

> **Upgrade note:** This release updates the shader translator (`direct-spv-v15` + ray-tile fix), so your first launch will perform a one-time shader pipeline re-warm.
