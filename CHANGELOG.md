# Changelog

All notable changes to QFV are documented in this file.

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
