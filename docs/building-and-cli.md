# Building from Source, CLI & Diagnostics

Internal binary names (`victory.exe`, `victory-launcher.exe`), configuration
files (`victory.toml`), and environment variables (`VICTORY_*`) retain their
upstream names for compatibility.

## Prerequisites

- **Rust** pinned in `rust-toolchain.toml` (`x86_64-pc-windows-msvc`).
- The launcher (`apps/victory-launcher`) is a standalone workspace with its own
  `rust-toolchain.toml`.

## Building from source

```powershell
cargo xtask install-hooks                # asset-policy check on every commit
copy victory.example.toml victory.toml   # then set your paths (outside the repo)
cargo test --workspace                   # needs no external data
cargo run -p victory -- config           # check your paths
```

`victory.toml` is git-ignored. Its paths and the environment variables that
override them are listed in `victory.example.toml`. Every path must lie outside
the repository.

### Runtime & launcher builds

Vulkan is the sole backend and is enabled by default:

```powershell
# Runtime executable
cargo build --release -p victory
target\release\victory.exe run <dir>\<exe> --execute

# Precompile shaders from the command line while closed
target\release\victory.exe warm --vk

# GUI launcher (built from its own workspace directory)
cd apps\victory-launcher
cargo build --release
```

### Default directories

- **Data** (saves, settings, `crashes.log`): `%LOCALAPPDATA%\victory\data`
- **Cache** (translated shaders and pipeline caches): `%LOCALAPPDATA%\victory\cache`
- **Custom keyboard/mouse bindings**: place [`bindings.ini`](../bindings.ini)
  at `%LOCALAPPDATA%\victory\bindings.ini`, next to the executable, in the
  working directory, or specify a path via `VICTORY_MNK_BINDINGS`.

## Command-line reference

```text
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory lib-exports <import.lib> [--list]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--list] [--jobs N]
victory shaders [paths...] [--jobs N]   # pre-translate shaders into the Vulkan cache
victory run <exe> [--execute] [--unimplemented trap|zero] [--strict]
            [--console series-x|series-s] [-- <arguments>]
victory warm [--vk] [--out DIR] [--jobs N] [--dry-run] [...]
victory pads                            # inspect HID button numbers
victory config
```

Run `victory <command> --help` for every option.

### Build a local first-scene prewarm preset

With `RUST_LOG=info`, play through the first scene using a fresh QFV cache and
retain the console output. `New-StartupPreset.ps1` matches the first pipeline
binds in the log to that run's `pipelines/vk/vk-warm.txt`. Use the log from one
launch and the record from its fresh cache. The default cutoff is ten seconds
after the earliest sample over 3,000 draws per frame, an estimate of when the
scene starts rendering. Graphics records with the same shader stages may
include several pipeline states or attachment formats.

```powershell
.\scripts\New-StartupPreset.ps1 -Log D:\qfv-test\combined.log `
    -Record D:\qfv-test\cache\pipelines\vk\vk-warm.txt `
    -Output D:\qfv-test\first-scene.txt
$env:VICTORY_PREWARM_LIST = 'D:\qfv-test\first-scene.txt'
$env:VICTORY_PREWARM = 'compute'
```

Launch with those variables to use the generated list. Compare total time to
the same scene with separate fresh caches and matching settings. The preset
reflects that run and may miss pipelines from other saves or graphics settings.
Keep the input logs, pipeline records, and generated preset outside the repository.

## Display and output switches

Output sizes, black bars and the ultrawide patches are explained in [ultrawide.md](ultrawide.md), DLSS in [dlss.md](dlss.md).

| Variable | Default | Effect |
|----------|---------|--------|
| `VICTORY_OUTPUT=WxH` | 3840x2160 on Series X, 1920x1080 on Series S | The title's output size. |
| `VICTORY_RESOLUTION=WxH` | unset | The same, for bench kits; used where `VICTORY_OUTPUT` is unset. |
| `VICTORY_DISPLAY_MODE=WxH` | 3840x2160 | The display the console reports to the title. It does not change the output size. |
| `VICTORY_RENDER_SCALE=S` | 2/3 | The scene's size as a share of the output, 0.5 to 1.0. A scene above 2560x1440 needs more card memory ([why](ultrawide.md#render-scale-without-dlss)). |
| `VICTORY_LARGE_RENDER_POOLS=0` | on | Do not enlarge the title's render memory for a scene above 2560x1440 (render scale or DLAA). The scene is kept to 2560x1440 instead. |
| `VICTORY_FIT_BARS=0` | on | Stretch the picture to a window of another shape instead of adding black bars. |
| `VICTORY_ULTRAWIDE=0` | on | No change to the title's interface or cameras, and only its own five sizes. The memory is still sized for the output. |
| `VICTORY_ULTRAWIDE_UI=0` | on | Leave the interface at the title's own size. |
| `VICTORY_ULTRAWIDE_PROMPTS=0` | on | Leave button prompts stretched on wide outputs. |
| `VICTORY_ULTRAWIDE_LOADING_ART=0` | on | Zoom the loading art to fill a wide output, which cuts its top and bottom. |
| `VICTORY_ULTRAWIDE_SAFE_ZONE=F` | the output's shape | How far the title's safe zone setting goes sideways, 0.1 to 0.93. `0` keeps the title's own 0.93. |

## Input environment switches

| Variable | Effect |
|----------|--------|
| `VICTORY_DUALSENSE=0\|1` | Disable DualSense/DualShock HID support (`0`) or keep it enabled alongside XInput pads (`1`) |
| `VICTORY_HID_PADS=0` | Disable Stadia / HID pad support |
| `VICTORY_GENERIC_PADS=0` | Disable generic HID gamepad / joystick support |
| `VICTORY_PAD_BUTTONS=<map>` | Override button layout for generic HID controllers (inspect with `victory pads`) |
| `VICTORY_MNK=0` | Disable mouse-and-keyboard controller emulation |
| `VICTORY_MNK_BINDINGS=<path>` | Load a custom `bindings.ini` file |
| `VICTORY_PROMPTS=auto\|xbox\|playstation` | The button prompts the game shows. `auto` (the default) shows PlayStation ones if a DualShock 3, DualShock 4 or DualSense is connected when the game loads them, a few seconds after the start, and Xbox ones otherwise. They do not change during play. No game file is changed |

## Picture environment switches

| Variable | Effect |
|----------|--------|
| `VICTORY_PHOTO_BACK=0` | Do not copy the phone camera's picture back into the game's memory: its photos are then black. A list of `<width>x<height>f<DXGI format>` names other render targets to copy back (`1` or unset: `960x536f28`) |
| `VICTORY_PHOTO_SAVE=0` | Do not take the title's screenshots: the photo studio then says the photo could not be saved, as before. Unset or `1`: the frame is saved as a full-size PNG, named by the local time |
| `VICTORY_PHOTO_DIR=<folder>` | Where the photo studio's pictures go (unset: `Pictures\QFV` in the user's folder) |
| `VICTORY_GRAPHICS_PRESET=ps5-pro\|ps5-pro:med-stream\|ps5-pro:high-stream\|ps5\|stock\|0` | Opt-in engine graphics preset applied after the console preset deserializes (default off). `ps5-pro` / `ps5-pro:med-stream` applies the hardened PS5 Pro tiers (BVH Ultra, GI High, remaining core tiers High, texture streaming Medium, RT shadows clamped Low, char/vehicle textures kept at console Ultra) and enlarges the render target heap (3840 MiB floor) and alias pool (896 MiB floor). `ps5-pro:high-stream` raises texture streaming to High. `ps5` is an informational alias that keeps stock Series X tiers. |

## Diagnostics & debugging

A release build logs `info` and above and excludes debugging aids. Build the
`diag` profile to enable trace logging and diagnostic switches:

```powershell
cargo build --profile diag -p victory --features diagnostics   # target\diag\victory.exe
```

Common switches:

| Variable | Effect |
|----------|--------|
| `VICTORY_LOG=<target>=debug,...` | Debug and trace output (e.g. `VICTORY_LOG=victory_loader=trace,info`) |
| `VICTORY_VK_HW_RT=0\|1` | Toggle hardware ray tracing (enabled by default on supported GPUs) |
| `VICTORY_FRAME_LOG=1` | Say what each long frame was made of, every five seconds (diagnostics builds: on by default, `0` turns it off). `VICTORY_FRAME_LOG_SPARSE=0` asks the system for the process's times and memory at every frame, not only at a long one and four times a second |
| `VICTORY_STACKS=20,60` | Dump every thread's stack at those seconds |
| `VICTORY_WATCH=<rva>,...` | Log a `u32` at an RVA whenever it changes |
| `VICTORY_KEYS=30:Enter,35:X` | Press keys at those seconds, focused or not |
| `VICTORY_CRASH_SAVE=<rva>:<len>,...` | Save guest memory to the cache folder on a crash |
| `VICTORY_CAPTURE=<dir>` | Save presented frames (powers of two, or `VICTORY_CAPTURE_FRAMES=<list>`) |
| `VICTORY_DUMP_TARGETS=1` | With `VICTORY_CAPTURE`, save every render target of captured frames |
| `VICTORY_VK_VVL=1` | Khronos Vulkan validation layer (`VICTORY_VK_VVL_SYNC=1` and `VICTORY_VK_VVL_GPUAV=1` add extra checks) |
| `VICTORY_VK_FAULT_DUMP=<file>` | Where the driver's report of a GPU crash (device loss) is saved. On by default, in release builds too: `victory run --execute` and the launcher write `logs\vk-fault.bin` in the data directory. `0` turns it off |
| `VICTORY_SHADER_LOOP_LIMIT=<n>` | Stop translated shader loops after `n` iterations per lane, those of ray queries too (no limit unless set) |
| `VICTORY_SHADER_RECONVERGE=0` | Do not ask the driver to keep a pixel's helper lanes in loops that wait for the first lane (AMD's own driver is never asked: its compiler crashes on it) |
| `VICTORY_SHADER_POINT_ROUND=0` | Cut the coordinates of point samples in compute programs as the card does, instead of rounding them as the console does |
| `VICTORY_SHADER_RAY_GUARD=0` | Give ray queries rays that Vulkan has no meaning for (not a number, or between two ends the wrong way round) as they are; without it they miss |
| `VICTORY_SHADER_LDS_BOUNDS=0` | Skip bounds checks on dynamic LDS (`Workgroup` shared memory) accesses; on by default so out-of-bounds reads return `0` and out-of-bounds writes/atomics are dropped as on RDNA2 (statically in-bounds constant offsets pay zero overhead) |
| `VICTORY_WAVE_IDLE_LOOPS=0` | Let a console wave without a live lane into loops that only scalars end, where a wave64 program is run as two host waves |
| `VICTORY_VK_DRIVER_CACHE_RESET=0` | Keep an NVIDIA pipeline cache of 3.8 GB or more at startup (removed by default: past 4 GiB the driver finds no new pipeline in it) |
| `VICTORY_VK_SKIP_BAD=0` | Make the compute shaders that `victory warm` found to crash or hang this graphics driver (`pipelines\vk\warm-bad.txt` in the cache directory) all the same. By default the game leaves them out, and what they draw is missing |
| `VICTORY_VK_CLASS_C_GPU_DETILE=0` | Read tiled textures in the title's card memory (class C) back over PCIe and untile them on the CPU, as up to v0.4.1, not in a compute shader on the card. Much slower where CPU reads of card memory are slow (30–100 MB/s on some systems) |
| `VICTORY_VK_TEX_LAYOUT_MEMO=0` | Work a texture description's size and layouts out each time the game asks, not once |
| `VICTORY_VK_LOADED_MIPS_MAX_DIM=2048` | Raise the mip dimension cap for textures that arrive with all levels loaded, including loading artwork. Unset means inherit `VICTORY_VK_MIPS_MAX_DIM`. A higher cap can use more VRAM for whole-loaded textures. Streamed mip changes use the regular cap. |
| `VICTORY_VK_MIPS_ASYNC_RETIRE=0` | Give back what a released streamed texture held on the game's thread, not on `vk-mips-retire` |
| `VICTORY_VK_MIPS_BATCH_VIEWS=0` | Make the image views of a streamed texture as the game writes each one, not ahead with the image, and write a view again that already stands. The 10 s line counts both (`views_warmed=`, `views_stood=`) |
| `VICTORY_VK_MIPS_LATE_MIRROR=0` | Make the host descriptor of a streamed texture's view on the game's thread as the game writes the view, not on the descriptor sync's threads (what is left is made at the next submit, before its lists go to the card). The `mips times` line counts both (`late_mirror=`) |
| `VICTORY_VIEW_INDEX_HASH=0` | Find a view in the table of views in a sorted tree, not by hash |
| `VICTORY_VK_MIPS_TSC=0` | Time the parts of the texture hooks (the `mips times` line) by the system's clock, not by the processor's time stamp counter |
| `VICTORY_VK_PIPE_ASYNC_READ=0` | Read the SPIR-V that a pipeline's first draw needs on the thread that records the draw, not on four reader threads of the compile pool. The `vk kept SPIR-V` line has the files that recording threads read (`recorder_fs_reads=`) and the waits for the readers (`word_waits=`, `word_waits_ms=`) |
| `VICTORY_VK_LOD_FADE=0` | Draw objects whole while the title fades them between levels of detail |
| `VICTORY_VK_WEAK_UNION=0` | Back a page that several textures share in the sparse pool too |
| `VICTORY_VK_SPARSE_IDLE_PCT=<percent>` | From this fill of the card's budget (80), pages idle for 600 frames (`VICTORY_VK_RECLAIM_EARLY_FRAMES`) leave the sparse pool before it grows; `0`: only from 90 % |
| `VICTORY_VK_RECLAIM_FRAME_PAGES=<pages>` | Most cold pages a frame takes from the sparse pool (128) while it has enough free ones and the card is under 88 % of its budget; `0`: a chunk a release |
| `VICTORY_VK_SPARSE_HOLD_SPLIT=0` | Unbind given-up pages together with binds that a batch waits for, not in short flushes behind them |
| `VICTORY_VK_SPARSE_HOLD_BATCH_MB=<MB>` | Freed memory that is worth a flush of its own to unbind (32; less when the pool or the card is short of memory); `0`: every few frames |
| `VICTORY_VK_SPARSE_REMAP_EXACT_WAIT=0` | A page that the title replaced waits for every view and descriptor that covers it, not only for work that names it |
| `VICTORY_VK_SPARSE_STRONG_MAX_MB=<MB>` | A range longer than this (16) that a list names does not make a page that the title replaced wait: it is a view without a size of its own; `0`: every named range does |
| `VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD=0` | A root SRV in no buffer that QFV knows, named to the end of its 4 MiB cell, makes a page that the title replaced wait anywhere in that range, not only at its start |
| `VICTORY_VK_SPARSE_SRV_UNKNOWN_EXACT_KB=<KB>` | How much of the start of such a view a replaced page waits for (64) |
| `VICTORY_VK_SPARSE_DEFER=1` | Send a sparse bind only with the first release that can reach its page (off: it cost more preparation than it saved in flushes) |
| `VICTORY_VK_SPARSE_SPLIT_WAIT=1` | Send a long flush of sparse binds in two: first the pages that nothing reads any more, then the others (off: remaps took longer) |
| `VICTORY_VK_DESC_CEILING=0` | Let a thread below the title's job threads keep its priority while it holds a lock that the descriptor sync takes |
| `VICTORY_VK_SYNC_CALLER_CEILING=0` | Leave the submitting thread at its own priority during the descriptor sync |
| `VICTORY_VK_REV_SHARD_PI=0` | Do not raise a thread that holds a lock of the descriptors' reverse map while the descriptor sync waits for it. `vk rev shard` counts the raises |
| `VICTORY_VK_SYNC_PIECE_KB=n` | The descriptor sync shares its work between threads by `n` KB of records (4 to 64, 8 by default; `64` or `0`: by whole 64 KB pages, as before) |
| `VICTORY_VK_SYNC_PULL=0` | A thread of the descriptor sync claims four pieces at once, not each when it begins it |
| `VICTORY_VK_SYNC_TAIL_SPIN_US=n` | How long the submitting thread looks for the background sync's last piece before it sleeps (30 by default, `0`: not at all) |
| `VICTORY_VK_SYNC_BG_EAGER=0` | The background sync keeps its 1 ms between two looks at the ring also after a take of 512 KB or more |
| `VICTORY_VK_BIND_UNKNOWN=0` | A shader stage with a root view in no known title buffer is bound again at every draw or dispatch |
| `VICTORY_VK_ROOT_HOMES=0` | Look every root view, vertex and index buffer up in the whole address table |
| `VICTORY_VK_REC_TALLY=0` | One set of the recorder's barrier and pass counters for all recording threads |
| `VICTORY_VK_REC_LEAN=0` | The recorder looks at every part of a pipeline and at the whole push block at each draw and dispatch, and binds all vertex buffers again when one changed |
| `VICTORY_VK_STAGE_PLAN=0` | Each bind of a shader stage reads the pipeline, its shader and the shader's facts, not a list of the stage's root words and views that all shaders with the same one share |
| `VICTORY_VK_DRAW_FACTS_KEPT=0` | Work out what the draws ask of a pipeline, and its stage plans, once in every recording that uses it, not once with the pipeline |
| `VICTORY_VK_BARRIER_LIST_FAST=0` | Open and close a command list that holds only barriers like any other, with a new recorder and a look for everything else a list can hold |
| `VICTORY_DESC_RING_NATIVE=0` | Let the game's own code fill its graphics descriptor tables, behind a hook that notes the pages. Else QFV does both in one walk (build 1.0.2.1 only). `verify` runs the game's code beside it and compares every table and view: `mismatched=` and `mismatched_views=` must stay 0 |
| `VICTORY_VK_TIC_SPIN=0` | A recording thread that finds the lock of the texture header flush held sleeps at once, not after looking again for up to 20 µs |
| `VICTORY_SHARED_TABLE_WAIT=0` | A thread that waits for another to fill a descriptor table they share yields, then sleeps 100 µs at a time. Else it sleeps until it is woken |
| `VICTORY_VK_RING_KICK_ECL=0` | The ring's write watch is asked for a flush once its descriptor sync is done, not when it begins |
| `VICTORY_VK_RING_WW_UNLOCKED=0` | `vk-ring-ww` holds the lock of the ring's dirty pages while it asks the write watch |
| `VICTORY_VK_RING_WW_COALESCE=0` | Ask the ring's write watch for every flush, also when the card is far ahead and the next flush will likely share the release. The ring's line counts them (`left=`: left to the next flush, `left_asked=`: asked for by the release after all) |
| `VICTORY_VK_ARENA_RELEASE_EVERY=<n>` | A command pool gives its memory back on every `n`th reuse (256); `0`: on every 8th and after each large recording, as before. `vk cmd arenas` counts both kinds (`w22a_kept_resets=`, `release_resets=`, `reset_ms=plain:/release:`) and the calls that memory is kept for (`kept_calls=`) |
| `VICTORY_VK_ARENA_KEPT_CALLS=<n>` | How many thousands (of 1,024) of recorded calls all command pools together keep memory for (768, some 384 MB; 4096 at most); `256`: the bound before. Past it a pool gives its memory back after each large recording |
| `VICTORY_VK_ARENA_WAKE_TRIM=0` | Wake the thread that resets command pools at each one that comes back, not only while it sleeps and fewer than 4 are ready or 8 wait |
| `VICTORY_VK_SIGNAL_FOLD=0` | Each signal of the game's gets a command buffer and submit info of its own. Else signals in a row share one, with the barriers around them |
| `VICTORY_VK_SKIP_EMPTY_PRELUDE=0` | Submit a prelude also when nothing was recorded into it, and let the queues wait for it |
| `VICTORY_VK_BUSY_STAMPS_SAMPLE=<n>` | Stamp one frame in `n` for the card's executing time (16); `1`: every frame, `0`: none |
| `VICTORY_VK_TEX_SAFE_COPY=0` | Ask whether the pages of a small texture (256 KiB at most) in the game's heap are there before the CPU detiles it. Else its bytes are copied by a routine that stops at a missing page, and only a copy cut short asks |
| `VICTORY_VK_TABLE_UAV_MEMO=0` | Read and plan every view of a dispatch's UAV tables anew. Else each recording thread keeps what a view's record names |
| `VICTORY_VK_TABLE_UAV_ENTRIES=0` | Read a view anew also where its record names an entry of the views' table (a view at a texture handle), as for nearly every texture the game writes. Else a thread keeps what it names while the entry has its generation (needs `VICTORY_VK_TABLE_UAV_MEMO`) |
| `VICTORY_VK_DISPATCH_FACTS=0` | Look what a dispatch asks of its pipeline up in the pipeline, its shader and the shader's facts each time. Else it is kept with the pipeline, and in each recording beside the resolved one |
| `VICTORY_VK_TARGET_IDS=0` | Look every pipeline up again after each call that sets render targets. Else targets of the same formats and sample count share a number in a recording, and a pipeline is looked up again only when that changes |
| `VICTORY_VK_OVERLAY_FAST=0` | With HDR, convert and write every texel of the overlay at each present, not only the rows that changed |
| `VICTORY_DESC_MARK_LAZY=0` | Mark the page of each descriptor table and view with a locked add, also when its mark is there already |
| `VICTORY_DESC_FREELIST_BATCH=0` | Put each freed descriptor slot aside at once, under a priority raise of its own. Else they gather, and one push in 32 does it for all of them |
| `VICTORY_DSP_TIERED=0` | Convolve long impulse responses (reverbs) in short partitions only, not in partitions of two lengths |
| `VICTORY_XMA_SIMD=0` | Decode XMA audio with the plain transform, not the one that works in lanes. Both give the same samples |
| `VICTORY_APU_QUICK=0` | Give a worker every Opus packet, also those that the decode cache holds, and make a stream's decoder with the stream, not when it first decodes |
| `VICTORY_VK_VALUE_BARRIER_AFTER=0` | Put a barrier of the game's that flushes queued value writes ahead of them, not behind them in one with the barrier that shows them to their readers |
| `VICTORY_VK_QSUB_REGROUP=0` | Only submissions queued right behind each other for one queue share a `vkQueueSubmit2`; else one joins from behind work for other queues that it does not depend on. `vk submit split` counts them (`qsub_async=... passed=`, the calls: `submits=`) |
| `VICTORY_VK_ARCH_A_LEAN=0` | The card's descriptor writer decodes every record of a page, not only those with something to do, and looks for the class of each in all its cases |
| `VICTORY_VK_XLAT_WRAP_EARLY=0` | A batch of records for that writer also begins on the last few runs of its staging ring; what finds no room there is translated on the CPU (`x_no_room=`, `fallback=` of the `vk true-arch-a` line). Else it begins at the ring's front when there is more room |
| `VICTORY_VK_COMMIT_RESIDENT=0` | Ask `VirtualQuery` whether the memory of a texture outside the title's known allocations is committed, not first whether its own pages are in the working set. `vk commit checks of untracked memory` counts both (`resident=`, `queried=`) |
| `VICTORY_VK_PRESENT_DEEP=0` | Keep two swapchain images acquired ahead of their flips in every present mode, and let a flip without one wait for all presents before it. Else, without vsync and frame generation, four are kept (8 images in all where the surface's minimum is 2: 64 MB more of the card's memory at 4K), and a flip without one acquires its own between two presents |
| `VICTORY_VK_SPARE_IMAGES=<n>` | At most `n` swapchain images acquired ahead of their flips (1 to 4, and 1 or 2 with vsync, frame generation or `VICTORY_VK_PRESENT_DEEP=0`), where the swapchain has that many. Each takes 32 MB of the card's memory at 4K |
| `VICTORY_VK_RECLAIM_REST=0` | A scan for cold pages that found few of those it was asked for is made again after 250 ms, not after a second (with the card over the pool's ceiling or 95 % of its budget it is always 250) |
| `VICTORY_TITLE_WAITS=0` | Leave the game's own waits (`WaitForSingleObject`, `Sleep`, ...) out of the card timeline (`title:wait_obj`, `wait_multi`, `wait_addr`, `sleep`; `asleep on:`). They are timed only while a timeline is asked for |
| `VICTORY_VK_BIND_EARLY=0` | Send a release's sparse binds after its hashes and copies, not before |
| `VICTORY_VK_SPARSE_EXTENTS=0` | Back a large burst of new pages (32 or more) from the holes of the fullest blocks first, not from the longest free stretches. The time a sparse bind takes grows with its runs. The log sorts binds by them (`sparse_flush[...]`: `land_by_runs=[<class>:<binds>/<mean ms>/<longest ms>/<mean runs>/<mean pages>/<mean rows of addresses>]`) |
| `VICTORY_VK_SPARSE_RECLAIM_EXTENTS=0` | Lay the new pages of a release over the longest free stretches one after the other, not each row of addresses into the shortest free stretch that holds it. A sparse bind has at least as many runs as rows (the last field of `land_by_runs=`) |
| `VICTORY_VK_FILL_LANE=0` | Fill large bursts of new pages (64 or more) in the prelude, after their sparse bind has landed, not on the ring copy's queue while it lands |
| `VICTORY_VK_SPARSE_SPARES=<blocks>` | Blocks of the sparse pool made ahead of need on a thread of their own (16; none from `VICTORY_VK_SPARSE_SPARES_SHORT_PM` per mille of the budget, default 950); `0`: each in the release that needs it |
| `VICTORY_VK_SPARSE_SPARES_SHORT_PM=<pm>` | Device VRAM fill per mille (1–1000, default 950) at which pre-allocated sparse spare blocks stop being kept |
| `VICTORY_VK_ARM_HELP=0` | Only the `vk-arm` helper sets a release's write guards; the submit thread and the copy pool wait for it |
| `VICTORY_VK_ARM_COALESCE=0` | Set the write guards of new pages 8 at a time in the order they were backed, not a run of up to 64 at once |
| `VICTORY_VK_PREARM_DSTORAGE=0` | Set the write guards of streamed pages only when a release backs them, not on the DirectStorage worker that filled them. The `dstorage: last` line counts them (`ds_prearm=[...]`: `os` system calls, `skipped` views guarded already, `unbacked_faults` pages the game wrote before the card had them, `cooled` pages left out for that) |
| `VICTORY_VK_PREARM_NEW_VIEW=0` | Do not guard a new view of such a page when it is mapped |
| `VICTORY_MEM_PROTECT_CEILING=0` | Do not raise the threads that hold the memory engine's and the page table's locks (`VICTORY_LOCK_CEILING=0` turns off this and every other such raise) |
| `VICTORY_MEM_GUARD_SLAB=0` | Keep the entries of the write guards' table in the hash map itself, which moves them all as it grows, not in chunks that stay where they are |
| `VICTORY_TITLE_LARGE_PAGES_EARLY=0` | Make each of the game's memory pools in 2 MiB pages when the game asks for it, not all at its first reservation. Later there may not be enough unbroken memory left (`VICTORY_TITLE_LARGE_PAGES=0`: no 2 MiB pages for the game's pools) |
| `VICTORY_VK_ARCH_A_AVX2=0` | Copy the records of a page for that writer first and sort them after, not both in one pass |
| `VICTORY_VK_STAGE_CARVE=0` | A staging piece of its own for each run of bytes a release uploads |
| `VICTORY_VK_STAGING_SPARE=0` | Make a staging slab only when an upload finds the others full |
| `VICTORY_VK_STAGING_SPARE_ASIDE=0` | Make the spare staging slab on the submit watcher, from half a slab free, and not while the PC is short of memory |
| `VICTORY_VK_HOT_EARLY=0` | Hash the often-written pages after the ring's copy is sent, not beside it |
| `VICTORY_MEM_NAME_COVER=0` | Name every range of a release's lists, also those inside a wide one named before |
| `VICTORY_MEM_TAKE_DENSE=0` | Look a named page's backing up by the page, not by its address |
| `VICTORY_MEM_ARM_WALK=0` | Look the pages that a release guards up one at a time, and the often-written ones again for the next release's list |
| `VICTORY_DLSS_RR_RAW=1` | Beer RR raw RT reflections (default off; requires `VICTORY_DLSS=1` and `VICTORY_DLSS_RR=1`). Traces reflections at full render resolution without the title's spatial filter, temporal history, or screen-space fallback so DLSS Ray Reconstruction denoises them directly (higher GPU and VRAM cost). Reverts cleanly to title filtering if RR stands down or is turned off. Ported from Bedrock `420813ba6` / `larp-more-better` v0.8.1 (GPL-3.0-or-later) |
| `VICTORY_MEM_HOT_AGE_WIDE=0` | Age the often-written 4 KiB units one at a time, not those of a page together |
| `VICTORY_MEM_HOT_MERGE=0` | Sort the whole list of often-written pages again whenever a page joins it, not merge the new ones in |
| `VICTORY_MEM_CLAIM_MERGE=0` | Search a claim's pages once for every often-written run, not walk both lists together |
| `VICTORY_VK_STAMP_AFTER_SUBMIT=0` | Note what each batch reads right after it is handed out, not once the whole group is |
| `VICTORY_VK_STAMP_MANY=0` | Note it a range at a time, not in one pass |
| `VICTORY_VK_STAMP_LAST=0` | Note what a list split over several batches reads with each of them, not only with the last one on its queue |
| `VICTORY_VK_FILL_BESIDE=0` | Copy a release's new pages before its other bytes are hashed and copied, not meanwhile |
| `VICTORY_VK_RING_OVERLAP=1` | Begin a release's memory work while the descriptor ring's write watch is still asked, and send the ring's copy from between two steps of it (off: the copy went out later, and the card waited for it more often) |
| `VICTORY_VK_SCRATCH_AHEAD=0` | Reset the submitter's command pools as they are taken, not ahead on the `vk-scratch` thread |
| `VICTORY_MAP_CUTS=0` | Commit the pages of every new view of game memory, committed already or not |
| `VICTORY_ALIAS_CUTS=0` | Commit a page of game memory again through QFV's own view of it, though the game's mapping has done it, and the other way round |
| `VICTORY_DSTORAGE_LATE_PRIO=2` | Run the storage workers for reads that have waited too long at the level of the game's recording and job threads, as in v0.4.1, not one below (`1`, the default; `0`: normal). `VICTORY_BENCH_AB` flips between 1 (on) and 2 (off). The `dstorage: last` line has it (`late_prio=`) |
| `VICTORY_DSTORAGE_LATE_URGENT=0` | Keep the late storage workers at `VICTORY_DSTORAGE_LATE_PRIO` (`+1`) even past 250 / 500 ms instead of escalating workers 2–3 and >=250 ms head-of-line rescues to `THREAD_PRIORITY_HIGHEST` (`+2`) |
| `VICTORY_DSTORAGE_RING_FIFO=0` | Schedule real-time (`priority=2`) DirectStorage queues round-robin by bytes started instead of FIFO by submission order with polled-status (`asked_for`) priority |
| `VICTORY_DSTORAGE_INFLATE_CACHE=0` | Disable the bounded in-memory CLOCK cache of inflated zlib DirectStorage blocks (default 192 MiB; `VICTORY_DSTORAGE_INFLATE_CACHE_MB=<N>` sets the budget up to 1024 MiB) |
| `VICTORY_DSTORAGE_IO_WAIT_PENDING=0` | Let a storage worker steal a pending read from `io_batch` and fall back to a buffered `ReadFile` instead of promoting it to `io_batch`'s urgent unbuffered queue (off by default: stealing mixes buffered and unbuffered I/O on the same archive and collapses SSD throughput) |
| `VICTORY_DSTORAGE_HOL_RESCUE=0` | Leave `below_normal` storage workers at their base priority during `settle()` and when a running read exceeds 80 ms, instead of lifting them to `dstorage late`'s level to prevent head-of-line queue starvation |
| `VICTORY_VK_CPU_WATCH_FAST_EMPTY=0` | Acquire the `cpu_watch` write-guard mutex even when the lock-free pending-writes counter is zero (on by default: avoids `sync_heaps` stalls behind write-faulting threads when no watched page was dirtied) |
| `VICTORY_VK_IMG_BOOK_CEILING=0` | Do not raise lower-priority threads to `TIME_CRITICAL` while holding the `arch_a` image-book lock |
| `VICTORY_VK_SPIRV_MEM_MB=<mb>` | Budget (MiB, default 640) for background LZ4-compressed SPIR-V stages kept in RAM (`vk-spirv-zip` thread at `BELOW_NORMAL`), avoiding disk reloads and inline `pipe_on_frame_ms` stalls |
| `VICTORY_VK_PIPE_URGENT_PRIO=<prio>` | Thread priority for `vk-pipeline-urgent` and `vk-pipeline-read` (default `2`, `HIGHEST`; `0`: `NORMAL`) |
| `VICTORY_VK_PRESENT_AHEAD_CAP=0` | Allow `Swapchain::present_ahead` to climb to `self.spares` (4) while spares exist and drop to 2 when they drain, instead of holding it steady at 2 (`FEW`) to avoid `handoff_ms` brake slams |
| `VICTORY_VK_STAGING_UP_FLOOR=<slabs>` | Minimum `Direction::Up` staging slabs kept when free physical RAM is above the pressure mark (default 4 = 256 MiB; falls back to 2 under acute physical-RAM pressure) |
| `VICTORY_VK_MIPS_SCOPED_CEILING=0` | Run `vk-mips` permanently at `TIME_CRITICAL` instead of `ABOVE_NORMAL` (+1) with a scoped `TIME_CRITICAL` ceiling around its shared locks only |
| `VICTORY_HOOK_STREAM_LATE=1` | Give the game's streaming thread a processor in short bursts while it is late and starved (off by default). `VICTORY_HOOK_STREAM_LATE_MS` (80), `_PRIO` (2), `_BURST_MS` (12), `_COOLDOWN_MS` (24) and `_STARVE_PCT` (30) tune it, and `VICTORY_HOOK_STREAM_LATE_SMART=0` is v0.4.1's way: [title-hooks.md](title-hooks.md#streaming-textures-and-world-in-time) |
| `VICTORY_TITLE_PHASE_ORDER=0` | Let the game's recording threads take its render phases in the order they are queued, not the longest first: [title-hooks.md](title-hooks.md#the-order-of-the-render-phases). `VICTORY_BENCH_AB` flips it. The `phase_order:` line of the log says how long a frame's recording took |
| `VICTORY_TITLE_ASYNC_COMPUTE_MASK=0x<hex>` | The passes that the game sends to its asynchronous compute queue, a bit for each (unset: the game's own, `0xDE4F`; `0x0`: none) |
| `VICTORY_PENG_CPU=0` | Turn off all PengVIn 0.3.1 / Bedrock `420813ba` title binary CPU patches (default on). Individual sub-patches can be disabled with `VICTORY_PENG_STREAM=0` (`vic_MarkStreamingBitRaw` test-before-lock and `tupdate_prefetch`), `VICTORY_PENG_WORKERS=0` (idle flag before both queue polls), `VICTORY_PENG_JOBS=0` (AVX2 `sphere_select` and `recycle_buckets`), `VICTORY_PENG_DEPS=0` (AVX2 job dependency bitplanes), `VICTORY_PENG_VISIBILITY=0` (AVX2 visibility select/scatter), `VICTORY_PENG_SIM=0` (batched simulation updates/links/ranges), and `VICTORY_PENG_WAKES=0` (chained worker waking; `VICTORY_PENG_WAKES_MAX`, default `2`) |
| `VICTORY_DSTORAGE_CEILING=0` | Leave a storage worker at its own low priority while it holds the lock that the game's requests need |
| `VICTORY_VK_MESH_TRIM=0` | Leave the mesh programs of depth and shadow passes with the outputs that only a pixel shader would read. `all`: take the unread ones out of the pipelines with a pixel shader too. The log counts them (`trimmed_pipelines=`), and a change of it makes the pipelines concerned anew |
| `VICTORY_VK_W30_BDA_GROUP=0` | Ask for each 32-bit word that a shader reads through a root view's address whether it is inside the view, not once for the words of a row. The values are the same. The log counts the shaders changed (`vk bda_group`: `modules=`, `groups=`, `loads_coalesced=`), and a change of it makes the pipelines concerned anew |
| `VICTORY_VK_SPARSE_COMPACT=0` | Do not move live pages out of thin blocks of the sparse pool when the card is nearly full |
| `VICTORY_VK_MID_VRAM=0` | Give a 16 GB card the buffer sizes of a larger one (`VICTORY_VK_ALIAS_HDR_ZERO_CLEAR` then is off too) |
| `VICTORY_VK_ALIAS_HDR_ZERO_CLEAR=0` | Keep the float HDR render targets off the shared target memory on cards of up to 17 GiB (16-bit float ones stay off it either way, unless `VICTORY_VK_ALIAS_EXCLUDE_HDR` says otherwise) |
| `VICTORY_SHADER_SSA_IR=0` | Leave shaders as the SPIR-V emitter writes them, without the optimizing passes; `=-need,-hoist` turns single passes off (`flow`, `choose`, `number`, `need`, `retype`, `hoist`, `dead`). Works in release builds too; the shader cache keeps both apart |
| `VICTORY_WAVE_LDS_SYNC=0` | Leave out the waits between the lanes of a console wave around thread-group memory, in groups that fit in one wave |
| `VICTORY_AUDIO_CAPTURE=<file.wav>` | Record audio output |
| `VICTORY_XMA_DUMP=<dir>` | Save the first 32 XMA voices' context and input |
| `VICTORY_BENCH=<route file>` | Scripted benchmark route with per-segment frame statistics. Leaves out `VICTORY_FIX_WEATHER`, `VICTORY_FIX_RAIN`, and `VICTORY_FIX_SEASON_SYNC` unless they are set to `1` |
| `VICTORY_FIX_HIGHLIGHT_MASKS=0` | Leave Series S highlight masks unwritten under the title's own upscaler (focus mode, throw arc, vehicle scan, shop weapons) |
| `VICTORY_FIX_WEATHER=0` | Leave a weather that a script forced and left behind as it is, and the title's faults on the way back to its schedule |
| `VICTORY_FIX_RAIN=0` | Leave the seasons' wet weathers without falling rain, as the title has them |
| `VICTORY_FIX_SEASON_SYNC=0` | Leave the weather's season as the save has it. On, it follows the story's chapter, and the next save keeps the new season even if the fix is switched off later |
| `VICTORY_FIX_RAIN_RANGE=0` | Let the rain's height map be read with the next frame's range (the ground fog can jump for a frame) |

Switches of the changes to the title's own code (for speed, for a card that is
full, to mend its own faults, and of its quality levels) are in
[title-hooks.md](title-hooks.md).

Most other switches are named and documented where the code reads them—search
for the `VICTORY_` prefix. Required Vulkan 1.4 device extensions are listed in
`WANTED` inside `crates/victory-vk/src/device.rs`.

## Testing the shader passes

`crates/victory-shader/src/ssa` optimizes every translated shader. After a
change there, besides the crate's tests:

```bash
# Made-up programs, before and after the passes, in the interpreter
SSA_PROGRAMS=0..3000 cargo test --release -p victory-shader --lib made_up_programs

# Wider ones: phis with jumbled edges, loops with many exits, masks, divisions
SSA_PROGRAMS=0..3000 cargo test --release -p victory-shader --lib wider_programs

# The same kind of programs on the card, against the interpreter
VICTORY_GPU_LOCK=1 SSA_PROGRAMS=0..3000 cargo test --release -p victory-shader --lib \
    vk_gpu_made_up -- --test-threads=1 --nocapture

# Real shaders (`.spv` files of your own; never commit them): sizes and pass
# times, equivalence, and the validation layer
export SSA_CORPUS=<dir>
cargo test --release -p victory-shader --lib ssa::corpus_tests::report -- --ignored --nocapture
cargo test --release -p victory-shader --lib ssa::corpus_tests::optimize -- --ignored --nocapture
VICTORY_GPU_LOCK=1 VICTORY_VK_VVL=1 cargo test --release -p victory-shader --lib \
    what_the_passes_make_is_valid -- --ignored --nocapture
```

`ssa::random::tests::smallest` finds the smallest made-up program that fails and
the passes it takes; `ssa::card::tests::vk_gpu_where_it_differs` finds the first
value a card has otherwise. `ssa::corpus_tests::lift` makes the `.spv` files from
shader containers.

## Hot-reloading the shader translator

Run a diagnostics build with the translator loaded as a DLL, then rebuild the
DLL and trigger a live reload without leaving a scene:

```powershell
cargo build --profile diag -p victory-shader-dll   # target\diag\victory_shader_dll.dll
$env:VICTORY_SHADER_DLL = "$PWD\target\diag\victory_shader_dll.dll"
$env:VICTORY_CACHE_DIR = "D:\scratch\cache"      # isolate changed translator entries from the shared cache
$env:VICTORY_CAPTURE = "D:\captures"
target\diag\victory.exe run <dir>\<exe> --execute

# After editing crates\victory-shader:
cargo build --profile diag -p victory-shader-dll
New-Item D:\captures\reload-shaders              # Git Bash: touch /d/captures/reload-shaders
```

On the next present the DLL is reloaded and translated shaders and host
pipelines are rebuilt on next use. Each reload logs one line with the DLL hash
and fingerprint. A DLL built against a mismatched `ABI_VERSION` (in
`victory-shader-abi`) is refused and the active DLL remains loaded. The trigger
file is watched in `VICTORY_CAPTURE`, or next to the DLL if `VICTORY_CAPTURE`
is unset.
