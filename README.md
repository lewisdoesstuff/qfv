# QFV (quite-fast-victory)

QFV (*quite-fast-victory*) is a pure-Vulkan Windows runtime for Xbox Series X|S
software, forked from [VIctory](https://github.com/Marvisak/VIctory). The
legacy Direct3D 12 host backend has been dropped in favor of a native Vulkan
renderer, direct SPIR-V shader translation, hardware ray tracing, and a shared
memory engine built for high frame rates and low stutter.

For everyday use, start **`victory-launcher.exe`** to select your content
folder, pick a graphics preset (or enable NVIDIA DLSS Super Resolution), warm
your shader cache, and launch without touching a command line. Internal binary
names (`victory.exe`), config files (`victory.toml`), and environment variables
(`VICTORY_*`) keep their upstream names for compatibility.

**This repository contains no proprietary software, code, or assets.** You must
supply your own files. This project is not affiliated with or endorsed by any
platform holder, developer, or publisher. See
[docs/asset-policy.md](docs/asset-policy.md).

## Visual fidelity

Performance in QFV comes from the Vulkan backend, direct SPIR-V translation,
memory engine, and submission pipeline, not from cutting visual quality behind
the scenes. By default, QFV does **not**:

- replace console shaders with simplified or hand-written substitutes;
- lower texture resolution, mip levels, draw distance (LOD), or render scale
  below the console profile unless you explicitly change them in the launcher or
  configuration;
- strip post-processing, lighting, shadows, or ray-tracing effects; or
- silently downgrade shader precision with 16-bit or fast-math shortcuts.

## Quick start (Launcher)

1. Run **`victory-launcher.exe`** (next to `victory.exe`).
2. Under **Advanced**, select your content folder. Cache and data folders can
   be left blank to use the defaults under `%LOCALAPPDATA%\victory`.
3. Under **Graphics** and **Display**, pick a graphics preset and display
   options. If you have an NVIDIA RTX GPU and want DLSS, select **NVIDIA DLSS
   Super Resolution** under **Display** and click **Download NVIDIA DLSS SDK**
   (see [docs/dlss.md](docs/dlss.md)).
4. Click **Launch**. With **Warm shaders before launch** enabled, QFV
   automatically precompiles shaders on first run (or after a driver or
   settings change) before starting.

## Status

QFV is a work in progress on Windows.

| Area | State |
|------|-------|
| Graphics backend | **Vulkan only.** The Direct3D 12 host backend has been removed. Vulkan handles memory, descriptors, textures, submission, presentation, and ray tracing natively. |
| Shaders | Console GFX10 shaders translate directly to SPIR-V and cache on disk. The launcher and `victory warm --vk` precompile pipelines ahead of time to avoid runtime stutter. |
| Ray tracing | Hardware ray tracing (`VICTORY_VK_HW_RT=1`, enabled by default on supported GPUs) handles indirect lighting and shadows. |
| Upscaling | Built-in TAAU works on all GPUs; optional NVIDIA DLSS Super Resolution (including DLAA) is available on RTX GPUs via NVIDIA's Streamline SDK. See [docs/dlss.md](docs/dlss.md). |
| Loader, runtime services, saves, input, audio | Working: executable loading, saves, audio, XInput, PlayStation/HID controllers, and keyboard + mouse. |
| Series S mode | Selectable in the launcher or with `--console series-s`. |

Known notes:

- Enable **Resizable BAR** and **Above 4G Decoding** in BIOS/UEFI. The launcher
  checks this at startup; without it, CPU-visible VRAM is limited to 256 MiB
  and performance or memory headroom suffers.
- Memory use is high in both system RAM and VRAM. Several GiB of free Windows
  commit are needed at startup (check **Committed** under **Task Manager →
  Performance → Memory**; Windows error 1455 in `crashes.log` means the paging
  file is too small).

## Requirements

- Windows 10 or 11 (x64) with an AVX2-capable CPU.
- A Vulkan 1.4-capable GPU and driver offering the extensions listed in
  `WANTED` in `crates/victory-vk/src/device.rs` (descriptor buffer, mesh
  shaders, ray query and acceleration structures, graphics pipeline libraries,
  and others).
- To build from source: Rust, pinned in `rust-toolchain.toml` (target
  `x86_64-pc-windows-msvc`).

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

### Build and run

Vulkan is the sole backend and is enabled by default:

```powershell
cargo build --release -p victory
target\release\victory.exe run <dir>\<exe> --execute
```

The launcher is a workspace of its own (`apps/victory-launcher`, with its own
toolchain file), so it is built from its folder:

```powershell
cd apps\victory-launcher
cargo build --release
```

Precompile shaders from the command line while closed:

```powershell
target\release\victory.exe warm --vk
```

Saves, settings, and `crashes.log` live under the data folder (default
`%LOCALAPPDATA%\victory\data`). Derived data (translated shaders and pipeline
caches) lives under the cache folder (default `%LOCALAPPDATA%\victory\cache`).

### Input

XInput pads work, and so do pads XInput does not list, read from HID in the
slots XInput leaves free: PlayStation DualShock 4, DualSense and DualSense
Edge (USB or Bluetooth, with rumble; `VICTORY_DUALSENSE=0` off, `=1` beside
XInput pads), Stadia controllers (`VICTORY_HID_PADS=0` off), and any other HID
gamepad or joystick ("PC Controller", Switch Pro over Bluetooth; `victory
pads` shows the button numbers a pad sends, `VICTORY_PAD_BUTTONS` sets its
layout, `VICTORY_GENERIC_PADS=0` off). While no pad is connected, the keyboard
acts as one when the window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

A left click in the window captures the mouse for look (the right stick; left
button = right trigger, right button = left trigger, middle = stick click);
F10, Alt+Tab or Alt+Enter let go (`VICTORY_MNK=0` off). To bind your own keys,
mouse buttons and the wheel, and set the look's sensitivity, copy
[`bindings.ini`](bindings.ini) to
`%LOCALAPPDATA%\victory\bindings.ini` (or next to the exe, or the working
directory, or name it with `VICTORY_MNK_BINDINGS`) and edit it while closed. Without the file nothing changes; a file that does not parse is
logged and left out.

## Commands

```
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory lib-exports <import.lib> [--list]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--validate] [--pipelines] [--list] [--jobs N]
victory shaders [paths...] [--jobs N]   # pre-translate shaders into the Vulkan cache
victory dxilq [...]                     # DXIL quality of a sample
victory run <exe> [--execute] [--unimplemented trap|zero] [--strict]
            [--console series-x|series-s] [-- <arguments>]
victory warm [--vk] [--out DIR] [--jobs N] [--dry-run] [...]
victory library info|split|retire|bench
victory config
```

Run `victory <command> --help` for every option.

Logging: `VICTORY_LOG=victory_loader=trace,info`. A release build logs info and
above; debug and trace output need a diagnostics build.

## Debugging

A release build has no debugging aids. Build them in with the `diag` profile:

```powershell
cargo build --profile diag -p victory --features diagnostics   # target\diag\victory.exe
```

Some of the switches it enables:

| Variable | Effect |
|----------|--------|
| `VICTORY_LOG=<target>=debug,...` | debug and trace output |
| `VICTORY_STACKS=20,60` | every thread's stack at those seconds |
| `VICTORY_WATCH=<rva>,...` | logs a `u32` at an RVA when it changes |
| `VICTORY_KEYS=30:Enter,35:X` | presses keys at those seconds, focus or not |
| `VICTORY_CRASH_SAVE=<rva>:<len>,...` | saves guest memory to the cache folder on a crash |
| `VICTORY_CAPTURE=<dir>` | saves presented frames (powers of two, or `VICTORY_CAPTURE_FRAMES=<list>`) |
| `VICTORY_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `VICTORY_SHOT=<dir>` | frame shot: every command of one frame, with timestamps and pictures of the textures |
| `VICTORY_VK_VVL=1` | Khronos validation layer (Vulkan); `VICTORY_VK_VVL_SYNC=1` and `VICTORY_VK_VVL_GPUAV=1` add more checks |
| `VICTORY_GPU_TIMING=1` | each list of a submission runs and is timed on its own |
| `VICTORY_SKIP_PIPELINES=<hash>,...` | omits draws and dispatches whose pipeline contains a listed 16-digit shader hash |
| `VICTORY_SHADER_LOOP_LIMIT=<n>` | translated shader loops stop after `n` iterations per lane |
| `VICTORY_AUDIO_CAPTURE=<file.wav>` | records audio output |
| `VICTORY_XMA_DUMP=<dir>` | saves the first 32 XMA voices' context and input |
| `VICTORY_RENDERDOC=<dll>` | loads RenderDoc into the process |
| `VICTORY_BENCH=<route file>` | benchmark: a scripted route and per-segment frame statistics |

Most other switches are named and described where the code reads them. Search
for the `VICTORY_` name.

### Working on the shader translator without leaving a scene

Run a diagnostics build with the translator as a DLL, then rebuild the DLL and
ask the running process to reload it:

```powershell
cargo build --profile diag -p victory-shader-dll   # target\diag\victory_shader_dll.dll
$env:VICTORY_SHADER_DLL = "$PWD\target\diag\victory_shader_dll.dll"
$env:VICTORY_CACHE_DIR = "D:\scratch\cache"      # not the shared cache: a changed translator's entries go here
$env:VICTORY_CAPTURE = "D:\captures"
target\diag\victory.exe run <dir>\<exe> --execute
# edit crates\victory-shader, then:
cargo build --profile diag -p victory-shader-dll
New-Item D:\captures\reload-shaders              # Git Bash: touch /d/captures/reload-shaders
```

At the next present the DLL is loaded again, and every translation and host
pipeline is made again on next use. The log has one line per reload, with the
DLL's hash and fingerprint. A DLL built from another revision of the interface
(`ABI_VERSION` in `victory-shader-abi`) is refused, and the one in use stays.
The file goes in the `VICTORY_CAPTURE` folder, or the DLL's folder when none is
set.

## Documentation

- [docs/dlss.md](docs/dlss.md): NVIDIA DLSS Super Resolution setup and switches.
- [docs/ultrawide.md](docs/ultrawide.md): ultrawide (`21:9`, `32:9`) aspect-ratio support and switches.
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be stored
  in the repository, and how that is enforced.

Press **`F1`** in-game to open the live settings overlay (DLSS Super
Resolution / Ray Reconstruction / Frame Generation, VSync, FPS limit, HDR paper
white, overlay, input, and graphics settings).

## Credits

Everything below is taken from this repository: its manifests, source comments
and licence notices. Where code was ported, the source file says so. Commit
hashes in those comments identify the exact revisions.

### Base project

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors is the base of everything here. Licensed GPL-3.0-or-later, as is
  this fork. Several upstream pull requests were ported by hand, among them
  #3635 (thread affinity, by TG0000), #2427 (parallel DirectStorage reads, by
  imjustprism), #1924 (merged geometry stages: wbkepler's #1399, rebased by
  slatefield, with molodayamama's fix), #3921 (the GPU scheduling class) and
  #1799 (indirect draws, by way of M1LK and ApexIV). Other numbered upstream
  pull requests are named in the comments of the files they touched.

### Other forks and projects whose code or ideas are used

- **`larp`** (`larpcity/larp`, GPL-3.0): mip-level texture streaming hooks and
  residency layer (`vk_tex::mips`, `mips_tex_hooks.rs`), streamed chunk and
  write-combined heap finalizers (`streamed_wcheap_hooks.rs`,
  `victory-mem/src/finals.rs`, `xmem/finals.rs`), static TLS handling
  (`victory-loader/src/tls.rs`), mouse capture and dead-zone logic
  (`gameinput/mouse.rs`), `XboxBvhBuilder` triangle decoding (`vkrt/decode.rs`),
  map-watch lock mode (`resource.rs`), and the compile progress banner layout
  (`stats_draw/banner.rs`).
- **[mothercore](https://github.com/motherforge/mothercore)** (formerly
  **Project Luna**, GPL-3.0): borderless/Alt+Enter and fit-to-monitor window
  handling (`window_mode.rs`), startup splash screen (`splash.rs`), shader
  compile banner timing (`stats_draw/banner.rs`), guard-rest fault throttling
  (`VICTORY_VK_GUARD_REST_US`, `victory-mem/src/guard`), NaN scrubbing
  (`victory-shader/src/emit/lower/nan_scrub.rs`), pure-waterfall collapse
  (`collapse.rs`), lifecycle shutdown helpers (`lifecycle.rs`), and the linear
  gain-ramped `chad.dll` audio DSP convolution (`victory-hle/src/modules/dsp`),
  and the ultrawide patch set (aspect snap, mode slot, UI root, pause-map cursor;
  `victory-loader/src/ultrawide.rs`, from its `ultrawide.rs`, GPL-3.0-or-later).
- **[XCL](https://github.com/ivall/xcl)** by ivall and its contributors
  (GPL-3.0): the decoder and handler that emulate console-only CPU
  instructions (`victory-loader/src/console_insn*.rs`), ported from its
  `insn.rs` and `eh.rs`.
- **[victory-amd](https://github.com/myokex/victory-amd)** by myokex: the guard
  over every view of a memory page (commit `c6dc4d8`), which adapts pull request
  #115 here by Spexivus, its correction by joroyt and a part of VIctory #1122 by
  tightfall; and the table-buffer idea (`c3723f3`, by way of VItoriaBr
  `8c0758dd`). Joshua Odom wrote the read-beside fix for kernel reads into guest
  memory (commit `10ea38e` of the same fork family).
- **avatarmanz/VIctory-7900XTX** by avatarmanz: the keep-awake clock helper
  (`5f86fa30`), the wide compare of bytes under shader writes (`b6202840`), the
  lock-free read-only block bits (`2aa8134b`, `74045e46`), the snapshot-pool
  size (`52e0c03f`) and the idea of a quick check before forgetting a
  descriptor slot (`a284ca74`).
- **fxceless** and **rorodev6/victory-nvidia-megafork**: 16-bit halves handling
  (`58de9bf4`, pull request #927), the panic-safe pipeline worker (`b5fc03002`),
  the one-time wait for a pipeline (`77e13a974`), a heap-pass idea (`895a23bc`)
  and several fixes whose commits and issue numbers the source names.
- **trustno1-coder/VIctory-NVIDIA**: the mimalloc allocator (pull request 11 by
  Dastano) and the normalizing of resource and view descriptions (`4eead678b`,
  `144aca0fa`), the first of which cites **JMAN730/project-flamingo**
  (`b1e0cd1d`).
- **Leslie-d-a/VIctory-NVIDIA-HWRT**, the **sandbar** fork (`hwrt-direct`) and
  **dakisback2/VIctory-Nvidia-Linux** (original author): the lifting of the
  console's ray-traversal loops to DXR ray queries, the replacement for
  `XboxBvhBuilder.dll`, and the console acceleration-structure ABI structs used
  by the Vulkan ray-tracing path. The sandbar fork's frame-time offsets also
  inform the in-game benchmark.
- **steenax** ([gitlab.com/Steenax6/victory](https://gitlab.com/Steenax6/victory),
  `ef70b7147`): the script-command table and the hook method behind the
  benchmark's clock and weather holds (`after_scripts`, `bench/title.rs`). The
  command numbers in turn come from modpapi/scripthook-vi's `nativedb`
  (CC BY 4.0).
- **Peppacodes/playablegames-peppa** (`e042b3a6`): the switch-flipping A/B
  facility (`ab.rs`).
- **maren-halv/VIctory-Fast** (`eb37550c`): the ignore mode of the thread-affinity
  module.
- **rezon** (`1641cb65`): the keep-by-list descriptor switch.
- **triippywhale** (`6e502b3b`, `d0581a55`, `cc368c7c`): skipping a copy of a
  resource onto itself, and leaving guarded view memory out of write-watch
  queries.
- **ccs03**: the texture heap design (`cf2e9bb3`, `ebda542c`, `32baa610`,
  `50066a81`).
- **foxhound** (`03ab73969`): the test and the forms for the console's float
  operations.
- **Lumen** (`b4c7769e`): the report behind the lock between tile mapping and
  texture uploads.
- **uiliannn/VItoriaBr** (`18df163`, `8c0758dd`): the level-of-detail operand
  fix, and the route by which the table-buffer idea reached this tree.
- **yuriko**: the setting behind the `release-thin` profile.
- Pull requests merged into this fork earlier: #305 by Flyander, #648 and #670
  by Jonirulah, #747 by AscilCH, and #999 by cxy0072019-sketch, which ports a
  patch by Geckomacabre.

### Libraries and tools

Rust crates (see `Cargo.toml`, `Cargo.lock`, and
`apps/victory-launcher/Cargo.toml`): `ash` (Vulkan bindings, MIT OR Apache-2.0),
`libloading` (ISC), `windows` and `windows-sys`, `object`, `blake3`, `twox-hash`
(MIT), `zlib-rs` (Zlib), `opus-pure` (BSD-3-Clause), `mimalloc`, `memchr`,
`clap`, `serde`, `toml`, `tracing` and `tracing-subscriber`, `anyhow`,
`thiserror`, `walkdir`, `tempfile`, and `rfd` (MIT). `loom` is used for
model-checked tests in `victory-mem` only. The launcher UI uses
**[Rune](https://github.com/anomalyco/rune)** (MIT, Anomaly) and bundles the
**Geist** / **Geist Mono** fonts (SIL Open Font License 1.1; see
`apps/victory-launcher/assets/fonts/OFL.txt`), with the cursive `QFV` mark
geometry derived from **Playwrite** (SIL Open Font License 1.1).

Other software and references:

- **FFmpeg** (LGPL-2.1-or-later, used under GPL-3.0-or-later): the XMA2 frame
  decoder in `victory-formats` follows `libavcodec/wmaprodec.c`, and its tables
  are converted from `wmaprodata.h`.
- **AMD's address library (addrlib)**, as shipped in Mesa (MIT): the algorithm
  behind the console texture layouts in `victory-formats`. Mesa and LLVM also
  served as references for GFX10 format numbers and operand order, together with
  AMD's RDNA instruction-set documentation.
- **The Khronos validation layer**, **RenderDoc**, and the **DirectX Shader
  Compiler** (`dxcompiler.dll`) and validator (`dxil.dll`) from the Windows SDK
  are optional tools that the diagnostics paths can load. None ships here.
- **The BCPack tables** in `crates/victory-formats/src/bcpack-tables.bin` are
  constants of the console's texture packing format, not our work. See the
  exception in [docs/asset-policy.md](docs/asset-policy.md).

This fork's changes were developed with
[Claude Code](https://claude.com/claude-code).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). The licence does not cover the BCPack
tables named above.
