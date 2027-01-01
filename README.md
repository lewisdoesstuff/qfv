<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/qfv-mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/qfv-mark-light.svg">
  <img alt="QFV" src="docs/qfv-mark-dark.svg" width="240">
</picture>

**A native Vulkan runtime on Windows for Xbox Series X|S software.**

[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-1f2937?style=flat-square)](#requirements)
[![Graphics](https://img.shields.io/badge/backend-Vulkan%201.4-b91c1c?style=flat-square)](#highlights)
[![Language](https://img.shields.io/badge/built%20with-Rust-334155?style=flat-square)](docs/building-and-cli.md)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-2563eb?style=flat-square)](LICENSE)

[Quick Start](#quick-start) · [Highlights](#highlights) · [Controls & Overlay](#in-game-overlay--controls) · [Requirements](#requirements) · [Documentation](#documentation)

</div>

---

> [!IMPORTANT]
> **This repository contains no proprietary software, code, or assets.** You must supply your own legally obtained files. QFV is an independent open-source project and is not affiliated with or endorsed by any platform holder, developer, or publisher. See [docs/asset-policy.md](docs/asset-policy.md).

## Highlights

QFV replaces the older Direct3D 12 backend with a native Vulkan 1.4 renderer. It translates console shaders directly to SPIR-V, uses hardware ray tracing, and pairs them with a fast memory and submission engine for high frame rates and steady pacing.

| Area | Capabilities |
| :--- | :--- |
| **Native Vulkan 1.4** | Handles memory, descriptor buffers, texture streaming, command submission, presentation, and HDR natively in Vulkan. |
| **Direct SPIR-V Translation** | Translates console GFX10 shaders straight to SPIR-V and caches them on disk. Automatic shader warming precompiles pipelines ahead of time to avoid stutter during play. |
| **Hardware Ray Tracing** | Uses native Vulkan ray queries and acceleration structures for indirect lighting and shadows on supported GPUs. |
| **Upscaling & Frame Gen** | Includes built-in TAAU for every GPU. On NVIDIA RTX GPUs, you can enable DLSS Super Resolution (including DLAA), Ray Reconstruction, and Frame Generation through Streamline ([setup guide](docs/dlss.md)). |
| **Live In-Game Menu (`F1`)** | Change DLSS, Frame Generation, present mode (VSync, Mailbox, Immediate), FPS limits, HDR paper white, overlays, input options, and live graphics settings without restarting. |
| **Console Modes & Ultrawide** | Switch between Series X and Series S modes in the launcher, with support for `21:9` and `32:9` ultrawide displays ([ultrawide guide](docs/ultrawide.md)). |
| **Input & Audio** | Supports saves, audio, XInput, PlayStation DualShock 4, DualSense, and DualSense Edge (over USB or Bluetooth, with rumble), Stadia, Switch Pro, generic HID pads, and mouse + keyboard. |

### Visual Fidelity

QFV gets its speed from the Vulkan renderer, direct translation to SPIR-V, and its memory and submission pipeline, not from cutting visual quality behind the scenes. By default, QFV does not:

- swap console shaders for simplified or hand-written substitutes;
- lower texture resolution, mip levels, draw distance (LOD), or render scale below the console profile unless you choose to change them;
- strip post-processing, lighting, shadows, or ray-tracing effects; or
- silently lower shader precision with 16-bit or fast-math shortcuts.

---

## Quick Start

You can handle setup and day-to-day play in the launcher without opening a command line.

1. **Open the launcher.** Start the QFV launcher executable from your build or release folder.
2. **Select your content folder.** Open **Advanced** and choose the directory that holds your files. You can leave the cache and data fields blank to use the defaults.
3. **Choose your display and graphics settings.** Under **Graphics** and **Display**, pick a preset and a console profile (Series X or Series S). If you have an NVIDIA RTX GPU and want DLSS, select **NVIDIA DLSS Super Resolution** and click **Download NVIDIA DLSS SDK** ([details](docs/dlss.md)).
4. **Click Launch.** When **Warm shaders before launch** is checked, QFV precompiles pipelines automatically on the first run, and again after a driver or settings change, before starting.

---

## In-Game Overlay & Controls

### Live Settings Menu (`F1`)

Press **`F1`** at any time during play to open the overlay and change settings on the fly:

- NVIDIA DLSS Super Resolution, Ray Reconstruction, and Frame Generation
- Present mode (VSync, Mailbox, Immediate), frame-rate limiter, and HDR paper white
- Performance overlay, input options, and live graphics settings

### Controllers

- **XInput** controllers work out of the box.
- **PlayStation DualShock 4, DualSense, and DualSense Edge** work natively over USB or Bluetooth with rumble.
- **Stadia, Switch Pro (Bluetooth), and generic HID gamepads** map automatically into free slots.

### Keyboard & Mouse

When no controller is connected, the keyboard acts as a gamepad while the window has focus. **Left-click** inside the window to capture the mouse for looking around (left button = right trigger, right button = left trigger, middle button = right-stick click). Press **`F10`**, **`Alt+Tab`**, or **`Alt+Enter`** to release the cursor.

<details>
<summary><strong>Default Keyboard &amp; Mouse Bindings</strong> (click to expand)</summary>

| Keys | Controller Input |
| :--- | :--- |
| `W` `A` `S` `D` | Left Stick |
| `I` `J` `K` `L` / Mouse | Right Stick |
| Arrow Keys | D-Pad |
| `Enter` / `Backspace` / `X` / `Y` | A / B / X / Y |
| `Q` / `E` | Left / Right Shoulder |
| `Z` / `C` | Left / Right Trigger |
| `F` / `H` | Left / Right Stick Click |
| `Esc` / `Tab` | Menu / View |

To customize keys, mouse buttons, the scroll wheel, or look sensitivity, copy [`bindings.ini`](bindings.ini) into your data folder or next to the executable and edit it while closed. See [docs/building-and-cli.md](docs/building-and-cli.md) for the exact lookup paths and environment overrides.

</details>

---

## Requirements

- **OS:** Windows 10 or Windows 11 (64-bit)
- **CPU:** x86-64 processor with **AVX2** support
- **GPU:** A GPU and up-to-date driver that support Vulkan 1.4, including descriptor buffers, mesh shaders, ray queries, acceleration structures, and graphics pipeline libraries

> [!TIP]
> **Enable Resizable BAR and Above 4G Decoding** in your BIOS/UEFI. The launcher checks for this at startup. Without it, CPU-visible VRAM is limited to 256 MiB, which hurts both performance and memory headroom.

> [!NOTE]
> **System RAM & Pagefile:** Memory usage is high in both system RAM and VRAM, and Windows needs several GiB of free commit memory at startup. Check **Committed** under **Task Manager → Performance → Memory**. If `crashes.log` reports Windows error `1455`, increase the size of your Windows paging file.

---

## Documentation

| Guide | What's inside |
| :--- | :--- |
| **[Building from Source, CLI & Diagnostics](docs/building-and-cli.md)** | Compiling from source, CLI commands, default paths, input switches, diagnostics builds, and hot-reloading the shader translator. |
| **[NVIDIA DLSS Setup](docs/dlss.md)** | Enabling DLSS Super Resolution, Ray Reconstruction, Frame Generation, and Streamline SDK notes. |
| **[Output Sizes & Ultrawide](docs/ultrawide.md)** | `21:9` and `32:9` outputs, Series X below 4K, and Series S above 1080p. |
| **[Asset Policy](docs/asset-policy.md)** | Rules for what may and may not be stored in this repository. |
| **[Fixes & Hooks in the Game's Own Code](docs/title-hooks.md)** | What QFV changes in the game's code, with the switch for each: crash fixes, weather and rain fixes, speed. |
| **[Credits & Attributions](CREDITS.md)** | The base project, community forks, libraries, and tools used here. |

---

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE). The license does not cover the constant tables for the BCPack format noted in [docs/asset-policy.md](docs/asset-policy.md). Full attributions for the base project, forks, and third-party libraries are listed in [CREDITS.md](CREDITS.md). The support for other output sizes ([docs/ultrawide.md](docs/ultrawide.md)) is ported from [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) `9f5c60f` (MIT), with the output memory sizing from [tequila](https://github.com/recompdev/tequila) `207a096` (GPL-3.0-or-later). The render memory for a native 4K scene follows tequila `207a096` and [Darner](https://codeberg.org/TrustNo1-Coder/VIctory-NVIDIA) `70ad47f92` (GPL-3.0-or-later).

The order in which the render phases are recorded is ported from [Clancy](https://github.com/ka1qux/clancy-larp) (`6cb4853b10b2`, GPL-3.0-or-later).

The weather, rain, season, and rain height range fixes are ported from [PengVIn](https://git.gtahub.st/Panzanella/PengVIn) (`868b0c8`, by way of VODKA `v0.9.0-rc.4`), [Tequila](https://github.com/recompdev/tequila) (`be81e62`, `207a096`), [LarpCity's larp](https://git.gtahub.st/github/git.larpcity.xyz--larpcity--larp) (`507b0b8b`), [sov87/larp-weather-fix](https://github.com/sov87/larp-weather-fix) (`4a675df`), and [Clancy](https://github.com/ka1qux/clancy-larp) (`1409975`), all GPL-3.0. The season of each chapter was found by the authors of VI-Patch's "Weather fix" (ZiZc3, TaPiOn-, idarius). The idea behind the rain fix is from [KetcappDev/Larp-Universal-Rain-Fix](https://github.com/KetcappDev/Larp-Universal-Rain-Fix) (`ec173d9`, MIT).

DirectStorage real-time ring FIFO scheduling with polled-status priority (`VICTORY_DSTORAGE_RING_FIFO`) and the sharded inflated-zlib RAM cache (`VICTORY_DSTORAGE_INFLATE_CACHE`) follow [VODKA](https://git.gtahub.st/skuzadev/vodka) (`e06be48`), LarpCity (`#3791`), and [Suspect](https://github.com/DKSus17/Suspect) (`a7c7a11`), all GPL-3.0-or-later.

The auto-exposure histogram compute barrier (`VICTORY_VK_EXPOSURE_SUMS_BARRIER`), the `D16_S8` (format 118) depth-bias scaling (`VICTORY_D16_BIAS`), and the double-precision cull-area far corners (`VICTORY_FIX_CULL_AREA`) are adapted from [Bedrock](https://github.com/sanzaru-js/Bedrock) (GPL-3.0-or-later), which in turn ported them from Tequila v0.7.1, larp-more-better v0.8.1 / Beer, and PengVIn 0.3.2 (by joshdude), all GPL-3.0-or-later.

Beer RR raw RT reflections (`VICTORY_DLSS_RR_RAW`) are ported from [Bedrock](https://github.com/sanzaru-js/Bedrock) (`420813ba6`, `crates/larp-hle/src/beer.rs`, GPL-3.0-or-later; originally `larp-more-better` v0.8.1, GPL-3.0-or-later).

The title binary CPU patches (`crates/victory-loader/src/peng_cpu/`, `VICTORY_PENG_CPU`) are ported from PengVIn 0.3.1 (`2aba0df`, GPL-3.0-or-later) via [Bedrock](https://github.com/sanzaru-js/Bedrock) (`420813ba`, GPL-3.0-or-later).

The title binary CPU/GPU hooks (`crates/victory-loader/src/enginehook_cpu/`, `VICTORY_ENGINEHOOK_CPU`: `recorder_priority`, `first_list`, `batch_list_fill`, `wide_clear`, `rt_gather`, `sound_commands`, `file_handles`, `job_workers`), Hybrid No-UMA Layer B1 pure-CPU allocation hooks (`crates/victory-loader/src/hybrid_cpu_heaps/`, `VICTORY_HYBRID_CPU_HEAPS`), and Hybrid No-UMA Layer B3 streamed-chunk hooks (`crates/victory-loader/src/hybrid_streamed_chunks/`, `VICTORY_HYBRID_STREAMED_CHUNKS`, `VICTORY_HYBRID_STREAMED_TXD`) are adapted from [EngineHook](https://git.gtahub.st/SavageCore/EngineHook) v3.3.0 (`a0f91fcef682c720306c84bc52eaa7717309973a`, GPL-3.0-or-later).

The volumetric fog / headlight mist bilateral denoiser (`VICTORY_SMOOTH_MIST`, `crates/victory-vk/src/list/mist.rs`, `crates/victory-gpu/src/vklist/mist.rs`) is adapted for Vulkan from Vertex (`2be29bebb`, GPL-3.0-or-later), derived from LarpSandwich 0.2.2-beta (`1df98d1`, GPL-3.0-or-later).

The 1:1 direct mouse look hook (`crates/victory-hle/src/modules/mouselook.rs`, `VICTORY_MOUSE_HOOK`), menu/map mouse state machine (`gameinput/menumouse.rs`), and live auto-switching 3-style button prompts (`crates/victory-game/src/live_prompts.rs`, `crates/victory-hle/src/modules/live_prompts.rs`, `VICTORY_LIVE_PROMPTS`) are ported from [Vertex](https://git.gtahub.st/proneon/Vertex) (`2be29bebb`, GPL-3.0-or-later), originally from [Darner](https://codeberg.org/TrustNo1-Coder/VIctory-NVIDIA) (`mousehook.rs` / `gameinput.rs`, GPL-3.0) and `mythical - larp` (GPL-3.0-or-later).

Opus audio decoding (`crates/victory-opus/`) vendors the floating-point decoder C sources of Xiph.Org [`libopus`](https://opus-codec.org/) `1.5.2` (`https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz`, BSD-3-Clause; license text in `crates/victory-opus/vendor/opus/COPYING`), built via `cc` with x86-64 SSE/SSE2/SSE4.1/AVX2 runtime CPU dispatch.
