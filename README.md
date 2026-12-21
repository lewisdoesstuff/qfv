<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/qfv-mark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/qfv-mark-light.svg">
  <img alt="QFV" src="docs/qfv-mark-dark.svg" width="240">
</picture>

**A native Vulkan Windows runtime for Xbox Series X|S software.**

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

QFV drops the legacy Direct3D 12 host backend in favor of a pure Vulkan 1.4 renderer, direct SPIR-V shader translation, hardware ray tracing, and a low-overhead memory and submission engine built for high frame rates and smooth pacing.

| Area | Capabilities |
| :--- | :--- |
| **Pure Vulkan 1.4 Renderer** | Native Vulkan memory management, descriptor buffers, texture streaming, submission, presentation, and HDR output. |
| **Direct SPIR-V Translation** | Console GFX10 shaders translate straight to SPIR-V and cache on disk. Automatic shader warming precompiles pipelines ahead of time to eliminate runtime stutter. |
| **Hardware Ray Tracing** | Native Vulkan ray queries and acceleration structures handle indirect lighting and shadows on supported GPUs. |
| **Upscaling & Frame Gen** | Built-in TAAU works on every GPU; RTX GPUs can enable NVIDIA DLSS Super Resolution (including DLAA), Ray Reconstruction, and Frame Generation via Streamline ([setup guide](docs/dlss.md)). |
| **Live In-Game Menu (`F1`)** | Adjust DLSS/FG, VSync, FPS limits, HDR paper white, HUD overlays, input options, and live graphics settings without restarting. |
| **Console Profiles & Ultrawide** | Switch between Series X and Series S modes in the launcher, with `21:9` and `32:9` ultrawide support ([ultrawide guide](docs/ultrawide.md)). |
| **Plug-and-Play Input & Audio** | Full audio, saves, XInput, PlayStation DualShock 4 / DualSense / DualSense Edge (USB & Bluetooth with rumble), Stadia, Switch Pro, generic HID pads, and mouse + keyboard. |

### Uncompromised Visual Fidelity

QFV's speed comes from the Vulkan backend, direct SPIR-V translation, memory engine, and submission pipeline—**not** from cutting visual corners behind your back. By default, QFV never:

- swaps console shaders for simplified or hand-written substitutes;
- lowers texture resolution, mip levels, draw distance (LOD), or render scale below the console profile unless you explicitly choose to;
- strips post-processing, lighting, shadows, or ray-tracing effects; or
- silently downgrades shader precision with 16-bit or fast-math shortcuts.

---

## Quick Start

Everything you need for day-to-day play lives inside the GUI launcher—no command line required.

1. **Open the launcher** — Start the QFV launcher executable from your build or release folder.
2. **Point to your content folder** — Open **Advanced** and select your content directory. Cache and data directories can stay blank to use the defaults.
3. **Choose your display & graphics setup** — Under **Graphics** and **Display**, pick a preset and console profile (Series X or Series S). On NVIDIA RTX GPUs, select **NVIDIA DLSS Super Resolution** and click **Download NVIDIA DLSS SDK** if you want DLSS ([details](docs/dlss.md)).
4. **Click Launch** — With **Warm shaders before launch** checked, QFV automatically precompiles pipelines on first launch (and after GPU driver or settings changes) before starting.

---

## In-Game Overlay & Controls

### Live Settings Menu (`F1`)

Press **`F1`** at any time in-game to open the native overlay and tweak settings live:

- NVIDIA DLSS Super Resolution, Ray Reconstruction, and Frame Generation
- VSync, frame-rate limiter, and HDR paper white
- Performance overlay, input preferences, and live graphics settings

### Controllers

- **XInput** controllers work out of the box.
- **PlayStation DualShock 4, DualSense, and DualSense Edge** work natively over USB or Bluetooth with rumble.
- **Stadia, Switch Pro (Bluetooth), and generic HID gamepads** are automatically mapped into free slots.

### Keyboard & Mouse

When no controller is connected, the keyboard acts as a gamepad whenever the window is focused. **Left-click** the window to capture the mouse for camera look (left button = right trigger, right button = left trigger, middle button = right-stick click); press **`F10`**, **`Alt+Tab`**, or **`Alt+Enter`** to release the cursor.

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

To customize keys, mouse buttons, scroll wheel, or look sensitivity, copy [`bindings.ini`](bindings.ini) into your data folder or next to the executable and edit it while closed (see [docs/building-and-cli.md](docs/building-and-cli.md) for exact lookup paths and overrides).

</details>

---

## Requirements

- **OS:** Windows 10 or Windows 11 (64-bit)
- **CPU:** x86-64 processor with **AVX2** support
- **GPU:** Vulkan 1.4-capable GPU and up-to-date driver supporting descriptor buffers, mesh shaders, ray queries, acceleration structures, and graphics pipeline libraries

> [!TIP]
> **Enable Resizable BAR & Above 4G Decoding** in your BIOS/UEFI. The launcher checks this at startup—without it, CPU-visible VRAM is capped at 256 MiB, which noticeably hurts performance and memory headroom.

> [!NOTE]
> **System RAM & Pagefile:** Memory usage is high across both system RAM and VRAM, and several GiB of free Windows commit are needed at startup. Check **Committed** under **Task Manager → Performance → Memory**—if `crashes.log` reports Windows error `1455`, increase your Windows paging file size.

---

## Documentation

| Guide | What's inside |
| :--- | :--- |
| **[Building from Source, CLI & Diagnostics](docs/building-and-cli.md)** | Compiling from source, CLI commands, default paths, input environment switches, diagnostics builds, and shader hot-reloading. |
| **[NVIDIA DLSS Setup](docs/dlss.md)** | Enabling DLSS Super Resolution, Ray Reconstruction, Frame Generation, and Streamline SDK notes. |
| **[Ultrawide Support](docs/ultrawide.md)** | `21:9` and `32:9` aspect-ratio support and configuration switches. |
| **[Asset Policy](docs/asset-policy.md)** | Clean-room rules for what may and may not be stored in this repository. |
| **[Credits & Attributions](CREDITS.md)** | Upstream base project, community forks, libraries, and tool attributions. |

---

## License

Licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE). The license does not cover the BCPack format constant tables noted in [docs/asset-policy.md](docs/asset-policy.md). Full upstream, fork, and third-party attributions are listed in [CREDITS.md](CREDITS.md).
