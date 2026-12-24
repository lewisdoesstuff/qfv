# Credits & Attributions

Everything below is taken from this repository: its manifests, source comments,
and licence notices. Where code was ported, the source file says so. Commit
hashes in those comments identify the exact revisions.

## Base project

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors is the base of everything here. Licensed GPL-3.0-or-later, as is
  this fork. Several upstream pull requests were ported by hand, among them
  #3635 (thread affinity, by TG0000), #2427 (parallel DirectStorage reads, by
  imjustprism), #1924 (merged geometry stages: wbkepler's #1399, rebased by
  slatefield, with molodayamama's fix), #3921 (the GPU scheduling class), and
  #1799 (indirect draws, by way of M1LK and ApexIV). Other numbered upstream
  pull requests are named in the comments of the files they touched.

## Other forks and projects whose code or ideas are used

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
  (`collapse.rs`), lifecycle shutdown helpers (`lifecycle.rs`), the linear
  gain-ramped `chad.dll` audio DSP convolution (`victory-hle/src/modules/dsp`),
  and the ultrawide patch set (aspect snap, mode slot, UI root, pause-map cursor;
  `victory-loader/src/ultrawide.rs`, from its `ultrawide.rs`, GPL-3.0-or-later).
- **[XCL](https://github.com/ivall/xcl)** by ivall and its contributors
  (GPL-3.0): the decoder and handler that emulate console-only CPU
  instructions (`victory-loader/src/console_insn*.rs`), ported from its
  `insn.rs` and `eh.rs`.
- **[victory-amd](https://github.com/myokex/victory-amd)** by myokex: the guard
  over every view of a memory page (commit `c6dc4d8`), which adapts pull request
  #115 here by Spexivus, its correction by joroyt, and a part of VIctory #1122 by
  tightfall; and the table-buffer idea (`c3723f3`, by way of VItoriaBr
  `8c0758dd`). Joshua Odom wrote the read-beside fix for kernel reads into guest
  memory (commit `10ea38e` of the same fork family).
- **avatarmanz/VIctory-7900XTX** by avatarmanz: the keep-awake clock helper
  (`5f86fa30`), the wide compare of bytes under shader writes (`b6202840`), the
  lock-free read-only block bits (`2aa8134b`, `74045e46`), the snapshot-pool
  size (`52e0c03f`), and the idea of a quick check before forgetting a
  descriptor slot (`a284ca74`).
- **fxceless** and **rorodev6/victory-nvidia-megafork**: 16-bit halves handling
  (`58de9bf4`, pull request #927), the panic-safe pipeline worker (`b5fc03002`),
  the one-time wait for a pipeline (`77e13a974`), a heap-pass idea (`895a23bc`),
  and several fixes whose commits and issue numbers the source names.
- **trustno1-coder/VIctory-NVIDIA**: the mimalloc allocator (pull request 11 by
  Dastano) and the normalizing of resource and view descriptions (`4eead678b`,
  `144aca0fa`), the first of which cites **JMAN730/project-flamingo**
  (`b1e0cd1d`).
- **Leslie-d-a/VIctory-NVIDIA-HWRT**, the **sandbar** fork (`hwrt-direct`), and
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
- **EngineHook** (`6bf71a63`, GPL-3.0-or-later): where to look for the title's
  faults and for its streaming budget (`title_hooks::fixes`, `vram_budget`,
  `block_arena`). It names VODKA, rinsrevenge, Kestrel Next, Darner,
  larp-more-better, leonida, sov87 and Legend as the finders of the faults. The
  code here is our own, written from the title's behaviour.
- **yuriko**: the setting behind the `release-thin` profile.
- Pull requests merged into this fork earlier: #305 by Flyander, #648 and #670
  by Jonirulah, #747 by AscilCH, and #999 by cxy0072019-sketch, which ports a
  patch by Geckomacabre.

## Libraries and tools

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
geometry derived from **Kaushan Script** (Copyright © 2011 Pablo Impallari and
Igino Marini, SIL Open Font License 1.1).

Other software and references:

- **FFmpeg** (LGPL-2.1-or-later, used under GPL-3.0-or-later): the XMA2 frame
  decoder in `victory-formats` follows `libavcodec/wmaprodec.c`, and its tables
  are converted from `wmaprodata.h`.
- **AMD's address library (addrlib)**, as shipped in Mesa (MIT): the algorithm
  behind the console texture layouts in `victory-formats`. Mesa and LLVM also
  served as references for GFX10 format numbers and operand order, together with
  AMD's RDNA instruction-set documentation.
- **The Khronos validation layer** is an optional tool that the diagnostics
  paths can load, and the **DirectX Shader Compiler** (`dxcompiler.dll`) and
  validator (`dxil.dll`) from the Windows SDK are ones that the shader
  translator's own checks can. None ships here.
- **The BCPack tables** in `crates/victory-formats/src/bcpack-tables.bin` are
  constants of the console's texture packing format, not our work. See the
  exception in [docs/asset-policy.md](docs/asset-policy.md).

This fork's changes were developed with
[Claude Code](https://claude.com/claude-code).
