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

## Input environment switches

| Variable | Effect |
|----------|--------|
| `VICTORY_DUALSENSE=0\|1` | Disable DualSense/DualShock HID support (`0`) or keep it enabled alongside XInput pads (`1`) |
| `VICTORY_HID_PADS=0` | Disable Stadia / HID pad support |
| `VICTORY_GENERIC_PADS=0` | Disable generic HID gamepad / joystick support |
| `VICTORY_PAD_BUTTONS=<map>` | Override button layout for generic HID controllers (inspect with `victory pads`) |
| `VICTORY_MNK=0` | Disable mouse-and-keyboard controller emulation |
| `VICTORY_MNK_BINDINGS=<path>` | Load a custom `bindings.ini` file |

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
| `VICTORY_STACKS=20,60` | Dump every thread's stack at those seconds |
| `VICTORY_WATCH=<rva>,...` | Log a `u32` at an RVA whenever it changes |
| `VICTORY_KEYS=30:Enter,35:X` | Press keys at those seconds, focused or not |
| `VICTORY_CRASH_SAVE=<rva>:<len>,...` | Save guest memory to the cache folder on a crash |
| `VICTORY_CAPTURE=<dir>` | Save presented frames (powers of two, or `VICTORY_CAPTURE_FRAMES=<list>`) |
| `VICTORY_DUMP_TARGETS=1` | With `VICTORY_CAPTURE`, save every render target of captured frames |
| `VICTORY_VK_VVL=1` | Khronos Vulkan validation layer (`VICTORY_VK_VVL_SYNC=1` and `VICTORY_VK_VVL_GPUAV=1` add extra checks) |
| `VICTORY_SHADER_LOOP_LIMIT=<n>` | Stop translated shader loops after `n` iterations per lane, those of ray queries too (no limit unless set) |
| `VICTORY_SHADER_RECONVERGE=0` | Do not ask the driver to keep a pixel's helper lanes in loops that wait for the first lane |
| `VICTORY_SHADER_POINT_ROUND=0` | Cut the coordinates of point samples in compute programs as the card does, instead of rounding them as the console does |
| `VICTORY_SHADER_RAY_GUARD=0` | Give ray queries rays that Vulkan has no meaning for (not a number, or between two ends the wrong way round) as they are; without it they miss |
| `VICTORY_WAVE_IDLE_LOOPS=0` | Let a console wave without a live lane into loops that only scalars end, where a wave64 program is run as two host waves |
| `VICTORY_VK_LOD_FADE=0` | Draw objects whole while the title fades them between levels of detail |
| `VICTORY_SHADER_SSA_IR=0` | Leave shaders as the SPIR-V emitter writes them, without the optimizing passes; `=-need,-hoist` turns single passes off (`flow`, `choose`, `number`, `need`, `retype`, `hoist`, `dead`). Works in release builds too; the shader cache keeps both apart |
| `VICTORY_WAVE_LDS_SYNC=0` | Leave out the waits between the lanes of a console wave around thread-group memory, in groups that fit in one wave |
| `VICTORY_AUDIO_CAPTURE=<file.wav>` | Record audio output |
| `VICTORY_XMA_DUMP=<dir>` | Save the first 32 XMA voices' context and input |
| `VICTORY_BENCH=<route file>` | Scripted benchmark route with per-segment frame statistics |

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
