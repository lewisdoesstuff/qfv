# DLSS Super Resolution on the Vulkan backend (NVIDIA Streamline)

`VICTORY_DLSS=1` (off by default) makes DLSS Super Resolution do the title's
FidelityFX upscaling: each upscale `ffxDispatch` the title makes is recorded
as a DLSS evaluation at the same place of the title's command list, from the
same colour, depth, motion vectors, exposure and reactive mask into the same
output. Without the switch nothing changes: no NVIDIA library is loaded, the
Vulkan device gets no extra extension or feature, and CUDA is not started.

Nothing NVIDIA ships is in this repository: the SDK's signed DLLs are loaded at
run time and their Authenticode signatures are checked first. If anything is
missing or refused (the folder, a signature, support on this GPU, an extension
or feature the device cannot take, the device hand-over), the log says what
once and the title's own upscaling runs as before.

## Setup

1. NVIDIA's Streamline SDK 2.14.16 (`streamline-sdk-v2.14.16.zip`, NVIDIA RTX
   SDK licence), unpacked outside the repository. Its `bin\x64` holds what is
   loaded: `sl.interposer.dll`, `sl.common.dll`, `sl.dlss.dll` and
   `nvngx_dlss.dll`.
2. The folder is looked for in this order:
   1. `VICTORY_STREAMLINE_DIR`,
   2. `<the exe's folder>\nvidia-sdk\Streamline\bin\x64`,
   3. `%LOCALAPPDATA%\victory\nvidia-sdk\Streamline\bin\x64`,
   4. `C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64`.
3. Check the PC without the title (a few seconds):
   - `victory upscaler-check`: the folder and signatures, `slInit` for
     Vulkan, DLSS's support, and the instance and device extensions, Vulkan
     1.2/1.3 features and queues DLSS needs.
   - `victory upscaler-check --device`: also makes a Vulkan device with those,
     hands it to Streamline (`slSetVulkanInfo`), lists DLSS's render sizes for
     3840x2160 and 1920x1080 in every mode, and runs three evaluations on
     stand-in images (the output must not be all zero). It uses the card: not
     while a game runs.

## Switches

| Variable | Values | Default |
| --- | --- | --- |
| `VICTORY_DLSS` | `1` on | off |
| `VICTORY_DLSS_MODE` | `dlaa` (1.0), `quality` (2/3), `balanced` (0.58), `performance` (0.5), `ultraperformance` (1/3) | `quality` |
| `VICTORY_DLSS_PRESET` | `default`, `auto`, `j`, `k`, `l`, `m` | `default` |
| `VICTORY_DLSS_JITTER` | two factors (`x,y`) on the jitter, e.g. `-1,1` | `1,1` |
| `VICTORY_DLSS_MV` | two factors on the motion vector scale | `1,1` |
| `VICTORY_DLSS_REACTIVE` | `0`: the reactive mask is not given to DLSS | given |
| `VICTORY_DLSS_AUTO_EXPOSURE` | `1`: enable Streamline auto-exposure (off by default on Vulkan to avoid outdoor overexposure) | off |
| `VICTORY_STREAMLINE_LOG` | a folder for Streamline's own verbose log | none |
| `VICTORY_CUDA_PRELOAD` | `0`: CUDA starts with DLSS, not before the title | before |

DLAA needs a full-size scene: it falls back to quality on Series S and on
Series X above a 2560x1440 output (`VICTORY_OUTPUT`). With DLSS on,
`VICTORY_RENDER_SCALE`, `VICTORY_FFX_SCALE` and `VICTORY_UPSCALER` are ignored
(said in the log).

## How it works

- **Start** (`victory_gpu::streamline::init`, before the title's DLLs and the
  Vulkan device): `slInit` for Vulkan with `FEATURE_DLSS` and
  `USE_MANUAL_HOOKING | DISABLE_CL_STATE_TRACKING | DISABLE_DEBUG_TEXT` (no
  downloads), DLSS's support asked of the NVIDIA adapter, and
  `slGetFeatureRequirements` read. CUDA (`cuInit`) is started then with the
  title's address window held (`streamline::window`), so its 36 GB and 16 GB
  reservations land above it; the log says how much of the window was taken.
- **Device** (`backend::vk`): victory-vk's device is made with DLSS's
  extensions, features and queues (`victory_vk::device::extra`). If the card
  refuses one, the device is made without them and DLSS is off. Then
  `slSetVulkanInfo` and DLSS's functions.
- **Title** (`victory_loader::resolution::apply_dlss`): renderer 7 (the
  FidelityFX path) every time, with the scene at the mode's scale; four
  places of the 1.0.2.1 image, compared byte for byte first, all or none.
- **Upscalings** (`victory_hle::modules::fidelityfx`): the title's imports of
  `amd_fidelityfx_loader_xbox.dll` (and `GetProcAddress` of them) go through
  ours. Its context is made at the shipping FSR4's 1280x720 to 1920x1080; a
  jitter phase count query that answers 0 or fails gets the count of the
  title's sizes. An upscale dispatch is recorded by DLSS
  (`vklist::Side::record_dlss`): the inputs go to `SHADER_READ_ONLY_OPTIMAL`,
  the output stays in `GENERAL`, Streamline evaluates with the tags valid
  until the evaluation, every image comes back to `GENERAL` with a full
  barrier, and the recorder sets its own state (pipelines, descriptor
  buffers) again. The images and their views are held until the list has run.
  An upscaling DLSS does not take runs the title's own; on a context made
  smaller than asked a plain linear scaling runs instead.

## Costs

- The device's extension set is part of what the driver's shader cache is
  keyed on, so the first run with DLSS warms the pipeline cache again (once);
  runs without DLSS keep theirs.
- The tags are given with each evaluation (`VALID_UNTIL_EVALUATE`) rather than
  through `slSetTagForFrame`: SandBar's D3D12 integration, which this is ported
  from, does the same.
