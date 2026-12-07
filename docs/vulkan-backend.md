# The Vulkan backend

`VICTORY_BACKEND=vk` runs the title's graphics on Vulkan instead of Direct3D 12.
Unset, or set to anything else, the Direct3D 12 backend runs. The choice is read
once, when the title first creates its device (`victory-gpu/src/backend.rs`).

The backend is made of three layers:

| Layer | Crate | What it holds |
|-------|-------|---------------|
| Front end | `victory-gpu` (`vk*.rs`) | The title's D3D12.X objects, as the title sees them. Each call that reaches a Vulkan-backed object goes to the matching `vk*` module before any Direct3D 12 code runs. |
| Backend | `victory-vk` | Device, memory, descriptors, shaders and pipelines, recording, submission, textures, queries, presentation, acceleration structures. |
| Memory engine | `victory-mem` | Which memory is where, and who owns it. No Vulkan types. |

`victory-decode` sits beside them: it decodes the console's encodings (texture
layouts, formats, views, pipeline state, root arguments, barriers) into plain
data, so the Direct3D 12 path and the Vulkan path cannot read the title
differently.

## Building and running

The backend is behind the `vk` feature of `victory-gpu`:

```powershell
cargo build --release -p victory --features victory-gpu/vk
$env:VICTORY_BACKEND = "vk"
```

It needs `dxil-spirv-c-shared.dll` beside `victory.exe` (or at
`VICTORY_DXIL_SPIRV`). Without it the backend starts, logs an error, and refuses
every pipeline whose SPIR-V is not already cached.

`victory warm --vk` compiles the pipelines that earlier Vulkan runs recorded
(`vk/vk-warm.txt` beside the pipeline library) into the driver's pipeline cache
with the title not running. This avoids compiling a few hundred pipelines at the
world load, where waiting threads can trip the title's own watchdog.

The device is created with a fixed allowlist of extensions and features
(`WANTED` and `Feats::allowed` in `crates/victory-vk/src/device.rs`). The list
must not change from run to run, because the driver's shader cache is keyed on
it. A card that lacks something on the list runs without it where it can.

## Memory

Every byte of title address space has exactly one home. `victory-mem` keeps the
tables, and `victory-vk::mem` backs each home with Vulkan memory:

| Class | Home | Module |
|-------|------|--------|
| A, in place | the title's own PC pages, imported with `VK_EXT_external_memory_host` | `mem::host_import` |
| C, card arena | resizable-BAR card memory at the title's address, whole | `mem::bar` |
| B, sections | one card backing page per physical page, made when the card first names it, with every alias bound to it (sparse binding) | `mem::sparse` |
| textures, targets | card images in sub-allocated arenas, with render-target aliasing and residency | `mem::image_arena`, `mem::residency` |
| uploads, copy-backs | timeline-recycled write-combined staging slabs | `mem::staging` |

Rules that the engine follows:

1. Move memory in the title's own buffer units, and never straddle a
   memory-kind boundary.
2. Refuse unbounded copies from card or uncached memory.
3. Never ask the operating system what an address is on a per-frame path. The
   tables answer, and the counters are kept per thread.
4. Every allocation is zero-filled on the card before it is first exposed, and
   freed only after the card has passed its last use.

`victory-mem` also holds the write log (what each producer wrote), page
ownership between card and CPU, copy-back planning, and the card-memory budget.
The title's address translation happens once, at record time, through an
immutable snapshot of the address table (`victory-vk::addr`), so recording
threads take no lock.

Shaders that read title memory by raw address use a memory directory and a
64-bit-address page table (`victory-vk::mempath`, `victory-vk::bda`). Under
Direct3D 12 the same shaders read host copies instead.

## Descriptors, shaders and pipelines

- **Descriptors.** The title's view heap is one mutable-type array over a
  descriptor buffer, where title slot `i` is host slot `i`. A second heap holds
  samplers, static samplers included. Views are cached by content, and each
  image has a reverse index to the slots that name it.
- **Translation.** DXIL becomes SPIR-V through `dxil-spirv`, with a binding
  model of our own: set 0 is the heap, set 1 the sampler heap, set 2 bounded root
  views, and a push block that carries each stage's root-view addresses and
  user data. `victory-shader::emit_spirv` can emit the same ABI directly
  (`VICTORY_VK_DIRECT_SPIRV=1`). With `VICTORY_VK_BDA_RECORDS=1`, shaders also
  decode buffer-view records on the card instead of the CPU writing descriptors.
- **Cache.** SPIR-V results are cached on disk with a key over every input,
  including the converter revision. A torn or stale entry is never used.
- **Pipelines.** Compute pipelines compile on a pool of low-priority threads.
  Graphics pipelines are built from pipeline libraries that link fast at draw
  time and are optimised in the background, or as monolithic pipelines or shader
  objects. Most state the title sets per draw is dynamic state.

## Recording, submission and synchronisation

- A title list records straight into Vulkan command buffers on the thread that
  calls the list's methods. A memory-value wait in the title's list ends a
  segment, so the recorder shadows all bound state and re-emits it at the start
  of each segment.
- There are three queues of one family: graphics, compute, and transfer (sparse
  binds only). Each has a timeline semaphore. A submission that waits on a value
  in memory is held back until the write it waits for is known to be submitted,
  so that a waiting segment never sits in a queue ahead of the work that would
  satisfy it.
- The title's barriers, including enhanced barrier groups, become
  `vkCmdPipelineBarrier2` dependencies with narrowed stage and access masks.
  Images rest in `GENERAL` layout. Buffers have no state, because they are
  addressed by device address.
- Device loss is detected in one place, with `VK_EXT_device_fault` and device
  diagnostics checkpoints where the driver offers them, and reported to every
  thread.
- Presentation is a swapchain on the title's window. The title's back buffer is
  copied or blitted into the swapchain image. Frame pacing stays the title's.

## Textures

Title textures are detiled on the CPU (`victory-formats`) straight into the
staging ring, and then copied to the card. Only the subresources that a producer
wrote are uploaded. BCPack-compressed data is decoded on the CPU
(`victory-formats::bcpack`).

## Ray tracing

`victory-vk::rt` builds and refits bottom- and top-level acceleration
structures, and the translated ray-query shaders trace against them. See
[ray-tracing.md](ray-tracing.md).

## Tests

- CPU tests are named `vk_cpu_…` and run anywhere, Linux included.
- GPU tests are named `vk_gpu_…` (or `gpu_…` in `victory-gpu`). They open the
  card and refuse to run unless `VICTORY_GPU_LOCK` is set, so that a test never
  shares the card with a game run unintentionally.
- `victory-vk-probe` holds probes for whether a card can do what the backend
  needs. They need no title data. One of them reads SPIR-V that `dxil-spirv`
  made from a local shader cache, through `VK_PROBE_SPV_DIR`, which lies outside
  the repository.
- `VICTORY_VK_VVL=1` turns on the Khronos validation layer for a run;
  `VICTORY_VK_VVL_SYNC=1` and `VICTORY_VK_VVL_GPUAV=1` add synchronisation and
  GPU-assisted validation.
