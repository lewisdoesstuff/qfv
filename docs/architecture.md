# Architecture

```
 user's files (outside repo)            VIctory
 ───────────────────────────            ─────────────────────────────────────────
 game assets ─────────────────────────► victory-pipeline + victory-game
                                        (victory-formats, victory-shader)
                                                   │
                                                   ▼
                                        cache_dir: converted data

 game executable ─► victory-loader ───► title code (native x86-64)
                    prepare, map, bind     │ imports
                                           ▼
                                        victory-hle ── host Windows (shared APIs)
                                           │ D3D12.X, memory, DirectStorage
                                           ▼
                                        victory-gpu  (front end: the console's
                                           │           graphics objects and memory)
                         victory-decode ───┤
                         victory-shader ───┤
                                           │ VICTORY_BACKEND
                          ┌────────────────┴────────────────┐
                          ▼ d3d12 (default)                 ▼ vk
                     host D3D12                       victory-vk ◄─► victory-mem
                     (inside victory-gpu)             (Vulkan via ash, dxil-spirv)
```

The title's GPU addresses are CPU addresses, because console memory is unified.
The front end in `victory-gpu` keeps that model for the title and gives each
backend the work in a form that backend can execute.

## Crates

| Crate | Role |
|-------|------|
| `victory-core` | configuration, the asset-policy guard, logging |
| `victory-pe` | read-only PE32+ and import-library analysis |
| `victory-loader` | prepares, maps, binds and starts the title image; crash reports; console-only CPU instruction emulation; hooks that run the title's own script commands |
| `victory-hle` | our implementations of the console's system API surface (see "Import resolution") |
| `victory-gpu` | the D3D12.X front end (devices, resources, lists, descriptors, pipelines, fences, queues, memory synchronisation), the Direct3D 12 host, and the glue to the Vulkan backend (`vk*.rs`, behind the `vk` feature) |
| `victory-decode` | the console's GPU object encodings decoded to plain data (textures, formats, views, pipeline state, root arguments, barriers, input assembly). It has no platform types, so both backends read the title the same way |
| `victory-mem` | the backend-agnostic memory engine: one home per title address, the physical page table, producer write log, page ownership and copy-back, and the budget |
| `victory-vk` | the Vulkan backend: device, memory, descriptors, shaders, recording, submission, textures, queries, ray tracing |
| `victory-shader` | console shader containers (DXBC/DXIL with GFX10 code) to host shaders: DXIL, and SPIR-V emitted directly |
| `victory-shader-abi` | the translator's C interface, its loader, and the byte format of a translated shader (also the shader cache's entry format) |
| `victory-shader-dll` | the translator built as a DLL, for diagnostics builds that reload it while the title runs |
| `victory-formats` | the GPU's texture layouts (sizes, tiling, detiling), BCPack decoding, and the XMA2 audio decoder |
| `victory-pipeline` | converter trait and content-addressed cache |
| `victory-game` | what is specific to the title: its containers (such as the `SGD5` shader file), build identities and hooks |
| `victory-vk-probe` | go/no-go probes for the Vulkan backend on a given card (capabilities, shaders, recording, sparse binds, ray tracing). Its tests open the GPU |
| `apps/victory` | the command-line front end |
| `xtask` | the asset-policy check and git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests; not a workspace member |

Everything except `victory-game` is platform-level and can be tested with any
Xbox Series title. `victory-vk`, `victory-mem` and `victory-decode` build and
test on Linux as well as Windows; the Windows-only pieces of `victory-vk` sit
behind its `platform` module.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `victory-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like the
   executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented trap`
   breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL that we implement (for example
`xgameruntime.dll`) returns a pseudo handle, and `GetProcAddress` on it finds
our functions. `LoadLibrary*` of a title DLL returns its mapped image, mapping
it first if nothing imports it. By name, as by import, a title gets only the
host DLLs that `HostPolicy` passes through, and `GetProcAddress` on one returns
our override where import binding would.

`QueryApiImpl` hands out our runtime objects by provider and interface id
(`victory-hle::modules::xgameruntime` lists the areas). Online areas answer as
an offline console. Game saves are files under `VICTORY_DATA_DIR`.

`victory-hle::modules` covers, among others:

- the kernel and memory services (`kernel`, `xmem`, `affinity`, `lifecycle`),
  including the virtual-address layout and page mappings that the title builds;
- files and storage (`files`, `storage`, `xgamesave`, `xpackage`), and
  DirectStorage (`dstorage`, the console's `XCRDAPI.dll`);
- graphics entry points (`d3d12x`, `xg`, `display`) that forward to
  `victory-gpu`;
- the ray-tracing structure builder (`xboxbvh`, a replacement for
  `XboxBvhBuilder.dll` that is used only with the Vulkan hardware ray-tracing
  path);
- audio (`audio`, `apu`, `dsp`, `media`, `speech`), input (`gameinput`), the
  user and store services (`xuser`, `xstore`, `xgameui`, `xsystem`) and
  networking (`net`, `xnetworking`).

Title storage is a drive on the console, and titles build paths on that.
`victory-hle::modules::files` binds every path-taking title import (kernel32
and the C/C++ runtime) and rewrites paths on a virtual drive to the host folder
behind it. Persistent local storage is one such drive, over a folder under
`VICTORY_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0, but mapped as a DLL it gets
another slot, so the loader redirects those loads (`victory-loader::tls`).
Instructions that the console's CPU has and a PC's may lack are emulated by
`victory-loader::console_insn`. `victory run --execute` installs a crash
reporter that names faults as `module+rva` and unwinds the faulting thread's
stack (`victory-loader::crash`), and appends them to `crashes.log` in the data
folder.

`victory census` shows the import classification without running anything. It
does not map title DLLs, whereas `victory run` without `--execute` does.

## Memory

The title manages its own address space: it reserves and commits ranges, maps
physical pages into several views, and fills GPU-visible buffers with its CPU.
The GPU therefore has to see the CPU's writes, and the CPU has to see what
shaders write.

- **Direct3D 12 backend.** `victory-gpu` keeps host copies of the title's
  buffers and textures. It finds changed ranges through guards and the kernel's
  write watch, refreshes the copies before submissions, and copies what shaders
  wrote back into title memory where the CPU reads it. Most of `shadow.rs`,
  `watch.rs` and `host*.rs` serve this.
- **Vulkan backend.** `victory-mem` gives every byte of title address space
  exactly one home, and `victory-vk` backs each home with Vulkan memory (see
  [vulkan-backend.md](vulkan-backend.md)). Nothing is kept current in two places
  by comparison.

## Shaders

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive or memory).
Converting them ahead of time from files (`victory translate`) is only a
warm-up.

`victory_shader::ir::build` turns a native program into SSA, one instruction
per machine instruction. `victory_shader::structure` then removes EXEC: lane
masks become per-lane booleans, wave-wide mask tests become per-lane branches,
and vector instructions keep a guard only where a lane can reach them with its
EXEC bit clear. `victory_shader::resource` traces each descriptor and scalar
memory address to the root parameter it comes from (table, heap, root
descriptor or constant). A descriptor that a waterfall loop reads from the
first lane (`v_readfirstlane_b32`) is traced to the per-lane load or choice that
gives each lane its own, and is accessed with a non-uniform heap index in one
pass. `victory translate` runs every shader it finds (containers and `SGD5`
files) through these stages and lists what they cannot handle yet.

`victory_shader::emit` lowers the result to a DXIL module. The Direct3D 12 host
uses it as it is. The Vulkan backend has two routes from there:

1. DXIL goes through `dxil-spirv` (loaded as `dxil-spirv-c-shared.dll`) with a
   root layout that `victory-vk` defines. This is the default.
2. `victory_shader::emit_spirv` emits SPIR-V 1.6 directly from the lowered
   module, skipping DXIL serialisation and `dxil-spirv`. It is opt-in
   (`VICTORY_VK_DIRECT_SPIRV=1`) and falls back to the first route for
   operations it does not support.

The translator's source fingerprint is part of every cache key, so a rebuilt
translator never serves an old translation, and a rebuild that does not touch
the translator keeps its cache.

## Caches

All derived data lives outside the repository, under `cache_dir`:

- translated shaders, as entries of the content-addressed cache in
  `victory-pipeline`, keyed by the container and by the translator that made
  the entry;
- the Direct3D 12 pipeline library, in shard files under the `pipelines`
  folder, named by a hash of everything that a host pipeline's description
  holds. The host refuses a library from another adapter or driver, and a
  rejected library is kept under another name and never saved over;
- in a `vk` folder beside the pipeline library, the Vulkan backend's SPIR-V
  translations and the driver's pipeline cache blob. The keys include the
  DXIL, the stage, the root layout, the target and the converter revision.

`victory warm` fills these caches with the title not running, from lists that
earlier runs recorded.

## Audio and DirectStorage

- DirectStorage requests of every queue run on one pool of workers, as the
  console's hardware runs them: in parallel, started in queue order, with
  completion kept in order. Each request reads its source, inflates zlib data
  or unpacks BCPack data (`victory-formats::bcpack`), and writes to an address
  or to physical pages.
- XMA2 voices are decoded by our own decoder in `victory-formats::xma`.
  Opus streams (`xapu.dll`) are decoded by the `opus-pure` crate.
