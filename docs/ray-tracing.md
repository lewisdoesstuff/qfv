# Ray tracing

The title's indirect light (probes, bounce, reflections) and the shadows of its
lamps and sun are ray traced. Without them, anything that the sun does not hit
directly is dark: interiors, the shadowed side of a face, and rooms lit only by
lamps.

This tree has two ways to run that work. The software path is available on both
backends and is off by default. The hardware path exists only on the Vulkan
backend and is opt-in.

## What the title does

The title does not use a ray-tracing API:

- Traversal is ordinary compute-shader code: a per-thread stack in shared
  memory, and loads through raw 40-bit addresses of title memory.
- The static world's acceleration structures ship pre-built in the title's
  data, in the console GPU's native node format (64-byte nodes: box nodes with
  four children and 16-bit float bounds, 128-byte box nodes with 32-bit float
  bounds, triangle nodes and instance nodes). They are unpacked on the GPU.
- A set of builder programs, from the title's `XboxBvhBuilder.dll`, builds and
  refits the dynamic structures on the GPU every frame.
- Only the per-node test is hardware: the instructions
  `image_bvh64_intersect_ray` and `image_bvh_intersect_ray`. One call tests a
  ray against a box node's four children (returning the hit children, nearest
  first) or against a triangle node (returning the intersection's numerator,
  denominator and barycentric numerators).

So mapping the work onto a host ray-tracing API in the obvious way is not
possible: the layer would have to know the geometry behind structures that the
title never describes to it, and the traversal loops live in the title's own
programs.

## Software path (both backends)

This path runs the title's builder and traversal programs as translated
compute shaders, and emulates the one hardware instruction.

1. **The builder programs translate.** They pass buffer addresses in a spilled
   parameter table rather than in descriptors. The translator supports the
   spilled user-data table, root unordered-access views, byte and 16-bit buffer
   accesses, and the control-flow shapes that the builder uses.
2. **Title memory by raw address from shaders.** A directory with one entry per
   64 KiB of title address space leads a shader to the host copy of that
   memory. Loads, stores, atomic add and subtract, and float min and max go
   through it. Before a dispatch, the host makes ready the memory that its root
   views and root constants name. On Direct3D 12 the copies are the layer's host
   copies. On Vulkan the directory is built from the memory engine's address
   table (`victory-vk::mempath`).
3. **The ray test, emulated in DXIL.** Four slab tests and a sorting network
   handle box nodes, and a watertight ray and triangle test handles triangle
   nodes. A plain Rust reference lives in `crates/victory-shader/src/bvh.rs`,
   and tests run the emitted DXIL on a GPU and compare the results bit for bit.
4. **The trace and shading programs translate.** This needed lane masks treated
   as plain numbers on some paths, and exact forms for programs written for
   64-lane waves that run on a GPU with 32-lane waves.
5. **A safety rule on the Direct3D 12 host.** The builder's stages run only while
   every builder pipeline the title has created has a host pipeline, and
   otherwise none run. A partly working builder once wrote garbage bounds into
   title memory and crashed the title. `VICTORY_BVH_BUILDER=1` asks for the
   builder to run, and `VICTORY_BVH_QUARANTINE=1` also keeps the builder's
   stores out of title memory, for a first test.

`VICTORY_BVH_HOLD=1` holds back the programs that walk structures that nothing
has built, but it also removes their indirect light, so it stays off.

## Hardware path (Vulkan only)

`VICTORY_BACKEND=vk` with `VICTORY_VK_HW_RT=1` runs the title's structure
building and ray queries on the GPU's ray-tracing hardware. It needs the
Vulkan acceleration-structure and ray-query extensions.

- **Structure builder.** `victory-hle::modules::xboxbvh` replaces
  `XboxBvhBuilder.dll`. Its twelve exports forward to `victory-gpu::vkrt`, which
  turns prebuild, build, rehydrate and copy calls into operations recorded in
  the title's list order. Each runs as a `victory-vk::rt` build on that list's
  command buffer. A bottom-level structure reads its geometry from the title's
  descriptors, and the vertex and index addresses go through the address table
  to card addresses. A top-level structure's instance records are rewritten on
  the card, by a remap pass, to refer to the host's bottom-level structures. The
  console structure memory itself is never written.
- **Traversal.** The translator recognises the console's traversal loops, the
  `image_bvh*_intersect_ray` pairs, and lifts them to native `RayQuery`
  instructions (`victory-shader::emit::rayquery`, and the SPIR-V equivalent in
  `emit_spirv::rayquery`). A loop is lifted only when every value that it leaves
  behind and every later read of structure memory is accounted for. Any other
  loop keeps the software traversal, which then always misses, because the
  console structures are never written. `VICTORY_HW_RT_WHY=1` logs why a loop
  was or was not lifted, and `VICTORY_HW_RT_LIFT=0` turns the lifting off while
  keeping the rest of the hardware path, to tell a fault in building from a
  fault in traversal.
- **Lifetime.** Structures are tracked by the console address the title gave
  them. The backend keeps a pool of acceleration-structure memory and a short
  grace queue before it frees a structure the card may still use.

The header of `crates/victory-gpu/src/vkrt.rs` lists what the builder covers and
what it still leaves out.

## Known gaps

- On Direct3D 12 the builder normally stays off in a real run, because some of
  its pipelines still ask for 64-lane waves on a 32-lane GPU, or do not
  translate.
- Some shadow-mask trace programs do not translate.
- An access to a title page that has no host copy is lost on the software path:
  a read gives zero, and a store is dropped.
- Not publicly documented, and assumed: the hardware instruction's rounding,
  the order of two boxes that are entered at the same distance, and the result
  for a ray that goes exactly through an edge.

## Where to look

- `crates/victory-shader/src/bvh.rs`: the reference for the node test.
- `crates/victory-shader/src/emit/lower.rs`: the lowering of the two
  instructions, and of memory by address (`Lower::memory`).
- `crates/victory-shader/src/emit/rayquery.rs`: the traversal lifting.
- `crates/victory-shader/src/resource.rs`: address tracking for descriptors and
  raw addresses.
- `crates/victory-gpu/src/pipeline.rs` and `draw.rs`: the builder rule and the
  host side of root views and title memory on Direct3D 12.
- `crates/victory-gpu/src/vkrt.rs`, `crates/victory-vk/src/rt.rs`,
  `crates/victory-vk/src/rt/remap.rs` and
  `crates/victory-hle/src/modules/xboxbvh.rs`: the hardware path.
