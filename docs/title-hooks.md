# Hooks in the title's own calls

Most of a frame's processor time is the title's own code, and most of the card's
time is work that the title asks for. QFV can change a few of the title's
functions when it loads the image, so that they wait less, use memory in a way
that suits a PC, or ask for less.

**All of these hooks are off by default.** They were checked against the image
and run on Linux and under wine, but not yet in the game on Windows. The gains
below are estimates.

## Switches

`VICTORY_TITLE_HOOKS=parity` turns on every parity hook. A hook's own switch
wins over that (`=0` leaves it out).

### Parity: the same picture and the same game

These are the candidates for default-on, once a run on Windows shows a gain and
a clean picture.

| Switch | What changes | Expected gain (12 thread-ms are 1 ms of a frame on a 5600X) |
|---|---|---|
| `VICTORY_HOOK_TLS_INLINE` | The title's 53,246 reads of its thread-local storage take one load each, not a call to a thunk of ours | 2–6 thread-ms |
| `VICTORY_HOOK_WAVE_SHADOW` | Wave heights are read from host memory, not from the card's memory over PCIe | about 2.4 thread-ms at the house, more at sea, nothing in the city |
| `VICTORY_PATCH_CTX_CLEAR` | A command context is cleared with stores that stay in the cache. On Intel this also removes five exceptions per clear | 0.2–1.5 thread-ms on AMD, more on Intel. Clear and read again: 1.1 µs instead of 4.1 on a Zen CPU |
| `VICTORY_HOOK_INSERTQ` | 19 SSE4a instructions run without an exception each | nothing on AMD (left out there), unknown on Intel |
| `VICTORY_HOOK_LOCK_BARGE` | A running thread may take a free lock that others sleep on. `=<n>` sets the probes before a wait (default 64) | unknown: it depends on how often the title's locks are contended. In a stress of the title's own lock code (16 threads on a full processor) the same work took 0.5–0.6 s instead of 5.7–7.2 s |
| `VICTORY_HOOK_RECORDERS` | A batch of command lists no longer ends by waiting for idle recorder threads | at most 1 ms of the critical path on a full processor. A stress of the title's own code showed no clear gain |
| `VICTORY_PATCH_AUDIO_ZERO` | Audio buffers are cleared with stores that stay in the cache | 0.1–0.5 thread-ms. Clear and read again: 44 ns instead of 540 |
| `VICTORY_PATCH_JOB_WAKE` | Two threads no longer wake the same job thread | small, none seen in a stress |
| `VICTORY_HOOK_STREAM_TRY` | The frame does not wait for the streaming thread's pass over the mip lists. A mip may appear up to four frames later | nothing on average, some slow frames in a drive |
| `VICTORY_HOOK_POOL_CLOSE` | The written pages of the GPU page pool come from the title's list closes, not from page faults. It needs the heap feed's switches, see below | 2.5–4 thread-ms if its check passes |

### Tiers: less detail for speed

None of these is part of the parity group.

| Switch | Example | What changes |
|---|---|---|
| `VICTORY_HOOK_SETTINGS_TIER` | `gi:low,ai:medium` | The title's own quality levels, part by part, only ever lowered. `=log` changes nothing and logs the console's levels |
| `VICTORY_HOOK_VISUAL_TIER` | `probes:0.5,lights:0.7,lod-lights:0.7,series-s` | Light probes updated per frame, the distances at which lights without one of their own end, and the Series S values of the title's tuning numbers |
| `VICTORY_PATCH_POPULATION` | `cars:0.75,parked:0.75,people:0.75` | How many cars and people the title aims for (0.25 to 1). Whatever a script places is not affected |
| `VICTORY_PATCH_SERIES_S_LOD` | `1` | Series S detail distances for views other than the player's |

The parts of `VICTORY_HOOK_SETTINGS_TIER` are `gi`, `rt`, `sun`, `lamps`,
`soft`, `fog-light`, `fog-march`, `ambient`, `probes`, `mirrors`, `trees`,
`grass-shadows`, `hair` and `ai`, each with `low`, `medium`, `high` or `ultra`.
The levels that a console uses come from the title's data, so whether a part can
still go down is only known after a run with `=log`.

`ai:medium` and `ai:low` are the only setting found in the title that is tuned
for 60 frames a second: AI runs in slices at 20 or 10 Hz instead of 25, and its
intervals grow once a frame takes longer than 16.7 ms rather than 33.

## How a hook works

The code is in `crates/victory-loader/src/title_hooks/`.

- **A registry.** Each hook is one entry of `HOOKS`: a name, a switch, a class
  and a `plan` function. (`VICTORY_HOOK_TLS_INLINE` is the exception. It is part
  of `tls.rs`, because every image needs one of its two forms.)
- **Plan first, write later.** `plan` fills a `Draft` with edits. Each edit
  names the bytes that it expects. The draft refuses an edit whose bytes differ,
  that is not whole instructions, that overlaps another hook, or that cannot
  reach its target. A hook is written completely or not at all.
- **One build.** Nothing is planned unless the BLAKE3 of the file is that of
  1.0.2.1.
- **Two ways to change code.** A few bytes are replaced in place, or a call
  goes to a Rust function through a jump in memory near the image. When a hook
  still needs the original, the displaced instructions are moved, and their
  RIP-relative operands are corrected.
- **A line for each hook** at load: installed with its offsets, not needed on
  this PC, or left out and why. Every 10 seconds one thread writes a line for
  each hook that counts something. The hooks themselves never log, because some
  run inside the title's locks.
- **In-run comparisons.** In a diagnostics build, `VICTORY_AB` and
  `VICTORY_BENCH_AB` can flip `VICTORY_HOOK_RECORDERS`,
  `VICTORY_HOOK_WAVE_SHADOW` and `VICTORY_HOOK_STREAM_TRY` while the title runs.
  The other hooks need one run each way.

To add one, write a module with a `HOOK`, add it to `HOOKS` and to `value_for`
in `dry_run.rs`, and run the dry run.

## Checking against the title

Both checks read the user's own file, skip when `VICTORY_TITLE_EXE` is not set,
and print offsets only.

```sh
# On any host: every edit against the whole image.
VICTORY_TITLE_EXE=<exe> cargo test --release -p victory-loader --lib dry_run -- --nocapture
# On Windows (or wine): the loader's own path, then hooked title code on several threads.
VICTORY_TITLE_EXE=<exe> cargo test -p victory-loader --test title_hooks
```

The dry run proves for each edit that its place is unique, that it begins and
ends where instructions do, that it stays inside its function, and that no
direct branch, relocated pointer or base relocation touches its inside. With
`VICTORY_HOOKS_OUT=<folder outside the repository>` it writes the image before
and after for a disassembler. Do not commit or share that folder.

The instruction-length decoder that these checks rest on was compared with
iced-x86 over all 26.7 million instructions of the title.

## What to measure on Windows

1. **Parity hooks together**: house and drive, `VICTORY_TITLE_HOOKS=parity`
   against nothing. Compare the picture, the frame times and the thread-ms.
2. **One at a time**, for any that are to become default. For
   `VICTORY_HOOK_TLS_INLINE` an existing kernel trace gives the answer without a
   build: the share of samples in the page of thunks beside the image is the most
   it can win.
3. **`VICTORY_HOOK_POOL_CLOSE` in two steps.** First
   `VICTORY_VK_HEAP_CHECK=1 VICTORY_VK_HEAP_FEED_COVER=pool` in the house and in
   a drive. The log's `late` and `unfed` misses must both be 0. Only then
   replace the check with `VICTORY_VK_HEAP_FEED=1`. A missed page means stale
   constants on the card.
4. **Tiers**: run once with `VICTORY_HOOK_SETTINGS_TIER=log` for each console
   mode, then try the parts that are above `low`.
