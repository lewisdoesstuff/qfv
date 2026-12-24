# Hooks in the title's own calls

Most of a frame's processor time is the title's own code, and most of the card's
time is work that the title asks for. QFV changes a few of the title's functions
when it loads the image, so that they use memory in a way that suits a PC, or
ask for less.

## Switches

### Parity: the same picture and the same game

These are **on by default**. `VICTORY_TITLE_HOOKS=0` leaves them all out, and a
hook's own switch (`=0`, `=1`) wins over that. "Thread-ms" is processor time a
frame over all threads; 12 are 1 ms of a frame on a 5600X.

| Switch | What changes | Measured (5600X, RTX 5070 Ti) |
|---|---|---|
| `VICTORY_PATCH_CTX_CLEAR` | A command context is cleared with stores that stay in the cache. On Intel this also removes five exceptions per clear | about 400 clears a frame. At the house −3.2 ± 1.5 thread-ms and −0.25 ± 0.10 ms of the median frame |
| `VICTORY_HOOK_WAVE_SHADOW` | Wave heights are read from host memory, not from the card's memory over PCIe | −1.8 ± 1.1 thread-ms of the title's at the house: likely, not certain. Next to nothing lands in the city |
| `VICTORY_HOOK_TLS_INLINE` | The title's 53,246 reads of its thread-local storage take one load each, not a call to a thunk of ours | the thunks took 0.64 thread-ms at the house (kernel trace): about the most it can win. No frame-time gain was shown |
| `VICTORY_HOOK_INSERTQ` | 19 SSE4a instructions run without an exception each | not needed on AMD, where it changes nothing. Not measured on Intel: there it rests on its unit tests |

### Fixes: a race of the title's own

On by default and switched like the parity hooks.

| Switch | What changes |
|---|---|
| `VICTORY_FIX_SHARED_TABLE_RACE` | A descriptor table that all lists share, and that another thread has just finished, is not written a second time. `=count` still writes it and only counts |

The title builds 62 such tables a frame on several threads and takes no lock. A
second build is harmless on the console. On a PC it points a table that the card
may be reading at constants that have not reached the card's memory yet, and a
shader that takes its loop bounds from them can run until the device is lost.
The log's line every 10 seconds says how many second writes were met, and how
many of them were to table `0x3c`, the one that has a shader of that kind.

### Tiers: less detail for speed

These are off by default. All of them together went in and ran through one short
drive. An earlier run with them lost the device, with the signature of a fault
that also happens without them. What they gain has not been measured.

| Switch | Example | What changes |
|---|---|---|
| `VICTORY_HOOK_SETTINGS_TIER` | `gi:low,ai:medium` | The title's own quality levels, part by part, only ever lowered. `=log` changes nothing and logs the console's levels |
| `VICTORY_HOOK_VISUAL_TIER` | `probes:0.5,lights:0.7,lod-lights:0.7,series-s` | Light probes updated per frame, the distances at which lights without one of their own end, and the Series S values of the title's tuning numbers |
| `VICTORY_PATCH_POPULATION` | `cars:0.75,parked:0.75,people:0.75` | How many cars and people the title aims for (0.25 to 1). Whatever a script places is not affected |
| `VICTORY_PATCH_SERIES_S_LOD` | `1` | Series S detail distances for views other than the player's |

The parts of `VICTORY_HOOK_SETTINGS_TIER` take `low`, `medium`, `high` or
`ultra`. The levels that the title starts with:

| Level | Parts |
|---|---|
| high | `rt`, `sun`, `lamps`, `soft`, `mirrors`, `hair`, `ai` |
| medium | `gi`, `fog-light`, `fog-march`, `ambient`, `trees`, `grass-shadows` |
| low | `probes` (cannot go down) |

`ai:medium` and `ai:low` are the only setting found in the title that is tuned
for 60 frames a second: AI runs in slices at 20 or 10 Hz instead of 25, and its
intervals grow once a frame takes longer than 16.7 ms rather than 33.

## Tried and dropped

| Hook | Why |
|---|---|
| Page pool ranges published when a list is closed | Its check has to find no missed write. In a drive, 0 to 3 writes in 10 s were never published, which would mean stale constants |
| Audio buffers cleared in the cache | No gain (+1.4 ± 1.1 thread-ms). The clears take 0.02 ms a frame |
| Job threads woken once | It saves 1 to 2 wake-ups a frame of about 700 |

Not in yet, for want of a proven gain of their own:

| Hook | So far |
|---|---|
| A lock that running threads may take past sleepers | One clean run at the house: about 15 takes past sleepers a frame. No gain shown |
| A batch of command lists does not wait for idle recorders | Measured only together with other hooks |
| The frame does not wait for the streaming thread's pass over the mip lists | It left the pass out in about 5% of a drive's frames. Measured only together with other hooks |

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
  each hook that counts something. The hooks themselves never log.
- **In-run comparisons.** In a diagnostics build, `VICTORY_AB` and
  `VICTORY_BENCH_AB` can flip `VICTORY_HOOK_WAVE_SHADOW` while the title runs.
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

The second also runs the race of `VICTORY_FIX_SHARED_TABLE_RACE` in the title's
two table builders. With that switch set to `count` it expects the table to be
overwritten, which is what happens without the hook.

The dry run proves for each edit that its place is unique, that it begins and
ends where instructions do, that it stays inside its function, and that no
direct branch, relocated pointer or base relocation touches its inside. With
`VICTORY_HOOKS_OUT=<folder outside the repository>` it writes the image before
and after for a disassembler. Do not commit or share that folder.

The instruction-length decoder that these checks rest on was compared with
iced-x86 over all 26.7 million instructions of the title.
