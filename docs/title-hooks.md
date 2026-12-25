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

### Streaming: textures and world in time

`VICTORY_HOOK_STREAM_LATE` is **off by default** (`=1` turns it on, as does
"Boost texture and road streaming" in the launcher, under Advanced). It is no
gain in speed: on six cores it trades frame rate for streaming detail and
sharper roads.

One thread of the title places all that was read from the disk, and once in each
pass over that work it asks for the levels that textures lack. It runs below
normal, under the title's job threads. In a drive on a 5600X they leave it no
processor, and its passes take up to 1 to 3 s. Roads and houses stay coarse for
as long. The hook lets a pass that has taken 60 ms go on at the level of the job
threads. Where a processor is free, no pass is that late and nothing changes.

Daytime city drive, 4K, 5600X and RTX 5070 Ti, by laps in one run (6 laps off, 2
on):

| | Off | On |
|---|---|---|
| A texture waits for the end of a pass, on average | 230 ms | 86 ms |
| Texture level sets that came in, a lap | 76,000 | 128,000 |
| Draws a frame | 6,810 | 8,210 |
| Median frame | 25.7 ms | 32.1 ms |
| p99 | 62.8 ms | 61.0 ms |

About 4 of the 6 ms are the world that is drawn now and was missing before (2.8
ms for 1,000 draws, from the laps without the hook alone).

### Fixes: a race of the title's own

On by default and switched like the parity hooks.

| Switch | What changes |
|---|---|
| `VICTORY_FIX_SHARED_TABLE_RACE` | A descriptor table that all lists share is written by one thread, and once. `=count` leaves the writes as they are and only counts |

The title builds 62 such tables a frame on several threads and takes no lock. A
second build is nearly harmless on the console. On a PC it points a table that
the card may be reading at constants that have not reached the card's memory
yet, or for a moment at none, and a shader that takes its loop bounds from them
can run until the device is lost.

Each table has a lock of its own now, held over the copy of the views, the block
of constants that some tables also have, and the flag that says the table is
built. A thread that comes second waits for these few stores and then leaves the
table alone. The table's callback, which may do anything, runs before the lock.
A thread that has waited 250 ms goes on without it.

The log's line every 10 seconds says how many finished tables were left alone
and how many of them were table `0x3c`, the one that has a shader of that kind.
It also counts the waits, and those that were given up: that number should
be 0.

### Tiers: less detail for speed

These are off by default. Only fewer cars and people showed a gain, and only from
about half on (measured below).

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

Measured in the city street walk (4K, DLSS Performance, 5600X and RTX 5070 Ti,
`247840dcd`, one run of three scored laps each, two of stock). ± is the spread
of the laps:

| | Median frame | fps | Draws | Card busy a frame |
|---|---|---|---|---|
| Stock | 25.3 ± 1.4, 25.4 ± 0.6 ms | 37.2, 38.1 | 8,330, 8,440 | 22.6, 22.4 ms |
| Settings `gi:low,ai:medium` | 26.1 ± 0.6 | 37.2 | 8,600 | 22.5 |
| Settings, every part at its cheapest | 25.0 ± 0.5 | 39.0 | 8,400 | 22.1 |
| Visual, as in the example above | 25.3 ± 0.5 | 38.4 | 8,470 | 22.4 |
| Series S detail distances | 25.6 ± 0.6 | 38.0 | 8,350 | 22.6 |
| Population 0.75 | 25.2 ± 0.5 | 38.6 | 8,290 | 22.5 |
| **Population 0.5** | **23.1 ± 0.7** | **42.2** | 7,780 | 21.0 |
| All four, at strong values | 21.9 ± 0.6 | 44.6 | 7,350 | 19.5 |

- Only the last two rows are clear of the noise. Population at a half is worth
  about 2.3 ms here. The streets are emptier, most visibly of parked cars, and
  the rest of the picture is the same.
- "Strong" adds the cheapest settings, `probes:0.125,lights:0.5,lod-lights:0.5,`
  `series-s` and the Series S distances to that. The further 1.2 ms is one run
  against one. Shadows of trees get hard edges, from the settings.
- In the city drive all four at strong values took 23.0 ± 1.2 ms against 25.2 ±
  0.4 and 24.2 ± 1.0 in two runs without them, of slightly older builds. That
  is not clear of the noise.
- None of these eight runs with tiers lost the device. An earlier drive with
  all four did, with the signature of a fault that also happens without them.
  One drive since is too little to clear them of it.
`ai:medium` and `ai:low` are the only setting found in the title that is tuned
for 60 frames a second: AI runs in slices at 20 or 10 Hz instead of 25, and its
intervals grow once a frame takes longer than 16.7 ms rather than 33.

### Memory: a card that is full

`VICTORY_HOOK_VRAM_BUDGET` is **on by default** (`=0` leaves it out), the other
is off.

| Switch | What changes |
|---|---|
| `VICTORY_HOOK_VRAM_BUDGET` | While card memory stays spilled into the PC's memory, the title keeps fewer streamed textures. Nothing changes otherwise |
| `VICTORY_LOG_BLOCK_ARENA` | Changes nothing. A line every 10 s says how much of the title's 2.2 GB arena of blocks is in use, and the peak |

The title streams textures into a pool of a fixed size, 6.1 GB on a Series X.
It knows nothing of other programs, the driver or QFV's own images, so the card
can be full while the pool is not. Windows then moves card memory to the PC's
memory and frames take several times as long. The hook puts a cap on the pool:

- It is set when 384 MB or more of ours have been off the card for ten seconds,
  to what is in use less what is missing. QFV gives up what nothing draws
  first, and that ends most small spills.
- All cuts together take at most a quarter of what was in use. A further cut
  waits 35 s, since QFV holds freed images for 30.
- It rises by 128 MB a second once the card holds as much of ours as before the
  cut, or 768 MB of room have been there for five seconds. Failing both, it
  rises after five minutes without such a spill, and the wait doubles each time
  that this was too early.
- It does not count while the title waits for a load.

The title gives textures back only when it wants to load others, so a cut has no
effect while the view stands still. The figures of the card come from the spill
watch, which runs on NVIDIA cards (`VICTORY_VK_SPILL_RECOVERY=1` starts it on
others).

Measured with card memory taken away on purpose (5600X, RTX 5070 Ti, 4K; one run
each way):

| | With | Without |
|---|---|---|
| Opening cutscene, 2.5 GB taken: its heaviest 30 s | 44 ms a frame | 98 ms |
| Lighter parts of it | 21-40 ms | 20-64 ms, some 2-5 ms faster than with it |
| City drive, 3.5 GB taken: from 40 s after on | 177 ms, 1.3 GB off the card | 311 ms, 2.4 GB |
| Cap gone after the memory came back | 33 and 35 s | |

While the cap holds, some surfaces can be soft: a road was in one of four frames
in the city, nothing was seen in the cutscene. Without anything taken away, the
cutscene did not spill and the hook did nothing. A limit of a quarter of the pool
was tried and dropped: 132 ms in the city, but roads lost their markings.

The arena's peak was 1,835 of 2,199 MB in a drive and 1,832 at the house, so at
most 366 MB could be won by binding it on demand. That was not thought worth
building.

### Fixes: crashes and hangs of the title's own

These are **on by default**. `VICTORY_TITLE_FIXES=0` leaves them all out, and a
fix's own switch (`=0`, `=1`) wins over that. They keep the picture and the game
as they are: no change of either, nor of the frame time, was seen at the house
and in a drive. None of the faults came up there, so that they are mended rests
on `tests/title_fixes.rs`, which makes each of them in the title's own code.

| Switch | Fault | Change |
|---|---|---|
| `VICTORY_FIX_MIXER_LOCK` | With no output to fill, the audio mixer returns with its lock held, and the next thread waits for ever | That way out unlocks too |
| `VICTORY_FIX_COMP_NULL` | Two functions read a component that may not be there (a crash in the main menu) | A missing one reads as zeros |
| `VICTORY_FIX_FRAME_POOL_INIT` | A thread that comes before the frame pools are set up traps. Another project counted about one start in 22 | It waits, then reads the pool again |
| `VICTORY_FIX_REFLECT_DOUBLE_FREE` | With reflections at full size, a change of resolution or quality level frees six objects twice | Shared pointers are cleared first |
| `VICTORY_FIX_RANGE_LOCK` | Two job threads can resize the same range at once, which breaks the allocator's list (a hang or a crash) | One lock around the whole step |
| `VICTORY_FIX_ELEMENT_POOL` | A full pool of elements traps | It answers "none", as for an unknown element |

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

These checks read the user's own file, skip when `VICTORY_TITLE_EXE` is not set,
and print offsets only.

```sh
# On any host: every edit against the whole image.
VICTORY_TITLE_EXE=<exe> cargo test --release -p victory-loader --lib dry_run -- --nocapture
# On Windows (or wine): the loader's own path, then hooked title code on several threads,
# and each fault made on purpose with its fix in.
VICTORY_TITLE_EXE=<exe> cargo test -p victory-loader --test title_hooks --test title_fixes
```

The second also runs the race of `VICTORY_FIX_SHARED_TABLE_RACE` in the title's
two table builders: with two threads, one of them held up in the middle, and with
six threads that come to one table at once, 3,000 times. With that switch set to
`count` it expects the table to be overwritten, which is what happens without the
hook, and prints how many threads had a torn table bound.

The dry run proves for each edit that its place is unique, that it begins and
ends where instructions do, that it stays inside its function, and that no
direct branch, relocated pointer or base relocation touches its inside. With
`VICTORY_HOOKS_OUT=<folder outside the repository>` it writes the image before
and after for a disassembler. Do not commit or share that folder.

The instruction-length decoder that these checks rest on was compared with
iced-x86 over all 26.7 million instructions of the title.
