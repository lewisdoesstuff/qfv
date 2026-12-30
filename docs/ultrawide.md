# Output sizes: ultrawide, below 4K, Series S above 1080p

The title is laid out for two outputs: 3840x2160 on Series X and 1920x1080 on
Series S. At any other size QFV changes the title's code in memory as it is
loaded, so that the picture, the interface and the memory fit. At those two
sizes, and at the title's own 16:9 sizes on Series S, the picture and the
interface are the title's own code.

- **Wide outputs** (21:9, 32:9, 16:10, ...) are Hor+: the vertical field of
  view stays and the sides show more. The HUD keeps its 4K proportions.
- **Below 4K on Series X** the interface is laid out for 4K and scaled to the
  output. Without this it is 1.5 times too large at 2560x1440 and twice too
  large at 1920x1080. The pause map draws its icons and place names straight
  on the output, so they are scaled where they are drawn.
- **Series S above 1080p** gets the memory it needs. Without it the title stops
  while it starts, at `title+0x56a2afd`.

## Choosing a size

In the launcher: **Display > Output resolution**. "Match monitor" takes the main
monitor's size. From the command line: `VICTORY_OUTPUT=3440x1440`. Both sides
must be even, 1280 to 7680 by 720 to 4320, with a shape between 5:4 and 4:1.

Without `VICTORY_OUTPUT` (or a `settings.ini` with a `resolution`) the output is
the console's own size. The size the title saved in its `settings.xml` is never
used: it may be from the other console.

The switches are in
[building-and-cli.md](building-and-cli.md#display-and-output-switches).

## Render scale without DLSS

The title has memory for a scene of 2560x1440: 67% at 4K, 74% at 3440x1440, 50%
at 5120x1440. A larger one used to stop it at `title+0x2219650`. If a larger one
is asked for, with `VICTORY_RENDER_SCALE` or DLAA, at an output of up to 4K's
pixels, the title's render target heap and alias pool are made larger before it
starts. At any other scale they are left as they are and cost nothing.

| Scene | Render target heap | Most used | Alias pool's most used |
|---|---|---|---|
| 2560x1440 | 2199 MB (stock) | 2068 MB | 669 MB |
| 3440x1440 | 2511 MB | | |
| 3840x2160 | 3200 MB | 2748 MB | 1293 MB |

The heap is card memory from the start. The alias pool takes memory only as
targets are put in it. The rest of the renderer's targets grow as well, so a card
with 24 GB or more is recommended: a 16 GB card runs a 3840x2160 scene with its
memory full, and may stutter or show blurry textures. If the card has no room for
the heap, it stays in the PC's memory, which is slower, and the log says
`class C not placed`.

`VICTORY_LARGE_RENDER_POOLS=0`, an output above 4K or another build of the title
leave the title's memory alone. The scene is then kept to 2560x1440.

## What is changed

Offsets are for the 1.0.2.1 executable. Every place is compared with the bytes
expected there first, and a group of places is written all or not at all.
Another build of the title is left alone, and the log says so.

| Group | Places | Applied at |
|---|---|---|
| Output arena (`output_memory.rs`) | `+0x247ad45`, `+0x247af25` | every size |
| Render target heap, alias pool (`output_memory.rs`) | `+0x6186268`, `+0x61862b8`, `+0x1d488ac` and the pool's page table (`+0x2473fa1`, `+0x2474079`, `+0x24740ec`, `+0x5eb278d`) | Series S above 1080p, either console above 4K or with a scene above 2560x1440 |
| Display modes | the table at `+0x615c0c0` | sizes the title has no mode for |
| Interface: layout size, composite, pause map and its cursor, pause submenus | `+0x1de410a`, `+0x4fa3227`, `+0x5eb2614` and 26 more | Series X except at 4K, Series S at other shapes than 16:9 |
| Pause map icons and place names (in the interface group) | `+0x52f2d68`, `+0x52f2f33`, `+0x2a60519` | the same; they do nothing on Series S |
| Cameras: aspect, five camera calls, field-of-view divisor | `+0x5e13216`, `+0x4163225`, `+0x4163240` and 6 more | shapes other than 16:9 |
| Button prompts | `+0x12a5002` | shapes other than 16:9 |
| Loading art | `+0x13cc090`, `+0x13cc16f` | shapes other than 16:9 |
| Safe zone floor | `+0x6c591e4`, `+0x2398522`, `+0x22c2b57` | wider than 16:9 |

The arena holds every copy of the back buffer, and on Series S of the
interface's plane: `copies * (surface(output) + surface(plane))`, rounded up to
2 MB, where `surface(w, h)` is `ceil(w/128) * ceil(h/128) * 64 KiB`. There are
two copies, or three with `VICTORY_TITLE_FRAMES`. `output_memory.rs` is the only
code that writes the arena's size. If it cannot, the title keeps two copies.

On Series S the title's own FidelityFX works at 1920x1080 only, so the title's
own upscaler is used at any other size.

## Black bars

If the picture and the window differ in shape, the picture keeps its shape and
the rest is black. The interface plane and generated frames go in the same
rectangle. `VICTORY_FIT_BARS=0` stretches the picture to the window.

## Known limits

- On outputs wider than 16:9 some title cards and the intro cutscene are
  stretched, as in VI-Ultrawide.
- On a wide output the loading art is shown whole, with black at its sides.
- On a wide output the dark strip behind the pause map's tabs is only as wide as
  a 16:9 screen.

## Tested

On an RTX 5070 Ti with a 2560x1440 monitor:

| Console and output | Looked at |
|---|---|
| Series S, 3440x1440 | scene, HUD, pause menu, pause map, black bars |
| Series X, 3440x1440 | scene, HUD, minimap, pause menu, a submenu, pause map, loading art |
| Series X, 2560x1440 | scene, HUD, minimap, pause menu, pause map |
| Series X, 3840x2160 | the same, for comparison |
| Series X, 1920x1080 | scene, HUD, minimap, pause menu, pause map |
| Series X, 1920x1080, render scale 1.0 | scene, HUD, loading screen |

Not run on the card: 32:9, outputs above 4K, and three copies
(`VICTORY_TITLE_FRAMES`) with the new arena.

## Sources

- [VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) `9f5c60f` (MIT): the
  interface, camera, prompt, loading-art and safe-zone patches, and the pool
  sizes. Its licence is in `crates/victory-loader/src/ultrawide/ui.rs`.
- [tequila](https://github.com/recompdev/tequila) `207a096` (GPL-3.0-or-later):
  the output arena's sum; which pools a full-size 4K scene needs
  (`enlarge_render_pools`).
- [Darner](https://codeberg.org/TrustNo1-Coder/VIctory-NVIDIA) `70ad47f92`
  (GPL-3.0-or-later): the same (`heap_budget.rs`).
