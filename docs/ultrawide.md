# Ultrawide (21:9, 32:9, other wide shapes)

Wide output is Hor+: the title draws more of the world sideways, the HUD keeps
its 4K vertical scale and sits in the output's shape. 16:9 outputs
(1920x1080, 2560x1440, 3840x2160 ...) take none of these paths, but for one:
below 2160 lines on Series X the UI root and the pause-map cursor are patched
as for a wide size, so the interface keeps its 4K scale instead of being drawn
twice the size at 1920x1080 (`VICTORY_ULTRAWIDE_UI=0` and
`VICTORY_ULTRAWIDE_CURSOR=0` turn the two parts off there too).

Credit: the patch set (aspect snap, mode slot, UI root, pause-map and cursor
transform) follows mothercore's `ultrawide.rs` (GPL-3.0-or-later, read
2026-12-16). Stock bytes at each site are stored as BLAKE3 hashes only
(`crates/victory-loader/src/ultrawide.rs`); each group is written all-or-nothing
and only when every site still matches.

## Turning it on

| Setting | Effect |
|---|---|
| `VICTORY_OUTPUT=3440x1440` | A wide size (aspect 1.25..4.0, not 16:9, even, 1280..7680 x 720..4320) turns the patches on. The launcher sets this for a custom wide display size. |
| `VICTORY_ULTRAWIDE=0` | Kill switch: wide sizes are refused as before. |
| `VICTORY_ULTRAWIDE_UI=0` | Skip the UI root patch (HUD keeps the stock layout). |
| `VICTORY_ULTRAWIDE_CURSOR=0` | Skip the pause-map cursor patch. |
| `VICTORY_FIT_BARS=1` / `0` | Vulkan flip: always / never draw black bars. Default: bars only when the source is not 16:9, so a 16:9 source takes the old stretch path with no extra commands. |

## What it changes

- The title's scene memory is laid out for 2560x1440, so the scene is capped
  there (`scene_cap`); the upscaler (own scale, FFX, or DLSS) fills the output.
  DLSS Quality needs `ffx_mode >= 2` with the scale as a literal when the cap
  lowers it (`dlss_scale`).
- The aspect snap that forces 16:9 is skipped so the true aspect reaches the
  camera.
- The UI root gets (w * 2160 / h, 2160).
- The pause-map target and cursor are brought to the same stage.
- Vulkan flip: if the presented image and the swapchain differ in shape, the
  picture is kept in shape inside black bars instead of being stretched.

## Not verified

Written without a game or GPU run. Check at 3440x1440 (DLSS Quality and TAAU),
5120x1440, the pause-map cursor, and a 16:9 regression run.
