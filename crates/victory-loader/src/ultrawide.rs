//! Output sizes of any shape: 21:9, 32:9, 16:10 and custom ones
//! (`VICTORY_OUTPUT=3440x1440`), the picture drawn Hor+ (the field of view
//! stays the title's own vertical one; a wider output shows more at the
//! sides). Off for every 16:9 size: [`parse`] never answers one, so the five
//! modes of [`crate::resolution::MODES`] take exactly the code path they
//! always did. `VICTORY_ULTRAWIDE=0` (or `off`) turns the whole feature off
//! and a wide size is then refused like any other size the title has no mode
//! for.
//!
//! What the title does at a size that is not 16:9 (game_scarlett_master.exe
//! 1.0.2.1, image offsets), and what is changed here:
//!
//! - **Output size and the display mode table.** The output itself is
//!   [`crate::resolution::OUTPUT`]'s patch (any size works there). The title's
//!   own display mode list (+0x615c0c0) is looked up by its settings code;
//!   its second entry (1664x936 at 60 Hz) is made the asked size so that an
//!   exact match exists, the 3840x2160 entry staying as it is.
//! - **Aspect ratio.** +0x875aa0 copies the true aspect of the screen into the
//!   aspect global (+0x8013340) and +0x5e131e0 then overwrites it with one of
//!   two constants chosen by `width * 2 > height * 3` (anything wider than
//!   3:2 gets the 16:9 one): the projection is then 16:9 on a 21:9 target.
//!   The overwriting store (+0x5e13216) is made `nop`s, so the true aspect
//!   stays. (Both forks that drew a wider scene without this patch showed a
//!   seam past the 2560th column and a ghosted half head.)
//! - **Scene size.** The title's memory is laid out for a scene of at most
//!   2560x1440 (Series X: 2/3 of 3840x2160). A scene wider than that is what
//!   put the seam at 2560/3440 = 74.4% in the forks that took the scale 1.0.
//!   [`scene_cap`] keeps every scale (the title's own, FidelityFX's, DLSS's)
//!   at or below the fraction of the output that stays inside 2560x1440; at
//!   3440x1440 the stock 2/3 gives 2293x960, inside it, and nothing changes.
//! - **Back buffer pool.** The pool's left-over check (+0x247af25, an `int3`
//!   unless 2 MB or less are left) is jumped over, as for any size but
//!   3840x2160 ([`crate::resolution::POOL_CHECK`]).
//! - **Interface.** The UI root layout size (+0x92d7924/+0x92d7928, written at
//!   +0x1de410a) is made `(width * 2160 / height, 2160)` (5160x2160 at
//!   3440x1440), so the HUD, phone, missions and minimap keep their 4K
//!   vertical scale and their 21:9 proportions instead of being stretched; the
//!   pause map's target keeps the output size (three loads/calls repointed).
//!   Only below 2160 lines, and not on Series S (`VICTORY_ULTRAWIDE_UI=0`: not).
//!   The title's own 16:9 sizes below 2160 lines (1920x1080, 2560x1440, ...)
//!   get this and the cursor's part too, and nothing else of this module:
//!   Series X's interface is authored for 2160 lines, and a UI root of
//!   1920x1080 draws it twice the size ([`asked_sixteen_nine`]).
//! - **Pause map cursor.** The map's cursor, hover and waypoint clicks are
//!   taken in the output's pixels and brought to the UI root's by a scale and
//!   an offset (`VICTORY_ULTRAWIDE_CURSOR=0`: not). Without it the cursor
//!   lands off its mark once the UI root differs from the output.
//!
//! From mothercore (<https://github.com/motherforge/mothercore>, formerly
//! Project Luna, GPL-3.0-or-later; its `apps/mothercore/src/ultrawide.rs`,
//! read 2026-12-16): the places patched and the code written there, here
//! rewritten with our own names, the stock bytes of every place kept only as
//! BLAKE3 hashes (nothing of the title is in this repository), and the scene
//! cap, the switches and the tests added. Every place is checked against its
//! hash first and a group of places is written all or not at all; another
//! build of the title is left alone, said so.

use crate::resolution::Patched;

/// The widest and narrowest shapes taken (width / height): 4:5 beyond 32:9 on
/// one side is no monitor, 5:4 on the other is no widescreen.
const MIN_ASPECT: f64 = 1.25;
const MAX_ASPECT: f64 = 4.0;
/// A size within this of 16:9 is 16:9 (1.7778 +- 0.02: 1366x768, 2194x1234).
const SIXTEEN_NINE_TOLERANCE: f64 = 0.02;
/// The sizes taken.
const WIDTHS: std::ops::RangeInclusive<u32> = 1280..=7680;
const HEIGHTS: std::ops::RangeInclusive<u32> = 720..=4320;

/// The scene the title's memory is laid out for (Series X): no scene wider or
/// taller than this.
pub const SCENE_MAX: (u32, u32) = (2560, 1440);
/// The title's own render scale, 2/3, which the stock image sets.
pub const STOCK_SCALE: f32 = 2.0 / 3.0;

/// `VICTORY_ULTRAWIDE=0` (or `off`): no wide output at all.
pub fn enabled() -> bool {
    !std::env::var("VICTORY_ULTRAWIDE").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// `VICTORY_ULTRAWIDE_<part>=0`: that part left stock.
fn part_enabled(part: &str) -> bool {
    !std::env::var(format!("VICTORY_ULTRAWIDE_{part}")).is_ok_and(|v| v.trim() == "0")
}

/// Whether `w`x`h` is a shape that is not 16:9 (and no extreme one).
pub fn is_wide_shape(w: u32, h: u32) -> bool {
    if w == 0 || h == 0 {
        return false;
    }
    let aspect = f64::from(w) / f64::from(h);
    (MIN_ASPECT..=MAX_ASPECT).contains(&aspect)
        && (aspect - 16.0 / 9.0).abs() > SIXTEEN_NINE_TOLERANCE
}

/// `WxH` as a wide output: a shape that is not 16:9 ([`is_wide_shape`]), both
/// even, 1280..=7680 by 720..=4320. `None` for a 16:9 size (the five modes
/// are [`crate::resolution::parse_output`]'s), for anything else, and always
/// with `VICTORY_ULTRAWIDE=0`.
pub fn parse(spec: &str) -> Option<(u32, u32)> {
    if !enabled() {
        return None;
    }
    parse_size(spec)
}

/// [`parse`] without the switch.
pub fn parse_size(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h): (u32, u32) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (WIDTHS.contains(&w) && HEIGHTS.contains(&h) && w % 2 == 0 && h % 2 == 0 && is_wide_shape(w, h))
        .then_some((w, h))
}

/// The wide output `VICTORY_OUTPUT` asks for, if it does.
pub fn asked() -> Option<(u32, u32)> {
    std::env::var("VICTORY_OUTPUT").ok().and_then(|s| parse(&s))
}

/// The 16:9 output below 2160 lines `VICTORY_OUTPUT` asks for, if it does:
/// one of the title's own modes ([`crate::resolution::MODES`]). Its
/// interface is laid out as the 4K one ([`apply`]); the aspect and the
/// display mode table are left alone.
pub fn asked_sixteen_nine() -> Option<(u32, u32)> {
    let spec = std::env::var("VICTORY_OUTPUT").ok()?;
    crate::resolution::parse_output(&spec).filter(|&(_, h)| h < 2160)
}

/// The title's own render scale just under 1.0, for an output whose
/// interface is laid out as the 4K one. At exactly 1.0 the title takes
/// another path (no upscale pass) and draws the frame in the UI root's
/// pixels straight into the back buffer: with a 3840x2160 root on a
/// 1920x1080 output only the top left quarter is seen. At 0.999 the scene is
/// two lines and two columns short (1918x1078) and the picture is right.
pub const UNDER_FULL_SCALE: f32 = 0.999;

/// `scale` for the title's own upscaler at `output`: [`UNDER_FULL_SCALE`]
/// in place of 1.0 where the interface's patch moves the UI root off the
/// output size (an output below 2160 lines, the part not turned off).
pub fn interface_scale(output: (u32, u32), scale: f32) -> f32 {
    if output.1 < 2160 && part_enabled("UI") {
        scale.min(UNDER_FULL_SCALE)
    } else {
        scale
    }
}

/// The largest scale of the output the title's memory takes: the scene
/// (`size * scale`, truncated by the title) stays inside [`SCENE_MAX`], and
/// is never above the output. 1.0 for a size that already fits (2560x1080),
/// 0.744 at 3440x1440 (the stock 2/3 is under it), 0.5 at 5120x1440.
pub fn scene_cap((w, h): (u32, u32)) -> f32 {
    let fit = |max: u32, v: u32| if v == 0 { 1.0 } else { max as f32 / v as f32 };
    fit(SCENE_MAX.0, w).min(fit(SCENE_MAX.1, h)).min(1.0)
}

/// `scale` kept inside [`scene_cap`] of `size`.
pub fn capped(size: (u32, u32), scale: f32) -> f32 {
    scale.min(scene_cap(size))
}

/// Whether a scene of the output's full size (DLAA) fits the title's memory
/// at `size`: it does when the output itself is inside [`SCENE_MAX`].
pub fn full_size_fits((w, h): (u32, u32)) -> bool {
    w <= SCENE_MAX.0 && h <= SCENE_MAX.1
}

/// DLSS's FidelityFX quality mode and scene scale for the wide output asked
/// for (`VICTORY_OUTPUT`), if there is one and the scale is above what its
/// memory takes: the mode becomes at least Balanced's, so that the scale
/// written is the one the title loads (its Quality mode loads the stock 2/3
/// constant, which is shared with other code and never written). Anything
/// else comes back as it was.
pub fn dlss_scale(ffx_mode: u8, scale: f32) -> (u8, f32) {
    let Some(size) = asked() else {
        return (ffx_mode, scale);
    };
    let cap = capped(size, scale);
    if cap < scale {
        (ffx_mode.max(2), cap)
    } else {
        (ffx_mode, scale)
    }
}

/// A place in the title's image whose stock bytes are known by hash only.
struct Stock {
    at: usize,
    len: usize,
    what: &'static str,
    /// BLAKE3 of the stock bytes, hex.
    hash: &'static str,
}

/// The second entry of the display mode table (+0x615c0c0): width, height,
/// refresh numerator and denominator.
const MODE_SLOT: Stock = Stock {
    at: 0x0615_c0d0,
    len: 16,
    what: "display mode table, second entry",
    hash: "04c1902e64d49670e5a01c148f1461ae5ca1ae726126b08f7b208c6f767b3869",
};
/// +0x5e131e0's store of the snapped aspect: `vmovss [aspect], xmm0`.
const ASPECT_STORE: Stock = Stock {
    at: 0x05e1_3216,
    len: 8,
    what: "aspect ratio snap",
    hash: "8b8bd25980b3c32b25a9871ec53b19cdafeffb490b892b259f4d992659fe22ae",
};
/// The UI root layout size taken from the settings, +0x1de410a to +0x1de4137.
const UI_ROOT: Stock = Stock {
    at: 0x01de_410a,
    len: 45,
    what: "UI root layout size",
    hash: "4e7f38e4b417eb335ecc7ed19f83d73f5341125ff676b2928aa7cd2116c9158f",
};
/// The words the UI root layout size is kept in.
const UI_ROOT_SIZE: usize = 0x092d_7924;
/// The pause map's target size: height and width loads (a `vcvtsi2ss` of the
/// UI root each), and the call whose vtable slot answers the size check.
const MAP_HEIGHT: Stock = Stock {
    at: 0x0183_3fe3,
    len: 8,
    what: "pause map target height",
    hash: "c2da1fe12109e408809ddac60cb4c81f979051cd15bfcef9f0ec87770e77af5c",
};
const MAP_WIDTH: Stock = Stock {
    at: 0x0183_3fed,
    len: 8,
    what: "pause map target width",
    hash: "b9ef6fcbe9b11cd7289da8553210ab0b9d69cc2174c5d4bf9b73e83868219c4f",
};
const MAP_CHECK: Stock = Stock {
    at: 0x02a6_1641,
    len: 3,
    what: "pause map target size check",
    hash: "06bbc4f9705833e72b47a044fcc8108577b83c83bdac75bc96ea40b5adfa59e5",
};
/// The words the output size is kept in (written beside the UI root's).
const OUTPUT_WIDTH_KEPT: usize = 0x08fd_c560;
const OUTPUT_HEIGHT_KEPT: usize = 0x091a_c9fc;

/// The pause map cursor: the normalised getter and its physical helpers, the
/// normalised-to-pixels function (and the UI transform made inside it), the
/// UI binding, and five places that read the cursor's physical position.
const CURSOR_NORM: Stock = Stock {
    at: 0x0232_4330,
    len: 80,
    what: "pause map cursor normalised getter",
    hash: "95bc78e4fa5c42b680522e0249115e016ffc6fd650186eae9c9e1a1b54f3b9be",
};
const CURSOR_NORM_TO_PX: Stock = Stock {
    at: 0x0232_4770,
    len: 64,
    what: "pause map cursor normalised to pixels",
    hash: "ba2dea3b4574c886e4592193ba285f9a810c2d4298dbb7268de371bb8c0a8e04",
};
const CURSOR_SET_UI: Stock = Stock {
    at: 0x0232_4701,
    len: 36,
    what: "pause map cursor UI binding",
    hash: "090af97e9eb6a8ff62046d2a1cb3e39f24253fe7514091d1c6cfcd416f264fd8",
};
const CURSOR_PASS: Stock = Stock {
    at: 0x0232_474a,
    len: 4,
    what: "pause map cursor physical handoff",
    hash: "8059c389613ffb43ad81c4ea1b50f6709d3d12e832f9360b199a80640806ba2e",
};
const CURSOR_GET: Stock = Stock {
    at: 0x0232_40fa,
    len: 8,
    what: "pause map cursor physical getter",
    hash: "6c3777aee94ce1d0191900ef3789ce1faf168f3acb7251ff1cc4af2d95bf0c93",
};
const CURSOR_UNPROJECT: Stock = Stock {
    at: 0x0232_4f1d,
    len: 8,
    what: "pause map cursor physical unproject",
    hash: "6c3777aee94ce1d0191900ef3789ce1faf168f3acb7251ff1cc4af2d95bf0c93",
};
const CURSOR_HOVER: Stock = Stock {
    at: 0x0232_2fec,
    len: 8,
    what: "pause map cursor physical hover",
    hash: "b0f0cd838768406808f27526342ebd0e6720f15974e39ac1395f79a913722776",
};
const CURSOR_MARKER: Stock = Stock {
    at: 0x0232_415d,
    len: 8,
    what: "pause map cursor physical marker click",
    hash: "81b1700884e58b19cc7edb6ec843b67a6d6e2d2ad04dba563135cebecdaf5efe",
};
/// The cursor setter the UI binding calls (+0x23247b0).
const CURSOR_SET_PROP: usize = 0x0232_47b0;

/// Where, in the cursor code made below, each helper starts and its data.
const HELPER_RSI: usize = 0x0b;
const HELPER_RDI: usize = 0x15;
const HELPER_RCX_XMM6: usize = 0x26;
const DATA_SIZE: usize = 0x40;
const PX_TO_UI: usize = 0x12;
const DATA_SCALE: usize = 0x30;
const DATA_OFFSET: usize = 0x38;

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// The mode table entry for `size`: 60 Hz.
pub fn mode_slot_code((w, h): (u32, u32)) -> Vec<u8> {
    let mut c = Vec::with_capacity(16);
    for v in [w, h, 60, 1] {
        c.extend(v.to_le_bytes());
    }
    c
}

/// The UI root layout size of an output: its height scaled to 2160, the
/// width by the output's shape (both even), as the 4K interface is authored.
pub fn ui_root_size((w, h): (u32, u32)) -> (u32, u32) {
    let k = 2160.0 / h as f32;
    let even = |v: f32| (v.round() as u32) & !1;
    (even(w as f32 * k), even(h as f32 * k))
}

/// `mov dword [UI root + 4 i], v` for the width then the height, `nop`s after.
pub fn ui_root_code((w, h): (u32, u32)) -> Vec<u8> {
    let mut c = Vec::with_capacity(UI_ROOT.len);
    for (i, v) in [w, h].into_iter().enumerate() {
        c.extend([0xc7, 0x05]);
        c.extend(rel(UI_ROOT_SIZE + 4 * i, UI_ROOT.at + c.len() + 8));
        c.extend(v.to_le_bytes());
    }
    c.resize(UI_ROOT.len, 0x90);
    c
}

/// `vcvtsi2ss xmm<n>, xmm<n>, [kept output word]` in place of the load of the
/// UI root: `op` is the instruction's first four bytes (VEX prefix, opcode
/// and ModRM, which name the registers), read from the title's own bytes.
fn repoint_load(site: &Stock, op: [u8; 4], to: usize) -> Vec<u8> {
    let mut c = op.to_vec();
    c.extend(rel(to, site.at + 8));
    c
}

/// What the pause map's size loads become: the output's height and width.
fn map_height_code(op: [u8; 4]) -> Vec<u8> {
    repoint_load(&MAP_HEIGHT, op, OUTPUT_HEIGHT_KEPT)
}
fn map_width_code(op: [u8; 4]) -> Vec<u8> {
    repoint_load(&MAP_WIDTH, op, OUTPUT_WIDTH_KEPT)
}

/// The scale and offsets bringing an output pixel to the UI root's 3840x2160
/// stage: `None` when they are the identity.
pub fn cursor_transform((w, h): (u32, u32)) -> Option<(f32, f32, f32)> {
    let scale = (w as f32 / 3840.0).min(h as f32 / 2160.0);
    let inv = 1.0f32 / scale;
    let off_x = 1920.0 - w as f32 * 0.5 * inv;
    let off_y = 1080.0 - h as f32 * 0.5 * inv;
    if (inv - 1.0).abs() <= 1e-4 && off_x.abs() <= 1e-2 && off_y.abs() <= 1e-2 {
        None
    } else {
        Some((inv, off_x, off_y))
    }
}

/// The normalised getter's place, 80 bytes: three helpers that answer the
/// cursor's normalised position (+0xa8 of its object) as it is, or times the
/// output size, then the output size as data.
fn cursor_norm_code((w, h): (u32, u32)) -> Vec<u8> {
    let at = CURSOR_NORM.at;
    let data = at + DATA_SIZE;
    let mut c = Vec::with_capacity(CURSOR_NORM.len);
    c.extend([0x48, 0x8b, 0x81, 0xa8, 0, 0, 0]); // mov rax, [rcx+0xa8]
    c.extend([0x48, 0x89, 0x02]); // mov [rdx], rax
    c.push(0xc3); // ret
    debug_assert_eq!(c.len(), HELPER_RSI);
    c.extend([0xc5, 0xfb, 0x10, 0x86, 0xa8, 0, 0, 0]); // vmovsd xmm0, [rsi+0xa8]
    c.extend([0xeb, 0x08]); // jmp +8
    debug_assert_eq!(c.len(), HELPER_RDI);
    c.extend([0xc5, 0xfb, 0x10, 0x87, 0xa8, 0, 0, 0]); // vmovsd xmm0, [rdi+0xa8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+size]
    c.extend(rel(data, at + c.len() + 4));
    c.push(0xc3); // ret
    debug_assert_eq!(c.len(), HELPER_RCX_XMM6);
    c.extend([0xc5, 0xfb, 0x10, 0xb1, 0xa8, 0, 0, 0]); // vmovsd xmm6, [rcx+0xa8]
    c.extend([0xc5, 0xc8, 0x59, 0x35]); // vmulps xmm6, xmm6, [rip+size]
    c.extend(rel(data, at + c.len() + 4));
    c.push(0xc3); // ret
    debug_assert!(c.len() <= DATA_SIZE);
    c.resize(DATA_SIZE, 0xcc);
    for v in [w as f32, h as f32, 0.0, 0.0] {
        c.extend(v.to_le_bytes());
    }
    debug_assert_eq!(c.len(), CURSOR_NORM.len);
    c
}

/// The normalised-to-pixels function's place, 64 bytes: pixels = normalised
/// times the output size; and, at [`PX_TO_UI`], the UI position = pixels
/// times `inv` plus the offsets; the two constants as data.
fn cursor_norm_to_px_code(inv: f32, off_x: f32, off_y: f32) -> Vec<u8> {
    let at = CURSOR_NORM_TO_PX.at;
    let size = CURSOR_NORM.at + DATA_SIZE;
    let mut c = Vec::with_capacity(CURSOR_NORM_TO_PX.len);
    c.extend([0xc4, 0xc1, 0x7b, 0x10, 0x00]); // vmovsd xmm0, [r8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+size]
    c.extend(rel(size, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x11, 0x02]); // vmovsd [rdx], xmm0
    c.push(0xc3); // ret
    debug_assert_eq!(c.len(), PX_TO_UI);
    c.extend([0xc5, 0xfb, 0x10, 0x0b]); // vmovsd xmm1, [rbx]
    c.extend([0xc5, 0xf0, 0x59, 0x0d]); // vmulps xmm1, xmm1, [rip+scale]
    c.extend(rel(at + DATA_SCALE, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x10, 0x15]); // vmovsd xmm2, [rip+offset]
    c.extend(rel(at + DATA_OFFSET, at + c.len() + 4));
    c.extend([0xc5, 0xf0, 0x58, 0xca]); // vaddps xmm1, xmm1, xmm2
    c.extend([0xc5, 0xfb, 0x11, 0x4b, 0xf8]); // vmovsd [rbx-8], xmm1
    c.push(0xc3); // ret
    debug_assert_eq!(c.len(), DATA_SCALE);
    for v in [inv, inv, off_x, off_y] {
        c.extend(v.to_le_bytes());
    }
    debug_assert_eq!(c.len(), CURSOR_NORM_TO_PX.len);
    c
}

/// The UI binding's place, 36 bytes: the UI position through [`PX_TO_UI`],
/// then the title's two setter calls on the cursor's object.
fn cursor_set_ui_code() -> Vec<u8> {
    let at = CURSOR_SET_UI.at;
    let px_to_ui = CURSOR_NORM_TO_PX.at + PX_TO_UI;
    let mut c = Vec::with_capacity(CURSOR_SET_UI.len);
    c.push(0xe8); // call px_to_ui
    c.extend(rel(px_to_ui, at + c.len() + 4));
    c.extend([0x48, 0x8d, 0xb7, 0x40, 0x01, 0, 0]); // lea rsi, [rdi+0x140]
    c.extend([0x48, 0x89, 0xf1]); // mov rcx, rsi
    c.push(0xe8); // call setter
    c.extend(rel(CURSOR_SET_PROP, at + c.len() + 4));
    c.extend([0xc5, 0xfa, 0x10, 0x4b, 0xfc]); // vmovss xmm1, [rbx-4]
    c.extend([0x48, 0x8d, 0x4e, 0x04]); // lea rcx, [rsi+4]
    c.push(0xe8); // call setter
    c.extend(rel(CURSOR_SET_PROP, at + c.len() + 4));
    c.resize(CURSOR_SET_UI.len, 0x90);
    c
}

/// `call helper` and `nop`s over a load of the cursor's physical position.
fn cursor_call_code(site: &Stock, helper: usize) -> Vec<u8> {
    let mut c = vec![0xe8];
    c.extend(rel(helper, site.at + 5));
    c.resize(site.len, 0x90);
    c
}

/// One place to write: its stock bytes' hash and what goes there.
type Write<'a> = (&'a Stock, Vec<u8>);

/// Whether the bytes of `image` at `site` are the stock ones.
fn stock_holds(image: &[u8], site: &Stock) -> bool {
    image
        .get(site.at..site.at + site.len)
        .is_some_and(|b| blake3::hash(b).to_hex().as_str() == site.hash)
}

/// The groups of writes for `size`: (name, writes). The writes are made from
/// the title's own bytes where an instruction's registers are kept (`read`
/// gives the bytes at a place). `wide`: a shape that is not 16:9; a 16:9
/// size gets the interface's groups alone.
fn groups(
    size: (u32, u32),
    wide: bool,
    series_s: bool,
    read: &dyn Fn(&Stock) -> Option<Vec<u8>>,
) -> Vec<(&'static str, Vec<Write<'static>>)> {
    let mut out: Vec<(&'static str, Vec<Write<'static>>)> = Vec::new();
    if wide {
        out.push((
            "mode and aspect",
            vec![
                (&MODE_SLOT, mode_slot_code(size)),
                (&ASPECT_STORE, vec![0x90; ASPECT_STORE.len]),
            ],
        ));
    }
    if !series_s && size.1 < 2160 && part_enabled("UI") {
        let op = |site: &Stock| -> Option<[u8; 4]> { read(site)?.get(..4)?.try_into().ok() };
        if let (Some(h_op), Some(w_op)) = (op(&MAP_HEIGHT), op(&MAP_WIDTH)) {
            out.push((
                "interface",
                vec![
                    (&UI_ROOT, ui_root_code(ui_root_size(size))),
                    (&MAP_HEIGHT, map_height_code(h_op)),
                    (&MAP_WIDTH, map_width_code(w_op)),
                    // `call [rax+0x30]` becomes `call [rax+0x18]`: the map's
                    // size check asks the output's size, not the UI root's.
                    (&MAP_CHECK, vec![0xff, 0x50, 0x18]),
                ],
            ));
        }
    }
    if !series_s && part_enabled("CURSOR") {
        if let Some((inv, off_x, off_y)) = cursor_transform(size) {
            let rdi = CURSOR_NORM.at + HELPER_RDI;
            let rsi = CURSOR_NORM.at + HELPER_RSI;
            let rcx = CURSOR_NORM.at + HELPER_RCX_XMM6;
            out.push((
                "pause map cursor",
                vec![
                    (&CURSOR_NORM, cursor_norm_code(size)),
                    (
                        &CURSOR_NORM_TO_PX,
                        cursor_norm_to_px_code(inv, off_x, off_y),
                    ),
                    (&CURSOR_SET_UI, cursor_set_ui_code()),
                    (&CURSOR_PASS, vec![0xc5, 0xfb, 0x10, 0x03]), // vmovsd xmm0, [rbx]
                    (&CURSOR_GET, cursor_call_code(&CURSOR_GET, rdi)),
                    (&CURSOR_UNPROJECT, cursor_call_code(&CURSOR_UNPROJECT, rdi)),
                    (&CURSOR_HOVER, cursor_call_code(&CURSOR_HOVER, rsi)),
                    (&CURSOR_MARKER, cursor_call_code(&CURSOR_MARKER, rcx)),
                ],
            ));
        }
    }
    out
}

/// Applies the wide output's patches for the output `VICTORY_OUTPUT` asks for
/// (none if it asks for no wide one, or for the kill switch), one line each
/// group in the log and on standard output. A 16:9 size below 2160 lines
/// gets the interface's and the pause map cursor's alone
/// ([`asked_sixteen_nine`]; not on Series S). The output size itself and the
/// back buffer pool are [`crate::resolution::apply_asked`]'s.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, image_size: usize, series_s: bool) {
    let (size, wide) = match (asked(), asked_sixteen_nine()) {
        (Some(size), _) => (size, true),
        (None, Some(size)) if !series_s => (size, false),
        _ => return,
    };
    // SAFETY: the caller's promise; read only here.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, image_size) };
    let read = |s: &Stock| image.get(s.at..s.at + s.len).map(<[u8]>::to_vec);
    let mut done = 0usize;
    let mut total = 0usize;
    for (name, writes) in groups(size, wide, series_s, &read) {
        total += 1;
        if let Some(bad) = writes.iter().find(|(s, _)| !stock_holds(image, s)) {
            tracing::warn!(
                group = name,
                site = format_args!("{:#x}", bad.0.at),
                what = bad.0.what,
                "ultrawide: not patched, the title's bytes there are not the ones expected (another build?)"
            );
            println!(
                "ultrawide      {name}: not patched, {} at title+{:#x} is not stock",
                bad.0.what, bad.0.at
            );
            continue;
        }
        let mut ok = true;
        for (site, code) in &writes {
            debug_assert!(code.len() <= site.len);
            // SAFETY: inside the image (checked by `stock_holds`), its bytes
            // are the stock ones, nothing runs it yet.
            if let Patched::Failed(why) = unsafe { crate::resolution::poke(base + site.at, code) } {
                tracing::warn!(
                    group = name,
                    what = site.what,
                    why,
                    "ultrawide: not patched"
                );
                ok = false;
                break;
            }
        }
        if ok {
            done += 1;
            tracing::info!(group = name, w = size.0, h = size.1, "ultrawide: patched");
        }
    }
    if wide {
        println!(
            "ultrawide      {}x{} patches applied ({done}/{total} groups)",
            size.0, size.1
        );
    } else if total > 0 {
        println!(
            "interface      {}x{}: laid out as at 2160 lines ({done}/{total} groups)",
            size.0, size.1
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_nine_is_never_wide() {
        for s in [
            "1280x720",
            "1664x936",
            "1920x1080",
            "2560x1440",
            "3840x2160",
            "7680x4320",
        ] {
            assert_eq!(parse_size(s), None, "{s}");
        }
        // Near 16:9 (sold as such) is 16:9.
        assert_eq!(parse_size("1366x768"), None);
        assert_eq!(parse_size("2194x1234"), None);
    }

    #[test]
    fn wide_sizes_parse() {
        for (s, size) in [
            ("3440x1440", (3440, 1440)),
            (" 5120X1440 ", (5120, 1440)),
            ("2560x1080", (2560, 1080)),
            ("3840x1600", (3840, 1600)),
            ("5120x2160", (5120, 2160)),
            ("3840x1080", (3840, 1080)),
            ("2560x1600", (2560, 1600)),
            ("1280x1024", (1280, 1024)),
        ] {
            assert_eq!(parse_size(s), Some(size), "{s}");
        }
        for s in [
            "",
            "wide",
            "3440",
            "3440x",
            "x1440",
            "3441x1440",
            "3440x1441",
            "1200x720",
            "7682x1440",
            "3440x600",
            "9000x1440",
            "6000x1000",
            "1000x1000x1",
            "-3440x1440",
        ] {
            assert_eq!(parse_size(s), None, "{s}");
        }
    }

    #[test]
    fn the_scene_stays_inside_the_titles_memory() {
        let inside = |size: (u32, u32), scale: f32| {
            let (w, h) = (size.0 as f32 * scale, size.1 as f32 * scale);
            w as u32 <= SCENE_MAX.0 && h as u32 <= SCENE_MAX.1
        };
        for size in [
            (3440, 1440),
            (5120, 1440),
            (2560, 1080),
            (3840, 1600),
            (5120, 2160),
            (3840, 1080),
            (7680, 2160),
            (2560, 1600),
        ] {
            let cap = scene_cap(size);
            assert!(cap > 0.0 && cap <= 1.0, "{size:?} {cap}");
            assert!(inside(size, cap), "{size:?} at its cap {cap}");
            // The stock scale, capped, fits too.
            assert!(inside(size, capped(size, STOCK_SCALE)), "{size:?}");
        }
        // The stock 2/3 is under the cap at 21:9 1440p: nothing changes there.
        assert_eq!(capped((3440, 1440), STOCK_SCALE), STOCK_SCALE);
        assert_eq!(scene_cap((2560, 1080)), 1.0);
        assert_eq!(scene_cap((5120, 1440)), 0.5);
        // DLSS Quality (2/3) at 32:9 must go down to the cap.
        assert!(capped((5120, 1440), 2.0 / 3.0) < 2.0 / 3.0);
    }

    #[test]
    fn full_size_scene_fits_only_inside_the_title_memory() {
        assert!(full_size_fits((2560, 1080)));
        assert!(full_size_fits((2560, 1440)));
        assert!(!full_size_fits((3440, 1440)));
        assert!(!full_size_fits((2560, 1600)));
    }

    #[test]
    fn a_full_scale_is_kept_just_under_one_where_the_ui_root_is_moved() {
        assert_eq!(interface_scale((1920, 1080), 1.0), UNDER_FULL_SCALE);
        assert_eq!(interface_scale((3440, 1440), 1.0), UNDER_FULL_SCALE);
        assert_eq!(interface_scale((1920, 1080), 0.75), 0.75);
        // 2160 lines: the root is the output, nothing to keep off.
        assert_eq!(interface_scale((3840, 2160), 1.0), 1.0);
        assert_eq!(interface_scale((5120, 2160), 1.0), 1.0);
    }

    #[test]
    fn ui_root_is_4k_tall_in_the_outputs_shape() {
        assert_eq!(ui_root_size((3440, 1440)), (5160, 2160));
        assert_eq!(ui_root_size((5120, 1440)), (7680, 2160));
        assert_eq!(ui_root_size((2560, 1080)), (5120, 2160));
        // Always even, whatever the shape.
        for size in [(3440, 1440), (3840, 1600), (2560, 1600), (1280, 1024)] {
            let (w, h) = ui_root_size(size);
            assert_eq!((w % 2, h % 2), (0, 0), "{size:?}");
            assert_eq!(h, 2160);
        }
    }

    #[test]
    fn ui_root_code_stores_the_size_in_the_two_words() {
        let c = ui_root_code((5160, 2160));
        assert_eq!(c.len(), UI_ROOT.len);
        for (i, start) in [0usize, 10].into_iter().enumerate() {
            assert_eq!(c[start..start + 2], [0xc7, 0x05]);
            let disp = i64::from(i32::from_le_bytes(
                c[start + 2..start + 6].try_into().unwrap(),
            ));
            assert_eq!(
                (UI_ROOT.at + start + 10) as i64 + disp,
                (UI_ROOT_SIZE + 4 * i) as i64
            );
            let v = u32::from_le_bytes(c[start + 6..start + 10].try_into().unwrap());
            assert_eq!(v, [5160, 2160][i]);
        }
        assert!(c[20..].iter().all(|&b| b == 0x90));
    }

    #[test]
    fn the_mode_slot_is_the_size_at_60_hz() {
        let c = mode_slot_code((3440, 1440));
        let w = |i: usize| u32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!((c.len(), w(0), w(1), w(2), w(3)), (16, 3440, 1440, 60, 1));
    }

    #[test]
    fn the_map_loads_are_repointed_to_the_kept_output() {
        let h = map_height_code([0xc5, 0xf2, 0x2a, 0x0d]);
        let w = map_width_code([0xc5, 0xfa, 0x2a, 0x05]);
        let target = |c: &[u8], at: usize| {
            (at + 8) as i64 + i64::from(i32::from_le_bytes(c[4..8].try_into().unwrap()))
        };
        assert_eq!((h.len(), w.len()), (8, 8));
        assert_eq!(target(&h, MAP_HEIGHT.at), OUTPUT_HEIGHT_KEPT as i64);
        assert_eq!(target(&w, MAP_WIDTH.at), OUTPUT_WIDTH_KEPT as i64);
        assert_eq!(h[..4], [0xc5, 0xf2, 0x2a, 0x0d]);
        assert_eq!(w[..4], [0xc5, 0xfa, 0x2a, 0x05]);
    }

    #[test]
    fn the_cursor_transform_brings_output_pixels_to_the_4k_stage() {
        // 3440x1440 on the 3840x2160 stage: 1.5x, the stage centred.
        let (inv, ox, oy) = cursor_transform((3440, 1440)).unwrap();
        assert!((inv - 1.5).abs() < 1e-4);
        assert!((ox + 660.0).abs() < 1e-2);
        assert!(oy.abs() < 1e-2);
        // The corners and the middle of the output land on the stage's.
        let to_stage = |x: f32, y: f32| (x * inv + ox, y * inv + oy);
        assert_eq!(to_stage(1720.0, 720.0), (1920.0, 1080.0));
        // 3840x2160 is the identity.
        assert_eq!(cursor_transform((3840, 2160)), None);
    }

    #[test]
    fn the_cursor_code_fits_its_places() {
        let (inv, ox, oy) = cursor_transform((3440, 1440)).unwrap();
        assert_eq!(cursor_norm_code((3440, 1440)).len(), CURSOR_NORM.len);
        assert_eq!(
            cursor_norm_to_px_code(inv, ox, oy).len(),
            CURSOR_NORM_TO_PX.len
        );
        assert_eq!(cursor_set_ui_code().len(), CURSOR_SET_UI.len);
        // The size data sits where the helpers read it.
        let norm = cursor_norm_code((3440, 1440));
        assert_eq!(norm[DATA_SIZE..DATA_SIZE + 4], 3440.0f32.to_le_bytes());
        assert_eq!(norm[DATA_SIZE + 4..DATA_SIZE + 8], 1440.0f32.to_le_bytes());
        let to_px = cursor_norm_to_px_code(inv, ox, oy);
        assert_eq!(to_px[DATA_SCALE..DATA_SCALE + 4], inv.to_le_bytes());
        assert_eq!(to_px[DATA_OFFSET..DATA_OFFSET + 4], ox.to_le_bytes());
        // Every rip-relative operand lands on its data.
        let rip_target = |code: &[u8], at: usize, op: usize| {
            (at + op + 4) as i64
                + i64::from(i32::from_le_bytes(code[op..op + 4].try_into().unwrap()))
        };
        let size = (CURSOR_NORM.at + DATA_SIZE) as i64;
        assert_eq!(rip_target(&norm, CURSOR_NORM.at, 0x21), size);
        assert_eq!(rip_target(&norm, CURSOR_NORM.at, 0x32), size);
        assert_eq!(rip_target(&to_px, CURSOR_NORM_TO_PX.at, 0x09), size);
        assert_eq!(
            rip_target(&to_px, CURSOR_NORM_TO_PX.at, 0x1a),
            (CURSOR_NORM_TO_PX.at + DATA_SCALE) as i64
        );
        assert_eq!(
            rip_target(&to_px, CURSOR_NORM_TO_PX.at, 0x22),
            (CURSOR_NORM_TO_PX.at + DATA_OFFSET) as i64
        );
        // The UI binding calls the position function and the setter twice.
        let set = cursor_set_ui_code();
        assert_eq!(
            rip_target(&set, CURSOR_SET_UI.at, 1),
            (CURSOR_NORM_TO_PX.at + PX_TO_UI) as i64
        );
        assert_eq!(
            rip_target(&set, CURSOR_SET_UI.at, 16),
            CURSOR_SET_PROP as i64
        );
        assert_eq!(
            rip_target(&set, CURSOR_SET_UI.at, 30),
            CURSOR_SET_PROP as i64
        );
        // Each physical read becomes a call into a helper and `nop`s.
        let c = cursor_call_code(&CURSOR_GET, CURSOR_NORM.at + HELPER_RDI);
        assert_eq!((c.len(), c[0]), (8, 0xe8));
        assert_eq!(
            rip_target(&c, CURSOR_GET.at, 1),
            (CURSOR_NORM.at + HELPER_RDI) as i64
        );
        assert!(c[5..].iter().all(|&b| b == 0x90));
    }

    /// Every group's code fits its place, no two places overlap, and the
    /// switches take the groups out.
    #[test]
    fn the_groups_are_well_formed() {
        let read = |s: &Stock| match s.at {
            a if a == MAP_HEIGHT.at => Some(vec![0xc5, 0xf2, 0x2a, 0x0d, 0, 0, 0, 0]),
            a if a == MAP_WIDTH.at => Some(vec![0xc5, 0xfa, 0x2a, 0x05, 0, 0, 0, 0]),
            _ => None,
        };
        let all = groups((3440, 1440), true, false, &read);
        assert_eq!(
            all.iter().map(|g| g.0).collect::<Vec<_>>(),
            ["mode and aspect", "interface", "pause map cursor"]
        );
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (_, writes) in &all {
            for (site, code) in writes {
                assert!(code.len() <= site.len, "{}", site.what);
                assert_eq!(site.hash.len(), 64, "{}", site.what);
                spans.push((site.at, site.at + site.len));
            }
        }
        spans.sort_unstable();
        for pair in spans.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "places overlap: {pair:x?}");
        }
        // Series S: the mode and aspect only.
        let s = groups((3440, 1440), true, true, &read);
        assert_eq!(s.len(), 1);
        // 2160 lines tall: no UI root change (the interface is 4K tall there).
        let tall = groups((5120, 2160), true, false, &read);
        assert!(tall.iter().all(|g| g.0 != "interface"));
        // 16:9 below 2160 lines: the interface and the cursor alone, the UI
        // root the 4K one; nothing on Series S.
        for size in [(1920, 1080), (2560, 1440), (1280, 720)] {
            assert_eq!(ui_root_size(size), (3840, 2160));
            let narrow = groups(size, false, false, &read);
            assert_eq!(
                narrow.iter().map(|g| g.0).collect::<Vec<_>>(),
                ["interface", "pause map cursor"]
            );
            assert!(groups(size, false, true, &read).is_empty());
        }
    }

    #[test]
    fn a_place_is_stock_only_by_its_hash() {
        let site = Stock {
            at: 4,
            len: 3,
            what: "test",
            hash: "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        };
        // The hash of nothing: no 3-byte place is stock for it.
        assert!(!stock_holds(&[0u8; 16], &site));
        let real = Stock {
            hash: Box::leak(
                blake3::hash(&[1, 2, 3])
                    .to_hex()
                    .to_string()
                    .into_boxed_str(),
            ),
            ..site
        };
        let mut image = vec![0u8; 16];
        image[4..7].copy_from_slice(&[1, 2, 3]);
        assert!(stock_holds(&image, &real));
        image[5] = 9;
        assert!(!stock_holds(&image, &real));
        // Off the end of the image: not stock either.
        assert!(!stock_holds(&image[..6], &real));
    }

    #[test]
    fn dlss_scale_is_untouched_without_a_wide_output() {
        // (No VICTORY_OUTPUT here: the tests do not set the environment.)
        if std::env::var_os("VICTORY_OUTPUT").is_none() {
            assert_eq!(dlss_scale(1, 2.0 / 3.0), (1, 2.0 / 3.0));
            assert_eq!(dlss_scale(0, 1.0), (0, 1.0));
        }
    }
}
