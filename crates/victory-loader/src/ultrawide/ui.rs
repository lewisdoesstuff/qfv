//! The interface, camera, prompt, loading-art and safe-zone patches for
//! outputs the title was not laid out for.
//!
//! Ported from VI-Ultrawide (<https://github.com/outcome/VI-Ultrawide>,
//! commit `9f5c60f`, its `src/patches.rs`): the places, the code written
//! there, and why. Its licence:
//!
//! ```text
//! MIT License
//!
//! Copyright (c) 2026 PicaroDL
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.
//! ```
//!
//! Changed here: the interface size is written where the title stores it
//! (+0x1de410a, the one store of +0x92d7924) in place of a hook at each of its
//! 66 loads; the code lives in memory of our own instead of the padding at the
//! end of the title's code; what only other hosts need is left out.

use super::asm::{Asm, hex, jmp, pair, rel};
use super::{Edit, Group, Layout, Old};

/// Set on Series S, where the interface has a plane of its own.
const UI_PLANE: usize = 0xa9438f4;
/// The interface's layout size, two ints.
const UI_SIZE: usize = 0x92d7924;
/// The output's size and the fixed 3840x2160 beside it, two ints each.
const SCREEN: usize = 0xa9438cc;
const SCREEN_4K: usize = 0xa9438ec;

/// Where the interface size is taken from the settings, to the end of its
/// two stores.
const UI_ROOT: usize = 0x1de410a;
const UI_ROOT_LEN: usize = 45;
const UI_ROOT_HASH: &str = "4e7f38e4b417eb335ecc7ed19f83d73f5341125ff676b2928aa7cd2116c9158f";

fn edit(at: usize, old: &str, new: Vec<u8>) -> Edit {
    let old = hex(old);
    assert!(
        new.len() <= old.len(),
        "{at:#x}: longer than what is checked"
    );
    Edit {
        at,
        old: Old::Bytes(old),
        new,
    }
}

/// An instruction (`op`, then a `rel32` to `from`) aimed at `to`.
fn aim(at: usize, op: &str, from: usize, to: i64) -> Edit {
    let head = hex(op);
    let next = (at + head.len() + 4) as i64;
    let with = |t: i64| [&head[..], &rel(t, next)[..]].concat();
    Edit {
        at,
        old: Old::Bytes(with(from as i64)),
        new: with(to),
    }
}

/// Everything the interface needs at this layout, its code appended to `a`.
/// `state`: 32 zeroed writable bytes of ours.
pub(super) fn interface(a: &mut Asm, l: &Layout, state: i64) -> Group {
    let mut e = composite(a, l);
    if l.ui != l.out {
        e.push(ui_root(l.ui));
        e.extend(HUD_DEPTH.map(|(at, old)| edit(at, old, vec![0x90; 6])));
        overlay_refresh(a, &mut e, l);
        pause_map(a, &mut e, l);
        submenus(a, &mut e, l, state);
    }
    Group {
        name: "interface",
        edits: e,
    }
}

/// `mov dword [UI_SIZE], width; mov dword [UI_SIZE + 4], height`.
fn ui_root((w, h): (u32, u32)) -> Edit {
    let mut c = Vec::with_capacity(UI_ROOT_LEN);
    for (i, v) in [w, h].into_iter().enumerate() {
        c.extend(hex("c705"));
        c.extend(rel(
            (UI_SIZE + 4 * i) as i64,
            (UI_ROOT + c.len() + 8) as i64,
        ));
        c.extend(v.to_le_bytes());
    }
    c.resize(UI_ROOT_LEN, 0x90);
    Edit {
        at: UI_ROOT,
        old: Old::Blake3(UI_ROOT_LEN, UI_ROOT_HASH),
        new: c,
    }
}

/// Where the composite constant-buffer upload is hooked to scale 4K
/// orthographic UI projection matrices to the output size.
pub(super) const COMPOSITE_HOOK: usize = 0x4fa3227;

/// How the interface reaches the screen: its projection, the default
/// viewport, the in-game screen rectangle, the size of a pixel, and on
/// Series S its plane.
fn composite(a: &mut Asm, l: &Layout) -> Vec<Edit> {
    const COPY: usize = 0x4fa3249;
    const COMPARE: usize = 0x4fa322c;
    let (w, h) = (f64::from(l.out.0), f64::from(l.out.1));
    let mut e = vec![edit(
        COMPOSITE_HOOK,
        "4584ff751d",
        jmp(COMPOSITE_HOOK, a.here(), 5),
    )];
    // Constants about to be uploaded: a 3840x2160 projection matrix holds
    // 2/3840 and -2/2160 five dwords apart; rewrite the pair to 2/w and -2/h.
    // Requiring both avoids rewriting a lone 1/1920 (same bits as 2/3840),
    // which stretches intro videos horizontally on Series X below 4K.
    // Series S's own plane maps the first two to all of it: left alone there.
    a.cmp0(UI_PLANE)
        .j("0f85", "ui_done")
        .b("488d9424c0000000") // lea rdx, [rsp+0xc0]
        .b("31c9") // xor ecx, ecx
        .l("ui_loop")
        .b("8b048a") // mov eax, [rdx+rcx*4]
        .b("3d")
        .f(2.0 / 3840.0)
        .j("0f85", "ui_next")
        .b("817c8a14") // cmp dword [rdx+rcx*4+0x14], -2/2160: the same matrix
        .f(-2.0 / 2160.0)
        .j("0f85", "ui_next")
        .b("c7048a") // mov dword [rdx+rcx*4], 2/w
        .f(2.0 / w)
        .b("c7448a14") // mov dword [rdx+rcx*4+0x14], -2/h
        .f(-2.0 / h)
        .l("ui_next")
        .b("ffc1") // inc ecx
        .b("83f973") // cmp ecx, 0x73 (0x78 - 5, keeps +0x14 in bounds)
        .j("0f82", "ui_loop")
        .l("ui_done")
        .b("4584ff") // test r15b, r15b
        .b("0f85")
        .to(COPY)
        .b("e9")
        .to(COMPARE);
    // The viewport when a movie has none.
    e.push(Edit {
        at: 0x615a3ec,
        old: Old::Bytes(pair((3840, 2160)).to_vec()),
        new: pair(l.out).to_vec(),
    });
    e.push(aim(0x58048d4, "c5fb100d", SCREEN_4K, SCREEN as i64));
    // 1 / size of the interface's pixel: always of the 4K size.
    e.push(aim(0x1f77fc5, "488d0d", SCREEN, SCREEN_4K as i64));
    e.push(aim(0x1f77fd4, "488d15", SCREEN + 4, SCREEN_4K as i64 + 4));
    // Past 16:9 the title would narrow the interface's window: never.
    e.push(edit(0x32be289, "762c", hex("eb2c")));
    // Series S only: the plane's target is of the interface's size (`mov
    // r9d, h` and `mov r8d, w` for the two loads).
    for (at, op, from, mov, v) in [
        (0x5eb2614, "448b0d", SCREEN_4K + 4, "41b9", l.ui.1),
        (0x5eb261b, "448b05", SCREEN_4K, "41b8", l.ui.0),
    ] {
        let mut c = hex(mov);
        c.extend(v.to_le_bytes());
        c.push(0x90);
        e.push(Edit {
            new: c,
            ..aim(at, op, from, from as i64)
        });
    }
    e
}

/// With a render of the output's size the title gives the interface the
/// scene's depth buffer, which cuts off what lies outside it: the two `jne`s
/// that choose it are left out, so it always gets its own.
const HUD_DEPTH: [(usize, &str); 2] = [(0x31a7dc, "0f858e08b504"), (0x1edba18, "0f85d7130000")];

/// The per-movie update: the pause map's overlays are given the output's size
/// before their movie is made; while the movie's viewport is still of the
/// interface's size its viewport is flagged to be applied again.
fn overlay_refresh(a: &mut Asm, e: &mut Vec<Edit>, l: &Layout) {
    const UPDATE: usize = 0x590c90;
    const ENTRY: &str = "5657534883ec30";
    e.push(edit(UPDATE, ENTRY, jmp(UPDATE, a.here(), ENTRY.len() / 2)));
    a.cmp0(UI_PLANE)
        .j("0f85", "upd_out")
        .b("4c8b91a0000000") // mov r10, [rcx+0xa0]
        .b("49bb")
        .raw(&pair(l.out)) // mov r11, (w, h)
        .b("4d39da") // cmp r10, r11
        .j("0f85", "upd_out")
        .b("4c8b91c0000000") // mov r10, [rcx+0xc0]: the movie
        .b("4d85d2")
        .j("0f84", "upd_out")
        .b("49bb")
        .d(l.ui.0)
        .d(l.ui.1)
        .b("4d399aa8000000") // cmp [r10+0xa8], r11
        .j("0f85", "upd_out")
        .b("8089cc00000040") // or byte [rcx+0xcc], 0x40
        .l("upd_out")
        .b(ENTRY)
        .b("e9")
        .to(UPDATE + ENTRY.len() / 2);
}

/// The map's camera window and overlay movies: `vinsertps` of (w, h).
const MAP_CAM: (usize, &str) = (0xaca563, "c4e36921c310");
const MAP_OVERLAYS: (usize, &str) = (0x2a60e7d, "c4e34121f610");
const MAP_WINDOW: (usize, &str) = (0x1833ea0, "5657534883ec50");
const CURSOR_X: (usize, &str) = (0x2324701, "c5fa100b488db740010000");
const CURSOR_Y: (usize, &str) = (0x2324714, "c5fa104b04");
const CURSOR_DRAW: (usize, &str) = (0x232474a, "c5fb1006488d542440c5f82902");
/// Loads of the cursor's position: its place, bytes, whether into xmm6 (else
/// xmm0), and whether the reader wants camera pixels (else interface ones).
const CURSOR_READS: [(usize, &str, bool, bool); 5] = [
    (0x2324f1d, "c5fb108740010000", false, true),
    (0x2322fec, "c5fb108640010000", false, true),
    (0x23240fa, "c5fb108740010000", false, true),
    (0x232415d, "c5fb10b140010000", true, true),
    (0x2324356, "c5fb108740010000", false, false),
];
/// The map renderer turns pixels into units with its window's size, which
/// stays the interface's; its camera has the output's. These read the
/// camera's: without them the view drifts on every change while locked.
const MAP_CAM_SIZE: [(usize, &str, &str); 5] = [
    (0x2a7d60b, "c5fb10b1449a0100", "c5fb10b100ac0100"),
    (0x2a7d664, "c5fb1081449a0100", "c5fb108100ac0100"),
    (0x2a7d822, "c5f25e89449a0100", "c5f25e8900ac0100"),
    (0x2a7d82e, "c5ea5e91489a0100", "c5ea5e9104ac0100"),
    (0x22c76d2, "488b80449a0100", "488b8000ac0100"),
];

/// The pause map's icons (one made, one updated: `vmulss xmm0, xmm0,
/// [rsi+0x33d4]`, their size) and place names (`vmovsd xmm0, [rdi+0x18]`,
/// their scale both ways).
pub(super) const MAP_ICONS: [(usize, &str); 2] = [
    (0x52f2d68, "c5fa5986d4330000"),
    (0x52f2f33, "c5fa5986d4330000"),
];
pub(super) const MAP_PLACE_NAME: (usize, &str) = (0x2a60519, "c5fb104718");
/// The id a map renderer keeps at +0x120 when it is the pause map's (the
/// title compares with it at +0x427c7c, among others); the minimap's differs.
pub(super) const PAUSE_MAP: u32 = 0x0d90a8d1;

/// The pause map under a scaled interface. It is a view of the world with two
/// movies over it, sized from the interface, and a cursor that lives in a
/// 16:9 stage centred in the interface: the camera and the movies get the
/// output's size, and every reader of the cursor gets it in the units it
/// works in. (On Series S all of it is in the interface's plane already, so
/// only the stage's own offset and scale count.)
///
/// Its icons and place names are drawn straight on a target of the output's
/// size, in pixels meant for 2160 lines: made smaller by `out / ui`.
fn pause_map(a: &mut Asm, e: &mut Vec<Edit>, l: &Layout) {
    let mut hook = |a: &Asm, (at, bytes): (usize, &str)| {
        e.push(edit(at, bytes, jmp(at, a.here(), bytes.len() / 2)));
    };
    for (site, get, put, done) in [
        (MAP_CAM, "c4e1f97ec0", "c4e3f922c000", "cam_done"),
        (MAP_OVERLAYS, "c4e1f97ef0", "c4e3c922f000", "ovl_done"),
    ] {
        hook(a, site);
        a.b(site.1)
            .b("9c5051") // pushfq; push rax; push rcx
            .b(get) // vmovq rax, xmm
            .b("48b9")
            .raw(&pair(l.ui))
            .b("4839c8") // cmp rax, rcx
            .j("0f85", done)
            .cmp0(UI_PLANE)
            .j("0f85", done)
            .b("48b8")
            .raw(&pair(l.out))
            .b(put) // vpinsrq xmm, xmm, rax, 0
            .l(done)
            .b("59589d")
            .b("e9")
            .to(site.0 + site.1.len() / 2);
    }
    // Stored: interface pixels to pixels of the 3840x2160 stage.
    hook(a, CURSOR_X);
    a.b("c5fa100b")
        .j("c5f25c0d", "map_offset") // vsubss xmm1, xmm1, [offset]
        .j("c5f2590d", "map_unscale") // vmulss xmm1, xmm1, [1/scale]
        .b("488db740010000")
        .b("e9")
        .to(CURSOR_X.0 + CURSOR_X.1.len() / 2);
    hook(a, CURSOR_Y);
    a.b("c5fa104b04")
        .j("c5f25c0d", "map_offset_y")
        .j("c5f2590d", "map_unscale")
        .b("e9")
        .to(CURSOR_Y.0 + CURSOR_Y.1.len() / 2);
    // Read: back, then to camera pixels where the reader wants them.
    hook(a, CURSOR_DRAW);
    a.b("c5fb1006")
        .j("c5f85905", "map_scale")
        .j("c5f85805", "map_offset")
        .b("9c")
        .cmp0(UI_PLANE)
        .j("0f85", "draw_done")
        .j("c5f85905", "map_to_camera")
        .l("draw_done")
        .b("9d")
        .b("488d542440c5f82902")
        .b("e9")
        .to(CURSOR_DRAW.0 + CURSOR_DRAW.1.len() / 2);
    for ((at, bytes, xmm6, camera), done) in CURSOR_READS
        .into_iter()
        .zip(["rd0", "rd1", "rd2", "rd3", "rd4"])
    {
        let (mul, add) = if xmm6 {
            ("c5c85935", "c5c85835")
        } else {
            ("c5f85905", "c5f85805")
        };
        hook(a, (at, bytes));
        a.b(bytes).j(mul, "map_scale").j(add, "map_offset");
        if camera {
            a.b("9c")
                .cmp0(UI_PLANE)
                .j("0f85", done)
                .j(mul, "map_to_camera")
                .l(done)
                .b("9d");
        }
        a.b("e9").to(at + bytes.len() / 2);
    }
    for (site, done) in MAP_ICONS.into_iter().zip(["icon_new", "icon_upd"]) {
        hook(a, site);
        a.b(site.1)
            .b("81be30090000") // cmp dword [rsi+0x930], PAUSE_MAP
            .d(PAUSE_MAP)
            .j("0f85", done)
            .cmp0(UI_PLANE)
            .j("0f85", done)
            .j("c5fa5905", "map_art") // vmulss xmm0, xmm0, [k]
            .l(done)
            .b("e9")
            .to(site.0 + site.1.len() / 2);
    }
    // Names stand on their point and are scaled about their middle: moved
    // down by half of what they lose in height.
    hook(a, MAP_PLACE_NAME);
    a.b(MAP_PLACE_NAME.1)
        .b("81bb20010000") // cmp dword [rbx+0x120], PAUSE_MAP
        .d(PAUSE_MAP)
        .j("0f85", "name_done")
        .cmp0(UI_PLANE)
        .j("0f85", "name_done")
        .j("c5f85905", "map_art") // vmulps xmm0, xmm0, [k, k, 1, 1]
        .b("c5fa104f0c") // vmovss xmm1, [rdi+0xc]: height
        .j("c5f2590d", "map_art_rest") // vmulss xmm1, xmm1, [(1-k)/2]
        .b("c4c172584e04") // vaddss xmm1, xmm1, [r14+4]
        .b("c4c17a114e04") // vmovss [r14+4], xmm1
        .l("name_done")
        .b("e9")
        .to(MAP_PLACE_NAME.0 + MAP_PLACE_NAME.1.len() / 2);
    // The movies are made of the interface's size before the map gets its
    // window: once it has one of that size, they get the output's.
    hook(a, MAP_WINDOW);
    a.b("53") // push rbx
        .b("4889cb") // mov rbx, rcx
        .b("4883ec20") // sub rsp, 0x20
        .j("e8", "mw_title")
        .b("4c8b93349a0100") // mov r10, [rbx+0x19a34]
        .b("49bb")
        .raw(&pair(l.ui)) // mov r11, (w, h) of the interface
        .b("4d39da")
        .j("0f85", "mw_done")
        .cmp0(UI_PLANE)
        .j("0f85", "mw_done")
        .b("48ba")
        .raw(&pair(l.out)); // mov rdx, (w, h) of the output
    for (load, next) in [("488b8b28990100", "mw_next"), ("488b8b80990100", "mw_done")] {
        a.b(load) // mov rcx, [rbx + movie]
            .b("4885c9")
            .j("0f84", next)
            .b("4c3999a0000000") // cmp [rcx+0xa0], r11
            .j("0f85", next)
            .b("488991a0000000") // mov [rcx+0xa0], rdx
            .b("488991a8000000") // mov [rcx+0xa8], rdx
            .b("8089cc00000040") // or byte [rcx+0xcc], 0x40
            .l(next);
    }
    a.b("4883c4205bc3") // add rsp, 0x20; pop rbx; ret
        .l("mw_title")
        .b(MAP_WINDOW.1)
        .b("e9")
        .to(MAP_WINDOW.0 + MAP_WINDOW.1.len() / 2);
    e.extend(MAP_CAM_SIZE.map(|(at, old, new)| edit(at, old, hex(new))));

    let (w, h) = (f64::from(l.out.0), f64::from(l.out.1));
    let (uw, uh) = (f64::from(l.ui.0), f64::from(l.ui.1));
    let stage = uw.min(uh * 16.0 / 9.0) / 3840.0;
    a.align16()
        .l("map_offset")
        .f(((uw - uh * 16.0 / 9.0) / 2.0).max(0.0))
        .l("map_offset_y")
        .f(((uh - uw * 9.0 / 16.0) / 2.0).max(0.0))
        .raw(&[0; 8])
        .l("map_to_camera")
        .f(w / uw)
        .f(h / uh)
        .f(1.0)
        .f(1.0)
        .l("map_scale")
        .f(stage)
        .f(stage)
        .f(1.0)
        .f(1.0)
        .l("map_unscale")
        .f(1.0 / stage)
        .align16()
        .l("map_art")
        .f(h / uh)
        .f(h / uh)
        .f(1.0)
        .f(1.0)
        .l("map_art_rest")
        .f((1.0 - h / uh) / 2.0);
}

/// Pause submenus (settings, help, load ...) at the interface's proportions.
/// Every pause screen is one kind of movie, and which it shows is only known
/// later: the sidebar is the first one made and stays alive under the others,
/// so one made while it lives is a submenu, and its full-screen viewport gets
/// a canvas `ui / out` as large, drawn back at that scale. `state`: the
/// sidebar's wrapper and movie, then the submenu's.
fn submenus(a: &mut Asm, e: &mut Vec<Edit>, l: &Layout, state: i64) {
    const SET_VIEWPORT: usize = 0x13cbca0;
    const ENTRY: &str = "56574883ec68";
    const CALLER: usize = 0x13cbb37;
    const MADE_AT: usize = 0x40421b0;
    const SIDEBAR: (u32, u32) = (0x10, 0x7b);
    let scale = f64::from(l.ui.1) / f64::from(l.out.1);
    if scale <= 1.001 {
        return;
    }
    e.push(edit(
        SET_VIEWPORT,
        ENTRY,
        jmp(SET_VIEWPORT, a.here(), ENTRY.len() / 2),
    ));
    a.b("4c8d15")
        .to(CALLER) // lea r10, [the wrapper's call]
        .b("4c391424") // cmp [rsp], r10
        .j("0f85", "sub_out")
        .b("4c8d15");
    let r = rel(state, a.here() + 4);
    a.raw(&r) // lea r10, [state]
        .b("4c8d1d")
        .to(MADE_AT) // lea r11, [where pause screens are made]
        .b("4c399c24b0000000") // cmp [rsp+0xb0], r11
        .j("0f85", "sub_known")
        .b("4d8b1a") // mov r11, [r10]
        .b("4d85db")
        .j("0f84", "sub_sidebar")
        .b("41817b70")
        .d(SIDEBAR.0)
        .j("0f85", "sub_sidebar")
        .b("41817b74")
        .d(SIDEBAR.1)
        .j("0f85", "sub_sidebar")
        .b("4d8b9bc0000000") // mov r11, [r11+0xc0]
        .b("4d3b5a08") // cmp r11, [r10+8]
        .j("0f85", "sub_sidebar")
        .b("49897210") // mov [r10+0x10], rsi
        .b("49894a18") // mov [r10+0x18], rcx
        .j("e9", "sub_size")
        .l("sub_sidebar")
        .b("498932") // mov [r10], rsi
        .b("49894a08") // mov [r10+8], rcx
        .b("49c7421000000000") // mov qword [r10+0x10], 0
        .j("e9", "sub_out")
        .l("sub_known")
        .b("49397210") // cmp [r10+0x10], rsi
        .j("0f85", "sub_out")
        .b("49394a18") // cmp [r10+0x18], rcx
        .j("0f85", "sub_out")
        .l("sub_size")
        .b("817a10")
        .d(l.out.0)
        .j("0f85", "sub_out")
        .b("817a14")
        .d(l.out.1)
        .j("0f85", "sub_out");
    // The viewport: left, top, width, height, scale, then the target's size.
    for (at, v) in [
        ("c74208", 0),
        ("c7420c", 0),
        ("c74210", l.ui.0),
        ("c74214", l.ui.1),
        ("c7422c", (scale as f32).to_bits()),
        ("c702", l.ui.0),
        ("c74204", l.ui.1),
    ] {
        a.b(at).d(v);
    }
    a.l("sub_out")
        .b(ENTRY)
        .b("e9")
        .to(SET_VIEWPORT + ENTRY.len() / 2);
}

/// The title's table of the shapes it knows (width / height), and the entry
/// (5:4) that gives way to a shape it does not.
const ASPECTS: usize = 0x654fc80;
pub(super) const KNOWN_ASPECTS: [f32; 8] = [
    16.0 / 9.0,
    1.6,
    4.0 / 3.0,
    7.0 / 3.0,
    17.0 / 9.0,
    1.25,
    1.5,
    5.0 / 3.0,
];
const SPARE_ASPECT: usize = 5;

/// The cameras' shape: the true one stays in the title's aspect global (the
/// store that snaps it to 16:9 or 4:3 is left out), five cameras that ask for
/// the constant 16:9 get it too, and the field of view is no longer divided by
/// the nearest shape the title knows (32:9 has none near it: a fisheye).
pub(super) fn camera(a: &mut Asm, l: &Layout) -> Group {
    const SNAP_STORE: usize = 0x5e13216;
    const GETTER: usize = 0x73c0d0;
    const CALLS: [usize; 5] = [0x417ab11, 0x4193a69, 0x418aac9, 0x41798aa, 0x4163225];
    let aspect = l.out.0 as f32 / l.out.1 as f32;
    let mut e = vec![edit(SNAP_STORE, "c5fa110522012002", vec![0x90; 8])];
    let entry = match KNOWN_ASPECTS
        .iter()
        .position(|k| (k - aspect).abs() < 0.005)
    {
        Some(i) => ASPECTS + 4 * i,
        None => {
            let at = ASPECTS + 4 * SPARE_ASPECT;
            e.push(Edit {
                at,
                old: Old::Bytes(KNOWN_ASPECTS[SPARE_ASPECT].to_le_bytes().to_vec()),
                new: aspect.to_le_bytes().to_vec(),
            });
            at
        }
    };
    let stub = a.here();
    a.b("c5fa1005").to(entry).b("c3"); // vmovss xmm0, [entry]; ret
    e.extend(CALLS.map(|at| aim(at, "e8", GETTER, stub)));
    // `vmulss xmm1, xmm7, [16/9]`, divided by what the call before it says
    // of the aspect in xmm0: without the call both are the aspect.
    e.push(aim(0x4163240, "c5c2590d", 0x615a1c0, entry as i64));
    e.push(edit(0x416323b, "e81091c7ff", vec![0x90; 5]));
    Group {
        name: "camera",
        edits: e,
    }
}

/// Button prompts and questions are 3840x2160 canvases set to stretch: where
/// the layout asks for such a canvas's size, it is first widened to the
/// viewport's shape, so that the stretch is the same both ways.
pub(super) fn prompts(a: &mut Asm) -> Group {
    const HOOK: usize = 0x12a5002;
    const GETTER: usize = 0x7bcd50;
    let e = aim(HOOK, "e8", GETTER, a.here());
    a.b("488b83e8000000") // mov rax, [rbx+0xe8]
        .b("4885c0")
        .j("0f84", "fit_out")
        .b("83781c01") // cmp dword [rax+0x1c], 1: stretch
        .j("0f85", "fit_out")
        .b("80b95501000000") // cmp byte [rcx+0x155], 0: a size of its own
        .j("0f84", "fit_out")
        .b("48b8")
        .raw(&pair((3840, 2160)))
        .b("48398198000000") // cmp [rcx+0x98], rax
        .j("0f85", "fit_out")
        .b("837f0400") // cmp dword [rdi+4], 0
        .j("0f84", "fit_out")
        .b("c5fa10819c000000") // vmovss xmm0, [rcx+0x9c]
        .b("c5fa5907") // vmulss xmm0, xmm0, [rdi]
        .b("c5fa5e4704") // vdivss xmm0, xmm0, [rdi+4]
        .b("c5fa5f8198000000") // vmaxss xmm0, xmm0, [rcx+0x98]
        .b("c5fa118198000000") // vmovss [rcx+0x98], xmm0
        .l("fit_out")
        .b("e9")
        .to(GETTER);
    Group {
        name: "button prompts",
        edits: vec![e],
    }
}

/// Loading screens zoom their 16:9 stage until it covers the output, which
/// cuts the art's top and bottom off: shown whole and centred instead, and
/// clipped to the stage (their layers reach past it).
pub(super) fn loading_art(a: &mut Asm) -> Group {
    const UPDATE: usize = 0x13cc090;
    const ENTRY: &str = "565755534881ecc8000000";
    const MODE_READ: usize = 0x13cc16f;
    let clip = a.here();
    a.b("83b9f000000003") // cmp dword [rcx+0xf0], 3: covers
        .j("0f85", "art_out")
        .b("8b81bc000000") // mov eax, [rcx+0xbc]: height
        .b("6bc010") // imul eax, eax, 16
        .b("99")
        .b("41b809000000")
        .b("41f7f8") // idiv 9
        .b("448b89b8000000") // mov r9d, [rcx+0xb8]: width
        .b("4439c8")
        .j("0f8d", "art_out")
        .b("4129c1") // sub r9d, eax
        .b("41d1f9") // sar r9d, 1
        .b("440389b0000000") // add r9d, [rcx+0xb0]
        .b("448989c0000000") // the clip's left
        .b("448b91b4000000")
        .b("448991c4000000") // top
        .b("8981c8000000") // width
        .b("448b91bc000000")
        .b("448991cc000000") // height
        .b("8389d000000004") // or dword [rcx+0xd0], 4: clip
        .l("art_out")
        .b(ENTRY)
        .b("e9")
        .to(UPDATE + ENTRY.len() / 2);
    let mode = a.here();
    a.b("8b86f0000000") // mov eax, [rsi+0xf0]
        .b("83f803")
        .b("7505")
        .b("b801000000") // covers: shown whole
        .b("e9")
        .to(MODE_READ + 6);
    Group {
        name: "loading art",
        edits: vec![
            edit(UPDATE, ENTRY, jmp(UPDATE, clip, ENTRY.len() / 2)),
            edit(MODE_READ, "8b86f0000000", jmp(MODE_READ, mode, 6)),
        ],
    }
}

/// The title's own floor of the safe zone setting, and the lowest value its
/// interface takes.
pub(super) const SAFE_ZONE_FLOOR: f64 = 0.93;
const SAFE_ZONE_CLAMP: f64 = 0.70;

/// The safe zone setting may go down to `min_x` sideways, so that the HUD can
/// be brought to the middle of a wide screen. Where it stands is unchanged.
pub(super) fn safe_zone(a: &mut Asm, min_x: f64) -> Group {
    const MIN: usize = 0x6c591e4;
    const SLIDER: usize = 0x2398522;
    const CLAMP: usize = 0x615a200;
    a.align16()
        .l("zone_bounds")
        .f(min_x)
        .f(SAFE_ZONE_FLOOR)
        .f(1.0)
        .f(1.0);
    let clamp = a.here();
    a.f(min_x.min(SAFE_ZONE_CLAMP));
    let code = a.here();
    a.j("c5f81005", "zone_bounds") // vmovups xmm0, [bounds]
        .b("c5f8114650") // vmovups [rsi+0x50], xmm0
        .b("e9")
        .to(SLIDER + 5);
    Group {
        name: "safe zone",
        edits: vec![
            Edit {
                at: MIN,
                old: Old::Bytes((SAFE_ZONE_FLOOR as f32).to_le_bytes().to_vec()),
                new: (min_x.min(SAFE_ZONE_FLOOR) as f32).to_le_bytes().to_vec(),
            },
            edit(SLIDER, "c5f8114650", jmp(SLIDER, code, 5)),
            aim(0x22c2b57, "c5f82e0d", CLAMP, clamp),
        ],
    }
}
