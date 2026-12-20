//! Native GTA VI-styled premultiplied RGBA8 renderer for the in-game menu.
//!
//! Visual grammar modeled directly on GTA VI's Pause Drawer + Settings UI:
//! - Full-height left translucent charcoal-indigo drawer (`~52%` of width,
//!   clamped on ultrawide so proportions stay crisp from 720p to 4K/32:9),
//!   leaving the right side open over the live 3D game.
//! - Subtle dusky Vice plum-magenta atmospheric wash near the top-right edge
//!   of the drawer.
//! - Thin-outlined Vice Rose (`#f06a99`) cursive `QFV` brand mark top-left +
//!   condensed uppercase `SETTINGS` title and live telemetry strip.
//! - Slanted parallelogram tabs (`~11°` slant) flanked by `LB` / `RB` badges:
//!   solid white active tab with dark condensed text, translucent bordered
//!   inactive tabs.
//! - Sharp-cornered (`0px` radius) diagonal white-to-translucent-grey sheen
//!   active row bar with dark text, crisp `< value >` chevron steppers, and
//!   Vice Rose slider accent.
//! - Bold condensed bottom-right action prompts with crisp circular badges.
//!
//! Text is rasterized on Windows via an offscreen GDI `ANTIALIASED_QUALITY`
//! grayscale DIB (`Bahnschrift SemiBold Condensed` for headings/tabs/prompts,
//! `Segoe UI` for rows/values/descriptions) — zero extra crate dependencies.

use super::items::{Availability, ControlView, RowView, Tab};
use crate::splash::{QFV_ASPECT, QFV_PATH, QFV_VB_H, QFV_VB_W, QFV_VB_X, QFV_VB_Y};

/// Normalized hit targets in `[0.0..=1.0]` viewport space (resolution-independent
/// so mouse clicks work identically at 720p, 1080p, 1440p, 4K, and ultrawide).
#[derive(Clone, Debug, Default)]
pub(crate) struct HitMap {
    pub(crate) drawer: [f32; 4],
    pub(crate) tabs: Vec<(Tab, [f32; 4])>,
    pub(crate) rows: Vec<RowHit>,
    pub(crate) visible_rows: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct RowHit {
    pub(crate) row_idx: usize,
    pub(crate) rect: [f32; 4],
    pub(crate) left_arrow: Option<[f32; 4]>,
    pub(crate) right_arrow: Option<[f32; 4]>,
    pub(crate) slider: Option<[f32; 4]>,
}

/// Snapshot passed to [`render`] to produce one premultiplied RGBA8 frame.
pub(crate) struct FrameInput<'a> {
    pub(crate) tab: Tab,
    pub(crate) rows: &'a [RowView],
    pub(crate) selected: usize,
    pub(crate) scroll: usize,
    pub(crate) hover_tab: Option<Tab>,
    pub(crate) hover_row: Option<usize>,
    pub(crate) telemetry: &'a str,
    pub(crate) toast: Option<&'a str>,
}

// Palette (sRGB RGBA)
const DRAWER_BG: [u8; 4] = [23, 25, 35, 234]; // #171923 @ 92%
const VICE_ROSE: [u8; 4] = [240, 106, 153, 255]; // #f06a99
const VICE_ROSE_SOFT: [u8; 4] = [240, 106, 153, 62];
const VICE_ROSE_TEXT: [u8; 4] = [255, 178, 206, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const TEXT_LIGHT: [u8; 4] = [236, 239, 246, 255];
const TEXT_DIM: [u8; 4] = [156, 163, 180, 255];
const TEXT_MUTED: [u8; 4] = [122, 129, 146, 255];
const TEXT_DARK: [u8; 4] = [20, 22, 30, 255];
const RULE_LINE: [u8; 4] = [255, 255, 255, 34];
const DRAWER_EDGE: [u8; 4] = [255, 255, 255, 36];

/// Renders the full-viewport menu overlay (premultiplied RGBA8, top-down) into
/// `dst` (`w * h * 4` bytes) and returns normalized hit rects for mouse input.
pub(crate) fn render(w: u32, h: u32, dst: &mut [u8], input: &FrameInput<'_>) -> HitMap {
    let (wi, hi) = (w as i32, h as i32);
    let mut c = Canvas::new(w, h, dst);
    c.clear();

    // Proportional scale factor anchored to 1080p height; guarantees crisp
    // zero-overlap proportions at 720p, 1080p, 1440p, 4K, and ultrawide.
    let s = (h as f32 / 1080.0).clamp(0.58, 1.35);
    let px = |v: i32| (v as f32 * s).round() as i32;

    // Left drawer width: ~53% on 16:9, capped at 0.96 * H on 21:9/32:9 so it
    // never stretches wide across ultrawide monitors.
    let drawer_w = ((w as f32 * 0.535).min(h as f32 * 0.96).max(px(520) as f32))
        .round()
        .min((w as f32 * 0.78).round()) as i32;

    let norm = |x: i32, y: i32, rw: i32, rh: i32| -> [f32; 4] {
        [
            x as f32 / w as f32,
            y as f32 / h as f32,
            (x + rw) as f32 / w as f32,
            (y + rh) as f32 / h as f32,
        ]
    };

    let mut hits = HitMap {
        drawer: norm(0, 0, drawer_w, hi),
        ..Default::default()
    };

    // 1. Subtle soft vignette behind the open right-side gameplay so the
    //    bottom-right prompts read cleanly over bright sky or water.
    c.draw_right_vignette(drawer_w);

    // 2. Left translucent charcoal-indigo drawer + subtle Vice plum-rose wash
    //    at top-right of the drawer + crisp 1px edge divider.
    c.draw_drawer_backdrop(drawer_w);
    c.fill_rect(drawer_w - 1, 0, 1, hi, DRAWER_EDGE);

    let pad_x = px(56);
    let content_x = pad_x;
    let content_w = (drawer_w - pad_x * 2).max(px(320));

    // 3. Header: thin-outlined Vice Rose QFV mark + SETTINGS title + telemetry.
    let top_y = px(38);
    let mark_h = px(44).max(20);
    let mark_w = ((mark_h as f32) * QFV_ASPECT).round() as i32;
    c.draw_qfv_outline(
        content_x,
        top_y,
        mark_w,
        mark_h,
        (2.1 * s).clamp(1.2, 3.0),
        VICE_ROSE,
    );

    let title_x = content_x + mark_w + px(20);
    let title_sz = px(36).max(16);
    c.text(
        title_x,
        top_y + (mark_h - title_sz) / 2 + px(2),
        "SETTINGS",
        FontKind::CondensedBold,
        title_sz,
        WHITE,
    );

    if !input.telemetry.is_empty() {
        let tel_sz = px(18).max(11);
        let tw = c.measure_text(input.telemetry, FontKind::Condensed, tel_sz);
        c.text(
            content_x + content_w - tw,
            top_y + (mark_h - tel_sz) / 2 + px(3),
            input.telemetry,
            FontKind::Condensed,
            tel_sz,
            TEXT_DIM,
        );
    }

    // 4. GTA VI slanted parallelogram tab bar (`LB` [TAB] [TAB] [TAB] [TAB] `RB`).
    let tab_y = top_y + mark_h + px(28);
    let tab_h = px(42).max(24);
    let slant = px(9).max(4);
    let bumper_w = px(42).max(26);
    let bumper_h = px(26).max(16);
    let bumper_y = tab_y + (tab_h - bumper_h) / 2;

    c.draw_keycap(
        content_x,
        bumper_y,
        bumper_w,
        bumper_h,
        "LB",
        px(15).max(10),
        true,
    );
    c.draw_keycap(
        content_x + content_w - bumper_w,
        bumper_y,
        bumper_w,
        bumper_h,
        "RB",
        px(15).max(10),
        true,
    );

    let tabs_x0 = content_x + bumper_w + px(14);
    let tabs_avail = (content_w - 2 * (bumper_w + px(14))).max(px(200));
    let tab_gap = px(8).max(4);
    let tab_n = Tab::ALL.len() as i32;
    let tab_w = (tabs_avail - tab_gap * (tab_n - 1)) / tab_n;
    let tab_font_sz = px(22).max(12);

    for (idx, &t) in Tab::ALL.iter().enumerate() {
        let tx = tabs_x0 + idx as i32 * (tab_w + tab_gap);
        let active = t == input.tab;
        let hovered = input.hover_tab == Some(t) && !active;
        let fill = if active {
            WHITE
        } else if hovered {
            [255, 255, 255, 50]
        } else {
            [255, 255, 255, 22]
        };
        let border = if active {
            WHITE
        } else if hovered {
            [255, 255, 255, 130]
        } else {
            [255, 255, 255, 72]
        };
        c.fill_parallelogram(tx, tab_y, tab_w, tab_h, slant, fill, border);
        let label = t.label();
        let lw = c.measure_text(label, FontKind::CondensedBold, tab_font_sz);
        let txt_col = if active { TEXT_DARK } else { TEXT_LIGHT };
        c.text(
            tx + (tab_w - lw) / 2,
            tab_y + (tab_h - tab_font_sz) / 2 - px(2),
            label,
            FontKind::CondensedBold,
            tab_font_sz,
            txt_col,
        );
        hits.tabs.push((t, norm(tx, tab_y, tab_w, tab_h)));
    }

    // 5. Category subheading + scrollable settings list.
    let list_top = tab_y + tab_h + px(28);
    let footer_h = px(136).max(82);
    let list_bottom = (hi - footer_h).max(list_top + px(120));
    let list_avail_h = (list_bottom - list_top).max(px(120));
    let row_h = px(56).max(34);
    let visible_rows = ((list_avail_h / row_h) as usize).max(3);
    hits.visible_rows = visible_rows;

    let has_scroll = input.rows.len() > visible_rows;
    let sb_w = if has_scroll { px(6).max(3) } else { 0 };
    let sb_gap = if has_scroll { px(16).max(8) } else { 0 };
    let row_w = content_w - sb_w - sb_gap;

    let label_sz = px(22).max(13);
    let val_sz = px(21).max(12);
    let tag_sz = px(13).max(9);

    let start_idx = input
        .scroll
        .min(input.rows.len().saturating_sub(visible_rows));
    let end_idx = (start_idx + visible_rows).min(input.rows.len());

    // Top hairline rule above list.
    c.fill_rect(content_x, list_top, row_w, 1, RULE_LINE);

    for (vis_i, row_idx) in (start_idx..end_idx).enumerate() {
        let row = &input.rows[row_idx];
        let ry = list_top + vis_i as i32 * row_h;
        let selected = row_idx == input.selected;
        let hovered = input.hover_row == Some(row_idx) && !selected;

        if selected {
            // Signature GTA VI sharp-cornered diagonal white-to-grey sheen bar.
            c.draw_gta_active_bar(content_x, ry, row_w, row_h);
            // Crisp Vice Rose left vertical accent tick (from Map rail motif).
            c.fill_rect(content_x, ry, px(4).max(2), row_h, VICE_ROSE);
        } else {
            if hovered {
                c.fill_rect(content_x, ry, row_w, row_h, [255, 255, 255, 18]);
            }
            c.fill_rect(content_x, ry + row_h - 1, row_w, 1, RULE_LINE);
        }

        let unavailable = row.availability == Availability::Unavailable;
        let label_col = if selected {
            TEXT_DARK
        } else if unavailable {
            TEXT_MUTED
        } else {
            TEXT_LIGHT
        };
        let val_col = if selected {
            TEXT_DARK
        } else if unavailable {
            TEXT_MUTED
        } else {
            WHITE
        };

        let lx = content_x + px(18);
        let ly = ry + (row_h - label_sz) / 2 - px(2);
        c.text(lx, ly, row.label, FontKind::Regular, label_sz, label_col);

        // Subtle `RESTART` tag right next to label on restart-only settings.
        if row.availability == Availability::Restart {
            let lw = c.measure_text(row.label, FontKind::Regular, label_sz);
            let tx = lx + lw + px(12);
            let tw = c.measure_text("RESTART", FontKind::CondensedBold, tag_sz) + px(12);
            let th = tag_sz + px(6);
            let ty = ry + (row_h - th) / 2;
            let (tbg, tfg) = if selected {
                ([20, 22, 30, 32], TEXT_DARK)
            } else {
                (VICE_ROSE_SOFT, VICE_ROSE_TEXT)
            };
            if tx + tw < content_x + row_w - px(210) {
                c.fill_rect(tx, ty, tw, th, tbg);
                c.text(
                    tx + px(6),
                    ty + px(2),
                    "RESTART",
                    FontKind::CondensedBold,
                    tag_sz,
                    tfg,
                );
            }
        }

        // Right-aligned control (`< value >` stepper, slider, or info).
        let right_pad = px(18);
        let ctrl_r = content_x + row_w - right_pad;
        let mut left_arrow = None;
        let mut right_arrow = None;
        let mut slider_rect = None;

        match &row.control {
            ControlView::Stepper { text } => {
                let arrow_box = px(28).max(18);
                let arrow_col = if selected {
                    TEXT_DARK
                } else if unavailable {
                    TEXT_MUTED
                } else {
                    TEXT_DIM
                };
                let right_x = ctrl_r - arrow_box;
                let vw = c.measure_text(text, FontKind::SemiBold, val_sz);
                let val_area_w = vw.max(px(90));
                let left_x = right_x - val_area_w - arrow_box - px(10);

                if !unavailable {
                    c.draw_chevron(
                        left_x + arrow_box / 2,
                        ry + row_h / 2,
                        px(6).max(4),
                        false,
                        arrow_col,
                    );
                    c.draw_chevron(
                        right_x + arrow_box / 2,
                        ry + row_h / 2,
                        px(6).max(4),
                        true,
                        arrow_col,
                    );
                    left_arrow = Some(norm(left_x, ry, arrow_box, row_h));
                    right_arrow = Some(norm(right_x, ry, arrow_box, row_h));
                }
                let vx = left_x + arrow_box + px(5) + (val_area_w - vw) / 2;
                c.text(
                    vx,
                    ry + (row_h - val_sz) / 2 - px(2),
                    text,
                    FontKind::SemiBold,
                    val_sz,
                    val_col,
                );
            }
            ControlView::Slider { text, fraction } => {
                let vw = c.measure_text(text, FontKind::SemiBold, val_sz).max(px(64));
                let vx = ctrl_r - vw;
                c.text(
                    vx,
                    ry + (row_h - val_sz) / 2 - px(2),
                    text,
                    FontKind::SemiBold,
                    val_sz,
                    val_col,
                );
                let track_w = px(152).max(88);
                let track_h = px(5).max(3);
                let track_x = vx - px(18) - track_w;
                let track_y = ry + (row_h - track_h) / 2;
                let track_bg = if selected {
                    [20, 22, 30, 56]
                } else {
                    [255, 255, 255, 44]
                };
                let fill_col = if unavailable {
                    TEXT_MUTED
                } else if selected {
                    VICE_ROSE
                } else {
                    WHITE
                };
                c.fill_rect(track_x, track_y, track_w, track_h, track_bg);
                let fill_w = ((track_w as f32) * fraction.clamp(0.0, 1.0)).round() as i32;
                if fill_w > 0 {
                    c.fill_rect(track_x, track_y, fill_w, track_h, fill_col);
                }
                // Crisp vertical pip at slider position.
                let pip_w = px(4).max(2);
                let pip_h = px(14).max(8);
                let pip_x =
                    (track_x + fill_w - pip_w / 2).clamp(track_x, track_x + track_w - pip_w);
                let pip_y = ry + (row_h - pip_h) / 2;
                let pip_col = if selected { TEXT_DARK } else { WHITE };
                c.fill_rect(pip_x, pip_y, pip_w, pip_h, pip_col);
                if !unavailable {
                    slider_rect = Some(norm(track_x - px(6), ry, track_w + px(12), row_h));
                }
            }
            ControlView::Info { text } => {
                let vw = c.measure_text(text, FontKind::Regular, val_sz);
                c.text(
                    ctrl_r - vw,
                    ry + (row_h - val_sz) / 2,
                    text,
                    FontKind::Regular,
                    val_sz,
                    if selected { TEXT_DARK } else { TEXT_DIM },
                );
            }
        }

        hits.rows.push(RowHit {
            row_idx,
            rect: norm(content_x, ry, row_w, row_h),
            left_arrow,
            right_arrow,
            slider: slider_rect,
        });
    }

    // Thin vertical scrollbar matching GTA VI's Settings screen.
    if has_scroll {
        let sb_x = content_x + row_w + sb_gap;
        let sb_h = visible_rows as i32 * row_h;
        c.fill_rect(sb_x, list_top, sb_w, sb_h, [255, 255, 255, 28]);
        let thumb_h = ((sb_h as f32) * (visible_rows as f32 / input.rows.len() as f32))
            .round()
            .max(px(28) as f32) as i32;
        let max_scroll = input.rows.len().saturating_sub(visible_rows).max(1);
        let frac = start_idx as f32 / max_scroll as f32;
        let thumb_y = list_top + ((sb_h - thumb_h) as f32 * frac).round() as i32;
        c.fill_rect(sb_x, thumb_y, sb_w, thumb_h, [255, 255, 255, 160]);
    }

    // 6. Description footer inside the drawer + live toast status.
    let foot_y = hi - footer_h + px(14);
    c.fill_rect(content_x, foot_y, content_w, 1, RULE_LINE);
    let desc_sz = px(18).max(11);
    if let Some(sel) = input.rows.get(input.selected) {
        c.text_wrapped(
            content_x,
            foot_y + px(14),
            content_w,
            sel.description,
            FontKind::Regular,
            desc_sz,
            TEXT_DIM,
            2,
        );
    }
    if let Some(toast) = input.toast {
        let toast_sz = px(17).max(11);
        c.text(
            content_x,
            hi - px(40),
            toast,
            FontKind::SemiBold,
            toast_sz,
            VICE_ROSE_TEXT,
        );
    }

    // 7. Bottom-right GTA VI action prompt strip over the live viewport.
    let prompt_y = hi - px(58);
    let prompt_sz = px(22).max(13);
    let badge_h = px(28).max(18);
    let mut rx = wi - px(48);
    let prompts: [(&str, &str); 4] = [
        ("CLOSE", "F1"),
        ("TOGGLE", "ENTER"),
        ("ADJUST", "<- ->"),
        ("TAB", "Q / E"),
    ];
    for (label, key) in prompts {
        let kw = c
            .measure_text(key, FontKind::CondensedBold, px(15).max(10))
            .max(badge_h - px(10))
            + px(16);
        let bx = rx - kw;
        let by = prompt_y + (prompt_sz - badge_h) / 2;
        c.draw_prompt_badge(bx, by, kw, badge_h, key, px(15).max(10));
        let lw = c.measure_text(label, FontKind::CondensedBold, prompt_sz);
        let lx = bx - px(10) - lw;
        if lx > drawer_w + px(24) {
            c.text_outlined(
                lx,
                prompt_y,
                label,
                FontKind::CondensedBold,
                prompt_sz,
                WHITE,
            );
            rx = lx - px(28);
        } else {
            break;
        }
    }

    hits
}

// ---- Software premultiplied RGBA8 canvas + GDI TrueType text -------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FontKind {
    CondensedBold,
    Condensed,
    SemiBold,
    Regular,
}

struct Canvas<'a> {
    w: u32,
    h: u32,
    px: &'a mut [u8],
}

impl<'a> Canvas<'a> {
    fn new(w: u32, h: u32, px: &'a mut [u8]) -> Self {
        Self { w, h, px }
    }

    fn clear(&mut self) {
        self.px.fill(0);
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, sr: u8, sg: u8, sb: u8, sa: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || sa == 0 {
            return;
        }
        let o = ((y as u32 * self.w + x as u32) * 4) as usize;
        if sa == 255 {
            self.px[o] = sr;
            self.px[o + 1] = sg;
            self.px[o + 2] = sb;
            self.px[o + 3] = 255;
            return;
        }
        let a = u32::from(sa);
        let inv = 255 - a;
        // Premultiplied source-over onto premultiplied destination.
        let pr = (u32::from(sr) * a + 127) / 255;
        let pg = (u32::from(sg) * a + 127) / 255;
        let pb = (u32::from(sb) * a + 127) / 255;
        let dr = u32::from(self.px[o]);
        let dg = u32::from(self.px[o + 1]);
        let db = u32::from(self.px[o + 2]);
        let da = u32::from(self.px[o + 3]);
        self.px[o] = (pr + (dr * inv + 127) / 255).min(255) as u8;
        self.px[o + 1] = (pg + (dg * inv + 127) / 255).min(255) as u8;
        self.px[o + 2] = (pb + (db * inv + 127) / 255).min(255) as u8;
        self.px[o + 3] = (a + (da * inv + 127) / 255).min(255) as u8;
    }

    fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + rw).min(self.w as i32);
        let y1 = (y + rh).min(self.h as i32);
        if x1 <= x0 || y1 <= y0 || c[3] == 0 {
            return;
        }
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_px(px, py, c[0], c[1], c[2], c[3]);
            }
        }
    }

    fn draw_drawer_backdrop(&mut self, drawer_w: i32) {
        let x1 = drawer_w.min(self.w as i32);
        let hi = self.h as i32;
        let cx = drawer_w as f32 * 0.92;
        let cy = hi as f32 * 0.14;
        let rad_inv = 1.0 / (drawer_w as f32 * 0.85).max(1.0);
        for py in 0..hi {
            let dy = (py as f32 - cy) * rad_inv;
            let dy2 = dy * dy;
            let row_o = (py as usize) * (self.w as usize) * 4;
            for px in 0..x1 {
                let dx = (px as f32 - cx) * rad_inv;
                let d2 = dx * dx + dy2;
                let wash = (1.0 - d2).clamp(0.0, 1.0);
                let wash = wash * wash * 0.30;
                // Base dark charcoal-indigo + gentle dusky plum glow at top-right.
                let r = (DRAWER_BG[0] as f32 + wash * 112.0).min(255.0);
                let g = (DRAWER_BG[1] as f32 + wash * 36.0).min(255.0);
                let b = (DRAWER_BG[2] as f32 + wash * 92.0).min(255.0);
                let a = DRAWER_BG[3] as f32 / 255.0;
                let o = row_o + (px as usize) * 4;
                self.px[o] = (r * a).round() as u8;
                self.px[o + 1] = (g * a).round() as u8;
                self.px[o + 2] = (b * a).round() as u8;
                self.px[o + 3] = DRAWER_BG[3];
            }
        }
    }

    /// Soft bottom-right gradient scrim over the live viewport so prompt badges
    /// remain legible even over bright sky or water.
    fn draw_right_vignette(&mut self, drawer_w: i32) {
        let x0 = drawer_w.max(0);
        let wi = self.w as i32;
        let hi = self.h as i32;
        let band_h = (hi / 6).max(60);
        let y0 = (hi - band_h).max(0);
        for py in y0..hi {
            let t = (py - y0) as f32 / band_h as f32;
            let a = (t * t * 135.0).round() as u8;
            if a == 0 {
                continue;
            }
            for px in x0..wi {
                self.blend_px(px, py, 12, 14, 20, a);
            }
        }
    }

    /// GTA VI signature sharp-cornered active highlight bar: crisp pure white
    /// on the left ~52%, diagonal sheen feathering to translucent silver-grey.
    fn draw_gta_active_bar(&mut self, x: i32, y: i32, rw: i32, rh: i32) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + rw).min(self.w as i32);
        let y1 = (y + rh).min(self.h as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let inv_w = 1.0 / (rw.max(1) as f32);
        let inv_h = 1.0 / (rh.max(1) as f32);
        for py in y0..y1 {
            let v = (py - y) as f32 * inv_h;
            for px in x0..x1 {
                let u = (px - x) as f32 * inv_w;
                // Diagonal sheen ramp matching frame-6061.png & frame-6361.png.
                let diag = u + (0.5 - v) * 0.10;
                let t = ((diag - 0.50) / 0.50).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                let lum = (255.0 * (1.0 - s) + 188.0 * s).round() as u8;
                let alpha = (248.0 * (1.0 - s) + 172.0 * s).round() as u8;
                self.blend_px(px, py, lum, lum, (lum as u16 + 4).min(255) as u8, alpha);
            }
        }
        // Subtle 1px light rim on top/bottom/right edge.
        self.fill_rect(x, y, rw, 1, [255, 255, 255, 180]);
        self.fill_rect(x, y + rh - 1, rw, 1, [255, 255, 255, 110]);
        self.fill_rect(x + rw - 1, y, 1, rh, [255, 255, 255, 110]);
    }

    /// Slanted parallelogram tab (positive `slant` leans top edge right, matching
    /// GTA VI's Settings tab bar).
    fn fill_parallelogram(
        &mut self,
        x: i32,
        y: i32,
        rw: i32,
        rh: i32,
        slant: i32,
        fill: [u8; 4],
        border: [u8; 4],
    ) {
        if rw <= 2 || rh <= 2 {
            return;
        }
        let half = slant as f32 * 0.5;
        for row in 0..rh {
            let frac = row as f32 / (rh - 1).max(1) as f32;
            let shift = half - frac * slant as f32;
            let xf0 = x as f32 + shift;
            let xf1 = (x + rw) as f32 + shift;
            let ix0 = xf0.floor() as i32;
            let ix1 = xf1.ceil() as i32;
            let py = y + row;
            let is_top_or_bot = row == 0 || row == rh - 1;
            for px in ix0..=ix1 {
                let cov_l = (px as f32 + 1.0 - xf0).clamp(0.0, 1.0);
                let cov_r = (xf1 - px as f32).clamp(0.0, 1.0);
                let cov = cov_l.min(cov_r);
                if cov <= 0.001 {
                    continue;
                }
                let is_side = (px as f32 - xf0) < 1.3 || (xf1 - px as f32) < 1.3;
                let col = if is_top_or_bot || is_side {
                    border
                } else {
                    fill
                };
                let a = (col[3] as f32 * cov).round() as u8;
                self.blend_px(px, py, col[0], col[1], col[2], a);
            }
        }
    }

    fn draw_keycap(
        &mut self,
        x: i32,
        y: i32,
        rw: i32,
        rh: i32,
        label: &str,
        font_sz: i32,
        light: bool,
    ) {
        let (bg, fg) = if light {
            ([242, 244, 248, 240], TEXT_DARK)
        } else {
            ([255, 255, 255, 34], WHITE)
        };
        self.fill_rounded_rect(x, y, rw, rh, 4, bg);
        let tw = self.measure_text(label, FontKind::CondensedBold, font_sz);
        self.text(
            x + (rw - tw) / 2,
            y + (rh - font_sz) / 2 - 1,
            label,
            FontKind::CondensedBold,
            font_sz,
            fg,
        );
    }

    fn draw_prompt_badge(&mut self, x: i32, y: i32, rw: i32, rh: i32, key: &str, font_sz: i32) {
        let r = (rh / 2).min(14);
        // Subtle dark outer halo + crisp white pill matching GTA VI prompt icons.
        self.fill_rounded_rect(x - 1, y - 1, rw + 2, rh + 2, r + 1, [10, 12, 18, 200]);
        self.fill_rounded_rect(x, y, rw, rh, r, WHITE);
        let tw = self.measure_text(key, FontKind::CondensedBold, font_sz);
        self.text(
            x + (rw - tw) / 2,
            y + (rh - font_sz) / 2 - 1,
            key,
            FontKind::CondensedBold,
            font_sz,
            TEXT_DARK,
        );
    }

    fn fill_rounded_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, rad: i32, col: [u8; 4]) {
        let r = rad.min(rw / 2).min(rh / 2).max(0) as f32;
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + rw).min(self.w as i32);
        let y1 = (y + rh).min(self.h as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                let lx = (px - x) as f32 + 0.5;
                let ly = (py - y) as f32 + 0.5;
                let dx = (r - lx).max(lx - (rw as f32 - r)).max(0.0);
                let dy = (r - ly).max(ly - (rh as f32 - r)).max(0.0);
                let dist = dx.hypot(dy) - r;
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.001 {
                    let a = (col[3] as f32 * cov).round() as u8;
                    self.blend_px(px, py, col[0], col[1], col[2], a);
                }
            }
        }
    }

    fn draw_chevron(&mut self, cx: i32, cy: i32, size: i32, right: bool, col: [u8; 4]) {
        let s = size.max(3) as f32;
        let dir = if right { 1.0 } else { -1.0 };
        let p0 = (cx as f32 - dir * s * 0.45, cy as f32 - s);
        let p1 = (cx as f32 + dir * s * 0.55, cy as f32);
        let p2 = (cx as f32 - dir * s * 0.45, cy as f32 + s);
        let stroke = (s * 0.28).clamp(1.2, 2.2);
        self.draw_aa_segment(p0.0, p0.1, p1.0, p1.1, stroke, col);
        self.draw_aa_segment(p1.0, p1.1, p2.0, p2.1, stroke, col);
    }

    fn draw_aa_segment(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, col: [u8; 4]) {
        let half = width * 0.5;
        let min_x = (x0.min(x1) - half - 1.5).floor() as i32;
        let max_x = (x0.max(x1) + half + 1.5).ceil() as i32;
        let min_y = (y0.min(y1) - half - 1.5).floor() as i32;
        let max_y = (y0.max(y1) + half + 1.5).ceil() as i32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = (dx * dx + dy * dy).max(1e-6);
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let t = (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0);
                let cx = x0 + dx * t;
                let cy = y0 + dy * t;
                let dist = (fx - cx).hypot(fy - cy);
                let cov = (half + 0.65 - dist).clamp(0.0, 1.0);
                if cov > 0.001 {
                    let a = (col[3] as f32 * cov).round() as u8;
                    self.blend_px(px, py, col[0], col[1], col[2], a);
                }
            }
        }
    }

    /// Strokes our cursive `QFV` brand mark as a crisp thin outline (matching
    /// GTA VI's pink outlined `VI` header mark).
    fn draw_qfv_outline(&mut self, x: i32, y: i32, mw: i32, mh: i32, stroke: f32, col: [u8; 4]) {
        let edges = parse_qfv_outline_edges();
        for &[u0, v0, u1, v1] in edges {
            let x0 = x as f32 + u0 * mw as f32;
            let y0 = y as f32 + v0 * mh as f32;
            let x1 = x as f32 + u1 * mw as f32;
            let y1 = y as f32 + v1 * mh as f32;
            self.draw_aa_segment(x0, y0, x1, y1, stroke, col);
        }
    }

    fn text_outlined(&mut self, x: i32, y: i32, s: &str, kind: FontKind, size: i32, col: [u8; 4]) {
        let shadow = [10, 12, 18, 215];
        for (ox, oy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (1, 2)] {
            self.text(x + ox, y + oy, s, kind, size, shadow);
        }
        self.text(x, y, s, kind, size, col);
    }

    fn text_wrapped(
        &mut self,
        x: i32,
        y: i32,
        max_w: i32,
        text: &str,
        kind: FontKind,
        size: i32,
        col: [u8; 4],
        max_lines: usize,
    ) {
        let mut lines: Vec<String> = Vec::new();
        let mut cur = String::new();
        for word in text.split_whitespace() {
            let cand = if cur.is_empty() {
                word.to_owned()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && self.measure_text(&cand, kind, size) > max_w {
                lines.push(std::mem::take(&mut cur));
                cur = word.to_owned();
                if lines.len() + 1 >= max_lines {
                    break;
                }
            } else {
                cur = cand;
            }
        }
        if !cur.is_empty() && lines.len() < max_lines {
            lines.push(cur);
        }
        let step = (size as f32 * 1.32).round() as i32;
        for (i, line) in lines.iter().enumerate() {
            self.text(x, y + i as i32 * step, line, kind, size, col);
        }
    }

    fn measure_text(&self, s: &str, kind: FontKind, size: i32) -> i32 {
        #[cfg(windows)]
        {
            gdi_text::measure(s, kind, size)
        }
        #[cfg(not(windows))]
        {
            let _ = kind;
            s.chars().count() as i32 * (size / 2).max(6)
        }
    }

    fn text(&mut self, x: i32, y: i32, s: &str, kind: FontKind, size: i32, col: [u8; 4]) {
        if s.is_empty() || size <= 0 || col[3] == 0 {
            return;
        }
        #[cfg(windows)]
        {
            gdi_text::draw(self, x, y, s, kind, size, col);
        }
        #[cfg(not(windows))]
        {
            let _ = (x, y, s, kind, size, col);
        }
    }
}

/// Flattened `QFV` outline segments cached once for the lifetime of the process.
fn parse_qfv_outline_edges() -> &'static [[f32; 4]] {
    static EDGES: std::sync::OnceLock<Vec<[f32; 4]>> = std::sync::OnceLock::new();
    EDGES.get_or_init(|| {
        let bytes = QFV_PATH.as_bytes();
        let mut i = 0usize;
        let skip_ws = |i: &mut usize| {
            while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
                *i += 1;
            }
        };
        let read_num = |i: &mut usize| -> f32 {
            skip_ws(i);
            let start = *i;
            if *i < bytes.len() && (bytes[*i] == b'-' || bytes[*i] == b'+') {
                *i += 1;
            }
            while *i < bytes.len() && (bytes[*i].is_ascii_digit() || bytes[*i] == b'.') {
                *i += 1;
            }
            std::str::from_utf8(&bytes[start..*i])
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0)
        };
        let to_uv = |x: f32, y: f32| [(x - QFV_VB_X) / QFV_VB_W, (y - QFV_VB_Y) / QFV_VB_H];
        let mut edges = Vec::with_capacity(512);
        let mut cur = [0.0f32; 2];
        let mut sub_start = [0.0f32; 2];
        let mut cmd = b' ';
        while i < bytes.len() {
            skip_ws(&mut i);
            if i >= bytes.len() {
                break;
            }
            if bytes[i].is_ascii_alphabetic() {
                cmd = bytes[i];
                i += 1;
            }
            match cmd {
                b'M' => {
                    cur = [read_num(&mut i), read_num(&mut i)];
                    sub_start = cur;
                }
                b'H' => {
                    let next = [read_num(&mut i), cur[1]];
                    let a = to_uv(cur[0], cur[1]);
                    let b = to_uv(next[0], next[1]);
                    edges.push([a[0], a[1], b[0], b[1]]);
                    cur = next;
                }
                b'Q' => {
                    let p0 = cur;
                    let p1 = [read_num(&mut i), read_num(&mut i)];
                    let p2 = [read_num(&mut i), read_num(&mut i)];
                    let mut prev = to_uv(p0[0], p0[1]);
                    for s in 1..=4 {
                        let t = s as f32 / 4.0;
                        let mt = 1.0 - t;
                        let qx = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0];
                        let qy = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1];
                        let next = to_uv(qx, qy);
                        edges.push([prev[0], prev[1], next[0], next[1]]);
                        prev = next;
                    }
                    cur = p2;
                }
                b'Z' => {
                    if (cur[0] - sub_start[0]).abs() > 1e-3 || (cur[1] - sub_start[1]).abs() > 1e-3
                    {
                        let a = to_uv(cur[0], cur[1]);
                        let b = to_uv(sub_start[0], sub_start[1]);
                        edges.push([a[0], a[1], b[0], b[1]]);
                    }
                    cur = sub_start;
                    cmd = b' ';
                }
                _ => break,
            }
        }
        edges
    })
}

#[cfg(windows)]
mod gdi_text {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use windows_sys::Win32::Foundation::{RECT, SIZE};
    use windows_sys::Win32::Graphics::Gdi as gdi;

    use super::{Canvas, FontKind};

    struct Scratch {
        dc: gdi::HDC,
        bmp: gdi::HBITMAP,
        old_bmp: gdi::HGDIOBJ,
        bits: *mut u8,
        w: i32,
        h: i32,
        fonts: HashMap<(u8, i32), gdi::HFONT>,
    }

    impl Scratch {
        fn new() -> Self {
            // SAFETY: offscreen memory DC for text coverage rasterization.
            let dc = unsafe { gdi::CreateCompatibleDC(std::ptr::null_mut()) };
            Self {
                dc,
                bmp: std::ptr::null_mut(),
                old_bmp: std::ptr::null_mut(),
                bits: std::ptr::null_mut(),
                w: 0,
                h: 0,
                fonts: HashMap::new(),
            }
        }

        fn ensure_size(&mut self, w: i32, h: i32) {
            let need_w = ((w.max(64) as u32).next_power_of_two().min(2048)) as i32;
            let need_h = ((h.max(32) as u32).next_power_of_two().min(256)) as i32;
            if !self.bmp.is_null() && self.w >= need_w && self.h >= need_h {
                return;
            }
            unsafe {
                if !self.bmp.is_null() {
                    gdi::SelectObject(self.dc, self.old_bmp);
                    gdi::DeleteObject(self.bmp as _);
                    self.bmp = std::ptr::null_mut();
                    self.bits = std::ptr::null_mut();
                }
                let mut bmi: gdi::BITMAPINFO = std::mem::zeroed();
                bmi.bmiHeader.biSize = std::mem::size_of::<gdi::BITMAPINFOHEADER>() as u32;
                bmi.bmiHeader.biWidth = need_w;
                bmi.bmiHeader.biHeight = -need_h; // top-down
                bmi.bmiHeader.biPlanes = 1;
                bmi.bmiHeader.biBitCount = 32;
                bmi.bmiHeader.biCompression = gdi::BI_RGB;
                let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
                let bmp = gdi::CreateDIBSection(
                    self.dc,
                    &bmi,
                    gdi::DIB_RGB_COLORS,
                    &mut bits,
                    std::ptr::null_mut(),
                    0,
                );
                if !bmp.is_null() && !bits.is_null() {
                    self.old_bmp = gdi::SelectObject(self.dc, bmp as _);
                    self.bmp = bmp;
                    self.bits = bits.cast::<u8>();
                    self.w = need_w;
                    self.h = need_h;
                }
            }
        }

        fn font(&mut self, kind: FontKind, size: i32) -> gdi::HFONT {
            let key = (kind as u8, size);
            if let Some(&f) = self.fonts.get(&key) {
                return f;
            }
            let (face_str, weight) = match kind {
                FontKind::CondensedBold => ("Bahnschrift SemiBold Condensed\0", gdi::FW_BOLD),
                FontKind::Condensed => ("Bahnschrift Condensed\0", gdi::FW_SEMIBOLD),
                FontKind::SemiBold => ("Segoe UI Semibold\0", gdi::FW_SEMIBOLD),
                FontKind::Regular => ("Segoe UI\0", gdi::FW_NORMAL),
            };
            let face: Vec<u16> = face_str.encode_utf16().collect();
            // SAFETY: creates a GDI font handle cached on this thread.
            let f = unsafe {
                gdi::CreateFontW(
                    -size,
                    0,
                    0,
                    0,
                    weight as i32,
                    0,
                    0,
                    0,
                    u32::from(gdi::DEFAULT_CHARSET),
                    u32::from(gdi::OUT_TT_PRECIS),
                    u32::from(gdi::CLIP_DEFAULT_PRECIS),
                    u32::from(gdi::ANTIALIASED_QUALITY),
                    u32::from(gdi::DEFAULT_PITCH | gdi::FF_SWISS),
                    face.as_ptr(),
                )
            };
            self.fonts.insert(key, f);
            f
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            unsafe {
                if !self.bmp.is_null() {
                    gdi::SelectObject(self.dc, self.old_bmp);
                    gdi::DeleteObject(self.bmp as _);
                }
                for (_, f) in self.fonts.drain() {
                    gdi::DeleteObject(f as _);
                }
                if !self.dc.is_null() {
                    gdi::DeleteDC(self.dc);
                }
            }
        }
    }

    thread_local! {
        static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
    }

    pub(super) fn measure(s: &str, kind: FontKind, size: i32) -> i32 {
        if s.is_empty() || size <= 0 {
            return 0;
        }
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.dc.is_null() {
                return s.len() as i32 * (size / 2).max(5);
            }
            let f = sc.font(kind, size);
            let wide: Vec<u16> = s.encode_utf16().collect();
            let mut sz = SIZE { cx: 0, cy: 0 };
            unsafe {
                let old = gdi::SelectObject(sc.dc, f as _);
                gdi::GetTextExtentPoint32W(sc.dc, wide.as_ptr(), wide.len() as i32, &mut sz);
                gdi::SelectObject(sc.dc, old);
            }
            sz.cx
        })
    }

    pub(super) fn draw(
        canvas: &mut Canvas<'_>,
        x: i32,
        y: i32,
        s: &str,
        kind: FontKind,
        size: i32,
        col: [u8; 4],
    ) {
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.dc.is_null() {
                return;
            }
            let f = sc.font(kind, size);
            let wide: Vec<u16> = s.encode_utf16().collect();
            let mut sz = SIZE { cx: 0, cy: 0 };
            unsafe {
                let old = gdi::SelectObject(sc.dc, f as _);
                gdi::GetTextExtentPoint32W(sc.dc, wide.as_ptr(), wide.len() as i32, &mut sz);
                gdi::SelectObject(sc.dc, old);
            }
            let bw = (sz.cx + 4).clamp(1, 2048);
            let bh = (sz.cy + 4).clamp(1, 256);
            sc.ensure_size(bw, bh);
            if sc.bits.is_null() {
                return;
            }
            let stride = sc.w as usize * 4;
            // Clear only the used rectangle in the DIB to pure black.
            unsafe {
                for row in 0..bh as usize {
                    std::ptr::write_bytes(sc.bits.add(row * stride), 0, bw as usize * 4);
                }
                let old = gdi::SelectObject(sc.dc, f as _);
                gdi::SetBkMode(sc.dc, gdi::TRANSPARENT as i32);
                gdi::SetTextColor(sc.dc, 0x00FF_FFFF); // white coverage mask
                let mut rc = RECT {
                    left: 0,
                    top: 0,
                    right: bw,
                    bottom: bh,
                };
                gdi::DrawTextW(
                    sc.dc,
                    wide.as_ptr(),
                    wide.len() as i32,
                    &mut rc,
                    gdi::DT_LEFT | gdi::DT_TOP | gdi::DT_SINGLELINE | gdi::DT_NOPREFIX,
                );
                gdi::GdiFlush();
                gdi::SelectObject(sc.dc, old);

                for row in 0..bh {
                    let src_row = sc.bits.add(row as usize * stride);
                    for col_i in 0..bw {
                        // Grayscale AA coverage in green channel (0..=255).
                        let cov = *src_row.add(col_i as usize * 4 + 1);
                        if cov > 0 {
                            let a = ((u32::from(cov) * u32::from(col[3]) + 127) / 255) as u8;
                            canvas.blend_px(x + col_i, y + row, col[0], col[1], col[2], a);
                        }
                    }
                }
            }
        });
    }
}
