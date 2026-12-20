//! The window: a Graphite top toolbar, a split body (scrollable workspace on
//! the left, persistent live Launch inspector on the right), and an optional
//! startup glass + cursive-QFV intro overlay. It only reads the state (`app`)
//! and names what a press does; the lighting stage (`stage`) draws it by the
//! marks set here.

mod advanced;
mod controls;
mod display;
mod graphics;
pub mod icons;
mod play;
pub mod widgets;

use rune::{
    Align, Color, Cursor, Cx, El, Icon, ScrollSpec, Spring, Transition, col, el, icon, row, spacer,
    text,
};

use crate::app::{App, Tab};
use crate::cache_check;
use crate::theme::{self, hex, mat, mk, pal, ty};
use widgets::{Btn, Look, act, button, tone_color, tone_icon};

/// Top toolbar height.
const HEADER_H: f32 = 58.0;
/// Wordmark height in the toolbar.
const MARK_H: f32 = 28.0;
const TAB_H: f32 = 34.0;
/// Launch button height in the inspector.
const CTA_H: f32 = 46.0;

fn inspector_width(window_width: f32) -> f32 {
    if window_width >= 960.0 { 324.0 } else { 256.0 }
}

pub fn view(s: &App, cx: &mut Cx<App>) -> El {
    let k = theme::kit();
    let l = Look::new(&k, cx.env().scale);
    let (width, height) = cx.window_size();
    let side_w = inspector_width(width);
    let ws_w = (width - side_w - 1.0).max(400.0);
    let pad_x = if width >= 940.0 { 28.0 } else { 20.0 };

    let mut layer = Vec::new();
    let page = match s.tab {
        Tab::Play => play::page(s, &l, &mut layer, ws_w),
        Tab::Display => display::page(s, &l, &mut layer, ws_w),
        Tab::Graphics => graphics::page(s, &l, &mut layer, ws_w),
        Tab::Controls => controls::page(s, &l),
        Tab::Advanced => advanced::page(s, &l, ws_w),
    };

    let mut content = col()
        .key(format!("page-{}", s.tab.id()))
        .w_full()
        .max_w(860.0)
        .px(pad_x)
        .pt(20.0)
        .pb(24.0)
        .gap(18.0)
        .transition(Transition::asymmetric(
            Transition::opacity(),
            Transition::identity(),
        ))
        .opacity_motion(Spring::new(0.20, 0.0));
    if let Some(b) = banner(s, &l) {
        content = content.child(b);
    }
    content = content.child(page);

    let body = col()
        .key("body")
        .grow(1.0)
        .shrink()
        .min_w(0.0)
        .min_h(0.0)
        .h_full()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(col().key("lane").w_full().items_center().child(content));

    let split = row()
        .key("workspace")
        .w_full()
        .grow(1.0)
        .shrink()
        .min_h(0.0)
        .child(body)
        .child(
            el().key("split-edge")
                .w(l.hair.max(1.0))
                .h_full()
                .fill(l.p.card_stroke)
                .mark(mk(mat::NONE)),
        )
        .child(inspector(s, &l, side_w, width < 960.0));

    let mut window = col().key("window").w_full().h_full().fill(l.p.base);
    window = window.child(header(s, &l, width)).child(split);

    if s.intro {
        window = window.child(intro_overlay(width, height));
    }

    let overlays = layer.into_iter().map(|e| e.mark(mk(mat::OVERLAY)));
    rune_kit::root(window, overlays)
}

// ---------------------------------------------------------------- header

fn tab_icon(t: Tab) -> &'static Icon {
    match t {
        Tab::Play => &icons::TAB_PLAY,
        Tab::Display => &icons::TAB_DISPLAY,
        Tab::Graphics => &icons::TAB_GRAPHICS,
        Tab::Controls => &icons::TAB_CONTROLS,
        Tab::Advanced => &icons::TAB_ADVANCED,
    }
}

/// The tabs: left-aligned toolbar buttons with a subtle cobalt-accented pill.
fn tabs(s: &App, width: f32) -> El {
    let p = pal();
    let idx = Tab::ALL.iter().position(|t| *t == s.tab).unwrap_or(0);
    let compact = width < 880.0;
    let tab_w = if compact { 82.0 } else { 104.0 };
    let gap = 4.0;
    let step = tab_w + gap;
    let total_w = step * Tab::ALL.len() as f32 - gap;
    let y0 = (HEADER_H - TAB_H) / 2.0;

    let mut bar = el()
        .key("tabs")
        .role("tablist")
        .size(total_w, HEADER_H)
        .mark(mk(mat::NONE))
        .child(
            el().key("tab-pill")
                .absolute(idx as f32 * step, y0)
                .size(tab_w, TAB_H)
                .radius(widgets::R_CONTROL)
                .fill(p.control)
                .border(1.0, p.control_stroke)
                .lead(widgets::TRAVEL, Spring::new(0.42, 0.0))
                .mark(mk(mat::CONTROL))
                .child(
                    el().key("tab-accent")
                        .absolute(10.0, TAB_H - 2.5)
                        .size(tab_w - 20.0, 2.0)
                        .radius(1.0)
                        .fill(p.accent)
                        .mark(mk(mat::EMISSIVE)),
                ),
        );

    for (i, t) in Tab::ALL.into_iter().enumerate() {
        let selected = i == idx;
        let mut cell = row()
            .key(format!("tab-{}", t.id()))
            .role("tab")
            .label(t.label())
            .a11y_selected(selected)
            .absolute(i as f32 * step, y0)
            .size(tab_w, TAB_H)
            .radius(widgets::R_CONTROL)
            .gap(7.0)
            .center()
            .cursor(Cursor::Pointer)
            .hover(if selected {
                Color::TRANSPARENT
            } else {
                Color::WHITE.alpha(0.05)
            })
            .focusable(true)
            .focus_ring(2.0, -2.0, p.lagoon)
            .on_press(move |s: &mut App| s.tab = t);
        if !compact {
            cell = cell.child(icon(tab_icon(t), 14.0).key("icon").color(if selected {
                p.accent
            } else {
                p.text_tertiary
            }));
        }
        cell = cell.child(
            text(t.label())
                .key("label")
                .font(ty::TAB)
                .color(if selected { p.text } else { p.text_secondary }),
        );
        bar = bar.child(cell);
    }
    bar
}

/// "QFV" in script. The icon's box is square, so it is hung in a box of
/// the mark's own shape.
fn wordmark() -> El {
    let (w, h) = (MARK_H * icons::QFV_ASPECT, MARK_H);
    el().key("wordmark")
        .role("img")
        .label("QFV")
        .size(w, h)
        .mark(mk(mat::NONE))
        .child(
            icon(&icons::QFV, w)
                .key("mark")
                .absolute(0.0, (h - w) / 2.0)
                .color(pal().text),
        )
}

fn status_summary(s: &App) -> (String, Color) {
    let p = pal();
    if s.game.is_some() {
        return ("Running".into(), p.accent);
    }
    if let Some(w) = &s.warm {
        if w.stopping.is_some() {
            return ("Saving progress".into(), p.caution);
        }
        if w.state.core_ready() {
            return ("Core ready".into(), p.success);
        }
        let pct = (w.state.fraction().clamp(0.0, 1.0) * 100.0).round() as u32;
        return (format!("Warming {pct}%"), p.caution);
    }
    if s.facts.victory_exe.is_none() || !s.facts.game.exe {
        return ("Setup required".into(), p.critical);
    }
    if s.cache.as_ref().is_some_and(cache_check::Status::stale) {
        return ("Needs warming".into(), p.caution);
    }
    ("Ready".into(), p.success)
}

fn status_chip(s: &App) -> El {
    let p = pal();
    let (label, dot) = status_summary(s);
    row()
        .key("header-status")
        .h(26.0)
        .px(10.0)
        .gap(7.0)
        .center_y()
        .radius(13.0)
        .fill(dot.alpha(0.12))
        .border(1.0, dot.alpha(0.32))
        .mark(mk(mat::NONE))
        .child(
            el().key("dot")
                .size(7.0, 7.0)
                .radius(3.5)
                .fill(dot)
                .mark(mk(mat::NONE)),
        )
        .child(
            text(label)
                .key("label")
                .font(ty::SMALL_STRONG)
                .color(p.text),
        )
}

fn header(s: &App, l: &Look, width: f32) -> El {
    let p = l.p;
    let bar = row()
        .key("header")
        .w_full()
        .h(HEADER_H)
        .px(if width >= 940.0 { 24.0 } else { 18.0 })
        .gap(if width >= 940.0 { 22.0 } else { 14.0 })
        .center_y()
        .fill(p.base_deep)
        .mark(mk(mat::SLAB))
        .child(wordmark())
        .child(tabs(s, width))
        .child(spacer())
        .child(status_chip(s));
    col().key("header-wrap").w_full().child(bar).child(
        el().key("horizon")
            .w_full()
            .h(l.hair.max(1.0))
            .fill(p.card_stroke)
            .mark(mk(mat::NONE)),
    )
}

// ---------------------------------------------------------------- banner

fn banner(s: &App, l: &Look) -> Option<El> {
    let m = s.message.as_ref()?;
    let p = l.p;
    let tone = tone_color(p, m.tone);
    Some(
        row()
            .key("banner")
            .role("status")
            .w_full()
            .px(14.0)
            .py(10.0)
            .gap(10.0)
            .radius(widgets::R_CONTROL)
            .fill(p.card)
            .gradient(tone.alpha(0.14), tone.alpha(0.05))
            .border(1.0, tone.alpha(0.45))
            .mark(mk(mat::CONTROL))
            .child(
                icon(tone_icon(m.tone), 15.0)
                    .key("sign")
                    .color(tone)
                    .mt(1.0)
                    .mark(mk(mat::NONE)),
            )
            .child(
                text(m.text.clone())
                    .key("words")
                    .grow(1.0)
                    .shrink()
                    .font(ty::BODY)
                    .color(p.text)
                    .wrap()
                    .selectable(true)
                    .mark(mk(mat::NONE)),
            )
            .child(
                row()
                    .key("banner-close")
                    .role("button")
                    .label("Dismiss")
                    .size(22.0, 22.0)
                    .radius(11.0)
                    .center()
                    .cursor(Cursor::Pointer)
                    .hover(Color::WHITE.alpha(0.10))
                    .focusable(true)
                    .focus_ring(2.0, 1.0, p.lagoon)
                    .on_press(|s: &mut App| s.message = None)
                    .mark(mk(mat::NONE))
                    .child(icon(&icons::CLOSE, 12.0).key("x").color(p.text_secondary)),
            ),
    )
}

// ---------------------------------------------------------------- inspector (dock)

/// Live nested resolution diagram: Output frame (sky-cobalt) + Internal
/// render frame (teal-cyan) inside a recessed well.
fn resolution_diagram(s: &App, side_w: f32, compact: bool) -> El {
    let p = pal();
    let (dw, dh) = s.s.display_size();
    let (iw, ih) = s.s.internal_size();
    let aspect = (dw.max(1) as f32 / dh.max(1) as f32).clamp(0.75, 3.6);
    let scale_x = (iw as f32 / dw.max(1) as f32).clamp(0.25, 1.0);
    let scale_y = (ih as f32 / dh.max(1) as f32).clamp(0.25, 1.0);

    let well_w = (side_w - 40.0).max(180.0);
    let well_h: f32 = if compact { 112.0 } else { 134.0 };
    let top_pad: f32 = 12.0;
    let bot_pad: f32 = 28.0;
    let avail_w = (well_w - 30.0).max(80.0);
    let avail_h = (well_h - top_pad - bot_pad).max(48.0);
    let (out_w, out_h) = if avail_w / avail_h > aspect {
        (avail_h * aspect, avail_h)
    } else {
        (avail_w, avail_w / aspect)
    };
    let in_w = (out_w * scale_x).max(16.0);
    let in_h = (out_h * scale_y).max(10.0);
    let ox = (well_w - out_w) * 0.5;
    let oy = top_pad + (avail_h - out_h) * 0.5;
    let ix = (out_w - in_w) * 0.5;
    let iy = (out_h - in_h) * 0.5;

    let pct_tag = if s.s.dlss {
        format!("DLSS {}", s.s.dlss_mode.label())
    } else {
        format!("{}%", s.s.render_scale_pct)
    };

    el().key("res-well")
        .size(well_w, well_h)
        .radius(widgets::R_CONTROL)
        .fill(p.input)
        .gradient(p.accent.alpha(0.08), Color::TRANSPARENT)
        .border(1.0, p.card_stroke)
        .mark(mk(mat::WELL))
        .child(
            // Output frame (cobalt-sky)
            el().key("res-output")
                .absolute(ox, oy)
                .size(out_w, out_h)
                .radius(3.0)
                .fill(p.accent.alpha(0.10))
                .border(1.5, p.accent.alpha(0.88))
                .motion(Spring::new(0.32, 0.0))
                .mark(mk(mat::NONE))
                .child(
                    // Internal render frame (teal-cyan)
                    el().key("res-internal")
                        .absolute(ix, iy)
                        .size(in_w, in_h)
                        .radius(2.0)
                        .fill(p.lagoon.alpha(0.24))
                        .gradient(p.lagoon.alpha(0.34), p.accent.alpha(0.14))
                        .border(1.5, p.lagoon)
                        .shadow(1.0, 5.0, Color::BLACK.alpha(0.45))
                        .motion(Spring::new(0.28, 0.0))
                        .mark(mk(mat::NONE)),
                ),
        )
        .child(
            text(pct_tag)
                .key("res-tag")
                .absolute(10.0, well_h - 21.0)
                .font(ty::MONO)
                .color(p.text_secondary)
                .mark(mk(mat::NONE)),
        )
}

fn spec_row(
    key: &str,
    swatch: Option<(Color, bool)>,
    label: &str,
    value: impl Into<String>,
    val_color: Color,
) -> El {
    let p = pal();
    let mut left = row().key("left").gap(7.0).center_y();
    if let Some((c, filled)) = swatch {
        let mut sq = el()
            .key("swatch")
            .size(9.0, 9.0)
            .radius(2.0)
            .border(1.5, c)
            .mark(mk(mat::NONE));
        if filled {
            sq = sq.fill(c.alpha(0.35));
        }
        left = left.child(sq);
    }
    left = left.child(
        text(label)
            .key("name")
            .font(ty::SMALL)
            .color(p.text_tertiary),
    );
    row()
        .key(key)
        .w_full()
        .min_h(30.0)
        .py(5.0)
        .gap(10.0)
        .center_y()
        .justify_between()
        .mark(mk(mat::NONE))
        .child(left)
        .child(
            text(value.into())
                .key("value")
                .font(ty::SMALL_STRONG)
                .font_features([(*b"tnum", 1)])
                .align(Align::End)
                .color(val_color)
                .truncate(),
        )
}

fn inspector(s: &App, l: &Look, side_w: f32, compact: bool) -> El {
    let p = l.p;
    let st = &s.s;
    let (dw, dh) = st.display_size();
    let (iw, ih) = st.internal_size();

    let upscaler = if st.dlss {
        format!("DLSS {}", st.dlss_mode.label())
    } else {
        st.upscaler.label().to_owned()
    };
    let fps_base = match st.fps {
        crate::config::FpsCap::Unlimited => "Unlimited".to_owned(),
        other => format!("{} FPS", other.label()),
    };
    let fps = match st.hdr {
        crate::config::HdrMode::On => format!("{fps_base} · HDR"),
        _ => fps_base,
    };

    let spec_rows = [
        spec_row(
            "spec-output",
            Some((p.accent, false)),
            "Output",
            format!("{dw} × {dh}"),
            p.text,
        ),
        spec_row(
            "spec-internal",
            Some((p.lagoon, true)),
            "Internal",
            format!("{iw} × {ih}"),
            p.text,
        ),
        spec_row("spec-console", None, "Console", st.console.label(), p.text),
        spec_row(
            "spec-rt",
            None,
            "Ray tracing",
            if st.ray_tracing { "On" } else { "Off" },
            if st.ray_tracing {
                p.success
            } else {
                p.text_tertiary
            },
        ),
        spec_row(
            "spec-upscaler",
            None,
            "Upscaler",
            upscaler,
            if st.dlss { p.accent } else { p.text },
        ),
        spec_row("spec-fps", None, "Title frame rate", fps, p.text),
    ];

    let mut table = col().key("spec-table").w_full().mark(mk(mat::NONE));
    let n = spec_rows.len();
    for (i, r) in spec_rows.into_iter().enumerate() {
        table = table.child(r);
        if i + 1 < n {
            table = table.child(
                el().key(format!("sep{i}"))
                    .h(l.hair)
                    .w_full()
                    .fill(p.card_stroke.alpha(0.75)),
            );
        }
    }

    // Bottom footer inside the inspector: status/path + primary launch action.
    let foot_note = if s.game.is_some() {
        s.dock_line()
    } else if s.warm.as_ref().is_some_and(|w| !w.state.core_ready()) {
        "Launch unlocks when core shaders finish.".into()
    } else if !s.s.game_dir.trim().is_empty() {
        s.s.game_dir.clone()
    } else {
        "Choose the game folder to begin.".into()
    };

    let action = if s.game.is_some() {
        act(
            button("stop-game", "Stop Game", Some(&icons::STOP), Btn::Danger)
                .h(CTA_H)
                .w_full(),
            true,
            |s: &mut App, _| s.stop_game(),
        )
    } else {
        cta(s)
    };

    let mut head = row()
        .key("inspector-head")
        .w_full()
        .center_y()
        .justify_between()
        .child(
            text("Launch settings")
                .key("title")
                .font(ty::SECTION)
                .color(p.text),
        );
    if st.dlss {
        head = head.child(
            row()
                .key("dlss-pill")
                .h(20.0)
                .px(7.0)
                .radius(4.0)
                .center()
                .fill(p.accent.alpha(0.14))
                .border(1.0, p.accent.alpha(0.35))
                .child(text("DLSS").key("t").font(ty::SMALL_STRONG).color(p.accent)),
        );
    }

    col()
        .key("dock")
        .w(side_w)
        .h_full()
        .px(20.0)
        .py(20.0)
        .gap(14.0)
        .fill(p.base_deep)
        .mark(mk(mat::SLAB))
        .child(head)
        .child(resolution_diagram(s, side_w, compact))
        .child(table)
        .child(spacer())
        .child(
            col()
                .key("dock-foot")
                .w_full()
                .gap(10.0)
                .mark(mk(mat::NONE))
                .child(
                    text(foot_note.clone())
                        .key("dock-line")
                        .font(ty::SMALL)
                        .color(if s.game.is_some() {
                            p.accent
                        } else {
                            p.text_tertiary
                        })
                        .truncate_middle()
                        .w_full()
                        .help_when_truncated(foot_note),
                )
                .child(action),
        )
}

/// The Launch button: crisp satin cobalt-sky bevel when ready, muted
/// graphite when waiting on core shaders or setup.
fn cta(s: &App) -> El {
    let p = pal();
    let enabled = s.launch_enabled();
    let ready = s.launch_ready();
    let name = s.launch_label();
    let ink = if ready {
        theme::on_accent(hex::ACCENT)
    } else if enabled {
        p.text
    } else {
        p.text_tertiary
    };
    let mut b = row()
        .key("cta")
        .role("button")
        .label(name)
        .w_full()
        .h(CTA_H)
        .radius(crate::stage::CTA_RADIUS)
        .gap(9.0)
        .center()
        .motion(widgets::SPRING)
        .fill(if ready { p.accent } else { p.control })
        .border(
            1.0,
            if ready {
                p.accent_hi.alpha(0.85)
            } else {
                p.control_stroke
            },
        )
        .mark(mk(if ready { mat::EMISSIVE } else { mat::CONTROL }));
    if ready {
        b = b.linear_gradient(0.0, theme::cta_gradient());
    }
    b = b
        .child(
            icon(&icons::PLAY, 15.0)
                .key("cta-icon")
                .color(ink)
                .mark(mk(mat::NONE)),
        )
        .child(
            text(name)
                .key("cta-label")
                .font(ty::HERO)
                .color(ink)
                .mark(mk(mat::NONE)),
        );
    if enabled {
        b = b
            .cursor(Cursor::Pointer)
            .hover(Color::WHITE.alpha(0.10))
            .press(Color::BLACK.alpha(0.16))
            .press_scale(0.98)
            .focusable(true)
            .focus_ring(2.0, 2.0, p.lagoon)
            .on_press(|s: &mut App| s.launch_pressed());
    } else {
        b = b
            .disabled(true)
            .help("Available once core shaders finish compiling.");
    }
    b
}

// ---------------------------------------------------------------- startup intro

/// Full-window click-to-skip catcher plus the centered cursive QFV glyph drawn
/// directly onto the full-window frosted glass pass.
fn intro_overlay(width: f32, height: f32) -> El {
    let mark_h = (height * 0.185).clamp(96.0, 140.0);
    let mark_w = mark_h * icons::QFV_ASPECT;
    let mx = (width - mark_w) * 0.5;
    let my = (height - mark_h) * 0.5;

    el().key("intro-veil")
        .absolute(0.0, 0.0)
        .size(width, height)
        .cursor(Cursor::Pointer)
        .on_press(|s: &mut App| s.dismiss_intro())
        .mark(mk(mat::NONE))
        .child(
            // Drawn into `stage::Res::intro` (via `mat::INTRO_MARK`) and
            // calligraphically revealed directly on the full-window glass.
            el().key("intro-mark")
                .absolute(mx, my)
                .size(mark_w, mark_h)
                .mark(mk(mat::INTRO_MARK))
                .child(
                    icon(&icons::QFV, mark_w)
                        .key("intro-qfv-glyph")
                        .absolute(0.0, (mark_h - mark_w) * 0.5)
                        .color(Color::WHITE)
                        .mark(mk(mat::INTRO_MARK)),
                ),
        )
}
