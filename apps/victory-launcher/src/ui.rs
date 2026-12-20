//! The window: a header with the tabs, the page under it, and the launch
//! dock. It only reads the state (`app`) and names what a press does; the
//! lighting stage (`stage`) draws it by the marks set here.

mod advanced;
mod controls;
mod display;
mod graphics;
pub mod icons;
mod play;
pub mod widgets;

use std::f32::consts::FRAC_PI_2;

use rune::{
    Color, Cursor, Cx, El, ScrollSpec, Spring, Transition, col, el, icon, row, spacer, text,
};

use crate::app::{App, Tab};
use crate::theme::{self, hex, mat, mk, pal, ty};
use widgets::{Btn, Look, act, button, tone_color, tone_icon};

/// The widest the page's content gets.
const CONTENT: f32 = 1000.0;
const HEADER_H: f32 = 62.0;
/// The wordmark's height.
const MARK_H: f32 = 36.0;
const TAB_W: f32 = 104.0;
const TAB_H: f32 = 36.0;
/// The Launch button's height.
const CTA_H: f32 = 48.0;

pub fn view(s: &App, cx: &mut Cx<App>) -> El {
    let k = theme::kit();
    let l = Look::new(&k, cx.env().scale);
    let (width, _) = cx.window_size();
    let mut layer = Vec::new();
    let page = match s.tab {
        Tab::Play => play::page(s, &l, &mut layer, width),
        Tab::Display => display::page(s, &l, &mut layer, width),
        Tab::Graphics => graphics::page(s, &l, &mut layer, width),
        Tab::Controls => controls::page(s, &l),
        Tab::Advanced => advanced::page(s, &l),
    };
    let body = col()
        .key("body")
        .w_full()
        .grow(1.0)
        .shrink()
        .min_h(0.0)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(
            col().key("lane").w_full().items_center().child(
                page.key(format!("page-{}", s.tab.id()))
                    .w_full()
                    .max_w(CONTENT + 56.0)
                    .px(28.0)
                    .pt(18.0)
                    .pb(22.0)
                    .gap(16.0)
                    .transition(Transition::asymmetric(
                        Transition::opacity(),
                        Transition::identity(),
                    ))
                    .opacity_motion(Spring::new(0.22, 0.0)),
            ),
        );
    let mut window = col().key("window").w_full().h_full();
    if !s.fx {
        // Without the stage nothing is under the window: paint it.
        window = window.fill(l.p.base);
    }
    window = window.child(header(s, &l));
    if let Some(b) = banner(s, &l) {
        window = window.child(b);
    }
    let base = window.child(body).child(dock(s, &l, width));
    let overlays = layer.into_iter().map(|e| e.mark(mk(mat::OVERLAY)));
    rune_kit::root(base, overlays)
}

// ---------------------------------------------------------------- header

/// The header's and the dock's content keeps the page's edges.
fn lane(key: &str, inner: El) -> El {
    col()
        .key(key)
        .w_full()
        .items_center()
        .child(inner.w_full().max_w(CONTENT + 56.0).px(28.0))
}

/// The tabs: words on the header, and under the chosen one a piece of the
/// horizon that springs to it.
fn tabs(s: &App) -> El {
    let p = pal();
    let idx = Tab::ALL.iter().position(|t| *t == s.tab).unwrap_or(0);
    let mut bar = el()
        .key("tabs")
        .role("tablist")
        .size(TAB_W * Tab::ALL.len() as f32, HEADER_H)
        .mark(mk(mat::NONE))
        .child(
            el().key("tab-pill")
                .absolute(idx as f32 * TAB_W, HEADER_H - 2.0)
                .size(TAB_W, 2.0)
                .radius(1.0)
                .fill(p.coral)
                .linear_gradient(FRAC_PI_2, theme::horizon())
                .lead(widgets::TRAVEL, Spring::new(0.52, 0.0))
                .mark(mk(mat::EMISSIVE)),
        );
    for (i, t) in Tab::ALL.into_iter().enumerate() {
        let selected = i == idx;
        bar = bar.child(
            row()
                .key(format!("tab-{}", t.id()))
                .role("tab")
                .label(t.label())
                .a11y_selected(selected)
                .absolute(i as f32 * TAB_W, (HEADER_H - TAB_H) / 2.0)
                .size(TAB_W, TAB_H)
                .radius(widgets::R_CONTROL)
                .center()
                .cursor(Cursor::Pointer)
                .hover(if selected {
                    Color::TRANSPARENT
                } else {
                    Color::WHITE.alpha(0.06)
                })
                .focusable(true)
                .focus_ring(2.0, -2.0, p.lagoon)
                .on_press(move |s: &mut App| s.tab = t)
                .child(
                    text(t.label())
                        .key("label")
                        .font(ty::TAB)
                        .color(if selected { p.text } else { p.text_secondary }),
                ),
        );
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

fn header(s: &App, l: &Look) -> El {
    let p = l.p;
    let bar = row()
        .key("header-row")
        .h(HEADER_H)
        .center_y()
        .mark(mk(mat::NONE))
        .child(wordmark())
        .child(spacer())
        .child(tabs(s));
    col()
        .key("header-wrap")
        .w_full()
        .child(
            lane("header", bar)
                .fill(p.card.alpha(0.42))
                .mark(mk(mat::SLAB)),
        )
        .child(
            // The horizon: the line the tabs' mark rides on.
            el().key("horizon")
                .w_full()
                .h(l.hair.max(1.0))
                .fill(p.card_edge)
                .mark(mk(mat::NONE)),
        )
}

// ---------------------------------------------------------------- banner

fn banner(s: &App, l: &Look) -> Option<El> {
    let m = s.message.as_ref()?;
    let p = l.p;
    let tone = tone_color(p, m.tone);
    Some(
        col().key("banner-lane").w_full().items_center().child(
            row()
                .key("banner")
                .role("status")
                .w_full()
                .max_w(CONTENT)
                .mx(28.0)
                .mt(12.0)
                .px(14.0)
                .py(10.0)
                .gap(11.0)
                .radius(widgets::R_CONTROL)
                .fill(p.card)
                .gradient(tone.alpha(0.14), tone.alpha(0.07))
                .border(1.0, tone.alpha(0.55))
                .mark(mk(mat::CONTROL))
                .child(
                    icon(tone_icon(m.tone), 16.0)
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
                        .hover(Color::WHITE.alpha(0.1))
                        .focusable(true)
                        .focus_ring(2.0, 1.0, p.lagoon)
                        .on_press(|s: &mut App| s.message = None)
                        .mark(mk(mat::NONE))
                        .child(icon(&icons::CLOSE, 12.0).key("x").color(p.text_secondary)),
                ),
        ),
    )
}

// ---------------------------------------------------------------- dock

fn dock(s: &App, l: &Look, width: f32) -> El {
    let p = l.p;
    let narrow = width < 900.0;
    // Under the line, on the other tabs: what the Play tab's deck says.
    let sub = if let Some(g) = &s.game {
        format!("Log: {}", g.log.display())
    } else if s.tab == Tab::Play {
        String::new()
    } else if let Some(w) = &s.warm {
        w.state.status()
    } else if !s.facts.game.exe {
        format!(
            "{} not found: choose the game folder under Advanced",
            crate::config::GAME_EXE
        )
    } else {
        String::new()
    };
    let mut copy = col().key("dock-copy").grow(1.0).shrink().gap(3.0).child(
        text(s.dock_line())
            .key("dock-line")
            .font(ty::TITLE)
            .color(p.text)
            .wrap()
            .max_lines(2)
            .help_when_truncated(s.dock_line()),
    );
    if !sub.is_empty() {
        copy = copy.child(
            text(sub.clone())
                .key("dock-sub")
                .font(ty::SMALL)
                .color(p.text_tertiary)
                .truncate()
                .help_when_truncated(sub),
        );
    }
    let action = if s.game.is_some() {
        act(
            button("stop-game", "Stop", Some(&icons::STOP), Btn::Danger)
                .h(CTA_H)
                .w(150.0),
            true,
            |s: &mut App, _| s.stop_game(),
        )
    } else {
        cta(s, if narrow { 250.0 } else { 290.0 })
    };
    let bar = row()
        .key("dock-row")
        .h(78.0)
        .gap(16.0)
        .center_y()
        .mark(mk(mat::NONE))
        .child(copy)
        .child(action);
    col()
        .key("dock-wrap")
        .w_full()
        .child(
            el().key("dock-edge")
                .w_full()
                .h(l.hair.max(1.0))
                .fill(p.card_edge)
                .mark(mk(mat::NONE)),
        )
        .child(
            lane("dock", bar)
                .fill(p.base_deep.alpha(0.82))
                .mark(mk(mat::SLAB)),
        )
}

/// The Launch button: the horizon, as a slab of liquid metal when the
/// lights are on (the stage's).
fn cta(s: &App, width: f32) -> El {
    let p = pal();
    let enabled = s.launch_enabled();
    // In the accent when a press starts something.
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
        .size(width, CTA_H)
        .radius(crate::stage::CTA_RADIUS)
        .gap(10.0)
        .center()
        .motion(widgets::SPRING)
        .fill(if ready { p.coral } else { p.control })
        .border(
            1.0,
            if ready {
                Color::srgb(0xffc9a8).alpha(0.8)
            } else {
                p.control_stroke
            },
        )
        .mark(mk(if ready { mat::EMISSIVE } else { mat::CONTROL }));
    if ready {
        b = b.linear_gradient(FRAC_PI_2, theme::horizon());
    }
    b = b
        .child(
            icon(&icons::PLAY, 16.0)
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
            .hover(Color::WHITE.alpha(0.1))
            .press(Color::BLACK.alpha(0.16))
            .press_scale(0.975)
            .focusable(true)
            .focus_ring(2.0, 3.0, p.lagoon)
            .on_press(|s: &mut App| s.launch_pressed());
    } else {
        b = b
            .disabled(true)
            .help("Available once core shaders finish compiling.");
    }
    b
}
