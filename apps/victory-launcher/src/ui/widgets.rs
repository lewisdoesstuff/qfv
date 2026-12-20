//! The launcher's controls, built from Rune elements so each part carries
//! the mark the lighting stage reads (`theme::mat`): a switch's track is a
//! well until it is on, its knob rides above it; a card is a bevelled slab;
//! a chosen segment is a raised pill that springs to its place.
//!
//! One of each: one card, one pair of buttons (and the one that stops
//! things), three corner radii (`R_CARD`, `R_CONTROL`, `R_INNER`).

use rune::{Align, Color, Cursor, Drag, El, Icon, Phase, Spring, Tx, col, el, icon, row, text};
use rune_kit::{Kit, Select, SelectAppearance, SelectOption, SelectState};

use crate::app::{App, Tone};
use crate::theme::{self, Pal, hex, mat, mk, pal, ty};

use super::icons;

/// What every builder needs: the palette, the kit's tokens and one device
/// pixel in points.
pub struct Look<'a> {
    pub p: &'static Pal,
    pub k: &'a Kit,
    pub hair: f32,
}

impl<'a> Look<'a> {
    pub fn new(k: &'a Kit, scale: f32) -> Self {
        Look {
            p: pal(),
            k,
            hair: 1.0 / scale.max(1.0),
        }
    }
}

/// The corner radii: a card, a control on it, a part inside a control.
pub const R_CARD: f32 = 8.0;
pub const R_CONTROL: f32 = 6.0;
pub const R_INNER: f32 = 4.0;
/// A button's height.
pub const BUTTON_H: f32 = 34.0;

/// How a control moves: quick, with a little overshoot.
pub const SPRING: Spring = Spring::new(0.34, 0.22);
/// How a pill travels to the chosen segment.
pub const TRAVEL: Spring = Spring::new(0.38, 0.18);
const TRAIL: Spring = Spring::new(0.5, 0.0);

fn flat() -> u32 {
    mk(mat::NONE)
}

pub fn tone_color(p: &Pal, tone: Tone) -> Color {
    match tone {
        Tone::Info => p.lagoon,
        Tone::Success => p.success,
        Tone::Warning => p.caution,
        Tone::Error => p.critical,
    }
}

// ---------------------------------------------------------------- text

/// A small wrapped line in `color`.
pub fn note(key: &str, s: impl Into<String>, color: Color) -> El {
    text(s.into())
        .key(key)
        .font(ty::SMALL)
        .color(color)
        .wrap()
        .w_full()
}

/// A path on one line: its middle gives way when it is too long, and the
/// whole of it is in the tooltip.
pub fn path_line(key: &str, s: impl Into<String>) -> El {
    let s = s.into();
    text(s.clone())
        .key(key)
        .font(ty::SMALL)
        .color(pal().text_tertiary)
        .truncate_middle()
        .w_full()
        .help_when_truncated(s)
}

// ---------------------------------------------------------------- cards

/// A section: its name, then a lit card of rows with hairlines between
/// them.
pub fn section(l: &Look, key: &str, title: &str, trailing: Option<El>, rows: Vec<El>) -> El {
    let mut head = row()
        .key("head")
        .w_full()
        .min_h(20.0)
        .px(2.0)
        .center_y()
        .justify_between()
        .child(
            text(title)
                .key("title")
                .font(ty::SECTION)
                .color(l.p.text_secondary),
        );
    if let Some(t) = trailing {
        head = head.child(t);
    }
    col()
        .key(key)
        .w_full()
        .gap(8.0)
        .child(head)
        .child(card(l, &format!("{key}-card"), rows))
}

/// A lit card of rows with hairlines between them.
pub fn card(l: &Look, key: &str, rows: Vec<El>) -> El {
    let mut inner = col().key("rows").w_full().mark(flat());
    let n = rows.len();
    for (i, r) in rows.into_iter().enumerate() {
        inner = inner.child(r);
        if i + 1 < n {
            inner = inner.child(
                el().key(format!("sep{i}"))
                    .h(l.hair)
                    .w_full()
                    .fill(l.p.card_stroke),
            );
        }
    }
    col()
        .key(key)
        .w_full()
        .radius(R_CARD)
        .fill(l.p.card)
        .gradient(l.p.card_edge.alpha(0.12), l.p.card.alpha(0.0))
        .border(1.0, l.p.card_stroke)
        .px(16.0)
        .py(4.0)
        .mark(mk(mat::CARD))
        .child(inner)
}

/// A card of anything (a panel, the log).
pub fn slab(l: &Look, key: &str, body: El) -> El {
    col()
        .key(key)
        .w_full()
        .radius(R_CARD)
        .fill(l.p.card)
        .gradient(l.p.card_edge.alpha(0.12), l.p.card.alpha(0.0))
        .border(1.0, l.p.card_stroke)
        .mark(mk(mat::CARD))
        .child(body.mark(flat()))
}

/// One settings row: title and description on the left, the control on
/// the right.
pub fn setting(key: &str, title: &str, desc: &str, control: El) -> El {
    let p = pal();
    let mut copy = col().key("copy").grow(1.0).shrink().gap(2.0).child(
        text(title)
            .key("title")
            .font(ty::TITLE)
            .color(p.text)
            .wrap(),
    );
    if !desc.is_empty() {
        copy = copy.child(
            text(desc)
                .key("desc")
                .font(ty::SMALL)
                .color(p.text_tertiary)
                .wrap(),
        );
    }
    row()
        .key(key)
        .w_full()
        .min_h(46.0)
        .py(9.0)
        .gap(18.0)
        .center_y()
        .child(copy)
        .child(control)
}

/// A row of anything, padded as a settings row is.
pub fn block(key: &str, body: El) -> El {
    col().key(key).w_full().py(11.0).gap(8.0).child(body)
}

// ---------------------------------------------------------------- switch

/// A switch: the track takes the accent when it is on, and the knob
/// springs across.
pub fn toggle(
    key: &str,
    name: &str,
    on: bool,
    enabled: bool,
    flip: impl Fn(&mut App) + 'static,
) -> El {
    let p = pal();
    let (w, h, kd) = (40.0, 22.0, 16.0);
    let mut t = el()
        .key(key)
        .role("switch")
        .label(name)
        .checked(on)
        .size(w, h)
        .radius(h / 2.0)
        .fill(if on { p.accent } else { p.input })
        .border(1.0, if on { accent_rim() } else { p.control_stroke })
        .motion(SPRING)
        .mark(mk(if on { mat::EMISSIVE } else { mat::WELL }))
        .child(
            el().key("knob")
                .size(kd, kd)
                .absolute(if on { w - kd - 3.0 } else { 3.0 }, 3.0)
                .radius(kd / 2.0)
                .fill(if on {
                    theme::on_accent(hex::ACCENT)
                } else {
                    p.text_secondary
                })
                .shadow(1.0, 2.0, Color::BLACK.alpha(0.3))
                .mark(mk(mat::KNOB)),
        );
    if enabled {
        t = t
            .cursor(Cursor::Pointer)
            .focusable(true)
            .focus_ring(2.0, 2.0, p.lagoon)
            .press_scale(0.94)
            .on_press(flip);
    } else {
        t = t.opacity(0.45).disabled(true);
    }
    t
}

/// A row with a switch and its state in words.
pub fn toggle_row(
    key: &str,
    title: &str,
    desc: &str,
    on: bool,
    flip: impl Fn(&mut App) + 'static,
) -> El {
    let p = pal();
    setting(
        key,
        title,
        desc,
        row()
            .key("control")
            .gap(10.0)
            .center_y()
            .child(
                text(if on { "On" } else { "Off" })
                    .key("state")
                    .w(24.0)
                    .align(Align::End)
                    .font(ty::SMALL_STRONG)
                    .color(if on { p.text } else { p.text_tertiary }),
            )
            .child(toggle(&format!("{key}-switch"), title, on, true, flip)),
    )
}

// ---------------------------------------------------------------- slider

/// What a slider moves.
#[derive(Clone, Copy)]
pub struct Range {
    pub min: f64,
    pub max: f64,
    pub step: f64,
}

impl Range {
    pub fn frac(self, v: f64) -> f32 {
        if self.max <= self.min {
            return 0.0;
        }
        (((v - self.min) / (self.max - self.min)) as f32).clamp(0.0, 1.0)
    }

    /// The value at `frac` of the track, on a step.
    pub fn at(self, frac: f32) -> f64 {
        let v = self.min + (self.max - self.min) * frac.clamp(0.0, 1.0) as f64;
        self.snap(v)
    }

    pub fn snap(self, v: f64) -> f64 {
        let v = if self.step > 0.0 {
            self.min + ((v - self.min) / self.step).round() * self.step
        } else {
            v
        };
        v.clamp(self.min, self.max)
    }
}

/// A slider: a sunk track, its filled part, a knob, and the value in
/// figures. Arrow keys step it while it has focus.
#[allow(clippy::too_many_arguments)]
pub fn slider(
    key: &str,
    name: &str,
    range: Range,
    value: f64,
    shown: String,
    enabled: bool,
    get: fn(&App) -> f64,
    set: fn(&mut App, f64),
) -> El {
    let p = pal();
    let (w, h, kd, bar) = (190.0f32, 24.0f32, 18.0f32, 6.0f32);
    let travel = w - kd;
    let v = range.frac(value);
    let to_frac = move |x: f32| ((x - kd / 2.0) / travel).clamp(0.0, 1.0);
    let mut track = el()
        .key(format!("{key}-slider"))
        .role("slider")
        .label(name)
        .range_value(value, range.min, range.max)
        .size(w, h)
        .motion(SPRING)
        .child(
            el().key("track")
                .size(w, bar)
                .absolute(0.0, (h - bar) / 2.0)
                .radius(bar / 2.0)
                .fill(p.input)
                .border(1.0, p.card_stroke)
                .mark(mk(mat::WELL)),
        )
        .child(
            el().key("fill")
                .size(kd / 2.0 + v * travel, bar)
                .absolute(0.0, (h - bar) / 2.0)
                .radius(bar / 2.0)
                .fill(if enabled { p.accent } else { p.control_stroke })
                .mark(mk(if enabled { mat::EMISSIVE } else { mat::NONE })),
        )
        .child(
            el().key("knob")
                .size(kd, kd)
                .absolute(v * travel, (h - kd) / 2.0)
                .radius(kd / 2.0)
                .fill(Color::WHITE)
                .border(1.0, Color::srgb(0xd9d4cc))
                .shadow(1.0, 4.0, Color::BLACK.alpha(0.4))
                .mark(mk(mat::KNOB)),
        );
    if enabled {
        track = track
            .cursor(Cursor::Pointer)
            .focus_ring(2.0, 3.0, p.lagoon)
            .on_step(move |s: &mut App, n: i32, _tx: &mut Tx| {
                let step = if range.step > 0.0 {
                    range.step
                } else {
                    (range.max - range.min) / 100.0
                };
                set(s, range.snap(get(s) + n as f64 * step));
            })
            .on_drag(move |s: &mut App, d: &mut Drag, tx: &mut Tx| {
                let knob = kd / 2.0 + range.frac(get(s)) * travel;
                match d.phase {
                    Phase::Down => {
                        d.data = range.frac(get(s));
                        if (d.x - knob).abs() > kd / 2.0 + 3.0 {
                            set(s, range.at(to_frac(d.x)));
                        }
                    }
                    Phase::Move => {
                        let start = kd / 2.0 + d.data * travel;
                        let grab = if (d.start_x - start).abs() <= kd / 2.0 + 3.0 {
                            d.start_x - start
                        } else {
                            0.0
                        };
                        set(s, range.at(to_frac(d.x - grab)));
                        tx.instant();
                    }
                    Phase::Up => {
                        if d.cancelled() {
                            set(s, range.at(d.data));
                        }
                    }
                }
            });
    } else {
        track = track.opacity(0.5).disabled(true);
    }
    row()
        .key(key)
        .gap(12.0)
        .center_y()
        .child(
            text(shown)
                .key("value")
                .w(52.0)
                .align(Align::End)
                .font(ty::SMALL_STRONG)
                .font_features([(*b"tnum", 1)])
                .color(if enabled { p.text } else { p.text_tertiary }),
        )
        .child(track)
}

// ---------------------------------------------------------------- segments

/// A segmented choice: a sunk rail and a raised pill that springs to the
/// chosen segment.
pub fn segmented(
    key: &str,
    name: &str,
    width: f32,
    labels: &[String],
    chosen: Option<usize>,
    enabled: bool,
    pick: impl Fn(&mut App, usize) + Clone + 'static,
) -> El {
    let p = pal();
    let h = 32.0;
    let n = labels.len().max(1);
    let seg = (width - 4.0) / n as f32;
    let mut rail = el()
        .key(key)
        .role("radiogroup")
        .label(name)
        .size(width, h)
        .radius(R_CONTROL)
        .fill(p.input)
        .border(1.0, p.card_stroke)
        .mark(mk(mat::WELL));
    if let Some(i) = chosen {
        rail = rail.child(
            el().key("pill")
                .absolute(2.0 + i as f32 * seg, 2.0)
                .size(seg, h - 4.0)
                .radius(R_INNER)
                .fill(p.accent)
                .gradient(Color::WHITE.alpha(0.14), Color::WHITE.alpha(0.0))
                .border(1.0, p.accent_hi.alpha(0.75))
                .lead(TRAVEL, TRAIL)
                .mark(mk(mat::KNOB)),
        );
    }
    for (i, name) in labels.iter().enumerate() {
        let selected = chosen == Some(i);
        let mut cell = row()
            .key(format!("{key}-{i}"))
            .role("radio")
            .label(name.clone())
            .checked(selected)
            .absolute(2.0 + i as f32 * seg, 2.0)
            .size(seg, h - 4.0)
            .radius(R_INNER)
            .center()
            .mark(flat())
            .child(
                text(name.clone())
                    .key("label")
                    .font(ty::SMALL_STRONG)
                    .color(if selected {
                        theme::on_accent(hex::ACCENT)
                    } else {
                        p.text_secondary
                    }),
            );
        if enabled {
            let pick = pick.clone();
            cell = cell
                .cursor(Cursor::Pointer)
                .hover(if selected {
                    Color::TRANSPARENT
                } else {
                    Color::WHITE.alpha(0.05)
                })
                .focusable(true)
                .focus_ring(2.0, -1.0, p.lagoon)
                .on_press(move |s: &mut App| pick(s, i));
        }
        rail = rail.child(cell);
    }
    if !enabled {
        rail = rail.opacity(0.5).disabled(true);
    }
    rail
}

// ---------------------------------------------------------------- menus

/// A drop-down of `labels`; `pick` gets the chosen one's index. The list
/// goes into `layer`, which is drawn above the lighting.
#[allow(clippy::too_many_arguments)]
pub fn select(
    l: &Look,
    layer: &mut Vec<El>,
    s: &App,
    key: &'static str,
    name: &str,
    width: f32,
    labels: &[String],
    chosen: Option<usize>,
    enabled: bool,
    pick: impl Fn(&mut App, usize) + Clone + 'static,
) -> El {
    static CLOSED: std::sync::OnceLock<SelectState> = std::sync::OnceLock::new();
    let options: Vec<SelectOption> = labels
        .iter()
        .enumerate()
        .map(|(i, name)| SelectOption::new(i.to_string(), name.clone()))
        .collect();
    let current = chosen.map(|i| i.to_string());
    let state = s
        .selects
        .get(key)
        .unwrap_or_else(|| CLOSED.get_or_init(SelectState::default));
    Select::options(key, options)
        .label(name)
        .appearance(SelectAppearance::Field)
        .width(width)
        .current(current.as_deref())
        .disabled(!enabled)
        .open_state(state, move |s: &mut App| s.selects.entry(key).or_default())
        .on_choose(move |s: &mut App, id: &str, _tx: &mut Tx| {
            if let Ok(i) = id.parse::<usize>() {
                pick(s, i);
            }
        })
        .build(l.k, layer)
        .mark(mk(mat::CONTROL))
}

// ---------------------------------------------------------------- buttons

/// The accent's lighter rim.
fn accent_rim() -> Color {
    pal().accent_hi
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Btn {
    /// The usual one: a raised control.
    Neutral,
    /// What the screen is for: in the accent.
    Accent,
    /// It stops something: red words.
    Danger,
}

/// A button without its press: add `.on_press` (see [`act`]).
pub fn button(key: &str, name: &str, glyph: Option<&'static Icon>, kind: Btn) -> El {
    let p = pal();
    let (fill, border, ink, material) = match kind {
        Btn::Neutral => (p.control, p.control_stroke, p.text, mat::CONTROL),
        Btn::Accent => (
            p.accent,
            accent_rim(),
            theme::on_accent(hex::ACCENT),
            mat::EMISSIVE,
        ),
        Btn::Danger => (p.control, p.critical.alpha(0.55), p.critical, mat::CONTROL),
    };
    let mut b = row()
        .key(key)
        .role("button")
        .label(name)
        .h(BUTTON_H)
        .px(14.0)
        .gap(8.0)
        .center()
        .radius(R_CONTROL)
        .fill(fill)
        .border(1.0, border)
        .mark(mk(material));
    if kind != Btn::Accent {
        b = b.gradient(Color::WHITE.alpha(0.07), Color::WHITE.alpha(0.0));
    }
    if let Some(g) = glyph {
        b = b.child(icon(g, 15.0).key("icon").color(ink).mark(flat()));
    }
    b.child(
        text(name)
            .key("label")
            .font(ty::BUTTON)
            .color(ink)
            .mark(flat()),
    )
}

/// Makes `b` pressable when `enabled`, dim when not.
pub fn act(b: El, enabled: bool, f: impl Fn(&mut App, &mut Tx) + 'static) -> El {
    if enabled {
        b.cursor(Cursor::Pointer)
            .hover(Color::WHITE.alpha(0.08))
            .press(Color::BLACK.alpha(0.18))
            .press_scale(0.97)
            .focusable(true)
            .focus_ring(2.0, 2.0, pal().lagoon)
            .on_press(f)
    } else {
        b.opacity(0.42).disabled(true)
    }
}

/// A pill that is one of a few choices (the graphics presets).
pub fn pill(
    key: &str,
    name: &str,
    selected: bool,
    enabled: bool,
    press: impl Fn(&mut App) + 'static,
) -> El {
    let p = pal();
    let mut b = row()
        .key(key)
        .role("radio")
        .label(name)
        .checked(selected)
        .h(BUTTON_H)
        .px(16.0)
        .center()
        .radius(R_CONTROL)
        .motion(SPRING)
        .fill(if selected { p.accent } else { p.control })
        .border(
            1.0,
            if selected {
                accent_rim()
            } else {
                p.control_stroke
            },
        )
        .mark(mk(if selected {
            mat::EMISSIVE
        } else {
            mat::CONTROL
        }))
        .child(
            text(name)
                .key("label")
                .font(ty::BUTTON)
                .color(if selected {
                    theme::on_accent(hex::ACCENT)
                } else {
                    p.text
                })
                .mark(flat()),
        );
    if enabled {
        b = b
            .cursor(Cursor::Pointer)
            .hover(Color::WHITE.alpha(0.08))
            .press_scale(0.96)
            .focusable(true)
            .focus_ring(2.0, 2.0, p.lagoon)
            .on_press(press);
    } else if !selected {
        b = b.opacity(0.42).disabled(true);
    }
    b
}

// ---------------------------------------------------------------- badges

/// A state in a sign and a few words: a tick, a warning, an error, or
/// (no tone) something that is merely so. The sign carries the colour; the
/// words take it only when something is wrong.
pub fn badge(key: &str, s: impl Into<String>, tone: Option<Tone>) -> El {
    let p = pal();
    let (sign, ink) = match tone {
        Some(Tone::Success) => (p.success, p.text_secondary),
        Some(Tone::Warning) => (p.caution, p.caution),
        Some(Tone::Error) => (p.critical, p.critical),
        Some(Tone::Info) => (p.lagoon, p.text_secondary),
        None => (p.text_tertiary, p.text_tertiary),
    };
    row()
        .key(key)
        .min_h(20.0)
        .gap(6.0)
        .center_y()
        .mark(flat())
        .child(
            icon(tone_icon(tone.unwrap_or(Tone::Info)), 14.0)
                .key("sign")
                .color(sign),
        )
        .child(
            text(s.into())
                .key("label")
                .font(ty::SMALL_STRONG)
                .color(ink),
        )
}

/// A found / missing sign.
pub fn check_badge(key: &str, what: &str, ok: bool) -> El {
    if ok {
        badge(key, what, Some(Tone::Success))
    } else {
        badge(key, format!("{what} missing"), Some(Tone::Error))
    }
}

/// The tone's sign.
pub fn tone_icon(tone: Tone) -> &'static Icon {
    match tone {
        Tone::Info => &icons::INFO,
        Tone::Success => &icons::CHECK,
        Tone::Warning => &icons::WARNING,
        Tone::Error => &icons::ERROR,
    }
}

/// A sunk panel for text the user reads or copies (the log, a file).
pub fn well(key: &str, body: El) -> El {
    let p = pal();
    col()
        .key(key)
        .w_full()
        .radius(R_CONTROL)
        .fill(p.input)
        .border(1.0, p.card_stroke)
        .mark(mk(mat::WELL))
        .child(body.mark(flat()))
}

// ---------------------------------------------------------------- choices of an enum

/// A drop-down over an enum's values.
#[allow(clippy::too_many_arguments)]
pub fn enum_select<T: Copy + PartialEq + 'static>(
    l: &Look,
    layer: &mut Vec<El>,
    s: &App,
    key: &'static str,
    name: &str,
    width: f32,
    all: &'static [T],
    words: impl Fn(T) -> String,
    current: T,
    enabled: bool,
    set: fn(&mut App, T),
) -> El {
    let labels: Vec<String> = all.iter().map(|v| words(*v)).collect();
    let chosen = all.iter().position(|v| *v == current);
    select(
        l,
        layer,
        s,
        key,
        name,
        width,
        &labels,
        chosen,
        enabled,
        move |s: &mut App, i: usize| {
            if let Some(v) = all.get(i) {
                set(s, *v);
            }
        },
    )
}

/// A segmented choice over an enum's values.
#[allow(clippy::too_many_arguments)]
pub fn enum_segments<T: Copy + PartialEq + 'static>(
    key: &str,
    name: &str,
    width: f32,
    all: &'static [T],
    words: impl Fn(T) -> String,
    current: T,
    enabled: bool,
    set: fn(&mut App, T),
) -> El {
    let labels: Vec<String> = all.iter().map(|v| words(*v)).collect();
    let chosen = all.iter().position(|v| *v == current);
    segmented(
        key,
        name,
        width,
        &labels,
        chosen,
        enabled,
        move |s: &mut App, i: usize| {
            if let Some(v) = all.get(i) {
                set(s, *v);
            }
        },
    )
}
