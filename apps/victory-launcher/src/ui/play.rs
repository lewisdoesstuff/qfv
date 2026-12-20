//! The Play tab: the hero deck (what state the game is in, the checks, the
//! shader job's beam and figures), the shader warming choices, and the
//! job's output.

use std::f32::consts::FRAC_PI_2;

use rune::{Color, Cursor, El, ScrollSpec, Spring, col, el, icon, row, spacer, text};

use crate::app::{self, App, LOG_SHOWN, PathField, Tone, clock};
use crate::bar;
use crate::cache_check;
use crate::config::{self, Preset, ShaderMode};
use crate::progress::{self, eta, group};
use crate::theme::{mat, mk, ty};

use super::icons;
use super::widgets::{
    self, Btn, Look, act, badge, button, check_badge, enum_select, note, section, setting, slab,
    toggle_row, well,
};

/// The beam's height.
const BEAM_H: f32 = 10.0;

pub fn page(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let mut page = col().child(hero(s, l, width)).child(shaders(s, l, layer));
    if let Some(out) = output(s, l) {
        page = page.child(out);
    }
    page
}

// ---------------------------------------------------------------- hero

/// What state things are in, in a few words.
fn headline(s: &App) -> String {
    if s.game.is_some() {
        return "Game running".into();
    }
    if let Some(w) = &s.warm {
        if w.stopping.is_some() {
            return "Saving shader progress".into();
        }
        if w.state.core_ready() {
            return "Core shaders are ready. You can play now.".into();
        }
        return match w.mode {
            ShaderMode::Translate => "Translating shaders".into(),
            _ => "Warming shaders".into(),
        };
    }
    if s.facts.victory_exe.is_none() {
        return "victory.exe not found".into();
    }
    if !s.facts.game.exe {
        return "Choose your game folder".into();
    }
    if s.prepare_first() {
        return "Ready. Shaders warm up before launch.".into();
    }
    "Ready to launch".into()
}

fn hero(s: &App, l: &Look, width: f32) -> El {
    let p = l.p;
    // The checks, each a sign and its words.
    let mut checks = row()
        .key("hero-lamps")
        .w_full()
        .gap(18.0)
        .center_y()
        .flex_wrap();
    checks = checks
        .child(check_badge("lamp-exe", config::GAME_EXE, s.facts.game.exe))
        .child(check_badge("lamp-rpf", "shaders.rpf", s.facts.game.rpf));
    if let Some((ok, what)) = s.bar.as_ref().and_then(bar::Verdict::badge) {
        let mut b = badge(
            "lamp-bar",
            what,
            Some(if ok { Tone::Success } else { Tone::Warning }),
        );
        if let Some(w) = s.bar.as_ref().and_then(bar::Verdict::warning) {
            b = b.help(w);
        }
        checks = checks.child(b);
    }
    match &s.cache {
        Some(st @ cache_check::Status::Fresh) => {
            checks = checks.child(badge("lamp-cache", st.line(), Some(Tone::Success)));
        }
        Some(st) if st.stale() => {
            checks = checks.child(
                badge(
                    "lamp-cache",
                    "Shader cache: needs warming",
                    Some(Tone::Warning),
                )
                .help(st.line()),
            );
        }
        Some(st) => {
            checks = checks
                .child(badge("lamp-cache", "Shader cache: not checked", None).help(st.line()));
        }
        None if s.cache_checking => {
            checks = checks.child(badge("lamp-cache", "Shader cache: checking...", None));
        }
        None => {}
    }
    if s.s.dlss {
        checks = checks.child(if s.facts.sdk.is_some() {
            badge("lamp-dlss", "DLSS ready", Some(Tone::Success))
        } else {
            badge("lamp-dlss", "DLSS SDK not installed", Some(Tone::Warning))
        });
    }

    let mut deck = col()
        .key("hero-body")
        .w_full()
        .padding(22.0)
        .gap(16.0)
        .child(
            text(headline(s))
                .key("hero-headline")
                .font(ty::HEADLINE)
                .color(p.text)
                .wrap(),
        )
        .child(checks);
    if let Some(job) = s.job_state() {
        deck = deck.child(beam(s, job)).child(figures(s, job, width));
    }
    if let Some(buttons) = job_buttons(s) {
        deck = deck.child(buttons);
    }
    slab(l, "hero", deck)
}

/// The progress beam: a sunk rail, the horizon filling it, and the mark
/// where the core ends (from there the game can start).
fn beam(s: &App, job: &progress::Job) -> El {
    let p = crate::theme::pal();
    let frac = job.fraction().clamp(0.0, 1.0);
    let ready = s.warm.is_some() && job.core_ready();
    let done = s.warm.is_none() && frac >= 1.0;
    // Nothing counted yet: a short stub, so the beam reads as alive.
    let waiting = s.warm.is_some() && !job.started();
    let mut fill = el()
        .key("beam-fill")
        .absolute(0.0, 0.0)
        .w_frac(if waiting { 0.04 } else { frac.max(0.012) })
        .h(BEAM_H)
        .radius(BEAM_H / 2.0)
        .fill(if done { p.success } else { p.coral })
        .motion(Spring::new(0.6, 0.0))
        .mark(mk(mat::EMISSIVE));
    if !done {
        fill = fill.linear_gradient(FRAC_PI_2, crate::theme::horizon());
    }
    let mut rail = el()
        .key("beam")
        .role("progressbar")
        .label("Shader progress")
        .range_value(frac as f64, 0.0, 1.0)
        .w_full()
        .h(BEAM_H)
        .radius(BEAM_H / 2.0)
        .fill(p.input)
        .border(1.0, p.card_stroke)
        .mark(mk(mat::WELL))
        .child(fill);
    if let Some(mark) = job.core_mark() {
        let passed = ready || frac >= mark;
        rail = rail.child(
            el().key("core-mark")
                .absolute_frac(mark, -0.4)
                .size(2.0, BEAM_H * 1.8)
                .radius(1.0)
                .fill(if passed { p.success } else { p.text })
                .mark(mk(mat::NONE))
                .help("Core threshold: you can launch once progress passes this mark."),
        );
    }
    col()
        .key("beam-wrap")
        .w_full()
        .gap(9.0)
        .pt(4.0)
        .child(rail)
        .child(
            row()
                .key("beam-line")
                .w_full()
                .gap(10.0)
                .items_start()
                .child(
                    text(job.status())
                        .key("job-status")
                        .grow(1.0)
                        .shrink()
                        .font(ty::SMALL)
                        .color(p.text_secondary)
                        .wrap(),
                )
                .child(
                    text(format!("{:.0}%", frac * 100.0))
                        .key("job-percent")
                        .font(ty::SMALL_STRONG)
                        .font_features([(*b"tnum", 1)])
                        .color(p.text),
                ),
        )
}

/// The job's numbers as the lines last gave them.
fn stats(s: &App, job: &progress::Job) -> Vec<(&'static str, String, bool)> {
    let dash = || "—".to_owned();
    let pair = |a: usize, b: usize| format!("{} / {}", group(a), group(b));
    let elapsed = s
        .warm
        .as_ref()
        .map(|w| clock(w.started.elapsed().as_secs()));
    let mut out = Vec::new();
    match job {
        progress::Job::Warm(w) => {
            let core_ready =
                job.core_ready() || w.made.is_some_and(|m| m.core > 0 && m.core_made >= m.core);
            out.push((
                "Core",
                w.made
                    .filter(|m| m.core > 0)
                    .map_or_else(dash, |m| pair(m.core_made, m.core)),
                core_ready,
            ));
            out.push((
                "Pipelines",
                match (w.made, w.last) {
                    (Some(m), _) => pair(m.made, m.total),
                    (None, Some(t)) => pair(t.done, t.total),
                    (None, None) => w.listed.map_or_else(dash, group),
                },
                false,
            ));
            out.push((
                "Speed",
                w.last
                    .filter(|t| t.rate > 0.0)
                    .map_or_else(dash, |t| format!("{:.1} /s", t.rate)),
                false,
            ));
            let left = match (w.made, w.last) {
                _ if w.summary.is_some() => Some("done".to_owned()),
                (Some(m), Some(t)) if t.elapsed_s > 0.0 && m.made > 0 => {
                    Some(eta(
                        m.total.saturating_sub(m.made) as f64 * t.elapsed_s / m.made as f64
                    ))
                }
                (None, Some(t)) => Some(eta(t.eta_s)),
                _ => None,
            };
            out.push(("Time left", left.unwrap_or_else(dash), false));
        }
        progress::Job::Translate(t) => {
            out.push((
                "Shaders",
                match (t.last, t.found) {
                    (Some(k), _) => pair(k.done, k.total),
                    (None, Some(n)) => group(n),
                    _ => dash(),
                },
                t.core_ready,
            ));
            out.push((
                "New / cached",
                t.last
                    .map_or_else(dash, |k| format!("{} / {}", group(k.new), group(k.cached))),
                false,
            ));
            out.push((
                "Speed",
                t.last
                    .filter(|k| k.rate > 0.0)
                    .map_or_else(dash, |k| format!("{:.0} /s", k.rate)),
                false,
            ));
            out.push((
                "Time left",
                if t.summary.is_some() {
                    "done".to_owned()
                } else {
                    t.last.map_or_else(dash, |k| eta(k.eta_s))
                },
                false,
            ));
        }
    }
    if let Some(e) = elapsed {
        out.push(("Elapsed", e, false));
    }
    out
}

fn figures(s: &App, job: &progress::Job, width: f32) -> El {
    let p = crate::theme::pal();
    let mut line = row().key("figures").w_full().gap(12.0).flex_wrap();
    let all = stats(s, job);
    // The fifth figure goes first when the window is narrow.
    let shown = if width < 940.0 { 4 } else { all.len() };
    for (i, (name, value, reached)) in all.into_iter().take(shown).enumerate() {
        let mut label = row().key("name").gap(5.0).center_y().child(
            text(name)
                .key("words")
                .font(ty::SMALL)
                .color(p.text_tertiary),
        );
        if reached {
            label = label.child(icon(&icons::CHECK, 13.0).key("reached").color(p.success));
        }
        line = line.child(
            col()
                .key(format!("figure-{i}"))
                .grow(1.0)
                .min_w(124.0)
                .gap(1.0)
                .child(label)
                .child(text(value).key("value").font(ty::FIGURE).color(p.text)),
        );
    }
    line
}

/// The job's buttons: start it, or stop it. (Stopping to play is the
/// Launch button's, in the dock.) None when there is nothing to press.
fn job_buttons(s: &App) -> Option<El> {
    let p = crate::theme::pal();
    let warming = s.warm.is_some();
    let mut line = row()
        .key("job-buttons")
        .w_full()
        .gap(10.0)
        .center_y()
        .flex_wrap();
    if warming {
        if s.stopping() {
            line = line
                .child(act(
                    button("job-stopping", "Stopping...", None, Btn::Neutral).min_w(120.0),
                    false,
                    |_: &mut App, _| {},
                ))
                .child(
                    act(
                        button("job-force", "Force stop", Some(&icons::STOP), Btn::Danger),
                        true,
                        |s: &mut App, _| s.cancel_warm(),
                    )
                    .help("Stops immediately without saving the current batch."),
                );
        } else {
            line = line.child(
                act(
                    button("job-cancel", "Cancel", Some(&icons::CLOSE), Btn::Neutral).min_w(120.0),
                    true,
                    |s: &mut App, _| s.request_stop(false),
                )
                .help("Stops and saves completed progress."),
            );
        }
        return Some(line);
    }
    if s.game.is_some() {
        return Some(
            line.child(
                text("Stop the game to warm shaders.")
                    .key("job-note")
                    .font(ty::SMALL)
                    .color(p.text_tertiary),
            ),
        );
    }
    if !s.facts.game.exe {
        // Nothing can start without the game: the one thing to do.
        return Some(line.child(act(
            button(
                "choose-game",
                "Choose game folder",
                Some(&icons::FOLDER),
                Btn::Accent,
            ),
            true,
            |s: &mut App, _| s.pick(PathField::Game),
        )));
    }
    let words = match s.s.shader_mode {
        ShaderMode::Warm => "Warm Shaders",
        ShaderMode::Full => "Precompile Everything",
        ShaderMode::Translate => "Pre-translate shaders.rpf",
    };
    // Only Warm needs a readable list: Full warms what it has.
    let enabled = s.s.shader_mode != ShaderMode::Warm
        || s.facts.list_info.as_ref().is_some_and(|c| c.is_ok());
    line = line.child(
        act(
            button("job-start", words, Some(&icons::BOLT), Btn::Neutral).min_w(180.0),
            enabled,
            |s: &mut App, _| s.start_shader_job(),
        )
        .help("Safe to cancel anytime; progress is saved."),
    );
    if s.cache.as_ref().is_some_and(cache_check::Status::stale) {
        line = line.child(
            act(
                button(
                    "job-prepare",
                    "Warm Shaders Now",
                    Some(&icons::BOLT),
                    Btn::Neutral,
                ),
                true,
                |s: &mut App, _| s.start_prepare(false),
            )
            .help("Compiles compute shaders, the preset list, and previously seen pipelines."),
        );
    }
    Some(line)
}

// ---------------------------------------------------------------- shaders

fn shaders(s: &App, l: &Look, layer: &mut Vec<El>) -> El {
    let p = l.p;
    let warming = s.warm.is_some();
    let mode = s.s.shader_mode;
    let mut rows = Vec::new();
    rows.push(setting(
        "shader-mode-row",
        "Mode",
        match mode {
            ShaderMode::Warm => "Compiles pipelines from the selected list.",
            ShaderMode::Full => app::FULL_HELP,
            ShaderMode::Translate => app::TRANSLATE_HELP,
        },
        enum_select(
            l,
            layer,
            s,
            "shader-mode",
            "Mode",
            320.0,
            &ShaderMode::ALL,
            |m| m.label().to_owned(),
            mode,
            !warming,
            |s, m| s.s.shader_mode = m,
        ),
    ));
    let mut list_control = row().key("list-control").gap(8.0).center_y();
    if s.s.preset == Preset::Custom {
        list_control = list_control.child(act(
            button(
                "list-choose",
                "Choose...",
                Some(&icons::FOLDER),
                Btn::Neutral,
            ),
            true,
            |s: &mut App, _| s.pick(PathField::List),
        ));
    }
    list_control = list_control.child(enum_select(
        l,
        layer,
        s,
        "shader-list",
        "Shader list",
        320.0,
        &Preset::ALL,
        |x| x.label().to_owned(),
        s.s.preset,
        !warming,
        |s, x| s.s.preset = x,
    ));
    rows.push(setting(
        "shader-list-row",
        "Shader list",
        match mode {
            ShaderMode::Warm => "",
            ShaderMode::Full => "Compiled first",
            ShaderMode::Translate => "Translated first",
        },
        list_control,
    ));

    // What the list is, and what the cache holds.
    let (what, tone) = match (&s.facts.list, &s.facts.list_info) {
        (None, _) => ("No list chosen".to_owned(), p.text_tertiary),
        (Some(path), Some(Err(e))) => (
            format!("{}: {e}", path.display()),
            if s.s.preset == Preset::Recorded || mode == ShaderMode::Translate {
                p.text_tertiary
            } else {
                p.critical
            },
        ),
        (Some(_), Some(Ok(i))) => (
            format!(
                "{} pipelines ({} core)",
                group(i.records),
                group(i.core_records()),
            ),
            p.text_secondary,
        ),
        (Some(_), None) => (String::new(), p.text_secondary),
    };
    let mut info = col().key("list-info").w_full().gap(3.0);
    if !what.is_empty() {
        info = info.child(note("list-what", what, tone));
    }
    // The deck's sign says whether the cache is fresh; here, why it is not.
    let (line, tone) = match &s.cache {
        Some(cache_check::Status::Stale(why)) if !why.is_empty() => (why.join("; "), p.caution),
        Some(cache_check::Status::Unknown(why)) => (why.clone(), p.text_tertiary),
        _ => (String::new(), p.text_tertiary),
    };
    if !line.is_empty() {
        info = info.child(note("cache-line", line, tone));
    }
    if !s.facts.blob.is_empty() {
        info = info.child(note("blob-line", s.facts.blob.clone(), p.text_tertiary));
    }
    rows.push(widgets::block("list-info-row", info));
    rows.push(toggle_row(
        "auto-prepare",
        "Warm shaders before launch",
        "Automatically warms shaders when the exe, GPU driver, or settings change.",
        s.s.auto_prepare,
        |s| s.s.auto_prepare = !s.s.auto_prepare,
    ));
    section(l, "shaders", "Shader warming", None, rows)
}

// ---------------------------------------------------------------- output

fn output(s: &App, l: &Look) -> Option<El> {
    if s.log.is_empty() && s.warm.is_none() && s.game.is_none() {
        return None;
    }
    let p = l.p;
    let title = if s.log_title.is_empty() {
        "Output"
    } else {
        &s.log_title
    };
    let open = s.output_open;
    let skip = s.log.len().saturating_sub(LOG_SHOWN);
    let mut lines = String::new();
    for line in s.log.iter().skip(skip) {
        if !lines.is_empty() {
            lines.push('\n');
        }
        lines.push_str(line);
    }
    if lines.is_empty() {
        lines.push_str("Waiting for output...");
    }
    let head = row()
        .key("output-head")
        .role("button")
        .label(title)
        .w_full()
        .h(44.0)
        .px(18.0)
        .gap(10.0)
        .center_y()
        .radius(widgets::R_CARD)
        .cursor(Cursor::Pointer)
        .hover(Color::WHITE.alpha(0.04))
        .focusable(true)
        .focus_ring(2.0, -2.0, p.lagoon)
        .on_press(|s: &mut App| s.output_open = !s.output_open)
        .child(text(title).key("title").font(ty::TITLE).color(p.text))
        .child(spacer())
        .child(
            text(if open { "Hide" } else { "Show" })
                .key("fold")
                .font(ty::SMALL_STRONG)
                .color(p.text_secondary),
        );
    let log = col()
        .key("output-fold")
        .w_full()
        .animated_height_auto(open, Spring::new(0.36, 0.0))
        .child(
            col()
                .key("output-pad")
                .w_full()
                .px(14.0)
                .pb(14.0)
                .child(well(
                    "output-well",
                    col()
                        .key("output-scroll")
                        .w_full()
                        .h(236.0)
                        .padding(12.0)
                        .scroll(ScrollSpec::stick_bottom())
                        .child(
                            text(lines)
                                .key("output-text")
                                .w_full()
                                .font(ty::MONO)
                                .color(p.text_secondary)
                                .wrap()
                                .selectable(true),
                        ),
                )),
        );
    Some(slab(
        l,
        "output",
        col().key("output-body").w_full().child(head).child(log),
    ))
}
