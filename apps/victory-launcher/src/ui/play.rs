//! The Play tab (Graphite): headline & hairline readiness checklist directly
//! on the matte workspace, live shader warming progress when active, a
//! single grounded Shader warming card with manual action, and collapsible
//! output log.

use std::f32::consts::FRAC_PI_2;

use rune::{Align, Color, Cursor, El, ScrollSpec, Spring, col, el, icon, row, spacer, text};

use crate::app::{self, App, LOG_SHOWN, PathField, Tone, clock};
use crate::cache_check;
use crate::config::{self, Preset, ShaderMode};
use crate::preset;
use crate::progress::{self, eta, group};
use crate::theme::{mat, mk, ty};

use super::icons;
use super::widgets::{
    self, Btn, Look, act, button, enum_select, note, setting, slab, toggle, tone_icon, well,
};

/// The beam's height.
const BEAM_H: f32 = 8.0;

pub fn page(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let mut page = col()
        .gap(14.0)
        .child(hero(s, l, width))
        .child(shaders(s, l, layer, width));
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
            return "Core shaders ready".into();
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
    "Ready to launch".into()
}

fn check_row(
    key: &str,
    label: impl Into<String>,
    status: impl Into<String>,
    tone: Option<Tone>,
    help: Option<String>,
) -> El {
    let p = crate::theme::pal();
    let (sign_c, val_c) = match tone {
        Some(Tone::Success) => (p.success, p.text_secondary),
        Some(Tone::Warning) => (p.caution, p.caution),
        Some(Tone::Error) => (p.critical, p.critical),
        Some(Tone::Info) => (p.accent, p.text_secondary),
        None => (p.text_tertiary, p.text_tertiary),
    };
    let mut r = row()
        .key(key)
        .w_full()
        .min_h(32.0)
        .py(5.0)
        .gap(10.0)
        .center_y()
        .mark(mk(mat::NONE))
        .child(
            icon(tone_icon(tone.unwrap_or(Tone::Info)), 14.0)
                .key("sign")
                .color(sign_c),
        )
        .child(
            text(label.into())
                .key("label")
                .grow(1.0)
                .shrink()
                .font(ty::TITLE)
                .color(p.text),
        )
        .child(
            text(status.into())
                .key("status")
                .font(ty::SMALL_STRONG)
                .align(Align::End)
                .color(val_c),
        );
    if let Some(h) = help {
        r = r.help(h);
    }
    r
}

fn hero(s: &App, l: &Look, width: f32) -> El {
    let p = l.p;
    let mut head = row()
        .key("hero-head")
        .w_full()
        .gap(12.0)
        .center_y()
        .justify_between()
        .child(
            text(headline(s))
                .key("hero-headline")
                .font(ty::HEADLINE)
                .color(p.text)
                .wrap()
                .shrink(),
        );
    if let Some(btns) = hero_head_buttons(s) {
        head = head.child(btns);
    }

    let mut deck = col().key("hero").w_full().gap(14.0).child(head);

    if let Some(job) = s.job_state() {
        deck = deck.child(
            col()
                .key("job-progress")
                .w_full()
                .gap(12.0)
                .child(beam(s, job))
                .child(figures(s, job, width)),
        );
    }

    // Hairline-separated readiness checklist directly on the Graphite surface.
    let mut rows: Vec<El> = Vec::new();
    rows.push(check_row(
        "lamp-exe",
        config::GAME_EXE,
        if s.facts.game.exe { "Found" } else { "Missing" },
        Some(if s.facts.game.exe {
            Tone::Success
        } else {
            Tone::Error
        }),
        None,
    ));
    rows.push(check_row(
        "lamp-rpf",
        "shaders.rpf",
        if s.facts.game.rpf { "Found" } else { "Missing" },
        Some(if s.facts.game.rpf {
            Tone::Success
        } else {
            Tone::Error
        }),
        None,
    ));
    match s.bar.as_ref() {
        Some(verdict) => {
            if let Some((ok, what)) = verdict.badge() {
                let stripped = what.strip_prefix("Resizable BAR ").unwrap_or(&what);
                let mut chars = stripped.chars();
                let short = match chars.next() {
                    Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
                    None => String::new(),
                };
                rows.push(check_row(
                    "lamp-bar",
                    "Resizable BAR",
                    short,
                    Some(if ok { Tone::Success } else { Tone::Warning }),
                    verdict.warning(),
                ));
            } else {
                rows.push(check_row(
                    "lamp-bar",
                    "Resizable BAR",
                    "Unknown",
                    None,
                    None,
                ));
            }
        }
        None => {
            rows.push(check_row(
                "lamp-bar",
                "Resizable BAR",
                if s.fixture {
                    "Not checked"
                } else {
                    "Checking..."
                },
                None,
                None,
            ));
        }
    }
    {
        use crate::lock_pages::State;
        let overridden = s.large_pages_overridden();
        let (label, tone, detail) = match s.lock_pages {
            State::Held if overridden => (
                "Off",
                None,
                Some(
                    "Turned off by VICTORY_TITLE_LARGE_PAGES=0 under Extra environment.".to_owned(),
                ),
            ),
            State::Held => ("On", Some(Tone::Success), None),
            State::Missing => (
                "Off",
                Some(Tone::Warning),
                s.lock_pages.warning(false).map(str::to_owned),
            ),
            State::Asking => (
                "Waiting...",
                Some(Tone::Warning),
                Some("Approve the Windows administrator prompt.".to_owned()),
            ),
            State::SignOut => (
                "Sign-out needed",
                Some(Tone::Warning),
                s.lock_pages.warning(false).map(str::to_owned),
            ),
            State::Unknown => ("Unknown", None, None),
        };
        rows.push(check_row(
            "lamp-large-pages",
            "2 MiB large pages",
            label,
            tone,
            detail,
        ));
    }
    match &s.cache {
        Some(cache_check::Status::Fresh) => {
            rows.push(check_row(
                "lamp-cache",
                "Shader cache",
                "Up to date",
                Some(Tone::Success),
                None,
            ));
        }
        Some(st) if st.stale() => {
            rows.push(check_row(
                "lamp-cache",
                "Shader cache",
                "Needs warming",
                Some(Tone::Warning),
                Some(st.line()),
            ));
        }
        Some(st) => {
            rows.push(check_row(
                "lamp-cache",
                "Shader cache",
                "Not checked",
                None,
                Some(st.line()),
            ));
        }
        None => {
            let pending = s.cache_checking || (!s.fixture && s.facts.game.exe);
            rows.push(check_row(
                "lamp-cache",
                "Shader cache",
                if pending {
                    "Checking..."
                } else {
                    "Not checked"
                },
                None,
                None,
            ));
        }
    }
    if s.s.dlss {
        rows.push(check_row(
            "lamp-dlss",
            "NVIDIA DLSS SDK",
            if s.facts.sdk.is_some() {
                "Ready"
            } else {
                "Not installed"
            },
            Some(if s.facts.sdk.is_some() {
                Tone::Success
            } else {
                Tone::Warning
            }),
            None,
        ));
    }

    let mut checks = col().key("hero-lamps").w_full().mark(mk(mat::NONE));
    let n = rows.len();
    for (i, r) in rows.into_iter().enumerate() {
        checks = checks.child(r);
        if i + 1 < n {
            checks = checks.child(
                el().key(format!("csep{i}"))
                    .h(l.hair)
                    .w_full()
                    .fill(p.card_stroke.alpha(0.75)),
            );
        }
    }
    deck = deck.child(checks);

    if !s.facts.game.exe && s.warm.is_none() && s.game.is_none() {
        deck = deck.child(row().key("setup-action").w_full().child(act(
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

    deck
}

/// Active job controls shown beside the headline (Cancel / Force stop).
fn hero_head_buttons(s: &App) -> Option<El> {
    s.warm.as_ref()?;
    let mut line = row().key("job-buttons").gap(8.0).center_y();
    if s.stopping() {
        line = line
            .child(act(
                button("job-stopping", "Stopping...", None, Btn::Neutral).min_w(104.0),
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
                button("job-cancel", "Cancel", Some(&icons::CLOSE), Btn::Neutral).min_w(96.0),
                true,
                |s: &mut App, _| s.request_stop(false),
            )
            .help("Saves completed shaders before stopping."),
        );
    }
    Some(line)
}

/// The progress beam: a sunk rail, cobalt-to-emerald fill, and the core
/// threshold tick where launch unlocks.
fn beam(s: &App, job: &progress::Job) -> El {
    let p = crate::theme::pal();
    let frac = job.fraction().clamp(0.0, 1.0);
    let ready = s.warm.is_some() && job.core_ready();
    let done = s.warm.is_none() && frac >= 1.0;
    let waiting = s.warm.is_some() && !job.started();
    let mut fill = el()
        .key("beam-fill")
        .absolute(0.0, 0.0)
        .w_frac(if waiting { 0.04 } else { frac.max(0.012) })
        .h(BEAM_H)
        .radius(BEAM_H / 2.0)
        .fill(if done { p.success } else { p.accent })
        .motion(Spring::new(0.6, 0.0))
        .mark(mk(mat::EMISSIVE));
    if !done {
        fill = fill.linear_gradient(FRAC_PI_2, crate::theme::beam_gradient());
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
                .fill(if passed { p.success } else { p.caution })
                .mark(mk(mat::NONE))
                .help("Core threshold: you can launch once progress passes this mark."),
        );
    }
    col()
        .key("beam-wrap")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .key("beam-line")
                .w_full()
                .gap(10.0)
                .center_y()
                .child(
                    text(format!("{:.0}%", frac * 100.0))
                        .key("job-percent")
                        .font(ty::FIGURE)
                        .color(if done || ready { p.success } else { p.accent }),
                )
                .child(
                    text(job.status())
                        .key("job-status")
                        .grow(1.0)
                        .shrink()
                        .font(ty::SMALL)
                        .color(p.text_secondary)
                        .wrap(),
                ),
        )
        .child(rail)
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
                    // Pass 1's `vk warm` counts queued records, not completed ones;
                    // show 0 / total until `vk made` reports real completions.
                    (None, Some(t)) if w.pass <= 1 => pair(0, t.total),
                    (None, Some(t)) => pair(t.done, t.total),
                    (None, None) => w.listed.map_or_else(dash, group),
                },
                false,
            ));
            let (rate, eta_s) = w.rate_and_eta();
            out.push((
                "Speed",
                rate.filter(|&r| r > 0.0)
                    .map_or_else(dash, |r| format!("{r:.1} /s")),
                false,
            ));
            let left = if w.summary.is_some() {
                Some("done".to_owned())
            } else {
                eta_s.map(eta)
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
    let shown = if width < 620.0 { 4 } else { all.len() };
    for (i, (name, value, reached)) in all.into_iter().take(shown).enumerate() {
        let mut label = row().key("name").gap(5.0).center_y().child(
            text(name)
                .key("words")
                .font(ty::SMALL)
                .color(p.text_tertiary),
        );
        if reached {
            label = label.child(icon(&icons::CHECK, 12.0).key("reached").color(p.success));
        }
        line = line.child(
            col()
                .key(format!("figure-{i}"))
                .grow(1.0)
                .min_w(104.0)
                .gap(2.0)
                .child(label)
                .child(
                    text(value)
                        .key("value")
                        .font(ty::SMALL_STRONG)
                        .font_features([(*b"tnum", 1)])
                        .color(if reached { p.success } else { p.text }),
                ),
        );
    }
    line
}

// ---------------------------------------------------------------- shaders

fn manual_warm_action(s: &App) -> Option<El> {
    let p = crate::theme::pal();
    if s.warm.is_some() || !s.facts.game.exe {
        return None;
    }
    if s.game.is_some() {
        return Some(
            text("Stop the game to warm shaders.")
                .key("job-note")
                .font(ty::SMALL)
                .color(p.text_tertiary),
        );
    }
    let words = match s.s.shader_mode {
        ShaderMode::Warm => "Warm Shaders",
        ShaderMode::Full => "Precompile Everything",
        ShaderMode::Translate => "Pre-translate shaders.rpf",
    };
    let enabled = s.s.shader_mode != ShaderMode::Warm
        || s.facts.list_info.as_ref().is_some_and(|c| c.is_ok());
    let mut line = row().key("warm-actions").gap(8.0).center_y();
    if s.cache.as_ref().is_some_and(cache_check::Status::stale) {
        let help = if s.facts.has_shipped_preset {
            "Compiles compute shaders, the preset list, and previously seen pipelines."
        } else {
            "Compiles all compute shaders and any previously recorded pipelines."
        };
        line = line.child(
            act(
                button("job-prepare", "Warm Now", Some(&icons::BOLT), Btn::Neutral),
                true,
                |s: &mut App, _| s.start_prepare(false),
            )
            .help(help),
        );
    }
    line = line.child(
        act(
            button("job-start", words, Some(&icons::BOLT), Btn::Neutral),
            enabled,
            |s: &mut App, _| s.start_shader_job(),
        )
        .help("Saves completed shaders if you cancel."),
    );
    Some(line)
}

fn shaders(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let p = l.p;
    let warming = s.warm.is_some();
    let mode = s.s.shader_mode;
    let field_w = if width >= 660.0 { 310.0 } else { 230.0 };

    let mut rows = Vec::new();
    rows.push(setting(
        "shader-mode-row",
        "Mode",
        match mode {
            ShaderMode::Warm => "",
            ShaderMode::Full => app::FULL_HELP,
            ShaderMode::Translate => app::TRANSLATE_HELP,
        },
        enum_select(
            l,
            layer,
            s,
            "shader-mode",
            "Mode",
            field_w,
            &ShaderMode::ALL,
            |m| m.label().to_owned(),
            mode,
            !warming,
            |s, m| s.s.shader_mode = m,
        ),
    ));

    let effective_preset = preset::effective_preset(s.s.preset, s.facts.has_shipped_preset);
    let presets = preset::available_presets(s.facts.has_shipped_preset);
    let mut list_control = row().key("list-control").gap(8.0).center_y();
    if effective_preset == Preset::Custom {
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
        field_w,
        presets,
        |x| x.label().to_owned(),
        effective_preset,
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

    // List pipeline counts and cache blob info.
    let list_missing = !s.facts.list_info.as_ref().is_some_and(Result::is_ok);
    let (what, tone) = match (&s.facts.list, &s.facts.list_info) {
        (None, _) => ("No list chosen".to_owned(), p.text_tertiary),
        (Some(_), Some(Err(_))) if effective_preset == Preset::Recorded => (
            "No recorded pipelines yet — launch the game once to record them.".to_owned(),
            p.text_tertiary,
        ),
        (Some(path), Some(Err(e))) => (
            format!("{}: {e}", path.display()),
            if mode == ShaderMode::Translate {
                p.text_tertiary
            } else {
                p.critical
            },
        ),
        (Some(_), Some(Ok(i))) => (
            format!(
                "{} pipelines · {} core",
                group(i.records),
                group(i.core_records()),
            ),
            p.text_secondary,
        ),
        (Some(_), None) => (String::new(), p.text_secondary),
    };
    let mut info = col().key("list-info").w_full().gap(4.0);
    if !what.is_empty() {
        info = info.child(note("list-what", what, tone));
    }
    if mode == ShaderMode::Full && !s.facts.has_pso_book && list_missing {
        info = info.child(note(
            "pso-book-note",
            "No saved graphics PSOs yet — warms compute shaders only. Boot to the main menu once, then run Precompile Everything again for graphics.",
            p.caution,
        ));
    }
    let (line, line_tone) = match &s.cache {
        Some(cache_check::Status::Stale(why)) if !why.is_empty() => (why.join("; "), p.caution),
        Some(cache_check::Status::Unknown(why)) => (why.clone(), p.text_tertiary),
        _ => (String::new(), p.text_tertiary),
    };
    if !line.is_empty() {
        info = info.child(note("cache-line", line, line_tone));
    }
    if !s.facts.blob.is_empty() {
        info = info.child(note("blob-line", s.facts.blob.clone(), p.text_tertiary));
    }
    rows.push(widgets::block("list-info-row", info));

    // Bottom footer row inside the Shader warming card: auto-prepare toggle
    // paired with the manual Warm Shaders button.
    let mut foot = row()
        .key("auto-prepare")
        .w_full()
        .py(11.0)
        .gap(14.0)
        .center_y()
        .child(toggle(
            "auto-prepare-switch",
            "Warm shaders before launch",
            s.s.auto_prepare,
            true,
            |s| s.s.auto_prepare = !s.s.auto_prepare,
        ))
        .child(
            col()
                .key("copy")
                .grow(1.0)
                .shrink()
                .gap(2.0)
                .child(
                    text("Warm shaders before launch")
                        .key("title")
                        .font(ty::TITLE)
                        .color(p.text),
                )
                .child(
                    text("Runs when the game exe, GPU driver, or settings change.")
                        .key("desc")
                        .font(ty::SMALL)
                        .color(p.text_tertiary)
                        .wrap(),
                ),
        );
    if let Some(action) = manual_warm_action(s) {
        foot = foot.child(action);
    }
    rows.push(foot);

    let mut inner = col()
        .key("shaders-body")
        .w_full()
        .px(18.0)
        .py(14.0)
        .gap(4.0);
    inner = inner.child(
        row().key("shaders-head").w_full().pb(6.0).center_y().child(
            text("Shader warming")
                .key("title")
                .font(ty::SECTION)
                .color(p.text),
        ),
    );
    let n = rows.len();
    for (i, r) in rows.into_iter().enumerate() {
        inner = inner.child(r);
        if i + 1 < n {
            inner = inner.child(
                el().key(format!("ssep{i}"))
                    .h(l.hair)
                    .w_full()
                    .fill(p.card_stroke),
            );
        }
    }
    slab(l, "shaders", inner)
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
        .h(42.0)
        .px(16.0)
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
                        .h(220.0)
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
