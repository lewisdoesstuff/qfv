//! The Advanced tab: where things are (game, `victory.exe`, cache, data),
//! large pages and texture streaming, shader compile threads, GPU fault dumps,
//! extra environment, the DLSS files, and the tools (copy the launch command,
//! open the cache and the log).

use rune::{Color, Cursor, El, Spring, col, row, spacer, text};
use rune_kit::{TextArea, TextAreaMetrics, TextInput};

use crate::app::{App, PathField, Tone};
use crate::bar;
use crate::config;
use crate::dlss;
use crate::launch;
use crate::lock_pages::State;
use crate::theme::{mat, mk, ty};

use super::icons;
use super::widgets::{
    self, Btn, Look, Range, act, badge, button, check_badge, note, path_line, section, setting,
    slab, slider, toggle_row,
};

pub fn page(s: &App, l: &Look, width: f32) -> El {
    col()
        .gap(18.0)
        .child(paths(s, l, width))
        .child(performance(s, l))
        .child(compile(s, l))
        .child(diagnostics(s, l))
        .child(environment(s, l))
        .child(dlss_files(s, l))
        .child(defaults(s, l))
}

fn path_row(s: &App, l: &Look, title: &str, desc: &str, which: PathField, stack: bool) -> El {
    let p = l.p;
    let (key, edit): (&str, _) = match which {
        PathField::Game => ("game-dir", &s.fields.game_dir),
        PathField::Victory => ("victory-exe", &s.fields.victory_exe),
        PathField::Cache => ("cache-dir", &s.fields.cache_dir),
        _ => ("data-dir", &s.fields.data_dir),
    };
    let input = TextInput::new(edit)
        .label(title)
        .placeholder(s.path_hint(which))
        .width(None);
    let input = match which {
        PathField::Game => input.on_edit(|s: &mut App| &mut s.fields.game_dir),
        PathField::Victory => input.on_edit(|s: &mut App| &mut s.fields.victory_exe),
        PathField::Cache => input.on_edit(|s: &mut App| &mut s.fields.cache_dir),
        _ => input.on_edit(|s: &mut App| &mut s.fields.data_dir),
    };
    let input = input
        .on_change(|s: &mut App, _| s.sync_fields())
        .build(l.k)
        .key(format!("{key}-input"))
        .mark(mk(mat::WELL));
    let field_row = row()
        .key("control")
        .gap(8.0)
        .center_y()
        .child(
            col()
                .key("field")
                .grow(1.0)
                .shrink()
                .flex_basis(0.0)
                .child(input),
        )
        .child(act(
            button(
                &format!("{key}-browse"),
                "Browse",
                Some(&icons::FOLDER),
                Btn::Neutral,
            ),
            true,
            move |s: &mut App, _| s.pick(which),
        ));
    if stack {
        let mut copy = col()
            .key("copy")
            .w_full()
            .gap(2.0)
            .child(text(title).key("title").font(ty::TITLE).color(p.text));
        if !desc.is_empty() {
            copy = copy.child(
                text(desc)
                    .key("desc")
                    .font(ty::SMALL)
                    .color(p.text_tertiary)
                    .wrap(),
            );
        }
        col()
            .key(format!("{key}-row"))
            .w_full()
            .py(10.0)
            .gap(7.0)
            .child(copy)
            .child(field_row.w_full())
    } else {
        setting(&format!("{key}-row"), title, desc, field_row.w_frac(0.66))
    }
}

fn paths(s: &App, l: &Look, width: f32) -> El {
    let stack = width < 600.0;
    let mut lamps = row().key("path-lamps").w_full().gap(18.0).flex_wrap();
    lamps = lamps
        .child(check_badge("path-exe", config::GAME_EXE, s.facts.game.exe))
        .child(check_badge("path-rpf", "shaders.rpf", s.facts.game.rpf));
    // Resizable BAR / Above 4G Decoding (`bar`).
    if let Some((ok, what)) = s.bar.as_ref().and_then(bar::Verdict::badge) {
        let mut b = badge(
            "path-bar",
            what,
            Some(if ok { Tone::Success } else { Tone::Warning }),
        );
        if let Some(w) = s.bar.as_ref().and_then(bar::Verdict::warning) {
            b = b.help(w);
        }
        lamps = lamps.child(b);
    }
    // 2 MiB large pages (`lock_pages`).
    let lp_overridden = s.large_pages_overridden();
    if let Some((ok, what)) = s.lock_pages.badge(lp_overridden) {
        let mut b = badge(
            "path-large-pages",
            what,
            Some(if ok { Tone::Success } else { Tone::Warning }),
        );
        if let Some(w) = s.lock_pages.warning(lp_overridden) {
            b = b.help(w);
        }
        lamps = lamps.child(b);
    }
    let rows = vec![
        path_row(s, l, "Game folder", "", PathField::Game, stack),
        widgets::block("path-lamps-row", lamps),
        path_row(s, l, "victory.exe", "", PathField::Victory, stack),
        path_row(
            s,
            l,
            "Cache folder",
            "Translated shaders and pipeline cache",
            PathField::Cache,
            stack,
        ),
        path_row(
            s,
            l,
            "Data folder",
            "Saves, settings.xml, and logs",
            PathField::Data,
            stack,
        ),
    ];
    section(l, "paths", "Paths", None, rows)
}

/// What makes the game faster, or trades speed for detail.
fn performance(s: &App, l: &Look) -> El {
    let rows = vec![
        large_pages(s),
        toggle_row(
            "stream-boost",
            "Boost texture and road streaming",
            "Reduces pop-in. May lower FPS on 6-core CPUs.",
            s.s.stream_boost,
            |s| s.s.stream_boost = !s.s.stream_boost,
        ),
    ];
    section(l, "performance", "Performance", None, rows)
}

/// Whether the game gets 2 MiB pages, and the button that allows them.
fn large_pages(s: &App) -> El {
    const WHAT: &str = "Lowers CPU load. About 1 ms less per frame on busy city streets.";
    let button = |name: &str, enabled: bool| {
        act(
            button("large-pages-enable", name, None, Btn::Neutral),
            enabled,
            |s: &mut App, _| s.enable_large_pages(),
        )
    };
    let badge = |what: &str, tone| badge("large-pages-badge", what, tone);
    let (desc, control) = match s.lock_pages {
        State::Held if s.large_pages_overridden() => (
            "Turned off by VICTORY_TITLE_LARGE_PAGES=0 under Extra environment.",
            badge("Off", None),
        ),
        State::Held => (WHAT, badge("Enabled", Some(Tone::Success))),
        State::SignOut => (
            "Sign out of Windows and back in once to turn them on.",
            badge("Sign-out needed", Some(Tone::Warning)),
        ),
        State::Missing => (
            "Lowers CPU load. About 1 ms less per frame on busy city streets. Gives your Windows account the \"Lock pages in memory\" right, which needs an administrator once.",
            button("Enable Large Pages (Admin)", true),
        ),
        State::Asking => (
            "Approve the Windows administrator prompt.",
            button("Waiting...", false),
        ),
        State::Unknown => (WHAT, badge("Couldn't check", None)),
    };
    setting("large-pages-row", "2 MiB large pages", desc, control)
}

fn diagnostics(s: &App, l: &Look) -> El {
    let mut rows = vec![toggle_row(
        "fault-dump",
        "Save GPU fault dump on crash",
        "Attach the file when you report a GPU crash.",
        s.s.fault_dump,
        |s| s.s.fault_dump = !s.s.fault_dump,
    )];
    if s.s.fault_dump {
        rows.push(widgets::block(
            "fault-dump-file-row",
            path_line("fault-dump-file", s.fault_dump_shown()),
        ));
    }
    section(l, "diagnostics", "Diagnostics", None, rows)
}

fn compile(s: &App, l: &Look) -> El {
    let auto = launch::auto_compile_threads(s.cores);
    let most = (s.cores as u32).max(4);
    let shown = if s.s.compile_threads == 0 {
        format!("Auto ({auto})")
    } else {
        s.s.compile_threads.to_string()
    };
    let tools = row()
        .key("tools")
        .w_full()
        .gap(10.0)
        .flex_wrap()
        .child(act(
            button(
                "copy-command",
                "Copy Launch Command",
                Some(&icons::COPY),
                Btn::Neutral,
            ),
            true,
            |s: &mut App, tx| s.copy_launch_command(tx),
        ))
        .child(act(
            button(
                "open-cache",
                "Open Cache Folder",
                Some(&icons::FOLDER),
                Btn::Neutral,
            ),
            true,
            |s: &mut App, _| s.open_cache_folder(),
        ))
        .child(act(
            button("open-log", "Open Log", Some(&icons::DOCUMENT), Btn::Neutral),
            true,
            |s: &mut App, _| s.open_log(),
        ));
    let rows = vec![
        setting(
            "threads-row",
            "Shader compile threads",
            "",
            slider(
                "threads",
                "Shader compile threads",
                Range {
                    min: 0.0,
                    max: most as f64,
                    step: 1.0,
                },
                s.s.compile_threads as f64,
                shown,
                true,
                |s| s.s.compile_threads as f64,
                |s, v| s.s.compile_threads = v.round() as u32,
            ),
        ),
        widgets::block("tools-row", tools),
    ];
    section(l, "compile", "Shader compilation & tools", None, rows)
}

fn environment(s: &App, l: &Look) -> El {
    let p = l.p;
    // Read as code: the mono face.
    let mut code = l.k.clone();
    code.metrics.text_area = Some(TextAreaMetrics {
        style: ty::MONO,
        ..TextAreaMetrics::kit(l.k)
    });
    let area = TextArea::new(&s.fields.extra_env)
        .label("Extra environment")
        .placeholder("VICTORY_VK_SYNC_THREADS=4")
        .width(None)
        .rows(4)
        .return_inserts_newline(true)
        .on_edit(|s: &mut App| &mut s.fields.extra_env)
        .on_change(|s: &mut App, _| s.sync_fields())
        .build(&code)
        .key("extra-env-input")
        .mark(mk(mat::WELL));
    let mut body = col()
        .key("env-body")
        .w_full()
        .gap(7.0)
        .child(
            text("Extra environment")
                .key("env-title")
                .font(ty::TITLE)
                .color(p.text),
        )
        .child(note(
            "env-note",
            "One KEY=VALUE per line (overrides defaults). Lines starting with # are comments.",
            p.text_tertiary,
        ))
        .child(area);
    for (i, e) in s.facts.env_errors.iter().enumerate() {
        body = body.child(note(&format!("env-error-{i}"), e.clone(), p.critical));
    }
    section(
        l,
        "environment",
        "Environment",
        None,
        vec![widgets::block("env-row", body)],
    )
}

/// The NVIDIA DLSS files the game would load.
fn dlss_files(s: &App, l: &Look) -> El {
    let p = l.p;
    let found = s.facts.sdk.is_some();
    let lamp = |key: &str, what: &str, there: bool| {
        if there {
            badge(key, what, Some(Tone::Success))
        } else {
            badge(key, format!("{what}: not installed"), None)
        }
    };
    let mut lamps = row().key("dlss-lamps").w_full().gap(18.0).flex_wrap();
    lamps = lamps
        .child(lamp("dlss-sr", "Super Resolution", found))
        .child(lamp(
            "dlss-rr",
            "Ray Reconstruction",
            found && s.facts.sdk_rr,
        ))
        .child(lamp("dlss-fg", "Frame Generation", found && s.facts.sdk_fg));
    let mut body = col().key("dlss-body").w_full().gap(8.0).child(
        row()
            .key("dlss-head")
            .w_full()
            .gap(10.0)
            .center_y()
            .child(
                text(format!("NVIDIA Streamline v{}", dlss::STREAMLINE_VERSION))
                    .key("dlss-title")
                    .font(ty::TITLE)
                    .color(p.text),
            )
            .child(spacer())
            .child(act(
                button(
                    "dlss-open",
                    "Open Folder",
                    Some(&icons::FOLDER),
                    Btn::Neutral,
                ),
                found,
                |s: &mut App, _| s.open_sdk_folder(),
            )),
    );
    body = body.child(lamps);
    body = body.child(match &s.facts.sdk {
        Some(dir) => path_line("dlss-path", dir.display().to_string()),
        None => note(
            "dlss-none",
            "Not installed. Choose NVIDIA DLSS under Display to download the files.",
            p.text_tertiary,
        ),
    });
    section(
        l,
        "dlss-files",
        "NVIDIA DLSS files",
        None,
        vec![widgets::block("dlss-row", body)],
    )
}

/// The environment every launch starts from, folded away.
fn defaults(s: &App, l: &Look) -> El {
    let p = l.p;
    let open = s.defaults_open;
    let all = launch::vk_defaults();
    let head = row()
        .key("defaults-head")
        .role("button")
        .label("Default Vulkan environment")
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
        .on_press(|s: &mut App| s.defaults_open = !s.defaults_open)
        .child(
            text(format!("Default Vulkan environment ({})", all.len()))
                .key("title")
                .font(ty::TITLE)
                .color(p.text),
        )
        .child(spacer())
        .child(
            text(if open { "Hide" } else { "Show" })
                .key("fold")
                .font(ty::SMALL_STRONG)
                .color(p.text_secondary),
        );
    let mut table = col()
        .key("defaults-table")
        .w_full()
        .px(18.0)
        .pb(14.0)
        .gap(3.0);
    for (i, (k, v)) in all.iter().enumerate() {
        table = table.child(
            row()
                .key(format!("default-{i}"))
                .w_full()
                .gap(20.0)
                .child(
                    text(*k)
                        .key("name")
                        .w_frac(0.5)
                        .font(ty::MONO)
                        .color(p.text_secondary)
                        .truncate(),
                )
                .child(
                    text(*v)
                        .key("value")
                        .grow(1.0)
                        .shrink()
                        .font(ty::MONO)
                        .color(p.text)
                        .truncate(),
                ),
        );
    }
    slab(
        l,
        "defaults",
        col().key("defaults-body").w_full().child(head).child(
            col()
                .key("defaults-fold")
                .w_full()
                .animated_height_auto(open, Spring::new(0.36, 0.0))
                .child(table),
        ),
    )
}
