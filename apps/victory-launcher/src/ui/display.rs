//! The Display tab: the output (console model, resolution, frame rate,
//! VSync, present mode, HDR10) and how the picture is made (ray tracing,
//! render scale, the upscaler and NVIDIA DLSS with its files).

use rune::{El, col, row, text};
use rune_kit::NumberField;

use crate::app::{self, App, Tone};
use crate::config::{self, Console, FpsCap, FpsLimit, HdrMode, PresentMode, Resolution};
use crate::dlss::{DlssFgPacing, DlssFrameGen, DlssMode, DlssPreset};
use crate::graphics::{self, Upscaler};
use crate::theme::{mat, mk, ty};

use super::icons;
use super::widgets::{
    self, Btn, Look, Range, act, badge, button, enum_segments, enum_select, note, path_line,
    section, select, setting, slider, toggle_row,
};

pub fn page(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    col()
        .gap(18.0)
        .child(output(s, l, layer, width))
        .child(rendering(s, l, layer, width))
}

fn size_field(l: &Look, s: &App, wide: bool) -> El {
    let (state, name, range) = if wide {
        (&s.fields.custom_width, "Width", config::WIDTHS)
    } else {
        (&s.fields.custom_height, "Height", config::HEIGHTS)
    };
    let field = NumberField::new(state)
        .label(name)
        .range(*range.start() as f64..=*range.end() as f64)
        .step(1.0)
        .integer()
        .allow_empty(false)
        .width(Some(86.0))
        .scrub_whole_field(true);
    let field = if wide {
        field
            .on_edit(|s: &mut App| &mut s.fields.custom_width)
            .on_change(|s: &mut App, v: Option<f64>| {
                if let Some(v) = v {
                    s.s.custom_width = v.round() as u32;
                }
            })
    } else {
        field
            .on_edit(|s: &mut App| &mut s.fields.custom_height)
            .on_change(|s: &mut App, v: Option<f64>| {
                if let Some(v) = v {
                    s.s.custom_height = v.round() as u32;
                }
            })
    };
    field
        .build(l.k)
        .key(if wide {
            "custom-width"
        } else {
            "custom-height"
        })
        .mark(mk(mat::WELL))
}

fn output(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let p = l.p;
    let st = &s.s;
    let wide = width >= 660.0;
    let mut rows = Vec::new();
    rows.push(setting(
        "console-row",
        "Console model",
        "Series S lowers detail and saves ~1 GB VRAM / ~1.3 ms GPU; ~0 FPS gain when CPU-bound in cities.",
        enum_segments(
            "console",
            "Console model",
            if wide { 260.0 } else { 220.0 },
            &Console::ALL,
            |c| c.label().to_owned(),
            st.console,
            true,
            |s, c| s.s.console = c,
        ),
    ));
    let mut res = row().key("resolution-control").gap(8.0).center_y();
    if st.resolution == Resolution::Custom {
        res = res
            .child(size_field(l, s, true))
            .child(text("x").key("by").font(ty::BODY).color(p.text_tertiary))
            .child(size_field(l, s, false));
    }
    res = res.child(enum_select(
        l,
        layer,
        s,
        "resolution",
        "Output resolution",
        if wide { 200.0 } else { 170.0 },
        &Resolution::ALL,
        |r| r.label(),
        st.resolution,
        true,
        |s, r| s.s.resolution = r,
    ));
    rows.push(setting(
        "resolution-row",
        "Output resolution",
        "Primary GPU load driver. Internal resolution above 1440p needs >16 GB VRAM.",
        res,
    ));
    rows.push(setting(
        "fps-row",
        "Title frame rate",
        "",
        enum_segments(
            "fps",
            "Title frame rate",
            if wide { 290.0 } else { 236.0 },
            &FpsCap::ALL,
            |f| f.label().to_owned(),
            st.fps,
            true,
            |s, f| s.s.fps = f,
        ),
    ));
    rows.push(setting(
        "fps-limit-row",
        "Frame rate limit",
        "",
        enum_select(
            l,
            layer,
            s,
            "fps-limit",
            "Frame rate limit",
            if wide { 200.0 } else { 170.0 },
            &FpsLimit::ALL,
            |f| f.label(),
            st.fps_limit,
            true,
            |s, f| s.s.fps_limit = f,
        ),
    ));
    rows.push(setting(
        "present-row",
        "Present mode",
        st.present.note(),
        enum_segments(
            "present",
            "Present mode",
            if wide { 340.0 } else { 270.0 },
            &PresentMode::ALL,
            |m| m.label().to_owned(),
            st.present,
            true,
            |s, m| s.s.present = m,
        ),
    ));
    rows.push(setting(
        "hdr-row",
        "HDR10",
        "",
        enum_select(
            l,
            layer,
            s,
            "hdr",
            "HDR10",
            if wide { 240.0 } else { 200.0 },
            &HdrMode::ALL,
            |h| h.label().to_owned(),
            st.hdr,
            true,
            |s, h| s.s.hdr = h,
        ),
    ));
    rows.push(toggle_row(
        "fps-overlay",
        "FPS overlay",
        "F8 toggles, Shift+F8 cycles detail",
        st.effective_stats_level() > 0,
        |s| {
            let on = s.s.effective_stats_level() == 0;
            s.s.fps_overlay = on;
            s.s.stats_level = Some(if on { 3 } else { 0 });
        },
    ));
    section(l, "display", "Display", None, rows)
}

fn rendering(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let st = &s.s;
    let wide = width >= 660.0;
    let mut rows = Vec::new();
    rows.push(toggle_row(
        "ray-tracing",
        "Ray tracing",
        "Keep on: turning off replaces GI and reflections with flat ambient lighting for ~1.5-3 ms GPU (~0 FPS in CPU-bound cities).",
        st.ray_tracing,
        |s| s.s.ray_tracing = !s.s.ray_tracing,
    ));
    let (scale_min, scale_max) = (
        *graphics::RENDER_SCALE_PCT.start(),
        st.render_scale_pct_max(),
    );
    let scale_note = if st.dlss {
        "Set by DLSS quality mode below.".to_owned()
    } else if scale_max < *graphics::RENDER_SCALE_PCT.end() {
        format!("The game runs out of memory above {scale_max}% at this resolution.")
    } else if st.stock_scale_pct_max() < scale_max {
        format!(
            "Above {}% at this resolution, the game needs much more video memory. 24 GB or more recommended; a 16 GB card may stutter or show blurry textures.",
            st.stock_scale_pct_max()
        )
    } else {
        "Default is 67%.".to_owned()
    };
    rows.push(setting(
        "render-scale-row",
        "Render scale",
        &scale_note,
        slider(
            "render-scale",
            "Render scale",
            Range {
                min: scale_min as f64,
                // (Never an empty range; the slider is off then.)
                max: scale_max.max(scale_min + 1) as f64,
                step: 1.0,
            },
            st.render_scale_pct() as f64,
            format!("{}%", st.render_scale_pct()),
            !st.dlss && scale_max > scale_min,
            |s| s.s.render_scale_pct() as f64,
            |s, v| s.s.render_scale_pct = v.round() as u32,
        ),
    ));
    // The upscaler: the title's two, and DLSS.
    let mut labels: Vec<String> = Upscaler::ALL.iter().map(|u| u.label().to_owned()).collect();
    labels.push(app::DLSS_LABEL.to_owned());
    let chosen = if st.dlss {
        Some(Upscaler::ALL.len())
    } else {
        Upscaler::ALL.iter().position(|u| *u == st.upscaler)
    };
    rows.push(setting(
        "upscaler-row",
        "Upscaler",
        "Built-in TAAU 67% is ~3-4.6 ms GPU faster and ~400 MB lighter than DLSS Quality at 1440p internal; DLSS is sharper in motion and required for Frame Gen (RTX only; AMD FidelityFX outputs black).",
        select(
            l,
            layer,
            s,
            "upscaler",
            "Upscaler",
            270.0,
            &labels,
            chosen,
            true,
            |s: &mut App, i: usize| match Upscaler::ALL.get(i) {
                Some(u) => {
                    s.s.dlss = false;
                    s.s.upscaler = *u;
                }
                None => s.s.dlss = true,
            },
        ),
    ));
    if st.dlss {
        rows.push(setting(
            "dlss-mode-row",
            "DLSS quality mode",
            st.dlss_mode.note(),
            enum_select(
                l,
                layer,
                s,
                "dlss-mode",
                "DLSS quality mode",
                270.0,
                &DlssMode::ALL,
                |m| m.label().to_owned(),
                st.dlss_mode,
                true,
                |s, m| s.s.dlss_mode = m,
            ),
        ));
        rows.push(setting(
            "dlss-preset-row",
            "DLSS preset",
            "",
            enum_segments(
                "dlss-preset",
                "DLSS preset",
                if wide { 320.0 } else { 252.0 },
                &DlssPreset::ALL,
                |x| x.label().to_owned(),
                st.dlss_preset,
                true,
                |s, x| s.s.dlss_preset = x,
            ),
        ));
        rows.push(toggle_row(
            "dlss-rr",
            "DLSS Ray Reconstruction",
            app::RR_NOTE,
            st.dlss_rr,
            |s| s.s.dlss_rr = !s.s.dlss_rr,
        ));
        if st.dlss_rr {
            rows.push(toggle_row(
                "dlss-rr-raw",
                "Raw RT reflections (Beer RR)",
                app::RR_RAW_NOTE,
                st.dlss_rr_raw,
                |s| s.s.dlss_rr_raw = !s.s.dlss_rr_raw,
            ));
        }
        rows.push(setting(
            "dlss-fg-row",
            "DLSS Frame Generation",
            app::FG_NOTE,
            enum_segments(
                "dlss-fg",
                "DLSS Frame Generation",
                if wide { 320.0 } else { 260.0 },
                &DlssFrameGen::ALL,
                |f| f.label().to_owned(),
                st.dlss_fg,
                true,
                |s, f| s.s.dlss_fg = f,
            ),
        ));
        if st.dlss_fg != DlssFrameGen::Off {
            rows.push(setting(
                "dlss-fg-pacing-row",
                "Frame Generation Pacing",
                app::FG_PACING_NOTE,
                enum_segments(
                    "dlss-fg-pacing",
                    "Frame Generation Pacing",
                    if wide { 280.0 } else { 230.0 },
                    &DlssFgPacing::ALL,
                    |p| p.label().to_owned(),
                    st.dlss_fg_pacing,
                    true,
                    |s, p| s.s.dlss_fg_pacing = p,
                ),
            ));
        }
        rows.push(sdk(s, l));
    }
    section(l, "rendering", "Rendering & upscaling", None, rows)
}

/// The DLSS files: whether they are there, where, and the download.
fn sdk(s: &App, l: &Look) -> El {
    let p = l.p;
    let (downloading, status) = s.dlss_progress();
    let rr_missing = s.rr_missing();
    let fg_missing = s.fg_missing();
    let mut body = col().key("sdk").w_full().gap(9.0);
    let mut line = row()
        .key("sdk-line")
        .w_full()
        .gap(10.0)
        .center_y()
        .flex_wrap();
    match &s.facts.sdk {
        Some(dir) => {
            line = line
                .child(badge(
                    "sdk-badge",
                    app::sdk_badge_text(true),
                    Some(Tone::Success),
                ))
                .child(act(
                    button(
                        "sdk-open",
                        "Open Folder",
                        Some(&icons::FOLDER),
                        Btn::Neutral,
                    ),
                    true,
                    |s: &mut App, _| s.open_sdk_folder(),
                ));
            body = body
                .child(line)
                .child(path_line("sdk-path", dir.display().to_string()));
        }
        None => {
            line = line.child(badge(
                "sdk-badge",
                app::sdk_badge_text(false),
                Some(Tone::Warning),
            ));
            body = body.child(line);
        }
    }
    if rr_missing {
        body = body.child(row().key("rr-missing-row").child(badge(
            "rr-missing",
            app::RR_MISSING,
            Some(Tone::Warning),
        )));
    }
    if fg_missing {
        body = body.child(row().key("fg-missing-row").child(badge(
            "fg-missing",
            app::FG_MISSING,
            Some(Tone::Warning),
        )));
    }
    if s.facts.sdk.is_none() || rr_missing || fg_missing {
        let words = if downloading {
            "Downloading..."
        } else if s.facts.sdk.is_some() && !rr_missing {
            "Download Frame Generation files"
        } else if s.facts.sdk.is_some() {
            "Download Ray Reconstruction files"
        } else {
            "Download NVIDIA DLSS SDK"
        };
        let mut get = row()
            .key("sdk-get")
            .w_full()
            .gap(12.0)
            .center_y()
            .child(act(
                button("sdk-download", words, Some(&icons::DOWNLOAD), Btn::Accent).min_w(230.0),
                !downloading,
                |s: &mut App, _| s.start_dlss_download(),
            ));
        if downloading {
            get = get.child(
                text(status)
                    .key("sdk-status")
                    .grow(1.0)
                    .shrink()
                    .font(ty::SMALL)
                    .color(p.text_secondary)
                    .wrap(),
            );
        }
        body = body.child(get);
        if let Some(e) = &s.dlss_error
            && !downloading
        {
            body = body.child(note(
                "sdk-error",
                format!("Download failed: {e}"),
                p.critical,
            ));
        }
        body = body.child(note(
            "sdk-source",
            "Downloads signed DLLs from NVIDIA's Streamline release on GitHub.",
            p.text_tertiary,
        ));
    }
    widgets::block("sdk-row", body)
}
