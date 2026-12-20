//! The Graphics tab: the presets, and the switches the game reads from its
//! `settings.xml` (shadows, detail, water and effects).

use rune::{El, col, row, text};

use crate::app::{App, shift_label};
use crate::graphics::{self, AnisotropicFiltering, GraphicsPreset, WaterReflectionRes};
use crate::theme::ty;

use super::icons;
use super::widgets::{
    self, Btn, Look, Range, act, button, enum_select, path_line, pill, section, segmented, setting,
    slider, toggle_row,
};

pub fn page(s: &App, l: &Look, layer: &mut Vec<El>, width: f32) -> El {
    let page = col().gap(18.0).child(presets(s, l));
    if width >= 920.0 {
        // Two lanes of cards.
        page.child(
            row()
                .key("lanes")
                .w_full()
                .gap(16.0)
                .items_start()
                .child(
                    col()
                        .key("lane-a")
                        .grow(1.0)
                        .flex_basis(0.0)
                        .shrink()
                        .gap(16.0)
                        .child(lighting(s, l))
                        .child(effects(s, l, layer)),
                )
                .child(
                    col()
                        .key("lane-b")
                        .grow(1.0)
                        .flex_basis(0.0)
                        .shrink()
                        .gap(16.0)
                        .child(detail(s, l, layer))
                        .child(game_file(s, l)),
                ),
        )
    } else {
        page.child(lighting(s, l))
            .child(detail(s, l, layer))
            .child(effects(s, l, layer))
            .child(game_file(s, l))
    }
}

fn presets(s: &App, l: &Look) -> El {
    let p = l.p;
    let current = s.s.graphics_preset();
    let mut pills = row().key("preset-pills").w_full().gap(8.0).flex_wrap();
    for x in GraphicsPreset::ALL {
        pills = pills.child(pill(
            &format!("preset-{}", x.label().to_lowercase().replace(' ', "-")),
            x.label(),
            current == x,
            true,
            move |s: &mut App| x.apply(&mut s.s),
        ));
    }
    // Not a choice: lit when the controls below match no preset.
    pills = pills.child(pill(
        "preset-custom",
        GraphicsPreset::Custom.label(),
        current == GraphicsPreset::Custom,
        false,
        |_: &mut App| {},
    ));
    let body = col()
        .key("preset-body")
        .w_full()
        .gap(9.0)
        .child(pills)
        .child(
            text(current.blurb())
                .key("preset-blurb")
                .font(ty::BODY)
                .color(p.text_secondary)
                .wrap()
                .w_full(),
        );
    section(
        l,
        "presets",
        "Graphics preset",
        None,
        vec![widgets::block("preset-row", body)],
    )
}

fn lighting(s: &App, l: &Look) -> El {
    let p = l.p;
    let g = &s.s.graphics;
    let mut rows = Vec::new();
    if !s.s.ray_tracing {
        rows.push(
            row()
                .key("rt-off")
                .w_full()
                .py(10.0)
                .gap(12.0)
                .center_y()
                .child(
                    text("Ray-traced shadow options below require ray tracing.")
                        .key("rt-off-note")
                        .grow(1.0)
                        .shrink()
                        .font(ty::SMALL)
                        .color(p.caution)
                        .wrap(),
                )
                .child(act(
                    button(
                        "rt-enable",
                        "Turn on ray tracing",
                        Some(&icons::BOLT),
                        Btn::Neutral,
                    ),
                    true,
                    |s: &mut App, _| s.s.ray_tracing = true,
                )),
        );
    }
    rows.push(toggle_row(
        "rt-dynamic",
        "Ray-traced dynamic shadows",
        "",
        g.rt_dynamic_shadows,
        |s| s.s.graphics.rt_dynamic_shadows = !s.s.graphics.rt_dynamic_shadows,
    ));
    rows.push(toggle_row(
        "rt-lod",
        "Ray-traced LOD light shadows",
        "Shadows from distant lights",
        g.rt_lod_light_shadows,
        |s| s.s.graphics.rt_lod_light_shadows = !s.s.graphics.rt_lod_light_shadows,
    ));
    rows.push(toggle_row(
        "alpha-tinted",
        "Alpha-tinted shadows",
        "Colored shadows through translucent surfaces",
        g.shadow_alpha_tinted_shadows,
        |s| s.s.graphics.shadow_alpha_tinted_shadows = !s.s.graphics.shadow_alpha_tinted_shadows,
    ));
    rows.push(toggle_row(
        "long-shadows",
        "Long shadows",
        "",
        g.shadow_long_shadows,
        |s| s.s.graphics.shadow_long_shadows = !s.s.graphics.shadow_long_shadows,
    ));
    rows.push(toggle_row(
        "particle-shadows",
        "Particle shadows",
        "",
        g.shadow_particle_shadows,
        |s| s.s.graphics.shadow_particle_shadows = !s.s.graphics.shadow_particle_shadows,
    ));
    let samples = |n: u32| {
        if n == 0 {
            "Off".to_owned()
        } else {
            format!("{n} samples")
        }
    };
    let labels: Vec<String> = graphics::SSRO_SAMPLES.iter().map(|n| samples(*n)).collect();
    rows.push(setting(
        "ssro-row",
        "Ambient occlusion samples",
        "",
        segmented(
            "ssro",
            "Ambient occlusion samples",
            244.0,
            &labels,
            graphics::SSRO_SAMPLES
                .iter()
                .position(|n| *n == g.ssro_sample_count),
            true,
            |s: &mut App, i: usize| {
                if let Some(n) = graphics::SSRO_SAMPLES.get(i) {
                    s.s.graphics.ssro_sample_count = *n;
                }
            },
        ),
    ));
    section(l, "lighting", "Ray tracing & shadows", None, rows)
}

fn detail(s: &App, l: &Look, layer: &mut Vec<El>) -> El {
    let g = &s.s.graphics;
    let span = |r: &std::ops::RangeInclusive<f64>, step: f64| Range {
        min: *r.start(),
        max: *r.end(),
        step,
    };
    let mut rows = Vec::new();
    rows.push(setting(
        "grass-row",
        "Grass detail",
        "",
        slider(
            "grass",
            "Grass detail",
            span(&graphics::GRASS_LOD, 0.05),
            g.grass_lod,
            format!("{:.2}", g.grass_lod),
            true,
            |s| s.s.graphics.grass_lod,
            |s, v| s.s.graphics.grass_lod = (v * 100.0).round() / 100.0,
        ),
    ));
    rows.push(setting(
        "lod-row",
        "Level of detail scale",
        "",
        slider(
            "lod",
            "Level of detail scale",
            span(&graphics::LOD_SCALE, 0.05),
            g.lod_scale,
            format!("{:.2}", g.lod_scale),
            true,
            |s| s.s.graphics.lod_scale,
            |s, v| s.s.graphics.lod_scale = (v * 100.0).round() / 100.0,
        ),
    ));
    rows.push(toggle_row(
        "tree-tessellation",
        "Tree tessellation",
        "",
        g.tree_tessellation_enabled,
        |s| s.s.graphics.tree_tessellation_enabled = !s.s.graphics.tree_tessellation_enabled,
    ));
    rows.push(toggle_row(
        "damage-models",
        "Vehicle damage models",
        "",
        g.damage_models_enabled,
        |s| s.s.graphics.damage_models_enabled = !s.s.graphics.damage_models_enabled,
    ));
    rows.push(setting(
        "vehicle-hd-row",
        "HD vehicles",
        "Max vehicles drawn at full detail",
        slider(
            "vehicle-hd",
            "HD vehicles",
            Range {
                min: *graphics::VEHICLE_HD.start() as f64,
                max: *graphics::VEHICLE_HD.end() as f64,
                step: 1.0,
            },
            g.vehicle_hd_count as f64,
            g.vehicle_hd_count.to_string(),
            true,
            |s| s.s.graphics.vehicle_hd_count as f64,
            |s, v| s.s.graphics.vehicle_hd_count = v.round() as u32,
        ),
    ));
    let shifts: Vec<u32> = graphics::DECORATION_SHIFTS.collect();
    let labels: Vec<String> = shifts.iter().map(|n| shift_label(*n)).collect();
    rows.push(setting(
        "decoration-row",
        "Decoration resolution",
        "",
        segmented(
            "decoration",
            "Decoration resolution",
            252.0,
            &labels,
            shifts
                .iter()
                .position(|n| *n == g.decoration_resolution_shift),
            true,
            |s: &mut App, i: usize| {
                if let Some(n) = graphics::DECORATION_SHIFTS.into_iter().nth(i) {
                    s.s.graphics.decoration_resolution_shift = n;
                }
            },
        ),
    ));
    rows.push(setting(
        "af-row",
        "Anisotropic filtering",
        "",
        enum_select(
            l,
            layer,
            s,
            "anisotropic-filtering",
            "Anisotropic filtering",
            200.0,
            &AnisotropicFiltering::ALL,
            |a| a.label().to_owned(),
            g.anisotropic_filtering,
            true,
            |s, a| s.s.graphics.anisotropic_filtering = a,
        ),
    ));
    rows.push(setting(
        "mip-bias-row",
        "Texture mip bias",
        "Negative sharpens, positive blurs",
        slider(
            "mip-bias",
            "Texture mip bias",
            span(&graphics::MIP_BIAS, 0.25),
            g.manual_mip_bias,
            format!("{:.2}", g.manual_mip_bias),
            true,
            |s| s.s.graphics.manual_mip_bias,
            |s, v| s.s.graphics.manual_mip_bias = (v * 100.0).round() / 100.0,
        ),
    ));
    section(l, "detail", "Detail", None, rows)
}

fn effects(s: &App, l: &Look, layer: &mut Vec<El>) -> El {
    let g = &s.s.graphics;
    let rows = vec![
        toggle_row(
            "water-ssr",
            "Screen-space water reflections",
            "",
            g.water_reflection_ssr,
            |s| s.s.graphics.water_reflection_ssr = !s.s.graphics.water_reflection_ssr,
        ),
        setting(
            "water-res-row",
            "Water reflection resolution",
            "",
            enum_select(
                l,
                layer,
                s,
                "water-res",
                "Water reflection resolution",
                200.0,
                &WaterReflectionRes::ALL,
                |r| r.label(),
                g.water_reflection_res,
                true,
                |s, r| s.s.graphics.water_reflection_res = r,
            ),
        ),
        toggle_row(
            "volumetrics",
            "Unclamped volumetrics resolution",
            "",
            g.volumetrics_raymarch_resolution_unclamped,
            |s| {
                s.s.graphics.volumetrics_raymarch_resolution_unclamped =
                    !s.s.graphics.volumetrics_raymarch_resolution_unclamped
            },
        ),
        toggle_row("motion-blur", "Motion blur", "", g.motion_blur, |s| {
            s.s.graphics.motion_blur = !s.s.graphics.motion_blur
        }),
        toggle_row(
            "map-msaa",
            "Map anti-aliasing (MSAA)",
            "",
            g.map_msaa,
            |s| s.s.graphics.map_msaa = !s.s.graphics.map_msaa,
        ),
    ];
    section(l, "effects", "Water & effects", None, rows)
}

/// Whether the launcher writes the switches into the game's file.
fn game_file(s: &App, l: &Look) -> El {
    let mut rows = vec![toggle_row(
        "apply-settings",
        "Apply graphics settings to settings.xml on launch",
        "Keeps any other settings already in settings.xml.",
        s.s.apply_game_settings,
        |s| s.s.apply_game_settings = !s.s.apply_game_settings,
    )];
    if let Some(file) = &s.facts.settings_xml {
        rows.push(widgets::block(
            "settings-xml-row",
            path_line("settings-xml", file.clone()),
        ));
    }
    section(l, "game-file", "Game settings file", None, rows)
}
