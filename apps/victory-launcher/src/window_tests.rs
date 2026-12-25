//! Tests of the window itself: Rune's runtime lays the view out and takes
//! presses without a window or a card. Every state is a scene's
//! (`scenes`): nothing is read from or written to the disk.

use rune::{Env, Runtime};

use crate::app::{App, Tab};
use crate::config::{FpsCap, PresentMode};
use crate::graphics::GraphicsPreset;
use crate::lock_pages::{Outcome, State};
use crate::{MIN_SIZE, SIZE, scenes, ui};

fn window_of(app: App, size: (f32, f32)) -> Runtime<App> {
    let mut rt = Runtime::new(app, ui::view, size, Env::new(true, 1.0));
    rt.frame(0.0);
    rt.frame(1.0 / 60.0);
    rt
}

fn scene(name: &str) -> App {
    let mut app = App::fixture();
    let (_, set) = scenes::ALL
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no scene {name}"));
    set(&mut app);
    app
}

fn window(name: &str) -> Runtime<App> {
    window_of(scene(name), SIZE)
}

/// A window tall enough to show a whole page (a press needs its target in
/// view).
fn tall_window(name: &str) -> Runtime<App> {
    window_of(scene(name), (SIZE.0, 2400.0))
}

/// Lets springs and transitions run out.
fn rest(rt: &mut Runtime<App>) {
    for _ in 0..90 {
        rt.frame(1.0 / 60.0);
    }
}

#[test]
fn every_scene_lays_out_at_both_sizes() {
    for (name, _) in scenes::ALL {
        for size in [SIZE, MIN_SIZE] {
            let mut rt = window_of(scene(name), size);
            rest(&mut rt);
            let tab = rt.state.tab;
            for key in ["header", "tab-pill", "dock", "body"] {
                assert!(rt.find(key).is_some(), "{name} at {size:?}: no {key}");
            }
            assert!(
                rt.find(&format!("page-{}", tab.id())).is_some(),
                "{name} at {size:?}: no page"
            );
            // The right launch inspector stays inside the window beside the body.
            let (dock, _) = rt.presented("dock").expect("dock");
            assert!(
                dock[0] > size.0 * 0.5
                    && dock[0] + dock[2] <= size.0 + 0.5
                    && dock[1] + dock[3] <= size.1 + 0.5,
                "{name} at {size:?}: dock at {dock:?}"
            );
            // The game's Stop takes the Launch button's place.
            assert_eq!(
                rt.find("cta").is_some(),
                rt.state.game.is_none(),
                "{name} at {size:?}"
            );
            assert_eq!(rt.find("stop-game").is_some(), rt.state.game.is_some());
        }
    }
}

#[test]
fn tabs_switch_and_the_pill_follows() {
    let mut rt = window("play");
    let (at_play, _) = rt.presented("tab-pill").expect("pill");
    for tab in Tab::ALL {
        rt.click(&format!("tab-{}", tab.id()));
        rest(&mut rt);
        assert_eq!(rt.state.tab, tab);
        assert!(rt.find(&format!("page-{}", tab.id())).is_some());
    }
    let (at_advanced, _) = rt.presented("tab-pill").expect("pill");
    assert!(at_advanced[0] > at_play[0] + 300.0);
}

#[test]
fn missing_shipped_preset_hides_prologue_option_and_shows_no_pso_note() {
    let mut app = scenes::ready();
    app.s.shader_mode = crate::config::ShaderMode::Full;
    app.s.preset = crate::config::Preset::PrologueEarlyOpenWorld;
    app.facts.has_shipped_preset = false;
    app.facts.has_pso_book = false;
    app.facts.list_info = Some(Err("not found".into()));
    app.selects
        .insert("shader-list", rune_kit::SelectState::with_open(true));
    let mut rt = window_of(app, (SIZE.0, 2400.0));
    rest(&mut rt);
    assert!(
        rt.find("pso-book-note").is_some(),
        "expected no-PSO guidance note in Precompile Everything mode"
    );
    assert!(
        rt.find("shader-list-row").is_some(),
        "expected shader list row to lay out cleanly with menu open"
    );
}

#[test]
fn display_controls_change_the_settings() {
    let mut rt = window("display");
    rt.click("fps-2");
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.s.fps, FpsCap::ALL[2]);

    // The present mode is the one vertical sync control.
    assert!(rt.find("vsync-switch").is_none());
    for (i, mode) in PresentMode::ALL.iter().enumerate() {
        rt.click(&format!("present-{i}"));
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.s.present, *mode);
    }

    let rt_before = rt.state.s.ray_tracing;
    rt.click("ray-tracing-switch");
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.s.ray_tracing, !rt_before);
}

#[test]
fn a_slider_drags_to_its_ends() {
    let mut rt = window("display");
    rest(&mut rt);
    let (r, _) = rt.presented("render-scale-slider").expect("slider");
    let y = r[1] + r[3] * 0.5;
    rt.pointer_move(r[0] + r[2] * 0.5, y);
    rt.pointer_down(r[0] + r[2] * 0.5, y);
    rt.frame(1.0 / 60.0);
    rt.pointer_move(r[0] + r[2] + 40.0, y);
    rt.frame(1.0 / 60.0);
    rt.pointer_up(r[0] + r[2] + 40.0, y);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.s.render_scale_pct, 100);

    rt.pointer_down(r[0] + r[2] * 0.5, y);
    rt.frame(1.0 / 60.0);
    rt.pointer_move(r[0] - 40.0, y);
    rt.frame(1.0 / 60.0);
    rt.pointer_up(r[0] - 40.0, y);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.s.render_scale_pct, 50);
}

#[test]
fn dlss_shows_its_rows_and_the_download() {
    let mut rt = window("display");
    assert!(rt.find("dlss-mode-row").is_none());
    assert!(rt.find("sdk-row").is_none());

    let mut rt2 = window("display-dlss");
    rest(&mut rt2);
    for key in [
        "dlss-mode-row",
        "dlss-preset",
        "dlss-rr-switch",
        "dlss-fg",
        "sdk-badge",
    ] {
        assert!(rt2.find(key).is_some(), "no {key}");
    }
    // Installed: nothing to download.
    assert!(rt2.find("sdk-download").is_none());
    assert!(rt2.find("custom-width").is_some() && rt2.find("custom-height").is_some());

    let rt3 = window("display-sdk-missing");
    assert!(rt3.find("sdk-download").is_some());
    assert!(rt3.find("sdk-error").is_some());
    rt.frame(1.0 / 60.0);
}

#[test]
fn a_graphics_preset_applies_and_custom_lights() {
    let mut rt = tall_window("graphics");
    rt.click("preset-ultra");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Ultra);
    rt.click("preset-lowest");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Lowest);
    // A switch off the preset: Custom.
    let before = rt.state.s.graphics.motion_blur;
    rt.click("motion-blur-switch");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics.motion_blur, !before);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Custom);
}

#[test]
fn the_launch_button_waits_for_the_core() {
    // Before the core is made a press does nothing.
    let mut rt = window("prewarm");
    assert!(rt.find("beam-fill").is_some() && rt.find("core-mark").is_some());
    assert!(rt.find("job-cancel").is_some());
    assert!(!rt.state.launch_enabled());
    rt.click("cta");
    rt.frame(1.0 / 60.0);
    assert!(!rt.state.stopping());

    // Once it is, the button stops the warm and plays.
    let mut rt = window("prewarm-core");
    assert_eq!(rt.state.launch_label(), "Stop Warm & Play Now");
    rt.click("cta");
    rt.frame(1.0 / 60.0);
    assert!(rt.state.stopping());
    assert!(
        rt.state
            .warm
            .as_ref()
            .and_then(|w| w.stopping.as_ref())
            .is_some_and(|s| s.then_play)
    );
    rest(&mut rt);
    assert!(rt.find("job-force").is_some() && rt.find("job-cancel").is_none());
}

#[test]
fn cancel_asks_the_job_to_stop_and_force_ends_it() {
    let mut rt = window("prewarm");
    rt.click("job-cancel");
    rest(&mut rt);
    assert!(rt.state.stopping());
    assert!(
        rt.state
            .warm
            .as_ref()
            .and_then(|w| w.stopping.as_ref())
            .is_some_and(|s| !s.then_play)
    );
    rt.click("job-force");
    rest(&mut rt);
    assert!(rt.state.warm.is_none());
    assert!(rt.find("job-start").is_some());
}

#[test]
fn a_banner_shows_and_is_dismissed() {
    let mut rt = window("error");
    assert!(rt.find("banner").is_some());
    rt.click("banner-close");
    rest(&mut rt);
    assert!(rt.state.message.is_none());
    assert!(rt.find("banner").is_none());
}

#[test]
fn the_running_game_can_be_stopped() {
    let mut rt = window("running");
    assert!(rt.state.dock_line().starts_with("Running for "));
    rt.click("stop-game");
    rest(&mut rt);
    assert!(rt.state.game.is_none());
    assert!(rt.find("cta").is_some());
}

#[test]
fn the_output_and_the_defaults_fold() {
    let mut rt = tall_window("prewarm");
    assert!(rt.state.output_open);
    rt.click("output-head");
    rest(&mut rt);
    assert!(!rt.state.output_open);

    let mut rt = tall_window("advanced");
    assert!(!rt.state.defaults_open);
    rt.click("defaults-head");
    rest(&mut rt);
    assert!(rt.state.defaults_open);
}

#[test]
fn large_pages_show_their_state_and_ask_only_on_a_press() {
    let shows = |rt: &Runtime<App>| {
        (
            rt.find("large-pages-badge").is_some(),
            rt.find("large-pages-enable").is_some(),
        )
    };
    let tall = |app: App| {
        let mut rt = window_of(app, (SIZE.0, 2400.0));
        rest(&mut rt);
        rt
    };
    // Held: a badge and nothing to press, also when the environment has it off.
    let mut app = scene("advanced");
    assert_eq!(app.lock_pages, State::Held);
    app.s.extra_env = "VICTORY_TITLE_LARGE_PAGES=0".into();
    assert_eq!(shows(&tall(scene("advanced"))), (true, false));
    assert_eq!(shows(&tall(app)), (true, false));

    // Missing: nothing is asked for until the button is pressed.
    let mut rt = tall(scene("advanced-large-pages"));
    assert_eq!(rt.state.lock_pages, State::Missing);
    assert_eq!(shows(&rt), (false, true));
    rt.click("large-pages-enable");
    rest(&mut rt);
    assert_eq!(rt.state.lock_pages, State::Asking);
    assert_eq!(shows(&rt), (false, true));

    // Refused: the button is back, and no message.
    let mut app = scene("advanced-large-pages");
    app.enable_large_pages();
    app.finish_large_pages(Outcome::Declined);
    let mut rt = tall(app);
    assert_eq!(shows(&rt), (false, true));
    assert!(rt.find("banner").is_none());
    rt.click("large-pages-enable");
    assert_eq!(rt.state.lock_pages, State::Asking);

    // Granted: a word on signing out.
    let rt = tall(scene("advanced-sign-out"));
    assert_eq!(rt.state.lock_pages, State::SignOut);
    assert_eq!(shows(&rt), (true, false));
    assert!(rt.find("banner").is_some());

    // Play tab shows the 2 MiB large pages readiness row beside Resizable BAR.
    let mut play = scene("play");
    play.lock_pages = State::Missing;
    let rt = window_of(play, SIZE);
    assert!(rt.find("lamp-bar").is_some());
    assert!(rt.find("lamp-large-pages").is_some());
}

#[test]
fn the_streaming_boost_and_the_fault_dump_are_opt_in() {
    let mut rt = tall_window("advanced");
    rest(&mut rt);
    assert!(!rt.state.s.stream_boost && !rt.state.s.fault_dump);
    assert!(rt.find("fault-dump-file").is_none());
    let preset = rt.state.s.graphics_preset();
    rt.click("stream-boost-switch");
    rest(&mut rt);
    rt.click("fault-dump-switch");
    rest(&mut rt);
    assert!(rt.state.s.stream_boost && rt.state.s.fault_dump);
    assert!(rt.find("fault-dump-file").is_some());
    // Neither is part of a graphics preset.
    assert_eq!(rt.state.s.graphics_preset(), preset);
    rt.click("stream-boost-switch");
    rest(&mut rt);
    assert!(!rt.state.s.stream_boost && rt.state.s.fault_dump);
}

#[test]
fn a_long_page_scrolls_beside_the_inspector() {
    let mut rt = window("advanced");
    rest(&mut rt);
    let (body, _) = rt.presented("body").expect("body");
    let (dock, _) = rt.presented("dock").expect("dock");
    // The workspace sits to the left of the persistent launch inspector.
    assert!(body[0] + body[2] <= dock[0] + 1.5);
    let (x, y) = (body[0] + body[2] * 0.5, body[1] + body[3] * 0.5);
    let start = rt.scroll_offset_f64("body").map_or(0.0, |o| o.1);
    for dy in [240.0, -240.0] {
        for _ in 0..6 {
            rt.wheel(x, y, dy);
            rt.frame(1.0 / 60.0);
        }
        rest(&mut rt);
        if rt.scroll_offset_f64("body").map_or(0.0, |o| o.1) != start {
            return;
        }
    }
    panic!("the page did not scroll");
}

#[test]
fn intro_overlay_dismisses_on_press_and_res_diagram_scales() {
    let mut rt = window("intro");
    assert!(rt.state.intro);
    assert!(rt.find("intro-veil").is_some() && rt.find("intro-mark").is_some());
    rt.click("intro-veil");
    rest(&mut rt);
    assert!(!rt.state.intro);
    assert!(rt.find("intro-veil").is_none());

    let mut rt2 = tall_window("display");
    rest(&mut rt2);
    let (before, _) = rt2.presented("res-internal").expect("res-internal");
    let (sl, _) = rt2.presented("render-scale-slider").expect("slider");
    let y = sl[1] + sl[3] * 0.5;
    rt2.pointer_move(sl[0] + sl[2] * 0.5, y);
    rt2.pointer_down(sl[0] + sl[2] * 0.5, y);
    rt2.frame(1.0 / 60.0);
    rt2.pointer_move(sl[0] + sl[2] + 40.0, y);
    rt2.frame(1.0 / 60.0);
    rt2.pointer_up(sl[0] + sl[2] + 40.0, y);
    rest(&mut rt2);
    let (after, _) = rt2.presented("res-internal").expect("res-internal");
    assert!(
        after[2] > before[2] + 10.0,
        "expected wider internal box: {before:?} -> {after:?}"
    );
}

#[test]
fn a_first_start_points_at_the_game_folder() {
    let rt = window("setup");
    assert!(rt.find("choose-game").is_some());
    assert!(rt.find("lamp-exe").is_some());
    assert!(!rt.state.facts.game.exe);
    assert!(rt.find("banner").is_some());
}
