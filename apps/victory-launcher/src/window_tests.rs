//! Tests of the window itself: Rune's runtime lays the view out and takes
//! presses without a window or a card. Every state is a scene's
//! (`scenes`): nothing is read from or written to the disk.

use rune::{Env, Runtime};

use crate::app::App;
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
    window_of(scene(name), (SIZE.0, 3200.0))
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
fn a_graphics_preset_applies_and_custom_lights() {
    let mut rt = tall_window("graphics");
    rt.click("preset-ps5-pro");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Ps5Pro);
    assert!(rt.state.s.graphics.ps5_pro_tiers);
    rt.click("preset-ultra");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Ultra);
    assert!(!rt.state.s.graphics.ps5_pro_tiers);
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
fn world_cpu_and_engine_quality_controls_work() {
    use crate::graphics::{AiTier, FogTier, GiTier, RtTier, ShadowTier, VisualTierScale};

    let mut rt = tall_window("graphics");
    rt.click("preset-ps5-pro");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Ps5Pro);

    // CPU relief controls do not break the graphics preset.
    rt.click("series-s-lod-switch");
    rt.click("ai-tier-2");
    rest(&mut rt);
    assert!(rt.state.s.series_s_lod);
    assert_eq!(rt.state.s.ai_tier, AiTier::Low);
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Ps5Pro);

    // Engine quality controls mutate Graphics and move the preset to Custom.
    rt.click("gi-tier-1");
    rt.click("rt-tier-2");
    rt.click("shadow-tier-1");
    rt.click("fog-tier-1");
    rt.click("visual-scale-2");
    rest(&mut rt);
    assert_eq!(rt.state.s.graphics.gi_tier, GiTier::Low);
    assert_eq!(rt.state.s.graphics.rt_tier, RtTier::Low);
    assert_eq!(rt.state.s.graphics.shadow_tier, ShadowTier::Low);
    assert_eq!(rt.state.s.graphics.fog_tier, FogTier::Low);
    assert_eq!(
        rt.state.s.graphics.visual_tier_scale,
        VisualTierScale::Scale50
    );
    assert_eq!(rt.state.s.graphics_preset(), GraphicsPreset::Custom);

    // Toggle PS5 Pro tiers directly.
    assert!(rt.state.s.graphics.ps5_pro_tiers);
    rt.click("ps5-pro-tiers-switch");
    rest(&mut rt);
    assert!(!rt.state.s.graphics.ps5_pro_tiers);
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
fn mods_tab_toggles_master_and_individual_mods() {
    let mut rt = tall_window("mods");
    assert!(rt.state.s.mods_enabled);
    assert!(rt.state.s.is_mod_disabled("kerosene.asi"));
    assert!(!rt.state.s.is_mod_disabled("native_input.dll"));
    // Blocked proxy has no toggle, only a Skipped badge.
    assert!(rt.find("mod-blocked-3").is_some());
    assert!(rt.find("mod-toggle-3").is_none());

    // Toggle native_input.dll off, and re-enable kerosene.asi.
    rt.click("mod-toggle-0");
    rt.click("mod-toggle-2");
    rest(&mut rt);
    assert!(rt.state.s.is_mod_disabled("native_input.dll"));
    assert!(!rt.state.s.is_mod_disabled("kerosene.asi"));

    // Master toggle turns mods_enabled off.
    rt.click("mods-enabled-switch");
    rest(&mut rt);
    assert!(!rt.state.s.mods_enabled);
}
