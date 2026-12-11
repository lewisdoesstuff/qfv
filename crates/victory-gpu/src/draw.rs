//! The title's draw counters and the draw-side constants the Vulkan recorder
//! shares: the draws recorded ([`drawn`]), the early texture budgets and the
//! pixel shaders of the decoration bake. The D3D12 draw state that used to
//! live here went with the D3D12 host (Cleanup Stage 2).

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) use victory_decode::input::{IndexView, VertexView};

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
pub(crate) fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        (
            ms("VICTORY_EARLY_TEXTURES_MS", 12),
            ms("VICTORY_BAKE_TEXTURES_MS", 1500),
        )
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
];

/// Draws recorded since the start (`vklist::flip` adds each frame's).
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws recorded so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// Adds draws the vk backend recorded to [`drawn`], so the frame line and
/// the caption count them.
pub(crate) fn add_drawn(n: u64) {
    DRAWN.fetch_add(n, Ordering::Relaxed);
}
