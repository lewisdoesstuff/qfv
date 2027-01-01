//! Volumetric fog / headlight mist bilateral denoiser (`VICTORY_SMOOTH_MIST`,
//! Vulkan backend).
//!
//! The title computes local-light scattering in mist at quarter resolution with
//! a few samples per texel and reconstructs it temporally
//! (`CS_ReconstructRaymarchClassified*`). Under camera motion, history rejects
//! and the coarse sample pattern shows up as blocky/grainy headlight mist.
//! This pass runs a depth-aware bilateral filter (`victory_vk::list::mist`)
//! ahead of temporal reconstruction so mist is smoothed without bleeding across
//! depth edges, while keeping a pre-lamp snapshot (`95233550c259a69e`) so clouds
//! ahead of the sky preserve their fine detail.
//!
//! Adapted for Vulkan from Vertex (`2be29bebb`, GPL-3.0-or-later), derived
//! from LarpSandwich 0.2.2-beta (`1df98d1`, GPL-3.0-or-later: `shaders/mist.hlsl`
//! and `crates/hustler-pc/src/render/mist.rs`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Once};

use ash::vk;
use victory_decode::root::Root;
use victory_vk::backend::Backend;
use victory_vk::list::Recorder;
use victory_vk::list::mist::{self as vk_mist, MistImages};

use super::Held;
use crate::vk_tex::TexImage;

/// `DispatchFacts::mist` tag: not a mist pass.
pub(in crate::vklist) const MIST_NONE: u8 = 0;
/// `CS_GatherRaymarchedLocalLightsClassified31` (`95233550c259a69e`): snapshot
/// pre-lamp light textures at table 1 entries `[12, 10]`.
pub(in crate::vklist) const MIST_KEEP: u8 = 1;
/// Two-light temporal reconstruction (`d9978c76c746d809`): denoise table 1
/// entries `[12, 14]` (with optional glass-pane depth at entry `16`).
pub(in crate::vklist) const MIST_EVEN_TWO: u8 = 2;
/// One-light temporal reconstruction (`982f3cccd5c04294`): denoise table 1
/// entry `[12]`.
pub(in crate::vklist) const MIST_EVEN_ONE: u8 = 3;

const HASH_KEEP: &str = "95233550c259a69e";
const HASH_EVEN_TWO: &str = "d9978c76c746d809";
const HASH_EVEN_ONE: &str = "982f3cccd5c04294";

/// Compute root table index both programs read/write their textures through.
const TABLE: usize = 1;
/// Dwords per descriptor entry in the title's table.
const VIEW: u64 = 8;
/// Table 1 entry for surface depth (`R32G32_SFLOAT`, green = metres).
const DEPTH: u64 = 10;
/// Table 1 entry for glass-pane depth (`R32_SFLOAT`, metres).
const PANES: u64 = 16;
/// Bytes per record in the title's view heap.
const RECORD: u64 = 32;
/// Maximum distinct resolutions cached simultaneously.
const SIZES: usize = 4;

const UNINIT: u32 = u32::MAX;
const NEVER: u64 = u64::MAX;

/// Runtime mode: `0` off, `1` on (default), `2` strong; `UNINIT` before first read.
static MODE: AtomicU32 = AtomicU32::new(UNINIT);
/// Last frame in which `even` ran.
static DONE: AtomicU64 = AtomicU64::new(NEVER);
/// Hit counters for diagnostics and status reporting.
static KEEPS: AtomicU64 = AtomicU64::new(0);
static EVENS: AtomicU64 = AtomicU64::new(0);
static SKIPS: AtomicU64 = AtomicU64::new(0);

/// Parses a `VICTORY_SMOOTH_MIST` value (`0`/`off`, `1`/`on`, `2`/`strong`).
pub(crate) fn parse_mode(raw: &str) -> Option<u32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => Some(0),
        "1" | "on" | "true" => Some(1),
        "2" | "strong" => Some(2),
        _ => None,
    }
}

fn env_mode() -> u32 {
    std::env::var("VICTORY_SMOOTH_MIST")
        .ok()
        .and_then(|v| parse_mode(&v))
        .unwrap_or(1)
}

/// Current smooth-mist mode: `0` = off, `1` = on (default), `2` = strong.
#[inline]
pub fn mode() -> u32 {
    let cur = MODE.load(Relaxed);
    if cur <= 2 {
        return cur;
    }
    let init = env_mode();
    let _ = MODE.compare_exchange(UNINIT, init, Relaxed, Relaxed);
    MODE.load(Relaxed).min(2)
}

/// Updates the smooth-mist mode at runtime (`0` = off, `1` = on, `2` = strong).
#[allow(dead_code)] // Wired by the F1 menu once f1-menu-sync merges.
pub fn set_mode(how: u32) {
    MODE.store(how.min(2), Relaxed);
}

/// Human-readable status for menus and diagnostics.
#[allow(dead_code)] // Wired by the F1 menu once f1-menu-sync merges.
pub fn status() -> String {
    match (mode(), EVENS.load(Relaxed)) {
        (0, _) => "off".to_owned(),
        (_, 0) => "no lamp light in mist yet".to_owned(),
        (2, _) => "strong".to_owned(),
        _ => "on".to_owned(),
    }
}

/// Hit counters: `[keeps, evens, skips]`.
#[allow(dead_code)] // Wired by diagnostics/menu once f1-menu-sync merges.
pub fn counts() -> [u64; 3] {
    [
        KEEPS.load(Relaxed),
        EVENS.load(Relaxed),
        SKIPS.load(Relaxed),
    ]
}

/// Classifies a compute shader hash into one of `MIST_*`.
#[inline]
pub(in crate::vklist) fn step_of(hash: &str) -> u8 {
    if hash.starts_with(HASH_KEEP) {
        MIST_KEEP
    } else if hash.starts_with(HASH_EVEN_TWO) {
        MIST_EVEN_TWO
    } else if hash.starts_with(HASH_EVEN_ONE) {
        MIST_EVEN_ONE
    } else {
        MIST_NONE
    }
}

#[inline]
pub(crate) fn light_format_ok(f: vk::Format) -> bool {
    f == vk::Format::R16G16B16A16_SFLOAT
}

#[inline]
pub(crate) fn depth_format_ok(f: vk::Format) -> bool {
    f == vk::Format::R32G32_SFLOAT
}

#[inline]
pub(crate) fn pane_format_ok(f: vk::Format) -> bool {
    f == vk::Format::R32_SFLOAT
}

/// Cached [`MistImages`] for `extent`.
fn images_of(b: &Backend, extent: [u32; 2]) -> Option<Arc<MistImages>> {
    static CACHE: Mutex<Vec<Arc<MistImages>>> = Mutex::new(Vec::new());
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = cache.iter().find(|m| m.extent == extent) {
        return Some(m.clone());
    }
    if cache.len() >= SIZES {
        let idle = cache.iter().position(|m| Arc::strong_count(m) == 1)?;
        cache.swap_remove(idle);
    }
    let made = Arc::new(
        MistImages::new(b, extent)
            .inspect_err(|why| {
                tracing::warn!(
                    why,
                    width = extent[0],
                    height = extent[1],
                    "smooth_mist: no scratch images"
                );
            })
            .ok()?,
    );
    cache.push(made.clone());
    Some(made)
}

fn view_at(
    roots: &[Root],
    heaps: &[usize; 2],
    table: usize,
    dwords: u64,
) -> Option<crate::descriptor::View> {
    let Some(&Root::Table(t)) = roots.get(table) else {
        return None;
    };
    let at = t.wrapping_add(dwords * 4);
    super::view_table(heaps, t)?;
    super::view_table(heaps, at.wrapping_add(RECORD - 1))?;
    crate::descriptor::view(at)
}

struct ResolvedTex {
    held: Held,
    snap: Arc<TexImage>,
    resource: usize,
    extent: [u32; 2],
}

/// Resolves a flat 2D single-mip single-layer single-sample texture at table 1
/// entry `entry`, checking `format_ok`.
fn resolve_tex(
    roots: &[Root],
    heaps: &[usize; 2],
    entry: u64,
    format_ok: fn(vk::Format) -> bool,
) -> Option<ResolvedTex> {
    let view = view_at(roots, heaps, TABLE, entry * VIEW)?;
    let resource = view.resources()[0];
    let tex = crate::vkdesc::texture_of(&view)?;
    let held = Held::new(&tex);
    let snap = held.snap.clone();
    let d = &snap.desc;
    let flat = d.image_type == vk::ImageType::TYPE_2D
        && d.mips == 1
        && d.layers == 1
        && d.samples == vk::SampleCountFlags::TYPE_1
        && d.extent.width > 0
        && d.extent.height > 0
        && format_ok(snap.format);
    if !flat {
        return None;
    }
    let extent = [d.extent.width, d.extent.height];
    Some(ResolvedTex {
        held,
        snap,
        resource,
        extent,
    })
}

/// Runs the mist keep or even pass ahead of a matching compute dispatch.
///
/// Returns `true` when `record_even` ran and changed the command buffer's
/// compute pipeline / descriptor state (the caller must invalidate `memo[1]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn before(
    b: &'static Backend,
    rec: &mut Recorder,
    roots: &[Root],
    heaps: &[usize; 2],
    alias: &mut crate::vk_alias_own::InList<Arc<TexImage>>,
    holds: &mut Vec<Held>,
    rr_keep: &mut Vec<Arc<dyn std::any::Any + Send + Sync>>,
    step: u8,
) -> bool {
    let cur_mode = mode();
    if cur_mode == 0 {
        return false;
    }
    if !vk_mist::mist_ok(&b.dev) {
        static NO_DEV: Once = Once::new();
        NO_DEV.call_once(|| {
            tracing::warn!(
                "smooth_mist: device lacks push descriptors or RGBA16F storage; disabled"
            );
        });
        SKIPS.fetch_add(1, Relaxed);
        return false;
    }

    let ran = match step {
        MIST_KEEP => run_keep(b, rec, roots, heaps, alias, holds, rr_keep),
        MIST_EVEN_TWO => run_even(
            b,
            rec,
            roots,
            heaps,
            alias,
            holds,
            rr_keep,
            &[12, 14],
            cur_mode,
        ),
        MIST_EVEN_ONE => run_even(b, rec, roots, heaps, alias, holds, rr_keep, &[12], cur_mode),
        _ => return false,
    };

    match ran {
        Some(changed_state) => changed_state,
        None => {
            SKIPS.fetch_add(1, Relaxed);
            static UNEXPECTED: Once = Once::new();
            UNEXPECTED.call_once(|| {
                tracing::info!(
                    step,
                    "smooth_mist: expected mist textures were missing or mismatched; leaving pass untouched"
                );
            });
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_keep(
    b: &'static Backend,
    rec: &mut Recorder,
    roots: &[Root],
    heaps: &[usize; 2],
    alias: &mut crate::vk_alias_own::InList<Arc<TexImage>>,
    holds: &mut Vec<Held>,
    rr_keep: &mut Vec<Arc<dyn std::any::Any + Send + Sync>>,
) -> Option<bool> {
    let one = resolve_tex(roots, heaps, 12, light_format_ok)?;
    let two = resolve_tex(roots, heaps, 10, light_format_ok)?;
    if one.extent != two.extent {
        return None;
    }
    let extent = one.extent;
    let mist = images_of(b, extent)?;

    if one.resource != 0 {
        super::alias_read_note(alias, holds, one.resource);
    }
    if two.resource != 0 {
        super::alias_read_note(alias, holds, two.resource);
    }
    let imgs = [one.snap.image, two.snap.image];
    rec.external_rt(|cb| {
        vk_mist::record_keep(&b.dev, cb, &mist, imgs);
    })?;

    mist.kept.store(crate::frame::current(), Relaxed);
    holds.push(one.held);
    holds.push(two.held);
    rr_keep.push(mist);

    if KEEPS.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            width = extent[0],
            height = extent[1],
            mode = mode(),
            "smooth_mist: first pre-lamp snapshot kept"
        );
    }
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn run_even(
    b: &'static Backend,
    rec: &mut Recorder,
    roots: &[Root],
    heaps: &[usize; 2],
    alias: &mut crate::vk_alias_own::InList<Arc<TexImage>>,
    holds: &mut Vec<Held>,
    rr_keep: &mut Vec<Arc<dyn std::any::Any + Send + Sync>>,
    entries: &[u64],
    cur_mode: u32,
) -> Option<bool> {
    let depth = resolve_tex(roots, heaps, DEPTH, depth_format_ok)?;
    let extent = depth.extent;

    let mut lights = Vec::with_capacity(entries.len());
    for &e in entries {
        let t = resolve_tex(roots, heaps, e, light_format_ok)?;
        if t.extent != extent {
            return None;
        }
        lights.push(t);
    }

    let panes = if lights.len() > 1 {
        resolve_tex(roots, heaps, PANES, pane_format_ok).filter(|t| t.extent == extent)
    } else {
        None
    };

    let depth_view = crate::streamline::record::view(
        b,
        &depth.snap,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED,
    )
    .ok()?;
    let mut light_views = Vec::with_capacity(lights.len());
    for l in &lights {
        let v = crate::streamline::record::view(
            b,
            &l.snap,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::SAMPLED,
        )
        .ok()?;
        light_views.push(v);
    }
    let pane_view = match &panes {
        Some(p) => crate::streamline::record::view(
            b,
            &p.snap,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::SAMPLED,
        )
        .ok(),
        None => None,
    };

    let mist = images_of(b, extent)?;
    let frame = crate::frame::current();
    if DONE.swap(frame, Relaxed) == frame {
        return Some(false);
    }

    let strong = cur_mode == 2;
    let has_before = mist.has_before(frame);

    if depth.resource != 0 {
        super::alias_read_note(alias, holds, depth.resource);
    }
    for l in &lights {
        if l.resource != 0 {
            super::alias_read_note(alias, holds, l.resource);
        }
    }
    if let Some(p) = &panes
        && p.resource != 0
    {
        super::alias_read_note(alias, holds, p.resource);
    }

    let light_imgs: Vec<vk::Image> = lights.iter().map(|l| l.snap.image).collect();
    let recorded = rec.external_foreign_tagged(victory_vk::list::card_time::MIST, |cb| {
        vk_mist::record_even(
            &b.dev,
            cb,
            &mist,
            &light_imgs,
            &light_views,
            depth_view,
            pane_view,
            strong,
            has_before,
        )
    })?;
    if !recorded {
        return None;
    }

    holds.push(depth.held);
    for l in lights {
        holds.push(l.held);
    }
    if let Some(p) = panes {
        holds.push(p.held);
    }
    rr_keep.push(mist);

    if EVENS.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            width = extent[0],
            height = extent[1],
            lights = light_imgs.len(),
            panes = pane_view.is_some(),
            before = has_before,
            mode = cur_mode,
            "smooth_mist: first bilateral mist pass recorded"
        );
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_of_matches_only_the_three_mist_programs() {
        assert_eq!(step_of("95233550c259a69e"), MIST_KEEP);
        assert_eq!(step_of("95233550c259a69e_extra"), MIST_KEEP);
        assert_eq!(step_of("d9978c76c746d809"), MIST_EVEN_TWO);
        assert_eq!(step_of("982f3cccd5c04294"), MIST_EVEN_ONE);
        assert_eq!(step_of("71883e40620a567a"), MIST_NONE);
        assert_eq!(step_of(""), MIST_NONE);
    }

    #[test]
    fn parse_mode_handles_all_aliases() {
        assert_eq!(parse_mode("0"), Some(0));
        assert_eq!(parse_mode("off"), Some(0));
        assert_eq!(parse_mode("OFF"), Some(0));
        assert_eq!(parse_mode("false"), Some(0));
        assert_eq!(parse_mode("1"), Some(1));
        assert_eq!(parse_mode("on"), Some(1));
        assert_eq!(parse_mode("true"), Some(1));
        assert_eq!(parse_mode("2"), Some(2));
        assert_eq!(parse_mode("strong"), Some(2));
        assert_eq!(parse_mode(" STRONG "), Some(2));
        assert_eq!(parse_mode("3"), None);
        assert_eq!(parse_mode("bogus"), None);
    }

    #[test]
    fn format_checks_match_expected_vulkan_formats() {
        assert!(light_format_ok(vk::Format::R16G16B16A16_SFLOAT));
        assert!(!light_format_ok(vk::Format::R8G8B8A8_UNORM));
        assert!(depth_format_ok(vk::Format::R32G32_SFLOAT));
        assert!(!depth_format_ok(vk::Format::R32_SFLOAT));
        assert!(pane_format_ok(vk::Format::R32_SFLOAT));
        assert!(!pane_format_ok(vk::Format::R32G32_SFLOAT));
    }
}
