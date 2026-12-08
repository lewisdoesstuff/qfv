//! The alias watch (12-03, run 1159's loading-screen flicker: each presented
//! frame carries at most one layer). `VICTORY_VK_ALIAS_WATCH=<ids>` (engine
//! texture ids, comma-separated, e.g. `1703`; unset: off) lists, for each
//! watched texture, every live texture whose title range overlaps it, and
//! how many 64 KiB physical pages they share (class B pages through the
//! engine's page table). This is the question "do the title's layers alias
//! one memory that vk made into separate images?".
//!
//! - **Range:** the source's live subresources. A texture with no source (a
//!   render target) uses the target the flip diagnostics noted for it (its
//!   title address and level 0's bytes; marked `target`).
//! - **Writes:** draws into it, clears of it, copies into it, and the frame
//!   each kind was last recorded in (`vklist::flip::writes_detail`).
//! - **Sampled:** the residency policy's last use stamp (`last_uses`; only
//!   kept with residency on).
//! - **When:** at the presents of capture frames and every
//!   `VICTORY_VK_ALIAS_WATCH_EVERY` frames (300; 0: capture frames only), on
//!   a thread of its own, one listing at a time (a pass reads every live
//!   texture). At most 48 overlapping textures per watched one are listed.

use super::*;
use std::sync::atomic::AtomicBool;

/// The 64 KiB page the physical comparison works in.
const PAGE: u64 = 1 << 16;
/// At most this many pages of one range are resolved (a larger range is
/// compared on its first pages only; the line says so).
const MAX_PAGES: u64 = 4096;
/// At most this many overlapping textures are listed per watched one.
const MAX_LISTED: usize = 48;

/// The watched ids, from `VICTORY_VK_ALIAS_WATCH` (read once).
fn watched() -> &'static [u64] {
    static W: OnceLock<Vec<u64>> = OnceLock::new();
    W.get_or_init(|| parse_ids(std::env::var("VICTORY_VK_ALIAS_WATCH").ok().as_deref()))
}

/// Whether `VICTORY_VK_ALIAS_WATCH` is active (at least one watched texture id).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !watched().is_empty())
}

/// `"1703, 12,x"` → `[1703, 12]` (what does not parse is left out).
pub(super) fn parse_ids(v: Option<&str>) -> Vec<u64> {
    v.map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default()
}

/// `VICTORY_VK_ALIAS_WATCH_EVERY` (300; 0: capture frames only).
fn every() -> u64 {
    static E: OnceLock<u64> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var("VICTORY_VK_ALIAS_WATCH_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(300)
    })
}

/// Whether the present of `frame` lists.
pub(super) fn due(frame: u64, every: u64, capture: bool) -> bool {
    capture || (every != 0 && frame != 0 && frame % every == 0)
}

/// Whether `[a0, a1)` and `[b0, b1)` share a byte.
pub(super) fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The present of `frame` (flip.rs): lists if the watch is on and due.
pub(crate) fn alias_watch_tick(frame: u64) {
    if watched().is_empty() || !due(frame, every(), crate::capture::wanted(frame)) {
        return;
    }
    static BUSY: AtomicBool = AtomicBool::new(false);
    if BUSY.swap(true, Relaxed) {
        return;
    }
    let t = global().clone();
    let spawned = std::thread::Builder::new()
        .name("vk-alias-watch".into())
        .spawn(move || {
            list(&t, frame);
            BUSY.store(false, Relaxed);
        });
    if spawned.is_err() {
        BUSY.store(false, Relaxed);
    }
}

/// A texture's title range and where it came from.
#[derive(Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    /// From the flip diagnostics' target (no source).
    target: bool,
}

fn span_of(a: &VkTexture) -> Option<Span> {
    let image = a.texture();
    if let Some(src) = &image.desc.source {
        let live = || src.subresources.iter().filter(|s| s.1 > 0);
        let start = live().map(|s| s.0).min()?;
        let end = live().map(|s| s.0 + s.1).max()?;
        return Some(Span {
            start: src.address + start,
            end: src.address + end,
            target: false,
        });
    }
    let (target, _, _) = crate::vklist::flip::writes_detail(a.id())?;
    let g = target?;
    if g.address == 0 {
        return None;
    }
    let bytes = victory_vk::fmt::from_dxgi(g.dxgi).map_or(0, |f| {
        victory_vk::fmt::level_bytes(&f, g.extent.0, g.extent.1, 1)
    });
    Some(Span {
        start: g.address,
        end: g.address + bytes.max(1),
        target: true,
    })
}

/// The physical pages under `s` (class B only; others have none), the
/// first [`MAX_PAGES`].
fn phys_pages(s: Span) -> BTreeSet<victory_mem::PhysPage> {
    let mut out = BTreeSet::new();
    let Some(b) = crate::backend::vk() else {
        return out;
    };
    let first = s.start & !(PAGE - 1);
    let mut va = first;
    while va < s.end && (va - first) / PAGE < MAX_PAGES {
        if let Some(p) = b.engine.pages.phys_at(va) {
            out.insert(p);
        }
        va += PAGE;
    }
    out
}

fn list(t: &Textures, frame: u64) {
    let live: Vec<Arc<VkTexture>> = {
        let table = lock(&t.table);
        table
            .slots
            .values()
            .filter_map(|s| match s {
                Slot::Ready(a) => Some(a.clone()),
                Slot::Creating(_) => None,
            })
            .collect()
    };
    let spans: Vec<Option<Span>> = live.iter().map(|a| span_of(a)).collect();
    let card = t.card.get();
    for &want in watched() {
        let Some(w) = live.iter().position(|a| a.id() == want) else {
            tracing::info!("alias watch frame {frame}: t{want} is not live");
            continue;
        };
        let Some(ws) = spans[w] else {
            tracing::info!(
                "alias watch frame {frame}: t{want} has no title range (no source, no target noted)"
            );
            continue;
        };
        let wphys = phys_pages(ws);
        let mut hits: Vec<usize> = (0..live.len())
            .filter(|&i| {
                i != w && spans[i].is_some_and(|s| overlaps((s.start, s.end), (ws.start, ws.end)))
            })
            .collect();
        hits.sort_by_key(|&i| spans[i].map_or(0, |s| s.start));
        tracing::info!(
            "alias watch frame {frame}: {} | {} overlapping live textures{}",
            describe(card, &live[w], ws, &wphys, &wphys),
            hits.len(),
            if hits.len() > MAX_LISTED {
                format!(" (first {MAX_LISTED} listed)")
            } else {
                String::new()
            }
        );
        for &i in hits.iter().take(MAX_LISTED) {
            let s = spans[i].expect("filtered");
            let phys = phys_pages(s);
            tracing::info!(
                "alias watch frame {frame}:   {}",
                describe(card, &live[i], s, &phys, &wphys)
            );
        }
    }
}

/// One texture's line: id, key, format, shape, usage, range, the physical
/// pages it shares with the watched one, writes and their last frames, the
/// last sampled stamp.
fn describe(
    card: Option<&Arc<dyn TexCard>>,
    a: &VkTexture,
    s: Span,
    phys: &BTreeSet<victory_mem::PhysPage>,
    watched_phys: &BTreeSet<victory_mem::PhysPage>,
) -> String {
    let image = a.texture();
    let d = &image.desc;
    let shared = phys.intersection(watched_phys).count();
    let capped = (s.end - s.start).div_ceil(PAGE) > MAX_PAGES;
    let (writes, last) =
        crate::vklist::flip::writes_detail(a.id()).map_or(([0; 3], [0; 3]), |(_, n, f)| (n, f));
    let sampled = card
        .and_then(|c| {
            c.policy()
                .last_uses(&[a.texture_id()])
                .first()
                .copied()
                .flatten()
        })
        .map_or("never".to_string(), |u| u.to_string());
    format!(
        "t{} key {:?} dxgi {} {}x{}x{} mips {} layers {} usage {:#x} range {:#x}..{:#x} ({}) {} \
         phys {} pages, {} shared with the watched{} | draws/clears/copies {:?} last frames {:?} | last sampled {} | superseded {} stale {}",
        a.id(),
        a.key(),
        d.dxgi,
        d.extent.width,
        d.extent.height,
        d.extent.depth,
        d.mips,
        d.layers,
        d.usage.as_raw(),
        s.start,
        s.end,
        if s.target { "target" } else { "source" },
        a.source_class().name(),
        phys.len(),
        shared,
        if capped { " (first 4096 pages)" } else { "" },
        writes,
        last,
        sampled,
        a.superseded(),
        a.is_stale(),
    )
}
