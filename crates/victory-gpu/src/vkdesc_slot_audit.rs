//! `VICTORY_VK_SLOT_AUDIT=1` (diagnostic, default off; vk-fix-mottled-tex
//! 12-09): every few seconds a background thread checks the view heap's
//! image array (binding 2, what the shaders sample) against what we think
//! it holds, reading the **mapped heap** (what the card reads), not only the
//! shadow:
//!
//! - **tracked** slots (the reverse map names a texture and an image): the
//!   heap's descriptor must be one of the view cache's views of that image,
//!   the shadow must equal the heap, and the image should be the texture's
//!   current one;
//! - **untracked** slots (no reverse-map entry): the image array must hold a
//!   null (or zero).
//!
//! A mismatch seen in two rounds in a row (same slot, same descriptor) is
//! persistent and logged with what the descriptor is: a live view of which
//! image, a view forgotten how long ago and of which image (the cache's
//! graveyard), or nothing we know. Transient mismatches (a write between the
//! snapshot and the read) are counted only.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use super::*;

const PERIOD: Duration = Duration::from_secs(3);
/// Details logged per class and round.
const EXAMPLES: usize = 6;

/// Starts the audit thread once (no-op unless the switch is on).
pub(super) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !victory_vk::desc::cache::slot_audit_on() {
        return;
    }
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("vk-slot-audit".into())
            .spawn(|| {
                let mut prev = HashSet::new();
                loop {
                    std::thread::sleep(PERIOD);
                    if let Some(b) = active() {
                        prev = round(b, &prev);
                    }
                }
            });
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Class {
    /// Heap word differs from the shadow.
    Diverged,
    /// A tracked slot's heap word is no live view of its image.
    Wrong,
    /// A tracked slot names an image that is not its texture's current one
    /// (or a texture that is gone).
    NotCurrent,
    /// An untracked slot holds a non-null descriptor.
    Untracked,
}

/// What a descriptor word is.
fn owner(
    word: u64,
    stride: u64,
    live: &HashMap<u64, vk::Image>,
    images: &HashMap<vk::Image, (u64, u32)>,
) -> String {
    if let Some(img) = live.get(&word) {
        let raw = vk::Handle::as_raw(*img);
        return match images.get(img) {
            Some((tid, first)) => {
                format!("live view of {raw:#x} (current image of texture {tid}, first {first})")
            }
            None => format!("live view of {raw:#x} (no texture's current image)"),
        };
    }
    match victory_vk::desc::cache::graveyard(word, stride) {
        Some(g) => format!(
            "DANGLING: view forgotten {} ms ago, of image {:#x}",
            g.at.elapsed().as_millis(),
            vk::Handle::as_raw(g.image)
        ),
        None => "unknown descriptor".into(),
    }
}

/// One round; returns this round's findings (the next round's `prev`).
fn round(b: &Backend, prev: &HashSet<(Class, u32, u64)>) -> HashSet<(Class, u32, u64)> {
    let t0 = Instant::now();
    let mut found = HashSet::new();
    let Some((stride, nulls)) = b.heap.image_array_words() else {
        return found;
    };
    let is_null = |w: u64| w == 0 || nulls.contains(&w);
    // The view cache: descriptor word -> image, image -> its words.
    let mut live: HashMap<u64, vk::Image> = HashMap::new();
    let mut words_of: HashMap<vk::Image, Vec<u64>> = HashMap::new();
    b.views.for_each_view(|img, bytes| {
        if let Some(w) = victory_vk::desc::heap::desc_word(bytes, stride) {
            live.insert(w, img);
            words_of.entry(img).or_default().push(w);
        }
    });
    // The reverse map, copied out shard by shard.
    let mut tracked: Vec<(u32, TexKey, u64, Option<vk::Image>)> = Vec::new();
    for s in rev_shards() {
        let rev = s.lock().unwrap_or_else(|e| e.into_inner());
        for (slot, n) in rev.by_slot.slots.iter().zip(rev.by_slot.entries.iter()) {
            tracked.push((*slot, n.key, n.texture_id, n.image));
        }
    }
    let tracked_set: HashSet<u32> = tracked.iter().map(|t| t.0).collect();
    // The textures' current images (by texture id), for the owner lookups.
    let mut images: HashMap<vk::Image, (u64, u32)> = HashMap::new();
    let mut current: HashMap<u64, Option<vk::Image>> = HashMap::new();
    // WP-M28: textures a live slot names that are stale (their title writes
    // go unseen until a 0 -> 1 naming, which a slot that stays never makes).
    let mut stale_named: Vec<(u64, TexKey, (bool, bool, bool, u32, bool), String)> = Vec::new();
    let mut held_small_named = 0u64;
    let table = crate::vk_tex::global();
    for (_, key, tid, _) in &tracked {
        current.entry(*tid).or_insert_with(|| {
            let t = u32::try_from(*tid)
                .ok()
                .and_then(|id| table.by_id(victory_mem::TextureId(id)))?;
            let img = t.current_image();
            images.insert(img, (*tid, t.first_level()));
            let st = t.stale_state();
            if st.4 {
                held_small_named += 1;
            }
            if st.0 {
                let d = &t.texture().desc;
                stale_named.push((
                    *tid,
                    *key,
                    st,
                    format!(
                        "{}x{}x{} mips {} dxgi {} first {}",
                        d.extent.width,
                        d.extent.height,
                        d.extent.depth,
                        d.mips,
                        d.dxgi,
                        t.first_level()
                    ),
                ));
            }
            Some(img)
        });
    }
    for (tid, key, st, shape) in stale_named.iter().take(EXAMPLES) {
        tracing::warn!(
            "vk slot audit: STALE texture {tid} key {key:?} ({shape}) is named by a live slot: superseded {} unslotted {} reuploads {} held_small {}",
            st.1,
            st.2,
            st.3,
            st.4
        );
    }
    let mut counts: HashMap<Class, (u64, u64)> = HashMap::new();
    let mut said: HashMap<Class, usize> = HashMap::new();
    let mut note = |class: Class, slot: u32, word: u64, detail: &dyn Fn() -> String| {
        found.insert((class, slot, word));
        let persistent = prev.contains(&(class, slot, word));
        let c = counts.entry(class).or_default();
        c.0 += 1;
        if persistent {
            c.1 += 1;
            let n = said.entry(class).or_default();
            if *n < EXAMPLES {
                *n += 1;
                tracing::warn!(class = ?class, slot, word = format_args!("{word:#x}"), "{}", detail());
            }
        }
    };
    for (slot, key, tid, img) in &tracked {
        let (Some(mapped), Some(shadow)) = (
            b.heap.image_slot_mapped(*slot),
            b.heap.image_slot_shadow_word(*slot),
        ) else {
            continue;
        };
        if mapped != shadow {
            note(Class::Diverged, *slot, mapped, &|| {
                format!(
                    "vk slot audit: heap {mapped:#x} != shadow {shadow:#x}; texture {tid} key {key:?}; heap is {}; shadow is {}",
                    owner(mapped, stride, &live, &images),
                    owner(shadow, stride, &live, &images)
                )
            });
        }
        let Some(img) = img else { continue };
        if is_null(mapped) {
            continue;
        }
        let ok = words_of.get(img).is_some_and(|w| w.contains(&mapped));
        if !ok {
            note(Class::Wrong, *slot, mapped, &|| {
                format!(
                    "vk slot audit: tracked slot of texture {tid} key {key:?} on image {:#x} holds {}",
                    vk::Handle::as_raw(*img),
                    owner(mapped, stride, &live, &images)
                )
            });
        }
        let cur = current.get(tid).copied().flatten();
        if cur != Some(*img) {
            note(Class::NotCurrent, *slot, mapped, &|| {
                format!(
                    "vk slot audit: slot names image {:#x} of texture {tid} key {key:?}, whose current image is {:?}; heap holds {}",
                    vk::Handle::as_raw(*img),
                    cur.map(|c| format!("{:#x}", vk::Handle::as_raw(c))),
                    owner(mapped, stride, &live, &images)
                )
            });
        }
    }
    let slots = b.heap.slots.min(TITLE_SLOTS);
    for slot in 0..slots {
        if tracked_set.contains(&slot) {
            continue;
        }
        let Some(shadow) = b.heap.image_slot_shadow_word(slot) else {
            break;
        };
        if is_null(shadow) {
            continue;
        }
        let mapped = b.heap.image_slot_mapped(slot).unwrap_or(shadow);
        note(Class::Untracked, slot, mapped, &|| {
            format!(
                "vk slot audit: untracked slot holds {} (shadow {shadow:#x})",
                owner(mapped, stride, &live, &images)
            )
        });
    }
    let c = |k: Class| counts.get(&k).copied().unwrap_or_default();
    tracing::info!(
        tracked = tracked.len(),
        views = live.len(),
        ms = t0.elapsed().as_millis() as u64,
        diverged = format_args!("{}/{}", c(Class::Diverged).1, c(Class::Diverged).0),
        wrong = format_args!("{}/{}", c(Class::Wrong).1, c(Class::Wrong).0),
        not_current = format_args!("{}/{}", c(Class::NotCurrent).1, c(Class::NotCurrent).0),
        untracked = format_args!("{}/{}", c(Class::Untracked).1, c(Class::Untracked).0),
        stale_named = stale_named.len(),
        held_small_named,
        "vk slot audit (persistent/seen)"
    );
    found
}
