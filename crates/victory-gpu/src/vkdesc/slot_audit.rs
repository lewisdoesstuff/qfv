//! `VICTORY_VK_SLOT_AUDIT=1` (diagnostic, default off; vk-fix-mottled-tex
//! 12-09): every few seconds a background thread checks the view heap's
//! image array (binding 2, what the shaders sample) against what we think
//! it holds, reading the **mapped heap** (what the card reads), not only the
//! shadow.
//!
//! vk-fix-slot-audit (12-09): each slot's facts (its reverse-map entry, the
//! heap and shadow words, its view-index entry) are read **together, under
//! the slot's reverse-map shard lock**, the lock every image writer holds
//! across its note and store. Run 1822's first audit read the map shard by
//! shard and the heap 100-300 ms later, so slots of the title's per-frame
//! descriptor rings that changed in between showed as "wrong" (ping-pong
//! pairs such as textures 1380/1381 crossed) or "untracked". The classes:
//!
//! - **diverged**: the heap word differs from the shadow;
//! - **wrong**: a tracked slot's heap word is no live view of the image the
//!   reverse map names (or it names none);
//! - **not current**: a tracked slot names an image that is neither its
//!   texture's current image nor one of its depth twins (1822's 316 were the
//!   twins: an unordered view of a depth texture names its colour twin);
//! - **untracked**: a slot with no reverse-map entry holds a non-null
//!   descriptor (harmless while the view index has it: the image's retire
//!   nulls it, but no repoint moves it);
//! - **unindexed**: the slot holds a live view of an image the view index
//!   does not list it under. **Dangerous**: that image's retire will not null
//!   it, and the card reads the destroyed image afterwards (device lost);
//! - **dangling**: the slot holds a descriptor of no live view (one the view
//!   cache forgot, which names a destroyed image, or nothing we know).
//!
//! A mismatch seen in two rounds in a row (same slot, same descriptor) is
//! persistent and logged with what the descriptor is. Transient mismatches
//! (a writer outside the shard lock: the nulls of a retire, a buffer write's
//! clear of binding 2) are counted only.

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
pub(super) enum Class {
    /// Heap word differs from the shadow.
    Diverged,
    /// A tracked slot's heap word is no live view of its image.
    Wrong,
    /// A tracked slot names an image that is not its texture's current one
    /// or a twin of it (or a texture that is gone).
    NotCurrent,
    /// An untracked slot holds a non-null descriptor.
    Untracked,
    /// The slot holds a live view of an image the view index does not list
    /// it under: that image's retire would leave it.
    Unindexed,
    /// The slot holds a descriptor of no live view.
    Dangling,
}

/// One slot's facts, read under its reverse-map shard lock.
#[derive(Clone, Copy, Debug)]
pub(super) struct Snap {
    pub slot: u32,
    /// The reverse map's entry: key, texture id, image.
    pub entry: Option<(TexKey, u64, Option<vk::Image>)>,
    pub mapped: u64,
    pub shadow: u64,
    /// The image the view index lists the slot under.
    pub indexed: Option<vk::Image>,
}

/// What the classes are judged against: the live views (word -> image,
/// image -> its words), each texture's current image and twins, and the
/// image array's nulls.
pub(super) struct Books<'a> {
    pub live: &'a HashMap<u64, vk::Image>,
    pub words_of: &'a HashMap<vk::Image, Vec<u64>>,
    /// Texture id -> (current image, twin images); `None`: gone.
    pub current: &'a HashMap<u64, Option<(vk::Image, Vec<vk::Image>)>>,
    pub nulls: [u64; 2],
}

/// The classes `s` falls in (pure: the tests' entry point).
pub(super) fn classify(s: &Snap, k: &Books<'_>) -> Vec<Class> {
    let is_null = |w: u64| w == 0 || k.nulls.contains(&w);
    let mut out = Vec::new();
    if s.mapped != s.shadow {
        out.push(Class::Diverged);
    }
    if is_null(s.mapped) {
        return out;
    }
    match s.entry {
        Some((_, tid, Some(img))) => {
            if !k.words_of.get(&img).is_some_and(|w| w.contains(&s.mapped)) {
                out.push(Class::Wrong);
            }
            let ok = match k.current.get(&tid) {
                Some(Some((cur, twins))) => *cur == img || twins.contains(&img),
                _ => false,
            };
            if !ok {
                out.push(Class::NotCurrent);
            }
        }
        // A tracked slot waiting for its texture holds a null.
        Some((_, _, None)) => out.push(Class::Wrong),
        None => out.push(Class::Untracked),
    }
    match k.live.get(&s.mapped) {
        Some(img) if s.indexed != Some(*img) => out.push(Class::Unindexed),
        Some(_) => {}
        None => out.push(Class::Dangling),
    }
    out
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

/// The slots worth a look, each read under its shard lock: every slot with
/// a reverse-map entry or a non-null shadow word.
fn snaps(b: &Backend, is_null: impl Fn(u64) -> bool) -> Vec<Snap> {
    let slots = b.heap.slots.min(TITLE_SLOTS);
    let mut out = Vec::new();
    for slot in 0..slots {
        let Some(shadow0) = b.heap.image_slot_shadow_word(slot) else {
            break;
        };
        if is_null(shadow0) && !rev_maybe_present(slot) {
            continue;
        }
        let rev = rev_slot(slot);
        let entry = rev
            .by_slot
            .get(&slot)
            .map(|n| (n.key, n.texture_id, n.image));
        let (Some(mapped), Some(shadow)) = (
            b.heap.image_slot_mapped(slot),
            b.heap.image_slot_shadow_word(slot),
        ) else {
            continue;
        };
        // Rev -> index, the writers' order.
        let indexed = b.views.slot_image(slot).map(|(i, _)| i);
        drop(rev);
        if entry.is_none() && is_null(mapped) && is_null(shadow) {
            continue;
        }
        out.push(Snap {
            slot,
            entry,
            mapped,
            shadow,
            indexed,
        });
    }
    out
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
    let snaps = snaps(b, is_null);
    // The textures' current images and twins (by texture id), with no lock
    // of the reverse map held.
    let mut images: HashMap<vk::Image, (u64, u32)> = HashMap::new();
    let mut current: HashMap<u64, Option<(vk::Image, Vec<vk::Image>)>> = HashMap::new();
    // WP-M28: textures a live slot names that are stale (their title writes
    // go unseen until a 0 -> 1 naming, which a slot that stays never makes).
    let mut stale_named: Vec<(u64, TexKey, (bool, bool, bool, u32, bool), String)> = Vec::new();
    let mut held_small_named = 0u64;
    let table = crate::vk_tex::global();
    let mut tracked = 0usize;
    for s in &snaps {
        let Some((key, tid, _)) = s.entry else {
            continue;
        };
        tracked += 1;
        current.entry(tid).or_insert_with(|| {
            let t = u32::try_from(tid)
                .ok()
                .and_then(|id| table.by_id(victory_mem::TextureId(id)))?;
            let img = t.current_image();
            images.insert(img, (tid, t.first_level()));
            let twins: Vec<vk::Image> =
                t.twin().map(|tw| tw.images().collect()).unwrap_or_default();
            let st = t.stale_state();
            if st.4 {
                held_small_named += 1;
            }
            if st.0 {
                let d = &t.texture().desc;
                stale_named.push((
                    tid,
                    key,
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
            Some((img, twins))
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
    let books = Books {
        live: &live,
        words_of: &words_of,
        current: &current,
        nulls,
    };
    let mut counts: HashMap<Class, (u64, u64)> = HashMap::new();
    let mut said: HashMap<Class, usize> = HashMap::new();
    for s in &snaps {
        for class in classify(s, &books) {
            found.insert((class, s.slot, s.mapped));
            let persistent = prev.contains(&(class, s.slot, s.mapped));
            let c = counts.entry(class).or_default();
            c.0 += 1;
            if !persistent {
                continue;
            }
            c.1 += 1;
            let n = said.entry(class).or_default();
            if *n >= EXAMPLES {
                continue;
            }
            *n += 1;
            let heap = owner(s.mapped, stride, &live, &images);
            let named = match s.entry {
                Some((key, tid, img)) => format!(
                    "texture {tid} key {key:?} on image {} (current {:?})",
                    img.map_or("none".into(), |i| format!("{:#x}", vk::Handle::as_raw(i))),
                    current
                        .get(&tid)
                        .and_then(|o| o.as_ref())
                        .map(|(c, _)| format!("{:#x}", vk::Handle::as_raw(*c)))
                ),
                None => "no reverse-map entry".into(),
            };
            let indexed = s
                .indexed
                .map_or("none".into(), |i| format!("{:#x}", vk::Handle::as_raw(i)));
            tracing::warn!(
                class = ?class,
                slot = s.slot,
                word = format_args!("{:#x}", s.mapped),
                shadow = format_args!("{:#x}", s.shadow),
                "vk slot audit: {named}; heap holds {heap}; index lists it under {indexed}"
            );
        }
    }
    let c = |k: Class| counts.get(&k).copied().unwrap_or_default();
    let pc = |k: Class| format!("{}/{}", c(k).1, c(k).0);
    tracing::info!(
        tracked,
        looked = snaps.len(),
        views = live.len(),
        ms = t0.elapsed().as_millis() as u64,
        diverged = %pc(Class::Diverged),
        wrong = %pc(Class::Wrong),
        not_current = %pc(Class::NotCurrent),
        untracked = %pc(Class::Untracked),
        unindexed = %pc(Class::Unindexed),
        dangling = %pc(Class::Dangling),
        copy_dying = COPY_DYING.load(Relaxed),
        stale_named = stale_named.len(),
        held_small_named,
        "vk slot audit (persistent/seen)"
    );
    found
}
