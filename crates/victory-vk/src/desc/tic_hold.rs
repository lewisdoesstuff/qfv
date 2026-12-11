//! vk-w24a (Build 2): an image's card memory outlives the texture headers of
//! its destroyed views (`VICTORY_VK_W24A_TIC_HOLD`, default on where image
//! descriptors are NVIDIA's 4-byte header indices; `=0`: as c3d5ca8e7).
//!
//! **What the graveyard proved** (`desc::grave`, 4K Series X `prologue`,
//! build c3d5ca8e7, runs b1-r4 and b1-r5, exit 86): no heap slot (binding 0
//! or 2, 1.25M slots each, mapped and shadow) held a destroyed view's word;
//! every image word was a live view's. In b1-r5 the faulting image's view
//! had header index 0x6aff, destroyed at 112.53 s with the image; its
//! dedicated memory went back to the driver at 117.71 s; a new view of
//! another image got index 0x6aff at 118.44 s and was written, correctly,
//! into slot 73306; the card then read the *old* image's freed memory at
//! ~122.6 s. In b1-r4 the faulting images' last views' indices had not been
//! reused by any cached view at all, and still the card read their freed
//! block 5 s after it went (10 s after the views). So the card keeps serving
//! a destroyed view's header (its cache, or a header upload the driver
//! queued in some command buffer that runs later) for seconds after the
//! view is gone, and neither the per-bind flush nor Wave 24A's per-batch
//! bind + dispatch (3,111 of them in b1-r5) bounds that. Runs 1867/1868
//! (views never destroyed: no index reuse) and 1321 (empty arena blocks
//! never given back) were clean: a stale header is harmless while the
//! memory it names is still mapped.
//!
//! **The rule.** Every destroyed view's header index is kept with the image
//! it named. Memory going back to the driver (an emptied arena block, a
//! dedicated image's memory, an alias-pool image's own address) waits, past
//! its quarantine, until every index of every image that lived in it has
//! been taken by a later view and [`margin`] has passed since, or [`max_age`]
//! has passed since it was first ready (an index the driver hands to a view
//! we never see: its own, the header flush's, a twin's). A view whose index
//! we cannot read (a recording's twin view) holds its image's memory for
//! [`max_age`]. Over [`cap_bytes`] of held memory the oldest goes first
//! (counted as forced).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle;

/// The header-index bits of an NVIDIA image word.
const TIC_MASK: u64 = 0xF_FFFF;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the hold is on (the switch, and [`enable`] found NVIDIA-style
/// 4-byte image descriptors).
#[inline]
pub fn on() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// `VICTORY_VK_W24A_TIC_HOLD` (default on).
fn switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W24A_TIC_HOLD").map_or(true, |v| v.trim() != "0"))
}

fn env_ms(name: &str, default: u64) -> Duration {
    Duration::from_millis(
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default),
    )
}

/// After an index is taken by a later view, how long the old image's memory
/// still stays (`VICTORY_VK_W24A_HOLD_MARGIN_MS`, default 30000; b1-r5 read
/// it 4.2 s after the reuse).
pub fn margin() -> Duration {
    static D: OnceLock<Duration> = OnceLock::new();
    *D.get_or_init(|| env_ms("VICTORY_VK_W24A_HOLD_MARGIN_MS", 30_000))
}

/// The longest memory is held past its quarantine
/// (`VICTORY_VK_W24A_HOLD_MAX_MS`, default 180000).
pub fn max_age() -> Duration {
    static D: OnceLock<Duration> = OnceLock::new();
    *D.get_or_init(|| env_ms("VICTORY_VK_W24A_HOLD_MAX_MS", 180_000))
}

/// Held memory over this goes back oldest first
/// (`VICTORY_VK_W24A_HOLD_CAP_MB`, default 1024).
pub fn cap_bytes() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("VICTORY_VK_W24A_HOLD_CAP_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024u64)
            << 20
    })
}

/// Turns the hold on for a device whose sampled-image descriptors are
/// `image_desc_bytes` long from vendor `vendor` (NVIDIA, 4 bytes: a header
/// index), unless the switch is off. Called once by the backend.
pub fn enable(vendor: u32, image_desc_bytes: usize) {
    let fits = vendor == 0x10de && image_desc_bytes == 4;
    let on = switch() && fits;
    ENABLED.store(on, Ordering::Relaxed);
    tracing::info!(
        on,
        vendor,
        image_desc_bytes,
        margin_ms = margin().as_millis() as u64,
        max_ms = max_age().as_millis() as u64,
        cap_mb = cap_bytes() >> 20,
        "vk w24a: image memory held until its views' texture headers are reused (VICTORY_VK_W24A_TIC_HOLD)"
    );
}

/// Counters: held now, held MB now, held MB high, released after their
/// indices were reused, released at the age limit, released over the cap,
/// reuses seen, deferrals (a quarantine pass that kept memory).
pub static HELD_NOW: AtomicU64 = AtomicU64::new(0);
pub static HELD_MB_NOW: AtomicU64 = AtomicU64::new(0);
pub static HELD_MB_HIGH: AtomicU64 = AtomicU64::new(0);
pub static RELEASED_REUSED: AtomicU64 = AtomicU64::new(0);
pub static RELEASED_AGED: AtomicU64 = AtomicU64::new(0);
pub static RELEASED_FORCED: AtomicU64 = AtomicU64::new(0);
pub static REUSES: AtomicU64 = AtomicU64::new(0);
pub static TICS_NOW: AtomicU64 = AtomicU64::new(0);

/// One destroyed view's index.
#[derive(Clone, Copy)]
struct Tic {
    image: u64,
    freed: Instant,
    reused: Option<Instant>,
}

/// Memory waiting past its quarantine.
struct Held {
    since: Instant,
    bytes: u64,
    /// When it was last judged (a quarantine pass runs at every arena
    /// alloc and free: judged at most every [`RECHECK`]).
    checked: Instant,
}

/// How often a held key is judged again.
const RECHECK: Duration = Duration::from_millis(250);

#[derive(Default)]
struct Inner {
    /// Views on their way out: view -> (image, word; `None`: unknown).
    leaving: HashMap<u64, (u64, Option<u64>)>,
    /// Freed indices -> the image their header names.
    tics: HashMap<u32, Tic>,
    /// Image -> its freed indices (a list entry whose `tics` record names
    /// another image was reused).
    images: HashMap<u64, Vec<u32>>,
    /// Image -> when a view of it with an index we cannot read went.
    unknown: HashMap<u64, Instant>,
    /// Memory (or alias image) key -> the images that lived in it.
    lived: HashMap<u64, Vec<u64>>,
    /// Keys held past their quarantine, and their bytes in all.
    held: HashMap<u64, Held>,
    held_total: u64,
    /// Calls since the last prune.
    since_prune: u32,
}

fn inner() -> &'static Mutex<Inner> {
    static I: OnceLock<Mutex<Inner>> = OnceLock::new();
    I.get_or_init(|| Mutex::new(Inner::default()))
}

fn lock() -> std::sync::MutexGuard<'static, Inner> {
    inner().lock().unwrap_or_else(|e| e.into_inner())
}

/// A view leaves a cache with descriptor word `word` (`None`: not readable);
/// [`destroyed`] follows when it is destroyed.
pub fn leaving(view: vk::ImageView, image: vk::Image, word: Option<u64>) {
    let mut g = lock();
    if g.leaving.len() >= 1 << 20 {
        g.leaving.clear();
    }
    g.leaving.insert(view.as_raw(), (image.as_raw(), word));
}

/// A view announced by [`leaving`] is destroyed now: its index is free.
pub fn destroyed(view: vk::ImageView) {
    let mut g = lock();
    if let Some((image, word)) = g.leaving.remove(&view.as_raw()) {
        note_freed(&mut g, image, word, Instant::now());
    }
}

/// A view made and destroyed at once (never handed out): its index was
/// taken (a reuse) and is free again, naming `image`.
pub fn made_and_destroyed(image: vk::Image, word: u64) {
    let now = Instant::now();
    let mut g = lock();
    note_born(&mut g, word, now);
    note_freed(&mut g, image.as_raw(), Some(word), now);
}

/// A view was made with descriptor word `word`: an index someone freed is
/// taken again.
pub fn born(word: u64) {
    let now = Instant::now();
    let mut g = lock();
    note_born(&mut g, word, now);
}

fn note_born(g: &mut Inner, word: u64, now: Instant) {
    let t = (word & TIC_MASK) as u32;
    if let Some(r) = g.tics.get_mut(&t)
        && r.reused.is_none()
    {
        r.reused = Some(now);
        REUSES.fetch_add(1, Ordering::Relaxed);
    }
}

fn note_freed(g: &mut Inner, image: u64, word: Option<u64>, now: Instant) {
    match word {
        Some(w) => {
            let t = (w & TIC_MASK) as u32;
            g.tics.insert(
                t,
                Tic {
                    image,
                    freed: now,
                    reused: None,
                },
            );
            g.images.entry(image).or_default().push(t);
        }
        None => {
            g.unknown.insert(image, now);
        }
    }
    g.since_prune += 1;
    if g.since_prune >= 8192 {
        g.since_prune = 0;
        prune(g, now);
    }
    TICS_NOW.store(g.tics.len() as u64, Ordering::Relaxed);
}

/// Whether `image` still has a freed index whose old header may be served
/// (not reused, or reused less than [`margin`] ago), or an unreadable one
/// less than [`max_age`] old.
fn pending(g: &Inner, image: u64, now: Instant) -> bool {
    if g.unknown
        .get(&image)
        .is_some_and(|&t| now.duration_since(t) < max_age())
    {
        return true;
    }
    g.images.get(&image).is_some_and(|list| {
        list.iter().any(|t| {
            g.tics.get(t).is_some_and(|r| {
                r.image == image
                    && now.duration_since(r.freed) < max_age()
                    && r.reused.is_none_or(|u| now.duration_since(u) < margin())
            })
        })
    })
}

/// Drops what can no longer hold anything (indices reused past the margin
/// or older than the age limit, images with none left).
fn prune(g: &mut Inner, now: Instant) {
    let (m, a) = (margin(), max_age());
    g.tics.retain(|_, r| {
        now.duration_since(r.freed) < a && r.reused.is_none_or(|u| now.duration_since(u) < m)
    });
    let Inner {
        tics,
        images,
        unknown,
        lived,
        ..
    } = g;
    images.retain(|img, list| {
        list.retain(|t| tics.get(t).is_some_and(|r| r.image == *img));
        !list.is_empty()
    });
    unknown.retain(|_, t| now.duration_since(*t) < a);
    lived.retain(|_, imgs| {
        imgs.retain(|i| images.contains_key(i) || unknown.contains_key(i));
        !imgs.is_empty()
    });
}

/// The arena retires `image`, which lived in memory `key` (a block's or a
/// dedicated `vkDeviceMemory`, or an alias image's own handle). Called
/// after its views are destroyed.
pub fn lived_in(key: u64, image: vk::Image) {
    let image = image.as_raw();
    let mut g = lock();
    if g.images.contains_key(&image) || g.unknown.contains_key(&image) {
        g.lived.entry(key).or_default().push(image);
    }
}

/// Whether memory `key` (`bytes` long), past its quarantine now, must stay.
/// The first call starts its hold; the answer turns false (and the key is
/// forgotten) once no image that lived in it has a pending index, at the age
/// limit, or when the held bytes are over the cap and this is the oldest.
pub fn keep(key: u64, bytes: u64) -> bool {
    let now = Instant::now();
    let mut g = lock();
    if let Some(h) = g.held.get(&key)
        && now.duration_since(h.checked) < RECHECK
    {
        return true;
    }
    let Some(imgs) = g.lived.get(&key) else {
        return false;
    };
    let any = imgs.iter().any(|&i| pending(&g, i, now));
    let since = match g.held.get_mut(&key) {
        Some(h) => {
            h.checked = now;
            h.since
        }
        None => {
            if !any {
                g.lived.remove(&key);
                return false;
            }
            g.held.insert(
                key,
                Held {
                    since: now,
                    bytes,
                    checked: now,
                },
            );
            g.held_total += bytes;
            now
        }
    };
    let release = if !any {
        RELEASED_REUSED.fetch_add(1, Ordering::Relaxed);
        true
    } else if now.duration_since(since) >= max_age() {
        RELEASED_AGED.fetch_add(1, Ordering::Relaxed);
        true
    } else if g.held_total > cap_bytes()
        && g.held.iter().min_by_key(|(_, h)| h.since).map(|(&k, _)| k) == Some(key)
    {
        RELEASED_FORCED.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    };
    if release {
        if let Some(h) = g.held.remove(&key) {
            g.held_total -= h.bytes;
        }
        g.lived.remove(&key);
    }
    HELD_NOW.store(g.held.len() as u64, Ordering::Relaxed);
    HELD_MB_NOW.store(g.held_total >> 20, Ordering::Relaxed);
    HELD_MB_HIGH.fetch_max(g.held_total >> 20, Ordering::Relaxed);
    !release
}

#[cfg(test)]
pub(crate) fn reset_for_tests() {
    *lock() = Inner::default();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(n: u64) -> vk::ImageView {
        vk::ImageView::from_raw(n)
    }
    fn i(n: u64) -> vk::Image {
        vk::Image::from_raw(n)
    }

    /// Memory is kept while an index of an image that lived in it is not
    /// reused; a reuse starts the margin; memory with no such image goes at
    /// once. (The margin and age are the defaults: 30 s / 180 s, so a
    /// reuse "just now" still holds.)
    #[test]
    fn vk_cpu_w24a_tic_hold_keeps_memory_until_its_headers_are_reused() {
        reset_for_tests();
        // A view of image 7 (index 0x123) goes; the image lived in memory 100.
        leaving(v(1), i(7), Some(0xFFF0_0123));
        destroyed(v(1));
        lived_in(100, i(7));
        assert!(keep(100, 4 << 20), "index 0x123 not reused: kept");
        assert!(keep(100, 4 << 20), "still kept");
        // A later view takes 0x123 (another sampler half): the margin runs.
        born(0x0000_0123);
        assert!(keep(100, 4 << 20), "reused just now: kept for the margin");
        // Memory nothing of ours lived in goes at once.
        assert!(!keep(200, 1 << 20));
        // A twin's unreadable index holds its image for the age limit.
        leaving(v(2), i(8), None);
        destroyed(v(2));
        lived_in(300, i(8));
        assert!(keep(300, 1 << 20));
        // An image whose index was freed and taken in the same breath
        // (made and destroyed) still holds.
        made_and_destroyed(i(9), 0x456);
        lived_in(400, i(9));
        assert!(keep(400, 1 << 20));
        reset_for_tests();
    }
}
