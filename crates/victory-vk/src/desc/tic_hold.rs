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
//!
//! **W35 (`VICTORY_VK_W35_VRAM_FIX`, default on; `=0`: as 6410a945d).** The
//! intro cinematic -> prologue log (12-12, `victory-previous.log`) sat at
//! 16,097 MB used of a 14,839 MB budget for 2.5 min with 1,851 MB of dead
//! title image memory held here (352 keys, `freed_forced=0` though the cap
//! is 1 GiB), and the second session stopped forcing at 10 releases with
//! 1,231 MB held. Three faults, all fixed under the switch:
//! - **Ghosts.** [`prune`] drops `lived[key]` once its images' indices are
//!   reused past the margin (or aged); a key still in `held` then went back
//!   through [`keep`]'s "nothing lived here" answer without leaving `held`.
//!   That ghost was never judged again, stayed the oldest, and the cap's
//!   "release only the oldest" never matched a live key: no forced release
//!   for the rest of the session, and its bytes stayed in `held_total`.
//!   Now [`keep`] forgets such a key, and [`plan`] drops any held key the
//!   arena no longer quarantines.
//! - **No judging while the title idles.** The arena judged its quarantine
//!   only inside `alloc`/`free`: at the post-cutscene hold screen (95 draws
//!   a frame, no texture made or released for minutes) nothing was judged,
//!   not even at the age limit. The arena's idle tick (`image_arena::
//!   idle_tick`, every 250 ms off the flip's retire) now judges it.
//! - **Blind to the budget.** Over the residency high mark, [`plan`] marks
//!   the oldest held memory that has been held at least [`min_hold`] (30 s by
//!   default: past the 5 s quarantine, so 35 s or more after its views went;
//!   the graveyard saw the card read freed memory at most ~10 s after the
//!   views) until the excess over the low mark is covered; [`keep`] lets
//!   marked memory go. The cap's forced release is marked the same way,
//!   oldest first, so it no longer depends on which key is judged when.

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
/// (`VICTORY_VK_W24A_HOLD_CAP_MB`, default 1024; 192 on tight-VRAM cards).
pub fn cap_bytes() -> u64 {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_W24A_HOLD_CAP_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    let default_mb = if crate::mem::tight_vram() { 192 } else { 1024 };
    env.unwrap_or(default_mb) << 20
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

/// `VICTORY_VK_W35_VRAM_FIX` (default on; `=0`: the hold as 6410a945d, and
/// no idle tick in the image arena). Module doc, "W35".
pub fn w35_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W35_VRAM_FIX").map_or(true, |v| v.trim() != "0"))
}

/// W35: the least time memory is held past its quarantine before the budget
/// may take it (`VICTORY_VK_W35_MIN_HOLD_MS`, default 30000; 12000 on
/// tight-VRAM cards, still 17 s after views went vs ~10 s max seen).
pub fn min_hold() -> Duration {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("VICTORY_VK_W35_MIN_HOLD_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    let default_ms = if crate::mem::tight_vram() {
        12_000
    } else {
        30_000
    };
    Duration::from_millis(env.unwrap_or(default_ms))
}

/// W35 counters: ghost keys dropped (a key `held` kept after its memory
/// went), memory released for the budget (count and MB), memory released
/// over the cap through [`plan`]'s marks, [`plan`] calls, the last excess
/// over the low mark it was given (MB), and keys marked for the budget that
/// were still waiting at the last plan.
pub static W35_GHOSTS: AtomicU64 = AtomicU64::new(0);
pub static W35_PRESSURE_RELEASED: AtomicU64 = AtomicU64::new(0);
pub static W35_PRESSURE_MB: AtomicU64 = AtomicU64::new(0);
pub static W35_CAP_MARKED: AtomicU64 = AtomicU64::new(0);
pub static W35_PLANS: AtomicU64 = AtomicU64::new(0);
pub static W35_OVER_MB: AtomicU64 = AtomicU64::new(0);
pub static W35_YOUNG_SKIPPED_MB: AtomicU64 = AtomicU64::new(0);

/// The W35 figures for the periodic lines.
pub fn w35_report() -> String {
    use Ordering::Relaxed;
    format!(
        "on={} ghosts={} pressure_freed={}/{}MB cap_marked={} plans={} over_mb={} young_held_mb={} min_hold_ms={}",
        u8::from(w35_on()),
        W35_GHOSTS.load(Relaxed),
        W35_PRESSURE_RELEASED.load(Relaxed),
        W35_PRESSURE_MB.load(Relaxed),
        W35_CAP_MARKED.load(Relaxed),
        W35_PLANS.load(Relaxed),
        W35_OVER_MB.load(Relaxed),
        W35_YOUNG_SKIPPED_MB.load(Relaxed),
        min_hold().as_millis(),
    )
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
    /// W35: [`plan`] marked it to go at its next judging.
    mark: Option<Mark>,
}

/// Why [`plan`] marked held memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    /// Held bytes over [`cap_bytes`], oldest first.
    Cap,
    /// The card is over the budget's high mark.
    Pressure,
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
    /// W35: bytes [`plan`] last marked for the budget, and when: the budget
    /// reading lags the release, so a plan within [`PRESSURE_LAG`] of it
    /// counts them as already gone.
    pressure_marked: Option<(Instant, u64)>,
}

/// W35: how long memory marked for the budget counts as freed.
const PRESSURE_LAG: Duration = Duration::from_millis(1000);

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
    destroyed_at(view, Instant::now());
}

/// [`destroyed`] at `now`.
pub(crate) fn destroyed_at(view: vk::ImageView, now: Instant) {
    let mut g = lock();
    if let Some((image, word)) = g.leaving.remove(&view.as_raw()) {
        note_freed(&mut g, image, word, now);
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
    born_at(word, Instant::now());
}

/// [`born`] at `now`.
pub(crate) fn born_at(word: u64, now: Instant) {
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
    keep_at(key, bytes, Instant::now())
}

/// [`keep`] at `now` (the arena's sweep passes its own clock).
pub(crate) fn keep_at(key: u64, bytes: u64, now: Instant) -> bool {
    keep_with(key, bytes, now, w35_on())
}

/// [`keep_at`] with the W35 switch given (`w35 = false`: as 6410a945d).
fn keep_with(key: u64, bytes: u64, now: Instant, w35: bool) -> bool {
    let mut g = lock();
    // W35: memory `plan` marked goes now, whatever its indices say.
    if w35 && let Some(mark) = g.held.get(&key).and_then(|h| h.mark) {
        if let Some(h) = g.held.remove(&key) {
            g.held_total -= h.bytes;
            match mark {
                Mark::Cap => {
                    RELEASED_FORCED.fetch_add(1, Ordering::Relaxed);
                }
                Mark::Pressure => {
                    W35_PRESSURE_RELEASED.fetch_add(1, Ordering::Relaxed);
                    W35_PRESSURE_MB.fetch_add(h.bytes >> 20, Ordering::Relaxed);
                }
            }
        }
        g.lived.remove(&key);
        store_counts(&g);
        return false;
    }
    if let Some(h) = g.held.get(&key)
        && now.saturating_duration_since(h.checked) < RECHECK
    {
        return true;
    }
    let Some(imgs) = g.lived.get(&key) else {
        // W35: `prune` dropped what lived here (every index reused past the
        // margin, or aged): the memory goes, and so does its hold. Without
        // this the key stayed in `held` for good (a ghost: the oldest, so
        // the cap's forced release never found a live key again).
        if w35 && let Some(h) = g.held.remove(&key) {
            g.held_total -= h.bytes;
            RELEASED_REUSED.fetch_add(1, Ordering::Relaxed);
            store_counts(&g);
        }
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
                    mark: None,
                },
            );
            g.held_total += bytes;
            now
        }
    };
    let release = if !any {
        RELEASED_REUSED.fetch_add(1, Ordering::Relaxed);
        true
    } else if now.saturating_duration_since(since) >= max_age() {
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
    store_counts(&g);
    !release
}

/// The held figures for the periodic line.
fn store_counts(g: &Inner) {
    HELD_NOW.store(g.held.len() as u64, Ordering::Relaxed);
    HELD_MB_NOW.store(g.held_total >> 20, Ordering::Relaxed);
    HELD_MB_HIGH.fetch_max(g.held_total >> 20, Ordering::Relaxed);
}

/// W35 (module doc): called by the image arena's idle tick with the keys it
/// quarantines now and the card's excess over the budget's low mark
/// (`over`, bytes; 0 under the high mark). Drops held keys the arena no
/// longer has (ghosts); marks the oldest memory over [`cap_bytes`]; then,
/// while `over` is not covered (less what a plan marked within
/// [`PRESSURE_LAG`]), the oldest memory held at least [`min_hold`]. Marked
/// memory goes at its next [`keep`]. Alias-pool images (0 bytes: their tiles
/// went back at the retire) are never marked. Returns the bytes marked.
pub fn plan(quarantined: &[u64], over: u64, now: Instant) -> u64 {
    if !w35_on() || !on() {
        return 0;
    }
    plan_with(quarantined, over, now)
}

fn plan_with(quarantined: &[u64], over: u64, now: Instant) -> u64 {
    W35_PLANS.fetch_add(1, Ordering::Relaxed);
    W35_OVER_MB.store(over >> 20, Ordering::Relaxed);
    let mut g = lock();
    // Ghosts: held keys whose quarantine entry is gone.
    let live: std::collections::HashSet<u64> = quarantined.iter().copied().collect();
    let ghosts: Vec<u64> = g
        .held
        .keys()
        .filter(|k| !live.contains(k))
        .copied()
        .collect();
    for k in ghosts {
        if let Some(h) = g.held.remove(&k) {
            g.held_total -= h.bytes;
            W35_GHOSTS.fetch_add(1, Ordering::Relaxed);
        }
    }
    // What earlier marks already free.
    let marked: u64 = g
        .held
        .values()
        .filter(|h| h.mark.is_some())
        .map(|h| h.bytes)
        .sum();
    let mut left_after = g.held_total.saturating_sub(marked);
    let recent = g
        .pressure_marked
        .filter(|&(at, _)| now.saturating_duration_since(at) < PRESSURE_LAG)
        .map_or(0, |(_, b)| b);
    let mut want = over.saturating_sub(recent);
    let mut order: Vec<(Instant, u64)> = g
        .held
        .iter()
        .filter(|(_, h)| h.mark.is_none() && h.bytes > 0)
        .map(|(&k, h)| (h.since, k))
        .collect();
    order.sort_unstable();
    let (cap, min) = (cap_bytes(), min_hold());
    let (mut out, mut pressure_out, mut young) = (0u64, 0u64, 0u64);
    for (since, k) in order {
        let over_cap = left_after > cap;
        let old_enough = now.saturating_duration_since(since) >= min;
        if !over_cap && want == 0 {
            break;
        }
        let Some(h) = g.held.get_mut(&k) else {
            continue;
        };
        let mark = if over_cap {
            W35_CAP_MARKED.fetch_add(1, Ordering::Relaxed);
            Mark::Cap
        } else if old_enough {
            pressure_out += h.bytes;
            Mark::Pressure
        } else {
            // Held too short a time for the budget to take it.
            young += h.bytes;
            continue;
        };
        h.mark = Some(mark);
        out += h.bytes;
        left_after = left_after.saturating_sub(h.bytes);
        want = want.saturating_sub(h.bytes);
    }
    if pressure_out > 0 {
        g.pressure_marked = Some((now, recent + pressure_out));
    }
    W35_YOUNG_SKIPPED_MB.store(young >> 20, Ordering::Relaxed);
    store_counts(&g);
    out
}

#[cfg(test)]
pub(crate) fn reset_for_tests() {
    *lock() = Inner::default();
}

/// Tests that use the hold's global state run one at a time.
#[cfg(test)]
pub(crate) fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    static G: Mutex<()> = Mutex::new(());
    G.lock().unwrap_or_else(|e| e.into_inner())
}

/// Turns the hold on or off for a test (under [`test_guard`]).
#[cfg(test)]
pub(crate) fn set_enabled_for_tests(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether `key` is held, and the held bytes in all (tests).
#[cfg(test)]
pub(crate) fn held_for_tests(key: u64) -> (bool, u64) {
    let g = lock();
    (g.held.contains_key(&key), g.held_total)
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
    const MB: u64 = 1 << 20;

    /// A destroyed view of image `img` with index `tic`, at `at`, that
    /// lived in memory `key`.
    fn gone(key: u64, img: u64, view: u64, tic: u64, at: Instant) {
        leaving(v(view), i(img), Some(0xFFF0_0000 | tic));
        destroyed_at(v(view), at);
        lived_in(key, i(img));
    }

    /// W35, the 12-12 intro -> prologue logs (`freed_forced=0` at 1,851 MB
    /// held over a 1 GiB cap): a key whose images `prune` dropped went back
    /// through `keep` but stayed in `held`, the oldest for good, and the cap
    /// never released a live key again. With W35 the key leaves `held` and
    /// the cap releases the oldest live key.
    #[test]
    fn vk_cpu_w35_a_pruned_key_no_longer_blocks_the_cap() {
        let _g = test_guard();
        let t0 = Instant::now();
        let s = |ms: u64| t0 + Duration::from_millis(ms);
        for w35 in [false, true] {
            reset_for_tests();
            let (a, b, c) = (0x35_a000_u64, 0x35_b000_u64, 0x35_c000_u64);
            // Memory A: its image's index is free, not reused: held at t0.
            gone(a, 0x35_1a, 0x35_2a, 0x101, s(0));
            assert!(keep_with(a, 600 * MB, s(0), w35));
            // The index is taken again at 1 s; at 40 s (past the 30 s margin)
            // a prune (every 8192 frees) drops it, and with it `lived[A]`.
            born_at(0x101, s(1_000));
            prune(&mut lock(), s(40_000));
            assert!(!keep_with(a, 600 * MB, s(40_000), w35), "A's memory goes");
            let (ghost, total) = held_for_tests(a);
            if !w35 {
                // 6410a945d: the ghost the logs showed.
                assert!(ghost && total == 600 * MB, "A stays held: a ghost");
            } else {
                assert!(!ghost && total == 0, "A left the hold with its memory");
            }
            // B and C (indices never reused) are held: 1.2 GB (1.8 with the
            // ghost) over the 1 GiB cap.
            gone(b, 0x35_1b, 0x35_2b, 0x102, s(40_500));
            gone(c, 0x35_1c, 0x35_2c, 0x103, s(40_500));
            assert!(keep_with(b, 600 * MB, s(41_000), w35));
            assert!(keep_with(c, 600 * MB, s(42_000), w35));
            let forced = RELEASED_FORCED.load(Ordering::Relaxed);
            let b_kept = keep_with(b, 600 * MB, s(50_000), w35);
            let c_kept = keep_with(c, 600 * MB, s(50_000), w35);
            let forced_now = RELEASED_FORCED.load(Ordering::Relaxed) - forced;
            if !w35 {
                assert!(b_kept && c_kept, "the ghost is the oldest: nothing forced");
                assert_eq!(forced_now, 0);
            } else {
                assert!(!b_kept, "B, the oldest live key, goes over the cap");
                assert!(c_kept, "C is under the cap then");
                assert_eq!(forced_now, 1);
                assert_eq!(held_for_tests(c), (true, 600 * MB));
            }
        }
        reset_for_tests();
    }

    /// W35 `plan`: over the budget's high mark the oldest memory held at
    /// least `min_hold` (30 s) goes, until the excess is covered; younger
    /// memory and alias images stay; a plan within a second of the last one
    /// counts its marks as gone; keys the arena no longer has are dropped.
    #[test]
    fn vk_cpu_w35_plan_frees_only_memory_held_long_enough_under_pressure() {
        let _g = test_guard();
        reset_for_tests();
        let t0 = Instant::now();
        let s = |ms: u64| t0 + Duration::from_millis(ms);
        let (d, e, f) = (0x35_d000_u64, 0x35_e000_u64, 0x35_f000_u64);
        gone(d, 0x35_1d, 0x35_2d, 0x201, s(0));
        gone(e, 0x35_1e, 0x35_2e, 0x202, s(0));
        gone(f, 0x35_1f, 0x35_2f, 0x203, s(0));
        assert!(keep_with(d, 400 * MB, s(0), true));
        assert!(keep_with(f, 0, s(0), true), "an alias image: 0 bytes");
        assert!(keep_with(e, 400 * MB, s(20_000), true));
        let q = [d, e, f];
        let pressure = W35_PRESSURE_RELEASED.load(Ordering::Relaxed);
        // 25 s: D has been held 25 s, under the 30 s floor: nothing goes.
        assert_eq!(plan_with(&q, 500 * MB, s(25_000)), 0);
        assert!(keep_with(d, 400 * MB, s(25_300), true));
        // No pressure: nothing goes either.
        assert_eq!(plan_with(&q, 0, s(35_000)), 0);
        assert!(keep_with(d, 400 * MB, s(35_000), true));
        // 35 s over the high mark: D (35 s) goes; E (15 s) and F stay.
        assert_eq!(plan_with(&q, 500 * MB, s(35_000)), 400 * MB);
        assert!(
            !keep_with(d, 400 * MB, s(35_000), true),
            "D goes for the budget"
        );
        assert!(keep_with(e, 400 * MB, s(35_000), true), "E is too young");
        assert!(keep_with(f, 0, s(35_000), true), "F frees no card memory");
        assert_eq!(W35_PRESSURE_RELEASED.load(Ordering::Relaxed) - pressure, 1);
        // Half a second later the reading has not caught up: D's 400 MB
        // count as gone; what is left (100 MB) finds only E, still young.
        assert_eq!(plan_with(&[e, f], 500 * MB, s(35_500)), 0);
        // E at 30 s held, still over: E goes.
        assert_eq!(plan_with(&[e, f], 500 * MB, s(50_000)), 400 * MB);
        assert!(!keep_with(e, 400 * MB, s(50_000), true));
        // F's quarantine entry is gone (released elsewhere): a ghost.
        let ghosts = W35_GHOSTS.load(Ordering::Relaxed);
        plan_with(&[], 0, s(51_000));
        assert_eq!(W35_GHOSTS.load(Ordering::Relaxed) - ghosts, 1);
        assert_eq!(held_for_tests(f), (false, 0));
        reset_for_tests();
    }

    /// W35 `plan` over the cap: the oldest memory is marked until the rest
    /// fits, whichever key the arena judges first.
    #[test]
    fn vk_cpu_w35_plan_marks_the_oldest_over_the_cap() {
        let _g = test_guard();
        reset_for_tests();
        let t0 = Instant::now();
        let s = |ms: u64| t0 + Duration::from_millis(ms);
        let keys = [0x35_9100_u64, 0x35_9200, 0x35_9300];
        for (n, &k) in keys.iter().enumerate() {
            let n64 = n as u64;
            gone(k, 0x35_9110 + n64, 0x35_9120 + n64, 0x300 + n64, s(0));
            assert!(keep_with(k, 500 * MB, s(n as u64 * 100), true));
        }
        let forced = RELEASED_FORCED.load(Ordering::Relaxed);
        // 1.5 GB held: the oldest (500 MB) is marked, 1 GB stays (the cap).
        assert_eq!(plan_with(&keys, 0, s(1_000)), 500 * MB);
        // Judged newest first: the oldest still goes, the others stay.
        assert!(keep_with(keys[2], 500 * MB, s(1_300), true));
        assert!(keep_with(keys[1], 500 * MB, s(1_300), true));
        assert!(!keep_with(keys[0], 500 * MB, s(1_300), true));
        assert_eq!(RELEASED_FORCED.load(Ordering::Relaxed) - forced, 1);
        reset_for_tests();
    }

    #[test]
    fn vk_cpu_w24a_tic_hold_keeps_memory_until_its_headers_are_reused() {
        let _g = test_guard();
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
