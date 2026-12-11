//! vk-w24a: the device-loss descriptor graveyard (`VICTORY_VK_W24A_GRAVE=1`,
//! diagnostic, default off).
//!
//! The 4K Series X `prologue` loss (exit 86, ~1 run in 2) always reads a 4
//! MiB image-arena block freed 5-10 s before, whose 6-8 small images were
//! destroyed together 5 s before that. On NVIDIA an image descriptor is a
//! texture-header index (the low 20 bits of its 4-byte word), freed when the
//! view is destroyed and handed to a later view. Two mechanisms fit:
//!
//! - a **dangling** slot: a heap slot still holds the destroyed view's word
//!   (the pool entry keeps the old header until the index is reused);
//! - a **reused index with a stale header cache**: a live view of another
//!   image now has the index, and the card's header cache still holds the
//!   old header.
//!
//! While on, every view the [`super::ViewCache`] retires is kept here (its
//! word, image, view, birth serial and times: born, retired, destroyed), as
//! are the recordings' twin views (`list::twin_copy`, by image only: they are
//! pushed, not in the heap) and views made and dropped at once (a lost race,
//! a refused view of a dying image). Nothing reads it until the device is
//! lost: then [`scan`] takes the fault ranges, the images
//! `VICTORY_VK_ADDR_REPORT` names over them, their views' words here, and
//! looks for those words (and their header indices) in binding 0 and binding
//! 2 of the view heap, and among the live views; it also classes every
//! non-null image word in binding 2 (live, dangling recent/old, unknown).
//!
//! Times are milliseconds on the binding report's clock
//! ([`crate::addr_report::now_ms`]), so they compare with its lines.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle;

use super::heap;

/// Destroyed records kept (the newest).
const KEPT: usize = 1 << 16;
/// Pending (retired, not destroyed) records kept at most.
const PENDING_MAX: usize = 1 << 18;
/// The "recent" window of the dangling class.
const RECENT_MS: u64 = 30_000;
/// Examples printed per class.
const EXAMPLES: usize = 16;
/// Time the mapped (card-side) read of binding 2 may take.
const MAPPED_BUDGET: Duration = Duration::from_millis(1500);

/// Whether the graveyard keeps records (`VICTORY_VK_W24A_GRAVE=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_W24A_GRAVE").is_ok_and(|v| v.trim() == "1"))
}

/// What made the view a record is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A cached view an image's retire took (`forget_images_held`).
    Cache,
    /// A ring view retired by overlap or age (`retire_overlapping`, `age_out`).
    Ring,
    /// A recording's twin view (pushed; word unknown, 0).
    Twin,
    /// Made and destroyed at once (a lost race, a refused dying image).
    Dropped,
}

/// One view's life.
#[derive(Clone, Copy, Debug)]
pub struct Rec {
    pub kind: Kind,
    /// Its descriptor's first 8 bytes (0 for a twin).
    pub word: u64,
    pub image: u64,
    pub view: u64,
    pub serial: u64,
    pub born_ms: u64,
    pub retired_ms: u64,
    /// 0 while not destroyed.
    pub destroyed_ms: u64,
}

#[derive(Default)]
struct State {
    pending: HashMap<u64, Rec>,
    ring: VecDeque<Rec>,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State::default()))
}

fn now() -> u64 {
    crate::addr_report::now_ms()
}

/// The first 8 bytes of a descriptor as a word.
pub fn word8(b: &super::DescBytes) -> u64 {
    let mut w = [0u8; 8];
    let n = usize::from(b.len).min(8);
    w[..n].copy_from_slice(&b.bytes[..n]);
    u64::from_le_bytes(w)
}

/// Milliseconds now, for a view's birth (0 when off: nothing reads it).
#[inline]
pub fn born_now() -> u64 {
    if on() { now() } else { 0 }
}

/// A view leaves the cache (it is destroyed later, [`destroyed`]).
pub fn retired(
    kind: Kind,
    view: vk::ImageView,
    image: vk::Image,
    word: u64,
    serial: u64,
    born_ms: u64,
) {
    let r = Rec {
        kind,
        word,
        image: image.as_raw(),
        view: view.as_raw(),
        serial,
        born_ms,
        retired_ms: now(),
        destroyed_ms: 0,
    };
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.pending.len() >= PENDING_MAX {
        s.pending.clear();
    }
    s.pending.insert(r.view, r);
}

/// A view is destroyed now (its header index is free for another view).
pub fn destroyed(view: vk::ImageView) {
    let t = now();
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut r) = s.pending.remove(&view.as_raw()) {
        r.destroyed_ms = t;
        if s.ring.len() >= KEPT {
            s.ring.pop_front();
        }
        s.ring.push_back(r);
    }
}

/// A view made and destroyed at once (never in a slot).
pub fn dropped(view: vk::ImageView, image: vk::Image, word: u64) {
    let t = now();
    let r = Rec {
        kind: Kind::Dropped,
        word,
        image: image.as_raw(),
        view: view.as_raw(),
        serial: 0,
        born_ms: t,
        retired_ms: t,
        destroyed_ms: t,
    };
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.ring.len() >= KEPT {
        s.ring.pop_front();
    }
    s.ring.push_back(r);
}

/// A recording made a twin view of `image` ([`destroyed`] when its list has
/// run).
pub fn twin_made(view: vk::ImageView, image: vk::Image) {
    let t = now();
    let r = Rec {
        kind: Kind::Twin,
        word: 0,
        image: image.as_raw(),
        view: view.as_raw(),
        serial: 0,
        born_ms: t,
        retired_ms: 0,
        destroyed_ms: 0,
    };
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.pending.len() >= PENDING_MAX {
        s.pending.clear();
    }
    s.pending.insert(r.view, r);
}

/// The header index of an NVIDIA image word (its low 20 bits).
#[inline]
pub fn tic(word: u64) -> u64 {
    word & 0xF_FFFF
}

fn secs(ms: u64) -> String {
    if ms == 0 {
        "-".into()
    } else {
        format!("{:.3}", ms as f64 / 1e3)
    }
}

fn say(r: &Rec) -> String {
    format!(
        "{:?} view {:#x} of image {:#x} word {:#x} (tic {:#x}) serial {} born {} retired {} destroyed {}",
        r.kind,
        r.view,
        r.image,
        r.word,
        tic(r.word),
        r.serial,
        secs(r.born_ms),
        secs(r.retired_ms),
        if r.destroyed_ms == 0 && r.kind == Kind::Twin {
            "STILL ALIVE".to_string()
        } else if r.destroyed_ms == 0 {
            "pending".to_string()
        } else {
            secs(r.destroyed_ms)
        }
    )
}

/// One live view (from [`super::ViewCache::for_each_view_full`]).
#[derive(Clone, Copy)]
struct Live {
    image: u64,
    view: u64,
    serial: u64,
    born_ms: u64,
}

/// The device-loss scan (see the module): a report, never panics, takes the
/// graveyard's lock (a retire's holder lets go at once) and the view cache's
/// shard read locks.
pub fn scan(heap: &super::Heap, views: &super::ViewCache) -> String {
    let mut out = String::new();
    let t0 = Instant::now();
    let at = now();
    let _ = writeln!(
        out,
        "victory-vk: w24a graveyard (VICTORY_VK_W24A_GRAVE) at {} s:",
        secs(at)
    );
    // The images over the fault ranges, from the binding report.
    let ranges = crate::sync::fault_found()
        .map(|f| f.ranges)
        .unwrap_or_default();
    let mut faulted: Vec<(u64, u64, u64)> = Vec::new(); // image, bound, unbound
    for &(_, lo, hi) in &ranges {
        let (live, gone) = crate::addr_report::over(lo, hi);
        for b in live.iter().chain(gone.iter()) {
            if b.object == vk::ObjectType::IMAGE && !faulted.iter().any(|f| f.0 == b.handle) {
                faulted.push((b.handle, b.bound_ms, b.unbound_ms.unwrap_or(0)));
            }
        }
    }
    let _ = writeln!(
        out,
        "  fault ranges {}, images over them {} (binding report {})",
        ranges.len(),
        faulted.len(),
        if crate::addr_report::on() {
            "on"
        } else {
            "OFF: no images named"
        }
    );
    // The graveyard's records (a copy; a retire may hold the lock briefly).
    let recs: Vec<Rec> = {
        let s = state().lock().unwrap_or_else(|e| e.into_inner());
        s.ring.iter().chain(s.pending.values()).copied().collect()
    };
    let _ = writeln!(
        out,
        "  graveyard records {} (destroyed kept {KEPT} at most)",
        recs.len()
    );
    // Live views: word -> owners.
    let stride = heap.image_array_words().map_or(4, |(s, _)| s);
    let mask = if stride >= 8 {
        u64::MAX
    } else {
        (1u64 << (stride.max(1) * 8)) - 1
    };
    let mut live: HashMap<u64, Vec<Live>> = HashMap::new();
    let mut live_tic: HashMap<u64, Vec<(u64, Live)>> = HashMap::new();
    views.for_each_view_full(|image, view, bytes, serial, born_ms| {
        let w = word8(bytes) & mask;
        let l = Live {
            image: image.as_raw(),
            view: view.as_raw(),
            serial,
            born_ms,
        };
        live.entry(w).or_default().push(l);
        live_tic.entry(tic(w)).or_default().push((w, l));
    });
    let safe = views.safe_serial();
    let _ = writeln!(
        out,
        "  live views {} (words {}), serial now {} safe {}",
        live.values().map(Vec::len).sum::<usize>(),
        live.len(),
        views.serial_now(),
        safe
    );
    // The faulting images' views.
    let fimg: HashSet<u64> = faulted.iter().map(|f| f.0).collect();
    let mut targets: HashMap<u64, Rec> = HashMap::new();
    for &(img, bound, unbound) in &faulted {
        let _ = writeln!(
            out,
            "  faulting image {img:#x}: bound {} unbound {}",
            secs(bound),
            secs(unbound)
        );
        let mut n = 0;
        for r in recs.iter().filter(|r| r.image == img) {
            n += 1;
            let _ = writeln!(out, "    {}", say(r));
            if r.word != 0 && r.kind != Kind::Dropped {
                targets.insert(r.word & mask, *r);
            }
        }
        if n == 0 {
            let _ = writeln!(
                out,
                "    (no view of it in the graveyard: made outside the view cache, or not kept)"
            );
        }
        // Views of it still live in the cache (a destroyed image!).
        for (w, ls) in &live {
            for l in ls.iter().filter(|l| l.image == img) {
                let _ = writeln!(
                    out,
                    "    LIVE cached view {:#x} of it: word {w:#x} serial {} born {}",
                    l.view,
                    l.serial,
                    secs(l.born_ms)
                );
            }
        }
    }
    // Who has the faulting views' words or header indices now.
    let target_tics: HashMap<u64, u64> = targets.keys().map(|&w| (tic(w), w)).collect();
    for (w, r) in &targets {
        match live_tic.get(&tic(*w)) {
            Some(ls) => {
                for (lw, l) in ls {
                    let _ = writeln!(
                        out,
                        "  REUSED tic {:#x}: dead view {:#x} (image {:#x}, destroyed {}) -> live view {:#x} of image {:#x} word {lw:#x}{} serial {} ({}) born {} = {} s after the old destroy",
                        tic(*w),
                        r.view,
                        r.image,
                        secs(r.destroyed_ms),
                        l.view,
                        l.image,
                        if lw == w { "" } else { " (other high bits)" },
                        l.serial,
                        if l.serial > safe { "young" } else { "safe" },
                        secs(l.born_ms),
                        if r.destroyed_ms != 0 && l.born_ms >= r.destroyed_ms {
                            format!("{:.3}", (l.born_ms - r.destroyed_ms) as f64 / 1e3)
                        } else {
                            "?".into()
                        }
                    );
                }
            }
            None => {
                let _ = writeln!(
                    out,
                    "  tic {:#x} of dead view {:#x}: no live cached view has it",
                    tic(*w),
                    r.view
                );
            }
        }
    }
    // Latest graveyard record per word (for the classes).
    let mut grave_by_word: HashMap<u64, Rec> = HashMap::new();
    for r in recs.iter().filter(|r| r.word != 0) {
        let k = r.word & mask;
        match grave_by_word.get(&k) {
            Some(o) if o.destroyed_ms >= r.destroyed_ms && o.destroyed_ms != 0 => {}
            _ => {
                grave_by_word.insert(k, *r);
            }
        }
    }
    let nulls = heap.image_array_words().map_or([0, 0], |(_, n)| n);
    // Binding 2 (the image array): shadow and, within budget, mapped words.
    let slots = heap.slots;
    let mut mapped_until = slots;
    let mut counts = [0u64; 6]; // live, dangling recent, dangling old, unknown, diverged, target hits
    let mut ex: [Vec<String>; 4] = Default::default(); // recent, old, unknown, diverged
    let class = |w: u64,
                 slot: u32,
                 b: &str,
                 counts: &mut [u64; 6],
                 ex: &mut [Vec<String>; 4],
                 out: &mut String| {
        if w == 0 || nulls.contains(&w) {
            return;
        }
        if let Some(r) = targets.get(&w) {
            counts[5] += 1;
            let owners = live.get(&w).map_or(0, Vec::len);
            let _ = writeln!(
                out,
                "  HIT {b} slot {slot}: word {w:#x} = dead view {:#x} of faulting image {:#x}; live owners of the word now {owners}; index says {:?}",
                r.view,
                r.image,
                views
                    .slot_image(slot)
                    .map(|(i, k)| (format!("{:#x}", i.as_raw()), k))
            );
        } else if target_tics.contains_key(&tic(w)) {
            counts[5] += 1;
            let _ = writeln!(
                out,
                "  HIT {b} slot {slot}: word {w:#x} shares tic {:#x} with a faulting image's dead view",
                tic(w)
            );
        }
        if live.contains_key(&w) {
            counts[0] += 1;
            return;
        }
        match grave_by_word.get(&w) {
            Some(r) if r.destroyed_ms != 0 && at.saturating_sub(r.destroyed_ms) <= RECENT_MS => {
                counts[1] += 1;
                if ex[0].len() < EXAMPLES {
                    ex[0].push(format!("{b} slot {slot} word {w:#x}: {}", say(r)));
                }
            }
            Some(r) => {
                counts[2] += 1;
                if ex[1].len() < EXAMPLES {
                    ex[1].push(format!("{b} slot {slot} word {w:#x}: {}", say(r)));
                }
            }
            None => {
                counts[3] += 1;
                if ex[2].len() < EXAMPLES {
                    ex[2].push(format!("{b} slot {slot} word {w:#x}"));
                }
            }
        }
    };
    if heap.has_image_array() {
        let t = Instant::now();
        for slot in 0..slots {
            let shadow = heap.image_slot_shadow_word(slot).unwrap_or(0);
            let w = if mapped_until == slots {
                let m = heap.image_slot_mapped(slot).unwrap_or(0);
                if m != shadow {
                    counts[4] += 1;
                    if ex[3].len() < EXAMPLES {
                        ex[3].push(format!(
                            "binding 2 slot {slot}: mapped {m:#x} shadow {shadow:#x}"
                        ));
                    }
                    class(
                        shadow,
                        slot,
                        "binding 2 (shadow)",
                        &mut counts,
                        &mut ex,
                        &mut out,
                    );
                }
                if slot & 0xFFF == 0 && t.elapsed() > MAPPED_BUDGET {
                    mapped_until = slot;
                }
                m
            } else {
                shadow
            };
            class(w, slot, "binding 2", &mut counts, &mut ex, &mut out);
        }
    }
    let b2 = counts;
    // Binding 0: image words only (the rest of the 16 bytes zero).
    let mut counts0 = [0u64; 6];
    let mut ex0: [Vec<String>; 4] = Default::default();
    let n = stride.clamp(1, 8) as usize;
    for slot in 0..slots {
        let Some(b) = heap.slot_bytes(slot) else {
            break;
        };
        if b[n..].iter().any(|&x| x != 0) {
            continue;
        }
        let w = heap::word_of(&b, stride);
        class(w, slot, "binding 0", &mut counts0, &mut ex0, &mut out);
    }
    let _ = writeln!(
        out,
        "  binding 2: live {} dangling<30s {} dangling-old {} unknown {} diverged {} target hits {} (mapped read to slot {mapped_until} of {slots})",
        b2[0], b2[1], b2[2], b2[3], b2[4], b2[5]
    );
    let _ = writeln!(
        out,
        "  binding 0 (image-shaped slots): live {} dangling<30s {} dangling-old {} unknown {} target hits {}",
        counts0[0], counts0[1], counts0[2], counts0[3], counts0[5]
    );
    for (name, list) in [
        ("binding 2 dangling<30s", &ex[0]),
        ("binding 2 dangling-old", &ex[1]),
        ("binding 2 unknown", &ex[2]),
        ("binding 2 diverged", &ex[3]),
        ("binding 0 dangling<30s", &ex0[0]),
        ("binding 0 dangling-old", &ex0[1]),
        ("binding 0 unknown", &ex0[2]),
    ] {
        for e in list {
            let _ = writeln!(out, "  {name}: {e}");
        }
    }
    // Twin views still alive whose image is gone (any faulting one).
    for r in recs
        .iter()
        .filter(|r| r.kind == Kind::Twin && fimg.contains(&r.image))
    {
        let _ = writeln!(out, "  twin of a faulting image: {}", say(r));
    }
    let _ = writeln!(out, "  (scan took {} ms)", t0.elapsed().as_millis());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records move from pending to the destroyed ring at their destroy,
    /// keep their times, and a twin is pending until its destroy.
    #[test]
    fn vk_cpu_w24a_grave_records_retire_then_destroy() {
        let v = vk::ImageView::from_raw(0xABC0_0001);
        let i = vk::Image::from_raw(0xDEF0_0001);
        retired(Kind::Cache, v, i, 0x1234_5678, 7, 5);
        let pend = |view: u64| state().lock().unwrap().pending.get(&view).copied();
        let r = pend(v.as_raw()).expect("pending after the retire");
        assert_eq!(
            (r.word, r.serial, r.born_ms, r.destroyed_ms),
            (0x1234_5678, 7, 5, 0)
        );
        destroyed(v);
        assert!(pend(v.as_raw()).is_none());
        let s = state().lock().unwrap();
        let d = s
            .ring
            .iter()
            .rev()
            .find(|r| r.view == v.as_raw())
            .copied()
            .unwrap();
        drop(s);
        assert_eq!(d.image, i.as_raw());
        assert!(d.destroyed_ms >= d.retired_ms);
        assert_eq!(tic(0x1234_5678), 0x4_5678);
        let tv = vk::ImageView::from_raw(0xABC0_0002);
        twin_made(tv, i);
        assert_eq!(pend(tv.as_raw()).map(|r| r.kind), Some(Kind::Twin));
        destroyed(tv);
        assert!(pend(tv.as_raw()).is_none());
    }
}
