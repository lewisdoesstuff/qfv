//! Sparse double-backing diagnostic (vk-cut-sparse-dup, 12-08):
//! `VICTORY_VK_SPARSE_DUP=1`, best with `VICTORY_VK_NAMED_SITES=1`.
//!
//! Run 1705's census: ~1.9 GB of the sparse pool's backed pages lie wholly
//! under live texture sources (the textures hold their own detiled image, so
//! these bytes are on the card twice); ~1.3 GB of it pinned by heap buffer
//! descriptors, the rest named by lists every few frames. This says which
//! descriptors and which naming sites hold them, one `vk sparse dup` line
//! every 60 s and at exit:
//!
//! - **pinned**: every heap slot whose class B range pins such a page, by
//!   kind (CBV, raw SRV/UAV, typed SRV/UAV), length, how it lies on the
//!   textures (wholly under them, starting at a texture's start, exactly one
//!   texture's extent) and whether the textures under it were made after the
//!   descriptor was written (`tex-newer`: the title reused the memory and
//!   left the descriptor behind). A page held only by `tex-newer` slots is
//!   `stale-only`.
//! - **named**: the unpinned ones by the site that named them
//!   (`VICTORY_VK_NAMED_SITES`).
//! - **root SRVs of unknown extent** by shader: how many distinct addresses,
//!   how many start inside a texture source, how far the first texture page
//!   lies after the others.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_mem::Range;

const EVERY: Duration = Duration::from_secs(60);
const PAGE: u64 = 1 << 16;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPARSE_DUP").as_deref() == Ok("1"))
}

/// Per heap slot, at its last pin: the texture id counter (24 bits) and the
/// descriptor's kind (8 bits); and the frame.
struct Stamps {
    tag: Box<[AtomicU32]>,
    frame: Box<[AtomicU32]>,
}

fn stamps() -> Option<&'static Stamps> {
    static S: OnceLock<Option<Stamps>> = OnceLock::new();
    S.get_or_init(|| {
        let b = crate::backend::vk()?;
        let n = b.heap.slots as usize;
        Some(Stamps {
            tag: (0..n).map(|_| AtomicU32::new(0)).collect(),
            frame: (0..n).map(|_| AtomicU32::new(0)).collect(),
        })
    })
    .as_ref()
}

/// Descriptor kinds as stamped.
pub(crate) const K_CBV: u8 = 1;
pub(crate) const K_SRV: u8 = 2;
pub(crate) const K_UAV: u8 = 3;
pub(crate) const K_TSRV: u8 = 4;
pub(crate) const K_TUAV: u8 = 5;
const KINDS: [&str; 6] = ["?", "cbv", "srv", "uav", "tsrv", "tuav"];

/// The kind of a buffer descriptor.
pub(crate) fn kind_of(d: &victory_vk::desc::heap::BufferDesc) -> u8 {
    use victory_vk::desc::heap::BufferDesc as D;
    match *d {
        D::Cbv { .. } => K_CBV,
        D::Storage { writable, .. } => {
            if writable {
                K_UAV
            } else {
                K_SRV
            }
        }
        D::Texel { writable, .. } => {
            if writable {
                K_TUAV
            } else {
                K_TSRV
            }
        }
    }
}

/// Slot `slot` now pins a class B range with a descriptor of `kind`.
pub(crate) fn stamp(slot: u32, kind: u8) {
    if !on() {
        return;
    }
    let Some(s) = stamps() else { return };
    let Some(t) = s.tag.get(slot as usize) else {
        return;
    };
    let wm = (super::global().id_watermark() as u32) & 0x00FF_FFFF;
    t.store(wm << 8 | u32::from(kind), Relaxed);
    s.frame[slot as usize].store(crate::frame::current() as u32, Relaxed);
}

/// `count` slots were copied from `from` to `to`.
pub(crate) fn copy_stamps(to: u32, from: u32, count: u32) {
    if !on() {
        return;
    }
    let Some(s) = stamps() else { return };
    let n = s.tag.len() as u32;
    if to.saturating_add(count) > n || from.saturating_add(count) > n {
        return;
    }
    let v: Vec<(u32, u32)> = (from..from + count)
        .map(|i| {
            (
                s.tag[i as usize].load(Relaxed),
                s.frame[i as usize].load(Relaxed),
            )
        })
        .collect();
    for (k, (t, f)) in v.into_iter().enumerate() {
        s.tag[to as usize + k].store(t, Relaxed);
        s.frame[to as usize + k].store(f, Relaxed);
    }
}

/// Per shader: distinct unknown root SRVs, how many start inside a texture
/// source, bytes named, and of the others the nearest texture page found
/// after the address (within the first 64 MiB scanned; `u64::MAX` none).
#[derive(Default)]
struct RootUnknown {
    seen: HashSet<(u64, u64)>,
    by_shader: HashMap<String, (u64, u64, u64, u64, u64)>,
}

fn root_unknown() -> &'static Mutex<RootUnknown> {
    static R: OnceLock<Mutex<RootUnknown>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// A root SRV of unknown extent at `address`, named for `len` bytes, by
/// shader `hash`.
pub(crate) fn note_root_unknown(address: u64, len: u64, hash: &str) {
    if !on() {
        return;
    }
    let Some(b) = crate::backend::vk() else {
        return;
    };
    {
        let mut g = root_unknown().lock().unwrap_or_else(|e| e.into_inner());
        if g.seen.len() > 1 << 20 || !g.seen.insert((address, len)) {
            return;
        }
    }
    let tex = &b.engine.textures;
    let inside = !tex.over(Range::new(address, 1)).is_empty();
    let mut first_tex = u64::MAX;
    if !inside {
        let scan = len.min(64 << 20);
        let mut at = address & !(PAGE - 1);
        while at < address + scan {
            if !tex.over(Range::new(at.max(address), PAGE)).is_empty() {
                first_tex = at.max(address) - address;
                break;
            }
            at += PAGE;
        }
    }
    let mut g = root_unknown().lock().unwrap_or_else(|e| e.into_inner());
    let e = g
        .by_shader
        .entry(hash.to_owned())
        .or_insert((0, 0, 0, 0, u64::MAX));
    e.0 += 1;
    e.1 += u64::from(inside);
    e.2 += len;
    if first_tex != u64::MAX {
        e.3 += 1;
        e.4 = e.4.min(first_tex);
    }
}

/// What a pinning slot is.
#[derive(Clone, Copy)]
struct SlotCat {
    kind: u8,
    len: u64,
    /// Wholly under live textures; starts at a texture's start; is exactly
    /// one texture's extent; textures made after the descriptor.
    whole: bool,
    at_start: bool,
    exact: bool,
    tex_newer: bool,
    frames: u32,
    start: u64,
    textures: u32,
}

fn len_bucket(len: u64) -> usize {
    match len {
        0..=0xFFFF => 0,
        0x1_0000..=0xF_FFFF => 1,
        0x10_0000..=0xFF_FFFF => 2,
        0x100_0000..=0xFFF_FFFF => 3,
        _ => 4,
    }
}
const LENS: [&str; 5] = ["<64K", "<1M", "<16M", "<256M", ">=256M"];

static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// The `vk sparse dup` line, when due (`"periodic"`) or now (`"exit"`).
pub(crate) fn log(reason: &str) {
    if !on() {
        return;
    }
    let exit = reason == "exit";
    if !exit && reason != "periodic" {
        return;
    }
    {
        let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if !exit && l.is_some_and(|t| now.duration_since(t) < EVERY) {
            return;
        }
        *l = Some(now);
    }
    let Some(b) = crate::backend::vk() else {
        return;
    };
    let started = Instant::now();
    let under = b.engine.backed_under_textures();
    let mut pinned_pages: HashSet<u64> = HashSet::new();
    let mut unpinned: Vec<u64> = Vec::new();
    let mut ages = [0u64; 4];
    for &(va, age, pin) in &under {
        match pin {
            Some(p) => {
                pinned_pages.insert(p >> 16);
            }
            None => {
                unpinned.push(va >> 16);
                let a = if age >= 0x8000_0000 { 0 } else { age };
                ages[match a {
                    0..=2 => 0,
                    3..=10 => 1,
                    11..=30 => 2,
                    _ => 3,
                }] += 1;
            }
        }
    }
    // Every slot pinning one of the pinned pages.
    let tex = &b.engine.textures;
    let watermark = super::global().id_watermark();
    let now_frame = crate::frame::current() as u32;
    let st = stamps();
    let mut by_page: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut cats: HashMap<u32, SlotCat> = HashMap::new();
    let mut slots_with_title = 0u64;
    let mut title_bytes = 0u64;
    for slot in 0..b.heap.slots {
        let Some(r) = b.heap.title_of(slot) else {
            continue;
        };
        if r.is_empty() {
            continue;
        }
        slots_with_title += 1;
        title_bytes += r.end - r.start;
        let (p0, p1) = (r.start >> 16, (r.end - 1) >> 16);
        let mut hit = false;
        for p in p0..=p1 {
            if pinned_pages.contains(&p) {
                by_page.entry(p).or_default().push(slot);
                hit = true;
            }
        }
        if !hit {
            continue;
        }
        let over = tex.over(r);
        let parts: Vec<Range> = over.iter().map(|t| t.1).collect();
        let whole = covered(r, parts);
        let mut at_start = false;
        let mut exact = false;
        let mut max_id = 0u32;
        for &(id, _) in &over {
            max_id = max_id.max(id.0);
            if let Some(e) = tex.extent(id) {
                at_start |= e.start == r.start;
                exact |= e == r;
            }
        }
        let (tag, frame) = st.map_or((0, 0), |s| {
            (
                s.tag[slot as usize].load(Relaxed),
                s.frame[slot as usize].load(Relaxed),
            )
        });
        let wm = tag >> 8;
        cats.insert(
            slot,
            SlotCat {
                kind: (tag & 0xFF) as u8,
                len: r.end - r.start,
                whole,
                at_start,
                exact,
                tex_newer: tag != 0 && (max_id & 0x00FF_FFFF) > wm,
                frames: now_frame.wrapping_sub(frame),
                start: r.start,
                textures: over.len() as u32,
            },
        );
    }
    // Per page: classes of the slots holding it.
    let mut stale_only = 0u64;
    let mut whole_only = 0u64;
    let mut exact_any = 0u64;
    let mut at_start_any = 0u64;
    let mut by_kind = [0u64; 6];
    let mut by_len = [0u64; 5];
    let mut unattributed = 0u64;
    let mut per_slot_pages: HashMap<u32, u64> = HashMap::new();
    for p in &pinned_pages {
        let Some(slots) = by_page.get(p) else {
            unattributed += 1;
            continue;
        };
        let cs: Vec<SlotCat> = slots.iter().filter_map(|s| cats.get(s).copied()).collect();
        if cs.iter().all(|c| c.tex_newer) {
            stale_only += 1;
        }
        if cs.iter().all(|c| c.whole) {
            whole_only += 1;
        }
        if cs.iter().any(|c| c.exact) {
            exact_any += 1;
        }
        if cs.iter().any(|c| c.at_start) {
            at_start_any += 1;
        }
        // The widest slot holding it decides its kind and length bucket.
        if let Some(c) = cs.iter().max_by_key(|c| c.len) {
            by_kind[usize::from(c.kind).min(5)] += 1;
            by_len[len_bucket(c.len)] += 1;
        }
        for s in slots {
            *per_slot_pages.entry(*s).or_default() += 1;
        }
    }
    let mut top: Vec<(u32, u64)> = per_slot_pages.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top_s: Vec<String> = top
        .iter()
        .take(16)
        .filter_map(|&(slot, n)| {
            let c = cats.get(&slot)?;
            Some(format!(
                "#{slot}:{}MB {} {:#x}+{}K tex{} {}{}{}{} age{}f",
                n >> 4,
                KINDS[usize::from(c.kind).min(5)],
                c.start,
                c.len >> 10,
                c.textures,
                if c.whole { "W" } else { "w" },
                if c.at_start { "S" } else { "s" },
                if c.exact { "E" } else { "e" },
                if c.tex_newer { "N" } else { "n" },
                c.frames,
            ))
        })
        .collect();
    // Slots over the pinned pages, by class (counted once each).
    let mut slot_kinds = [0u64; 6];
    let mut slot_newer = 0u64;
    for c in cats.values() {
        slot_kinds[usize::from(c.kind).min(5)] += 1;
        slot_newer += u64::from(c.tex_newer);
    }
    let (sites, none) = crate::backend::vk()
        .map(|_| victory_vk::vram::named_sites_split(&unpinned))
        .unwrap_or_default();
    let sites_s: Vec<String> = sites
        .iter()
        .map(|(s, n)| format!("{s}={}MB", n >> 4))
        .collect();
    let roots_s = {
        let g = root_unknown().lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(&String, &(u64, u64, u64, u64, u64))> = g.by_shader.iter().collect();
        v.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
        let total: u64 = v.iter().map(|e| e.1.0).sum();
        let inside: u64 = v.iter().map(|e| e.1.1).sum();
        let mut s = format!(
            "{} shaders, {total} addresses, {inside} inside textures;",
            v.len()
        );
        for (h, e) in v.iter().take(12) {
            s.push_str(&format!(
                " {h}:{}a/{}in/{}MB/{}tex{}",
                e.0,
                e.1,
                e.2 >> 20,
                e.3,
                if e.4 == u64::MAX {
                    String::new()
                } else {
                    format!("@{}K", e.4 >> 10)
                }
            ));
        }
        s
    };
    let mb = |pages: u64| pages >> 4;
    tracing::info!(
        reason,
        ms = started.elapsed().as_millis() as u64,
        "vk sparse dup: under live textures {} MB backed; pinned {} MB (stale-only {} MB, whole-under-textures-only {} MB, an exact texture view {} MB, starts at a texture {} MB, unattributed {} MB; by kind {} ; by len {}); slots pinning them {} (tex-newer {}; kinds {}); heap slots with a class B range {} ({} MB summed); top slots [{}] | unpinned {} MB, age <=2 {} 3-10 {} 11-30 {} >30 {} MB; by site [{}] none {} MB | root SRVs of unknown extent: {} | textures {} id watermark {}",
        mb(under.len() as u64),
        mb(pinned_pages.len() as u64),
        mb(stale_only),
        mb(whole_only),
        mb(exact_any),
        mb(at_start_any),
        mb(unattributed),
        (1..6)
            .map(|k| format!("{}={}MB", KINDS[k], mb(by_kind[k])))
            .chain(std::iter::once(format!("?={}MB", mb(by_kind[0]))))
            .collect::<Vec<_>>()
            .join(" "),
        (0..5)
            .map(|k| format!("{}={}MB", LENS[k], mb(by_len[k])))
            .collect::<Vec<_>>()
            .join(" "),
        cats.len(),
        slot_newer,
        (0..6)
            .map(|k| format!("{}={}", KINDS[k], slot_kinds[k]))
            .collect::<Vec<_>>()
            .join(" "),
        slots_with_title,
        title_bytes >> 20,
        top_s.join(" "),
        mb(unpinned.len() as u64),
        mb(ages[0]),
        mb(ages[1]),
        mb(ages[2]),
        mb(ages[3]),
        sites_s.join(" "),
        mb(none),
        roots_s,
        tex.len(),
        watermark,
    );
}

/// Whether `parts` (pieces of `r`) cover all of it.
fn covered(r: Range, mut parts: Vec<Range>) -> bool {
    parts.sort_unstable_by_key(|p| p.start);
    let mut at = r.start;
    for p in parts {
        if p.start > at {
            return false;
        }
        at = at.max(p.end);
        if at >= r.end {
            return true;
        }
    }
    at >= r.end
}
