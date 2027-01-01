//! The title's shader-visible heaps that hold victory-vk's slots, and the
//! table of what each slot last saw.
//!
//! Invariant: at most one title heap of each kind (views, samplers) holds the
//! claim ([`heap_made`]); a slot of the title's heap is the same slot of
//! victory-vk's, and only the claimed heap's records are ever mirrored.

use super::*;

// ---- heaps ------------------------------------------------------------

/// The title heaps (their addresses) that hold victory-vk's slots: views and
/// samplers. 0: none.
pub(super) static VIEWS_HEAP: AtomicUsize = AtomicUsize::new(0);
static SAMPLERS_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Wave 24: pack per-slot `(seen, tex, kind)` into one 16-byte struct so all
/// three fields live on the exact same CPU cache line (cutting 3 DRAM misses
/// per descriptor slot down to 1).
#[repr(C)]
pub(super) struct SlotMeta {
    pub(super) seen: AtomicU64,
    pub(super) tex: AtomicU32,
    pub(super) kind: AtomicU8,
}

pub(super) struct Table {
    pub(super) slots: Box<[SlotMeta]>,
    /// Per-64-slot bitmap of slots whose `kind` satisfies `image_plain(kind)`
    /// (sampled or storage image, no texel/accel). Lets `arch_a::stage::let_images_go`
    /// skip the 99%+ of pages containing zero plain images in two atomic loads.
    pub(super) plain_img: Box<[AtomicU64]>,
}

/// Whether a slot kind byte `k` holds a plain image (sampled or storage; no
/// texel or acceleration structure).
#[inline(always)]
pub(super) fn is_plain_image_kind(k: u8) -> bool {
    k & (HAS_TEXEL | HAS_ACCEL) == 0 && matches!(k & 0x07, 1 | 2)
}

impl Table {
    /// Stores `kind` into `slots[slot].kind` and keeps the `plain_img` bitmap
    /// synchronized with zero false negatives.
    #[inline]
    pub(super) fn set_kind(&self, slot: u32, kind: u8, order: std::sync::atomic::Ordering) {
        let Some(meta) = self.slots.get(slot as usize) else {
            return;
        };
        let word_idx = (slot as usize) >> 6;
        let bit = 1u64 << (slot & 63);
        if is_plain_image_kind(kind) {
            // Set bitmap bit before storing `kind` so readers never skip a
            // newly-plain image slot.
            self.plain_img[word_idx].fetch_or(bit, std::sync::atomic::Ordering::Release);
            meta.kind.store(kind, order);
        } else {
            meta.kind.store(kind, order);
            self.plain_img[word_idx].fetch_and(!bit, std::sync::atomic::Ordering::Release);
        }
    }

    /// Reads the 64-slot `plain_img` bitmap word covering `slot`.
    #[inline(always)]
    pub(super) fn plain_img_word(&self, slot: u32) -> u64 {
        self.plain_img
            .get((slot as usize) >> 6)
            .map_or(0, |w| w.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// `SlotMeta`s a cache line, and how far ahead of the slot being synced
/// `sync_page_fast` prefetches them (8 lines: a DRAM miss covers ~30 short
/// unchanged-slot iterations).
pub(super) const META_PER_LINE: u64 = (64 / std::mem::size_of::<SlotMeta>()) as u64;
pub(super) const META_AHEAD: u64 = 8 * META_PER_LINE;
const _: () = assert!(std::mem::size_of::<SlotMeta>() == 16);

/// A read prefetch of `p`'s cache line into L1 (a hint: never faults, any
/// address).
#[inline(always)]
pub(super) fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` only hints the cache; it never faults or reads
    // into the program, whatever the address.
    #[allow(unused_unsafe)]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

/// Mirrors a reverse-map change of `slot` into the lock-free texture ids.
pub(super) fn slot_tex(slot: u32, id: u64) {
    if let Some(c) = table(false).slots.get(slot as usize) {
        c.tex.store(u32::try_from(id).unwrap_or(0), Relaxed);
    }
}

pub(super) fn table(samplers: bool) -> &'static Table {
    static VIEWS: OnceLock<Table> = OnceLock::new();
    static SAMPLERS: OnceLock<Table> = OnceLock::new();
    let (cell, n) = if samplers {
        (&SAMPLERS, SAMPLER_SLOTS)
    } else {
        (&VIEWS, TITLE_SLOTS as usize)
    };
    cell.get_or_init(|| Table {
        slots: (0..n)
            .map(|_| SlotMeta {
                seen: AtomicU64::new(0),
                tex: AtomicU32::new(0),
                kind: AtomicU8::new(0),
            })
            .collect(),
        plain_img: (0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
    })
}

/// The samplers written, by slot, for the tests (a sampler heap cannot be
/// read back).
#[cfg(test)]
pub(super) fn held() -> &'static Mutex<HashMap<u32, SamplerDesc>> {
    static HELD: OnceLock<Mutex<HashMap<u32, SamplerDesc>>> = OnceLock::new();
    HELD.get_or_init(Mutex::default)
}

/// A shader-visible heap was made at `at` (`count` descriptors; `tracked`:
/// its memory is write-watched, so raw record writes are seen; `placed`: the
/// title memory of a placed heap, its records). The first of each kind is
/// victory-vk's heap. A claimed placed heap the kernel does not watch gets
/// the memory engine's CPU watch (H08, run 1118).
pub(crate) fn heap_made(
    at: usize,
    samplers: bool,
    count_: u32,
    tracked: bool,
    placed: Option<Range>,
) {
    let claim = if samplers {
        &SAMPLERS_HEAP
    } else {
        &VIEWS_HEAP
    };
    let kind = if samplers { "sampler" } else { "view" };
    if claim.compare_exchange(0, at, Relaxed, Relaxed).is_err() {
        count(EXTRA_HEAPS, 1);
        static SAID: AtomicBool = AtomicBool::new(false);
        once(&SAID, || {
            tracing::warn!(
                kind,
                count = count_,
                "vk: a second shader-visible heap of its kind: it gets no vk slots"
            )
        });
        return;
    }
    // A new heap starts with no record seen.
    let t = table(samplers);
    t.slots.iter().for_each(|s| s.seen.store(0, Relaxed));
    if !samplers {
        release_slots();
    }
    #[cfg(test)]
    if samplers {
        held().lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    let watched = match (tracked, placed, active()) {
        (false, Some(range), Some(b)) => {
            let w = b.engine.watch_cpu(range);
            cpu_watches()[usize::from(samplers)] = Some((at, w));
            // vk-eliminate-11mb-cpu-watch: our own stores into it skip the
            // watch ([`own_write`]); the map is leaked (a heap is made a
            // few times a run).
            if let Some(own) = b.engine.own_writes(w) {
                OWN_WRITES[usize::from(samplers)].store(
                    std::sync::Arc::into_raw(own).cast_mut(),
                    std::sync::atomic::Ordering::Release,
                );
            }
            true
        }
        _ => false,
    };
    tracing::info!(
        kind,
        count = count_,
        tracked,
        watched,
        "vk: a shader-visible heap gets vk slots"
    );
    // T3.1: the view heap's records, bound as t251 if the card has them.
    if !samplers && bindless::on() {
        bindless::heap_claimed(placed, count_);
    }
    if !tracked && !watched {
        count(UNTRACKED_HEAPS, 1);
        static SAID: AtomicBool = AtomicBool::new(false);
        once(&SAID, || {
            tracing::warn!(
                kind,
                "vk: a shader-visible heap that is not watched: records the title copies into it as bytes are not seen"
            )
        });
    }
}

/// The title heap at `at` is gone.
pub(crate) fn heap_gone(at: usize) {
    let gone: Vec<victory_mem::engine::CpuWatch> = {
        let mut w = cpu_watches();
        for (i, e) in w.iter().enumerate() {
            if e.is_some_and(|(h, _)| h == at) {
                // Its own stores are no longer the map's (a store already
                // past this look is ended by the unwatch's reset).
                OWN_WRITES[i].store(std::ptr::null_mut(), std::sync::atomic::Ordering::Release);
            }
        }
        w.iter_mut()
            .filter(|e| e.is_some_and(|(h, _)| h == at))
            .filter_map(|e| e.take().map(|(_, w)| w))
            .collect()
    };
    if let Some(b) = active() {
        for w in gone {
            b.engine.unwatch_cpu(w);
        }
    }
    let views = VIEWS_HEAP.compare_exchange(at, 0, Relaxed, Relaxed).is_ok();
    let samplers = SAMPLERS_HEAP
        .compare_exchange(at, 0, Relaxed, Relaxed)
        .is_ok();
    if views {
        release_slots();
        bindless::heap_released();
    }
    if views || samplers {
        tracing::info!(samplers, counts = ?counts(), textures = ?tex_counts(), "vk: a heap with vk slots is gone");
    }
}

/// The view heap's title heap is gone (or a new one takes its claim): its
/// texture slots read nulls of their kinds, and the reverse map and the view
/// cache's index let go of them, so a later retire cannot null what another
/// heap writes there.
fn release_slots() {
    let b = active();
    for (i, s) in rev_shards().iter().enumerate() {
        let map = {
            let mut g = s.write().unwrap_or_else(|e| e.into_inner());
            // The nulls first, while the entries still make a writer of the
            // slots wait for the lock ([`Rev::let_key_go`]).
            if let Some(b) = b {
                for (slot, n) in g.by_slot.hots() {
                    let _ = b.heap.write_null(slot, image_kind(n.unordered));
                    b.views.slot_cleared(slot);
                }
            }
            let map = std::mem::replace(&mut *g, Rev::of_shard(i));
            // Under the lock: the shard's slots have no entry from here.
            map.by_slot.untrack_all();
            map.clear_key_shards();
            map
        };
        for k in map.by_key.keys() {
            KEY_REFS[key_ref_bucket(k)].fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Whether the heap at `at` is victory-vk's heap of its kind.
pub(crate) fn claimed(at: usize, samplers: bool) -> bool {
    let claim = if samplers {
        &SAMPLERS_HEAP
    } else {
        &VIEWS_HEAP
    };
    at != 0 && claim.load(Relaxed) == at
}
