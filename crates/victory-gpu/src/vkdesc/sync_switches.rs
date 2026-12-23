//! The page sync's switches, its interleaved A/B and its prefetches.
//!
//! Every switch chooses between two correct ways to write a slot; a sync run
//! keeps one variant from its first page to its last.

use super::*;

// ---- vk-desc-micro-opt: the sync's interleaved A/B -------------------------
//
// `VICTORY_VK_SYNC_AB=<mask>` (release builds too; unset or 0: off): each
// thread's `sync_pages` runs alternate between the switches as set and the
// mask's switches forced off, and the path meter (`VICTORY_VK_SYNC_PATH_CYC
// =1`) keeps the two apart: one run, one load, one scene. Every switch here
// leaves state either variant reads correctly (they are all choices
// between two correct ways to write a slot).

/// The lazy not-ours path ([`desc_lazy_not_ours_on`]).
pub(super) const AB_LAZY: u8 = 1;
/// The wide XLAT-2 apply ([`xlat2_wide_on`]).
pub(super) const AB_WIDE: u8 = 2;
/// The look-ahead prefetch ([`sync_pf_ahead`]).
pub(super) const AB_PF: u8 = 4;
/// The side shadows' prefetch ([`sync_side_pf_on`]).
pub(super) const AB_SIDE: u8 = 8;
/// The write-combined batch over a run ([`wc_run_on`]).
const AB_RUN: u8 = 16;
/// vk-xlat2-1200cyc: binding 2's stores in the batch ([`wc_images_on`]).
const AB_IMG: u8 = 32;

/// vk-xlat2-1200cyc: `VICTORY_VK_DESC_WC_IMAGES` (default on; `0`: binding
/// 2's stores at once under the shard lock, as before): a slot's own write
/// in the sync stores the image array's bytes through the thread's
/// write-combined batch ([`victory_vk::desc::heap::ImageDefer`]).
fn wc_images_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DESC_WC_IMAGES").map_or(true, |v| v.trim() != "0"))
}

/// The guard of a slot's own write ([`wc_images_on`]; none off or in the
/// A/B's off runs). Never around a retire's, a repoint's or a fill's
/// stores: those store at once.
#[inline]
pub(super) fn image_defer() -> Option<victory_vk::desc::heap::ImageDefer> {
    (wc_images_on() && ab_off() & AB_IMG == 0).then(victory_vk::desc::heap::image_defer)
}

pub(super) fn sync_ab_mask() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_AB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

std::thread_local! {
    /// This thread's current run: the switches forced off, and its turn.
    static SYNC_AB: std::cell::Cell<(u8, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The switches forced off in this thread's current sync run.
#[inline]
pub(super) fn ab_off() -> u8 {
    SYNC_AB.try_with(|c| c.get().0).unwrap_or(0)
}

/// vk-xlat2-1200cyc: the page chunk of a parallel sync ([`sync_chunk`]).
/// With this bit in the mask the A/B alternates by parallel sync (a batch
/// of pages and all its threads' runs: [`ab_call`], [`ab_force`]), not by
/// thread run.
pub(crate) const AB_CHUNK: u8 = 64;

std::thread_local! {
    /// [`ab_force`]'s variant for this thread's runs (none: by run).
    static AB_FORCE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// A parallel sync's variant (with [`AB_CHUNK`] in the mask; none
/// without): every other one has the mask's switches off.
pub(crate) fn ab_call() -> Option<u8> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let mask = sync_ab_mask();
    (mask & AB_CHUNK != 0).then(|| {
        if CALLS.fetch_add(1, Relaxed) & 1 == 1 {
            mask
        } else {
            0
        }
    })
}

/// Until the guard drops, this thread's sync runs take `call`'s variant
/// ([`ab_call`]; none: as before).
pub(crate) struct AbForce(pub(super) Option<u8>);

pub(crate) fn ab_force(call: Option<u8>) -> AbForce {
    AbForce(AB_FORCE.try_with(|c| c.replace(call)).unwrap_or(None))
}

impl Drop for AbForce {
    fn drop(&mut self) {
        let _ = AB_FORCE.try_with(|c| c.set(self.0));
    }
}

/// vk-xlat2-1200cyc: `VICTORY_VK_SYNC_CHUNK=n` (default 4 up to 8 sync
/// threads, 32 / threads above: `cpu::shard_chunk`; 8 as before):
/// the pages a parallel sync's thread takes at once from the shared cursor.
/// The reverse map's, the view index's and the image shadow's 64 shard
/// locks go by 128-slot pages (`(slot >> 7) & 63`), two to a 4 KiB page:
/// pages 32 apart share them. Six threads on consecutive 8-page chunks span
/// 48 pages, so two of them walk the same shards in step (chunk k and
/// k + 4); 4-page chunks give 8 phases over the 32 pages, more than the
/// threads. A call in the A/B's off half ([`AB_CHUNK`]) takes 8.
pub(crate) fn sync_chunk(call: Option<u8>) -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    if call.is_some_and(|off| off & AB_CHUNK != 0) {
        return 8;
    }
    // 4 at 4 to 8 sync threads, 2 at 12 (`victory_mem::cpu::shard_chunk`:
    // threads x chunk stays within the 32 page-pairs of the 64 shards).
    *N.get_or_init(|| {
        victory_mem::cpu::shard_chunk(crate::cores::threads(victory_mem::cpu::Pool::Sync))
    })
}

/// A new run's variant: every other run of the thread has the mask's
/// switches off (or the parallel sync's, under [`ab_force`]). Returns them.
fn ab_pick() -> u8 {
    let mask = sync_ab_mask();
    if mask == 0 {
        return 0;
    }
    if let Some(off) = AB_FORCE.try_with(std::cell::Cell::get).ok().flatten() {
        let _ = SYNC_AB.try_with(|c| c.set((off, c.get().1 + 1)));
        return off;
    }
    SYNC_AB
        .try_with(|c| {
            let (_, n) = c.get();
            let off = if n & 1 == 1 { mask } else { 0 };
            c.set((off, n + 1));
            off
        })
        .unwrap_or(0)
}

/// `VICTORY_VK_DESC_WC_RUN` (default on; `0`: a batch a page only, as
/// before): [`wc_run`] opens one write-combined batch over a whole
/// `sync_pages` run.
fn wc_run_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_DESC_WC_RUN").map_or(true, |v| v.trim() != "0"))
}

/// Since the last split line: TSC cycles of the run batches' settles (the
/// path meter's switch).
pub(super) static RUN_SETTLE_CYC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// vk-desc-micro-opt: a write-combined batch over a run of pages
/// (`descriptor::sync_pages`): the pages' own batches are inert inside it
/// (`Heap::wc_batch_with`), and the run's binding 0/1 and strides stores
/// reach the mapping once, behind one fence pair and recheck, when this
/// drops at the run's end (before the submission that reads them, as each
/// page's did). Run 1931: a page's settle was ~8.3k TSC cycles, ~7% of the
/// sync. Inert with the switch off or no backend.
/// It also picks the run's A/B variant (`VICTORY_VK_SYNC_AB`).
pub(crate) struct WcRun(
    pub(super) Option<victory_vk::desc::heap::WcBatch<'static>>,
    pub(super) usize,
);

pub(crate) fn wc_run() -> WcRun {
    let _ = IN_SYNC.try_with(|c| c.set(true));
    let off = ab_pick();
    WcRun(
        (wc_run_on() && off & AB_RUN == 0)
            .then(active)
            .flatten()
            .map(|b| b.heap.wc_batch_with(Some(&b.strides))),
        usize::from(off != 0),
    )
}

impl Drop for WcRun {
    fn drop(&mut self) {
        if let Some(batch) = self.0.take() {
            if sync_cyc_on() {
                let t0 = tsc();
                drop(batch);
                RUN_SETTLE_CYC[self.1].fetch_add(tsc().wrapping_sub(t0), Relaxed);
            }
        }
        let _ = SYNC_AB.try_with(|c| c.set((0, c.get().1)));
        let _ = IN_SYNC.try_with(|c| c.set(false));
    }
}

std::thread_local! {
    /// Inside a `sync_pages` run ([`wc_run`]): the reverse map's lock meter
    /// counts this thread's takes.
    pub(super) static IN_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_VK_DESC_LAZY_NOT_OURS` (default on; `0`: off, every such
/// record writes the slot's null as before): [`sync_page_fast`] leaves a
/// slot holding its descriptor under nonzero words not of ours ([`P_LAZY`]).
pub(super) fn desc_lazy_not_ours_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_DESC_LAZY_NOT_OURS").map_or(true, |v| v.trim() != "0")
    })
}

/// `VICTORY_VK_SYNC_SIDE_PF` (default on; `0`: off): [`sync_page_fast`]
/// prefetches the texel array's and the strides table's shadow lines with
/// the heap's.
pub(super) fn sync_side_pf_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SYNC_SIDE_PF").map_or(true, |v| v.trim() != "0"))
}

/// The side shadows' lines of `slot` (binding 1's 16 bytes a slot as the
/// heap's; the strides table's 4 and 8, so most of these hit a line already
/// asked for).
#[inline(always)]
pub(super) fn prefetch_side(b: &Backend, slot: u32) {
    b.heap.prefetch_texel_slot(slot);
    b.strides.prefetch_slot(slot);
}

/// `VICTORY_VK_SYNC_PF_AHEAD=n` (default 4; `0`: off): how many records
/// ahead [`sync_page_fast`] prefetches a changed record's XLAT-2 entry and
/// `LIVE` word.
pub(super) fn sync_pf_ahead() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_PF_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
            .min(64)
    })
}

/// [`sync_page_fast`]'s look-ahead for record `index` at `handle`: if it is
/// a view record that changed (its meta's line is in cache: the metas are
/// prefetched further ahead), the lines its cache lookup reads are
/// prefetched. Hints only: nothing is read into the program but the record
/// and its `seen`.
#[inline(always)]
pub(super) fn prefetch_ahead(
    t: &Table,
    page_bytes: &[u8],
    from: usize,
    handle: u64,
    index: u64,
    tex: bool,
) {
    let Some(off) = (handle as usize).checked_sub(from) else {
        return;
    };
    let Some(words) = page_bytes.get(off..off + 12).and_then(words_of) else {
        return;
    };
    if words[0] != crate::descriptor::VIEW_TAG {
        return;
    }
    let Some(meta) = t.slots.get(index as usize) else {
        return;
    };
    if meta.seen.load(Relaxed) == fingerprint(words) {
        return;
    }
    match xlat2_at(words) {
        Some(at @ xlat2::At::Dense(i)) => {
            let key = crate::descriptor::record_key(words);
            // An image slot asks the texture cache first; the others the
            // buffer one.
            if tex && matches!(meta.kind.load(Relaxed) & 0x07, 1 | 2) {
                XLAT2_TEX.prefetch(at, key);
            } else {
                XLAT2.prefetch(at, key);
            }
            crate::descriptor::prefetch_live(i);
        }
        Some(at @ xlat2::At::Hashed) => {
            // H18b-A: an upload ring view is never looked up.
            if !ring_placed_in(words, xlat2_ring_now()) {
                XLAT2.prefetch(at, crate::descriptor::record_key(words));
            }
        }
        None => {}
    }
}

/// Wave 31: [`prefetch_ahead`] of a record the scan listed ([`w31::scan`]):
/// it is known not to be the one seen there, so its meta's `seen` is not
/// read and its words are not hashed again.
#[inline(always)]
pub(super) fn prefetch_listed_words(t: &Table, words: [u32; 3], index: u64, tex: bool) {
    if words[0] != crate::descriptor::VIEW_TAG {
        return;
    }
    match xlat2_at(words) {
        Some(at @ xlat2::At::Dense(i)) => {
            let key = crate::descriptor::record_key(words);
            let image = tex
                && t.slots
                    .get(index as usize)
                    .is_some_and(|meta| matches!(meta.kind.load(Relaxed) & 0x07, 1 | 2));
            if image {
                XLAT2_TEX.prefetch(at, key);
            } else {
                XLAT2.prefetch(at, key);
            }
            crate::descriptor::prefetch_live(i);
        }
        Some(at @ xlat2::At::Hashed) => {
            let key = crate::descriptor::record_key(words);
            if tex && crate::descriptor::is_placed_texture(words) {
                XLAT2_TEX.prefetch(at, key);
            } else if !ring_placed_in(words, xlat2_ring_now()) {
                // H18b-A: an upload ring view is never looked up.
                XLAT2.prefetch(at, key);
            }
        }
        None => {}
    }
}

#[inline(always)]
pub(super) fn prefetch_listed(
    t: &Table,
    page_bytes: &[u8],
    from: usize,
    handle: u64,
    index: u64,
    tex: bool,
) {
    let Some(off) = (handle as usize).checked_sub(from) else {
        return;
    };
    let Some(words) = page_bytes.get(off..off + 12).and_then(words_of) else {
        return;
    };
    prefetch_listed_words(t, words, index, tex);
}
