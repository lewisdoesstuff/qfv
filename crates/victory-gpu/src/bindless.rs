//! T3.1 Phase 1, host side (`VICTORY_VK_BINDLESS_VIEWS=1`, default off;
//! plan `vk/STRUCTURAL-REWRITES-PLAN-2026-12-08.md` §4): the view table's
//! events. A child of `vkdesc` (it translates views the way the slot path
//! does, with that module's private pieces).
//!
//! The shader reads the title's record from the card copy of the view heap
//! (`t251`) and finds entry `i`'s view in the view table
//! (`victory_vk::desc::view_table`). The host writes an entry only when its
//! **view** changes:
//!
//! | event | hook | here |
//! |---|---|---|
//! | entry made | `descriptor::Views::entry` | [`made`]: noted (under the view lock nothing is translated) |
//! | record written | `descriptor::record` | [`recorded`]: translated into a bank and published, before the title can submit |
//! | release | `descriptor::forget` | [`forgot`]: unpublished, lock-free |
//! | texture swap | `vkdesc::repoint` | [`repoint`]: the entries of the key, into the other bank, flipped |
//! | late texture | `vkdesc::finish_texture_slot`, the pass | pending entries of the key filled |
//! | address remap | the pass (`sync_page_fast`, by table sequence) | entries whose title span changed ([`addr::epoch`](victory_vk::addr::epoch)) |
//!
//! **Locks.** Writers (everything but [`forgot`] and [`made`]) serialize on
//! the index lock ([`Vt::ix`]) and never hold it across the texture table,
//! the resolver or the view lock: textures are looked up (and made) and
//! addresses resolved before it is taken ([`prepare`]). [`forgot`] runs
//! under the title's view lock and takes only the banks' short shard lock.
//!
//! **One flag.** [`records`] decides both the `t251` binding (the heap's
//! records on the card, or the zero page) and the CPU sync's skip of kind-0
//! records ([`skip_kind0`]), so the two never disagree.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use victory_mem::GpuEpoch;
use victory_mem::fxhash::{FxHashMap, FxHashSet};
use victory_vk::backend::Backend;
use victory_vk::desc::view_table::{
    self as table, Banks, Buffers, Clock, HeapCopy, Pick, Records, abi,
};
use victory_vk::desc::{BufferDesc, NullKind};

use super::{Fill, Plan, Shape, buffer_kind, is_buffer_view};
use crate::descriptor::View;
use crate::vk_tex::{TexKey, VkTexture};

// ---- the ABI pin ------------------------------------------------------------

// What the host binds is what the translator reads. W2's constants
// (`emit::VT_DESC_BASE`, `VT_REC_AT`, `VT_CAP`, `GEN_MASK`) are mirrored in
// `view_table::abi` until W2 lands; main then adds their pins here.
const _: () = assert!(abi::SLOT_RECORDS == victory_shader::emit::SLOT_RECORDS);
const _: () = assert!(abi::SLOT_RECORD_VERIFY == victory_shader::emit::SLOT_RECORD_VERIFY);
const _: () = assert!(abi::VIEW_TAG == crate::descriptor::VIEW_TAG);
const _: () = assert!(abi::SLOT_RECORDS > abi::SLOT_RECORD_VERIFY);

/// Whether the switch is on (`VICTORY_VK_BINDLESS_VIEWS=1`).
#[inline]
pub(crate) fn on() -> bool {
    table::requested()
}

// ---- counters -----------------------------------------------------------------

const C_CREATES: usize = 0;
const C_REPOINTS: usize = 1;
const C_REMAPS: usize = 2;
const C_FLIPS: usize = 3;
const C_DEFERRED: usize = 4;
const C_PENDING: usize = 5;
const C_FILLED: usize = 6;
const C_GONE: usize = 7;
const C_OVER: usize = 8;
const C_SAMPLERS: usize = 9;
const C_FORGOTTEN: usize = 10;
const C_SAME: usize = 11;
const C_SWEPT: usize = 12;
const C_CHECK_OK: usize = 13;
/// Four: texture, buffer, constant, null/other.
const C_CHECK_BAD: usize = 14;
const C_CHECK_UNPUB: usize = 18;
const N_COUNTS: usize = 19;
static COUNTS: [AtomicU64; N_COUNTS] = [const { AtomicU64::new(0) }; N_COUNTS];

fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Ordering::Relaxed);
}

// ---- the index (pure) ---------------------------------------------------------

/// What an entry was translated to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Kind {
    Tex,
    Buf,
    Cbv,
    #[default]
    Null,
}

/// One entry's translation, for the events that rewrite it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ent {
    generation: u32,
    /// The texture it names (repoints, late textures).
    key: Option<TexKey>,
    /// That texture's id when written (0: none; the card-budget audit).
    texture: u64,
    /// A buffer or constant view's title span (remaps).
    span: Option<(u64, u64)>,
    /// The address table sequence it was resolved in.
    ver: u64,
    /// The card address it resolved to (0: none).
    card: u64,
    /// Its record's stride and title address.
    stride: u32,
    addr: u64,
    /// Waiting for its texture (`key`) or its address (`span`).
    pending: bool,
    kind: Kind,
}

#[cfg(test)]
impl Ent {
    fn new(generation: u32) -> Ent {
        Ent {
            generation,
            key: None,
            texture: 0,
            span: None,
            ver: 0,
            card: 0,
            stride: 0,
            addr: 0,
            pending: false,
            kind: Kind::Null,
        }
    }
}

/// A 16 MiB region's entries and the table sequence it was last checked at.
#[derive(Default)]
struct Region {
    ents: FxHashSet<u32>,
    ver: u64,
}

/// The reverse indexes of the view table: by texture key, by address
/// region, and what waits. Pure (the tests drive it without a card).
#[derive(Default)]
struct Index {
    ents: Vec<Option<Ent>>,
    by_key: FxHashMap<TexKey, Vec<u32>>,
    /// Pending entries per key.
    pending_keys: FxHashMap<TexKey, u32>,
    by_region: FxHashMap<u64, Region>,
    /// Spans too wide for the epoch stamps: checked at every new table.
    untracked: FxHashSet<u32>,
    /// Entries whose address did not resolve: retried at every new table.
    pending_region: FxHashSet<u32>,
    /// Entries waiting for a bank (both busy): their generation.
    deferred: FxHashMap<u32, u32>,
    last_seq: u64,
}

const REGION_SHIFT: u32 = victory_vk::addr::epoch::COARSE_SHIFT;

/// The regions `[start, start + len)` lies in, `None` if it is too wide
/// for the stamps.
fn regions(start: u64, len: u64) -> Option<std::ops::RangeInclusive<u64>> {
    if !victory_vk::addr::epoch::Epochs::trackable(start, len) {
        return None;
    }
    let last = start.checked_add(len.max(1) - 1)?;
    Some((start >> REGION_SHIFT)..=(last >> REGION_SHIFT))
}

impl Index {
    fn get(&self, i: u32) -> Option<&Ent> {
        self.ents.get(i as usize)?.as_ref()
    }

    /// Entry `i` is `e` now (its old indexing goes).
    fn set(&mut self, i: u32, e: Ent) {
        self.unindex(i);
        if self.ents.len() <= i as usize {
            self.ents.resize(i as usize + 1, None);
        }
        self.ents[i as usize] = Some(e);
        if let Some(k) = e.key {
            self.by_key.entry(k).or_default().push(i);
            if e.pending {
                *self.pending_keys.entry(k).or_default() += 1;
            }
        }
        if let Some((start, len)) = e.span {
            match regions(start, len) {
                Some(rs) => {
                    for r in rs {
                        self.by_region.entry(r).or_default().ents.insert(i);
                    }
                }
                None => {
                    self.untracked.insert(i);
                }
            }
            if e.pending && e.key.is_none() {
                self.pending_region.insert(i);
            }
        }
    }

    /// Entry `i` at `generation` is gone. True if it was there.
    fn remove(&mut self, i: u32, generation: u32) -> bool {
        if self.deferred.get(&i) == Some(&generation) {
            self.deferred.remove(&i);
        }
        if self.get(i).is_none_or(|e| e.generation != generation) {
            return false;
        }
        self.unindex(i);
        self.ents[i as usize] = None;
        true
    }

    fn unindex(&mut self, i: u32) {
        let Some(e) = self.get(i).copied() else {
            return;
        };
        if let Some(k) = e.key {
            if let Some(v) = self.by_key.get_mut(&k) {
                v.retain(|&j| j != i);
                if v.is_empty() {
                    self.by_key.remove(&k);
                }
            }
            if e.pending
                && let Some(n) = self.pending_keys.get_mut(&k)
            {
                *n -= 1;
                if *n == 0 {
                    self.pending_keys.remove(&k);
                }
            }
        }
        if let Some((start, len)) = e.span {
            match regions(start, len) {
                Some(rs) => {
                    for r in rs {
                        if let Some(reg) = self.by_region.get_mut(&r) {
                            reg.ents.remove(&i);
                            if reg.ents.is_empty() {
                                self.by_region.remove(&r);
                            }
                        }
                    }
                }
                None => {
                    self.untracked.remove(&i);
                }
            }
        }
        self.pending_region.remove(&i);
    }

    /// The entries naming `key`, with their generations.
    fn of_key(&self, key: &TexKey) -> Vec<(u32, u32)> {
        self.by_key.get(key).map_or_else(Vec::new, |v| {
            v.iter()
                .filter_map(|&i| self.get(i).map(|e| (i, e.generation)))
                .collect()
        })
    }

    /// Keys an entry waits for.
    fn waiting_keys(&self) -> Vec<TexKey> {
        self.pending_keys.keys().copied().collect()
    }

    /// The entries whose title span changed its translation since they were
    /// resolved (`unchanged(start, len, ver)`: the epoch stamps), checked
    /// region by region; at a new table also the untracked and unresolved
    /// ones. Every region is then current at `seq`.
    fn changed(&mut self, seq: u64, unchanged: impl Fn(u64, u64, u64) -> bool) -> Vec<(u32, u32)> {
        let mut out: FxHashSet<u32> = FxHashSet::default();
        for (&r, reg) in self.by_region.iter_mut() {
            if reg.ver != 0 && unchanged(r << REGION_SHIFT, 1 << REGION_SHIFT, reg.ver) {
                continue;
            }
            for &i in &reg.ents {
                let Some(Some(e)) = self.ents.get(i as usize) else {
                    continue;
                };
                if let Some((start, len)) = e.span
                    && !unchanged(start, len, e.ver)
                {
                    out.insert(i);
                }
            }
            reg.ver = seq;
        }
        if seq != self.last_seq {
            out.extend(self.untracked.iter().copied());
            out.extend(self.pending_region.iter().copied());
            self.last_seq = seq;
        }
        let mut v: Vec<(u32, u32)> = out
            .into_iter()
            .filter_map(|i| self.get(i).map(|e| (i, e.generation)))
            .collect();
        v.sort_unstable();
        v
    }
}

// ---- the state ------------------------------------------------------------------

/// The backend's submission clock.
struct BackendClock<'a>(&'a Backend);

impl Clock for BackendClock<'_> {
    fn submitted(&self) -> GpuEpoch {
        self.0.submit.handle().submitted()
    }
    fn done(&self) -> GpuEpoch {
        self.0.submit.retire().done()
    }
}

/// Why an entry is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    Create,
    Repoint,
    Remap,
    Filled,
    Deferred,
}

struct Vt {
    b: &'static Backend,
    banks: Banks,
    recs: Records,
    bufs: Buffers,
    /// The writers' lock and the reverse indexes.
    ix: Mutex<Index>,
    /// Entries [`made`] noted (translated by the next service).
    made: Mutex<Vec<(u32, u32)>>,
    /// Entries [`forgot`] let go, with the bank it let go: the next service
    /// reads the submitted epoch for that bank (not under the view lock)
    /// and cleans the indexes.
    forgotten: Mutex<Vec<(u32, u32, Option<u8>)>>,
    /// Deferred entries whose busy bank has passed (from the retire queue).
    ready: Mutex<Vec<u32>>,
    /// Something is queued for [`Vt::service`].
    queued: AtomicBool,
    /// The live entries made before the table was are swept in once.
    swept: AtomicBool,
    /// The address table sequence last checked for remaps.
    seq: AtomicU64,
    /// When pending keys were last retried (ms since `t0`).
    retried_ms: AtomicU64,
    t0: std::time::Instant,
    /// Per entry: the texture id it names (0: none), lock-free for the
    /// sync's use stamps.
    tex: Box<[AtomicU32]>,
}

/// `None` inside: the switch is on but the table could not be made.
static VT: OnceLock<Option<Vt>> = OnceLock::new();

/// `t251`'s binding: device address and bytes (the heap's records on the
/// card, or the zero page).
static RECORDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// `u249`'s binding (`VICTORY_VK_BINDLESS_VERIFY=1`).
static VERIFY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// `t251` is bound to the heap's real records: the CPU sync may skip
/// kind-0 records (the one flag).
static BOUND: AtomicBool = AtomicBool::new(false);

/// The table if it was made (never makes it: the hooks under the view lock
/// use this).
fn peek() -> Option<&'static Vt> {
    VT.get().and_then(Option::as_ref)
}

/// The table, made on first use once the backend exists.
fn get() -> Option<&'static Vt> {
    if !on() {
        return None;
    }
    if let Some(v) = VT.get() {
        return v.as_ref();
    }
    let b = super::active()?;
    VT.get_or_init(|| make(b)).as_ref()
}

fn make(b: &'static Backend) -> Option<Vt> {
    let why = if b.heap.slots < abi::VT_SLOTS_END {
        Some("the view heap did not grow")
    } else if b.strides.bytes() < table::STRIDES_BYTES_VT {
        Some("the strides buffer did not grow")
    } else if !victory_vk::submit::prep_wait_on() {
        Some("needs VICTORY_VK_PREP_WAIT (compute batches wait on the prelude's record DMA)")
    } else if victory_shader::emit::slot_view_on()
        || victory_shader::emit::record_index_on()
        || victory_shader::emit::record_views_on()
        || victory_shader::emit::record_roots_on()
    {
        Some(
            "not with the D3D12 record switches (SLOT_VIEW, RECORD_INDEX, RECORD_VIEWS, RECORD_ROOTS)",
        )
    } else if b.heap.gpu_desc().is_some() {
        Some("not with VICTORY_VK_GPU_DESC")
    } else {
        None
    };
    let bufs = match Buffers::new(&b.dev, table::verify_requested()) {
        Ok(x) => x,
        Err(e) => {
            tracing::error!(error = %e, "vk bindless: no zero page / verify buffer: shaders reading t251 are skipped");
            return None;
        }
    };
    let (za, zl) = bufs.zero();
    RECORDS[0].store(za, Ordering::Relaxed);
    RECORDS[1].store(zl, Ordering::Release);
    if let Some((va, vl)) = bufs.verify() {
        VERIFY[0].store(va, Ordering::Relaxed);
        VERIFY[1].store(vl, Ordering::Release);
    }
    let recs = b.strides.vt_records();
    let (Some(recs), None) = (recs, why) else {
        let why = why.unwrap_or("the strides buffer has no records");
        tracing::error!(
            why,
            "vk bindless: the view table is off; t251 reads the zero page and every access takes the slot path"
        );
        eprintln!("victory-gpu: VICTORY_VK_BINDLESS_VIEWS=1 but the view table is off: {why}");
        // The binding still works (zero page): the shaders take the slot
        // path, and the CPU sync keeps translating kind-0 records.
        return Some(Vt::off(b, bufs));
    };
    // Remaps are found by the address table's change stamps.
    victory_vk::addr::epoch::enable();
    tracing::info!(
        cap = abi::VT_CAP,
        base = abi::VT_DESC_BASE,
        verify = table::verify_requested(),
        check = table::check_every(),
        "vk bindless: the view table is on (VICTORY_VK_BINDLESS_VIEWS=1)"
    );
    Some(Vt::new(b, bufs, Some(recs)))
}

impl Vt {
    fn new(b: &'static Backend, bufs: Buffers, recs: Option<Records>) -> Vt {
        let usable = recs.is_some();
        Vt {
            b,
            banks: Banks::new(),
            recs: recs.unwrap_or_else(|| Records::owned(0)),
            bufs,
            ix: Mutex::new(Index::default()),
            made: Mutex::new(Vec::new()),
            forgotten: Mutex::new(Vec::new()),
            ready: Mutex::new(Vec::new()),
            queued: AtomicBool::new(false),
            swept: AtomicBool::new(!usable),
            seq: AtomicU64::new(0),
            retried_ms: AtomicU64::new(0),
            t0: std::time::Instant::now(),
            tex: if usable {
                (0..abi::VT_CAP).map(|_| AtomicU32::new(0)).collect()
            } else {
                Box::new([])
            },
        }
    }

    /// The table that is not kept (its buffers only, for the bindings).
    fn off(b: &'static Backend, bufs: Buffers) -> Vt {
        Vt::new(b, bufs, None)
    }

    /// Entries may be written.
    fn usable(&self) -> bool {
        self.recs.cap() != 0
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Index> {
        self.ix.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Translates entry `i` at `generation` (`view`) and publishes it:
    /// [`prepare`] first (no lock), then the bank write under the index lock.
    fn update(&self, i: u32, generation: u32, view: &View, why: Why, texture: Option<&VkTexture>) {
        // A repoint's caller may hold the texture table: no lookup then.
        let pre = prepare(
            self.b,
            view,
            texture,
            why != Why::Repoint,
            why == Why::Create,
        );
        let named = {
            let mut ix = self.lock();
            self.write(&mut ix, i, generation, view, &pre, why)
        };
        // WP-M28: a texture an entry names is named (a stale one resumes);
        // after the lock (vk_tex may re-point from there).
        if let Some((key, id)) = named {
            crate::vk_tex::on_named(key, id);
        }
    }

    /// The bank write and publish of entry `i` (under the index lock).
    /// Returns the texture it names, if it named one.
    fn write(
        &self,
        ix: &mut Index,
        i: u32,
        generation: u32,
        view: &View,
        pre: &Pre<'_>,
        why: Why,
    ) -> Option<(TexKey, u64)> {
        let clock = BackendClock(self.b);
        // A release since: nothing to write.
        if crate::descriptor::entry_live(i) != generation {
            count(C_GONE, 1);
            ix.remove(i, generation);
            return None;
        }
        let bank = match self.banks.pick(i, &clock) {
            Pick::Bank(b) => b,
            Pick::Busy(until) => {
                ix.deferred.insert(i, generation);
                self.defer(i, until, &clock);
                return None;
            }
        };
        let slot = table::vt_slot(i, bank);
        let out = translate(self.b, slot, view, pre);
        self.recs.store_body(i, out.stride, out.addr);
        let live = || crate::descriptor::entry_live(i) == generation;
        let Some(freed) = self.banks.publish(i, generation, bank, live, |gb| {
            self.recs.store_genbank(i, gb)
        }) else {
            count(C_GONE, 1);
            ix.remove(i, generation);
            return None;
        };
        if let Some(f) = freed {
            self.banks.freed_at(i, f, clock.submitted());
            count(C_FLIPS, 1);
        }
        let texture = pre.tex().map_or(0, |t| t.id());
        self.tex[i as usize].store(pre.tex().map_or(0, |t| t.texture_id().0), Ordering::Relaxed);
        let was_pending = ix
            .get(i)
            .is_some_and(|e| e.pending && e.generation == generation);
        ix.deferred.remove(&i);
        ix.set(
            i,
            Ent {
                generation,
                key: pre.key,
                texture,
                span: out.span,
                ver: pre.ver,
                card: out.card,
                stride: out.stride,
                addr: out.addr,
                pending: out.pending,
                kind: out.kind,
            },
        );
        match why {
            Why::Create => count(C_CREATES, 1),
            Why::Repoint => count(C_REPOINTS, 1),
            Why::Remap => count(C_REMAPS, 1),
            Why::Filled | Why::Deferred => {}
        }
        if out.pending {
            count(C_PENDING, 1);
        } else if was_pending {
            count(C_FILLED, 1);
        }
        pre.key.filter(|_| texture != 0).map(|k| (k, texture))
    }

    /// Both banks of entry `i` are busy: written again once `until` passes
    /// (the retire queue only queues it; a service writes it).
    fn defer(&self, i: u32, until: GpuEpoch, clock: &BackendClock<'_>) {
        let until = if until == table::UNKNOWN {
            clock.submitted()
        } else {
            until
        };
        count(C_DEFERRED, 1);
        self.b.submit.retire().after(
            until,
            Box::new(move || {
                if let Some(v) = peek() {
                    v.ready.lock().unwrap_or_else(|e| e.into_inner()).push(i);
                    v.queued.store(true, Ordering::Release);
                }
            }),
        );
    }

    /// Everything queued: index clean-ups, entries made elsewhere, deferred
    /// banks, and (with `seq`, a new address table) remaps; pending textures
    /// at most every 50 ms. No lock is held on entry.
    fn service(&self, seq: Option<u64>) {
        if !self.usable() {
            return;
        }
        if !self.swept.load(Ordering::Acquire) && !self.swept.swap(true, Ordering::AcqRel) {
            let live = crate::descriptor::live_entries(abi::VT_CAP);
            count(C_SWEPT, live.len() as u64);
            for (i, g) in live {
                if table::gen_of(self.banks.published(i)) != g
                    && let Some(view) = crate::descriptor::entry_view(i, g)
                {
                    self.update(i, g, &view, Why::Create, None);
                }
            }
        }
        if self.queued.load(Ordering::Acquire) && self.queued.swap(false, Ordering::AcqRel) {
            let gone =
                std::mem::take(&mut *self.forgotten.lock().unwrap_or_else(|e| e.into_inner()));
            if !gone.is_empty() {
                // Read after every release's store: covers whatever could
                // still read the banks they let go.
                let now = BackendClock(self.b).submitted();
                let mut ix = self.lock();
                for (i, g, bank) in gone {
                    if let Some(bank) = bank {
                        self.banks.freed_at(i, bank, now);
                    }
                    ix.remove(i, g);
                }
            }
            let made = std::mem::take(&mut *self.made.lock().unwrap_or_else(|e| e.into_inner()));
            for (i, g) in made {
                if table::gen_of(self.banks.published(i)) != g
                    && let Some(view) = crate::descriptor::entry_view(i, g)
                {
                    self.update(i, g, &view, Why::Create, None);
                }
            }
            let ready = std::mem::take(&mut *self.ready.lock().unwrap_or_else(|e| e.into_inner()));
            for i in ready {
                let g = {
                    let ix = self.lock();
                    ix.deferred
                        .get(&i)
                        .copied()
                        .or_else(|| ix.get(i).map(|e| e.generation))
                };
                if let Some(g) = g
                    && let Some(view) = crate::descriptor::entry_view(i, g)
                {
                    self.update(i, g, &view, Why::Deferred, None);
                }
            }
        }
        if let Some(seq) = seq
            && self.seq.swap(seq, Ordering::AcqRel) != seq
        {
            let changed = self.lock().changed(seq, |s, l, v| {
                victory_vk::addr::epoch::span_unchanged(s, l, v)
            });
            for (i, g) in changed {
                self.remap(i, g);
            }
        }
        let now = self.t0.elapsed().as_millis() as u64 + 1;
        let last = self.retried_ms.load(Ordering::Relaxed);
        if now.saturating_sub(last) >= 50
            && self
                .retried_ms
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let keys = self.lock().waiting_keys();
            for key in keys {
                // Looked up only (made by whatever made it); no lock held.
                if let Some(t) = crate::vk_tex::global().lookup(&key) {
                    self.fill_key(&key, &t, Why::Filled);
                }
            }
        }
    }

    /// Entry `i`'s title span changed its translation: resolved again, and
    /// written again (into the other bank) only if its card address moved.
    fn remap(&self, i: u32, g: u32) {
        let Some(view) = crate::descriptor::entry_view(i, g) else {
            return;
        };
        let pre = prepare(self.b, &view, None, true, false);
        let mut ix = self.lock();
        let Some(e) = ix.get(i).copied().filter(|e| e.generation == g) else {
            return;
        };
        let card = pre.resolved.map_or(0, |(c, _)| c);
        if card == e.card && card != 0 {
            count(C_SAME, 1);
            ix.set(i, Ent { ver: pre.ver, ..e });
            return;
        }
        let _ = self.write(&mut ix, i, g, &view, &pre, Why::Remap);
    }

    /// The entries of `key` are written again against `t`.
    fn fill_key(&self, key: &TexKey, t: &Arc<VkTexture>, why: Why) {
        let ents = self.lock().of_key(key);
        for (i, g) in ents {
            if let Some(view) = crate::descriptor::entry_view(i, g) {
                self.update(i, g, &view, why, Some(t.as_ref()));
            }
        }
    }
}

// ---- translation -------------------------------------------------------------

/// A view's translation inputs, found before the index lock: the plan, the
/// resolved card address, the texture (made if allowed).
struct Pre<'a> {
    plan: Plan,
    resolved: Option<(u64, victory_mem::Class)>,
    ver: u64,
    key: Option<TexKey>,
    texture: Option<TexRef<'a>>,
}

/// The texture a view names: the caller's (a repoint, a late texture) or
/// the table's.
enum TexRef<'a> {
    Given(&'a VkTexture),
    Owned(Arc<VkTexture>),
}

impl Pre<'_> {
    fn tex(&self) -> Option<&VkTexture> {
        self.texture.as_ref().map(|t| match t {
            TexRef::Given(t) => *t,
            TexRef::Owned(t) => t.as_ref(),
        })
    }
}

/// [`Pre`] for `view`: `given` is the texture of its key if the caller has
/// it; else the table is asked if `look` (and the texture made if
/// `create`, as the slot path makes it on first use).
fn prepare<'a>(
    b: &Backend,
    view: &View,
    given: Option<&'a VkTexture>,
    look: bool,
    create: bool,
) -> Pre<'a> {
    let buffer_base = |r: usize| {
        crate::resource::buffer_bytes(r as crate::object::This).map(|(base, _)| base as u64)
    };
    let plan = super::plan(view, buffer_base);
    let mut pre = Pre {
        plan,
        resolved: None,
        ver: 0,
        key: None,
        texture: None,
    };
    let span = match plan {
        Plan::Cbv { address, size } if size > 0 => Some((address, u64::from(size))),
        Plan::Buffer { address, len, .. } if len > 0 => Some((address, len)),
        _ => None,
    };
    if let Some((address, len)) = span {
        let mut s = b.addr();
        pre.resolved = super::resolve_with(b, Some(&mut s), address, len);
        pre.ver = s.seq();
    }
    if let Plan::Texture { .. } = plan {
        let source = super::texture_source(view);
        pre.key = source.as_ref().map(|s| s.key);
        pre.texture = match (given, source) {
            (Some(t), Some(s)) if t.key() == s.key => Some(TexRef::Given(t)),
            (_, Some(s)) if look => {
                crate::vk_tex::register();
                let textures = crate::vk_tex::global();
                textures
                    .lookup(&s.key)
                    .or_else(|| {
                        create
                            .then(|| textures.get_or_create(s.key, &s.desc, s.address).ok())
                            .flatten()
                    })
                    .map(TexRef::Owned)
            }
            _ => None,
        };
    }
    pre
}

/// What a bank write came to.
#[derive(Default)]
struct Out {
    stride: u32,
    addr: u64,
    card: u64,
    span: Option<(u64, u64)>,
    pending: bool,
    kind: Kind,
}

/// The title range a class B buffer view pins while a slot names it.
fn pin(class: victory_mem::Class, address: u64, len: u64) -> Option<victory_mem::Range> {
    (class == victory_mem::Class::Section).then_some(victory_mem::Range::new(address, len))
}

/// A null of `kind` into view-table slot `slot` (all bindings follow: the
/// image array's null when it held an image), letting go of what it named.
fn put_null(b: &Backend, slot: u32, kind: NullKind) {
    b.views.slot_cleared(slot);
    if let Ok(Some(old)) = b.heap.write_null(slot, kind) {
        b.engine.unpin(old);
    }
}

/// A buffer descriptor into view-table slot `slot`, pinning its class B
/// range (as `put_buffer_fast`). False if the heap refused it.
fn put_buffer(b: &Backend, slot: u32, d: &BufferDesc, title: Option<victory_mem::Range>) -> bool {
    b.views.slot_cleared(slot);
    match b.heap.write_buffer(&b.dev, slot, d, title) {
        Ok(old) => {
            if title.is_some() {
                crate::vk_tex::sparse_dup::stamp(slot, crate::vk_tex::sparse_dup::kind_of(d));
            }
            if old != title {
                if let Some(t) = title {
                    b.engine.pin(t);
                }
                if let Some(o) = old {
                    b.engine.unpin(o);
                }
            }
            true
        }
        Err(_) => false,
    }
}

/// Writes `view` into view-table slot `slot` as the slot path writes a title
/// slot (`write_view_out`, without BDA records): bindings 0-2 and the
/// record's stride and address.
fn translate(b: &Backend, slot: u32, view: &View, pre: &Pre<'_>) -> Out {
    let texel_array = b.heap.has_texel_array();
    let mut texel: Option<BufferDesc> = None;
    let mut out = Out::default();
    match pre.plan {
        Plan::Cbv { address, size } => {
            let len = u64::from(size);
            out.kind = Kind::Cbv;
            out.span = (len > 0).then_some((address, len));
            let wrote = match pre.resolved {
                Some((card, class)) if len > 0 => {
                    out.card = card;
                    put_buffer(
                        b,
                        slot,
                        &BufferDesc::Cbv { address: card, len },
                        pin(class, address, len),
                    )
                }
                _ => false,
            };
            if !wrote {
                out.pending = len > 0 && pre.resolved.is_none();
                put_null(b, slot, NullKind::Uniform);
            }
        }
        Plan::Buffer {
            address,
            len,
            shape,
            writable,
            stride,
        } => {
            let both = texel_array && matches!(shape, Shape::Texel(_));
            let kind = if both {
                NullKind::Storage
            } else {
                buffer_kind(shape, writable)
            };
            out.kind = Kind::Buf;
            out.span = (len > 0).then_some((address, len));
            let wrote = match pre.resolved {
                Some((card, class)) if len > 0 => {
                    out.card = card;
                    let desc = match shape {
                        Shape::Texel(format) if both => {
                            texel = Some(BufferDesc::Texel {
                                address: card,
                                len,
                                format,
                                writable,
                            });
                            BufferDesc::Storage {
                                address: card,
                                len,
                                writable,
                            }
                        }
                        Shape::Storage => BufferDesc::Storage {
                            address: card,
                            len,
                            writable,
                        },
                        Shape::Texel(format) => BufferDesc::Texel {
                            address: card,
                            len,
                            format,
                            writable,
                        },
                    };
                    put_buffer(b, slot, &desc, pin(class, address, len))
                }
                _ => false,
            };
            if !wrote {
                texel = None;
                out.pending = len > 0 && pre.resolved.is_none();
                put_null(b, slot, kind);
            }
            if is_buffer_view(kind) {
                out.stride = stride;
                out.addr = address;
            }
        }
        Plan::Texture { unordered } => {
            out.kind = Kind::Tex;
            let mut old = None;
            let filled = super::fill(b, slot, view, unordered, pre.tex(), &mut old);
            if let Some(o) = old {
                b.engine.unpin(o);
            }
            out.pending = matches!(filled, Fill::Pending) && pre.key.is_some();
        }
        Plan::Sampler => {
            // A sampler in the view heap: nothing a view read finds.
            count(C_SAMPLERS, 1);
            put_null(b, slot, NullKind::SampledImage);
        }
        Plan::Null(kind) => put_null(b, slot, kind),
        Plan::Accel(console_va) => {
            let (host_va, tag) = if crate::vkrt::requested() && console_va != 0 {
                (
                    crate::vkrt::tlas_for_slot(console_va, slot),
                    crate::vkrt::accel_tag(console_va),
                )
            } else {
                (0, 0)
            };
            b.views.slot_cleared(slot);
            match b.heap.write_accel(&b.dev, slot, host_va, tag) {
                Ok(old) => {
                    if let Some(o) = old {
                        b.engine.unpin(o);
                    }
                }
                Err(_) => put_null(b, slot, NullKind::SampledImage),
            }
        }
    }
    if texel_array {
        let _ = b.heap.write_texel(&b.dev, slot, texel.as_ref());
    }
    out
}

// ---- the hooks ----------------------------------------------------------------

/// `Views::entry` made entry `i` at `generation` (under the view lock: only
/// noted).
pub(crate) fn made(i: u32, generation: u32) {
    if !on() {
        return;
    }
    let Some(v) = peek().filter(|v| v.usable()) else {
        return;
    };
    if i >= abi::VT_CAP {
        count(C_OVER, 1);
        return;
    }
    v.made
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((i, generation));
    v.queued.store(true, Ordering::Release);
}

/// `forget` let entry `i` at `generation` go (under the view lock): its
/// record reads null from now. Takes only the banks' shard lock and the
/// queue's; the bank let go stays unpickable ([`table::UNKNOWN`]) until the
/// next service reads the submitted epoch for it.
pub(crate) fn forgot(i: u32, generation: u32) {
    if !on() || i >= abi::VT_CAP {
        return;
    }
    let Some(v) = peek().filter(|v| v.usable()) else {
        return;
    };
    let bank = v
        .banks
        .unpublish(i, Some(generation), |gb| v.recs.store_genbank(i, gb));
    v.tex[i as usize].store(0, Ordering::Relaxed);
    count(C_FORGOTTEN, 1);
    v.forgotten
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((i, generation, bank));
    v.queued.store(true, Ordering::Release);
}

/// `record` wrote a record naming entry `i` at `generation` (`view`): the
/// entry is translated now unless it holds that generation already.
pub(crate) fn recorded(i: u32, generation: u32, view: &View) {
    let Some(v) = get().filter(|v| v.usable()) else {
        return;
    };
    if i >= abi::VT_CAP {
        count(C_OVER, 1);
        return;
    }
    if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return;
    }
    if table::gen_of(v.banks.published(i)) != generation {
        v.update(i, generation, view, Why::Create, None);
    }
    v.service(None);
}

/// The texture of `key` is `t` now (`vkdesc::repoint`, before the caller
/// reads the submitted epoch and retires the old image): every entry naming
/// the key goes to its other bank, against `t`.
pub(crate) fn repoint(key: TexKey, t: &VkTexture) {
    let Some(v) = get().filter(|v| v.usable()) else {
        return;
    };
    let ents = v.lock().of_key(&key);
    for (i, g) in ents {
        if let Some(view) = crate::descriptor::entry_view(i, g) {
            v.update(i, g, &view, Why::Repoint, Some(t));
        }
    }
}

/// A slot of the slot path showed the texture of `key` (`t`): entries that
/// waited for it are filled.
pub(crate) fn texture_filled(key: TexKey, t: &Arc<VkTexture>) {
    let Some(v) = peek().filter(|v| v.usable()) else {
        return;
    };
    let waiting = v.lock().pending_keys.contains_key(&key);
    if waiting {
        v.fill_key(&key, t, Why::Filled);
    }
}

/// The sync's pass (`sync_page_fast`, each page): the queued work, and the
/// remaps of a new address table (`seq`). Atomics only when there is none.
pub(crate) fn pass(seq: Option<u64>) {
    let Some(v) = peek() else {
        return;
    };
    let new_seq = seq.is_some_and(|s| v.seq.load(Ordering::Relaxed) != s);
    let swept = v.swept.load(Ordering::Relaxed);
    if !new_seq && swept && !v.queued.load(Ordering::Acquire) {
        let now = v.t0.elapsed().as_millis() as u64 + 1;
        if now.saturating_sub(v.retried_ms.load(Ordering::Relaxed)) < 50 {
            return;
        }
    }
    v.service(seq);
}

// ---- t251's records: the ring's VRAM copy, or our own copy -------------------

/// Where `t251` finds the view heap's records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Home {
    /// The ring's VRAM copy holds the whole heap: the heap's device address
    /// there (no extra memory, the ring's DMA sync keeps it).
    Ring(u64),
    /// It does not (run 1674: the heap's first 11 MB sit before the
    /// `0x8404` ring, its last 27 MB in it): our own copy ([`Mirror`]).
    Copy,
}

/// The heap `[start, start + bytes)` against the ring's VRAM copy (`ring`:
/// its title address, bytes and device address).
fn home_of(start: u64, bytes: u64, ring: Option<(u64, u64, u64)>) -> Home {
    let Some((at, len, vram)) = ring else {
        return Home::Copy;
    };
    match start.checked_add(bytes) {
        Some(end) if start >= at && end <= at.saturating_add(len) => {
            Home::Ring(vram + (start - at))
        }
        _ => Home::Copy,
    }
}

/// Our copy of the view heap `[start, end)` (`HeapCopy`, ReBAR): filled
/// whole when the heap is claimed, then written by the heap sync
/// (`descriptor::sync_pages`) with every page it reads: the pages the
/// memory engine's CPU watch reports (the part before the ring) and the
/// ones the ring's `GetWriteWatch` reports (the part in it), on the submit
/// thread or the background sync threads, always before the submit that
/// follows. So the copy holds exactly the bytes the slot path translates.
struct Mirror {
    start: u64,
    end: u64,
    copy: &'static HeapCopy,
}

impl Mirror {
    fn new(start: u64, bytes: u64, copy: &'static HeapCopy) -> Option<Mirror> {
        let end = start.checked_add(bytes)?;
        (copy.len() >= bytes).then_some(Mirror { start, end, copy })
    }

    /// Title bytes `bytes` at title address `from`: their part inside the
    /// heap is copied. Whether anything was.
    #[inline]
    fn put(&self, from: u64, bytes: &[u8]) -> bool {
        let to = from.saturating_add(bytes.len() as u64);
        let (f, t) = (from.max(self.start), to.min(self.end));
        if f >= t {
            return false;
        }
        let part = &bytes[(f - from) as usize..(t - from) as usize];
        self.copy.write(f - self.start, part) != 0
    }

    /// The whole heap from the title (`read`: title address, out -> read).
    /// A chunk that can't be read is tried page by page; a page that still
    /// can't is zeroed (a zero record is not ours: the shader takes the slot
    /// path) and counted. Bytes read and zeroed.
    fn fill(&self, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> (u64, u64) {
        const CHUNK: usize = 64 << 10;
        const PAGE: usize = 4096;
        let mut buf = vec![0u8; CHUNK];
        let (mut ok, mut zeroed) = (0u64, 0u64);
        let mut at = self.start;
        while at < self.end {
            let n = ((self.end - at) as usize).min(CHUNK);
            let b = &mut buf[..n];
            if read(at, b) {
                ok += n as u64;
            } else {
                for (k, page) in b.chunks_mut(PAGE).enumerate() {
                    if read(at + (k * PAGE) as u64, page) {
                        ok += page.len() as u64;
                    } else {
                        page.fill(0);
                        zeroed += page.len() as u64;
                    }
                }
            }
            self.copy.write(at - self.start, b);
            at += n as u64;
        }
        HeapCopy::fence();
        (ok, zeroed)
    }
}

/// The mirrored heap (`None`: `t251` reads the ring's VRAM copy or the zero
/// page). The page writes take it shared; a fill or a release takes it
/// alone, so no page write lands under a fill's older bytes.
static MIRROR: RwLock<Option<Mirror>> = RwLock::new(None);
/// [`MIRROR`] is `Some` (the page hook's lock-free gate).
static MIRRORING: AtomicBool = AtomicBool::new(false);
/// The copy made last (kept for the process: a later heap of no more
/// bytes reuses it; a larger one gets a new copy and this one stays for
/// the submissions that may still read it).
static COPY: Mutex<Option<&'static HeapCopy>> = Mutex::new(None);
/// Mirrored pages and bytes (the 10 s line).
static MIRRORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The heap sync read title bytes `bytes` at `from`: copied into our copy
/// of the view heap if it is mirrored. Whether anything was (the caller
/// fences once after its pages). A load and a return with the switch off.
#[inline]
pub(crate) fn mirror_page(from: usize, bytes: &[u8]) -> bool {
    if !MIRRORING.load(Ordering::Acquire) {
        return false;
    }
    let g = MIRROR.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else {
        return false;
    };
    let wrote = m.put(from as u64, bytes);
    if wrote {
        MIRRORED[0].fetch_add(1, Ordering::Relaxed);
        MIRRORED[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
    }
    wrote
}

/// A copy of at least `bytes` (the last one if it is big enough).
fn copy_for(b: &Backend, bytes: u64) -> Option<&'static HeapCopy> {
    let mut c = COPY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = *c
        && h.len() >= bytes
    {
        return Some(h);
    }
    match HeapCopy::new(&b.dev, bytes) {
        Ok(h) => {
            let h: &'static HeapCopy = Box::leak(Box::new(h));
            *c = Some(h);
            Some(h)
        }
        Err(e) => {
            tracing::error!(error = %e, mb = bytes >> 20, "vk bindless: no copy of the view heap's records");
            None
        }
    }
}

/// Mirrors the view heap `[start, start + bytes)`: our copy, filled whole
/// from the title under the lock, then published to the page hook. The
/// copy's device address.
fn mirror_heap(b: &Backend, start: u64, bytes: u64) -> Option<u64> {
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    MIRRORING.store(false, Ordering::Release);
    *g = None;
    let copy = copy_for(b, bytes)?;
    let m = Mirror::new(start, bytes, copy)?;
    // Published (and the gate opened) before the fill, the lock still held:
    // a page the sync reads meanwhile waits for the lock and then writes its
    // bytes over the fill's. With the gate shut it would be dropped, and the
    // fill's older bytes kept.
    let m = &*g.insert(m);
    MIRRORING.store(true, Ordering::Release);
    let t0 = std::time::Instant::now();
    let (read, zeroed) = m.fill(|at, out| crate::descriptor::read_heap_bytes(at as usize, out));
    let address = copy.address();
    drop(g);
    let ms = t0.elapsed().as_millis() as u64;
    if zeroed == 0 {
        tracing::info!(
            start = format_args!("{start:#x}"),
            mb = bytes >> 20,
            read_mb = read >> 20,
            ms,
            "vk bindless: the view heap's records copied whole into t251's own copy"
        );
    } else {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            mb = bytes >> 20,
            read_mb = read >> 20,
            zeroed_kb = zeroed >> 10,
            ms,
            "vk bindless: the view heap's records copied into t251's own copy; unreadable pages zeroed (their records take the slot path)"
        );
    }
    Some(address)
}

/// Stops mirroring (the next claim mirrors again).
fn drop_mirror() {
    if !MIRRORING.load(Ordering::Acquire) {
        return;
    }
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    MIRRORING.store(false, Ordering::Release);
    *g = None;
}

/// `t251` names `bytes` of records at `address` (the one flag set).
fn bind(address: u64, bytes: u64) {
    RECORDS[0].store(address, Ordering::Relaxed);
    RECORDS[1].store(bytes, Ordering::Release);
    BOUND.store(true, Ordering::Release);
}

/// The title's view heap is claimed (`vkdesc::heap_made`): its records
/// (`placed`, `count` records of 32 bytes) are bound as `t251`: in the
/// ring's VRAM copy when it holds them whole, else in our own copy
/// ([`Mirror`]); the zero page if neither can be had.
pub(crate) fn heap_claimed(placed: Option<victory_mem::Range>, count_: u32) {
    let Some(v) = get() else {
        return;
    };
    let bytes = u64::from(count_) * u64::from(abi::RECORD_BYTES);
    let home = placed.filter(|_| v.usable()).map(|r| {
        (
            r.start,
            home_of(r.start, bytes, crate::vk_arenas::ring_vram_at()),
        )
    });
    let at = match home {
        None => {
            drop_mirror();
            None
        }
        Some((_, Home::Ring(address))) => {
            drop_mirror();
            Some((address, "the ring's VRAM copy"))
        }
        Some((start, Home::Copy)) => mirror_heap(v.b, start, bytes).map(|a| (a, "its own copy")),
    };
    match at {
        Some((address, copy)) => {
            bind(address, bytes);
            tracing::info!(
                address = format_args!("{address:#x}"),
                mb = bytes >> 20,
                copy,
                "vk bindless: t251 names the view heap's records"
            );
        }
        None => {
            unbind(v);
            let why = if !v.usable() {
                "the view table is off"
            } else if placed.is_none() {
                "the view heap is not placed"
            } else {
                "no copy of the view heap's records could be made"
            };
            tracing::warn!(
                why,
                "vk bindless: t251 reads the zero page; every access takes the slot path"
            );
        }
    }
}

fn unbind(v: &Vt) {
    BOUND.store(false, Ordering::Release);
    let (za, zl) = v.bufs.zero();
    RECORDS[0].store(za, Ordering::Relaxed);
    RECORDS[1].store(zl, Ordering::Release);
}

/// The title's view heap is gone (`vkdesc::heap_gone`): `t251` reads the
/// zero page until the next one is claimed.
pub(crate) fn heap_released() {
    if let Some(v) = peek() {
        unbind(v);
        drop_mirror();
    }
}

/// The one flag: `t251` names the heap's real records, so the sync may
/// skip kind-0 records (not while verifying: the picture then comes from
/// the slot path).
#[inline]
pub(crate) fn skip_kind0() -> bool {
    on() && BOUND.load(Ordering::Acquire) && !table::verify_requested()
}

/// Whether the sync skips record `words`: exactly the view table's records
/// (`view_table::vt_record`, W2's `emit::vt_record`: our tag, kind 0, a
/// non-zero generation, an entry below the cap), which the shaders read
/// through the table. The entry's texture id (0: none) for the use stamps.
#[inline]
pub(crate) fn skips(words: [u32; 3]) -> Option<u32> {
    if !table::vt_record(words) {
        return None;
    }
    let i = words[1] as usize;
    Some(peek().map_or(0, |v| v.tex.get(i).map_or(0, |t| t.load(Ordering::Relaxed))))
}

/// `VICTORY_VK_BINDLESS_CHECK=n`: whether this changed kind-0 slot is
/// checked (every `n`-th).
pub(crate) fn check_due() -> bool {
    let n = table::check_every();
    if n == 0 {
        return false;
    }
    static AT: AtomicU64 = AtomicU64::new(0);
    AT.fetch_add(1, Ordering::Relaxed) % n == 0
}

/// The checker: title slot `slot` was just translated the old way from
/// record `words` (kind 0); its bytes (bindings 0-2, stride and address)
/// against entry `i`'s published bank.
pub(crate) fn check(b: &Backend, slot: u32, words: [u32; 3]) {
    let Some(v) = peek().filter(|v| v.usable()) else {
        return;
    };
    let [_, i, g] = words;
    let gb = v.banks.published(i);
    if gb == 0 || table::gen_of(gb) != g & abi::GEN_MASK {
        count(C_CHECK_UNPUB, 1);
        return;
    }
    let vs = table::vt_slot(i, table::bank_of(gb));
    let (stride, addr) = v
        .lock()
        .get(i)
        .filter(|e| e.generation == g)
        .map_or((0, 0), |e| (e.stride, e.addr));
    // AMD Blocker 1: a wide heap's slots compare at their full width.
    let same = if b.heap.is_wide() {
        b.heap.slots_same(slot, vs)
    } else {
        b.heap.slot_bytes(slot) == b.heap.slot_bytes(vs)
            && b.heap.texel_slot_bytes(slot) == b.heap.texel_slot_bytes(vs)
            && b.heap.image_slot_bytes(slot) == b.heap.image_slot_bytes(vs)
    } && b.strides.get(slot) == (stride, addr);
    if same {
        count(C_CHECK_OK, 1);
        return;
    }
    let k = match super::kind_at(slot) {
        Some(NullKind::SampledImage | NullKind::StorageImage) => 0,
        Some(NullKind::Storage | NullKind::StorageTexel | NullKind::UniformTexel) => 1,
        Some(NullKind::Uniform) => 2,
        None => 3,
    };
    count(C_CHECK_BAD + k, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            slot,
            entry = i,
            generation = g,
            slot_bytes = ?b.heap.slot_bytes(slot),
            vt_bytes = ?b.heap.slot_bytes(vs),
            slot_strides = ?b.strides.get(slot),
            vt_strides = ?(stride, addr),
            "vk bindless check: a slot and its view-table entry differ (first 16)"
        );
    }
}

/// Whether a stage reading root view `slot` can be given it (`t251`, and
/// `u249` with the verify buffer).
pub(crate) fn binds(slot: u8) -> bool {
    if !on() || get().is_none() {
        return false;
    }
    if slot == abi::SLOT_RECORDS {
        return RECORDS[1].load(Ordering::Acquire) != 0;
    }
    slot == abi::SLOT_RECORD_VERIFY && VERIFY[1].load(Ordering::Acquire) != 0
}

/// `t251`'s device address and bytes now.
pub(crate) fn records_view() -> (u64, u64) {
    let len = RECORDS[1].load(Ordering::Acquire);
    (RECORDS[0].load(Ordering::Relaxed), len)
}

/// `u249`'s device address and bytes (0, 0: none).
pub(crate) fn verify_view() -> (u64, u64) {
    let len = VERIFY[1].load(Ordering::Acquire);
    (VERIFY[0].load(Ordering::Relaxed), len)
}

/// For the card-budget audit (`vkdesc::slots_naming`): how many entries
/// name each `(key, texture id)`.
pub(crate) fn naming(keys: &[(TexKey, u64)], totals: &mut [u32]) {
    let Some(v) = peek().filter(|v| v.usable()) else {
        return;
    };
    let ix = v.lock();
    for (n, (key, id)) in keys.iter().enumerate() {
        let Some(list) = ix.by_key.get(key) else {
            continue;
        };
        let c = list
            .iter()
            .filter(|&&i| {
                ix.get(i)
                    .is_some_and(|e| e.texture == 0 || e.texture == *id)
            })
            .count();
        if let Some(t) = totals.get_mut(n) {
            *t += c as u32;
        }
    }
}

/// The 10 s line (nothing with the switch off).
pub(crate) fn log_10s() {
    let Some(v) = peek() else {
        return;
    };
    let c: [u64; N_COUNTS] = std::array::from_fn(|k| COUNTS[k].swap(0, Ordering::Relaxed));
    let (kinds, keys, regions, pending_keys, deferred) = {
        let ix = v.lock();
        let mut kinds = [0usize; 4];
        for e in ix.ents.iter().flatten() {
            kinds[e.kind as usize] += 1;
        }
        (
            kinds,
            ix.by_key.len(),
            ix.by_region.len(),
            ix.pending_keys.len(),
            ix.deferred.len(),
        )
    };
    tracing::info!(
        bound = BOUND.load(Ordering::Relaxed),
        usable = v.usable(),
        mirrored = %format_args!(
            "{} pages {:.1} MB",
            MIRRORED[0].swap(0, Ordering::Relaxed),
            MIRRORED[1].swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
        ),
        entries = %format_args!("tex={} buf={} cbv={} null={}", kinds[0], kinds[1], kinds[2], kinds[3]),
        keys,
        regions,
        pending_keys,
        deferred_now = deferred,
        "vk bindless (10 s): creates={} repoints={} remaps={} same={} flips={} deferred={} pending={} filled={} gone={} over={} samplers={} forgotten={} swept={}",
        c[C_CREATES],
        c[C_REPOINTS],
        c[C_REMAPS],
        c[C_SAME],
        c[C_FLIPS],
        c[C_DEFERRED],
        c[C_PENDING],
        c[C_FILLED],
        c[C_GONE],
        c[C_OVER],
        c[C_SAMPLERS],
        c[C_FORGOTTEN],
        c[C_SWEPT],
    );
    if table::check_every() != 0 {
        tracing::info!(
            "vk bindless check (10 s): ok={} bad=[tex={} buf={} cbv={} null={}] unpublished={}",
            c[C_CHECK_OK],
            c[C_CHECK_BAD],
            c[C_CHECK_BAD + 1],
            c[C_CHECK_BAD + 2],
            c[C_CHECK_BAD + 3],
            c[C_CHECK_UNPUB],
        );
    }
    if let Some(d) = v.bufs.verify_delta() {
        let parts: Vec<String> = abi::VERIFY_NAMES
            .iter()
            .zip(d)
            .map(|(name, n)| format!("{name}={n}"))
            .collect();
        // The gate: wrong = missed = 0 over a city loop.
        tracing::info!("vk bindless verify: {} (10 s)", parts.join(" "));
    }
    // A pass for the pending textures and queued work, even with no sync.
    v.service(None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: usize) -> TexKey {
        TexKey::Resource(0x1000 + n)
    }

    fn tex_ent(g: u32, k: TexKey, pending: bool) -> Ent {
        Ent {
            key: Some(k),
            pending,
            kind: Kind::Tex,
            ..Ent::new(g)
        }
    }

    fn buf_ent(g: u32, start: u64, len: u64, ver: u64) -> Ent {
        Ent {
            span: Some((start, len)),
            ver,
            card: 0xc000_0000 + start,
            kind: Kind::Buf,
            ..Ent::new(g)
        }
    }

    #[test]
    fn a_repoint_finds_exactly_the_entries_of_its_key() {
        let mut ix = Index::default();
        ix.set(1, tex_ent(5, key(1), false));
        ix.set(2, tex_ent(6, key(2), false));
        ix.set(3, tex_ent(7, key(1), false));
        assert_eq!(ix.of_key(&key(1)), vec![(1, 5), (3, 7)]);
        assert_eq!(ix.of_key(&key(2)), vec![(2, 6)]);
        assert!(ix.of_key(&key(3)).is_empty());
        // Entry 3 is reused for another key: it leaves key 1.
        ix.set(3, tex_ent(8, key(2), false));
        assert_eq!(ix.of_key(&key(1)), vec![(1, 5)]);
        assert_eq!(ix.of_key(&key(2)), vec![(2, 6), (3, 8)]);
    }

    #[test]
    fn a_release_cleans_every_index_and_a_stale_release_is_ignored() {
        let mut ix = Index::default();
        ix.set(4, tex_ent(1, key(4), true));
        ix.set(5, buf_ent(1, 0x10_0000, 0x100, 3));
        assert_eq!(ix.waiting_keys(), vec![key(4)]);
        // A release of an older generation changes nothing.
        assert!(!ix.remove(4, 0));
        assert_eq!(ix.of_key(&key(4)), vec![(4, 1)]);
        assert!(ix.remove(4, 1));
        assert!(ix.of_key(&key(4)).is_empty());
        assert!(ix.waiting_keys().is_empty());
        assert!(ix.by_key.is_empty());
        assert!(ix.remove(5, 1));
        assert!(ix.by_region.is_empty());
        assert!(ix.get(5).is_none());
        // The entry made again at a new generation is indexed afresh.
        ix.set(5, buf_ent(2, 0x10_0000, 0x100, 4));
        assert_eq!(ix.get(5).map(|e| e.generation), Some(2));
        assert_eq!(ix.by_region.len(), 1);
    }

    #[test]
    fn a_remap_rewrites_exactly_the_entries_in_the_changed_span() {
        let mut ix = Index::default();
        // Two entries in one 16 MiB region, one in another.
        ix.set(10, buf_ent(1, 0x100_0000, 0x1000, 5));
        ix.set(11, buf_ent(1, 0x180_0000, 0x1000, 5));
        ix.set(12, buf_ent(1, 0x300_0000, 0x1000, 5));
        // The first pass sees every region (never checked).
        let all = ix.changed(6, |_, _, _| true);
        assert!(all.is_empty(), "stamps say nothing changed: {all:?}");
        // A change stamped on [0x180_0000, 0x180_1000) at 7.
        let changed_at = |s: u64, l: u64, v: u64| {
            let (cs, ce, seq) = (0x180_0000u64, 0x180_1000u64, 7u64);
            let hits = s < ce && cs < s + l;
            !(hits && v < seq)
        };
        assert_eq!(ix.changed(7, changed_at), vec![(11, 1)]);
        // Checked at 7 now: the same stamps find nothing more.
        assert!(ix.changed(7, changed_at).is_empty());
        // Entry 11 written again at 7: not changed for a later pass either.
        ix.set(11, buf_ent(1, 0x180_0000, 0x1000, 7));
        assert!(ix.changed(8, changed_at).is_empty());
    }

    #[test]
    fn unresolved_and_untracked_spans_are_retried_at_each_new_table() {
        let mut ix = Index::default();
        let mut e = buf_ent(3, 0x200_0000, 0x100, 1);
        e.pending = true;
        ix.set(20, e);
        // Wider than the stamps can tell (512 MiB).
        ix.set(21, buf_ent(3, 0x1_0000_0000, 512 << 20, 1));
        assert!(ix.untracked.contains(&21));
        assert_eq!(ix.changed(2, |_, _, _| true), vec![(20, 3), (21, 3)]);
        // The same table: nothing again.
        assert!(ix.changed(2, |_, _, _| true).is_empty());
        assert_eq!(ix.changed(3, |_, _, _| true), vec![(20, 3), (21, 3)]);
        // Resolved: no longer retried.
        ix.set(20, buf_ent(3, 0x200_0000, 0x100, 3));
        assert_eq!(ix.changed(4, |_, _, _| true), vec![(21, 3)]);
    }

    #[test]
    fn pending_by_key_fills_and_counts() {
        let mut ix = Index::default();
        ix.set(30, tex_ent(1, key(9), true));
        ix.set(31, tex_ent(1, key(9), true));
        ix.set(32, tex_ent(1, key(8), false));
        let mut w = ix.waiting_keys();
        w.sort_by_key(|k| format!("{k:?}"));
        assert_eq!(w, vec![key(9)]);
        // The texture arrives: both entries of the key are written again,
        // no longer pending.
        assert_eq!(ix.of_key(&key(9)), vec![(30, 1), (31, 1)]);
        ix.set(30, tex_ent(1, key(9), false));
        assert_eq!(ix.waiting_keys(), vec![key(9)], "31 still waits");
        ix.set(31, tex_ent(1, key(9), false));
        assert!(ix.waiting_keys().is_empty());
        assert_eq!(ix.of_key(&key(9)), vec![(30, 1), (31, 1)]);
    }

    #[test]
    fn deferred_entries_leave_with_their_release() {
        let mut ix = Index::default();
        ix.deferred.insert(40, 2);
        assert!(!ix.remove(40, 1));
        assert_eq!(ix.deferred.get(&40), Some(&2));
        assert!(!ix.remove(40, 2), "not written yet, but no longer deferred");
        assert!(ix.deferred.is_empty());
    }

    #[test]
    fn the_sync_skips_only_kind0_records_of_the_table() {
        let tag = abi::VIEW_TAG;
        assert!(skips([tag, 5, 3]).is_some());
        assert!(skips([tag, 5, 1 << 30 | 3]).is_none(), "constant");
        assert!(skips([tag, 5, 2 << 30 | 3]).is_none(), "placed");
        assert!(skips([0, 5, 3]).is_none(), "not ours");
        assert!(skips([tag, abi::VT_CAP, 3]).is_none(), "past the cap");
        assert!(skips([tag, 5, 0]).is_none(), "generation 0: the slot's");
    }

    // Run 1674's layout: the view heap (38 MB) starts 11 MB before the
    // `0x8404` ring (174 MB) homed in VRAM.
    const HEAP: u64 = 0x7106_0000;
    const HEAP_END: u64 = 0x7366_0000;
    const RING: u64 = 0x71b6_0000;
    const RING_LEN: u64 = 0x7c96_0000 - RING;
    const VRAM: u64 = 0x10_0000_0000;

    #[test]
    fn a_heap_the_ring_holds_whole_reads_the_rings_copy() {
        let ring = Some((RING, RING_LEN, VRAM));
        assert_eq!(
            home_of(RING + 0x1000, 0x2000, ring),
            Home::Ring(VRAM + 0x1000)
        );
        assert_eq!(home_of(RING, RING_LEN, ring), Home::Ring(VRAM));
        assert_eq!(
            home_of(RING, RING_LEN + 1, ring),
            Home::Copy,
            "past its end"
        );
        assert_eq!(home_of(RING, 0x1000, None), Home::Copy, "no ring in VRAM");
        assert_eq!(home_of(u64::MAX - 4, 0x1000, ring), Home::Copy, "overflow");
    }

    #[test]
    fn a_heap_straddling_the_rings_start_is_bound_from_its_own_copy() {
        // Run 1674: heap_start < ring_start < heap_end.
        let bytes = HEAP_END - HEAP;
        assert_eq!(bytes, 38 << 20);
        let ring = Some((RING, RING_LEN, VRAM));
        assert_eq!(home_of(HEAP, bytes, ring), Home::Copy);

        // The title's heap bytes (a pattern by address), read the way the
        // sync reads them; one page refuses the first read (whole chunk) and
        // the page-by-page retry, so it is zeroed.
        let title = |at: u64| (at ^ (at >> 13)) as u8 | 1;
        let bad_page = HEAP + (5 << 20);
        let copy: &'static HeapCopy = Box::leak(Box::new(HeapCopy::owned(bytes)));
        let m = Mirror::new(HEAP, bytes, copy).expect("the copy holds the heap");
        assert!(
            Mirror::new(HEAP, bytes + 1, copy).is_none(),
            "too small a copy"
        );
        let (read, zeroed) = m.fill(|at, out| {
            let end = at + out.len() as u64;
            if at <= bad_page && bad_page < end {
                return false;
            }
            for (k, b) in out.iter_mut().enumerate() {
                *b = title(at + k as u64);
            }
            true
        });
        assert_eq!(zeroed, 4096);
        assert_eq!(read, bytes - 4096);
        let at = |a: u64| {
            let mut b = [0u8];
            copy.read(a - HEAP, &mut b);
            b[0]
        };
        // The static prefix and the ring part were both copied whole.
        for a in [HEAP, RING - 1, RING, RING + 0x1234, HEAP_END - 1] {
            assert_eq!(at(a), title(a), "{a:#x}");
        }
        assert_eq!(at(bad_page), 0);
        assert_eq!(at(bad_page + 4095), 0);
        assert_eq!(at(bad_page + 4096), title(bad_page + 4096));

        // Dirty pages from the sync: one in the prefix (the CPU watch), one
        // in the ring part (GetWriteWatch), one across the heap's end (only
        // its part inside lands), one outside.
        let page = |v: u8| vec![v; 4096];
        assert!(m.put(HEAP + 0x3000, &page(0xA1)));
        assert!(m.put(RING + 0x5000, &page(0xB2)));
        assert!(m.put(HEAP_END - 0x800, &page(0xC3)));
        assert!(!m.put(HEAP_END, &page(0xD4)), "past the heap");
        assert!(!m.put(HEAP - 0x1000, &page(0xD4)), "before the heap");
        assert!(m.put(HEAP - 0x800, &page(0xE5)), "a page reaching into it");
        assert_eq!(at(HEAP), 0xE5);
        assert_eq!(at(HEAP + 0x7FF), 0xE5);
        assert_eq!(at(HEAP + 0x800), title(HEAP + 0x800));
        assert_eq!(at(HEAP + 0x3000), 0xA1);
        assert_eq!(at(HEAP + 0x3FFF), 0xA1);
        assert_eq!(at(RING + 0x5000), 0xB2);
        assert_eq!(at(RING + 0x4FFF), title(RING + 0x4FFF));
        assert_eq!(at(HEAP_END - 1), 0xC3);
        assert_eq!(at(HEAP_END - 0x801), title(HEAP_END - 0x801));

        // And t251 is bound to the copy, the whole heap (the one flag set).
        let before = (records_view(), BOUND.load(Ordering::Acquire));
        bind(copy.address(), bytes);
        assert_eq!(records_view(), (copy.address(), bytes));
        assert!(BOUND.load(Ordering::Acquire));
        // Put the globals back (the switch is off in tests: nothing reads them).
        RECORDS[0].store(before.0.0, Ordering::Relaxed);
        RECORDS[1].store(before.0.1, Ordering::Release);
        BOUND.store(before.1, Ordering::Release);
    }

    #[test]
    fn off_by_default_binds_nothing() {
        // The tests run without the switch: nothing is made, bound or skipped.
        if on() {
            return;
        }
        assert!(!binds(abi::SLOT_RECORDS));
        assert!(!binds(abi::SLOT_RECORD_VERIFY));
        assert!(!skip_kind0());
        assert!(peek().is_none());
        made(1, 1);
        forgot(1, 1);
        assert!(peek().is_none());
        // No copy of the heap is made and the page hook copies nothing.
        assert!(!mirror_page(HEAP as usize, &[1; 4096]));
        assert!(COPY.lock().unwrap().is_none());
    }
}
