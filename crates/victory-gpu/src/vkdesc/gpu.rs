//! B4 (`VICTORY_VK_GPU_DESC=1`): the descriptor sync's card path. See
//! `victory_vk::desc::gpu` for the ops, the ordering rules and the program.
//!
//! Per page of a sync ([`Page`]): each changed record over a *plain* slot
//! ([`xlat_plain_before`]: no image, texel, pin or acceleration
//! structure) that plans to a constant buffer view or a storage buffer view
//! whose title pages are published in the card's page table, or a non-view
//! record over a buffer slot, is queued; the CPU path takes every other
//! slot as before. At the page's end the queued slots are pushed as ops
//! under one hold of the open batch (no other lock is taken while it is
//! held), then their kind bytes, strides entries and last-seen fingerprints
//! follow, as the CPU path's would. A slot whose op found no room goes the
//! CPU path there and then.
//!
//! What stays on the CPU: the record scan and fingerprint, the view lookup
//! (a per-thread cache of the plan in title terms, [`Gx`], keyed like
//! `Xlat` but valid under every address table), the kind and strides
//! bookkeeping. What moves: the address table's resolve, the descriptor's
//! packing, the shadow and the write-combined heap store.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use victory_vk::addr::AddrTable;
use victory_vk::desc::gpu::{GpuDesc, OpRef, PageTable};

use super::*;
use crate::descriptor::RecordKind;

/// Counters since the last [`take_counts`]: see [`NAMES`].
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const PAGES: usize = 0;
const SLOTS: usize = 1;
const CBV: usize = 2;
const PLACED: usize = 3;
const TABLE: usize = 4;
const NULL: usize = 5;
const CPU_FALLBACK: usize = 6;
const NOT_READY: usize = 7;
const COPY_FALLBACK: usize = 8;
/// The 10 s line's names, in counter order.
pub(crate) const NAMES: [&str; 9] = [
    "pages",
    "slots",
    "cbv",
    "placed",
    "table",
    "null",
    "cpu_fallback",
    "not_ready",
    "copy_fallback",
];

/// Takes the counters (zeroing them).
pub(crate) fn take_counts() -> [u64; 9] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed))
}

/// `count_` slots of a `CopyDescriptors` decoded again because a source
/// slot was written by the card.
pub(crate) fn count_copy_fallback(count_: u32) {
    COUNTS[COPY_FALLBACK].fetch_add(u64::from(count_), Relaxed);
}

/// A record's plan in title terms: a storage descriptor of `len` bytes at
/// title `address`, the slot's kind byte afterwards and its strides entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gx {
    pub(super) address: u64,
    pub(super) len: u32,
    pub(super) raw: u8,
    pub(super) stride: u32,
    /// The counter it goes to ([`CBV`], [`PLACED`], [`TABLE`]).
    class: u8,
}

/// The plan of view `view` (record kind `rk`) when the card can write it: a
/// constant buffer view, or a raw or structured buffer view that is a
/// storage descriptor in binding 0, with a length the descriptor holds.
pub(crate) fn plan_gx(view: &View, rk: RecordKind) -> Option<Gx> {
    let buffer_base =
        |r: usize| crate::resource::buffer_bytes(r as This).map(|(base, _)| base as u64);
    let class = match rk {
        RecordKind::Constant => CBV,
        RecordKind::Placed => PLACED,
        _ => TABLE,
    } as u8;
    match plan(view, buffer_base) {
        Plan::Cbv { address, size } if size > 0 => Some(Gx {
            address,
            len: size,
            raw: code(NullKind::Uniform),
            stride: 0,
            class,
        }),
        Plan::Buffer {
            address,
            len,
            shape: Shape::Storage,
            writable,
            stride,
        } if len > 0 && len <= u64::from(u32::MAX) => Some(Gx {
            address,
            len: len as u32,
            raw: code(buffer_kind(Shape::Storage, writable)) | HAS_STRIDE,
            stride,
            class,
        }),
        _ => None,
    }
}

type GxCache = xlat::Cache<Gx, ()>;

/// The owner every entry of [`GX`] is made under (the plan in title terms
/// holds under every address table).
const GX_OWNER: usize = 1;

/// A queued slot.
#[derive(Clone, Copy)]
struct Pend {
    slot: u32,
    fp: u64,
    before: u8,
    words: [u32; 3],
    what: What,
    /// The op pushed (0: none: the CPU path).
    op: OpRef,
}

#[derive(Clone, Copy)]
enum What {
    Null(NullKind),
    Write(Gx),
}

std::thread_local! {
    static GX: RefCell<GxCache> = RefCell::new(GxCache::default());
    static PEND: std::cell::Cell<Vec<Pend>> = const { std::cell::Cell::new(Vec::new()) };
}

/// One page of a sync on the card path.
pub(super) struct Page {
    g: &'static GpuDesc,
    /// The backend's address table now: the page table's generation.
    cur: Arc<AddrTable>,
    generation: usize,
    check: bool,
    pend: Vec<Pend>,
    n: [u64; 9],
}

impl Page {
    /// The card path for a page of the claimed view heap, when on (and the
    /// page table is not being re-checked).
    pub(super) fn open(b: &'static Backend) -> Option<Page> {
        // True Architecture A's writer has no page table: its own path.
        let g = b.heap.gpu_desc().filter(|g| !g.is_xlat())?;
        let cur = b.addr();
        let generation = g.sync_gen(&cur);
        if generation == 0 {
            return None;
        }
        let mut pend = PEND.try_with(|p| p.take()).unwrap_or_default();
        pend.clear();
        Some(Page {
            g,
            cur,
            generation,
            check: victory_vk::desc::gpu::check_requested(),
            pend,
            n: [0; 9],
        })
    }

    /// Queues `slot` (record `words`, fingerprint `fp`) for the card if it
    /// can go there. False: the CPU path writes it.
    pub(super) fn take(
        &mut self,
        b: &Backend,
        slot: u32,
        words: [u32; 3],
        fp: u64,
        meta: &SlotMeta,
    ) -> bool {
        let before = meta.kind.load(Ordering::Acquire);
        if slot >= b.heap.slots || !xlat_plain_before(before) {
            self.n[CPU_FALLBACK] += 1;
            return false;
        }
        if words[0] != crate::descriptor::VIEW_TAG {
            // Over a buffer slot (an empty one took the fast path).
            let Some(kind) = kind_from(before) else {
                self.n[CPU_FALLBACK] += 1;
                return false;
            };
            self.queue(slot, fp, before, words, What::Null(kind));
            return true;
        }
        let Some(x) = gx_of(words) else {
            self.n[CPU_FALLBACK] += 1;
            return false;
        };
        if !self.ready(x.address, x.len) {
            self.n[NOT_READY] += 1;
            self.n[CPU_FALLBACK] += 1;
            return false;
        }
        self.queue(slot, fp, before, words, What::Write(x));
        true
    }

    fn queue(&mut self, slot: u32, fp: u64, before: u8, words: [u32; 3], what: What) {
        self.pend.push(Pend {
            slot,
            fp,
            before,
            words,
            what,
            op: 0,
        });
    }

    /// Whether `[address, address + len)` is published whole; if not, one
    /// resolve publishes its pages (or marks them unpublishable under this
    /// table) for the next time.
    fn ready(&self, address: u64, len: u32) -> bool {
        let (pages, len) = (&self.g.pages, u64::from(len));
        if pages.ready(self.generation, address, len) {
            return true;
        }
        if PageTable::span(address, len).is_none() || pages.cold(self.generation, address) {
            return false;
        }
        match self.cur.resolve_with_bounds(address, len) {
            Ok((r, lo, hi, base_card)) => {
                if matches!(
                    r.class,
                    victory_mem::Class::InPlace | victory_mem::Class::CardArena
                ) {
                    pages.publish(self.generation, address, len, lo, hi, base_card);
                } else {
                    pages.poison_span(self.generation, address, len, lo, hi);
                    return false;
                }
            }
            Err(_) => return false,
        }
        pages.ready(self.generation, address, len)
    }

    /// Pushes the queued slots and makes their bookkeeping follow (or writes
    /// them on the CPU path when an op found no room).
    pub(super) fn close(mut self, b: &Backend, t: &Table, mut snap: Option<&mut Arc<AddrTable>>) {
        let mut pend = std::mem::take(&mut self.pend);
        if !pend.is_empty() {
            let g = self.g;
            {
                // The generation cannot change while this is held.
                let w = g.core.writer();
                let same = g.pages.generation() == self.generation;
                for p in pend.iter_mut() {
                    p.op = match p.what {
                        What::Null(k) => w.null(p.slot, b.heap.gpu_null_index(k)),
                        What::Write(x) => (same
                            && g.pages.ready(self.generation, x.address, u64::from(x.len)))
                        .then(|| w.translate(p.slot, x.address, x.len))
                        .flatten(),
                    }
                    .unwrap_or(0);
                }
            }
            for p in &pend {
                let Some(meta) = t.slots.get(p.slot as usize) else {
                    continue;
                };
                if p.op == 0 {
                    self.n[CPU_FALLBACK] += 1;
                    let view = if p.words[0] != crate::descriptor::VIEW_TAG {
                        None
                    } else if crate::descriptor::record_kind(p.words) == RecordKind::Constant {
                        crate::descriptor::constant_in(p.words)
                    } else {
                        crate::descriptor::view_of_words(p.words)
                    };
                    let _ = write_view(b, p.slot, view, snap.as_deref_mut());
                    meta.seen.store(p.fp, Relaxed);
                    continue;
                }
                let had_stride = p.before & HAS_STRIDE != 0;
                let want = match p.what {
                    What::Null(k) => {
                        if had_stride {
                            b.strides.clear(p.slot);
                        }
                        table(false).set_kind(p.slot, 0, Ordering::Release);
                        self.n[NULL] += 1;
                        count(NULLS, 1);
                        self.check.then(|| b.heap.null_slot_bytes(k))
                    }
                    What::Write(x) => {
                        if x.raw & HAS_STRIDE != 0 {
                            b.strides.set(p.slot, x.stride, x.address);
                        } else if had_stride {
                            b.strides.clear(p.slot);
                        }
                        if p.before != x.raw {
                            table(false).set_kind(p.slot, x.raw, Ordering::Release);
                        }
                        self.n[usize::from(x.class)] += 1;
                        count(WRITTEN, 1);
                        if self.check {
                            let len = u64::from(x.len);
                            self.cur
                                .resolve_with_bounds(x.address, len)
                                .ok()
                                .and_then(|(r, ..)| b.heap.pack_storage(r.address, len))
                        } else {
                            None
                        }
                    }
                };
                if let Some(want) = want {
                    g.core.expect(p.op, p.slot, want);
                }
                self.n[SLOTS] += 1;
                meta.seen.store(p.fp, Relaxed);
            }
        }
        self.n[PAGES] += 1;
        for (c, n) in COUNTS.iter().zip(self.n) {
            if n != 0 {
                c.fetch_add(n, Relaxed);
            }
        }
        pend.clear();
        let _ = PEND.try_with(|c| c.set(pend));
    }
}

/// The plan of record `words` in title terms (this thread's cache, else
/// decoded and kept while the record names its view), if the card can
/// write it.
pub(super) fn gx_of(words: [u32; 3]) -> Option<Gx> {
    let rk = crate::descriptor::record_kind(words);
    if rk == RecordKind::Constant {
        // Whole in its words: no lookup to save.
        let (address, size) = crate::descriptor::constant_addr_size(words)?;
        return (size > 0).then_some(Gx {
            address,
            len: size,
            raw: code(NullKind::Uniform),
            stride: 0,
            class: CBV as u8,
        });
    }
    let key = crate::descriptor::record_key(words);
    if let Ok(Some(x)) = GX.try_with(|c| c.borrow().get(GX_OWNER, key))
        && crate::descriptor::record_still_names(words)
    {
        return Some(x);
    }
    let view = crate::descriptor::view_of_words(words)?;
    let x = plan_gx(&view, rk)?;
    if crate::descriptor::record_still_names(words) {
        let _ = GX.try_with(|c| {
            let mut c = c.borrow_mut();
            c.own(GX_OWNER, || ());
            c.put(GX_OWNER, key, x);
        });
    }
    Some(x)
}

/// The 10 s line (`gpu_desc: pages=... slots=... cbv=... placed=... table=...
/// null=... cpu_fallback=...`, then the ops' and the page table's
/// counters), and CHECK's mismatches. Nothing with the card path off.
pub(crate) fn log_10s(b: &Backend) {
    // True Architecture A's line is `vkdesc::arch_a::log_10s`.
    if b.heap.gpu_desc().is_none_or(|g| g.is_xlat()) {
        return;
    }
    let ours = take_counts();
    let core = victory_vk::desc::gpu::take_counts();
    let mut line = String::from("gpu_desc:");
    for (name, n) in NAMES.iter().zip(ours) {
        line.push_str(&format!(" {name}={n}"));
    }
    for (name, n) in victory_vk::desc::gpu::COUNT_NAMES.iter().zip(core) {
        line.push_str(&format!(" {name}={n}"));
    }
    eprintln!("{line}");
    tracing::info!("{line}");
    if victory_vk::desc::gpu::check_requested() {
        let bad = b.heap.gpu_desc_check();
        for (slot, want, got) in bad.iter().take(8) {
            eprintln!(
                "gpu_desc CHECK: slot {slot}: the card wrote {got:02x?}, the CPU makes {want:02x?}"
            );
        }
        if !bad.is_empty() {
            tracing::warn!(mismatches = bad.len(), "gpu_desc CHECK: mismatches");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_gpu_desc_record_kinds_split_as_the_counters_do() {
        // A constant view record: tag, payload low, kind 1 in the top bits.
        let w = [crate::descriptor::VIEW_TAG, 0x1000, 1 << 30];
        assert_eq!(crate::descriptor::record_kind(w), RecordKind::Constant);
        let w = [crate::descriptor::VIEW_TAG, 7, 2 << 30];
        assert_eq!(crate::descriptor::record_kind(w), RecordKind::Placed);
        let w = [crate::descriptor::VIEW_TAG, 7, 3];
        assert_eq!(crate::descriptor::record_kind(w), RecordKind::Entry);
    }

    #[test]
    fn vk_cpu_gpu_desc_constant_views_plan_as_write_view_does() {
        // Every constant record whose size is not 0: the same address and
        // size as `write_view`'s `Plan::Cbv` (through `constant_in`).
        for (address, size) in [
            (0x10_0000u64, 256u32),
            (0x7f_ffff_ff00, 0x3fff),
            (0x4000, 0x10000),
        ] {
            let [a, b] =
                crate::descriptor::constant_words(address, size).expect("a constant record");
            let w = [crate::descriptor::VIEW_TAG, a, b];
            let x = gx_of(w).expect("a constant view the card writes");
            assert_eq!((x.address, x.len), (address, size));
            let view = crate::descriptor::constant_in(w).expect("a constant view");
            let Some(want) = plan_gx(&view, RecordKind::Constant) else {
                panic!("plan_gx refused a constant view");
            };
            assert_eq!(x, want);
            assert_eq!(x.raw, code(NullKind::Uniform));
        }
    }
}
