//! S9: the engine's `CopyBackExec`. Package: WP-M9 (owner vk-mem since the
//! 12-02 rebalance; vk-lead reviews). Called on the faulting title thread
//! (`Engine::on_touch`'s fetch) or by a CPU reader, which blocks until the
//! bytes land:
//!
//! 1. one card item through [`SubmitHandle::run_item`] on the graphics
//!    queue after `plan.after` (clamped by submit to what is already handed
//!    to Vulkan: held title work hasn't pushed yet, so a copy-back never
//!    waits behind it; submit moves the item to the transfer queue if
//!    graphics has held work): first the exact `plan.push_first` runs (their
//!    bytes read now through `engine.with_page_bytes` into the up ring and
//!    copied to the page's backing; an inexact run is never pushed over the
//!    card's bytes), then each `plan.fetch` page copied from the pool into
//!    the down ring. Both go through a pool address chosen **inside** the
//!    item's record callback (`SparsePool::target`, under the submitter's
//!    lock, when no release is under way and the pool has no queued binds):
//!    a remap of that address waits for the item as a reader. Lock order:
//!    the submitter's lock, then the sparse pool's;
//! 2. [`SubmitHandle::wait_epoch`] on the item's epoch;
//! 3. the bytes written into the page through `engine.with_page_bytes`
//!    (xmem's own section view: never the title's views, which are
//!    no-access);
//! 4. the ring tickets committed at the epoch (already passed).
//!
//! It does **not** call `finish_cpu_acquire`: `Engine::on_touch`'s fetch
//! does that after `copy_back` returns, and a CPU reader through
//! `Engine::acquire_for_cpu` does it itself. A failure (device lost, a
//! ring that can't take a page) returns false; the engine reports it.

use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use victory_mem::PAGE;

use crate::mem::sparse::SparsePool;
use crate::mem::staging::{Direction, StagingRing, Ticket};
use crate::submit::{QueueKind, SubmitHandle, WeakSubmitHandle};

/// Wave 16/18: 10 s laser breakdown inside `copy_back`:
/// `[run_item_ns, wait_epoch_ns, writeback_ns, calls, pages, already_done]`.
static CB_SPLIT: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Wave 17: top virtual addresses triggering `copy_back` (10 s window):
/// `va -> (calls, blocks_copied, blocks_total)`. Only touched ~48 times/sec.
static CB_TOP: Mutex<Option<victory_mem::fxhash::FxHashMap<u64, (u32, u32, u32)>>> =
    Mutex::new(None);

fn note_cb_page(va: u64, copied: u32, total: u32) {
    let mut g = CB_TOP.lock().unwrap_or_else(PoisonError::into_inner);
    let m = g.get_or_insert_with(Default::default);
    let e = m.entry(va).or_default();
    e.0 += 1;
    e.1 += copied;
    e.2 += total;
}

/// The last claim of a page ([`CLAIM_SRC`]): its write range, the
/// `note_gpu_write_as` site that named it, and the frame.
type ClaimSrc = (victory_mem::Range, &'static str, u32);

/// The check's (`VICTORY_VK_CB_VERIFY=1`) side of [`CB_TOP`], same 10 s
/// window: per address, the last claim of the page copied back there
/// (`None`: no claim known); per claiming site, the copy-backs and the
/// blocks they copied.
type CbSrc = (
    victory_mem::fxhash::FxHashMap<u64, Option<ClaimSrc>>,
    victory_mem::fxhash::FxHashMap<&'static str, (u32, u32)>,
);
static CB_TOP_SRC: Mutex<Option<CbSrc>> = Mutex::new(None);

/// [`note_cb_page`]'s claim, with the check on only.
fn note_cb_src(va: u64, copied: u32, src: Option<ClaimSrc>) {
    let mut g = CB_TOP_SRC.lock().unwrap_or_else(PoisonError::into_inner);
    add_cb_src(g.get_or_insert_with(Default::default), va, copied, src);
}

/// One copy-back of the page at `va` into the window's claims: the latest
/// known claim wins; one with none known keeps an earlier one.
fn add_cb_src((by_va, by_site): &mut CbSrc, va: u64, copied: u32, src: Option<ClaimSrc>) {
    let site = by_site.entry(src.map_or("unknown", |s| s.1)).or_default();
    site.0 += 1;
    site.1 += copied;
    match src {
        Some(s) => {
            by_va.insert(va, Some(s));
        }
        None => {
            by_va.entry(va).or_insert(None);
        }
    }
}

/// The check's line for the window's top addresses (`top`, as `top_va`
/// lists them) and every claiming site, most copy-backs first.
fn log_cb_src(top: &[u64]) {
    let Some(src) = CB_TOP_SRC
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
    else {
        return;
    };
    let (top_src, sites) = cb_src_fields(src, top);
    let (faults, shaders) = cb_fault_fields(
        CB_FAULTS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_default(),
    );
    tracing::info!(
        top_src = %top_src,
        sites = %sites,
        faults = %faults,
        shaders = %shaders,
        "vk copy_back claim sources (10 s, VICTORY_VK_CB_VERIFY=1)"
    );
}

/// [`log_cb_src`]'s fields: `va:site@start+len/fFRAME` per top address
/// (`va:unknown` for a page with no claim known), and `site:copy-backs(blocks
/// copied b)` per site.
fn cb_src_fields((by_va, by_site): CbSrc, top: &[u64]) -> (String, String) {
    let top_src = top
        .iter()
        .map(|va| match by_va.get(va).copied().flatten() {
            Some((r, s, f)) => format!("{va:#x}:{s}@{:#x}+{:#x}/f{f}", r.start, r.end - r.start),
            None => format!("{va:#x}:unknown"),
        })
        .collect::<Vec<_>>()
        .join(" ");
    let mut sites: Vec<(&'static str, (u32, u32))> = by_site.into_iter().collect();
    sites.sort_unstable_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    let sites = sites
        .iter()
        .map(|(s, (n, cp))| format!("{s}:{n}({cp}b)"))
        .collect::<Vec<_>>()
        .join(" ");
    (top_src, sites)
}

fn maybe_log_cb_split() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if let Ok(mut g) = LAST.try_lock() {
        let now = std::time::Instant::now();
        if g.is_none_or(|t| now.duration_since(t).as_secs() >= 10) {
            *g = Some(now);
            let r = CB_SPLIT[0].swap(0, Relaxed) as f64 / 1e6;
            let w = CB_SPLIT[1].swap(0, Relaxed) as f64 / 1e6;
            let b = CB_SPLIT[2].swap(0, Relaxed) as f64 / 1e6;
            let c = CB_SPLIT[3].swap(0, Relaxed);
            let p = CB_SPLIT[4].swap(0, Relaxed);
            let ad = CB_SPLIT[5].swap(0, Relaxed);
            let pf = victory_mem::Engine::take_prefetched_pages();
            let mut top_vas: Vec<u64> = Vec::new();
            let top = {
                let mut tm = CB_TOP.lock().unwrap_or_else(PoisonError::into_inner);
                let mut entries: Vec<(u64, (u32, u32, u32))> =
                    tm.as_mut().map(|m| m.drain().collect()).unwrap_or_default();
                entries.sort_unstable_by_key(|b| std::cmp::Reverse(b.1.0));
                entries.truncate(8);
                if verify_on() {
                    top_vas = entries.iter().map(|e| e.0).collect();
                }
                entries
                    .into_iter()
                    .map(|(va, (n, cp, tot))| format!("{va:#x}:{n}({cp}/{tot}b)"))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            tracing::info!(
                run_item_ms = %format_args!("{r:.0}"),
                wait_epoch_ms = %format_args!("{w:.0}"),
                writeback_ms = %format_args!("{b:.0}"),
                calls = c,
                pages = p,
                already_done = ad,
                prefetched = pf,
                top_va = %top,
                "vk copy_back split (10 s totals)"
            );
            if verify_on() {
                log_cb_src(&top_vas);
            }
        }
    }
}

/// Runs of the title's own bytes a copy-back left in place (`keep`), all time.
pub static KEPT_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Block copy-back (`victory_mem::engine::block_hash_on`), all time: blocks
/// written back, blocks left (unchanged on the card), and pages copied whole
/// (no hashes).
pub static BLOCKS_COPIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BLOCKS_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WHOLE_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copy-back check (VICTORY_VK_CB_VERIFY=1, main 12-03, the claims-on crash
/// of runs 1200/1201/1204): 8-byte words about to be overwritten, counted all
/// time: changed, and a title pointer replaced by a non-pointer.
pub static VERIFY_WORDS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub fn verify_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_CB_VERIFY").is_ok_and(|v| v == "1"))
}

type SiteMap = std::collections::HashMap<(u64, u64), &'static str>;
/// The check's record of what named each write range (latest kind wins).
static WRITE_SITES: std::sync::Mutex<Option<SiteMap>> = std::sync::Mutex::new(None);
/// The check's record of the last claim of each page: (range, kind, frame).
type ClaimMap =
    std::collections::HashMap<victory_mem::PhysPage, (victory_mem::Range, &'static str, u32)>;
static CLAIM_SRC: std::sync::Mutex<Option<ClaimMap>> = std::sync::Mutex::new(None);

pub(crate) fn note_write_site(r: victory_mem::Range, site: &'static str) {
    let mut m = WRITE_SITES.lock().unwrap_or_else(PoisonError::into_inner);
    m.get_or_insert_with(Default::default)
        .insert((r.start, r.end), site);
}

/// W40-2: the claiming shader of a write range (hash, whether it can store
/// to buffer memory), as [`WRITE_SITES`]; check on only.
type ShaderOf = (String, bool);
static WRITE_SHADERS: std::sync::Mutex<Option<std::collections::HashMap<(u64, u64), ShaderOf>>> =
    std::sync::Mutex::new(None);
/// W40-2: the claiming shader of each page's last claim ([`CLAIM_SRC`]'s),
/// for claims that named one.
static CLAIM_SHADER: std::sync::Mutex<
    Option<std::collections::HashMap<victory_mem::PhysPage, ShaderOf>>,
> = std::sync::Mutex::new(None);

/// [`crate::list::Recorder::note_gpu_write_by`]'s record (check on only).
pub(crate) fn note_write_shader(r: victory_mem::Range, shader: &str, stores: bool) {
    let mut m = WRITE_SHADERS.lock().unwrap_or_else(PoisonError::into_inner);
    let m = m.get_or_insert_with(Default::default);
    match m.get_mut(&(r.start, r.end)) {
        Some(e) if e.0 == shader && e.1 == stores => {}
        _ => {
            m.insert((r.start, r.end), (shader.to_owned(), stores));
        }
    }
}

/// The 4 KiB units of a 64 KiB page (bit `u`: `[u * 4 KiB, (u + 1) * 4 KiB)`)
/// that the title range `r` covers, the page showing at `va`.
fn claimed_units(r: victory_mem::Range, va: u64) -> u16 {
    const UNIT: u64 = 0x1000;
    let (from, to) = (r.start.max(va), r.end.min(va + PAGE));
    if from >= to {
        return 0;
    }
    let (first, last) = ((from - va) / UNIT, (to - va - 1) / UNIT);
    (first..=last).fold(0u16, |m, u| m | 1 << u)
}

/// W41-2: the byte runs `(offset, len)` of a page's 4 KiB units in `units`
/// (one a run of adjacent units; the whole page for `u16::MAX`).
fn unit_runs(units: u16) -> Vec<(usize, usize)> {
    const UNIT: usize = 0x1000;
    let mut out = Vec::new();
    let mut m = u32::from(units);
    while m != 0 {
        let first = m.trailing_zeros() as usize;
        let n = (m >> first).trailing_ones() as usize;
        out.push((first * UNIT, n * UNIT));
        m &= !(((1u32 << n) - 1) << first);
    }
    out
}

/// W40-2, the check's fault side of a window (`VICTORY_VK_CB_VERIFY=1`):
/// faults that landed in a 4 KiB unit the page's last claim covers, outside
/// them, on a page with no claim known; blocks the card changed inside and
/// outside the claimed units; and per claiming shader (hash, stores): its
/// copy-backs, faults in, faults out, blocks changed outside.
#[derive(Default)]
struct CbFaults {
    fault_in: u32,
    fault_out: u32,
    fault_unclaimed: u32,
    chg_in: u64,
    chg_out: u64,
    by_shader: std::collections::HashMap<ShaderOf, [u64; 4]>,
}
static CB_FAULTS: Mutex<Option<CbFaults>> = Mutex::new(None);

/// One page's copy-back into [`CbFaults`]: `fault` is whether the fault
/// that asked for it landed in the claimed units (`None`: none on this
/// page, or no claim known with `claimed` false).
fn add_cb_fault(
    f: &mut CbFaults,
    claimed: bool,
    fault: Option<bool>,
    chg: (u64, u64),
    shader: Option<ShaderOf>,
) {
    match (claimed, fault) {
        (false, Some(_)) => f.fault_unclaimed += 1,
        (true, Some(true)) => f.fault_in += 1,
        (true, Some(false)) => f.fault_out += 1,
        _ => {}
    }
    f.chg_in += chg.0;
    f.chg_out += chg.1;
    if let Some(s) = shader {
        let e = f.by_shader.entry(s).or_default();
        e[0] += 1;
        e[1] += u64::from(fault == Some(true) && claimed);
        e[2] += u64::from(fault == Some(false) && claimed);
        e[3] += chg.1;
    }
}

/// [`CbFaults`]' fields: the totals, and the claiming shaders, most
/// copy-backs first (eight): `hash/s(stores 1|0):copy-backs(in/out/chg_out)`.
fn cb_fault_fields(f: CbFaults) -> (String, String) {
    let totals = format!(
        "fault_in={} fault_out={} fault_unclaimed={} chg_in={} chg_out={}",
        f.fault_in, f.fault_out, f.fault_unclaimed, f.chg_in, f.chg_out
    );
    let mut by: Vec<(ShaderOf, [u64; 4])> = f.by_shader.into_iter().collect();
    by.sort_unstable_by(|a, b| b.1[0].cmp(&a.1[0]).then(a.0.cmp(&b.0)));
    let shaders = by
        .iter()
        .take(8)
        .map(|((h, st), n)| {
            format!(
                "{}/s{}:{}({}/{}/{})",
                &h[..h.len().min(16)],
                u8::from(*st),
                n[0],
                n[1],
                n[2],
                n[3]
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    (totals, shaders)
}

/// Called by the release for its lists' write ranges (check on only).
pub(crate) fn note_claim_sources(
    engine: &victory_mem::Engine,
    writes: &[victory_mem::Range],
    frame: u32,
) {
    let sites: Vec<&'static str> = {
        let m = WRITE_SITES.lock().unwrap_or_else(PoisonError::into_inner);
        writes
            .iter()
            .map(|r| {
                m.as_ref()
                    .and_then(|m| m.get(&(r.start, r.end)).copied())
                    .unwrap_or("?")
            })
            .collect()
    };
    let shaders: Vec<Option<ShaderOf>> = {
        let m = WRITE_SHADERS.lock().unwrap_or_else(PoisonError::into_inner);
        writes
            .iter()
            .map(|r| m.as_ref().and_then(|m| m.get(&(r.start, r.end)).cloned()))
            .collect()
    };
    let mut got: Vec<(
        victory_mem::PhysPage,
        victory_mem::Range,
        &'static str,
        usize,
    )> = Vec::new();
    for (i, (r, s)) in writes.iter().zip(sites).enumerate() {
        for run in engine.pages.resolve(*r) {
            got.push((run.page, *r, s, i));
        }
    }
    {
        let mut m = CLAIM_SHADER.lock().unwrap_or_else(PoisonError::into_inner);
        let m = m.get_or_insert_with(Default::default);
        for &(p, _, _, i) in &got {
            match &shaders[i] {
                Some(s) => {
                    m.insert(p, s.clone());
                }
                None => {
                    m.remove(&p);
                }
            }
        }
    }
    let mut m = CLAIM_SRC.lock().unwrap_or_else(PoisonError::into_inner);
    let m = m.get_or_insert_with(Default::default);
    for (p, r, s, _) in got {
        m.insert(p, (r, s, frame));
    }
}

/// What the check knows of a page before its copy-back: the last claim and
/// every address it shows at.
fn page_story(engine: &victory_mem::Engine, page: victory_mem::PhysPage) -> String {
    let src = CLAIM_SRC
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|m| m.get(&page).copied());
    let vas: Vec<String> = engine
        .pages
        .aliases(page)
        .iter()
        .take(6)
        .map(|v| format!("{v:#x}"))
        .collect();
    match src {
        Some((r, s, f)) => format!(
            "claimed_by={s} range={:#x}+{:#x} frame={f} aliases=[{}]",
            r.start,
            r.end - r.start,
            vas.join(",")
        ),
        None => format!("claimed_by=unknown aliases=[{}]", vas.join(",")),
    }
}

/// A user-space pointer as the title keeps them (canonical, above 64 KiB).
fn pointer_like(v: u64) -> bool {
    (0x1_0000..0x0000_7fff_ffff_0000).contains(&v) && v & 7 == 0
}

/// Logs what a copy-back write is about to change: `old` is the page's bytes
/// at `offset`, `new` the card's. Pointers clobbered by non-pointers are
/// what the crashes read.
fn verify_write(page: victory_mem::PhysPage, story: &str, offset: usize, old: &[u8], new: &[u8]) {
    use std::sync::atomic::Ordering::Relaxed;
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    for (w, (o, n)) in old.chunks_exact(8).zip(new.chunks_exact(8)).enumerate() {
        let (o, n) = (
            u64::from_le_bytes(o.try_into().unwrap()),
            u64::from_le_bytes(n.try_into().unwrap()),
        );
        if o == n {
            continue;
        }
        VERIFY_WORDS[0].fetch_add(1, Relaxed);
        if pointer_like(o) && !pointer_like(n) {
            VERIFY_WORDS[1].fetch_add(1, Relaxed);
            if LOGGED.fetch_add(1, Relaxed) < 64 {
                tracing::warn!(
                    "vk: copy-back replaces a pointer page={page:?} offset={:#x} old={o:#018x} new={n:#018x} {story}",
                    offset + w * 8
                );
            }
        }
    }
}

/// Ring pieces start on this boundary (as the release's).
const ALIGN: u64 = 16;

/// How long the title thread waits for the card. The threads waiting on its
/// fetch give up after 10 s (`Engine`'s `FETCH_WAIT`), so this is shorter:
/// the fetcher reports the failure first.
const WAIT_NS: u64 = 8_000_000_000;

/// The engine holds the registered `CopyBack`, so it holds neither the engine
/// nor the submitter's shared state (which holds the engine, through the
/// release and the title readers) alive: both are weak, upgraded per call. A
/// failed upgrade means the backend is going away: `copy_back` returns false
/// (the engine reports `Touch::Failed`).
pub struct CopyBack {
    submit: WeakSubmitHandle,
    staging: Arc<StagingRing>,
    engine: std::sync::Weak<victory_mem::Engine>,
    /// The sparse pool: which of its addresses show a page's backing. Locked
    /// only inside `run_item`'s record callback, so the order is always the
    /// submitter's lock, then this (as in `MemRelease::before`).
    sparse: Arc<Mutex<SparsePool>>,
    /// The pool's buffer (title address − `POOL_BASE` is the offset), which
    /// never changes.
    pool: vk::Buffer,
}

/// One buffer-to-buffer copy of the item.
#[derive(Clone, Copy)]
struct Op {
    src: vk::Buffer,
    src_offset: u64,
    dst: vk::Buffer,
    dst_offset: u64,
    len: u64,
}

/// One memory dependency between the item's steps.
fn barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    // SAFETY: `cb` is recording.
    unsafe { dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

/// Records `ops`, one `vkCmdCopyBuffer` per run of the same buffer pair.
fn record_ops(dev: &ash::Device, cb: vk::CommandBuffer, ops: &[Op]) {
    let mut i = 0;
    let mut regions = Vec::new();
    while i < ops.len() {
        let (src, dst) = (ops[i].src, ops[i].dst);
        regions.clear();
        while i < ops.len() && ops[i].src == src && ops[i].dst == dst {
            regions.push(vk::BufferCopy {
                src_offset: ops[i].src_offset,
                dst_offset: ops[i].dst_offset,
                size: ops[i].len,
            });
            i += 1;
        }
        // SAFETY: `cb` is recording; the buffers live until the item's epoch
        // passes (the pool for good, the ring pieces through their tickets).
        unsafe { dev.cmd_copy_buffer(cb, src, dst, &regions) };
    }
}

impl CopyBack {
    pub fn new(
        submit: SubmitHandle,
        staging: Arc<StagingRing>,
        engine: Arc<victory_mem::Engine>,
        sparse: Arc<Mutex<SparsePool>>,
    ) -> CopyBack {
        let pool = sparse.lock().unwrap_or_else(PoisonError::into_inner).buffer;
        CopyBack {
            submit: submit.downgrade(),
            staging,
            engine: Arc::downgrade(&engine),
            sparse,
            pool,
        }
    }
}

impl victory_mem::guard::CopyBackExec for CopyBack {
    fn copy_back(&self, plan: &victory_mem::own::CopyBackPlan) -> bool {
        if plan.fetch.is_empty() {
            return true;
        }
        let (Some(engine), Some(submit)) = (self.engine.upgrade(), self.submit.upgrade()) else {
            return false;
        };
        let engine = &*engine;
        let ring = &*self.staging;

        // A page the card holds no backing for can't be copied from (or
        // pushed to). Asked again, with the targets, when the item is recorded.
        if plan
            .fetch
            .iter()
            .any(|&p| engine.pages.backing(p).is_none())
        {
            return false;
        }

        // The ring pieces of the whole item first: up for each push run, down
        // for each fetched page. A ring that can't take them fails the
        // copy-back: nothing is deferred (the card would read stale bytes).
        // An inexact run (a write the engine can't vouch for, e.g. a guard
        // fault) never goes over the card's bytes (run 498).
        let mut tickets: Vec<Ticket> = Vec::new();
        let mut pushes: Vec<(victory_mem::PhysRange, crate::mem::staging::Staged)> = Vec::new();
        for &(run, exact) in &plan.push_first {
            if !exact || run.len == 0 {
                continue;
            }
            let fits = u64::from(run.offset) + u64::from(run.len) <= PAGE;
            if !fits || engine.pages.backing(run.page).is_none() {
                ring.cancel(&tickets);
                return false;
            }
            match ring.take(Direction::Up, u64::from(run.len), ALIGN) {
                Ok(s) => {
                    tickets.push(s.ticket);
                    pushes.push((run, s));
                }
                Err(_) => {
                    ring.cancel(&tickets);
                    return false;
                }
            }
        }
        let mut downs: Vec<crate::mem::staging::Staged> = Vec::with_capacity(plan.fetch.len());
        for _ in &plan.fetch {
            match ring.take(Direction::Down, PAGE, ALIGN) {
                Ok(s) => {
                    tickets.push(s.ticket);
                    downs.push(s);
                }
                Err(_) => {
                    ring.cancel(&tickets);
                    return false;
                }
            }
        }

        // The push runs' current bytes into the up pieces: the one read of
        // title bytes, with no lock held, and nothing else in the callback.
        let mut copied = vec![false; pushes.len()];
        if !pushes.is_empty() {
            let mut pages: Vec<victory_mem::PhysPage> = pushes.iter().map(|p| p.0.page).collect();
            pages.sort_unstable();
            pages.dedup();
            engine.with_page_bytes(&pages, &mut |ptrs| {
                for (i, (run, s)) in pushes.iter().enumerate() {
                    let k = pages.binary_search(&run.page).expect("listed page");
                    if let Some(p) = ptrs[k] {
                        // SAFETY: `PAGE` readable bytes from `p` for the length
                        // of this call, `offset + len <= PAGE` was checked, and
                        // `s.ptr` has `len` writable bytes (a ring piece we
                        // alone hold); the two never overlap.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                p.as_ptr().add(run.offset as usize),
                                s.ptr,
                                run.len as usize,
                            )
                        };
                        copied[i] = true;
                    }
                }
            });
        }
        // One item on graphics: the pushes, then the pages back. A run whose
        // section is gone has nothing to push (its fetch page is skipped
        // below as well).
        let transfer = vk::PipelineStageFlags2::ALL_TRANSFER;
        // Wave 15: run copy-backs on QueueKind::Transfer so a faulting title
        // thread waits ONLY on `plan.after` (the epoch that wrote the page)
        // instead of queuing behind unrelated graphics draws submitted later!
        let queue = QueueKind::Transfer;
        let src_stage = transfer;
        let mut missing = false;
        let mut record = |dev: &ash::Device, cb: vk::CommandBuffer| {
            // The targets are chosen here, under the submitter's lock: no
            // release is under way, so the pool holds no queued binds and
            // nothing changes what its addresses show until this item has
            // run (a remap waits for it as a reader). The backings first (the
            // page table's lock is never held under the pool's).
            let up_backings: Vec<_> = pushes
                .iter()
                .map(|(run, _)| engine.pages.backing(run.page))
                .collect();
            let fetch_backings: Vec<_> = plan
                .fetch
                .iter()
                .map(|&p| engine.pages.backing(p))
                .collect();
            let mut ups: Vec<Op> = Vec::with_capacity(pushes.len());
            let mut fetches: Vec<Op> = Vec::with_capacity(downs.len());
            {
                let pool = self.sparse.lock().unwrap_or_else(PoisonError::into_inner);
                for (i, (run, s)) in pushes.iter().enumerate() {
                    if !copied[i] {
                        continue;
                    }
                    match up_backings[i].and_then(|b| pool.target(b)) {
                        Some(at) => ups.push(Op {
                            src: s.buffer,
                            src_offset: s.offset,
                            dst: self.pool,
                            dst_offset: at + u64::from(run.offset),
                            len: u64::from(run.len),
                        }),
                        None => missing = true,
                    }
                }
                for (i, s) in downs.iter().enumerate() {
                    match fetch_backings[i].and_then(|b| pool.target(b)) {
                        Some(at) => fetches.push(Op {
                            src: self.pool,
                            src_offset: at,
                            dst: s.buffer,
                            dst_offset: s.offset,
                            len: PAGE,
                        }),
                        None => missing = true,
                    }
                }
            }
            barrier(
                dev,
                cb,
                (src_stage, vk::AccessFlags2::MEMORY_WRITE),
                (
                    transfer,
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                ),
            );
            if !ups.is_empty() {
                record_ops(dev, cb, &ups);
                // The pushed bytes are in the pool before they are read back.
                barrier(
                    dev,
                    cb,
                    (transfer, vk::AccessFlags2::TRANSFER_WRITE),
                    (transfer, vk::AccessFlags2::TRANSFER_READ),
                );
            }
            record_ops(dev, cb, &fetches);
            barrier(
                dev,
                cb,
                (transfer, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
            );
        };
        if submit.reached(plan.after) {
            CB_SPLIT[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let t_run = std::time::Instant::now();
        // Wave 10D: buffer copies only (the pool and the staging slabs, both
        // shared with the copy lane) and TRANSFER / HOST / ALL_COMMANDS
        // barriers: on the transfer timeline it runs on the copy engines.
        let (ran_q, ran_val, epoch) = match submit.run_copy_item_ex(queue, plan.after, &mut record)
        {
            Ok(v) => v,
            Err(_) => {
                // Never submitted: the pieces are free.
                ring.cancel(&tickets);
                return false;
            }
        };
        CB_SPLIT[0].fetch_add(
            t_run.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if missing {
            // A page had nothing bound to read from or write to when the item
            // was recorded (its section went, or its backing was reclaimed,
            // meanwhile): what was recorded is submitted and keeps the pieces.
            ring.commit(&tickets, epoch);
            return false;
        }
        // No lock is held across the wait: this is a faulting title thread.
        // Wave 18A: wait ONLY on the queue/value our copy-back item signalled
        // (never on `st.sent[0]`/`st.sent[1]` of unrelated later graphics/compute work!).
        let t_wait = std::time::Instant::now();
        let waited = matches!(submit.wait_queue(ran_q, ran_val, WAIT_NS), Ok(true));
        CB_SPLIT[1].fetch_add(
            t_wait.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if !waited {
            // Submitted: the card may still use the pieces.
            ring.commit(&tickets, epoch);
            return false;
        }
        let t_wb = std::time::Instant::now();
        CB_SPLIT[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        CB_SPLIT[4].fetch_add(
            plan.fetch.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        // The card's bytes into the pages, through xmem's own section views.
        // The title's unpushed inexact writes stay (`CopyBackPlan::keep`,
        // main 12-03, run 1180): saved before the page copy, put back after.
        // The check's story of each page, asked before the callback (which
        // must not call into the engine).
        // Hashes of the card's bytes at the claim still waiting (cardbase):
        // now, before the callback (it must not call into the engine).
        super::cardbase::settle_pages(engine, &plan.fetch);
        let stories: Vec<String> = if verify_on() {
            plan.fetch.iter().map(|p| page_story(engine, *p)).collect()
        } else {
            vec![String::new(); plan.fetch.len()]
        };
        // The check's claims of the pages, for the window's top addresses
        // (none with the check off).
        let claims: Vec<Option<ClaimSrc>> = if verify_on() {
            let m = CLAIM_SRC.lock().unwrap_or_else(PoisonError::into_inner);
            plan.fetch
                .iter()
                .map(|p| m.as_ref().and_then(|m| m.get(p).copied()))
                .collect()
        } else {
            Vec::new()
        };
        // W40-2 (check on only): per page, the 4 KiB units its last claim
        // covers (at the alias the claim names), whether the fault that
        // asked for it landed in them, and the claiming shader.
        // W41-2: a page the card owns some units of is checked against those
        // (the units this copy-back writes, from every claim since the
        // page's last fetch), not against the last claim's.
        let units: Vec<(Option<u16>, Option<bool>, Option<ShaderOf>)> = if verify_on() {
            let sh = CLAIM_SHADER.lock().unwrap_or_else(PoisonError::into_inner);
            plan.fetch
                .iter()
                .zip(&claims)
                .enumerate()
                .map(|(k, (p, c))| {
                    let owned = plan.units_of(k);
                    let mask = if owned != u16::MAX {
                        Some(owned)
                    } else {
                        c.map(|(r, _, _)| {
                            let vas = engine.pages.aliases(*p);
                            let va = vas
                                .iter()
                                .copied()
                                .find(|&v| r.start < v + PAGE && r.end > v)
                                .or_else(|| vas.first().copied())
                                .unwrap_or(0);
                            claimed_units(r, va)
                        })
                    };
                    let fault = plan
                        .fault
                        .filter(|f| f.0 == *p)
                        .map(|f| mask.unwrap_or(0) & 1 << (f.1 / 0x1000).min(15) != 0);
                    let shader = sh.as_ref().and_then(|m| m.get(p).cloned());
                    (mask, fault, shader)
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut chg: Vec<(u64, u64)> = vec![(0, 0); units.len()];
        engine.with_page_bytes(&plan.fetch, &mut |ptrs| {
            for (k, (((p, s), page), story)) in ptrs
                .iter()
                .zip(&downs)
                .zip(&plan.fetch)
                .zip(&stories)
                .enumerate()
            {
                let story = story.as_str();
                // W41-2: the units the card owns; the others hold the CPU's
                // current bytes and are never written here.
                let owned = plan.units_of(k);
                if let Some(p) = *p {
                    let kept: Vec<(usize, Vec<u8>)> = plan
                        .keep
                        .iter()
                        .filter(|k| k.page == *page && k.len > 0)
                        .filter(|k| u64::from(k.offset) + u64::from(k.len) <= PAGE)
                        .map(|k| {
                            let (o, n) = (k.offset as usize, k.len as usize);
                            // SAFETY: inside the page's `PAGE` bytes (checked above).
                            let bytes = unsafe { std::slice::from_raw_parts(p.as_ptr().add(o), n) };
                            (o, bytes.to_vec())
                        })
                        .collect();
                    // SAFETY: `PAGE` writable bytes at `p` for this call; `s.ptr`
                    // has `PAGE` bytes the card finished writing (the epoch
                    // passed, the item ended in a host-read barrier); distinct
                    // allocations.
                    match engine.block_hashes(*page) {
                        // Only the blocks the card changed since the claim
                        // (main 12-03): the title's newer bytes elsewhere stay.
                        Some(h) if h.len() * victory_mem::engine::BLOCK == PAGE as usize => {
                            let bs = victory_mem::engine::BLOCK;
                            let base = if super::cardbase::words_on() {
                                super::cardbase::base_bytes(*page)
                            } else {
                                None
                            };
                            let mut copied = 0u64;
                            for (i, want) in h.iter().enumerate() {
                                // SAFETY: block `i` lies inside the `PAGE`
                                // bytes of both (as the whole-page copy below).
                                let card =
                                    unsafe { std::slice::from_raw_parts(s.ptr.add(i * bs), bs) };
                                if owned != u16::MAX && owned & (1 << ((i * bs) >> 12)) == 0 {
                                    // Not the card's unit. The check counts a
                                    // block the card holds other bytes of than
                                    // its base and the title (a card write the
                                    // claim did not cover: chg_out); the
                                    // title's own pushes there are not one.
                                    if verify_on() && victory_mem::engine::block_hash(card) != *want
                                    {
                                        // SAFETY: block `i` of the page, as below.
                                        let title = unsafe {
                                            std::slice::from_raw_parts(p.as_ptr().add(i * bs), bs)
                                        };
                                        if title != card
                                            && let Some(c) = chg.get_mut(k)
                                        {
                                            c.1 += 1;
                                        }
                                    }
                                    continue;
                                }
                                if victory_mem::engine::block_hash(card) != *want {
                                    if let (Some((Some(mask), _, _)), Some(c)) =
                                        (units.get(k), chg.get_mut(k))
                                    {
                                        if mask & 1 << ((i * bs) >> 12) != 0 {
                                            c.0 += 1;
                                        } else {
                                            c.1 += 1;
                                        }
                                    }
                                    if let Some(base) =
                                        base.as_deref().filter(|b| b.len() == PAGE as usize)
                                    {
                                        // Only the words the card changed.
                                        let was = &base[i * bs..(i + 1) * bs];
                                        for w in (0..bs).step_by(8) {
                                            if card[w..w + 8] != was[w..w + 8] {
                                                if verify_on() {
                                                    // SAFETY: inside block `i` of the page.
                                                    let old = unsafe {
                                                        std::slice::from_raw_parts(
                                                            p.as_ptr().add(i * bs + w),
                                                            8,
                                                        )
                                                    };
                                                    verify_write(
                                                        *page,
                                                        story,
                                                        i * bs + w,
                                                        old,
                                                        &card[w..w + 8],
                                                    );
                                                }
                                                // SAFETY: as the block copy below.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        card.as_ptr().add(w),
                                                        p.as_ptr().add(i * bs + w),
                                                        8,
                                                    )
                                                };
                                            }
                                        }
                                        copied += 1;
                                        continue;
                                    }
                                    if verify_on() {
                                        // SAFETY: block `i` of the page, as below.
                                        let old = unsafe {
                                            std::slice::from_raw_parts(p.as_ptr().add(i * bs), bs)
                                        };
                                        verify_write(*page, story, i * bs, old, card);
                                    }
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            card.as_ptr(),
                                            p.as_ptr().add(i * bs),
                                            bs,
                                        )
                                    };
                                    copied += 1;
                                }
                            }
                            BLOCKS_COPIED.fetch_add(copied, std::sync::atomic::Ordering::Relaxed);
                            BLOCKS_LEFT.fetch_add(
                                h.len() as u64 - copied,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let va = engine.pages.aliases(*page).first().copied().unwrap_or(0);
                            note_cb_page(va, copied as u32, h.len() as u32);
                            if let Some(src) = claims.get(k) {
                                note_cb_src(va, copied as u32, *src);
                            }
                        }
                        _ => {
                            WHOLE_PAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            // The card's units only (the whole page when it
                            // owns it whole), one copy a run of them.
                            for (from, len) in unit_runs(owned) {
                                if verify_on() {
                                    // SAFETY: inside the `PAGE` bytes of both,
                                    // as the copy below.
                                    let (old, new) = unsafe {
                                        (
                                            std::slice::from_raw_parts(p.as_ptr().add(from), len),
                                            std::slice::from_raw_parts(s.ptr.add(from), len),
                                        )
                                    };
                                    verify_write(*page, story, from, old, new);
                                }
                                // SAFETY: `[from, from + len)` lies inside the
                                // `PAGE` bytes of both; distinct allocations.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        s.ptr.add(from),
                                        p.as_ptr().add(from),
                                        len,
                                    )
                                };
                            }
                        }
                    }
                    for (o, bytes) in &kept {
                        // SAFETY: as above; `o + len <= PAGE`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                p.as_ptr().add(*o),
                                bytes.len(),
                            )
                        };
                    }
                    if !kept.is_empty() {
                        KEPT_RUNS
                            .fetch_add(kept.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
        if !units.is_empty() {
            let mut g = CB_FAULTS.lock().unwrap_or_else(PoisonError::into_inner);
            let f = g.get_or_insert_with(Default::default);
            for ((mask, fault, shader), c) in units.into_iter().zip(chg) {
                add_cb_fault(f, mask.is_some(), fault, c, shader);
            }
        }
        ring.commit(&tickets, epoch);
        CB_SPLIT[2].fetch_add(
            t_wb.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        maybe_log_cb_split();
        true
    }
}

/// Tests for [`CopyBack`], on the release tests' rig
/// (`mem::release::tests::Rig`: the engine, fake title bytes, ring and the one
/// shared sparse pool).
///
/// A `SubmitHandle` comes only from `Submitter::new(..).handle()`.
///
/// The page is claimed with `engine.end_submission(.., GpuEpoch::default())`
/// and not through `MemRelease::after`: `run_item` clamps `after` to what the
/// *submitter's* timelines have handed out, and the rig's epochs are not theirs.
#[cfg(test)]
mod tests {
    use victory_mem::guard::CopyBackExec;
    use victory_mem::{GpuEpoch, Owner, PAGE, PhysRange, Range};

    use super::*;
    use crate::list::{CmdArenaPool, ValueWriter};
    use crate::mem::release::MemRelease;
    use crate::mem::release::tests::{RING, Rig, pattern, recorded, same};
    use crate::submit::{DevRef, FenceSlab, SubmitDeps, Submitter};
    use crate::sync::Prelude;
    use crate::testkit::Kit;

    /// A rig, the submitter over it (its own `MemRelease` on the rig's
    /// engine, ring and pool) and the copy-back on the submitter's handle.
    /// `read` only matters for value waits (false counts as met).
    fn setup(k: &'static Kit, slot: u64) -> (Rig, Submitter, CopyBack) {
        let rig = Rig::new(k, slot, RING, false);
        let deps = SubmitDeps {
            mem: Some(MemRelease::new(
                rig.engine.clone(),
                rig.staging.clone(),
                rig.pool.clone(),
            )),
            prelude: Arc::new(Prelude::default()),
            arenas: Arc::new(CmdArenaPool::new(&k.dev)),
            writer: Arc::new(ValueWriter::new(&k.dev).unwrap()),
            slab: Arc::new(FenceSlab::new(&k.dev, 16).unwrap()),
            read: Box::new(|_, _| false),
            on_release: None,
        };
        let sub = Submitter::new(DevRef::Static(&k.dev), deps).unwrap();
        let cb = CopyBack::new(
            sub.handle(),
            rig.staging.clone(),
            rig.engine.clone(),
            rig.pool.clone(),
        );
        (rig, sub, cb)
    }

    fn teardown(k: &Kit, rig: Rig, sub: Submitter, cb: CopyBack) {
        drop(cb);
        sub.destroy(&k.dev);
        rig.finish();
    }

    /// Backs page 0 at `va(0)` with `old` as its title bytes, then has the
    /// card write `card` over its backing and claims the page.
    fn card_owned_page(rig: &Rig, old: u8, card: &[u8]) -> victory_mem::PhysPage {
        let p0 = rig.page_at(0, 0, old);
        let list = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        rig.release(&[&list]);
        rig.pool_put(rig.va(0), card);
        rig.engine
            .end_submission(&[Range::new(rig.va(0), 0x40)], GpuEpoch::default());
        assert!(matches!(rig.engine.owners.owner(p0), Owner::Gpu(_)));
        p0
    }

    #[test]
    fn vk_gpu_a_copy_back_lands_the_cards_bytes_in_the_page() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 10);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        // The title's bytes are stale until the copy-back.
        assert_eq!(
            rig.bytes.get(p0, 0, PAGE as usize),
            pattern(1, PAGE as usize)
        );

        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        assert_eq!(plan.fetch, vec![p0]);
        assert!(cb.copy_back(&plan), "copy_back failed");
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back",
        );
        // The ring tickets (up and down) were committed: recycled by any epoch.
        rig.staging.recycle(GpuEpoch([u64::MAX; 3]));
        let c = rig.staging.counts();
        assert_eq!((c[0].0, c[1].0), (0, 0), "tickets left uncommitted");
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// W41-2 (`VICTORY_VK_CLAIM_4K`): a claim of units 14..15 (run 2345's
    /// `+0xe000, 0x1eb0`) owns those only. A reader of unit 0 needs nothing;
    /// a reader of unit 14 gets a copy-back that writes units 14..15 and
    /// leaves the title's bytes of units 0..13 as they are, though the card
    /// holds other bytes there.
    #[test]
    fn vk_gpu_a_partial_claim_copies_back_its_units_only() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 41);
        rig.engine.force_claim_4k(true);
        let card = pattern(2, PAGE as usize);
        let p0 = rig.page_at(0, 0, 1);
        let at = Range::new(rig.va(0) + 0xe000, 0x1eb0);
        let list = recorded(&[at], &[]);
        rig.release(&[&list]);
        rig.pool_put(rig.va(0), &card);
        rig.engine.end_submission(&[at], GpuEpoch::default());
        assert_eq!(rig.engine.owners.card_units(p0), 0xC000);
        let near = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        assert!(near.is_empty(), "unit 0 is the CPU's");
        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0xe010, 4), false);
        assert_eq!(
            (plan.fetch.clone(), plan.units.clone()),
            (vec![p0], vec![0xC000])
        );
        assert!(cb.copy_back(&plan), "copy_back failed");
        let got = rig.bytes.get(p0, 0, PAGE as usize);
        let old = pattern(1, PAGE as usize);
        same(
            &got[..0xe000],
            &old[..0xe000],
            "units 0..13 stay the title's",
        );
        same(
            &got[0xe000..],
            &card[0xe000..],
            "units 14..15 are the card's",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Cpu);
        teardown(k, rig, sub, cb);
    }

    /// W41-2: the byte runs of a unit mask.
    #[test]
    fn unit_runs_are_the_byte_runs_of_adjacent_units() {
        assert_eq!(unit_runs(u16::MAX), vec![(0, PAGE as usize)]);
        assert_eq!(unit_runs(0xC000), vec![(0xe000, 0x2000)]);
        assert_eq!(
            unit_runs(0b1000_0101),
            vec![(0, 0x1000), (0x2000, 0x1000), (0x7000, 0x1000)]
        );
        assert!(unit_runs(0).is_empty());
    }

    #[test]
    fn vk_gpu_push_first_runs_reach_the_card_before_the_fetch_is_read() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 11);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);

        // The CPU wrote [0x100, 0x110) after the claim: logged, not yet pushed.
        let y = pattern(3, 0x10);
        rig.bytes.patch(p0, 0x100, &y);
        rig.engine.record(
            Range::new(rig.va(0) + 0x100, 0x10),
            victory_mem::Producer::Hle,
        );
        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        let run = PhysRange {
            page: p0,
            offset: 0x100,
            len: 0x10,
        };
        assert_eq!(plan.push_first, vec![(run, true)]);

        assert!(cb.copy_back(&plan), "copy_back failed");
        // The run went to the card first (its bytes are the CPU's), then the
        // whole page came back: the card's bytes everywhere else.
        let mut want = card.clone();
        want[0x100..0x110].copy_from_slice(&y);
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &want,
            "the page after the copy-back",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// WP-M11 (Neon 3.2): an inexact run (a guard-logged write the engine
    /// can't vouch for) must never go over a card-owned page's bytes
    /// (run 498); `push_first` carries it with `exact == false`.
    #[test]
    fn vk_gpu_an_inexact_push_first_run_is_not_pushed_over_the_cards_bytes() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 14);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        // The title's bytes differ at [0x100, 0x110); the plan says that run
        // is inexact.
        rig.bytes.patch(p0, 0x100, &pattern(3, 0x10));
        let mut plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(0) + 0x10, 4), false);
        assert_eq!(plan.fetch, vec![p0]);
        plan.push_first = vec![(
            PhysRange {
                page: p0,
                offset: 0x100,
                len: 0x10,
            },
            false,
        )];
        assert!(cb.copy_back(&plan), "copy_back failed");
        // Not pushed: the card's bytes come back whole.
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// A small deterministic generator (xorshift64) for the stress test.
    struct Xs(u64);

    impl Xs {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Sets the flag when dropped, so a failed assertion in the driver still
    /// stops the churn thread (a scope waits for it).
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);

    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// WP-M11 (Neon top 4, the pool-VA race): one thread maps, remaps (to a
    /// never-backed page, which binds the address to the zero page) and
    /// unmaps aliases of four pages through the engine without stopping,
    /// while this thread writes into the pages, releases, and every few
    /// rounds copies a page back. Each page also has a permanent alias, kept
    /// *above* the churned addresses so a first-alias lookup lands on a
    /// churned one. At the end: the zero page reads zero wherever it shows,
    /// and every page's bytes are at every address it is mapped at. The run
    /// lasts `VK_STRESS_SECS` seconds (default 3); it prints its counts.
    #[test]
    fn vk_gpu_stress_alias_churn_while_releases_and_copy_backs_run() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        use std::time::{Duration, Instant};

        const PAGES: u32 = 4;
        const CHURN: u64 = 16;
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 20);
        let secs: u64 = std::env::var("VK_STRESS_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let perm = |j: u32| rig.va(70 + u64::from(j));
        let vas: Vec<u64> = (0..CHURN).map(|i| rig.va(i)).collect();
        let pages: Vec<victory_mem::PhysPage> = (0..PAGES)
            .map(|j| rig.page_at(70 + u64::from(j), j, 10 + j as u8))
            .collect();
        // Never named: no backing, so mapping it binds an address to zero.
        let nothing = rig.phys(60);
        let names: Vec<Range> = (0..PAGES).map(|j| Range::new(perm(j), 0x40)).collect();
        let list = recorded(&names, &[]);
        let all = GpuEpoch([u64::MAX; 3]);

        let stop = AtomicBool::new(false);
        let churned = AtomicU64::new(0);
        let (mut releases, mut copy_backs) = (0u64, 0u64);
        std::thread::scope(|s| {
            let engine = rig.engine.clone();
            let (vas, pages) = (&vas, &pages);
            let (stop, churned) = (&stop, &churned);
            s.spawn(move || {
                let mut r = Xs(0x9E37_79B9_7F4A_7C15);
                while !stop.load(Relaxed) {
                    let va = vas[(r.next() % CHURN) as usize];
                    match r.next() % 3 {
                        0 => {
                            engine.map(va, pages[(r.next() % u64::from(PAGES)) as usize]);
                        }
                        1 => {
                            engine.map(va, nothing);
                        }
                        _ => {
                            engine.unmap(va);
                        }
                    }
                    churned.fetch_add(1, Relaxed);
                }
            });
            let _stop = Stop(stop);
            let mut r = Xs(0x1234_5678_9ABC_DEF1);
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(secs) {
                let j = (r.next() % u64::from(PAGES)) as u32;
                let off = ((r.next() % 0xF00) & !15) as usize;
                let len = ((16 + (r.next() % 0x100)) & !15) as usize;
                rig.bytes.patch(
                    pages[j as usize],
                    off,
                    &pattern((releases % 250) as u8, len),
                );
                rig.engine.record(
                    Range::new(perm(j) + off as u64, len as u64),
                    victory_mem::Producer::Hle,
                );
                let done = rig.release(&[&list]);
                rig.staging.recycle(all);
                rig.retire_through(done.epoch);
                releases += 1;
                if releases % 8 == 7 {
                    let at = Range::new(perm(j) + 0x10, 4);
                    rig.engine.end_submission(&[at], GpuEpoch::default());
                    let plan = rig.engine.acquire_for_cpu(at, false);
                    assert_eq!(plan.fetch, vec![pages[j as usize]], "round {releases}");
                    assert!(cb.copy_back(&plan), "copy_back failed in round {releases}");
                    rig.engine.owners.finish_cpu_acquire(&plan.fetch);
                    same(
                        &rig.bytes.get(pages[j as usize], 0, PAGE as usize),
                        &rig.pool_read(perm(j), PAGE),
                        &format!("page {j} after a copy-back in round {releases}"),
                    );
                    rig.staging.recycle(all);
                    copy_backs += 1;
                }
            }
        });
        eprintln!(
            "stress: {releases} releases, {copy_backs} copy-backs, {} alias changes in {secs} s",
            churned.load(Relaxed)
        );

        // The churn has stopped: carry every queued bind out.
        let none = recorded(&[], &[]);
        for _ in 0..2 {
            let done = rig.release(&[&none]);
            rig.retire_through(done.epoch);
        }
        for (j, &p) in pages.iter().enumerate() {
            let want = rig.bytes.get(p, 0, PAGE as usize);
            for va in rig.engine.pages.aliases(p) {
                same(
                    &rig.pool_read(va, PAGE),
                    &want,
                    &format!("page {j} at its alias {va:#x}"),
                );
            }
        }
        let zero = vec![0; PAGE as usize];
        for &va in &vas {
            if rig.engine.pages.phys_at(va) == Some(nothing) {
                same(
                    &rig.pool_read(va, PAGE),
                    &zero,
                    &format!("{va:#x}, mapped to a page with no backing"),
                );
            }
        }
        // Pre-touched pages nothing was ever bound at: the zero page itself.
        for i in [32, 96, 160] {
            same(&rig.pool_read(rig.va(i), PAGE), &zero, "the zero page");
        }
        teardown(k, rig, sub, cb);
    }

    #[test]
    fn vk_gpu_copy_back_leaves_the_page_fetching_for_its_caller_to_finish() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 12);
        let p0 = card_owned_page(&rig, 1, &pattern(2, PAGE as usize));
        let plan = rig.engine.acquire_for_cpu(Range::new(rig.va(0), 4), false);
        assert!(matches!(rig.engine.owners.owner(p0), Owner::Fetching(_)));

        assert!(cb.copy_back(&plan));
        // `Engine::on_touch`'s fetch (or the CPU reader) finishes the acquire.
        assert!(
            matches!(rig.engine.owners.owner(p0), Owner::Fetching(_)),
            "copy_back must not call finish_cpu_acquire"
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        assert_eq!(rig.engine.owners.owner(p0), Owner::Cpu);
        teardown(k, rig, sub, cb);
    }

    // ---- WP-M13: a backed page whose last bound address goes ----------------

    /// An empty list: a release that only carries the queued binds out.
    fn flush(rig: &Rig) {
        let none = recorded(&[], &[]);
        let done = rig.release(&[&none]);
        rig.retire_through(done.epoch);
    }

    /// Maps a page nobody backed at `va(i)` (its own bytes), over whatever
    /// showed there.
    fn remap_to_another_page(rig: &Rig, i: u64) -> victory_mem::PhysPage {
        let q = rig.phys(5);
        rig.bytes.put(q, pattern(9, PAGE as usize));
        rig.engine.map(rig.va(i), q);
        q
    }

    /// The tasked sequence: the card writes the page, its only address is
    /// rebound, a new alias maps it, the CPU reads the card's bytes. Passes
    /// today (the backing is never freed, so a later alias finds it again) and
    /// must keep passing: a guard for the body.
    #[test]
    fn vk_gpu_a_card_owned_orphans_bytes_survive_a_rebind_and_a_new_alias() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 31);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        remap_to_another_page(&rig, 0);
        flush(&rig);
        rig.engine.map(rig.va(3), p0);
        flush(&rig);

        let plan = rig
            .engine
            .acquire_for_cpu(Range::new(rig.va(3) + 0x10, 4), false);
        assert_eq!(plan.fetch, vec![p0]);
        assert!(cb.copy_back(&plan), "copy_back failed");
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back at the new alias",
        );
        same(
            &rig.pool_read(rig.va(3), PAGE),
            &card,
            "the card's view at the new alias",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// While the card-owned page has no title address, a CPU touch through a
    /// view outside the page table's window (xmem's 0x4 aliases) or a reader
    /// that names the page itself needs its bytes: the plan is by physical
    /// page. The backing must still be reachable for the copy-back.
    #[test]
    fn vk_gpu_a_card_owned_orphan_can_be_fetched_while_it_has_no_address() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 30);
        let card = pattern(2, PAGE as usize);
        let p0 = card_owned_page(&rig, 1, &card);
        remap_to_another_page(&rig, 0);
        flush(&rig);

        let whole = PhysRange {
            page: p0,
            offset: 0,
            len: PAGE as u32,
        };
        let plan = rig
            .engine
            .owners
            .acquire_for_cpu(&[whole], false, &rig.engine.log);
        assert_eq!(plan.fetch, vec![p0]);
        assert!(
            cb.copy_back(&plan),
            "copy_back found no address for the page"
        );
        same(
            &rig.bytes.get(p0, 0, PAGE as usize),
            &card,
            "the page after the copy-back",
        );
        rig.engine.owners.finish_cpu_acquire(&plan.fetch);
        teardown(k, rig, sub, cb);
    }

    /// A CPU-owned page whose only address is remapped, written by the CPU
    /// while it has no address (xmem's own view: `record_phys`), then mapped
    /// again and named: the card must show the CPU's current bytes. Today the
    /// push is skipped (no target) and the new bind shows the old fill.
    #[test]
    fn vk_gpu_a_cpu_owned_orphan_follows_the_cpu_bytes_when_mapped_again() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 32, RING, false);
        let p0 = rig.page_at(0, 0, 1);
        let first = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        let done = rig.release(&[&first]);
        rig.retire_through(done.epoch);
        remap_to_another_page(&rig, 0);
        flush(&rig);

        let y = pattern(3, 0x40);
        rig.bytes.patch(p0, 0x100, &y);
        rig.engine.record_phys(
            &[PhysRange {
                page: p0,
                offset: 0x100,
                len: 0x40,
            }],
            victory_mem::Producer::Hle,
        );
        flush(&rig);

        rig.engine.map(rig.va(3), p0);
        let again = recorded(&[Range::new(rig.va(3), 0x40)], &[]);
        let done = rig.release(&[&again]);
        rig.retire_through(done.epoch);
        let mut want = pattern(1, PAGE as usize);
        want[0x100..0x140].copy_from_slice(&y);
        same(
            &rig.pool_read(rig.va(3), PAGE),
            &want,
            "the page at its new address",
        );
        rig.finish();
    }

    /// The claim resolves through the page table at `take_binds` time, not at
    /// `after`: a title thread's remap that lands inside `before` (after the
    /// binds are taken) is for the next release, and the card still wrote the
    /// old page through the old binding. Today `end_submission` resolves the
    /// address again and claims the new page (unbacked: nothing), so the old
    /// page stays CPU-owned over the card's bytes.
    #[test]
    fn vk_gpu_a_remap_during_a_release_does_not_move_the_claim() {
        let Some(k) = Kit::for_test() else { return };
        let rig = Rig::new(k, 33, RING, false);
        let p0 = rig.page_at(0, 0, 1);
        let q = rig.phys(5);
        rig.bytes.put(q, pattern(9, PAGE as usize));
        let first = recorded(&[Range::new(rig.va(0), 0x40)], &[]);
        let done = rig.release(&[&first]);
        rig.retire_through(done.epoch);

        // A CPU write, so the release reads the page (`on_next_read` fires
        // inside `before`, after `take_binds`); the title remaps then.
        rig.bytes.patch(p0, 0x100, &pattern(3, 0x10));
        rig.engine.record(
            Range::new(rig.va(0) + 0x100, 0x10),
            victory_mem::Producer::Hle,
        );
        let engine = rig.engine.clone();
        let va0 = rig.va(0);
        rig.bytes.on_next_read(move || {
            engine.map(va0, q);
        });
        let writes = Range::new(rig.va(0), 0x40);
        let second = recorded(&[writes], &[writes]);
        let done = rig.release(&[&second]);
        rig.retire_through(done.epoch);

        assert_eq!(rig.engine.pages.phys_at(rig.va(0)), Some(q), "the hook ran");
        assert!(
            !matches!(rig.engine.owners.owner(p0), Owner::Cpu),
            "the card wrote the old page: it must be claimed"
        );
        assert_eq!(
            rig.engine.owners.owner(q),
            Owner::Cpu,
            "the new page was not written"
        );
        rig.finish();
    }

    /// Item B. `Backend::new`'s topology: the engine holds the registered
    /// `CopyBack`, which holds a `SubmitHandle` (the submitter's shared state:
    /// its `MemRelease` holds the engine) and the engine. Once the test's own
    /// holds go, nothing outside that loop holds the engine, so it must be
    /// freed. Today it is not: the engine is reachable from itself. A
    /// `Weak<Engine>` in `CopyBack` alone leaves the loop through the shared
    /// state: the handle must be weak too.
    #[test]
    fn vk_gpu_dropping_the_engines_owners_frees_the_engine() {
        let Some(k) = Kit::for_test() else { return };
        let (rig, sub, cb) = setup(k, 34);
        let probe = Arc::downgrade(&rig.engine);
        rig.engine.set_copy_back(Box::new(cb));
        sub.destroy(&k.dev);
        rig.finish();
        assert!(
            probe.upgrade().is_none(),
            "the engine is still held after its owners were dropped (the copy-back cycle)"
        );
    }

    /// The check's claim line: each top address with its page's latest
    /// known claim (a copy-back of no known claim keeps it), unknown for
    /// one never claimed; sites by copy-backs, with the blocks copied.
    #[test]
    fn cb_claim_sources_name_the_latest_site_per_top_address() {
        let mut src = CbSrc::default();
        add_cb_src(
            &mut src,
            0x8703_20000,
            0,
            Some((Range::new(0x8703_20000, 0x100), "value-run", 7)),
        );
        add_cb_src(
            &mut src,
            0x8703_20000,
            0,
            Some((Range::new(0x8703_1ff00, 0x200), "value-8", 9)),
        );
        add_cb_src(&mut src, 0x8703_20000, 0, None);
        add_cb_src(&mut src, 0x87e3_10000, 3, None);
        add_cb_src(
            &mut src,
            0x86e3_20000,
            2,
            Some((Range::new(0x86e3_20000, 0x1000), "copy-dst", 9)),
        );
        let (top, sites) = cb_src_fields(src, &[0x8703_20000, 0x87e3_10000, 0x86e3_20000, 0x1000]);
        assert_eq!(
            top,
            "0x870320000:value-8@0x87031ff00+0x200/f9 0x87e310000:unknown \
             0x86e320000:copy-dst@0x86e320000+0x1000/f9 0x1000:unknown"
        );
        assert_eq!(
            sites,
            "unknown:2(3b) copy-dst:1(2b) value-8:1(0b) value-run:1(0b)"
        );
    }

    /// W40-2: a claim's 4 KiB units in its 64 KiB page, at the alias it
    /// names; a range that misses the page covers none.
    #[test]
    fn claimed_units_cover_the_4k_units_a_claim_touches() {
        let va = 0xe55b_a0000u64;
        let r = |s: u64, len: u64| Range::new(s, len);
        // The run 2340 buffer: 0xe55bae000 + 0x1eb0 is units 14 and 15.
        assert_eq!(claimed_units(r(0xe55b_ae000, 0x1eb0), va), 0b11 << 14);
        assert_eq!(claimed_units(r(va, 0x1000), va), 1);
        assert_eq!(claimed_units(r(va + 0xfff, 2), va), 0b11);
        assert_eq!(claimed_units(r(va - 0x1000, 0x30000), va), u16::MAX);
        assert_eq!(claimed_units(r(va + PAGE, 0x1000), va), 0);
        assert_eq!(claimed_units(r(va - 0x1000, 0x1000), va), 0);
    }

    /// W40-2: faults in and out of the claimed units, a page with no claim,
    /// and per shader, as the check's line shows them.
    #[test]
    fn cb_faults_split_in_and_out_of_the_claim_per_shader() {
        let mut f = CbFaults::default();
        let sh = |h: &str, st: bool| Some((h.to_owned(), st));
        add_cb_fault(&mut f, true, Some(false), (0, 0), sh("aa11", false));
        add_cb_fault(&mut f, true, Some(false), (0, 2), sh("aa11", false));
        add_cb_fault(&mut f, true, Some(true), (3, 1), sh("bb22", true));
        add_cb_fault(&mut f, true, None, (1, 0), sh("bb22", true));
        add_cb_fault(&mut f, false, Some(false), (0, 0), None);
        let (totals, shaders) = cb_fault_fields(f);
        assert_eq!(
            totals,
            "fault_in=1 fault_out=2 fault_unclaimed=1 chg_in=4 chg_out=3"
        );
        assert_eq!(shaders, "aa11/s0:2(0/2/2) bb22/s1:2(1/0/1)");
    }
}
