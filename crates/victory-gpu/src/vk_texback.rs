//! Texture readback under vk (`VICTORY_BACKEND=vk`): the Vulkan side of
//! [`crate::texback`]. On the console the CPU and the GPU share memory, so
//! what a pass writes into a texture is in title memory for the title's CPU
//! to read. Here a texture is an image of ours, and its title memory keeps
//! what it held. Mission 1 ("Gone Fishing") writes five pairs of 256x256
//! `R32_FLOAT` height and `R32G32_FLOAT` displacement maps (render target and
//! unordered access, class A) whose bytes the title's buoyancy code reads on
//! the CPU: without them the boats sink.
//!
//! The kinds are D3D12's ([`crate::texback::kind_wanted`]:
//! `VICTORY_TEXTURE_BACK`, `0` none; the first call logs them). A texture of
//! one, with a title source, is flagged at creation
//! ([`VkTexture::texback`]) and kept off the alias pool (its readback must
//! read what its own writes left).
//!
//! - **Writes** (`vklist`): a dispatch or draw whose table UAVs name such a
//!   texture, a draw into it as a colour target, a copy, resolve or clear into
//!   it: the recording notes it once ([`note`]).
//! - **Record** (`Side::close`, [`record`]): at the end of the recording, one
//!   barrier (every write before → the copies), each held subresource copied
//!   into the down ring (`victory_vk::tex::record_readback`), one barrier
//!   (the copies → the host). The [`Backs`] go with the list's keep.
//! - **Land** (`vklist::execute_taken` → [`Backs::executed`]): each
//!   execution's epoch, once every queue has passed it, queues a landing
//!   (`Retire::after`, on the watcher) for the `vk-texback` worker thread
//!   (`VICTORY_VK_TEXBACK_THREAD=0`: the landing runs on the watcher, which
//!   then holds up its other retirements and its wakes of the title's fence
//!   waits; run 1848: about 450 landings a second there, house-still +6
//!   ms). The worker tiles each texture into a buffer of its own with no
//!   lock held (`victory_vk::tex::tile_readbacks`), then, holding the ticket
//!   table and the mapping lock once a list (and the harvest's pass lock
//!   once for the write-watched ones), copies the tiled runs into title
//!   memory (`store_tiled`: plain sequential copies, which write-combined
//!   class C memory takes at speed). Class B pages go through
//!   `land_readback`. A list the title executes again lands again; an
//!   earlier execution's landing is skipped when a later one was submitted
//!   (its own landing brings newer bytes), and a texture's when a later
//!   execution of any list that read it back has passed too (its landing,
//!   queued behind, brings newer bytes).
//! - **End**: when the keep goes (every execution passed, the list reset or
//!   released), each readback is abandoned at the latest execution's epoch,
//!   or cancelled if it never ran, so `victory_vk::tex::leaked_readbacks()`
//!   stays 0.
//!
//! The pitfalls:
//!
//! - **The re-upload loop.** A landing is a write to the texture's source:
//!   in class A memory the write watch sees it, and the release hook would
//!   upload those (by then older) bytes back over what the card wrote since.
//!   A class A landing runs inside `vk_heap::own_write`, which drops the
//!   watch bits of its own range. Elsewhere (class B: the landing is logged
//!   for the pushes, and the drain marks the texture) the texture is made
//!   exempt from dirty re-uploads (`vk_tex`'s `BACK_EXEMPT`).
//! - **The allocation changes in flight.** Each landing holds a
//!   [`crate::texback`] ticket: the title's release of the texture, a new
//!   texture over its memory or a remap of it invalidates the ticket and waits
//!   for a landing under way; an invalid ticket (or a released texture) lands
//!   nothing.
//! - **Ring room.** Pieces stay taken while their list may run again; at
//!   most [`max_bytes`] are held at once (`VICTORY_VK_TEXBACK_MAX_MB`,
//!   default 64), past it a texture is skipped (counted).
//!
//! shortcut (D3D12's): by kind, not by texture. And the landing comes after
//! the list's epoch, on the watcher: a title read in between (it saw the
//! fence) sees the frame before.
//!
//! `VICTORY_VK_TEXBACK=0` (in-run A/B) notes nothing: no readbacks.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use ash::vk;
use victory_vk::backend::Backend;
use victory_vk::list::Recorder;
use victory_vk::submit::GpuEpoch;
use victory_vk::tex::Readback;

use crate::vk_heap::SourceClass;
use crate::vk_tex::{TexImage, TexKey, VkTexture};

/// Whether recordings note texback textures (`VICTORY_VK_TEXBACK`, on; `=0`
/// off). Textures are flagged by kind at creation either way.
pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_TEXBACK", on)
}

/// The most down-ring bytes the texback readbacks hold at once
/// (`VICTORY_VK_TEXBACK_MAX_MB`, default 64: about a hundred of the water's
/// maps).
fn max_bytes() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_VK_TEXBACK_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64)
            << 20
    })
}

/// A recording wrote `tex` (a UAV, target, copy, resolve or clear): if it is
/// a texback texture, `wanted` (the recording's) gets it once.
#[inline]
pub(crate) fn note(wanted: &mut Vec<Arc<VkTexture>>, tex: &Arc<VkTexture>) {
    if tex.texback() {
        note_slow(wanted, tex);
    }
}

#[cold]
fn note_slow(wanted: &mut Vec<Arc<VkTexture>>, tex: &Arc<VkTexture>) {
    if on() && !wanted.iter().any(|w| Arc::ptr_eq(w, tex)) {
        wanted.push(tex.clone());
    }
}

// ---- counters ----------------------------------------------------------------

/// The counters' slots.
#[derive(Clone, Copy)]
#[repr(usize)]
enum K {
    /// Textures recorded, and their readbacks (subresources).
    Textures,
    Reads,
    /// Textures landed, and the bytes of their readbacks.
    Landed,
    LandedBytes,
    /// Skipped at record: no source, the ring refused a piece, over
    /// [`max_bytes`].
    NoSource,
    RingFull,
    OverCap,
    /// Skipped at landing: the allocation changed (ticket), the texture was
    /// released, a later execution lands instead, the copy-out failed.
    Stale,
    Released,
    Superseded,
    Failed,
    /// Class A pages of ours whose watch bits a landing dropped
    /// (`vk_heap::own_writes`).
    OwnPages,
    /// Skipped at landing: a later execution (of any list) carries a
    /// readback of the same texture, and its landing brings newer bytes.
    Newer,
    /// Nanoseconds: in [`record`]; from the epoch's pass to the landing's
    /// start (the worker's queue); tiling into our buffers (no lock held);
    /// waiting for the ticket table, the mapping lock and the harvest's pass
    /// lock; the stores into title memory (locks held); the write-watch reads
    /// and resets after them (pass lock held); whole landings.
    RecordNs,
    WaitNs,
    TileNs,
    LockNs,
    StoreNs,
    ResetNs,
    LandNs,
    /// Executions landed (one hold of the locks each).
    Batches,
}

const KINDS: usize = K::Batches as usize + 1;

/// Since the last line, and since the start.
static NOW: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static ALL: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

fn count(k: K, n: u64) {
    if n != 0 {
        NOW[k as usize].fetch_add(n, Relaxed);
        ALL[k as usize].fetch_add(n, Relaxed);
    }
}

/// Down-ring bytes the live [`Backs`] hold.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Tests: the all-time counts and what is held now.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Totals {
    pub(crate) textures: u64,
    pub(crate) landed: u64,
    pub(crate) stale: u64,
    pub(crate) released: u64,
    pub(crate) superseded: u64,
    pub(crate) failed: u64,
    pub(crate) own_pages: u64,
    pub(crate) held: u64,
}

#[cfg(test)]
pub(crate) fn totals() -> Totals {
    let a = |k: K| ALL[k as usize].load(Relaxed);
    Totals {
        textures: a(K::Textures),
        landed: a(K::Landed),
        stale: a(K::Stale),
        released: a(K::Released),
        superseded: a(K::Superseded),
        failed: a(K::Failed),
        own_pages: a(K::OwnPages),
        held: HELD.load(Relaxed),
    }
}

/// The `vk texback` line, at most every 10 s (from the landings and the
/// Executes that carry readbacks: nothing while none are made).
fn line() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::title_mem::now_ms();
    let last = LAST.load(Relaxed);
    if now.saturating_sub(last) < 10_000
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let n: [u64; KINDS] = std::array::from_fn(|i| NOW[i].swap(0, Relaxed));
    let a = |k: K| ALL[k as usize].load(Relaxed);
    let ms = |k: K| format!("{:.1}", n[k as usize] as f64 / 1e6);
    let (by_kind, by_class, distinct) = {
        let w = WINDOW
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let kinds: Vec<String> = w
            .kinds
            .iter()
            .map(|((wd, ht, f), c, b)| {
                format!("{wd}x{ht}f{f}:{c}/{:.1}MB", *b as f64 / (1 << 20) as f64)
            })
            .collect();
        let classes: Vec<String> = w
            .classes
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0)
            .map(|(i, c)| format!("{}:{c}", SourceClass::ALL[i].name()))
            .collect();
        (kinds.join(" "), classes.join(" "), w.textures.len())
    };
    tracing::info!(
        recorded = n[K::Textures as usize],
        reads = n[K::Reads as usize],
        landed = n[K::Landed as usize],
        mb = format_args!(
            "{:.1}",
            n[K::LandedBytes as usize] as f64 / (1 << 20) as f64
        ),
        distinct,
        by_kind = %by_kind,
        by_class = %by_class,
        batches = n[K::Batches as usize],
        record_ms = %ms(K::RecordNs),
        wait_ms = %ms(K::WaitNs),
        tile_ms = %ms(K::TileNs),
        lock_ms = %ms(K::LockNs),
        store_ms = %ms(K::StoreNs),
        reset_ww_ms = %ms(K::ResetNs),
        land_ms = %ms(K::LandNs),
        on_worker = worker_on(),
        skipped_no_source = n[K::NoSource as usize],
        skipped_ring = n[K::RingFull as usize],
        skipped_cap = n[K::OverCap as usize],
        skipped_stale = n[K::Stale as usize],
        skipped_released = n[K::Released as usize],
        skipped_superseded = n[K::Superseded as usize],
        skipped_newer = n[K::Newer as usize],
        failed = n[K::Failed as usize],
        own_pages_dropped = n[K::OwnPages as usize],
        exempt_reupload_skips = crate::vk_tex::BACK_EXEMPT_SKIPS.load(Relaxed),
        held_kb = HELD.load(Relaxed) >> 10,
        landed_total = a(K::Landed),
        leaked = victory_vk::tex::leaked_readbacks(),
        "vk texback (10 s): shader-written textures copied back into title memory (VICTORY_TEXTURE_BACK); *_ms are sums over the 10 s"
    );
}

/// The landings since the last line, by kind and class, and the textures
/// they were of.
#[derive(Default)]
struct Window {
    /// ((width, height, dxgi), textures landed, bytes).
    kinds: Vec<((u32, u32, u32), u64, u64)>,
    classes: [u64; SourceClass::COUNT],
    textures: std::collections::HashSet<u64>,
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

fn landed_one(back: &Back) {
    let bytes: u64 = back.reads.iter().map(|r| r.staged.len).sum();
    count(K::Landed, 1);
    count(K::LandedBytes, bytes);
    let d = &back.snap.desc;
    let kind = (d.extent.width, d.extent.height, d.dxgi);
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = w.get_or_insert_with(Window::default);
    match w.kinds.iter_mut().find(|k| k.0 == kind) {
        Some(k) => {
            k.1 += 1;
            k.2 += bytes;
        }
        None => w.kinds.push((kind, 1, bytes)),
    }
    w.classes[back.tex.source_class().index()] += 1;
    w.textures.insert(back.tex.id());
}

// ---- record ------------------------------------------------------------------

/// One texture's readbacks in one recording.
struct Back {
    tex: Arc<VkTexture>,
    /// The image recorded against (the list holds it too).
    snap: Arc<TexImage>,
    /// One per subresource the image holds (those the ring gave room for).
    reads: Vec<Readback>,
    /// The allocation the bytes land in: `[at, at + len)`.
    at: u64,
    len: u64,
    ticket: Arc<crate::texback::Ticket>,
}

/// A recording's readbacks: kept with its list (`vklist::ListKeep`) until
/// the list is reset or released and every execution has passed, and by
/// each execution's landing until it has run.
pub(crate) struct Backs {
    ring: Arc<victory_vk::mem::staging::StagingRing>,
    engine: Arc<victory_mem::Engine>,
    /// The items' textures (read at each Execute without `items`' lock,
    /// which a landing holds).
    texs: Vec<Arc<VkTexture>>,
    items: Mutex<Vec<Back>>,
    /// The latest execution's epoch (`None`: never executed).
    latest: Mutex<Option<GpuEpoch>>,
    /// Down-ring bytes held (in [`HELD`]).
    bytes: u64,
}

/// The byte extent of `src`'s subresources from its address: `(lo, hi)`.
fn extent(src: &victory_vk::tex::Source) -> (u64, u64) {
    let lo = src.subresources.iter().map(|s| s.0).min().unwrap_or(0);
    let hi = src
        .subresources
        .iter()
        .map(|s| s.0 + s.1)
        .max()
        .unwrap_or(0);
    (lo, hi)
}

/// The resource object a texture's key names (0: a placed key with none;
/// only a replace or remap of its memory ends its tickets then).
fn owner(tex: &VkTexture) -> usize {
    match tex.key() {
        TexKey::Resource(at) => at,
        TexKey::Placed { .. } | TexKey::Handle(_) => 0,
    }
}

/// At the end of a recording (`Side::close`, before `finish`): every texture
/// of `wanted` is copied into the down ring, behind one barrier after every
/// write the recording made and before one that makes the copies visible to
/// the host. `hold` holds a texture with the list and gives the image
/// recorded against. `None`: nothing was recorded.
pub(crate) fn record(
    b: &Backend,
    rec: &mut Recorder,
    wanted: Vec<Arc<VkTexture>>,
    mut hold: impl FnMut(&Arc<VkTexture>) -> Arc<TexImage>,
) -> Option<Arc<Backs>> {
    if wanted.is_empty() {
        return None;
    }
    let t0 = std::time::Instant::now();
    let out = record_timed(b, rec, wanted, &mut hold);
    count(K::RecordNs, t0.elapsed().as_nanos() as u64);
    out
}

/// A texback texture's first recording: logged (the first 64), with where
/// it lands, so a run shows every range texback writes.
#[cold]
fn first_seen(tex: &VkTexture, snap: &TexImage, src: &victory_vk::tex::Source, at: u64, len: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 64 {
        tracing::info!(
            id = tex.id(),
            at = format_args!("{at:#x}"),
            end = format_args!("{:#x}", at + len),
            bytes = len,
            class = tex.source_class().name(),
            dxgi = snap.desc.dxgi,
            width = snap.desc.extent.width,
            height = snap.desc.extent.height,
            mips = snap.desc.mips,
            layers = snap.desc.layers,
            tiling = src.tiling,
            subresources = src.subresources.len(),
            owner = format_args!("{:#x}", owner(tex)),
            "vk texback: a texture recorded for the first time (where its landings write; first 64)"
        );
    }
}

fn record_timed(
    b: &Backend,
    rec: &mut Recorder,
    wanted: Vec<Arc<VkTexture>>,
    hold: &mut impl FnMut(&Arc<VkTexture>) -> Arc<TexImage>,
) -> Option<Arc<Backs>> {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let mut items = Vec::new();
    let mut texs = Vec::new();
    let mut bytes = 0u64;
    let mut barrier = false;
    for tex in wanted {
        let snap = hold(&tex);
        let Some(src) = snap.desc.source.as_ref() else {
            count(K::NoSource, 1);
            continue;
        };
        let (lo, hi) = extent(src);
        let subs: Vec<u32> = (0..src.subresources.len() as u32)
            .filter(|&i| snap.holds(i))
            .collect();
        if hi <= lo || subs.is_empty() {
            count(K::NoSource, 1);
            continue;
        }
        // The title's bytes are about what the ring takes (rows of the
        // linear copy; no more than a few percent apart).
        if HELD.load(Relaxed) + bytes + (hi - lo) > max_bytes() {
            count(K::OverCap, 1);
            continue;
        }
        if !barrier {
            // Every write of the recording so far (shaders, targets, copies,
            // clears) before the copies read the images.
            rec.own_barrier(
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::ALL_TRANSFER,
                A::TRANSFER_READ,
            );
            barrier = true;
        }
        let mut reads = Vec::with_capacity(subs.len());
        for i in subs {
            match victory_vk::tex::record_readback(rec, &b.staging, &snap, i) {
                Ok(r) => reads.push(r),
                Err(e) => {
                    // The copies recorded already stay (their pieces end
                    // with the others'); this subresource is not landed.
                    count(K::RingFull, 1);
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, Relaxed) {
                        tracing::warn!(error = %e, "vk texback: a readback found no room (first)");
                    }
                    break;
                }
            }
        }
        if reads.is_empty() {
            continue;
        }
        let held: u64 = reads.iter().map(|r| r.staged.len).sum();
        bytes += held;
        count(K::Textures, 1);
        count(K::Reads, reads.len() as u64);
        let (at, len) = (src.address + lo, hi - lo);
        if tex.back_first_seen() {
            first_seen(&tex, &snap, src, at, len);
        }
        let ticket = crate::texback::ticket(owner(&tex), at as usize, (at + len) as usize);
        texs.push(tex.clone());
        items.push(Back {
            tex,
            snap,
            reads,
            at,
            len,
            ticket,
        });
    }
    if items.is_empty() {
        return None;
    }
    // The copies before the host reads the pieces (after the epoch).
    rec.own_barrier(S::ALL_TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
    HELD.fetch_add(bytes, Relaxed);
    Some(Arc::new(Backs {
        ring: b.staging.clone(),
        engine: b.engine.clone(),
        texs,
        items: Mutex::new(items),
        latest: Mutex::new(None),
        bytes,
    }))
}

// ---- land ------------------------------------------------------------------

/// Whether landings run on the `vk-texback` worker thread
/// (`VICTORY_VK_TEXBACK_THREAD`, on; `=0`: on the submission watcher, as
/// before, where each landing held up the watcher's other retirements and
/// its wakes of the title's fence waits).
pub(crate) fn worker_on() -> bool {
    crate::toggled!("VICTORY_VK_TEXBACK_THREAD", on)
}

/// Executions submitted with readbacks, numbered (see
/// [`VkTexture::back_seq`]).
static SEQ: AtomicU64 = AtomicU64::new(0);

/// One execution's landing, once its epoch has passed.
struct Job {
    backs: Arc<Backs>,
    epoch: GpuEpoch,
    seq: u64,
    passed: std::time::Instant,
}

impl Job {
    fn run(self) {
        self.backs.land(self.epoch, self.seq, self.passed);
        line();
    }
}

/// The worker's queue (`None`: it could not be started; landings run where
/// their epoch passed).
fn worker() -> Option<&'static Mutex<std::sync::mpsc::Sender<Job>>> {
    static TX: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> =
        std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        match std::thread::Builder::new()
            .name("vk-texback".into())
            .spawn(move || {
                for job in rx {
                    job.run();
                }
            }) {
            Ok(_) => Some(Mutex::new(tx)),
            Err(e) => {
                tracing::warn!(error = %e, "vk texback: no worker thread; landings run on the watcher");
                None
            }
        }
    })
    .as_ref()
}

fn dispatch(job: Job) {
    if worker_on()
        && let Some(tx) = worker()
    {
        let sent = tx.lock().unwrap_or_else(|e| e.into_inner()).send(job);
        match sent {
            Ok(()) => return,
            // The worker is gone (it panicked): land here.
            Err(std::sync::mpsc::SendError(job)) => job.run(),
        }
        return;
    }
    job.run();
}

/// What became of one texture's landing.
enum Step {
    /// Tiled into the buffer of the same index; these runs go to title
    /// memory.
    Tiled(victory_vk::tex::Runs),
    /// Not at its own address (class B pages): `land_readback` writes it.
    Direct,
    Done(Outcome),
}

enum Outcome {
    Landed,
    Failed(victory_vk::error::Error),
    Stale,
    Released,
    Newer,
}

thread_local! {
    /// The landing thread's tiling buffers (one per texture of a list).
    static BUFS: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Buffers kept per landing thread.
const BUFS_KEEP: usize = 32;

impl Backs {
    /// An execution of the list was submitted and signals `epoch`: once
    /// every queue has passed it, its landing runs on the `vk-texback`
    /// worker ([`worker_on`]; else on the watcher).
    pub(crate) fn executed(self: &Arc<Self>, b: &Backend, epoch: GpuEpoch) {
        {
            let mut latest = self.latest.lock().unwrap_or_else(|e| e.into_inner());
            if *latest == Some(epoch) {
                // The same list twice in one Execute: one landing.
                return;
            }
            *latest = Some(epoch);
        }
        let seq = SEQ.fetch_add(1, Relaxed) + 1;
        let me = self.clone();
        b.submit.retire().after(
            epoch,
            Box::new(move || {
                // On the watcher, as the epoch passes: a landing of an
                // earlier execution still queued is now superseded.
                for t in &me.texs {
                    t.back_seq().fetch_max(seq, Relaxed);
                }
                dispatch(Job {
                    backs: me,
                    epoch,
                    seq,
                    passed: std::time::Instant::now(),
                })
            }),
        );
        line();
    }

    /// The execution of `epoch` (number `seq`) has run: its bytes go into
    /// title memory, unless a later execution of the list was submitted
    /// since (the card may be writing the pieces now), and texture by
    /// texture, unless a later execution of another list that read it back
    /// has run too (its landing, queued behind this one, brings newer
    /// bytes). Each texture is tiled into a buffer of ours first, with no
    /// lock held; then, holding the ticket table and the mapping lock once
    /// (and the harvest's pass lock once for the write-watched ones), the
    /// tiled runs are copied into title memory.
    fn land(&self, epoch: GpuEpoch, seq: u64, passed: std::time::Instant) {
        let t0 = std::time::Instant::now();
        count(K::WaitNs, t0.duration_since(passed).as_nanos() as u64);
        let items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        if *self.latest.lock().unwrap_or_else(|e| e.into_inner()) != Some(epoch) {
            count(K::Superseded, items.len() as u64);
            return;
        }
        count(K::Batches, 1);
        let mut bufs = BUFS.with(|b| std::mem::take(&mut *b.borrow_mut()));
        if bufs.len() < items.len() {
            bufs.resize_with(items.len(), Vec::new);
        }
        // Tile (no lock: our buffers only; the pieces stay held by `self`).
        let mut steps: Vec<Step> = items
            .iter()
            .zip(bufs.iter_mut())
            .map(|(back, buf)| {
                if back.tex.back_seq().load(Relaxed) > seq {
                    return Step::Done(Outcome::Newer);
                }
                if back.tex.released() {
                    return Step::Done(Outcome::Released);
                }
                if !victory_vk::tex::lands_in_place(&self.engine, &back.snap) {
                    return Step::Direct;
                }
                match victory_vk::tex::tile_readbacks(&back.snap, &back.reads, buf) {
                    Ok(runs) => Step::Tiled(runs),
                    Err(e) => Step::Done(Outcome::Failed(e)),
                }
            })
            .collect();
        let t1 = std::time::Instant::now();
        count(K::TileNs, t1.duration_since(t0).as_nanos() as u64);

        // Store: one hold of the ticket table and the mapping lock.
        let engine = &*self.engine;
        let store = |back: &Back, step: &Step, buf: &[u8]| -> Outcome {
            let r = match step {
                Step::Tiled(runs) => victory_vk::tex::store_tiled(&back.snap, buf, runs),
                Step::Direct => back
                    .reads
                    .iter()
                    .try_for_each(|r| victory_vk::tex::land_readback(engine, &back.snap, r)),
                Step::Done(_) => return Outcome::Stale,
            };
            match r {
                Ok(()) => Outcome::Landed,
                Err(e) => Outcome::Failed(e),
            }
        };
        crate::texback::while_valid_each(items.iter().map(|b| &*b.ticket), |valid| {
            let t2 = std::time::Instant::now();
            count(K::LockNs, t2.duration_since(t1).as_nanos() as u64);
            let mut watched = Vec::new();
            for (i, back) in items.iter().enumerate() {
                if matches!(steps[i], Step::Done(_)) {
                    continue;
                }
                if !valid[i] {
                    steps[i] = Step::Done(Outcome::Stale);
                } else if back.tex.released() {
                    steps[i] = Step::Done(Outcome::Released);
                } else if back.tex.source_class().watched().is_some() {
                    watched.push(i);
                }
            }
            // Class A: the harvest's pass lock once, around every store;
            // then the stores' own write-watch bits are dropped.
            if !watched.is_empty() {
                let ranges: Vec<(u64, u64)> = watched
                    .iter()
                    .map(|&i| (items[i].at, items[i].len))
                    .collect();
                let t3 = std::time::Instant::now();
                let (done, ow) = crate::vk_heap::own_writes(&ranges, || {
                    let t4 = std::time::Instant::now();
                    count(K::LockNs, t4.duration_since(t3).as_nanos() as u64);
                    let done: Vec<Outcome> = watched
                        .iter()
                        .map(|&i| store(&items[i], &steps[i], &bufs[i]))
                        .collect();
                    count(K::StoreNs, t4.elapsed().as_nanos() as u64);
                    done
                });
                count(K::OwnPages, ow.pages);
                count(K::ResetNs, ow.reset_ns);
                for (&i, o) in watched.iter().zip(done) {
                    steps[i] = Step::Done(o);
                }
            }
            // Elsewhere: exempt from dirty re-uploads, then stored.
            let t5 = std::time::Instant::now();
            for (i, back) in items.iter().enumerate() {
                if matches!(steps[i], Step::Done(_)) {
                    continue;
                }
                // Before the write: a drain between the write and this would
                // find the texture not yet exempt.
                back.tex.set_back_exempt();
                steps[i] = Step::Done(store(back, &steps[i], &bufs[i]));
            }
            count(K::StoreNs, t5.elapsed().as_nanos() as u64);
        });
        if bufs.len() > BUFS_KEEP {
            bufs.truncate(BUFS_KEEP);
        }
        BUFS.with(|b| *b.borrow_mut() = bufs);
        for (back, step) in items.iter().zip(steps) {
            let Step::Done(o) = step else {
                continue;
            };
            match o {
                Outcome::Stale => count(K::Stale, 1),
                Outcome::Released => count(K::Released, 1),
                Outcome::Newer => count(K::Newer, 1),
                Outcome::Failed(e) => {
                    count(K::Failed, 1);
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, Relaxed) {
                        tracing::warn!(error = %e, id = back.tex.id(), "vk texback: a landing failed (first)");
                    }
                }
                Outcome::Landed => {
                    landed_one(back);
                    if ALL[K::Landed as usize].load(Relaxed) == 1 {
                        tracing::info!(
                            id = back.tex.id(),
                            at = format_args!("{:#x}", back.at),
                            bytes = back.len,
                            class = back.tex.source_class().name(),
                            dxgi = back.snap.desc.dxgi,
                            width = back.snap.desc.extent.width,
                            height = back.snap.desc.extent.height,
                            "vk texback: the first texture readback landed in title memory"
                        );
                    }
                }
            }
        }
        drop(items);
        count(K::LandNs, t0.elapsed().as_nanos() as u64);
    }
}

/// The readbacks end with the keep: abandoned at the latest execution's
/// epoch (it has passed: the keep outlives every execution, and each
/// landing holds it), or cancelled when the list never ran.
impl Drop for Backs {
    fn drop(&mut self) {
        let latest = *self.latest.get_mut().unwrap_or_else(|e| e.into_inner());
        let items = std::mem::take(self.items.get_mut().unwrap_or_else(|e| e.into_inner()));
        for back in items {
            for r in back.reads {
                match latest {
                    Some(e) => victory_vk::tex::abandon_readback(&self.ring, r, e),
                    None => victory_vk::tex::cancel_readback(&self.ring, r),
                }
            }
        }
        HELD.fetch_sub(self.bytes, Relaxed);
    }
}
