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
//!   execution's epoch, once every queue has passed it, runs a landing on the
//!   watcher (`Retire::after`): the bytes are tiled into the texture's title
//!   memory (`victory_vk::tex::land_readback`). A list the title executes
//!   again lands again; an earlier execution's landing is skipped when a
//!   later one was submitted (its own landing brings newer bytes).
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
    /// (`vk_heap::own_write`).
    OwnPages,
}

const KINDS: usize = K::OwnPages as usize + 1;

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
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now.saturating_sub(last) < 10_000
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let n: [u64; KINDS] = std::array::from_fn(|i| NOW[i].swap(0, Relaxed));
    let a = |k: K| ALL[k as usize].load(Relaxed);
    tracing::info!(
        recorded = n[K::Textures as usize],
        reads = n[K::Reads as usize],
        landed = n[K::Landed as usize],
        mb = format_args!(
            "{:.1}",
            n[K::LandedBytes as usize] as f64 / (1 << 20) as f64
        ),
        skipped_no_source = n[K::NoSource as usize],
        skipped_ring = n[K::RingFull as usize],
        skipped_cap = n[K::OverCap as usize],
        skipped_stale = n[K::Stale as usize],
        skipped_released = n[K::Released as usize],
        skipped_superseded = n[K::Superseded as usize],
        failed = n[K::Failed as usize],
        own_pages_dropped = n[K::OwnPages as usize],
        exempt_reupload_skips = crate::vk_tex::BACK_EXEMPT_SKIPS.load(Relaxed),
        held_kb = HELD.load(Relaxed) >> 10,
        landed_total = a(K::Landed),
        leaked = victory_vk::tex::leaked_readbacks(),
        "vk texback (10 s): shader-written textures copied back into title memory (VICTORY_TEXTURE_BACK)"
    );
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
        TexKey::Placed { .. } => 0,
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
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let mut items = Vec::new();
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
        let ticket = crate::texback::ticket(owner(&tex), at as usize, (at + len) as usize);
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
        items: Mutex::new(items),
        latest: Mutex::new(None),
        bytes,
    }))
}

// ---- land ------------------------------------------------------------------

impl Backs {
    /// An execution of the list was submitted and signals `epoch`: its
    /// landing runs on the watcher once every queue has passed it.
    pub(crate) fn executed(self: &Arc<Self>, b: &Backend, epoch: GpuEpoch) {
        {
            let mut latest = self.latest.lock().unwrap_or_else(|e| e.into_inner());
            if *latest == Some(epoch) {
                // The same list twice in one Execute: one landing.
                return;
            }
            *latest = Some(epoch);
        }
        let me = self.clone();
        b.submit
            .retire()
            .after(epoch, Box::new(move || me.land(epoch)));
        line();
    }

    /// The execution of `epoch` has run: its bytes go into title memory,
    /// unless a later execution was submitted since (its landing brings
    /// newer bytes; the card may be writing the pieces now).
    fn land(&self, epoch: GpuEpoch) {
        let items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        if *self.latest.lock().unwrap_or_else(|e| e.into_inner()) != Some(epoch) {
            count(K::Superseded, items.len() as u64);
            return;
        }
        for back in items.iter() {
            land_one(&self.engine, back);
        }
        drop(items);
        line();
    }
}

/// One texture's landing (see the module note's pitfalls).
fn land_one(engine: &victory_mem::Engine, back: &Back) {
    let write = || {
        back.reads
            .iter()
            .try_for_each(|r| victory_vk::tex::land_readback(engine, &back.snap, r))
    };
    let done = crate::texback::while_valid(&back.ticket, || {
        if back.tex.released() {
            return None;
        }
        if back.tex.source_class().watched().is_some() {
            let (out, pages) = crate::vk_heap::own_write(back.at, back.len, write);
            count(K::OwnPages, pages);
            Some(out)
        } else {
            // Before the write: a drain between the write and this would
            // find the texture not yet exempt.
            back.tex.set_back_exempt();
            Some(write())
        }
    });
    match done {
        None => count(K::Stale, 1),
        Some(None) => count(K::Released, 1),
        Some(Some(Err(e))) => {
            count(K::Failed, 1);
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(error = %e, id = back.tex.id(), "vk texback: a landing failed (first)");
            }
        }
        Some(Some(Ok(()))) => {
            count(K::Landed, 1);
            count(
                K::LandedBytes,
                back.reads.iter().map(|r| r.staged.len).sum(),
            );
            let n = ALL[K::Landed as usize].load(Relaxed);
            if n == 1 {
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
