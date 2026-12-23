//! The stamp of a texture's last use, for the order of evictions.

use super::*;

/// Frames per use-stamp epoch, as a shift: [`note_use`] stamps a texture at
/// most once per `1 << USE_EPOCH_SHIFT` frames (Wave 6A's 8). The eviction's
/// horizon is 60-600 frames and the grow window [`GROW_WINDOW`] is 8, so a
/// stamp up to 7 frames old changes neither.
pub(crate) const USE_EPOCH_SHIFT: u32 = 3;

/// `VICTORY_VK_NOTE_USE_LOCKFREE=0`: [`note_use`] goes back to the per-thread
/// 2048-slot cache in front of `note_use_id` (the escape hatch).
fn note_use_lockfree() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NOTE_USE_LOCKFREE").as_deref() != Ok("0"))
}

/// A use of texture `id` in `frame`, for the pressure eviction's order (the
/// policy's last-use stamp) and the grow set: vkdesc's slot sync calls it
/// for each texture view in a slot (changed or not), and a list's
/// `Held::new` for each texture it holds. **Lock-free**: one relaxed load of
/// the texture's own word in the policy's dense stamp table when it was
/// already stamped this epoch (the ~30k+ unchanged slots a frame), a store
/// once an epoch. Safe on any title thread. Nothing under D3D12, with
/// residency off, or before the backend exists.
#[inline]
pub fn note_use(id: TextureId, frame: u32) {
    // `VICTORY_TRACE_OUT`: a texture the frame uses (its source's pages).
    crate::trace::content::note_texture(id.0);
    if !residency_on() {
        return;
    }
    // vk-note-use-lockfree (uProf 1737: this was #6 of the process, IPC
    // 0.38, 35 misaligned loads PTI): the per-thread 2048-slot cache below
    // (32 KiB, all of L1D) thrashed against ~53k live textures and fell
    // through to `note_use_id` most of the time. The policy's dense,
    // id-indexed stamp table is now the dedupe itself.
    if note_use_lockfree() {
        // The backend's policy, cached at `attach` (the same object as
        // `card.policy()`, without the two `Arc`s and the dyn call).
        if let Some(p) = POLICY.get()
            && p.note_use_epoch(id, frame, USE_EPOCH_SHIFT)
        {
            global().note_use_shrunk(id);
        }
        return;
    }
    note_use_cached(id, frame);
}

/// The attached backend's residency policy ([`attach`]), for [`note_use`].
pub(super) static POLICY: OnceLock<&'static victory_mem::resid::ResidencyPolicy> = OnceLock::new();

/// The escape hatch's path (`VICTORY_VK_NOTE_USE_LOCKFREE=0`): Wave 6A's
/// per-thread 2048-slot direct-mapped cache of `(id, epoch)` in front of
/// `note_use_id`.
#[cold]
fn note_use_cached(id: TextureId, frame: u32) {
    let epoch = frame >> USE_EPOCH_SHIFT;
    thread_local! {
        static CACHE: std::cell::RefCell<Box<[(u64, u32)]>> =
            std::cell::RefCell::new(vec![(0u64, u32::MAX); 2048].into_boxed_slice());
    }
    let key = u64::from(id.0);
    let already = CACHE
        .try_with(|c| {
            let mut tbl = c.borrow_mut();
            let slot = (key as usize) & 2047;
            if tbl[slot] == (key, epoch) {
                true
            } else {
                tbl[slot] = (key, epoch);
                false
            }
        })
        .unwrap_or(false);
    if !already {
        global().note_use_id(id, frame);
    }
}
