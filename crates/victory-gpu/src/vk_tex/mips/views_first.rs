//! The gate between the views of a new image and the re-point of the slots
//! that will name them.

use super::*;

// ---- views first (vk-w16b) ---------------------------------------------------

/// Jobs whose show's re-point waited for a gate read after its views were
/// made, and those views (the round's gate; no wait of its own beside the
/// item's epoch).
pub(crate) static MIPS_VIEWS_GATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIPS_VIEWS_MADE: AtomicU64 = AtomicU64::new(0);
/// Waits on a gate of their own: views of found images, or views a slot
/// that named a handle during the round's wait needed (`late`), and the
/// views they covered.
pub(crate) static MIPS_GATE_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIPS_LATE_VIEWS: AtomicU64 = AtomicU64::new(0);
/// Gates the card did not reach in [`GATE_WAIT_MAX`] (the shows go ahead).
pub(crate) static MIPS_GATE_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// The longest [`gate_wait`] waits (the item's wait has its own 10 s).
const GATE_WAIT_MAX: Duration = Duration::from_secs(10);

/// vk-w16b (runs 2047/2048/2060: device lost reading a 4 MiB arena block
/// freed 5 s after its last image; the mips worker re-points ~3k slots a
/// second): makes now every view the re-point of `handle`'s slots onto `t`
/// will write, and returns how many it made (0: each existed, or no slot
/// names the handle). On NVIDIA an image descriptor is an index into the
/// driver's texture-header pool, reused once its view is destroyed: a list
/// in flight that reads a slot just given a view made after the list was
/// submitted can read the index's previous header, a view of an image long
/// retired whose block may be freed (`vkdesc::prepare_views`). The show
/// re-points only once everything submitted before the views were made is
/// done. Off with `VICTORY_VK_SWAP_VIEWS_FIRST=0`.
pub(in crate::vk_tex) fn views_first(
    card: &dyn super::super::TexCard,
    handle: u64,
    t: &tex::Texture,
) -> usize {
    if !super::super::swap_views_first_on() {
        return 0;
    }
    card.prepare_views(
        super::super::TexKey::Handle(handle),
        t.image,
        &t.desc,
        t.first_level,
        false,
    )
}

/// The handles of the found images among `direct`.
pub(super) fn direct_keys(direct: &[(Job, Option<Arc<TexImage>>)]) -> Vec<u64> {
    direct
        .iter()
        .filter(|(_, i)| i.is_some())
        .map(|(j, _)| j.handle)
        .collect()
}

/// Reads a gate after `made` views of the re-points of `handles` and waits
/// until the card has reached it (bounded).
pub(in crate::vk_tex) fn gate_wait(card: &dyn super::super::TexCard, handles: &[u64], made: usize) {
    MIPS_GATE_WAITS.fetch_add(1, Relaxed);
    MIPS_LATE_VIEWS.fetch_add(made as u64, Relaxed);
    let g = card.submitted();
    wait_gate(card, g, handles.len());
}

/// Waits until the card has reached gate `g` (read after the views of `n`
/// handles' re-points were made), bounded by [`GATE_WAIT_MAX`].
pub(super) fn wait_gate(card: &dyn super::super::TexCard, g: GpuEpoch, n: usize) {
    let start = Instant::now();
    while !card.wait_reached(g, 100_000_000) {
        if start.elapsed() > GATE_WAIT_MAX {
            MIPS_GATE_TIMEOUTS.fetch_add(1, Relaxed);
            premise(Premise::Card, || {
                format!(
                    "the card did not reach the views' gate of {n} handles in 10 s: re-pointed anyway"
                )
            });
            break;
        }
    }
}
