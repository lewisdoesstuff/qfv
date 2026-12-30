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
    let _up = raise_if_mips_worker();
    card.prepare_views(
        super::super::TexKey::Handle(handle),
        t.image,
        &t.desc,
        t.first_level,
        false,
    )
}

/// Views [`warm_views`] made.
pub(super) static WARMED: AtomicU64 = AtomicU64::new(0);

/// Views made ahead and views left alone, for the 10 s line.
pub(super) fn views_line() -> String {
    format!(
        "views_warmed={} views_stood={} {}",
        WARMED.load(Relaxed),
        VIEWS_STOOD.load(Relaxed),
        crate::descriptor::late_mirror::line()
    )
}

/// Makes what the title's next view writes at handle `handle` will need, on
/// the worker instead of at those writes, which the thread that coordinates
/// the render jobs makes: the image views of the handle's new image `t` (of
/// levels from `first` on; the driver takes longer over one than the rest of
/// a swap-in), and the views' entries in the view table.
///
/// The writes are known: the title rewrites one view a texture and only moves
/// its first level (`front::rewrite_view`), to `view_from` at the swap-in
/// (what the texture shows until its old levels are released) and to `first`
/// at the release. The other words are those of the last such view of a
/// texture of this description ([`Shape::view`]). A guess that turns out
/// wrong is a view and an entry nobody names: the one goes with the image, the
/// other with the handle.
///
/// Not counted among the round's views ([`views_first`]): no slot this round
/// re-points needs them, so no show waits for a gate because of them. A title
/// write that finds one still young treats it as one it had just made itself
/// (vk-w20a).
pub(super) fn warm_views(
    handle: u64,
    shape: &Shape,
    (view_from, first): (u32, u32),
    t: &tex::Texture,
) {
    if !batch_views() {
        return;
    }
    let _up = raise_if_mips_worker();
    let (Some(words), Some(b)) = (shape.view.get(), crate::backend::vk_if_made()) else {
        return;
    };
    // A handle released meanwhile gets no entry: those it has are freed only
    // `KEEP_FRAMES` frames after its release, far longer than this takes.
    let Some(key) = with_mips_ref(|m| record_ref(m, handle).ok().map(|r| r.key)) else {
        return;
    };
    let mut last = None;
    for from in [first, view_from] {
        if from >= t.desc.mips || last == Some(from) {
            continue;
        }
        last = Some(from);
        let mut w = *words;
        // Every kind of view a streamed texture has names its first level and
        // its levels in these two.
        (w[4], w[5]) = (from, t.desc.mips - from);
        (w[10], w[11]) = (handle as u32, (handle >> 32) as u32);
        let Ok(look) = crate::vkdesc::look(w.first_chunk(), false, &t.desc)
            .and_then(|l| crate::vkdesc::resident(l, t.first_level))
        else {
            continue;
        };
        crate::descriptor::make_entry(&key, &w);
        if b.views
            .get_born(&b.dev, &look.view_desc(t.image), 0)
            .is_ok_and(|v| v.made)
        {
            WARMED.fetch_add(1, Relaxed);
        }
    }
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
