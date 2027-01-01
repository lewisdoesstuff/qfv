//! Pooled images (`vk_alias_own`) under a list: the uses it records, the
//! title's own discards and barriers, and at Execute the takeover discards that
//! go ahead of the recordings whose claims need them.

use super::*;

/// One use of a pooled image recorded now (`vk_alias_own`): a handover
/// inside the recording gets its discard right here, ahead of the use.
pub(crate) fn alias_use(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    rec: &mut Recorder,
    snap: &Arc<crate::vk_tex::TexImage>,
    kind: u8,
) {
    alias_note(alias, rec, snap, true, kind);
}

/// Wave 10B (`vk_alias_own::title_claim_on`): the title's own discard of
/// `snap` (its barrier's `UNDEFINED` / `DISCARD`, or a legacy aliasing
/// barrier), just recorded inline as `image`, counts as the image's use
/// here with its discard done: a first use of it in the list needs no
/// discard of ours ahead of the list. Only when `image` is the image the
/// barrier discarded (a residency swap between the two looks finds
/// another, which then keeps its claim).
pub(crate) fn alias_title_discard(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    snap: &Arc<crate::vk_tex::TexImage>,
    image: vk::Image,
) {
    let Some(a) = snap.alias() else {
        return;
    };
    if snap.image != image
        || !crate::vk_alias_own::on()
        || !crate::vk_alias_own::title_claim_on()
        || crate::vk_alias_own::hdr_zero_clear_format(snap.desc.dxgi)
    {
        return;
    }
    let first = !alias.used_bits().get(a.slot);
    alias.title_discarded(a.slot, || snap.clone());
    crate::vk_alias_own::note_title_discard(first);
}

/// [`alias_use`], or (`ahead` false) a write noted after it was made (a UAV
/// barrier naming the image): it is claimed with the list and owns its
/// tiles from here, but a handover found now is not discarded (that would
/// throw away the write the barrier orders).
pub(crate) fn alias_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    rec: &mut Recorder,
    snap: &Arc<crate::vk_tex::TexImage>,
    ahead: bool,
    kind: u8,
) {
    let Some(a) = snap.alias() else {
        return;
    };
    if !crate::vk_alias_own::on() {
        return;
    }
    if alias.used(a.slot, kind, || snap.clone()) {
        if ahead {
            let may_uav = a.aspect.contains(vk::ImageAspectFlags::COLOR)
                && snap.desc.usage.contains(vk::ImageUsageFlags::STORAGE);
            rec.alias_discard_images_typed(&[(snap.image, a.aspect, may_uav)]);
            if crate::vk_alias_own::hdr_zero_clear_format(snap.desc.dxgi) {
                rec.alias_clear_color_images(&[snap.image]);
            }
            crate::vk_alias_own::STATS[crate::vk_alias_own::IN_LIST].fetch_add(1, Relaxed);
        } else {
            crate::vk_alias_own::STATS[crate::vk_alias_own::LATE].fetch_add(1, Relaxed);
        }
    }
}

/// Main 12-07 (runs 1627/1628): a barrier of the title that names
/// `resource` as about to be written (a transition into a write state or
/// layout) or as written (a UAV barrier, `ahead` false). Shaders write the
/// pool's targets through the resource heap (SM 6.6 indexing) and through
/// table ranges past their first view, which no scan of the bound state
/// sees; the barriers name them. Unnoted, such a write neither discards
/// the image it takes tiles from nor claims them, and the next noted use
/// of that image then discards what the unnoted write made (or keeps its
/// stale state over another's bytes).
pub(crate) fn alias_barrier_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    holds: &mut Vec<Held>,
    rec: &mut Recorder,
    resource: usize,
    ahead: bool,
) {
    if resource == 0 || !crate::vk_alias_own::on() {
        return;
    }
    let Some((vk, _, _)) = crate::vk_tex::global().aliased_target(resource) else {
        return;
    };
    let held = Held::new(&vk);
    alias_note(
        alias,
        rec,
        &held.snap,
        ahead,
        crate::vk_alias_own::kind::BARRIER,
    );
    crate::vk_alias_own::STATS[crate::vk_alias_own::BARRIER].fetch_add(1, Relaxed);
    if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
        holds.push(held);
    }
}

/// Magenta fix (12-08): a barrier of the title names `resource` with a read
/// state before it: if it is a pooled image, the list finds it as something
/// to read (`vk_alias_own::InList::read_before`; readers after a takeover go
/// private at submission). Holds the image like the other barrier notes.
pub(crate) fn alias_read_note(
    alias: &mut crate::vk_alias_own::InList<Arc<crate::vk_tex::TexImage>>,
    holds: &mut Vec<Held>,
    resource: usize,
) {
    if resource == 0 || !crate::vk_alias_own::readers_on() {
        return;
    }
    let Some((vk, _, _)) = crate::vk_tex::global().aliased_target(resource) else {
        return;
    };
    let held = Held::new(&vk);
    let Some(a) = held.snap.alias() else {
        return;
    };
    alias.read_before(a.slot, || held.snap.clone());
    if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &held.snap)) {
        holds.push(held);
    }
}

/// The claims of `keep`'s alias-pool uses at this execution: the images
/// that took tiles over (to be discarded ahead of the list).
fn alias_claims(keep: &ListKeep) -> Vec<Arc<crate::vk_tex::TexImage>> {
    use crate::vk_alias_own as own;
    let claims = own::submit_claims(&keep.alias);
    let (hit, readers) = (claims.discard, claims.readers);
    // Readers after a takeover go private (claimed before: one never
    // claimed read nothing of its own). Before the first claims below.
    for img in readers {
        if img.alias().is_some_and(own::ever_claimed) {
            own::queue_private(img.id.0);
        }
    }
    let hit: Vec<Arc<crate::vk_tex::TexImage>> = hit
        .into_iter()
        .filter(|img| img.alias().is_some())
        .cloned()
        .collect();
    let firsts = hit
        .iter()
        .filter(|img| img.alias().is_some_and(own::first_claim))
        .count();
    own::STATS[own::FIRST].fetch_add(firsts as u64, Relaxed);
    hit
}

/// `recs` with the takeover discards of their lists' claims (made list by
/// list in submission order) in preludes of ours: one ahead of the first
/// list that has any, carrying every later list's whose tiles no list in
/// between touched; another only where a list's discards meet a tile
/// touched since (`vk_alias_own::place`; `VICTORY_VK_ALIAS_PRELUDE_BATCH=0`:
/// one ahead of each such list, as before).
fn alias_preludes_placed(
    takes: &[Vec<Arc<crate::vk_tex::TexImage>>],
    holds: &[Arc<ListKeep>],
) -> Vec<usize> {
    if !crate::vk_alias_own::batch_on() {
        return takes
            .iter()
            .enumerate()
            .map(|(i, t)| if t.is_empty() { usize::MAX } else { i })
            .collect();
    }
    let slots: Vec<Vec<u32>> = takes
        .iter()
        .map(|t| {
            t.iter()
                .filter_map(|img| img.alias().map(|a| a.slot))
                .collect()
        })
        .collect();
    crate::vk_alias_own::place_live(&slots, |i, bits| {
        let k = &holds[i];
        bits.or(k.alias.used_bits());
        // Reads too, as far as they are known (the textures the list holds:
        // targets, copy operands, resources its barriers name). Sampled
        // reads are not held, which is why this placement is off by
        // default (`vk_alias_own::batch_on`).
        for h in k.held.iter() {
            if let Some(a) = h.snap.alias() {
                bits.set(a.slot);
            }
        }
    })
}

pub(super) fn with_alias_preludes(
    b: &'static Backend,
    kind: QueueKind,
    recs: Vec<(Executable, u64)>,
    holds: &[Arc<ListKeep>],
) -> Vec<(Executable, u64)> {
    let takes: Vec<Vec<Arc<crate::vk_tex::TexImage>>> = holds
        .iter()
        .map(|k| {
            if k.alias.is_empty() {
                Vec::new()
            } else {
                alias_claims(k)
            }
        })
        .collect();
    crate::vk_alias_own::log_now();
    crate::vk_alias_own::log_opt_now();
    if takes.iter().all(Vec::is_empty) {
        return recs;
    }
    let at = alias_preludes_placed(&takes, holds);
    let mut out = Vec::with_capacity(recs.len() + 1);
    let mut preludes = 0;
    for (i, pair) in recs.into_iter().enumerate() {
        if at[i] == i {
            let group: Vec<usize> = (i..takes.len()).filter(|&j| at[j] == i).collect();
            if let Some(pre) = alias_prelude(b, kind, &takes, &group, holds) {
                out.push((pre, 0));
                preludes += 1;
            }
        }
        out.push(pair);
    }
    crate::vk_alias_own::note_execute_preludes(preludes);
    out
}

/// A recording of ours that discards (`UNDEFINED -> GENERAL`) the images the
/// lists `group` (the first is the list it runs ahead of) took tiles over
/// with, to run ahead of `group[0]` on its queue. It holds those lists'
/// keeps until it has run.
fn alias_prelude(
    b: &'static Backend,
    kind: QueueKind,
    takes: &[Vec<Arc<crate::vk_tex::TexImage>>],
    group: &[usize],
    holds: &[Arc<ListKeep>],
) -> Option<Executable> {
    use crate::vk_alias_own as own;
    let take: Vec<(vk::Image, vk::ImageAspectFlags)> = group
        .iter()
        .flat_map(|&j| takes[j].iter())
        .filter_map(|img| img.alias().map(|a| (img.image, a.aspect)))
        .collect();
    if take.is_empty() {
        return None;
    }
    let clear: Vec<vk::Image> = group
        .iter()
        .flat_map(|&j| takes[j].iter())
        .filter(|img| img.alias().is_some() && own::hdr_zero_clear_format(img.desc.dxgi))
        .map(|img| img.image)
        .collect();
    own::STATS[own::AHEAD].fetch_add(take.len() as u64, Relaxed);
    let moved: usize = group.iter().skip(1).map(|&j| takes[j].len()).sum();
    own::STATS[own::MOVED].fetch_add(moved as u64, Relaxed);
    let keeps: Vec<Arc<ListKeep>> = group.iter().map(|&j| holds[j].clone()).collect();
    let heaps = b.heap.addrs(&b.samplers);
    let mut rec = match Recorder::begin_on(&b.dev, &b.arenas, &b.writer, heaps, kind) {
        Ok(r) => r,
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::error!(error = %e, "vk: an alias takeover discard cannot begin a recording");
            }
            return None;
        }
    };
    rec.alias_discard_images(&take);
    if !clear.is_empty() {
        rec.alias_clear_color_images(&clear);
    }
    match rec.finish() {
        Ok(r) => {
            own::STATS[own::PRELUDES].fetch_add(1, Relaxed);
            Some(b.submit.executable(r, Some(Box::new(keeps))))
        }
        Err(e) => {
            tracing::error!(error = %e, "vk: an alias takeover discard cannot finish");
            None
        }
    }
}
