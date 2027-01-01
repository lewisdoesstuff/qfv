//! The title's barriers as the recorder's, and what each hands over.

use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_GROUP;

use super::barrier_plan::{BarrierPlan, Readers};
use super::*;

/// A title barrier as the recorder's, `None` for one that records nothing:
/// the first half of a split barrier (its second half transitions, as on
/// D3D12) and a type this build does not know. Images rest in `GENERAL` and
/// buffers are title memory, so none names an object: every barrier is a
/// memory dependency, narrowed by its states.
pub(crate) fn console_barrier(d: Decoded) -> Option<ConsoleBarrier> {
    match d {
        Decoded::Transition {
            subresource,
            before,
            after,
            begin_only,
            ..
        } => (!begin_only).then_some(ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource,
            before,
            after,
        }),
        Decoded::Aliasing { .. } => Some(ConsoleBarrier::Aliasing {
            before: None,
            after: None,
        }),
        Decoded::Unordered { .. } => Some(UAV),
        Decoded::Unknown(_) => None,
    }
}

/// Earlier shader writes finish before later shader reads and writes.
pub(super) const UAV: ConsoleBarrier = ConsoleBarrier::Uav {
    image: None,
    buffer: None,
};

/// An enhanced barrier group, whose barriers are not decoded: everything
/// before finishes before everything after, with every access.
pub(crate) const COARSE: ConsoleBarrier = ConsoleBarrier::Global {
    sync_before: barrier_sync::ALL,
    sync_after: barrier_sync::ALL,
    access_before: barrier_access::COMMON,
    access_after: barrier_access::COMMON,
};

/// The most groups of one `BarrierGroups` call recorded one by one (they
/// are all the same barrier; the rest are only counted).
const GROUPS_RECORDED: u32 = 16;

impl Side {
    /// `ResourceBarrier` (L06).
    pub(crate) fn resource_barriers(&mut self, barriers: impl Iterator<Item = TitleBarrier>) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(mut o) = self.open_raw() {
            let is_buffer = |r: u64| crate::resource::buffer_bytes(r as usize as This).is_some();
            let plan = BarrierPlan::legacy(barriers, Readers::now(), is_buffer);
            o.barriers(&plan);
            plan.give_back();
            log_now();
        }
    }

    /// `SyncBottomOfPipeX` / `SyncTopOfPipeX`: see
    /// `victory_vk::list::Recorder::console_sync`.
    pub(crate) fn console_sync(&mut self, flags: u32) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(o) = self.open_raw() {
            o.rec.console_sync(flags);
        }
    }

    /// The enhanced barrier groups (L07): `D3D12_BARRIER_GROUP` entries
    /// (global, texture, buffer) become narrowed `ConsoleBarrier::Global`
    /// dependencies. [`COARSE`] only when `groups_ptr` is null or a group has
    /// an unknown type.
    pub(crate) fn barrier_groups(&mut self, groups: u32, groups_ptr: *const u8) {
        if groups == 0 {
            return;
        }
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if self.holds_clear() {
            let names = super::super::held_clear::group_acquires(groups, groups_ptr);
            self.held_clear_before_barriers(names.into_iter());
        }
        let Some(mut o) = self.open_raw() else {
            return;
        };
        if groups_ptr.is_null() {
            let n = groups.min(GROUPS_RECORDED) as usize;
            let each = [COARSE; GROUPS_RECORDED as usize];
            o.rec.barrier(&each[..n]);
            count(K::Coarse, u64::from(groups));
            count(K::Barriers, n as u64);
            return;
        }
        // SAFETY: the title passes `groups` barrier groups.
        let list = unsafe {
            std::slice::from_raw_parts(groups_ptr.cast::<D3D12_BARRIER_GROUP>(), groups as usize)
        };
        let mut plan = BarrierPlan::groups(list, Readers::now(), o.w17a);
        o.barriers(&plan);
        // Wave 17A: whole-texture discards are told to the twins after the
        // barrier.
        for (resource, range) in plan.discard_ranges.drain(..) {
            self.twin_discarded(resource, range);
        }
        plan.give_back();
    }
}

/// A texture that a barrier call names, if it is on the alias pool.
struct Pooled {
    /// `None`: a [`Held`](super::super::Held) of the list has it.
    tex: Option<Arc<VkTexture>>,
    id: victory_mem::TextureId,
    snap: Arc<TexImage>,
}

impl Pooled {
    /// `Textures::aliased_target`, with its image asked for once.
    fn of(resource: usize) -> Option<Pooled> {
        let (tex, snap) = crate::vk_tex::global().pooled(resource)?;
        Some(Pooled {
            id: tex.texture_id(),
            tex: Some(tex),
            snap,
        })
    }

    /// Holds it with the list (`Held::new` of it), by the reference that the look
    /// took. Asked for again, it is in `holds` already, and is held by another.
    fn hold_again(&mut self, holds: &mut Vec<super::super::Held>) {
        let ours = |h: &&super::super::Held| Arc::ptr_eq(&h.snap, &self.snap);
        let tex = match self.tex.take() {
            Some(tex) => tex,
            None => match holds.iter().find(ours) {
                Some(h) => h._tex.clone(),
                None => return,
            },
        };
        crate::vk_tex::note_use(self.id, crate::frame::current() as u32);
        holds.push(super::super::Held {
            _tex: tex,
            snap: self.snap.clone(),
        });
    }

    /// Holds it with the list, once an image.
    fn hold(&mut self, holds: &mut Vec<super::super::Held>) {
        if !holds.iter().any(|h| Arc::ptr_eq(&h.snap, &self.snap)) {
            self.hold_again(holds);
        }
    }
}

/// The textures that a barrier call has looked up, in that order. What a barrier
/// takes out of a read state and hands to a write is one texture, asked for
/// twice.
#[derive(Default)]
struct Looked {
    all: Vec<(usize, Option<Pooled>)>,
    /// Behind the last one found: the call's writes are in the order of its reads.
    next: usize,
}

std::thread_local! {
    /// The room of a call's [`Looked`] (empty between calls).
    static LOOKED: std::cell::Cell<Vec<(usize, Option<Pooled>)>> =
        const { std::cell::Cell::new(Vec::new()) };
}

impl Looked {
    fn new() -> Looked {
        Looked {
            all: LOOKED.try_with(std::cell::Cell::take).unwrap_or_default(),
            next: 0,
        }
    }

    fn at(&mut self, resource: usize) -> Option<&mut Pooled> {
        /// Entries looked at: one not found among them is looked up again.
        const NEAR: usize = 4;
        let near = self.all.iter().skip(self.next).take(NEAR);
        let i = match near.clone().position(|l| l.0 == resource) {
            Some(i) => {
                self.next += i + 1;
                self.next - 1
            }
            None => {
                self.all.push((resource, Pooled::of(resource)));
                self.all.len() - 1
            }
        };
        self.all[i].1.as_mut()
    }

    /// The next look starts at the call's first texture again.
    fn rewind(&mut self) {
        self.next = 0;
    }
}

impl Drop for Looked {
    fn drop(&mut self) {
        self.all.clear();
        let _ = LOOKED.try_with(|l| l.set(std::mem::take(&mut self.all)));
    }
}

impl Open<'_> {
    /// [`Open::barriers`] with each texture looked up once: the same uses,
    /// holds and commands in the same order.
    fn barriers_once(&mut self, plan: &BarrierPlan) {
        use super::super::{alias_note, alias_title_discard};
        use crate::vk_alias_own as own;
        let mut looked = Looked::new();
        let mut images: Vec<(vk::Image, vk::ImageAspectFlags, bool)> = Vec::new();
        let mut discarded: Vec<Arc<TexImage>> = Vec::new();
        for &r in plan.discards.iter() {
            if let Some(p) = looked.at(r) {
                let aspect = match p.snap.alias() {
                    Some(a) => a.aspect,
                    None => match crate::vk_tex::global().aliased_target(r) {
                        Some((_, _, aspect)) => aspect,
                        None => continue,
                    },
                };
                let may_uav = aspect.contains(vk::ImageAspectFlags::COLOR)
                    && p.snap.desc.usage.contains(vk::ImageUsageFlags::STORAGE);
                images.push((p.snap.image, aspect, may_uav));
                discarded.push(p.snap.clone());
                p.hold_again(self.holds);
            }
        }
        if !images.is_empty() {
            self.rec.alias_discard_images_typed(&images);
        }
        // Reads first: a barrier out of a read state into a write is both.
        if own::readers_on() {
            looked.rewind();
            for &r in plan.reads.iter().filter(|&&r| r != 0) {
                if let Some(p) = looked.at(r)
                    && let Some(a) = p.snap.alias()
                {
                    self.alias.read_before(a.slot, || p.snap.clone());
                    p.hold(self.holds);
                }
            }
        }
        // The title's discards just recorded are those images' uses, before the
        // writes below ([`Open::barriers`]).
        for (snap, &(image, _, _)) in discarded.iter().zip(&images) {
            alias_title_discard(self.alias, snap, image);
        }
        if own::on() {
            looked.rewind();
            let mut noted = 0;
            for &(r, ahead) in plan.writes.iter().filter(|w| w.0 != 0) {
                if let Some(p) = looked.at(r) {
                    alias_note(self.alias, self.rec, &p.snap, ahead, own::kind::BARRIER);
                    p.hold(self.holds);
                    noted += 1;
                }
            }
            if noted != 0 {
                own::STATS[own::BARRIER].fetch_add(noted, Relaxed);
            }
        }
        self.memory(plan, !images.is_empty());
    }

    /// The call's memory barrier, right behind the discard of its images if it
    /// has any (`discarded`), and its counts.
    fn memory(&mut self, plan: &BarrierPlan, discarded: bool) {
        if !plan.list.is_empty() {
            if discarded {
                self.rec
                    .barrier_after_discard_scoped(&plan.list, plan.textures_only);
            } else {
                self.rec.barrier_scoped(&plan.list, plan.textures_only);
            }
            count(K::Barriers, plan.list.len() as u64);
        }
        for (which, n) in [
            (K::Coarse, plan.coarse),
            (K::BufferBarriers, u64::from(plan.buffers)),
            (K::UnknownBarriers, plan.unknown),
        ] {
            if n != 0 {
                count(which, n);
            }
        }
    }

    /// Records what a barrier call asks for.
    fn barriers(&mut self, plan: &BarrierPlan) {
        if super::super::lifecycle::barrier_list_fast() {
            return self.barriers_once(plan);
        }
        use super::super::{Held, alias_barrier_note, alias_read_note, alias_title_discard};
        // Wave 10B: the pooled images discarded, each held by the list.
        let mut discarded: Vec<Arc<TexImage>> = Vec::new();
        let mut images: Vec<(vk::Image, vk::ImageAspectFlags, bool)> = Vec::new();
        for &r in plan.discards.iter() {
            if let Some((tex, image, aspect)) = crate::vk_tex::global().aliased_target(r) {
                let held = Held::new(&tex);
                let may_uav = aspect.contains(vk::ImageAspectFlags::COLOR)
                    && held.snap.desc.usage.contains(vk::ImageUsageFlags::STORAGE);
                discarded.push(held.snap.clone());
                self.holds.push(held);
                images.push((image, aspect, may_uav));
            }
        }
        if !images.is_empty() {
            self.rec.alias_discard_images_typed(&images);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for &r in plan.reads.iter() {
            alias_read_note(self.alias, self.holds, r);
        }
        // Wave 10B: the title's discards just recorded are those images'
        // uses with their discard done (before the writes below, which then
        // find them their own and discard nothing more).
        for (snap, &(image, _, _)) in discarded.iter().zip(&images) {
            alias_title_discard(self.alias, snap, image);
        }
        // These record nothing but more alias discards (full barriers).
        for &(r, ahead) in plan.writes.iter() {
            alias_barrier_note(self.alias, self.holds, self.rec, r, ahead);
        }
        self.memory(plan, !images.is_empty());
    }
}
