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
        if let Some(mut o) = self.open_raw() {
            let is_buffer = |r: u64| crate::resource::buffer_bytes(r as usize as This).is_some();
            let plan = BarrierPlan::legacy(barriers, Readers::now(), is_buffer);
            o.barriers(&plan);
            log_now();
        }
    }

    /// `SyncBottomOfPipeX` / `SyncTopOfPipeX`: see
    /// `victory_vk::list::Recorder::console_sync`.
    pub(crate) fn console_sync(&mut self, flags: u32) {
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
        let plan = BarrierPlan::groups(list, Readers::now(), o.w17a);
        o.barriers(&plan);
        // Wave 17A: whole-texture discards are told to the twins after the
        // barrier.
        for (resource, range) in plan.discard_ranges {
            self.twin_discarded(resource, range);
        }
    }
}

impl Open<'_> {
    /// Records what a barrier call asks for.
    fn barriers(&mut self, plan: &BarrierPlan) {
        use super::super::{Held, alias_barrier_note, alias_read_note, alias_title_discard};
        // Wave 10B: the pooled images discarded, each held by the list.
        let mut discarded: Vec<Arc<TexImage>> = Vec::new();
        let mut images: Vec<(vk::Image, vk::ImageAspectFlags)> = Vec::new();
        for &r in plan.discards.iter() {
            if let Some((tex, image, aspect)) = crate::vk_tex::global().aliased_target(r) {
                let held = Held::new(&tex);
                discarded.push(held.snap.clone());
                self.holds.push(held);
                images.push((image, aspect));
            }
        }
        if !images.is_empty() {
            self.rec.alias_discard_images(&images);
        }
        // Reads first: a barrier out of a read state into a write is both.
        for &r in plan.reads.iter() {
            alias_read_note(self.alias, self.holds, r);
        }
        // Wave 10B: the title's discards just recorded are those images'
        // uses with their discard done (before the writes below, which then
        // find them their own and discard nothing more).
        for (snap, &(image, _)) in discarded.iter().zip(&images) {
            alias_title_discard(self.alias, snap, image);
        }
        // These record nothing but more alias discards (full barriers).
        for &(r, ahead) in plan.writes.iter() {
            alias_barrier_note(self.alias, self.holds, self.rec, r, ahead);
        }
        if !plan.list.is_empty() {
            if images.is_empty() {
                self.rec.barrier_scoped(&plan.list, plan.textures_only);
            } else {
                self.rec
                    .barrier_after_discard_scoped(&plan.list, plan.textures_only);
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
}
