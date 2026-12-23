//! The heap slots that name a TLAS, and their rewrite when it is built.

use super::*;

#[derive(Default)]
pub(super) struct SlotTrack {
    /// Console TLAS VA -> currently live heap slots naming it.
    by_va: HashMap<u64, Vec<u32>>,
    /// Heap slot -> console TLAS VA it currently names.
    by_slot: HashMap<u32, u64>,
}

impl SlotTrack {
    fn remove_slot(&mut self, slot: u32) {
        if let Some(old_va) = self.by_slot.remove(&slot) {
            if let Some(v) = self.by_va.get_mut(&old_va) {
                if let Some(pos) = v.iter().position(|&s| s == slot) {
                    v.swap_remove(pos);
                }
                if v.is_empty() {
                    self.by_va.remove(&old_va);
                }
            }
        }
    }

    pub(super) fn set(&mut self, slot: u32, console_va: u64) {
        if let Some(&old_va) = self.by_slot.get(&slot) {
            if old_va == console_va {
                return;
            }
            self.remove_slot(slot);
        }
        if console_va != 0 {
            self.by_slot.insert(slot, console_va);
            self.by_va.entry(console_va).or_default().push(slot);
        }
    }

    pub(super) fn evict_range(&mut self, start: u64, end: u64) {
        let vas: Vec<u64> = self
            .by_va
            .keys()
            .copied()
            .filter(|&va| start <= va && va < end)
            .collect();
        for va in vas {
            if let Some(slots) = self.by_va.remove(&va) {
                for s in slots {
                    if self.by_slot.get(&s) == Some(&va) {
                        self.by_slot.remove(&s);
                    }
                }
            }
        }
    }
}
impl VkRtManager {
    // ---- lookups -----------------------------------------------------

    pub(in crate::vkrt) fn tlas_address(&self, console_va: u64) -> u64 {
        if console_va != 0 {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(e) = map.get(&console_va)
                && e.kind == AsKind::Tlas
            {
                STATS[S_HIT].fetch_add(1, Ordering::Relaxed);
                return e.accel.address();
            }
        }
        STATS[S_EMPTY].fetch_add(1, Ordering::Relaxed);
        self.empty_tlas.address()
    }

    pub(in crate::vkrt) fn tlas_for_slot(&self, console_va: u64, heap_slot: u32) -> u64 {
        {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.set(heap_slot, console_va);
        }
        self.tlas_address(console_va)
    }

    pub(in crate::vkrt) fn forget_slot(&self, heap_slot: u32) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.remove_slot(heap_slot);
    }

    pub(in crate::vkrt) fn refresh_va_of(&self, heap_slot: u32) -> Option<u64> {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.by_slot.get(&heap_slot).copied()
    }

    pub(in crate::vkrt) fn copy_slots(&self, to: u32, from: u32, count: u32) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let src_vas: Vec<Option<u64>> = (0..count)
            .map(|i| slots.by_slot.get(&(from + i)).copied())
            .collect();
        for (i, va) in src_vas.into_iter().enumerate() {
            let dst = to + i as u32;
            match va {
                Some(v) => slots.set(dst, v),
                None => slots.remove_slot(dst),
            }
        }
    }

    /// The heap slots naming `console_va` are written on `cb` (GPU timeline,
    /// after the TLAS build's barrier) so in-flight GPU work never reads an
    /// unbuilt TLAS.
    pub(super) fn refresh_slots(
        &self,
        cb: vk::CommandBuffer,
        console_va: u64,
        address: vk::DeviceAddress,
    ) {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_va
            .get(&console_va)
            .cloned()
            .unwrap_or_default();
        if slots.is_empty() {
            return;
        }
        if self.record_refresh(cb, &slots, console_va, address) {
            refresh_barrier(self.b, cb);
        }
    }

    /// The card's refresh of `slots` to the structure at `address`, for
    /// those still tagged `console_va` when it runs (run 1719: one the
    /// title gave to a texture since got the TLAS address over its image
    /// descriptor; `Heap::record_refresh_accel`). Whether anything was
    /// recorded (the caller's barrier follows).
    fn record_refresh(
        &self,
        cb: vk::CommandBuffer,
        slots: &[u32],
        console_va: u64,
        address: vk::DeviceAddress,
    ) -> bool {
        match self.b.heap.record_refresh_accel(
            &self.b.dev,
            cb,
            slots,
            accel_tag(console_va),
            address,
        ) {
            Ok(w) => {
                if w {
                    rt10(R_REFRESH, 1);
                    rt10(R_REFRESH_SLOTS, slots.len() as u64);
                }
                w
            }
            Err(e) => {
                rt10(R_REFRESH_ERR, 1);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(error = %e, "vk RT: no TLAS slot refresh");
                });
                false
            }
        }
    }

    /// [`Self::refresh_slots`] for several structures: every structure's
    /// tagged compare-and-swap refresh (`Heap::record_refresh_accel`), then
    /// one barrier. A slot refreshed twice (two builds of one structure in
    /// the call) gets a compute barrier between its two refreshes (title
    /// order: the later one wins).
    pub(super) fn refresh_slots_batch(
        &self,
        cb: vk::CommandBuffer,
        built: &[(u64, vk::DeviceAddress)],
    ) {
        let by: Vec<(Vec<u32>, u64, vk::DeviceAddress)> = {
            let g = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            built
                .iter()
                .map(|(va, a)| (g.by_va.get(va).cloned().unwrap_or_default(), *va, *a))
                .collect()
        };
        // Slots refreshed since the last barrier, and whether any was.
        let mut written: Vec<u32> = Vec::new();
        let mut any = false;
        for (slots, va, address) in by {
            if slots.is_empty() {
                continue;
            }
            if slots.iter().any(|s| written.contains(s)) {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    )];
                // SAFETY: `cb` is recording outside a render pass.
                unsafe {
                    self.b.dev.device.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().memory_barriers(&mb),
                    );
                }
                written.clear();
            }
            if self.record_refresh(cb, &slots, va, address) {
                written.extend_from_slice(&slots);
                any = true;
            }
        }
        if any {
            refresh_barrier(self.b, cb);
            card_stamp(&self.b.dev, cb, "slots", [built.len() as u32, 0, 0, 0]);
        }
    }
}

/// After the TLAS slot refreshes on `cb` (compute writes of binding 0):
/// all later work reads the refreshed slots.
fn refresh_barrier(b: &Backend, cb: vk::CommandBuffer) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT,
        )];
    // SAFETY: `cb` is recording outside a render pass.
    unsafe {
        b.dev
            .device
            .cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
    }
}
