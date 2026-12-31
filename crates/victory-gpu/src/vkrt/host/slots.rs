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

    /// `to..to + count` name what `from..from + count` named before the
    /// copy, also where the two overlap.
    fn copy_range(&mut self, to: u32, from: u32, count: u32) {
        let src_vas: Vec<Option<u64>> = (0..count)
            .map(|i| self.by_slot.get(&(from + i)).copied())
            .collect();
        for (i, va) in src_vas.into_iter().enumerate() {
            let dst = to + i as u32;
            match va {
                Some(v) => self.set(dst, v),
                None => self.remove_slot(dst),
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

    pub(in crate::vkrt) fn copy_slots(&self, to: u32, from: u32, count: u32) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.copy_range(to, from, count);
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

    /// [`Self::refresh_slots`] for several structures: with
    /// `VICTORY_VK_RT_SLOT_BATCH` (default on), all slots across `built` are
    /// refreshed in a single batched compute dispatch (deduplicated so the
    /// last build of a duplicate slot wins), then one barrier. With `=0`,
    /// uses the legacy 20-slot push-constant loop.
    pub(super) fn refresh_slots_batch(
        &self,
        cb: vk::CommandBuffer,
        scratch: &mut BuildScratch,
        built: &[(u64, vk::DeviceAddress)],
    ) {
        let by: Vec<(Vec<u32>, u64, vk::DeviceAddress)> = {
            let g = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            built
                .iter()
                .map(|(va, a)| (g.by_va.get(va).cloned().unwrap_or_default(), *va, *a))
                .collect()
        };
        if victory_vk::desc::accel_refresh_batch_spv::batch_enabled() {
            use victory_vk::desc::accel_refresh_batch_spv::RefreshItem;
            let total_slots: usize = by.iter().map(|(s, _, _)| s.len()).sum();
            if total_slots == 0 {
                return;
            }
            // Deduplicate by slot index, keeping the last (later build wins).
            let mut by_slot: HashMap<u32, RefreshItem> = HashMap::with_capacity(total_slots);
            let mut desc_cache: HashMap<vk::DeviceAddress, (u64, u64)> =
                HashMap::with_capacity(by.len());
            let mut refresh_count = 0u64;
            let mut ok = true;
            for (slots, va, address) in &by {
                if slots.is_empty() {
                    continue;
                }
                let tag = accel_tag(*va);
                if tag == 0 {
                    ok = false;
                    break;
                }
                let (lo, hi) = if let Some(&pair) = desc_cache.get(address) {
                    pair
                } else {
                    match self.b.heap.accel_descriptor_words(&self.b.dev, *address) {
                        Ok(pair) => {
                            desc_cache.insert(*address, pair);
                            pair
                        }
                        Err(e) => {
                            rt10(R_REFRESH_ERR, 1);
                            static SAID: std::sync::Once = std::sync::Once::new();
                            SAID.call_once(|| {
                                tracing::warn!(error = %e, "vk RT: no TLAS slot refresh");
                            });
                            ok = false;
                            break;
                        }
                    }
                };
                for &slot in slots {
                    by_slot.insert(
                        slot,
                        RefreshItem {
                            lo,
                            hi,
                            slot,
                            id: tag,
                            _pad: [0; 2],
                        },
                    );
                }
                refresh_count += 1;
            }
            if ok && !by_slot.is_empty() {
                let count = by_slot.len();
                let bytes = (count * std::mem::size_of::<RefreshItem>()) as u64;
                if let Ok((items_va, items_at)) = scratch.stage(&self.b.dev, bytes, 16) {
                    // SAFETY: `items_at` points to `bytes` of host-visible
                    // coherent scratch memory aligned to 16 bytes.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(items_at.cast::<RefreshItem>(), count)
                    };
                    for (out, item) in dst.iter_mut().zip(by_slot.into_values()) {
                        *out = item;
                    }
                    match self.b.heap.record_refresh_accel_batch(
                        &self.b.dev,
                        cb,
                        count as u32,
                        items_va,
                    ) {
                        Ok(true) => {
                            rt10(R_REFRESH, refresh_count);
                            rt10(R_REFRESH_SLOTS, count as u64);
                            refresh_barrier(self.b, cb);
                            card_stamp(&self.b.dev, cb, "slots", [built.len() as u32, 0, 0, 0]);
                            return;
                        }
                        Ok(false) => return,
                        Err(e) => {
                            rt10(R_REFRESH_ERR, 1);
                            static SAID: std::sync::Once = std::sync::Once::new();
                            SAID.call_once(|| {
                                tracing::warn!(error = %e, "vk RT: batched TLAS slot refresh failed, falling back");
                            });
                        }
                    }
                }
            }
        }
        // Legacy fallback (`VICTORY_VK_RT_SLOT_BATCH=0` or batch failure):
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
/// shader stages that read the descriptor buffer wait for them.
/// With `VICTORY_VK_RT_BARRIER_NARROW=0`, uses `ALL_COMMANDS`.
fn refresh_barrier(b: &Backend, cb: vk::CommandBuffer) {
    let dst_stage = if rt::barrier_narrow() {
        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS
    } else {
        vk::PipelineStageFlags2::ALL_COMMANDS
    };
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(dst_stage)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The slots of each address and the address of each slot stay exact
    /// inverses through random writes, removals, copies and evictions, and
    /// say what a plain map of slot to address says.
    #[test]
    fn the_slots_of_a_tlas_are_the_inverse_of_what_the_slots_name() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let mut t = SlotTrack::default();
        let mut model: HashMap<u32, u64> = HashMap::new();
        // Few slots and few addresses, so each is used again and again.
        let va = |n: u64| n * 0x100;
        for step in 0..20_000 {
            match rnd(10) {
                0..=5 => {
                    // Address 0 is a slot that names no structure.
                    let (slot, va) = (rnd(24) as u32, va(rnd(9)));
                    t.set(slot, va);
                    if va == 0 {
                        model.remove(&slot);
                    } else {
                        model.insert(slot, va);
                    }
                }
                6 => {
                    let slot = rnd(24) as u32;
                    t.remove_slot(slot);
                    model.remove(&slot);
                }
                7 | 8 => {
                    let (to, from, count) = (rnd(16) as u32, rnd(16) as u32, rnd(9) as u32);
                    t.copy_range(to, from, count);
                    let before = model.clone();
                    for i in 0..count {
                        match before.get(&(from + i)) {
                            Some(&v) => model.insert(to + i, v),
                            None => model.remove(&(to + i)),
                        };
                    }
                }
                _ => {
                    // The end is not part of the range.
                    let start = va(rnd(9)) + rnd(2);
                    let end = start + rnd(0x300);
                    t.evict_range(start, end);
                    model.retain(|_, v| !(start..end).contains(v));
                }
            }
            assert_eq!(t.by_slot, model, "step {step}");
            let mut inverse: HashMap<u64, Vec<u32>> = HashMap::new();
            for (&slot, &va) in &model {
                inverse.entry(va).or_default().push(slot);
            }
            // Equal as sets, so no slot twice and no empty list either.
            let sorted = |m: &HashMap<u64, Vec<u32>>| -> BTreeMap<u64, Vec<u32>> {
                m.iter()
                    .map(|(&va, s)| {
                        let mut s = s.clone();
                        s.sort_unstable();
                        (va, s)
                    })
                    .collect()
            };
            assert_eq!(sorted(&t.by_va), sorted(&inverse), "step {step}");
        }
    }
}
