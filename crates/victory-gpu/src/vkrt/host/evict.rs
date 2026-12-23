//! Idle structures evicted past the cap, which follows the card's pressure.

use super::*;

impl VkRtManager {
    /// High-water cap (in MiB) above which idle BLASes (`>= 600` frames
    /// unused by any TLAS) may be evicted to bound multi-hour VRAM growth.
    /// Default: 1536 MiB (no idle eviction in normal play or benchmarks;
    /// `VICTORY_VK_RT_LRU_EVICT=0` or `VICTORY_VK_RT_LRU_EVICT_MB=0`
    /// disables idle eviction completely).
    fn lru_evict_cap_mb() -> u64 {
        static CAP: OnceLock<u64> = OnceLock::new();
        *CAP.get_or_init(|| {
            if std::env::var("VICTORY_VK_RT_LRU_EVICT")
                .ok()
                .is_some_and(|v| v.trim() == "0")
            {
                return 0;
            }
            std::env::var("VICTORY_VK_RT_LRU_EVICT_MB")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(1536)
        })
    }

    /// 12-17 (`VICTORY_VK_RT_BLAS_PRESSURE_CAP_MB`, default 192; `0`: the
    /// normal cap always): the BLAS LRU cap while the card is at 95 % of
    /// its budget or more ([`victory_vk::mem::vram_pressure`], the last
    /// budget read: no Vulkan query here).
    ///
    /// **Why.** Over a 2.5 h session `blas_n` drifted from 666 (82 MB)
    /// to 18,068 (284 MB) with `lru_evicted=0`: live BLAS storage never
    /// reached the normal cap while the card sat over its budget and
    /// WDDM paged. Only idle BLASes (no TLAS for `BLAS_IDLE_FRAMES`)
    /// go, as under the normal cap; one named again is built again.
    fn pressure_cap_mb() -> u64 {
        static ENV: OnceLock<Option<u64>> = OnceLock::new();
        let env = *ENV.get_or_init(|| {
            std::env::var("VICTORY_VK_RT_BLAS_PRESSURE_CAP_MB")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        });
        let default_mb = if victory_vk::mem::tight_vram() {
            128
        } else {
            192
        };
        env.unwrap_or(default_mb)
    }

    /// The BLAS LRU cap for a sweep: `normal` (0: no idle eviction at
    /// all), lowered to `pressure` (0: not lowered) while `pressed`.
    fn effective_cap_mb(normal: u64, pressure: u64, pressed: bool) -> u64 {
        if normal == 0 || !pressed || pressure == 0 {
            normal
        } else {
            normal.min(pressure)
        }
    }

    /// The cap [`Self::maybe_evict_idle`] uses now.
    pub(super) fn lru_cap_now_mb() -> u64 {
        let pressed = victory_vk::mem::vram_pressure() >= victory_vk::mem::VramPressure::High;
        Self::effective_cap_mb(Self::lru_evict_cap_mb(), Self::pressure_cap_mb(), pressed)
    }

    /// Evicts idle BLASes (unreferenced by any TLAS for `BLAS_IDLE_FRAMES`
    /// frames) only when total live BLAS storage exceeds
    /// [`Self::lru_cap_now_mb`] (the normal cap, or under memory pressure
    /// the pressure cap), starting with the oldest entries until storage
    /// is back under the cap.
    pub(super) fn maybe_evict_idle(&self) {
        const SWEEP_INTERVAL: u64 = 120;
        let blas_idle_frames: u64 = if victory_vk::mem::tight_vram() {
            240
        } else {
            600
        };
        let cap_mb = Self::lru_cap_now_mb();
        if cap_mb == 0 {
            return;
        }
        let cap_bytes = cap_mb << 20;
        let now = crate::frame::current();
        let last_harvest = self.last_harvest_frame.load(Ordering::Relaxed);
        if last_harvest == 0 || now.saturating_sub(last_harvest) > 120 {
            return;
        }
        let last_sweep = self.last_sweep_frame.load(Ordering::Relaxed);
        if now.saturating_sub(last_sweep) < SWEEP_INTERVAL {
            return;
        }
        if self
            .last_sweep_frame
            .compare_exchange(last_sweep, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        // With rebuilds on (`recipes::rebuild_on`), only a BLAS with a
        // recipe goes: it is kept masked and built again when named.
        let rebuild = super::super::recipes::rebuild_on();
        let (mut total_bytes, mut stale): (u64, Vec<(u64, u64, u64)>) = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut total = 0u64;
            let mut stale = Vec::new();
            let mut no_recipe = 0u64;
            for (&va, e) in map.iter() {
                if e.kind != AsKind::Blas {
                    continue;
                }
                let sz = e.accel.size();
                total += sz;
                let used = e.last_used.load(Ordering::Relaxed);
                if now.saturating_sub(used) >= blas_idle_frames {
                    if rebuild && e.recipe_now().is_none() {
                        no_recipe += 1;
                        continue;
                    }
                    stale.push((used, va, sz));
                }
            }
            if no_recipe > 0 {
                super::super::recipes::EVICT_STATS[super::super::recipes::E_NO_RECIPE]
                    .fetch_add(no_recipe, Ordering::Relaxed);
            }
            (total, stale)
        };
        if total_bytes <= cap_bytes || stale.is_empty() {
            return;
        }
        // Evict least-recently-used idle BLASes first until back under cap.
        stale.sort_unstable_by_key(|&(used, _, _)| used);
        let mut to_evict = Vec::new();
        for (_, va, sz) in stale {
            if total_bytes <= cap_bytes {
                break;
            }
            to_evict.push(va);
            total_bytes = total_bytes.saturating_sub(sz);
        }
        if to_evict.is_empty() {
            return;
        }
        let gone: Vec<Entry> = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed_vas = Vec::new();
            let gone: Vec<Entry> = to_evict
                .into_iter()
                .filter_map(|va| {
                    // Re-check under write lock in case a concurrent build
                    // or harvest refreshed this entry.
                    let still_stale = map.get(&va).is_some_and(|e| {
                        e.kind == AsKind::Blas
                            && now.saturating_sub(e.last_used.load(Ordering::Relaxed))
                                >= blas_idle_frames
                            && (!rebuild || e.recipe_now().is_some())
                    });
                    if still_stale {
                        removed_vas.push(va);
                        let e = map.remove(&va)?;
                        // Kept masked in the remap table (the removal
                        // below leaves its key with host address 0) with
                        // what to build it again from.
                        if rebuild && let Some(r) = e.recipe_now() {
                            ev.evict(va, r);
                        }
                        Some(e)
                    } else {
                        None
                    }
                })
                .collect();
            drop(ev);
            if !gone.is_empty() {
                let new_gen = self.blas_gen.fetch_add(1, Ordering::Release) + 1;
                self.remap_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record_blas_removals(new_gen, removed_vas.into_iter());
            }
            gone
        };
        let n = gone.len() as u64;
        for e in gone {
            self.defer_old(Some(e));
        }
        if n > 0 {
            self.lru_evicted.fetch_add(n, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blas_cap_goes_down_under_pressure_and_never_up() {
        let cap = VkRtManager::effective_cap_mb;
        for pressed in [false, true] {
            for pressure in [0, 1, 192, 5000] {
                // 0 switches idle eviction off; pressure does not bring it back.
                assert_eq!(cap(0, pressure, pressed), 0);
            }
            // A pressure cap of 0: the normal cap always.
            assert_eq!(cap(1536, 0, pressed), 1536);
        }
        assert_eq!(cap(1536, 192, false), 1536);
        assert_eq!(cap(1536, 192, true), 192);
        // A normal cap set lower than the pressure cap stays.
        assert_eq!(cap(100, 192, true), 100);
    }
}
