//! The card-memory budget and what to give back under pressure (L6, L31).
//! The backend fills the numbers (victory-vk: `VK_EXT_memory_budget` plus
//! the WDDM figure); this decides. Owner: vk-mem (WP-20 with residency).

/// One snapshot of the budget, bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub device_budget: u64,
    pub device_usage: u64,
    pub host_budget: u64,
    pub host_usage: u64,
}

/// What the backend should give back now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reclaim {
    /// Bytes of class B backing to reclaim (cold pages, `PageTable::cold`).
    pub section_bytes: u64,
    /// Bytes of texture levels to drop (least recently used first).
    pub texture_bytes: u64,
}

impl Budget {
    /// Fraction of the card budget in use.
    pub fn device_fill(&self) -> f64 {
        if self.device_budget == 0 {
            0.0
        } else {
            self.device_usage as f64 / self.device_budget as f64
        }
    }

    /// What to give back to get under `target` (e.g. 0.90) of the budget,
    /// split by how much of each kind is cold.
    pub fn reclaim(
        &self,
        target: f64,
        cold_section_bytes: u64,
        cold_texture_bytes: u64,
    ) -> Reclaim {
        todo!("WP-20")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn under_target_reclaims_nothing_and_over_takes_cold_first() {
        let b = Budget {
            device_budget: 100,
            device_usage: 80,
            ..Default::default()
        };
        assert_eq!(b.reclaim(0.9, 50, 50), Reclaim::default());
        let b = Budget {
            device_budget: 100,
            device_usage: 99,
            ..Default::default()
        };
        let r = b.reclaim(0.9, 5, 50);
        assert_eq!(r.section_bytes + r.texture_bytes, 9);
        assert!(r.section_bytes <= 5);
    }

    #[test]
    #[ignore = "WP-20: not built yet"]
    fn cold_sections_go_before_textures_and_never_more_than_is_cold() {
        let b = Budget {
            device_budget: 1000,
            device_usage: 1000,
            ..Default::default()
        };
        // 100 over 0.9: sections first (they refill from CPU memory, which
        // is cheaper than re-uploading and re-detiling a level).
        assert_eq!(
            b.reclaim(0.9, 300, 300),
            Reclaim {
                section_bytes: 100,
                texture_bytes: 0
            }
        );
        assert_eq!(
            b.reclaim(0.9, 30, 300),
            Reclaim {
                section_bytes: 30,
                texture_bytes: 70
            }
        );
        // Not enough cold memory: give back all of it, no more.
        assert_eq!(
            b.reclaim(0.9, 10, 20),
            Reclaim {
                section_bytes: 10,
                texture_bytes: 20
            }
        );
        // No budget figure: nothing (never act on a zero budget).
        assert_eq!(Budget::default().reclaim(0.9, 10, 10), Reclaim::default());
    }
}
