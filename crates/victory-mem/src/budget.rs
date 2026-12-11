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

/// The two lines of the device-local heap (WP-M17 §2), fractions of the
/// budget: above `high` the backend frees down to `low`; grows are allowed
/// only while usage plus their bytes stays at or under `low`. The gap between
/// the lines is the hysteresis: no grow/shrink ping-pong around one line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Watermarks {
    pub high: f64,
    pub low: f64,
}

impl Watermarks {
    /// 90 % and 84 % (on the 16 GB card's ~15.1 GB budget: ~13.6 and ~12.7 GB),
    /// the production profile of runs 2072..2089 (was 92 and 85).
    pub const DEFAULT: Watermarks = Watermarks {
        high: 0.90,
        low: 0.84,
    };

    /// The lines from `VICTORY_VK_RES_HIGH` and `VICTORY_VK_RES_LOW` (percent
    /// of the budget, e.g. `"92"`). A missing one keeps its default; the pair
    /// must satisfy `0 < low <= high <= 100`, or both are the defaults.
    /// Parses `high`/`low` percent overrides (`(0, 100]`, `low <= high`), falling
    /// back to [`Self::DEFAULT`] for omitted sides; returns `None` if invalid.
    pub fn try_from_percent(high: Option<&str>, low: Option<&str>) -> Option<Watermarks> {
        let one = |s: Option<&str>, default: f64| -> Option<f64> {
            match s {
                None => Some(default),
                Some(s) => {
                    let p: f64 = s.trim().parse().ok()?;
                    (p.is_finite() && p > 0.0 && p <= 100.0).then_some(p / 100.0)
                }
            }
        };
        let high = one(high, Watermarks::DEFAULT.high)?;
        let low = one(low, Watermarks::DEFAULT.low)?;
        (low <= high).then_some(Watermarks { high, low })
    }

    pub fn from_percent(high: Option<&str>, low: Option<&str>) -> Watermarks {
        // A missing value is the default; text that is not a percent in
        // `(0, 100]` poisons the pair.
        Self::try_from_percent(high, low).unwrap_or(Watermarks::DEFAULT)
    }
}

/// What the budget says about the device-local heap now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Headroom {
    /// Bytes to free: above `high`, usage minus `low`; else 0.
    pub pressure: u64,
    /// Bytes a grow may add: `low` minus usage, 0 at or above it.
    /// `u64::MAX` when there is no budget figure (never act on a zero one).
    pub room: u64,
}

impl Budget {
    /// The pressure and the room for grows under `w`, on the device-local
    /// heap: `high` and `low` are fractions of `device_budget`, rounded to
    /// whole bytes. No budget figure (0): no pressure and unlimited room
    /// (never act on a zero budget, as [`Budget::reclaim`]).
    pub fn headroom(&self, w: &Watermarks) -> Headroom {
        if self.device_budget == 0 || w.high.is_nan() || w.low.is_nan() {
            return Headroom {
                pressure: 0,
                room: u64::MAX,
            };
        }
        let line = |f: f64| (f.max(0.0) * self.device_budget as f64).round() as u64;
        let (high, low) = (line(w.high), line(w.low));
        Headroom {
            pressure: if self.device_usage > high {
                self.device_usage - low.min(self.device_usage)
            } else {
                0
            },
            room: low.saturating_sub(self.device_usage),
        }
    }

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
    ///
    /// `over = device_usage - target * device_budget` (the product rounded
    /// to whole bytes); nothing when not over, when the budget is 0 (no
    /// figure: never act on it) or when `target` is NaN. Cold sections are
    /// taken first (they refill from CPU memory, cheaper than re-uploading
    /// and re-detiling a level), then cold textures; neither takes more than
    /// is cold, so under heavy pressure the sum can stay below `over`.
    /// A `target` below 0 counts as 0.
    pub fn reclaim(
        &self,
        target: f64,
        cold_section_bytes: u64,
        cold_texture_bytes: u64,
    ) -> Reclaim {
        if self.device_budget == 0 || target.is_nan() {
            return Reclaim::default();
        }
        // `as u64` saturates, so a huge target just means "never over".
        let allowed = (target.max(0.0) * self.device_budget as f64).round() as u64;
        let over = self.device_usage.saturating_sub(allowed);
        let section_bytes = over.min(cold_section_bytes);
        let texture_bytes = (over - section_bytes).min(cold_texture_bytes);
        Reclaim {
            section_bytes,
            texture_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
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

    fn heap(budget: u64, usage: u64) -> Budget {
        Budget {
            device_budget: budget,
            device_usage: usage,
            ..Default::default()
        }
    }

    #[test]
    fn headroom_has_pressure_above_high_and_room_below_low() {
        let w = Watermarks::DEFAULT;
        // 1000 budget: low line 840, high line 900.
        assert_eq!(
            heap(1000, 800).headroom(&w),
            Headroom {
                pressure: 0,
                room: 40
            }
        );
        // Between the lines: no pressure, no room (a grow waits).
        for usage in [840, 841, 880, 900] {
            assert_eq!(
                heap(1000, usage).headroom(&w),
                Headroom {
                    pressure: 0,
                    room: 0
                },
                "usage {usage}"
            );
        }
        // Above high: free down to the low line.
        assert_eq!(
            heap(1000, 901).headroom(&w),
            Headroom {
                pressure: 61,
                room: 0
            }
        );
        assert_eq!(heap(1000, 1000).headroom(&w).pressure, 160);
        // Over the whole budget is the same, no overflow.
        assert_eq!(heap(1000, 5000).headroom(&w).pressure, 4160);
        // No budget figure: never act on it, grow freely.
        assert_eq!(
            heap(0, 123).headroom(&w),
            Headroom {
                pressure: 0,
                room: u64::MAX
            }
        );
    }

    #[test]
    fn the_lines_follow_the_budget_of_the_card() {
        let w = Watermarks::DEFAULT;
        let gb = 1u64 << 30;
        // The 5070 Ti: a ~15.1 GB budget. Pressure only above ~13.6 GB.
        let b = 15 * gb + gb / 10;
        assert_eq!(heap(b, 13 * gb).headroom(&w).pressure, 0);
        assert!(heap(b, 14 * gb).headroom(&w).pressure > 0);
        let h = heap(b, 14 * gb).headroom(&w);
        // It frees down to the low line, ~12.7 GB: about 1.3 GB.
        assert!(h.pressure > gb && h.pressure < gb * 14 / 10, "{h:?}");
    }

    #[test]
    fn the_lines_come_from_percent_strings_or_fall_back() {
        let d = Watermarks::DEFAULT;
        assert_eq!(Watermarks::from_percent(None, None), d);
        assert_eq!(
            Watermarks::from_percent(Some("95"), Some("80")),
            Watermarks {
                high: 0.95,
                low: 0.80
            }
        );
        // One override keeps the other's default.
        assert_eq!(
            Watermarks::from_percent(Some("97"), None),
            Watermarks {
                high: 0.97,
                low: 0.84
            }
        );
        assert_eq!(
            Watermarks::from_percent(None, Some("70")),
            Watermarks {
                high: 0.90,
                low: 0.70
            }
        );
        // Bad input: both defaults (low above high, zero, over 100, text).
        for (h, l) in [
            (Some("80"), Some("90")),
            (Some("0"), None),
            (Some("120"), None),
            (Some("abc"), None),
            (None, Some("-5")),
            (Some(""), Some("")),
            (Some("NaN"), None),
            (None, Some("95")), // low above the default high
        ] {
            assert_eq!(Watermarks::from_percent(h, l), d, "{h:?} {l:?}");
        }
        // Equal lines are allowed (no hysteresis band).
        assert_eq!(
            Watermarks::from_percent(Some("90"), Some("90")),
            Watermarks {
                high: 0.9,
                low: 0.9
            }
        );
    }

    #[test]
    fn odd_targets_and_extremes_do_not_overflow_or_reclaim_wrongly() {
        let b = Budget {
            device_budget: u64::MAX,
            device_usage: u64::MAX,
            ..Default::default()
        };
        // Never more than is cold, whatever is over.
        assert_eq!(
            b.reclaim(0.0, u64::MAX, u64::MAX),
            Reclaim {
                section_bytes: u64::MAX,
                texture_bytes: 0
            }
        );
        let b = Budget {
            device_budget: 100,
            device_usage: 100,
            ..Default::default()
        };
        assert_eq!(b.reclaim(1.0, 10, 10), Reclaim::default());
        assert_eq!(b.reclaim(2.0, 10, 10), Reclaim::default());
        assert_eq!(b.reclaim(f64::NAN, 10, 10), Reclaim::default());
        // A negative target counts as 0: everything is over, up to the cold.
        assert_eq!(
            b.reclaim(-1.0, 60, 60),
            Reclaim {
                section_bytes: 60,
                texture_bytes: 40
            }
        );
        assert!((b.device_fill() - 1.0).abs() < 1e-12);
    }
}
