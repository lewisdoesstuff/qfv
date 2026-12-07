//! The *final* (write-once) class of guarded units
//! (`VICTORY_VK_FINAL_CHUNKS=1`, off by default) and its verifier
//! (`VICTORY_VK_FINAL_CHECK=1`).
//!
//! **Why.** Streamed data (DirectStorage and `ReadFile` into the title's
//! physical chunks) is written once by the kernel and then only read. Today
//! a backed class B unit that streaming fills goes: fault (or kernel open)
//! → push → re-arm (`VirtualProtect`) → the next streamed part of the same
//! unit faults again → push → hash → re-arm, every time, and the guard is
//! kept armed for the rest of the chunk's life. Canal-fast pays ~1.8 ms/f
//! for the re-arms and ~2.5 ms/f for the hashes (run 1597).
//!
//! **What final means.** When a kernel write over whole units ends
//! (`Engine::kernel_wrote`), those units become *final-pending*. At the
//! submission that pushes them their bytes are on the card; from then on
//! they are *final*: never re-armed, never hot, never hashed again. They
//! stay open (no `VirtualProtect`, no faults) until their generation ends:
//! - the card claims the page (it may write it: relock),
//! - the page is fetched back, backed again, unbacked or forgotten (freed
//!   or remapped),
//! - another kernel write opens the unit (a new upload; it becomes final
//!   again when that write ends and is pushed).
//!
//! The bet is that nobody stores into a final unit. A store there is not
//! seen (the guard is off). [`FinalCheck`] tests the bet: each final unit's
//! hash at finalisation is kept and compared with its bytes at later
//! submissions; a difference is a *violation*, logged with the unit, and
//! the unit is returned to the ordinary guarded path (re-armed and pushed).
//!
//! Units in a CPU watch or texture-source guard (`watched`) are never made
//! final: those guards need their re-arms to see the title's writes.

use std::collections::HashMap;

use crate::{PhysPage, PhysRange};

/// `VICTORY_VK_FINAL_CHUNKS=1`.
pub fn final_chunks_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VK_FINAL_CHUNKS"))
}

/// `VICTORY_VK_FINAL_CHECK=1` (only meaningful with the class on).
pub fn final_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("VICTORY_VK_FINAL_CHECK"))
}

/// `VICTORY_VK_FINAL_CHECK_EVERY=<n>` (default 1): the verifier compares
/// every final unit at one submission in `n`.
pub fn final_check_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VK_FINAL_CHECK_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1)
    })
}

fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        !v.is_empty() && v != "0"
    })
}

/// The 4 KiB units a run covers **whole** (a partly covered unit may hold
/// bytes the kernel write did not bring).
pub fn whole_unit_mask(offset: u32, len: u32) -> u16 {
    let unit = crate::guard::UNIT;
    let units = crate::guard::UNITS;
    let end = offset.saturating_add(len).min(units * unit);
    let first = offset.div_ceil(unit);
    let last = end / unit; // exclusive
    if last <= first {
        return 0;
    }
    (((1u32 << (last - first)) - 1) << first) as u16
}

/// One page's final state: units waiting for their push, and units final.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FinalUnits {
    pub pending: u16,
    pub fin: u16,
}

impl FinalUnits {
    /// A kernel write over `units` ended: they become final at their push.
    pub fn mark_pending(&mut self, units: u16) {
        self.pending |= units & !self.fin;
    }

    /// `pushed` units were pushed at a submission: the pending ones among
    /// them are final now. Returns them.
    pub fn on_push(&mut self, pushed: u16) -> u16 {
        let now = self.pending & pushed;
        self.pending &= !now;
        self.fin |= now;
        now
    }

    /// The generation of `units` ended (claimed, refetched, re-uploaded):
    /// neither pending nor final. Returns the units that were final.
    pub fn reset(&mut self, units: u16) -> u16 {
        let was = self.fin & units;
        self.fin &= !units;
        self.pending &= !units;
        was
    }

    pub fn is_empty(&self) -> bool {
        self.pending == 0 && self.fin == 0
    }
}

/// A final unit that changed after it became final (the verifier's report).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Violation {
    pub page: PhysPage,
    pub unit: u8,
    /// The unit's first title address (its page's first alias), if mapped.
    pub va: Option<u64>,
    pub len: u32,
}

/// What the verifier found at one comparison.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalVerdict {
    /// Units compared.
    pub compared: u64,
    /// Units whose bytes changed since they became final: `(page, unit)`.
    pub violations: Vec<(PhysPage, u8)>,
    /// Units whose page has no bytes now (gone): forgotten.
    pub gone: u64,
}

/// The verifier's record: each final unit's hash when it became final.
#[derive(Default)]
pub struct FinalCheck {
    hashes: HashMap<(PhysPage, u8), u64>,
    /// Comparisons made (for `final_check_every`).
    rounds: u64,
    /// Totals since start.
    pub total_compared: u64,
    pub total_violations: u64,
}

impl FinalCheck {
    /// Units recorded now.
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// Records `unit` of `page` final with `hash` (its bytes' hash).
    pub fn record(&mut self, page: PhysPage, unit: u8, hash: u64) {
        self.hashes.insert((page, unit), hash);
    }

    /// Forgets units whose generation ended (no longer final).
    pub fn forget(&mut self, page: PhysPage, units: u16) {
        for u in 0..16u8 {
            if units & (1 << u) != 0 {
                self.hashes.remove(&(page, u));
            }
        }
    }

    /// Every recorded unit, as runs to hash (`(index, page, offset)`).
    pub fn units(&self) -> Vec<(PhysPage, u8)> {
        let mut v: Vec<(PhysPage, u8)> = self.hashes.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// Whether this submission compares (one in `every`).
    pub fn due(&mut self, every: u64) -> bool {
        self.rounds += 1;
        self.rounds % every.max(1) == 0
    }

    /// Compares the units' current hashes (`None`: the page has no bytes).
    /// A changed unit is a violation and is forgotten (the caller puts it
    /// back on the guarded path); a gone one is forgotten.
    pub fn compare(&mut self, now: &[((PhysPage, u8), Option<u64>)]) -> FinalVerdict {
        let mut v = FinalVerdict::default();
        for &(key, h) in now {
            let Some(&was) = self.hashes.get(&key) else {
                continue;
            };
            match h {
                None => {
                    self.hashes.remove(&key);
                    v.gone += 1;
                }
                Some(h) => {
                    v.compared += 1;
                    if h != was {
                        self.hashes.remove(&key);
                        v.violations.push(key);
                    }
                }
            }
        }
        self.total_compared += v.compared;
        self.total_violations += v.violations.len() as u64;
        v
    }
}

/// The whole units of `runs`, as `(page, mask)` pairs merged by page.
pub fn whole_units(runs: &[PhysRange]) -> Vec<(PhysPage, u16)> {
    let mut v: Vec<(PhysPage, u16)> = runs
        .iter()
        .map(|r| (r.page, whole_unit_mask(r.offset, r.len)))
        .filter(|(_, m)| *m != 0)
        .collect();
    v.sort_unstable_by_key(|(p, _)| *p);
    let mut out: Vec<(PhysPage, u16)> = Vec::with_capacity(v.len());
    for (p, m) in v {
        match out.last_mut() {
            Some(last) if last.0 == p => last.1 |= m,
            _ => out.push((p, m)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SectionId;

    fn pg(n: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page: n,
        }
    }

    #[test]
    fn whole_units_only() {
        assert_eq!(whole_unit_mask(0, 0x1000), 0b1);
        assert_eq!(whole_unit_mask(0, 0xfff), 0);
        assert_eq!(whole_unit_mask(0x800, 0x2000), 0b10, "ragged edges drop");
        assert_eq!(whole_unit_mask(0, 0x1_0000), u16::MAX);
        assert_eq!(
            whole_unit_mask(0xf000, 0x5000),
            1 << 15,
            "clipped at the page"
        );
        assert_eq!(whole_unit_mask(0x3000, 0), 0);
        let runs = [
            PhysRange {
                page: pg(2),
                offset: 0,
                len: 0x2000,
            },
            PhysRange {
                page: pg(1),
                offset: 0x4000,
                len: 0x1000,
            },
            PhysRange {
                page: pg(2),
                offset: 0x8000,
                len: 0x1000,
            },
            PhysRange {
                page: pg(3),
                offset: 0x10,
                len: 0x10,
            },
        ];
        assert_eq!(
            whole_units(&runs),
            vec![(pg(1), 1 << 4), (pg(2), 0b11 | 1 << 8)]
        );
    }

    /// upload → final → (skipped) → reset → upload again.
    #[test]
    fn state_machine() {
        let mut f = FinalUnits::default();
        f.mark_pending(0b0110);
        assert_eq!(
            f,
            FinalUnits {
                pending: 0b0110,
                fin: 0
            }
        );
        // A push of other units changes nothing.
        assert_eq!(f.on_push(0b1000), 0);
        // The push of one: it is final.
        assert_eq!(f.on_push(0b0011), 0b0010);
        assert_eq!(
            f,
            FinalUnits {
                pending: 0b0100,
                fin: 0b0010
            }
        );
        // Marking a final unit again keeps it final, not pending.
        f.mark_pending(0b0010);
        assert_eq!(f.pending, 0b0100);
        assert_eq!(f.on_push(0b0100), 0b0100);
        assert_eq!(f.fin, 0b0110);
        // Relock/re-upload of one unit ends its generation.
        assert_eq!(f.reset(0b0010), 0b0010);
        assert_eq!(
            f,
            FinalUnits {
                pending: 0,
                fin: 0b0100
            }
        );
        // Freed: all of it.
        assert_eq!(f.reset(u16::MAX), 0b0100);
        assert!(f.is_empty());
    }

    #[test]
    fn verifier_reports_changed_units_once() {
        let mut c = FinalCheck::default();
        c.record(pg(1), 3, 0xaaaa);
        c.record(pg(1), 4, 0xbbbb);
        c.record(pg(2), 0, 0xcccc);
        assert_eq!(c.len(), 3);
        let v = c.compare(&[
            ((pg(1), 3), Some(0xaaaa)),
            ((pg(1), 4), Some(0x1234)),
            ((pg(2), 0), None),
        ]);
        assert_eq!(v.compared, 2);
        assert_eq!(v.violations, vec![(pg(1), 4)]);
        assert_eq!(v.gone, 1);
        assert_eq!(c.units(), vec![(pg(1), 3)]);
        // Forgotten on reset.
        c.forget(pg(1), 1 << 3);
        assert!(c.is_empty());
        assert_eq!((c.total_compared, c.total_violations), (2, 1));
        let mut d = FinalCheck::default();
        assert!(!d.due(2));
        assert!(d.due(2));
        assert!(d.due(1));
    }
}
