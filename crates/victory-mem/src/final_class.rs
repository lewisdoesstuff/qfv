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

/// `VICTORY_VK_FINAL_CHUNKS`: on by default (Stage 0 cleanup, runs
/// 2072..2089); `=0` (or empty) off.
pub fn final_chunks_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VK_FINAL_CHUNKS").is_none() || flag("VICTORY_VK_FINAL_CHUNKS"))
}

/// [`final_chunks_on`], or a test build (where the class's guard-table
/// paths run without the switch).
pub(crate) fn final_chunks_on_or_test() -> bool {
    cfg!(test) || final_chunks_on()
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

/// Which writer filled a unit (`VICTORY_VK_FINAL_SOURCES` picks the ones
/// whose units may become final; run 1625 had one violation and no word of
/// its writer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Source {
    /// A kernel write whose caller did not say (`ReadFileEx`,
    /// `ReadFileScatter` before they are kept, tests).
    #[default]
    Other = 0,
    /// A synchronous `ReadFile` (the bytes are there when it returns).
    ReadFile = 1,
    /// An overlapped read kept until its `OVERLAPPED` stops saying pending
    /// (`kernel_writes::reap_done`): the end is inferred, not seen; a title
    /// that reuses the `OVERLAPPED` makes it end early.
    ReadAsync = 2,
    /// `fread`, copied in from beside.
    Fread = 3,
    /// A DirectStorage request into plain (not physical) memory.
    DirectStorage = 4,
    /// The title's streaming pager placed a resource whose physical chunks
    /// hold the unit (`finals.rs`, [`crate::finals::Class::Streamed`]).
    Streamed = 5,
    /// The title closed a write lock on (or created with initial data) a
    /// buffer of its write-combined heap holding the unit (`finals.rs`,
    /// [`crate::finals::Class::WcHeap`]).
    WcHeap = 6,
}

impl Source {
    pub const ALL: [Source; 5] = [
        Source::Other,
        Source::ReadFile,
        Source::ReadAsync,
        Source::Fread,
        Source::DirectStorage,
    ];

    /// Every source, the title-hook classes' too (counters).
    pub const EVERY: [Source; 7] = [
        Source::Other,
        Source::ReadFile,
        Source::ReadAsync,
        Source::Fread,
        Source::DirectStorage,
        Source::Streamed,
        Source::WcHeap,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Source::Other => "other",
            Source::ReadFile => "readfile",
            Source::ReadAsync => "async",
            Source::Fread => "fread",
            Source::DirectStorage => "dstorage",
            Source::Streamed => "streamed",
            Source::WcHeap => "wcheap",
        }
    }

    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The sources `VICTORY_VK_FINAL_SOURCES` names (comma list of
/// `other,readfile,async,fread,dstorage`, or `all`) as a bit set. The
/// default is every source but `async`, whose end is only inferred.
pub fn parse_sources(v: Option<&str>) -> u8 {
    let default = Source::ALL
        .iter()
        .filter(|s| **s != Source::ReadAsync)
        .fold(0, |a, s| a | s.bit());
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty()) else {
        return default;
    };
    let mut bits = 0;
    for w in v.split(',').map(str::trim) {
        if w.eq_ignore_ascii_case("all") {
            bits |= Source::ALL.iter().fold(0, |a, s| a | s.bit());
        } else if let Some(s) = Source::ALL
            .iter()
            .find(|s| s.name().eq_ignore_ascii_case(w))
        {
            bits |= s.bit();
        }
    }
    bits
}

/// Whether units written by `s` may become final.
pub fn source_eligible(s: Source) -> bool {
    static BITS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let bits = *BITS
        .get_or_init(|| parse_sources(std::env::var("VICTORY_VK_FINAL_SOURCES").ok().as_deref()));
    bits & s.bit() != 0
}

thread_local! {
    static SOURCE: std::cell::Cell<Source> = const { std::cell::Cell::new(Source::Other) };
}

/// Runs `f` (which announces a kernel write) with this thread's write source
/// set to `s`; `Engine::kernel_will_write` takes it.
pub fn with_source<R>(s: Source, f: impl FnOnce() -> R) -> R {
    let was = SOURCE.with(|c| c.replace(s));
    let r = f();
    SOURCE.with(|c| c.set(was));
    r
}

/// This thread's write source now ([`with_source`]).
pub fn current_source() -> Source {
    SOURCE.with(std::cell::Cell::get)
}

/// Where a final unit's bytes came from: the write that made it pending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    pub source: Source,
    /// The kernel write's range.
    pub va: u64,
    pub len: u64,
    /// The verifier's round when the write ended.
    pub round: u64,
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
/// `hooked`: of those, the units a title hook made final or pending
/// (`finals.rs`: the title said so, no fault heuristic).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FinalUnits {
    pub pending: u16,
    pub fin: u16,
    pub hooked: u16,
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

    /// A title hook says `units` are final now (their card bytes are
    /// current: nothing waits to be pushed for them).
    pub fn mark_hooked_now(&mut self, units: u16) {
        self.fin |= units;
        self.pending &= !units;
        self.hooked |= units;
    }

    /// A title hook says `units` are final once their pending bytes are
    /// pushed (they are open: written since their last push).
    pub fn mark_hooked_pending(&mut self, units: u16) {
        let new = units & !self.fin;
        self.pending |= new;
        self.hooked |= units;
    }

    /// The generation of `units` ended (claimed, refetched, re-uploaded):
    /// neither pending nor final. Returns the units that were final.
    pub fn reset(&mut self, units: u16) -> u16 {
        let was = self.fin & units;
        self.fin &= !units;
        self.pending &= !units;
        self.hooked &= !units;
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
    /// The write that made it final (`None`: not known, the verifier was
    /// off then).
    pub origin: Option<Origin>,
    /// Verifier rounds since it became final.
    pub age: u64,
    /// Units of the same page that faulted in the hot window (a title store
    /// beside it), and units of the page final now.
    pub page_faults: u16,
    pub page_final: u16,
    /// Units of the page armed (write-guarded) when the change was found:
    /// an armed final unit that changed was written by something no guard
    /// sees (not a title store).
    pub page_armed: u16,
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
    /// Units that differ for the first time (reported if they still do at
    /// the next comparison).
    pub suspects: u64,
}

/// The verifier's record: each final unit's hash when it became final.
#[derive(Default)]
pub struct FinalCheck {
    hashes: HashMap<(PhysPage, u8), u64>,
    /// The write behind each unit: pending (`note`), then final (`record`).
    pending: HashMap<(PhysPage, u8), Origin>,
    origins: HashMap<(PhysPage, u8), (Origin, u64)>,
    /// Units that differed at the last comparison: a violation only if they
    /// still do at the next (a known write racing the hash ends the unit's
    /// generation meanwhile, and it is forgotten instead).
    suspects: std::collections::HashSet<(PhysPage, u8)>,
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
        let origin = self.pending.remove(&(page, unit)).unwrap_or_default();
        self.origins.insert((page, unit), (origin, self.rounds));
    }

    /// A write from `origin` made `mask` of `page` final-pending.
    pub fn note(&mut self, page: PhysPage, mask: u16, origin: Origin) {
        let origin = Origin {
            round: self.rounds,
            ..origin
        };
        for u in 0..16u8 {
            if mask & (1 << u) != 0 {
                self.pending.insert((page, u), origin);
            }
        }
    }

    /// The write behind a unit the verifier just reported, and the rounds
    /// since it became final (taken: the unit is final no more).
    pub fn take_origin(&mut self, page: PhysPage, unit: u8) -> Option<(Origin, u64)> {
        let rounds = self.rounds;
        self.origins
            .remove(&(page, unit))
            .map(|(o, at)| (o, rounds.saturating_sub(at)))
    }

    /// Forgets units whose generation ended (no longer final).
    pub fn forget(&mut self, page: PhysPage, units: u16) {
        for u in 0..16u8 {
            if units & (1 << u) != 0 {
                self.hashes.remove(&(page, u));
                self.origins.remove(&(page, u));
                self.suspects.remove(&(page, u));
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
    /// A unit changed at two comparisons in a row is a violation and is
    /// forgotten (the caller puts it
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
                    self.origins.remove(&key);
                    self.suspects.remove(&key);
                    v.gone += 1;
                }
                Some(h) => {
                    v.compared += 1;
                    if h == was {
                        self.suspects.remove(&key);
                    } else if self.suspects.remove(&key) {
                        self.hashes.remove(&key);
                        v.violations.push(key);
                    } else {
                        self.suspects.insert(key);
                        v.suspects += 1;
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
                fin: 0,
                hooked: 0,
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
                fin: 0b0010,
                hooked: 0,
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
                fin: 0b0100,
                hooked: 0,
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
        assert_eq!((v.compared, v.suspects), (2, 1));
        assert!(v.violations.is_empty(), "a first difference is a suspect");
        let v = c.compare(&[((pg(1), 3), Some(0xaaaa)), ((pg(1), 4), Some(0x1234))]);
        assert_eq!(v.compared, 2);
        assert_eq!(v.violations, vec![(pg(1), 4)]);
        assert_eq!(v.gone, 0, "pg(2) was forgotten at the first");
        assert_eq!(c.units(), vec![(pg(1), 3)]);
        // Forgotten on reset.
        c.forget(pg(1), 1 << 3);
        assert!(c.is_empty());
        assert_eq!((c.total_compared, c.total_violations), (4, 1));
        let mut d = FinalCheck::default();
        assert!(!d.due(2));
        assert!(d.due(2));
        assert!(d.due(1));
    }

    #[test]
    fn sources_default_to_all_but_async() {
        let all = parse_sources(Some("all"));
        let def = parse_sources(None);
        assert_eq!(all, 0b1_1111);
        assert_eq!(def, all & !Source::ReadAsync.bit());
        assert_eq!(parse_sources(Some("")), def);
        assert_eq!(
            parse_sources(Some("dstorage, ReadFile,bogus")),
            Source::DirectStorage.bit() | Source::ReadFile.bit()
        );
        assert_eq!(current_source(), Source::Other);
        let inner = with_source(Source::Fread, || {
            with_source(Source::DirectStorage, current_source)
        });
        assert_eq!(inner, Source::DirectStorage);
        assert_eq!(current_source(), Source::Other, "restored");
    }

    #[test]
    fn verifier_keeps_each_units_origin() {
        let mut c = FinalCheck::default();
        let o = Origin {
            source: Source::DirectStorage,
            va: 0x8_6cfe_0000,
            len: 0x8000,
            round: 99,
        };
        c.note(pg(1), 0b110, o);
        assert!(c.due(1));
        c.record(pg(1), 1, 0x11);
        c.record(pg(1), 3, 0x33);
        assert!(c.due(1));
        let v = c.compare(&[((pg(1), 1), Some(0x12)), ((pg(1), 3), Some(0x33))]);
        assert_eq!(v.suspects, 1);
        let v = c.compare(&[((pg(1), 1), Some(0x12)), ((pg(1), 3), Some(0x33))]);
        assert_eq!(v.violations, vec![(pg(1), 1)]);
        let (got, age) = c.take_origin(pg(1), 1).unwrap();
        assert_eq!(
            (got.source, got.va, got.len, got.round, age),
            (o.source, o.va, o.len, 0, 1)
        );
        assert_eq!(c.take_origin(pg(1), 1), None, "taken once");
        assert_eq!(
            c.take_origin(pg(1), 3).unwrap().0.source,
            Source::Other,
            "no note: unknown"
        );
        // Pending origins of unit 2 wait for its record.
        c.record(pg(1), 2, 0x22);
        assert_eq!(c.take_origin(pg(1), 2).unwrap().0.va, o.va);
    }
}
