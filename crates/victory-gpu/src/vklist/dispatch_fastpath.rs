//! Zero-rewarm compute `dispatch_fastpath` (Wave I-A, I1a).
//!
//! Mirrors [`draw_fastpath`]: when a direct `Side::dispatch` completes cleanly
//! (known `DispatchFacts` + `StagePlan`, no depth-twin/alias/mist work, no
//! slow diagnostic flags, `rec.compute_fast_state_ok()`), `Side` arms
//! [`DispatchFastPath`]. Consecutive direct dispatches whose only intervening
//! mutations are `SetComputeRoot32BitConstant(s)` on mapped constant slots (or
//! writes to unread slots) skip `flush_rt`, `twin_uses_into`, `twins_settle`,
//! `BindMemo`, `Args::bind_plan`, `claim_known_uavs`, `end_pass`, and
//! `call_state(CMP)`, emitting only dirty `vkCmdPushConstants` +
//! `vkCmdDispatch`.
//!
//! Switch: `VICTORY_DISPATCH_FASTPATH`:
//! - unset / `1` / `on` (default): enabled.
//! - `0` / `off`: disabled.
//! - `verify`: shadow parity mode — runs the slow path and checks pipeline,
//!   layout, push owner, arg words, and push bytes match byte-for-byte.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_decode::root::Root;

use super::draw_fastpath::{ConstMap, MAX_CONST_EDITS, MAX_CONST_MAPS};
use super::stage_plan::{FastRun, StagePlan};
use super::*;

const MAX_MISMATCH_LOGS: u64 = 16;

/// One compute word push edit: `(user_word_idx, push_off, value)`.
pub(super) type WordEdit = (u8, u16, u32);
pub(super) type VerifyEdits = ([WordEdit; MAX_CONST_EDITS], usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

impl Mode {
    pub(crate) fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("0") || s.eq_ignore_ascii_case("off") => Self::Off,
            Some(s) if s.eq_ignore_ascii_case("verify") => Self::Verify,
            _ => Self::On,
        }
    }
}

#[inline]
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| Mode::parse(std::env::var("VICTORY_DISPATCH_FASTPATH").ok().as_deref()))
}

static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static SLOW_RUNS: AtomicU64 = AtomicU64::new(0);
static VERIFIED: AtomicU64 = AtomicU64::new(0);
static MISMATCHED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn bump_fast() {
    FAST_HITS.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn bump_slow() {
    SLOW_RUNS.fetch_add(1, Relaxed);
}

fn mismatch_warn(what: &str) {
    let n = MISMATCHED.fetch_add(1, Relaxed);
    if n < MAX_MISMATCH_LOGS {
        tracing::warn!(
            mismatch = n + 1,
            frame = crate::frame::current(),
            detail = what,
            "vk: dispatch_fastpath verify mismatch"
        );
    }
}

/// Snapshot of `(fast, slow, verified, mismatched)` counters.
#[allow(dead_code)]
pub(crate) fn summary_counts() -> (u64, u64, u64, u64) {
    (
        FAST_HITS.load(Relaxed),
        SLOW_RUNS.load(Relaxed),
        VERIFIED.load(Relaxed),
        MISMATCHED.load(Relaxed),
    )
}

#[derive(Clone, Debug)]
pub(super) struct DispatchFastPath {
    pub(super) clean: bool,
    pub(super) pipe: vk::Pipeline,
    pub(super) layout: vk::PipelineLayout,
    pub(super) push_bytes: u16,
    pub(super) roots_mask: u64,
    pub(super) other_roots_mask: u64,
    pub(super) const_count: u8,
    pub(super) const_maps: [ConstMap; MAX_CONST_MAPS],
    pub(super) consts_dirty_mask: u16,
}

impl DispatchFastPath {
    pub(super) const fn new() -> Self {
        Self {
            clean: false,
            pipe: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            push_bytes: 0,
            roots_mask: 0,
            other_roots_mask: 0,
            const_count: 0,
            const_maps: [ConstMap::EMPTY; MAX_CONST_MAPS],
            consts_dirty_mask: 0,
        }
    }

    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.clean = false;
        self.consts_dirty_mask = 0;
    }

    #[inline]
    pub(super) fn on_cmp_constants(
        &mut self,
        roots: &[Root],
        slot: u32,
        offset: u32,
        values_len: usize,
    ) {
        if !self.clean {
            return;
        }
        if slot < 64 && (self.roots_mask & (1u64 << slot)) == 0 {
            return;
        }
        let end = (offset as usize).saturating_add(values_len);
        let fits_existing = matches!(
            roots.get(slot as usize),
            Some(Root::Constants(c)) if c.len() >= end
        );
        if !fits_existing || slot >= 64 || (self.other_roots_mask & (1u64 << slot)) != 0 {
            self.invalidate();
            return;
        }
        let slot_u8 = slot as u8;
        let off_u32 = offset;
        let end_u32 = end as u32;
        let mut matched = false;
        for i in 0..usize::from(self.const_count) {
            let m = &self.const_maps[i];
            if m.slot == slot_u8 {
                let m_lo = u32::from(m.dword);
                let m_hi = m_lo + u32::from(m.len);
                if off_u32 < m_hi && end_u32 > m_lo {
                    self.consts_dirty_mask |= 1u16 << i;
                }
                matched = true;
            }
        }
        if !matched {
            self.invalidate();
        }
    }

    fn collect_edits(&self, roots: &[Root]) -> Option<([WordEdit; MAX_CONST_EDITS], usize)> {
        let mut edits = [(0u8, 0u16, 0u32); MAX_CONST_EDITS];
        let mut n = 0usize;
        let mut dirty = self.consts_dirty_mask;
        while dirty != 0 {
            let i = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let m = &self.const_maps[i];
            let Some(Root::Constants(c)) = roots.get(usize::from(m.slot)) else {
                return None;
            };
            let start = usize::from(m.dword);
            let len = usize::from(m.len);
            if start + len > c.len() || n + len > MAX_CONST_EDITS {
                return None;
            }
            for k in 0..len {
                edits[n] = (
                    m.user_word.wrapping_add(k as u8),
                    m.push_off.wrapping_add((k * 4) as u16),
                    c[start + k],
                );
                n += 1;
            }
        }
        Some((edits, n))
    }

    /// Arms the fast path from a completed clean compute dispatch.
    pub(super) fn arm(&mut self, rec: &Recorder, plan: &StagePlan) -> bool {
        if !rec.compute_fast_state_ok() {
            self.invalidate();
            return false;
        }
        let Some((pipe, layout, push_bytes)) = rec.cmp_push_layout_info() else {
            self.invalidate();
            return false;
        };
        let mut const_maps = [ConstMap::EMPTY; MAX_CONST_MAPS];
        let mut const_count = 0usize;
        let mut other_roots_mask = 0u64;
        let ok = plan.for_each_fast_run(|run| match run {
            FastRun::Const(slot, dword, at, len) => {
                if const_count >= MAX_CONST_MAPS || usize::from(slot) >= 64 {
                    if usize::from(slot) < 64 {
                        other_roots_mask |= 1u64 << slot;
                    }
                    return;
                }
                let Some(push_off) = rec.cmp_push_word_offset(usize::from(at)) else {
                    if usize::from(slot) < 64 {
                        other_roots_mask |= 1u64 << slot;
                    }
                    return;
                };
                // Verify contiguous push layout for the run.
                let end_ok = len <= 1
                    || rec.cmp_push_word_offset(usize::from(at) + usize::from(len) - 1)
                        == Some(push_off + (u16::from(len) - 1) * 4);
                if !end_ok {
                    if usize::from(slot) < 64 {
                        other_roots_mask |= 1u64 << slot;
                    }
                    return;
                }
                const_maps[const_count] = ConstMap {
                    slot,
                    dword,
                    len,
                    stage: 0,
                    user_word: at,
                    push_off,
                };
                const_count += 1;
            }
            FastRun::Table(slot, _)
            | FastRun::Bias(slot, _)
            | FastRun::View(slot, _, _, _)
            | FastRun::Other(slot) => {
                if usize::from(slot) < 64 {
                    other_roots_mask |= 1u64 << slot;
                }
            }
        });
        if !ok {
            self.invalidate();
            return false;
        }
        self.clean = true;
        self.pipe = pipe;
        self.layout = layout;
        self.push_bytes = push_bytes;
        self.roots_mask = plan.roots;
        self.other_roots_mask = other_roots_mask;
        self.const_count = const_count as u8;
        self.const_maps = const_maps;
        self.consts_dirty_mask = 0;
        true
    }
}

impl Side {
    #[inline]
    pub(super) fn try_dispatch_fastpath(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
    ) -> (bool, Option<VerifyEdits>) {
        let m = mode();
        if m == Mode::Off || !self.dispatch_fp.clean || self.tagged || self.failed.is_some() {
            bump_slow();
            return (false, None);
        }
        let Phase::Open(rec) = &mut self.phase else {
            bump_slow();
            return (false, None);
        };
        if !rec.compute_fast_state_ok() {
            self.dispatch_fp.invalidate();
            bump_slow();
            return (false, None);
        }
        let Some((edits, n)) = self.dispatch_fp.collect_edits(&self.roots[1]) else {
            self.dispatch_fp.invalidate();
            bump_slow();
            return (false, None);
        };
        if m == Mode::Verify {
            self.dispatch_fp.consts_dirty_mask = 0;
            return (false, Some((edits, n)));
        }
        if n > 0 {
            rec.cmp_push_consts_fast(&edits[..n]);
        }
        if !rec.dispatch_fast(x, y, z) {
            self.dispatch_fp.invalidate();
            bump_slow();
            return (false, None);
        }
        self.dispatch_fp.consts_dirty_mask = 0;
        bump_fast();
        (true, None)
    }

    pub(super) fn verify_dispatch_fastpath(&self, edits: VerifyEdits) {
        let (words, n) = edits;
        let Phase::Open(rec) = &self.phase else {
            return;
        };
        match rec.verify_compute_fast_state(
            self.dispatch_fp.pipe,
            self.dispatch_fp.layout,
            &words[..n],
        ) {
            Ok(()) => {
                VERIFIED.fetch_add(1, Relaxed);
            }
            Err(why) => mismatch_warn(&why),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parses_defaults_and_flags() {
        assert_eq!(Mode::parse(None), Mode::On);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("on")), Mode::On);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("off")), Mode::Off);
        assert_eq!(Mode::parse(Some("OFF")), Mode::Off);
        assert_eq!(Mode::parse(Some("verify")), Mode::Verify);
        assert_eq!(Mode::parse(Some("VERIFY")), Mode::Verify);
    }

    #[test]
    fn on_cmp_constants_marks_dirty_and_invalidates_other() {
        let mut fp = DispatchFastPath::new();
        fp.clean = true;
        fp.roots_mask = (1u64 << 2) | (1u64 << 5);
        fp.other_roots_mask = 1u64 << 5;
        fp.const_count = 1;
        fp.const_maps[0] = ConstMap {
            slot: 2,
            dword: 0,
            len: 4,
            stage: 0,
            user_word: 0,
            push_off: 16,
        };
        let roots = vec![
            Root::None,
            Root::None,
            Root::Constants(vec![10, 20, 30, 40]),
            Root::None,
            Root::None,
            Root::Constants(vec![1]),
        ];

        // Unread slot 3 is ignored.
        fp.on_cmp_constants(&roots, 3, 0, 1);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);

        // Mapped slot 2 marks bit 0 dirty.
        fp.on_cmp_constants(&roots, 2, 1, 2);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 1);

        // Collecting edits returns the 4 words in slot 2.
        let (edits, n) = fp.collect_edits(&roots).expect("edits");
        assert_eq!(n, 4);
        assert_eq!(edits[0], (0, 16, 10));
        assert_eq!(edits[3], (3, 28, 40));

        // Slot 5 is in other_roots_mask -> invalidates.
        fp.on_cmp_constants(&roots, 5, 0, 1);
        assert!(!fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);
    }

    #[test]
    fn on_cmp_constants_invalidates_on_length_growth() {
        let mut fp = DispatchFastPath::new();
        fp.clean = true;
        fp.roots_mask = 1u64 << 1;
        fp.const_count = 1;
        fp.const_maps[0] = ConstMap {
            slot: 1,
            dword: 0,
            len: 2,
            stage: 0,
            user_word: 0,
            push_off: 0,
        };
        let roots = vec![Root::None, Root::Constants(vec![1, 2])];
        fp.on_cmp_constants(&roots, 1, 1, 2);
        assert!(!fp.clean);
    }
}
