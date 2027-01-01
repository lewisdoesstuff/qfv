//! Zero-rewarm, all-GPU `draw_state_clean` draw fast-path.
//!
//! Empirically (`#3255` uProf + `#3261` Kill-Test 1), ~70.6% of consecutive
//! graphics draws reuse the exact same `vk::Pipeline`, descriptor tables,
//! VB/IB, render targets, and dynamic state with no intervening barrier, clear,
//! copy, or compute — only 32-bit root constants (push constants) change, and
//! ~97.8% are single-draw `ExecuteIndirect` or direct `DispatchMesh`.
//!
//! When a normal graphics `Side::draw_timed` completes cleanly (render pass
//! open, all state bound and flushed to `Recorder`, every stage backed by a
//! [`StagePlan`], no held depth clear, no e5/fade/rect/debug hooks, and any
//! `alias_bound` already noted for the current `alias.change_gen()`), `Side`
//! arms [`DrawFastPath`]. Subsequent graphics draws whose only intervening
//! mutations were:
//! - `SetGraphicsRoot32BitConstant(s)` on mapped constant slots,
//! - `SetGraphicsRootDescriptorTable` on mapped non-UAV `From::Table` slots
//!   (when the active pipeline has no table UAVs), or
//! - no-op state calls / writes to unread root slots
//! skip `Side::draw_timed`, `Args::bind_plan`, `held_clear_outlives_draw`,
//! `facts` lookup, `Recorder::call_state`, and `Recorder::flush_graphics`,
//! emitting at most one `vkCmdPushConstants` for the changed words plus the
//! draw call directly.
//!
//! Switch: `VICTORY_DRAW_FASTPATH`:
//! - unset / `1` / `on` (default): fast path enabled.
//! - `0` / `off`: fast path disabled (always run full `Side::draw_timed`).
//! - `verify`: shadow parity mode — whenever `clean` is true, compute what
//!   the fast path would emit, run the full slow path, and verify pipeline,
//!   push owner, push layout, arg words, push bytes, and indirect signature /
//!   buffer caches match byte-for-byte.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_decode::root::Root;
use victory_vk::list::Indirect;
#[cfg(test)]
use victory_vk::shader::layout::Stage;

use super::*;

/// Maximum number of `From::Constants` runs cached for a clean draw state.
pub(super) const MAX_CONST_MAPS: usize = 16;
/// Maximum number of `From::Table` runs cached for a clean draw state.
pub(super) const MAX_TABLE_MAPS: usize = 16;
/// Maximum number of `RootViewKind::Cbv | Srv` entries cached for a clean draw state.
pub(super) const MAX_VIEW_MAPS: usize = 16;
/// Maximum number of `u32` push-constant edits applied in one fast draw.
pub(super) const MAX_CONST_EDITS: usize = 32;
/// Maximum number of root-view edits applied in one fast draw.
pub(super) const MAX_VIEW_EDITS: usize = 16;
/// Maximum mismatch warnings emitted per process in `verify` mode.
const MAX_MISMATCH_LOGS: u64 = 16;

/// One root-view push edit: `(stage, view_idx, push_off, addr, room, room_push_off)`.
pub(super) type ViewEdit = (u8, u8, u16, u64, u64, Option<u16>);
/// One word push edit: `(stage, user_word, push_off, value)`.
pub(super) type WordEdit = (u8, u8, u16, u32);
/// Shadow edits returned in `Mode::Verify`.
pub(super) type VerifyEdits = (
    [ViewEdit; MAX_VIEW_EDITS],
    usize,
    [WordEdit; MAX_CONST_EDITS],
    usize,
);

/// Runtime mode for `VICTORY_DRAW_FASTPATH`.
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
    *MODE.get_or_init(|| Mode::parse(std::env::var("VICTORY_DRAW_FASTPATH").ok().as_deref()))
}

// ---- counters for the 10-second `vk` counter log --------------------------

const FP_FAST: usize = 0;
const FP_SLOW: usize = 1;
const FP_VERIFIED: usize = 2;
const FP_MISMATCHED: usize = 3;
pub(super) const FP_SIG_HIT: usize = 4;
pub(super) const FP_SIG_MISS: usize = 5;
pub(super) const FP_BUF_HIT: usize = 6;
pub(super) const FP_BUF_MISS: usize = 7;
const FP_ARM_OK: usize = 8;
const FP_ARM_NO_PLAN: usize = 9;
const FP_ARM_NO_REC: usize = 10;
const FP_ARM_OTHER: usize = 11;
const FP_INV_PIPE: usize = 12;
const FP_INV_TABLE: usize = 13;
const FP_INV_VIEW: usize = 14;
const FP_INV_VB_IB: usize = 15;
const FP_INV_STATE: usize = 16;
const FP_INV_WORK: usize = 17;
pub(super) const FP_COUNT: usize = 18;

static COUNTS: [AtomicU64; FP_COUNT] = [const { AtomicU64::new(0) }; FP_COUNT];

/// Why `draw_state_clean` was invalidated (diagnostic counters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InvReason {
    Pipe,
    Table,
    View,
    VbIb,
    State,
    Work,
}

impl InvReason {
    #[inline]
    fn idx(self) -> usize {
        match self {
            Self::Pipe => FP_INV_PIPE,
            Self::Table => FP_INV_TABLE,
            Self::View => FP_INV_VIEW,
            Self::VbIb => FP_INV_VB_IB,
            Self::State => FP_INV_STATE,
            Self::Work => FP_INV_WORK,
        }
    }
}

/// Adds a recording's batched non-atomic counters to the global totals once
/// per command-list close.
#[inline]
pub(super) fn flush_pend(pend: &[u64; FP_COUNT]) {
    for (dst, &n) in COUNTS.iter().zip(pend.iter()) {
        if n != 0 {
            dst.fetch_add(n, Relaxed);
        }
    }
}

#[inline]
fn bump(idx: usize) {
    COUNTS[idx].fetch_add(1, Relaxed);
}

fn mismatch_warn(what: &str) {
    let n = COUNTS[FP_MISMATCHED].fetch_add(1, Relaxed);
    if n < MAX_MISMATCH_LOGS {
        tracing::warn!(
            mismatch = n + 1,
            frame = crate::frame::current(),
            detail = what,
            "vk: draw_fastpath verify mismatch"
        );
    }
}

/// Returns the formatted `draw_fastpath` counter line for the 10s log.
#[allow(dead_code)]
pub(crate) fn log_line() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    format!(
        "draw_fastpath_fast={} draw_fastpath_slow={} verified={} mismatched={} sig_hit={} sig_miss={} buf_hit={} buf_miss={} arm_ok={} arm_no_plan={} arm_no_rec={} arm_other={} inv_pipe={} inv_table={} inv_view={} inv_vb_ib={} inv_state={} inv_work={}",
        c(FP_FAST),
        c(FP_SLOW),
        c(FP_VERIFIED),
        c(FP_MISMATCHED),
        c(FP_SIG_HIT),
        c(FP_SIG_MISS),
        c(FP_BUF_HIT),
        c(FP_BUF_MISS),
        c(FP_ARM_OK),
        c(FP_ARM_NO_PLAN),
        c(FP_ARM_NO_REC),
        c(FP_ARM_OTHER),
        c(FP_INV_PIPE),
        c(FP_INV_TABLE),
        c(FP_INV_VIEW),
        c(FP_INV_VB_IB),
        c(FP_INV_STATE),
        c(FP_INV_WORK),
    )
}

/// Snapshot of counters `(fast, slow, verified, mismatched)`.
#[allow(dead_code)]
pub(crate) fn summary_counts() -> (u64, u64, u64, u64) {
    (
        COUNTS[FP_FAST].load(Relaxed),
        COUNTS[FP_SLOW].load(Relaxed),
        COUNTS[FP_VERIFIED].load(Relaxed),
        COUNTS[FP_MISMATCHED].load(Relaxed),
    )
}

// ---- cached state per CommandList (`Side`) --------------------------------

/// Maps one contiguous `From::Constants` run in a stage's [`StagePlan`]
/// directly to its exact byte offset in `Recorder`'s push block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConstMap {
    pub(super) slot: u8,
    pub(super) dword: u16,
    pub(super) len: u8,
    pub(super) stage: u8,
    pub(super) user_word: u8,
    pub(super) push_off: u16,
}

impl ConstMap {
    pub(super) const EMPTY: Self = Self {
        slot: 0,
        dword: 0,
        len: 0,
        stage: 0,
        user_word: 0,
        push_off: 0,
    };
}

/// Maps one `From::Table` run in a stage's [`StagePlan`] directly to its exact
/// byte offset in `Recorder`'s push block (1 `u32` byte offset into its heap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableMap {
    pub(super) slot: u8,
    pub(super) stage: u8,
    pub(super) user_word: u8,
    pub(super) push_off: u16,
}

impl TableMap {
    pub(super) const EMPTY: Self = Self {
        slot: 0,
        stage: 0,
        user_word: 0,
        push_off: 0,
    };
}

/// Maps one `RootViewKind::Cbv | Srv` entry in a stage's [`StagePlan`]
/// directly to its exact BDA `u64` offset in `Recorder`'s push block (plus
/// optional `From::Bias` word and Wave 30 room word offsets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ViewMap {
    pub(super) slot: u8,
    pub(super) stage: u8,
    pub(super) view_idx: u8,
    pub(super) push_off: u16,
    pub(super) kind: RootViewKind,
    pub(super) biased: bool,
    /// Optional `From::Bias` user-data word `(user_word_idx, push_byte_off)`.
    pub(super) bias_word: Option<(u8, u16)>,
    /// Optional Wave 30 room word byte offset inside the push block.
    pub(super) room_push_off: Option<u16>,
}

impl ViewMap {
    pub(super) const EMPTY: Self = Self {
        slot: 0,
        stage: 0,
        view_idx: 0,
        push_off: 0,
        kind: RootViewKind::Cbv,
        biased: false,
        bias_word: None,
        room_push_off: None,
    };
}

/// Per-`Side` cached draw state and 1-slot indirect signature / buffer caches.
#[derive(Clone, Debug)]
pub(super) struct DrawFastPath {
    pub(super) clean: bool,
    pub(super) pipe: vk::Pipeline,
    pub(super) layout: vk::PipelineLayout,
    pub(super) push_bytes: u16,
    pub(super) mesh: bool,
    pub(super) indexed_ready: bool,
    pub(super) yz_fix: bool,
    pub(super) uav_writes: bool,
    pub(super) has_table_uavs: bool,
    /// Union of all active stages' `StagePlan::roots` bitmasks.
    pub(super) roots_mask: u64,
    /// Slots read by `AddressLow`/`High`, root UAVs, set-2 RV views, or
    /// overflowed maps (changing any of these always invalidates).
    pub(super) other_roots_mask: u64,
    pub(super) const_count: u8,
    pub(super) const_maps: [ConstMap; MAX_CONST_MAPS],
    /// Bit `i` is set when `const_maps[i]` was touched by a graphics
    /// `SetGraphicsRoot32BitConstant(s)` call since the last draw.
    pub(super) consts_dirty_mask: u16,
    pub(super) table_count: u8,
    pub(super) table_maps: [TableMap; MAX_TABLE_MAPS],
    /// Bit `i` is set when `table_maps[i]` was touched by a graphics
    /// `SetGraphicsRootDescriptorTable` call since the last draw.
    pub(super) tables_dirty_mask: u16,
    pub(super) view_count: u8,
    pub(super) view_maps: [ViewMap; MAX_VIEW_MAPS],
    /// Bit `i` is set when `view_maps[i]` was touched by a graphics
    /// `SetGraphicsRoot{CBV,SRV}` call since the last draw.
    pub(super) views_dirty_mask: u16,
    /// 1-slot per-list cache for `crate::signature::layout` + `indirect_kind`.
    pub(super) sig_cache: Option<(usize, Indirect, u32)>,
    /// 1-slot per-list cache for `crate::resource::buffer_bytes` and the last
    /// noted 4 KiB page (`u64::MAX` = none noted yet).
    pub(super) arg_buf_cache: Option<(usize, u64, u64, u64)>,
    /// 1-slot per-list cache for `crate::title_buffers::extent(address)`:
    /// `(buffers_gen, start, end)`.
    pub(super) last_extent: Option<(u64, u64, u64)>,
    /// Last single-page 4 KiB CBV page noted via `rec.note_named_as`
    /// (`u64::MAX` = none noted yet).
    pub(super) last_cbv_page: u64,
}

impl Default for DrawFastPath {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawFastPath {
    pub(super) const fn new() -> Self {
        Self {
            clean: false,
            pipe: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            push_bytes: 0,
            mesh: false,
            indexed_ready: false,
            yz_fix: false,
            uav_writes: false,
            has_table_uavs: false,
            roots_mask: 0,
            other_roots_mask: 0,
            const_count: 0,
            const_maps: [ConstMap::EMPTY; MAX_CONST_MAPS],
            consts_dirty_mask: 0,
            table_count: 0,
            table_maps: [TableMap::EMPTY; MAX_TABLE_MAPS],
            tables_dirty_mask: 0,
            view_count: 0,
            view_maps: [ViewMap::EMPTY; MAX_VIEW_MAPS],
            views_dirty_mask: 0,
            sig_cache: None,
            arg_buf_cache: None,
            last_extent: None,
            last_cbv_page: u64::MAX,
        }
    }

    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.clean = false;
        self.consts_dirty_mask = 0;
        self.tables_dirty_mask = 0;
        self.views_dirty_mask = 0;
    }

    #[inline]
    pub(super) fn invalidate_why(&mut self, reason: InvReason, pend: &mut [u64; FP_COUNT]) {
        if self.clean {
            pend[reason.idx()] += 1;
            self.invalidate();
        }
    }

    #[inline]
    pub(super) fn clear_indirect_caches(&mut self) {
        self.sig_cache = None;
        self.arg_buf_cache = None;
        self.last_cbv_page = u64::MAX;
    }

    /// Updates dirty tracking on `SetGraphicsRoot32BitConstant(s)`.
    ///
    /// Keeps `clean == true` iff:
    /// - `slot` is not referenced by any stage's `plan.roots` (even if it was
    ///   `Root::None` before), OR
    /// - `roots[slot]` is already `Root::Constants(c)` with `c.len() >= end`
    ///   and at least one `const_maps` entry covers `slot` (and `slot` is not
    ///   also read by `other_roots_mask`).
    #[inline]
    pub(super) fn on_gfx_constants(
        &mut self,
        roots: &[Root],
        slot: u32,
        offset: u32,
        values_len: usize,
        pend: &mut [u64; FP_COUNT],
    ) {
        if !self.clean {
            return;
        }
        // An unread constant slot can never affect the bound pipeline even if
        // it was `Root::None` before.
        if slot < 64 && (self.roots_mask & (1u64 << slot)) == 0 {
            return;
        }
        let end = (offset as usize).saturating_add(values_len);
        let fits_existing = matches!(
            roots.get(slot as usize),
            Some(Root::Constants(c)) if c.len() >= end
        );
        if !fits_existing || slot >= 64 || (self.other_roots_mask & (1u64 << slot)) != 0 {
            self.invalidate_why(InvReason::State, pend);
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
            // A stage reads this slot in a way not captured by `const_maps`.
            self.invalidate_why(InvReason::State, pend);
        }
    }

    /// Updates dirty tracking on `SetGraphicsRootDescriptorTable`.
    ///
    /// Keeps `clean == true` iff:
    /// - `!has_table_uavs` and `slot` is not in `roots_mask` (unread slot), OR
    /// - `!has_table_uavs`, `slot` is not in `other_roots_mask`, `handle` is
    ///   inside `heap_ranges`, and at least one `table_maps` entry covers
    ///   `slot` (marking its dirty bit).
    #[inline]
    pub(super) fn on_gfx_table(
        &mut self,
        heap_ranges: [(u64, u64); 2],
        slot: u32,
        handle: u64,
        pend: &mut [u64; FP_COUNT],
    ) {
        if !self.clean {
            return;
        }
        if slot >= 64 || self.has_table_uavs {
            self.invalidate_why(InvReason::Table, pend);
            return;
        }
        if (self.roots_mask & (1u64 << slot)) == 0 {
            return;
        }
        if (self.other_roots_mask & (1u64 << slot)) != 0 {
            self.invalidate_why(InvReason::Table, pend);
            return;
        }
        if Args::heap_start_in(heap_ranges, handle).is_none() {
            self.invalidate_why(InvReason::Table, pend);
            return;
        }
        let slot_u8 = slot as u8;
        let mut matched = false;
        for i in 0..usize::from(self.table_count) {
            if self.table_maps[i].slot == slot_u8 {
                self.tables_dirty_mask |= 1u16 << i;
                matched = true;
            }
        }
        if !matched {
            self.invalidate_why(InvReason::Table, pend);
        }
    }

    /// Updates dirty tracking on `SetGraphicsRoot{CBV,SRV,UAV}`.
    ///
    /// Keeps `clean == true` iff:
    /// - `slot` is unread (`!has_table_uavs` and not in `roots_mask`), OR
    /// - `slot` is not in `other_roots_mask` and at least one `view_maps`
    ///   entry covers `slot` (marking its dirty bit).
    #[inline]
    pub(super) fn on_gfx_view(&mut self, slot: u32, pend: &mut [u64; FP_COUNT]) {
        if !self.clean {
            return;
        }
        if slot >= 64 {
            self.invalidate_why(InvReason::View, pend);
            return;
        }
        if (self.roots_mask & (1u64 << slot)) == 0 && !self.has_table_uavs {
            return;
        }
        if (self.other_roots_mask & (1u64 << slot)) != 0 {
            self.invalidate_why(InvReason::View, pend);
            return;
        }
        let slot_u8 = slot as u8;
        let mut matched = false;
        for i in 0..usize::from(self.view_count) {
            if self.view_maps[i].slot == slot_u8 {
                self.views_dirty_mask |= 1u16 << i;
                matched = true;
            }
        }
        if !matched {
            self.invalidate_why(InvReason::View, pend);
        }
    }

    /// Materializes dirty `const_maps` and `table_maps` entries into
    /// stack-allocated `(stage, user_word, push_off, value)` tuples.
    ///
    /// Returns `None` if a root slot is missing/too short, a table handle fell
    /// outside `heap_ranges`, or edits overflow `MAX_CONST_EDITS` (caller falls
    /// back to slow path).
    #[inline]
    pub(super) fn collect_edits(
        &self,
        roots: &[Root],
        heap_ranges: [(u64, u64); 2],
    ) -> Option<([(u8, u8, u16, u32); MAX_CONST_EDITS], usize)> {
        let mut edits = [(0u8, 0u8, 0u16, 0u32); MAX_CONST_EDITS];
        let mut n = 0usize;
        let mut mask = self.consts_dirty_mask;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let m = &self.const_maps[i];
            let Some(Root::Constants(c)) = roots.get(usize::from(m.slot)) else {
                return None;
            };
            let lo = usize::from(m.dword);
            let len = usize::from(m.len);
            let slice = c.get(lo..lo + len)?;
            if n + len > MAX_CONST_EDITS {
                return None;
            }
            for (k, &val) in slice.iter().enumerate() {
                edits[n] = (
                    m.stage,
                    m.user_word.wrapping_add(k as u8),
                    m.push_off.wrapping_add((k * 4) as u16),
                    val,
                );
                n += 1;
            }
        }
        let mut tmask = self.tables_dirty_mask;
        while tmask != 0 {
            let i = tmask.trailing_zeros() as usize;
            tmask &= tmask - 1;
            let m = &self.table_maps[i];
            let Some(&Root::Table(handle)) = roots.get(usize::from(m.slot)) else {
                return None;
            };
            let start = Args::heap_start_in(heap_ranges, handle)?;
            if n >= MAX_CONST_EDITS {
                return None;
            }
            edits[n] = (
                m.stage,
                m.user_word,
                m.push_off,
                handle.wrapping_sub(start) as u32,
            );
            n += 1;
        }
        Some((edits, n))
    }

    /// Looks up `(kind, stride)` in the 1-slot signature cache.
    #[inline]
    pub(super) fn get_sig(&self, sig: usize) -> Option<(Indirect, u32)> {
        match self.sig_cache {
            Some((s, kind, stride)) if s == sig => Some((kind, stride)),
            _ => None,
        }
    }

    /// Stores `(kind, stride)` in the 1-slot signature cache.
    #[inline]
    pub(super) fn put_sig(&mut self, sig: usize, kind: Indirect, stride: u32) {
        self.sig_cache = Some((sig, kind, stride));
    }

    /// Looks up `(base, size, last_noted_page)` in the 1-slot argument buffer cache.
    #[inline]
    pub(super) fn get_arg_buf(&self, buf: usize) -> Option<(u64, u64, u64)> {
        match self.arg_buf_cache {
            Some((b, base, size, page)) if b == buf => Some((base, size, page)),
            _ => None,
        }
    }

    /// Updates the 1-slot argument buffer cache.
    #[inline]
    pub(super) fn put_arg_buf(&mut self, buf: usize, base: u64, size: u64, page: u64) {
        self.arg_buf_cache = Some((buf, base, size, page));
    }
}

/// Checks whether a graphics `Draw` is eligible for the `draw_state_clean`
/// fast path against the cached state.
#[inline]
pub(super) fn draw_eligible(fp: &DrawFastPath, draw: &Draw) -> bool {
    match draw {
        Draw::Plain { .. } => !fp.mesh,
        Draw::Indexed { .. } => !fp.mesh && fp.indexed_ready,
        Draw::Mesh { .. } => fp.mesh,
        Draw::Indirect(call) => {
            if call.count_buf.is_some() || call.forces_clamp() {
                return false;
            }
            if call.args_buf.1 % 4 != 0 {
                return false;
            }
            match call.kind {
                Indirect::Draw => !fp.mesh,
                Indirect::DrawIndexed => !fp.mesh && fp.indexed_ready,
                Indirect::DispatchMesh => {
                    fp.mesh && values::mesh_direct_on() && !fp.yz_fix && !mesh_audit::on()
                }
                Indirect::Dispatch | Indirect::DispatchSingle => false,
            }
        }
    }
}

impl Side {
    /// Clears `draw_state_clean` (called on every non-constant state mutation
    /// or recording lifecycle boundary).
    #[inline]
    pub(super) fn invalidate_draw_fastpath(&mut self) {
        self.draw_fp.invalidate();
        self.dispatch_fp.invalidate();
        self.last_twin_key = None;
    }

    /// Clears `draw_state_clean` and records `reason` if it was previously clean.
    #[inline]
    pub(super) fn invalidate_draw_fastpath_why(&mut self, reason: InvReason) {
        self.draw_fp.invalidate_why(reason, &mut self.pend.draw_fp);
        if matches!(reason, InvReason::Pipe | InvReason::State | InvReason::Work) {
            self.dispatch_fp.invalidate();
        }
        if matches!(reason, InvReason::Work) {
            self.last_twin_key = None;
        }
    }

    /// Clears the 1-slot signature and indirect-argument buffer caches
    /// (called on `reset`, `close`, `discard`, and barriers/copies).
    #[inline]
    pub(super) fn clear_indirect_caches(&mut self) {
        self.draw_fp.clear_indirect_caches();
    }

    /// Attempts to execute `draw` on the `draw_state_clean` fast path.
    ///
    /// Returns `true` if the draw was completely handled (only possible in
    /// `Mode::On`). In `Mode::Off` or `Mode::Verify`, returns `false` (in
    /// `Verify` mode, callers inspect the returned `Option` shadow check).
    #[inline]
    pub(super) fn try_draw_fastpath(&mut self, draw: Draw) -> (bool, Option<VerifyEdits>) {
        // When in-pass DGC batching is active, let consecutive draws reach
        // `Recorder::draw` -> `dgc_try_draw` so they coalesce into one
        // `vkCmdExecuteGeneratedCommandsEXT` instead of single-draw fast-path calls.
        if victory_vk::dgc::dgc_mode() != victory_vk::dgc::DgcMode::Off
            && victory_vk::dgc::in_pass()
        {
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        let m = mode();
        if m == Mode::Off || !self.draw_fp.clean {
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        if !draw_eligible(&self.draw_fp, &draw) {
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        if self.failed.is_some()
            || self.targets.bad
            || !self.targets.e5.is_empty()
            || self.holds_clear()
            || self.tagged
            || self.quad_mask != u64::MAX
            || !self.back_bound.is_empty()
            || (!self.alias_bound.is_empty()
                && self.alias_bound_gen != Some(self.alias.change_gen()))
        {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        // Check quick global feature gates (one atomic each when off).
        if crate::streamline::rr_armed() || crate::streamline::fg::taking() {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        let Some((mut edits, mut n_edits)) =
            self.draw_fp.collect_edits(&self.roots[0], self.heap_ranges)
        else {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        };
        // Resolve dirty root views (CBV / SRV).
        let mut view_edits = [(0u8, 0u8, 0u16, 0u64, 0u64, None); MAX_VIEW_EDITS];
        let mut n_views = 0usize;
        let mut vmask = self.draw_fp.views_dirty_mask;
        if vmask != 0 {
            if crate::vk_tex::sparse_dup::on() {
                self.draw_fp
                    .invalidate_why(InvReason::View, &mut self.pend.draw_fp);
                self.pend.draw_fp[FP_SLOW] += 1;
                return (false, None);
            }
            let on = view_switches();
            let buffers_gen = crate::title_buffers::generation();
            let snap_seq = self.snap.seq();
            let rec_quiet = matches!(&self.phase, Phase::Open(r) if r.is_quiet());
            let use_vc = self.view_cache_on && rec_quiet;
            // BUG C: dedup `(slot, kind, biased)` across VS/PS/etc. within this call.
            let mut seen: [(u8, RootViewKind, bool, u64, u64, u64); MAX_VIEW_EDITS] =
                [(0, RootViewKind::Cbv, false, 0, 0, 0); MAX_VIEW_EDITS];
            let mut n_seen = 0usize;
            while vmask != 0 {
                let i = vmask.trailing_zeros() as usize;
                vmask &= vmask - 1;
                let vm = self.draw_fp.view_maps[i];
                let Some(&Root::View(address)) = self.roots[0].get(usize::from(vm.slot)) else {
                    self.draw_fp
                        .invalidate_why(InvReason::View, &mut self.pend.draw_fp);
                    self.pend.draw_fp[FP_SLOW] += 1;
                    return (false, None);
                };
                if n_views >= MAX_VIEW_EDITS {
                    self.draw_fp
                        .invalidate_why(InvReason::View, &mut self.pend.draw_fp);
                    self.pend.draw_fp[FP_SLOW] += 1;
                    return (false, None);
                }
                let cached_dup = seen[..n_seen]
                    .iter()
                    .find(|s| {
                        s.0 == vm.slot && s.1 == vm.kind && s.2 == vm.biased && s.3 == address
                    })
                    .map(|s| (s.4, s.5));
                let (at, room) = if let Some(pair) = cached_dup {
                    pair
                } else if use_vc
                    && !matches!(vm.kind, RootViewKind::Cbv)
                    && let Some(hit) = self.view_cache.get(
                        Bind::Graphics,
                        vm.slot,
                        address,
                        vm.kind,
                        vm.biased,
                        snap_seq,
                        buffers_gen,
                    )
                    && !hit.is_null
                {
                    if n_seen < MAX_VIEW_EDITS {
                        seen[n_seen] = (vm.slot, vm.kind, vm.biased, address, hit.at, hit.room);
                        n_seen += 1;
                    }
                    (hit.at, hit.room)
                } else {
                    let Ok(r) = self
                        .home_cache
                        .resolve(self.b, &mut self.snap, address, None)
                    else {
                        self.draw_fp
                            .invalidate_why(InvReason::View, &mut self.pend.draw_fp);
                        self.pend.draw_fp[FP_SLOW] += 1;
                        return (false, None);
                    };
                    let bias = if vm.biased { address & 15 } else { 0 };
                    let (mut at, room) = (r.address - bias, r.room + bias);
                    if matches!(vm.kind, RootViewKind::Cbv) {
                        at = root_cbv_at(at, on.cbv_a16);
                    }
                    // BUG B: 1-slot extent cache avoids ~13M global `title_buffers::extent` lookups.
                    let extent = match self.draw_fp.last_extent {
                        Some((g, s, e)) if g == buffers_gen && address >= s && address < e => {
                            Some((s, e - s))
                        }
                        _ => {
                            let ext = crate::title_buffers::extent(address);
                            if let Some((s, len)) = ext {
                                self.draw_fp.last_extent = Some((buffers_gen, s, s + len));
                            }
                            ext
                        }
                    };
                    let left = if on.by_buffer {
                        extent.map_or(r.room, |(s, len)| r.room.min(s + len - address))
                    } else {
                        r.room
                    };
                    let known = extent.is_some();
                    let left = match vm.kind {
                        RootViewKind::Cbv => left.min(1 << 16),
                        _ => left.min(on.cap),
                    };
                    if m == Mode::On
                        && let Phase::Open(rec) = &mut self.phase
                    {
                        let p0 = address >> 12;
                        let p1 = address.saturating_add(left.saturating_sub(1)) >> 12;
                        let skip_cbv_note = rec_quiet
                            && matches!(vm.kind, RootViewKind::Cbv)
                            && p0 == self.draw_fp.last_cbv_page
                            && p1 == self.draw_fp.last_cbv_page;
                        if !skip_cbv_note {
                            let named = Range::new(address, left);
                            let site = match (vm.kind, known) {
                                (RootViewKind::Cbv, true) => "root-cbv",
                                (RootViewKind::Cbv, false) => "root-cbv-unknown",
                                (RootViewKind::Srv, true) => "root-srv",
                                (RootViewKind::Srv, false) => "root-srv-unknown",
                                (RootViewKind::Uav, _) => unreachable!(),
                            };
                            if matches!((vm.kind, known), (RootViewKind::Srv, false)) && on.srv_weak
                            {
                                let (strong, weak) = unknown_srv_split(named);
                                rec.note_named_as(strong, site);
                                if let Some(weak) = weak {
                                    rec.note_named_weak_as(weak, "root-srv-unknown-weak");
                                }
                            } else {
                                rec.note_named_as(named, site);
                            }
                            if matches!(vm.kind, RootViewKind::Cbv) {
                                self.draw_fp.last_cbv_page = if p0 == p1 { p0 } else { u64::MAX };
                            }
                        }
                    }
                    if n_seen < MAX_VIEW_EDITS {
                        seen[n_seen] = (vm.slot, vm.kind, vm.biased, address, at, room);
                        n_seen += 1;
                    }
                    (at, room)
                };
                view_edits[n_views] = (
                    vm.stage,
                    vm.view_idx,
                    vm.push_off,
                    at,
                    room,
                    vm.room_push_off,
                );
                n_views += 1;
                if let Some((bw, boff)) = vm.bias_word {
                    if n_edits >= MAX_CONST_EDITS {
                        self.draw_fp
                            .invalidate_why(InvReason::View, &mut self.pend.draw_fp);
                        self.pend.draw_fp[FP_SLOW] += 1;
                        return (false, None);
                    }
                    edits[n_edits] = (vm.stage, bw, boff, view_bias(address));
                    n_edits += 1;
                }
            }
        }
        if m == Mode::Verify {
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, Some((view_edits, n_views, edits, n_edits)));
        }
        // `Mode::On`: emit directly into `Recorder`.
        let Phase::Open(rec) = &mut self.phase else {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        };
        if !rec.draw_fast_state_ok() {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        if n_views != 0 || n_edits != 0 {
            rec.gfx_push_views_and_consts_fast(&view_edits[..n_views], &edits[..n_edits]);
        }
        let uav_writes = self.draw_fp.uav_writes;
        let ok = match draw {
            Draw::Indirect(call) => rec.indirect_direct_fast(
                call.kind,
                call.args_buf,
                call.stride,
                call.max,
                uav_writes,
            ),
            Draw::Mesh { x, y, z } => rec.dispatch_mesh_fast(x, y, z, uav_writes),
            Draw::Plain {
                vertices,
                instances,
                first,
                first_instance,
            } => rec.draw_fast(vertices, instances, first, first_instance, uav_writes),
            Draw::Indexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            } => rec.draw_indexed_fast(indices, instances, first, base, first_instance, uav_writes),
        };
        if !ok {
            self.draw_fp
                .invalidate_why(InvReason::State, &mut self.pend.draw_fp);
            self.pend.draw_fp[FP_SLOW] += 1;
            return (false, None);
        }
        self.draw_fp.consts_dirty_mask = 0;
        self.draw_fp.tables_dirty_mask = 0;
        self.draw_fp.views_dirty_mask = 0;
        self.pend.draws += 1;
        self.res_draws = self.res_draws.wrapping_add(1);
        self.pend.draw_fp[FP_FAST] += 1;
        (true, None)
    }

    /// Under `VICTORY_DRAW_FASTPATH=verify`, verifies that the slow path's
    /// resulting `Recorder` state matches the fast path's expectations
    /// byte-for-byte.
    pub(super) fn verify_draw_fastpath(&self, view_edits: &[ViewEdit], edits: &[WordEdit]) {
        let Phase::Open(rec) = &self.phase else {
            mismatch_warn("phase not open after slow draw");
            return;
        };
        match rec.verify_draw_fast_state(
            self.draw_fp.pipe,
            self.draw_fp.layout,
            self.draw_fp.push_bytes,
            view_edits,
            edits,
        ) {
            Ok(()) => bump(FP_VERIFIED),
            Err(why) => mismatch_warn(&why),
        }
    }

    /// Arms `draw_state_clean` after a normal graphics `Side::draw_timed`
    /// finished cleanly.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn arm_draw_fastpath(
        &mut self,
        pipeline: usize,
        n_stages: usize,
        mesh: bool,
        indexed_ready: bool,
        yz_fix: bool,
        has_table_uavs: bool,
        quiet: bool,
    ) {
        if mode() == Mode::Off {
            return;
        }
        if !quiet
            || !self.draw_facts
            || !self.opt
            || !self.w28a
            || self.tagged
            || self.failed.is_some()
            || self.targets.bad
            || !self.targets.e5.is_empty()
            || self.holds_clear()
            || self.quad_mask != u64::MAX
            || !self.alias_draw_uavs.is_empty()
            || !self.back_bound.is_empty()
            || (!self.alias_bound.is_empty()
                && self.alias_bound_gen != Some(self.alias.change_gen()))
            || self.last_bake
        {
            self.pend.draw_fp[FP_ARM_OTHER] += 1;
            self.draw_fp.invalidate();
            return;
        }
        let Phase::Open(rec) = &self.phase else {
            self.pend.draw_fp[FP_ARM_NO_REC] += 1;
            self.draw_fp.invalidate();
            return;
        };
        if !rec.draw_fast_state_ok() {
            self.pend.draw_fp[FP_ARM_NO_REC] += 1;
            self.draw_fp.invalidate();
            return;
        }
        let Some((vk_pipe, layout, push_bytes, uav_writes)) = rec.gfx_push_layout_info() else {
            self.pend.draw_fp[FP_ARM_NO_REC] += 1;
            self.draw_fp.invalidate();
            return;
        };
        // Every active stage must have a `StagePlan` whose `From::Constants`
        // (and, when `!has_table_uavs`, `From::Table`) runs fit inside our
        // fixed-size maps.
        let mut const_maps = [ConstMap::EMPTY; MAX_CONST_MAPS];
        let mut const_count = 0usize;
        let mut table_maps = [TableMap::EMPTY; MAX_TABLE_MAPS];
        let mut table_count = 0usize;
        let mut view_maps = [ViewMap::EMPTY; MAX_VIEW_MAPS];
        let mut view_count = 0usize;
        let mut roots_mask = 0u64;
        let mut other_roots_mask = 0u64;
        let needs_rv = rec.gfx_needs_rv();
        for i in 0..n_stages {
            let Some((stage, plan)) = self.facts.plan(pipeline, i) else {
                self.pend.draw_fp[FP_ARM_NO_PLAN] += 1;
                self.draw_fp.invalidate();
                return;
            };
            roots_mask |= plan.roots;
            let mut overflow = false;
            let mut pending_bias: [(u8, u8, u16); MAX_VIEW_MAPS] = [(0, 0, 0); MAX_VIEW_MAPS];
            let mut pending_bias_n = 0usize;
            let stage_view_start = view_count;
            let ok = plan.for_each_fast_run(|entry| match entry {
                FastRun::Const(slot, dword, user_word, len) => {
                    if overflow || const_count >= MAX_CONST_MAPS {
                        overflow = true;
                        return;
                    }
                    if len == 0 {
                        return;
                    }
                    let need = usize::from(dword) + usize::from(len);
                    let sized = matches!(
                        self.roots[0].get(usize::from(slot)),
                        Some(Root::Constants(c)) if c.len() >= need
                    );
                    if !sized {
                        overflow = true;
                        return;
                    }
                    let Some(push_off) = rec.gfx_push_word_offset(stage, usize::from(user_word))
                    else {
                        overflow = true;
                        return;
                    };
                    if usize::from(push_off) + usize::from(len) * 4 > usize::from(push_bytes) {
                        overflow = true;
                        return;
                    }
                    const_maps[const_count] = ConstMap {
                        slot,
                        dword,
                        len,
                        stage: stage as u8,
                        user_word,
                        push_off,
                    };
                    const_count += 1;
                }
                FastRun::Table(slot, user_word) => {
                    if has_table_uavs {
                        if slot < 64 {
                            other_roots_mask |= 1u64 << slot;
                        }
                        return;
                    }
                    if overflow || table_count >= MAX_TABLE_MAPS {
                        overflow = true;
                        return;
                    }
                    let Some(push_off) = rec.gfx_push_word_offset(stage, usize::from(user_word))
                    else {
                        overflow = true;
                        return;
                    };
                    table_maps[table_count] = TableMap {
                        slot,
                        stage: stage as u8,
                        user_word,
                        push_off,
                    };
                    table_count += 1;
                }
                FastRun::Bias(slot, user_word) => {
                    if needs_rv || pending_bias_n >= MAX_VIEW_MAPS {
                        if slot < 64 {
                            other_roots_mask |= 1u64 << slot;
                        }
                        return;
                    }
                    let Some(push_off) = rec.gfx_push_word_offset(stage, usize::from(user_word))
                    else {
                        if slot < 64 {
                            other_roots_mask |= 1u64 << slot;
                        }
                        return;
                    };
                    pending_bias[pending_bias_n] = (slot, user_word, push_off);
                    pending_bias_n += 1;
                }
                FastRun::View(slot, view_idx, kind, biased) => {
                    if needs_rv || matches!(kind, RootViewKind::Uav) || view_count >= MAX_VIEW_MAPS
                    {
                        if slot < 64 {
                            other_roots_mask |= 1u64 << slot;
                        }
                        return;
                    }
                    let Some((push_off, room_push_off)) =
                        rec.gfx_view_push_offset(stage, usize::from(view_idx))
                    else {
                        if slot < 64 {
                            other_roots_mask |= 1u64 << slot;
                        }
                        return;
                    };
                    view_maps[view_count] = ViewMap {
                        slot,
                        stage: stage as u8,
                        view_idx,
                        push_off,
                        kind,
                        biased,
                        bias_word: None,
                        room_push_off,
                    };
                    view_count += 1;
                }
                FastRun::Other(slot) => {
                    if slot < 64 {
                        other_roots_mask |= 1u64 << slot;
                    }
                }
            });
            // Attach any `From::Bias` words to their matching `ViewMap` in this stage.
            for &(bslot, bword, boff) in &pending_bias[..pending_bias_n] {
                let mut attached = false;
                for vm in &mut view_maps[stage_view_start..view_count] {
                    if vm.slot == bslot && vm.bias_word.is_none() {
                        vm.bias_word = Some((bword, boff));
                        attached = true;
                        break;
                    }
                }
                if !attached && bslot < 64 {
                    other_roots_mask |= 1u64 << bslot;
                }
            }
            if !ok || overflow {
                self.pend.draw_fp[FP_ARM_NO_PLAN] += 1;
                self.draw_fp.invalidate();
                return;
            }
        }
        self.draw_fp.clean = true;
        self.draw_fp.pipe = vk_pipe;
        self.draw_fp.layout = layout;
        self.draw_fp.push_bytes = push_bytes;
        self.draw_fp.mesh = mesh;
        self.draw_fp.indexed_ready = indexed_ready;
        self.draw_fp.yz_fix = yz_fix;
        self.draw_fp.uav_writes = uav_writes;
        self.draw_fp.has_table_uavs = has_table_uavs;
        self.draw_fp.roots_mask = roots_mask;
        self.draw_fp.other_roots_mask = other_roots_mask;
        self.draw_fp.const_count = const_count as u8;
        self.draw_fp.const_maps = const_maps;
        self.draw_fp.consts_dirty_mask = 0;
        self.draw_fp.table_count = table_count as u8;
        self.draw_fp.table_maps = table_maps;
        self.draw_fp.tables_dirty_mask = 0;
        self.draw_fp.view_count = view_count as u8;
        self.draw_fp.view_maps = view_maps;
        self.draw_fp.views_dirty_mask = 0;
        self.pend.draw_fp[FP_ARM_OK] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_decode::root::Root;

    fn armed_fp() -> DrawFastPath {
        let mut fp = DrawFastPath::new();
        fp.clean = true;
        fp.roots_mask = (1u64 << 1) | (1u64 << 2) | (1u64 << 5);
        fp.const_count = 2;
        fp.const_maps[0] = ConstMap {
            slot: 2,
            dword: 0,
            len: 1,
            stage: Stage::Vertex as u8,
            user_word: 3,
            push_off: 28,
        };
        fp.const_maps[1] = ConstMap {
            slot: 5,
            dword: 1,
            len: 2,
            stage: Stage::Pixel as u8,
            user_word: 0,
            push_off: 64,
        };
        fp.table_count = 1;
        fp.table_maps[0] = TableMap {
            slot: 1,
            stage: Stage::Pixel as u8,
            user_word: 2,
            push_off: 72,
        };
        fp
    }

    fn sample_roots() -> Vec<Root> {
        vec![
            Root::None,
            Root::Table(0x1000),
            Root::Constants(vec![0x1111_2222]),
            Root::None,
            Root::None,
            Root::Constants(vec![0xaaaa_0000, 0xbbbb_0001, 0xcccc_0002]),
        ]
    }

    const HEAPS: [(u64, u64); 2] = [(0x1000, 0x2000), (0x4000, 0x5000)];

    #[test]
    fn mode_parsing() {
        assert_eq!(Mode::parse(None), Mode::On);
        assert_eq!(Mode::parse(Some("")), Mode::On);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("on")), Mode::On);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("off")), Mode::Off);
        assert_eq!(Mode::parse(Some("OFF")), Mode::Off);
        assert_eq!(Mode::parse(Some("verify")), Mode::Verify);
        assert_eq!(Mode::parse(Some("VERIFY")), Mode::Verify);
    }

    #[test]
    fn constants_update_keeps_clean_and_marks_exact_dirty_bits() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        let mut roots = sample_roots();
        roots[2] = Root::Constants(vec![0xdead_beef]);
        fp.on_gfx_constants(&roots, 2, 0, 1, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 1);

        let (edits, n) = fp.collect_edits(&roots, HEAPS).expect("edits");
        assert_eq!(n, 1);
        assert_eq!(edits[0], (Stage::Vertex as u8, 3, 28, 0xdead_beef));

        if let Root::Constants(c) = &mut roots[5] {
            c[2] = 0xfeed_face;
        }
        fp.on_gfx_constants(&roots, 5, 2, 1, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0b11);

        let (edits, n) = fp.collect_edits(&roots, HEAPS).expect("edits");
        assert_eq!(n, 3);
        assert_eq!(edits[0], (Stage::Vertex as u8, 3, 28, 0xdead_beef));
        assert_eq!(edits[1], (Stage::Pixel as u8, 0, 64, 0xbbbb_0001));
        assert_eq!(edits[2], (Stage::Pixel as u8, 1, 68, 0xfeed_face));
    }

    #[test]
    fn table_update_keeps_clean_and_emits_heap_offset() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        let mut roots = sample_roots();
        roots[1] = Root::Table(0x1240);
        fp.on_gfx_table(HEAPS, 1, 0x1240, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.tables_dirty_mask, 1);

        let (edits, n) = fp.collect_edits(&roots, HEAPS).expect("edits");
        assert_eq!(n, 1);
        assert_eq!(edits[0], (Stage::Pixel as u8, 2, 72, 0x240));
    }

    #[test]
    fn table_update_outside_heap_or_with_table_uavs_invalidates() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        fp.on_gfx_table(HEAPS, 1, 0x9000, &mut p);
        assert!(!fp.clean);

        let mut fp2 = armed_fp();
        fp2.has_table_uavs = true;
        fp2.on_gfx_table(HEAPS, 1, 0x1240, &mut p);
        assert!(!fp2.clean);
    }

    #[test]
    fn unread_table_and_constant_slots_keep_clean_even_when_none() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        let roots = sample_roots();
        // Slot 3 is Root::None and outside roots_mask.
        fp.on_gfx_constants(&roots, 3, 0, 1, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);

        fp.on_gfx_table(HEAPS, 3, 0x9999, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.tables_dirty_mask, 0);
    }

    #[test]
    fn constants_update_non_overlapping_dword_keeps_clean_without_dirty() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        let roots = sample_roots();
        fp.on_gfx_constants(&roots, 5, 0, 1, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);
    }

    #[test]
    fn constants_update_on_unmapped_referenced_slot_invalidates() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        fp.roots_mask |= 1u64 << 4;
        let mut roots = sample_roots();
        roots[4] = Root::Constants(vec![7]);
        fp.on_gfx_constants(&roots, 4, 0, 1, &mut p);
        assert!(!fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);
    }

    #[test]
    fn constants_update_on_table_or_short_slot_invalidates() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        let roots = sample_roots();
        fp.on_gfx_constants(&roots, 1, 0, 1, &mut p);
        assert!(!fp.clean);

        let mut fp2 = armed_fp();
        fp2.on_gfx_constants(&roots, 2, 0, 2, &mut p);
        assert!(!fp2.clean);
    }

    #[test]
    fn invalidate_clears_clean_and_dirty_masks() {
        let mut fp = armed_fp();
        fp.consts_dirty_mask = 0b11;
        fp.tables_dirty_mask = 0b1;
        fp.invalidate();
        assert!(!fp.clean);
        assert_eq!(fp.consts_dirty_mask, 0);
        assert_eq!(fp.tables_dirty_mask, 0);
    }

    #[test]
    fn indirect_signature_and_buffer_caches() {
        let mut fp = DrawFastPath::new();
        assert_eq!(fp.get_sig(0x1000), None);
        fp.put_sig(0x1000, Indirect::DrawIndexed, 20);
        assert_eq!(fp.get_sig(0x1000), Some((Indirect::DrawIndexed, 20)));
        assert_eq!(fp.get_sig(0x2000), None);

        assert_eq!(fp.get_arg_buf(0x5000), None);
        fp.put_arg_buf(0x5000, 0x1_0000, 4096, 0x10);
        assert_eq!(fp.get_arg_buf(0x5000), Some((0x1_0000, 4096, 0x10)));
        assert_eq!(fp.get_arg_buf(0x6000), None);

        fp.clear_indirect_caches();
        assert_eq!(fp.get_sig(0x1000), None);
        assert_eq!(fp.get_arg_buf(0x5000), None);
    }

    #[test]
    fn view_update_keeps_clean_and_marks_dirty_bit() {
        let mut p = [0u64; FP_COUNT];
        let mut fp = armed_fp();
        fp.roots_mask |= 1u64 << 6;
        fp.view_count = 1;
        fp.view_maps[0] = ViewMap {
            slot: 6,
            stage: Stage::Pixel as u8,
            view_idx: 0,
            push_off: 48,
            kind: RootViewKind::Cbv,
            biased: false,
            bias_word: None,
            room_push_off: None,
        };
        fp.on_gfx_view(6, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.views_dirty_mask, 1);

        // Unread slot keeps clean without dirtying.
        fp.on_gfx_view(7, &mut p);
        assert!(fp.clean);
        assert_eq!(fp.views_dirty_mask, 1);

        // Referenced slot marked in `other_roots_mask` (e.g. UAV) invalidates.
        fp.roots_mask |= 1u64 << 4;
        fp.other_roots_mask |= 1u64 << 4;
        fp.on_gfx_view(4, &mut p);
        assert!(!fp.clean);
        assert_eq!(fp.views_dirty_mask, 0);
    }
}
