//! T2.6(1) / H27A: what a command buffer may have run since its last
//! covering barrier, and the narrowing it allows ([`StageTrack::emit`],
//! under [`super::barrier_opt_on`]).
//!
//! The recorder treats compute and transfer work as always outstanding
//! (helpers record dispatches, copies and fills straight into its command
//! buffer: `Recorder::cb`). Graphics work only ever runs in the recorder's
//! own passes (`open_pass`, the clears' and twin copies' passes of their
//! own), each of which calls [`StageTrack::pass_began`]. So when no pass has
//! begun since a barrier that waited for every graphics stage and chains
//! into what follows (a *cover*), a later barrier's graphics-only source
//! stages wait for nothing: every graphics command before it is already
//! ordered before everything the cover's destination reaches. Two cases:
//!
//! - **`ALL_COMMANDS` sources** (T2.6(1), since 12-0x): waiting for the
//!   compute, transfer and indirect stages ([`super::NON_GFX_STAGES`]) is
//!   enough.
//! - **H27A, any other source with graphics stages** (the title's barriers
//!   in compute stretches: the console's end-of-pipe drains add the colour,
//!   fragment and pre-rasterisation stages to every render-target, depth
//!   and copy barrier, and a UAV barrier names every shader stage): those
//!   stages are dropped, the non-graphics ones kept, and
//!   [`super::NON_GFX_STAGES`] added so the chain from the cover always
//!   holds. A pure-graphics execution-only barrier keeps only
//!   `DRAW_INDIRECT` (its logically earlier stage that dispatches also run).
//!
//! **Covers** (Vulkan's execution dependency chains): a barrier whose
//! source has `ALL_COMMANDS`, `ALL_GRAPHICS` or `COLOR_ATTACHMENT_OUTPUT`
//! (the logically latest graphics stage, so its first scope holds every
//! graphics stage's execution, for the primitive and the mesh pipelines)
//! and whose destination has `ALL_COMMANDS` or a non-graphics stage (the
//! narrowed barrier's source always includes all of those).
//!
//! **Availability** (memory dependencies only cover the stages *named*):
//! graphics writes are tracked by kind ([`G_WRITES`]: colour and depth
//! attachments, and storage when a draw's pipeline writes storage). A kind
//! becomes available once a chaining barrier names its stages and its
//! access (or `MEMORY_WRITE`). A barrier whose source writes ask for a kind
//! still outstanding is never narrowed: it is the one making them
//! available. (This also closes a gap in the old rule, which took an
//! `ALL_COMMANDS` execution-only barrier as a cover for writes.)

use ash::vk;
use vk::AccessFlags2 as A;
use vk::PipelineStageFlags2 as S;

use super::{Dep, NON_GFX_STAGES};

/// The stages only graphics work runs in (`DRAW_INDIRECT` is shared with
/// indirect dispatches; conditional rendering applies to both).
pub(crate) const G_ONLY: S = S::from_raw(
    S::VERTEX_INPUT.as_raw()
        | S::INDEX_INPUT.as_raw()
        | S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::VERTEX_SHADER.as_raw()
        | S::TESSELLATION_CONTROL_SHADER.as_raw()
        | S::TESSELLATION_EVALUATION_SHADER.as_raw()
        | S::GEOMETRY_SHADER.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::TRANSFORM_FEEDBACK_EXT.as_raw()
        | S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw()
        | S::EARLY_FRAGMENT_TESTS.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::LATE_FRAGMENT_TESTS.as_raw()
        | S::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | S::ALL_GRAPHICS.as_raw(),
);

/// The graphics write kinds tracked for availability: colour and depth
/// attachment writes, and storage writes (`SHADER_WRITE`) by a draw.
pub(crate) const G_WRITES: A = A::from_raw(
    A::COLOR_ATTACHMENT_WRITE.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | A::SHADER_WRITE.as_raw(),
);

/// Accesses only graphics stages perform (dropped with those stages).
const G_ONLY_ACCESS: A = A::from_raw(
    A::COLOR_ATTACHMENT_WRITE.as_raw()
        | A::COLOR_ATTACHMENT_READ.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | A::INDEX_READ.as_raw()
        | A::VERTEX_ATTRIBUTE_READ.as_raw()
        | A::INPUT_ATTACHMENT_READ.as_raw(),
);

/// What [`StageTrack::emit`] did to a barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Narrow {
    /// Recorded as asked.
    No,
    /// An `ALL_COMMANDS` source narrowed to the non-graphics stages.
    All,
    /// H27A: graphics stages dropped from another source.
    Gfx,
}

/// What a command buffer may have run since its last covering barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageTrack {
    /// Work of unknown stages may be pending: the start of a command buffer
    /// (earlier submissions), or a frontend's own commands (`external`).
    pub(crate) unknown: bool,
    /// A pass (graphics stages) began since the last cover.
    pub(crate) gfx: bool,
    /// Graphics write kinds ([`G_WRITES`]) not yet made available by a
    /// barrier that chains into what follows.
    pub(crate) g_writes: A,
    /// The destination stages of the covers since the last pass.
    pub(crate) cover_ds: S,
}

impl StageTrack {
    pub(crate) const START: StageTrack = StageTrack {
        unknown: true,
        gfx: true,
        g_writes: G_WRITES,
        cover_ds: S::NONE,
    };

    /// Every stage waited for and every write made available and visible
    /// (an alias discard's `ALL_COMMANDS` -> `ALL_COMMANDS` barrier).
    pub(crate) const COVERED: StageTrack = StageTrack {
        unknown: false,
        gfx: false,
        g_writes: A::NONE,
        cover_ds: S::ALL_COMMANDS,
    };

    /// A render pass begins (draws, clears or copies of our own in it):
    /// colour and depth writes may follow; `storage`, storage writes too
    /// (a draw whose pipeline writes storage adds them with
    /// [`Self::storage_written`] otherwise).
    #[inline]
    pub(crate) fn pass_began(&mut self, storage: bool) {
        self.gfx = true;
        self.cover_ds = S::NONE;
        self.g_writes |= A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        if storage {
            self.g_writes |= A::SHADER_WRITE;
        }
    }

    /// A draw whose pipeline writes storage (`Pipeline::uav_writes`).
    #[inline]
    pub(crate) fn storage_written(&mut self) {
        self.g_writes |= A::SHADER_WRITE;
    }

    /// Commands of unknown stages (`external`): nothing is known until a
    /// barrier waiting for `ALL_COMMANDS` covers them.
    #[inline]
    pub(crate) fn unknown_work(&mut self) {
        *self = StageTrack::START;
    }

    /// The graphics write kinds a barrier's source accesses `sa` ask for.
    fn asked(sa: A) -> A {
        if sa.contains(A::MEMORY_WRITE) {
            return G_WRITES;
        }
        let mut k = sa & (A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        if sa.intersects(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE) {
            k |= A::SHADER_WRITE;
        }
        k
    }

    /// The graphics write kinds a barrier `(ss, sa)` makes available: its
    /// source stages name the stages that write them, its accesses the kind.
    fn made_available(ss: S, sa: A) -> A {
        let every = ss.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS);
        let mw = sa.contains(A::MEMORY_WRITE);
        let mut k = A::NONE;
        if (every || ss.contains(S::COLOR_ATTACHMENT_OUTPUT))
            && (mw || sa.contains(A::COLOR_ATTACHMENT_WRITE))
        {
            k |= A::COLOR_ATTACHMENT_WRITE;
        }
        if (every || ss.contains(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS))
            && (mw || sa.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE))
        {
            k |= A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        }
        if (every || ss.contains(S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER))
            && (mw || sa.intersects(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE))
        {
            k |= A::SHADER_WRITE;
        }
        k
    }

    /// The barrier to record for `want`, narrowed when `on` (see the module
    /// doc), and how. Updates the track for the barrier recorded.
    pub(crate) fn emit(&mut self, on: bool, want: Dep) -> (Dep, Narrow) {
        let (ss, sa, ds, da) = want;
        let mut out = want;
        let mut how = Narrow::No;
        let clean =
            on && !self.unknown && !self.gfx && (Self::asked(sa) & self.g_writes).is_empty();
        if clean && ss.contains(S::ALL_COMMANDS) {
            // Only compute and transfer work can be outstanding: wait for
            // those stages and make their writes available.
            let mut sa2 = sa & (A::SHADER_WRITE | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE);
            if sa.contains(A::MEMORY_WRITE) {
                sa2 |= A::SHADER_WRITE | A::TRANSFER_WRITE;
            }
            out = (NON_GFX_STAGES, sa2, ds, da);
            how = Narrow::All;
        } else if clean && h27a_on() && ss.intersects(G_ONLY) {
            let rest = ss & !G_ONLY;
            if !rest.is_empty() {
                // Graphics stages dropped; the non-graphics ones (and so
                // the chain from the cover) kept.
                let mut sa2 = sa & !G_ONLY_ACCESS;
                if sa2.contains(A::MEMORY_WRITE) {
                    sa2 = (sa2 & !A::MEMORY_WRITE) | A::SHADER_WRITE | A::TRANSFER_WRITE;
                }
                out = (rest | NON_GFX_STAGES, sa2, ds, da);
                how = Narrow::Gfx;
            } else if sa.is_empty() && self.cover_ds.contains(S::ALL_COMMANDS) {
                // Graphics stages only, an execution dependency: the cover
                // already orders that work before everything after it. Its
                // logically earlier `DRAW_INDIRECT` stage is also run by
                // indirect dispatches: kept.
                out = (S::DRAW_INDIRECT, A::NONE, ds, da);
                how = Narrow::Gfx;
            }
        }
        self.recorded(out);
        (out, how)
    }

    /// The track after `(ss, sa, ds, _)` is recorded.
    fn recorded(&mut self, (ss, sa, ds, _): Dep) {
        // Later narrowed barriers wait for `NON_GFX_STAGES` at least, so a
        // destination that has one of them (or every stage) chains.
        let chains = ds.contains(S::ALL_COMMANDS) || ds.intersects(NON_GFX_STAGES);
        if !chains {
            return;
        }
        let all = ss.contains(S::ALL_COMMANDS);
        if all {
            self.unknown = false;
        }
        if all || ss.intersects(S::ALL_GRAPHICS | S::COLOR_ATTACHMENT_OUTPUT) {
            self.gfx = false;
            self.cover_ds |= ds;
        }
        self.g_writes &= !Self::made_available(ss, sa);
    }
}

/// W4 probe (counters only: nothing is recorded differently): which work
/// classes a command buffer ran since its last emitted barrier, to count
/// the barriers whose source stages had no new work (`w4_src_idle`) and of
/// those, the ones the previous barrier already covers in every scope
/// (`w4_droppable`: same or wider source stages and writes, destination
/// stages and accesses). Work the recorder does not classify (helpers that
/// record straight into the command buffer and bump nothing, twin programs)
/// is caught by `seg_work` moving more than the classified notes, and
/// counts as every class (`w4_unexplained`). Commands recorded through
/// `Recorder::cb` that bump nothing are not seen: the counts are an upper
/// bound on what a real drop could remove.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdleProbe {
    work: u8,
    seg_at: u32,
    counted: u32,
    last: Option<Dep>,
}

/// Work classes ([`IdleProbe`]): graphics, compute, transfer.
pub(crate) const W_G: u8 = 1;
pub(crate) const W_C: u8 = 2;
pub(crate) const W_X: u8 = 4;
pub(crate) const W_ALL: u8 = W_G | W_C | W_X;

/// What [`IdleProbe::judge`] found for one barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Idle {
    pub(crate) src_idle: bool,
    pub(crate) droppable: bool,
    pub(crate) unexplained: bool,
}

impl IdleProbe {
    /// A command of `class` was recorded (and `seg_work` bumped once).
    #[inline]
    pub(crate) fn note(&mut self, class: u8) {
        self.work |= class;
        self.counted = self.counted.wrapping_add(1);
    }

    /// A new command buffer (or part) begins at `seg_work`.
    #[inline]
    pub(crate) fn reset(&mut self, seg_work: u32) {
        *self = IdleProbe {
            seg_at: seg_work,
            ..IdleProbe::default()
        };
    }

    /// Barrier `b` is about to be recorded, `seg_work` now.
    #[inline]
    pub(crate) fn judge(&self, b: Dep, seg_work: u32) -> Idle {
        let unexplained = seg_work.wrapping_sub(self.seg_at) > self.counted;
        let work = if unexplained { W_ALL } else { self.work };
        let src_idle = src_classes(b.0) & work == 0;
        let droppable = src_idle && self.last.is_some_and(|p| covers(p, b));
        Idle {
            src_idle,
            droppable,
            unexplained,
        }
    }

    /// Barrier `b` was recorded; `seg_work` after it.
    #[inline]
    pub(crate) fn emitted(&mut self, b: Dep, seg_work: u32) {
        *self = IdleProbe {
            work: 0,
            seg_at: seg_work,
            counted: 0,
            last: Some(b),
        };
    }

    /// Strips source stages (and their write accesses) from `b` for work
    /// classes that had zero new work since `self.last`, when `self.last`
    /// already waited for those stages and made their writes available and
    /// chains cleanly with what remains. Never turns a non-empty `src` into
    /// `NONE`. Returns `(new_dep, stripped)`.
    pub(crate) fn strip_idle(&self, b: Dep, seg_work: u32) -> (Dep, bool) {
        let Some(prev) = self.last else {
            return (b, false);
        };
        if seg_work.wrapping_sub(self.seg_at) > self.counted {
            return (b, false);
        }
        let work = self.work;
        if work == W_ALL {
            return (b, false);
        }
        let (mut ss, mut sa, ds, da) = b;
        if ss.is_empty() {
            return (b, false);
        }
        let stages_cover = |p: S, need: S| p.contains(S::ALL_COMMANDS) || p.contains(need);
        let access_cover = |p: A, need: A| {
            let mut p2 = p;
            if p.contains(A::MEMORY_WRITE) {
                p2 |= A::from_raw(!0) & !READS;
            }
            if p.contains(A::MEMORY_READ) {
                p2 |= READS;
            }
            p2.contains(need)
        };
        if !stages_cover(prev.0, ss) || !access_cover(prev.1, sa) {
            return (b, false);
        }
        const X_ONLY: S = S::from_raw(
            S::ALL_TRANSFER.as_raw()
                | S::COPY.as_raw()
                | S::CLEAR.as_raw()
                | S::RESOLVE.as_raw()
                | S::BLIT.as_raw()
                | S::TRANSFER.as_raw(),
        );
        // Only strip when `prev.2` covers `ds` or chains into the remaining `ss`.
        if ss.contains(S::ALL_COMMANDS) {
            if work == 0 {
                return (b, false);
            }
            let mut keep = S::NONE;
            let mut keep_sa = A::NONE;
            let mw = sa.contains(A::MEMORY_WRITE);
            if work & W_G != 0 {
                keep |= S::ALL_GRAPHICS | S::DRAW_INDIRECT;
                keep_sa |= if mw { G_WRITES } else { sa & G_WRITES };
            }
            if work & W_C != 0 {
                keep |= S::COMPUTE_SHADER | S::DRAW_INDIRECT;
                keep_sa |= if mw {
                    A::SHADER_WRITE
                } else {
                    sa & (A::SHADER_WRITE | A::SHADER_STORAGE_WRITE)
                };
            }
            if work & W_X != 0 {
                keep |= S::ALL_TRANSFER;
                keep_sa |= if mw {
                    A::TRANSFER_WRITE
                } else {
                    sa & A::TRANSFER_WRITE
                };
            }
            if keep.is_empty()
                || !(prev.2.contains(S::ALL_COMMANDS)
                    || prev.2.contains(ds)
                    || prev.2.intersects(keep))
            {
                return (b, false);
            }
            if !mw {
                let extra = sa & !(G_WRITES | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE);
                keep_sa |= extra;
            }
            let out = (keep, keep_sa, ds, da);
            return (out, out != b);
        }
        // Individual idle classes inside an explicit stage mask.
        if work & W_G == 0 && ss.intersects(G_ONLY) {
            let next_ss = ss & !G_ONLY;
            if !next_ss.is_empty() {
                ss = next_ss;
                sa &= !G_ONLY_ACCESS;
            }
        }
        if work & W_X == 0 && ss.intersects(X_ONLY) {
            let next_ss = ss & !X_ONLY;
            if !next_ss.is_empty() {
                ss = next_ss;
                sa &= !A::TRANSFER_WRITE;
            }
        }
        if work & W_C == 0 && ss.contains(S::COMPUTE_SHADER) {
            let next_ss = ss & !S::COMPUTE_SHADER;
            if !next_ss.is_empty() {
                ss = next_ss;
                if work & W_G == 0 {
                    sa &= !(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE);
                }
            }
        }
        if ss.is_empty()
            || !(prev.2.contains(S::ALL_COMMANDS) || prev.2.contains(ds) || prev.2.intersects(ss))
        {
            return (b, false);
        }
        let out = (ss, sa, ds, da);
        (out, out != b)
    }
}

/// The work classes a barrier's source stages wait for (stages of unknown
/// class count as every class).
fn src_classes(ss: S) -> u8 {
    if ss.intersects(
        S::ALL_COMMANDS
            | S::HOST
            | S::ACCELERATION_STRUCTURE_BUILD_KHR
            | S::ACCELERATION_STRUCTURE_COPY_KHR
            | S::RAY_TRACING_SHADER_KHR
            | S::COMMAND_PREPROCESS_NV
            | S::CONDITIONAL_RENDERING_EXT,
    ) {
        return W_ALL;
    }
    let mut c = 0;
    if ss.intersects(G_ONLY | S::DRAW_INDIRECT) {
        c |= W_G;
    }
    if ss.intersects(S::COMPUTE_SHADER | S::DRAW_INDIRECT) {
        c |= W_C;
    }
    if ss.intersects(S::ALL_TRANSFER | S::COPY | S::CLEAR | S::RESOLVE | S::BLIT | S::TRANSFER) {
        c |= W_X;
    }
    c
}

/// Whether barrier `p` (recorded before `b`, with no work of `b`'s source
/// classes between them) already gives everything `b` asks: its source
/// stages and writes, its destination stages and accesses.
pub(crate) fn covers(p: Dep, b: Dep) -> bool {
    let stages = |p: S, b: S| p.contains(S::ALL_COMMANDS) || p.contains(b);
    let access = |p: A, b: A| {
        let mut p2 = p;
        if p.contains(A::MEMORY_WRITE) {
            p2 |= A::from_raw(!0) & !READS;
        }
        if p.contains(A::MEMORY_READ) {
            p2 |= READS;
        }
        p2.contains(b)
    };
    stages(p.0, b.0) && access(p.1, b.1) && stages(p.2, b.2) && access(p.3, b.3)
}

/// Every read access bit (for [`covers`]' `MEMORY_READ`).
const READS: A = A::from_raw(
    A::MEMORY_READ.as_raw()
        | A::INDIRECT_COMMAND_READ.as_raw()
        | A::INDEX_READ.as_raw()
        | A::VERTEX_ATTRIBUTE_READ.as_raw()
        | A::UNIFORM_READ.as_raw()
        | A::INPUT_ATTACHMENT_READ.as_raw()
        | A::SHADER_READ.as_raw()
        | A::COLOR_ATTACHMENT_READ.as_raw()
        | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | A::TRANSFER_READ.as_raw()
        | A::HOST_READ.as_raw()
        | A::SHADER_SAMPLED_READ.as_raw()
        | A::SHADER_STORAGE_READ.as_raw()
        | A::DESCRIPTOR_BUFFER_READ_EXT.as_raw()
        | A::ACCELERATION_STRUCTURE_READ_KHR.as_raw(),
);

/// W4 drop (`VICTORY_VK_W4_DROP`, on unless `0` / `off`): when
/// `!stages.unknown && idle.droppable`, actually skip emitting the barrier
/// (and avoid ending the render pass for it in `barrier_scoped`). Read once.
#[inline]
pub(crate) fn w4_drop_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::env_on("VICTORY_VK_W4_DROP");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_W4_DROP (drop barriers proven covered by the previous emitted barrier)"
            );
        }
        on
    })
}

/// W4 src-strip (`VICTORY_VK_W4_SRC_STRIP`, on unless `0` / `off`): strip
/// idle source stages from barriers when no work of those classes ran since
/// the previous covering barrier, and preserve `StageTrack` across same-list
/// `split_part` boundaries. Read once.
#[inline]
pub(crate) fn w4_src_strip_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::env_on("VICTORY_VK_W4_SRC_STRIP");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_W4_SRC_STRIP (strip idle source stages + preserve StageTrack on split_part)"
            );
        }
        on
    })
}

/// Defer non-attachment `PassEnd::Barrier` (`VICTORY_VK_DEFER_NON_ATT_BARRIER`,
/// on unless `0` / `off`): keep the open render pass alive when a barrier only
/// touches non-graphics / non-attachment stages (`COMPUTE_SHADING` / `COPY` /
/// `BUILD_RT` / `COPY_RT` globals or non-attachment transfer transitions),
/// queuing it into `pending_barrier` until the pass ends. Read once.
#[inline]
pub(crate) fn defer_non_att_barrier_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::env_on("VICTORY_VK_DEFER_NON_ATT_BARRIER");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_DEFER_NON_ATT_BARRIER (defer non-attachment barriers past open render pass)"
            );
        }
        on
    })
}

/// H27A's part of [`super::barrier_opt_on`] (`VICTORY_VK_BARRIER_OPT_GFX`,
/// on unless `0` / `off`): graphics stages dropped from any barrier's
/// source after a cover, not only from `ALL_COMMANDS` ones. Read once.
#[inline]
pub(crate) fn h27a_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::env_on("VICTORY_VK_BARRIER_OPT_GFX");
        if !cfg!(test) {
            tracing::info!(
                on,
                "vk VICTORY_VK_BARRIER_OPT_GFX (graphics stages dropped from barrier sources after a cover)"
            );
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());
    const FULL: Dep = (S::ALL_COMMANDS, A::MEMORY_WRITE, S::ALL_COMMANDS, EVERY);

    /// The console's render-target -> shader-resource barrier as
    /// `Tracker::dependency_dirty` makes it (eop drain, clear fence).
    fn rt_to_srv() -> Dep {
        crate::sync::Tracker::dependency_dirty(
            &[crate::sync::ConsoleBarrier::Transition {
                image: None,
                buffer: None,
                subresource: 0,
                before: crate::sync::state::RENDER_TARGET,
                after: crate::sync::state::PIXEL_SHADER_RESOURCE,
            }],
            true,
            true,
            0,
        )
        .unwrap()
    }

    /// A UAV barrier as the console's BlockME makes it.
    fn uav() -> Dep {
        crate::sync::Tracker::dependency_dirty(
            &[crate::sync::ConsoleBarrier::Uav {
                image: None,
                buffer: None,
            }],
            true,
            true,
            crate::sync::DIRTY_COMPUTE,
        )
        .unwrap()
    }

    #[test]
    fn vk_cpu_h27a_uav_barrier_after_a_cover_drops_graphics_stages() {
        let mut t = StageTrack::START;
        t.emit(true, FULL);
        assert_eq!(t, StageTrack::COVERED);
        let want = uav();
        assert!(
            want.0
                .intersects(S::FRAGMENT_SHADER | S::PRE_RASTERIZATION_SHADERS)
        );
        let (b, how) = t.emit(true, want);
        assert_eq!(how, Narrow::Gfx);
        assert!(!b.0.intersects(G_ONLY), "{:?}", b.0);
        assert!(b.0.contains(NON_GFX_STAGES), "{:?}", b.0);
        assert!(
            b.1.contains(A::SHADER_WRITE | A::TRANSFER_WRITE),
            "{:?}",
            b.1
        );
        assert_eq!((b.2, b.3), (want.2, want.3));
        // Off: as asked.
        let (b, how) = t.emit(false, want);
        assert_eq!((b, how), (want, Narrow::No));
    }

    #[test]
    fn vk_cpu_h27a_a_pass_ends_narrowing_until_a_colour_cover() {
        let mut t = StageTrack::COVERED;
        t.pass_began(false);
        // A pass ran: the UAV barrier waits for its stages.
        let (b, how) = t.emit(true, uav());
        assert_eq!((b, how), (uav(), Narrow::No));
        // The UAV barrier names the shader stages, not colour output:
        // still not a cover of the pass's execution.
        assert!(t.gfx);
        // The render-target barrier waits for colour output: it covers the
        // pass's execution and its colour writes (not depth: never named).
        let (b, how) = t.emit(true, rt_to_srv());
        assert_eq!(how, Narrow::No);
        assert_eq!(b, rt_to_srv());
        assert!(!t.gfx);
        assert!(t.g_writes.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(!t.g_writes.contains(A::COLOR_ATTACHMENT_WRITE));
        // A UAV barrier after it (compute stretch) narrows: it asks no
        // depth writes.
        let (b, how) = t.emit(true, uav());
        assert_eq!(how, Narrow::Gfx);
        assert!(!b.0.intersects(G_ONLY));
        // A full barrier asks every write: the depth writes are still to
        // make available, so it is recorded whole (and covers them).
        let (b, how) = t.emit(true, FULL);
        assert_eq!((b, how), (FULL, Narrow::No));
        assert_eq!(t.g_writes, A::NONE);
        let (_, how) = t.emit(true, FULL);
        assert_eq!(how, Narrow::All);
    }

    #[test]
    fn vk_cpu_h27a_storage_writes_by_draws_block_narrowing_until_available() {
        let mut t = StageTrack::COVERED;
        t.pass_began(false);
        t.storage_written();
        // The render-target barrier with no shader writes asked (nothing
        // dirty for it): covers execution, not the draws' storage writes.
        let rt = rt_to_srv();
        assert!(!rt.1.contains(A::SHADER_WRITE), "{:?}", rt.1);
        t.emit(true, rt);
        assert!(!t.gfx && t.g_writes.contains(A::SHADER_WRITE));
        // The UAV barrier asks shader writes: not narrowed, and it makes
        // them available (it names the pre-rasterisation and fragment
        // stages).
        let (b, how) = t.emit(true, uav());
        assert_eq!((b, how), (uav(), Narrow::No));
        assert!(!t.g_writes.contains(A::SHADER_WRITE));
        let (_, how) = t.emit(true, uav());
        assert_eq!(how, Narrow::Gfx);
    }

    #[test]
    fn vk_cpu_h27a_an_execution_only_cover_makes_nothing_available() {
        // The old rule's gap: an ALL_COMMANDS execution-only barrier after
        // a pass, then a full barrier: the colour writes were never made
        // available, so the full barrier must not be narrowed.
        let mut t = StageTrack::COVERED;
        t.pass_began(false);
        t.emit(true, (S::ALL_COMMANDS, A::NONE, S::ALL_COMMANDS, A::NONE));
        assert!(!t.gfx && !t.unknown);
        let (b, how) = t.emit(true, FULL);
        assert_eq!((b, how), (FULL, Narrow::No));
    }

    #[test]
    fn vk_cpu_h27a_pure_graphics_execution_barrier_keeps_draw_indirect() {
        let mut t = StageTrack::COVERED;
        let war = (S::FRAGMENT_SHADER, A::NONE, S::ALL_COMMANDS, A::SHADER_READ);
        let (b, how) = t.emit(true, war);
        assert_eq!(how, Narrow::Gfx);
        assert_eq!(b, (S::DRAW_INDIRECT, A::NONE, war.2, war.3));
        // With writes, or a cover whose destination is not every stage:
        // as asked.
        let w = (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            S::ALL_COMMANDS,
            EVERY,
        );
        assert_eq!(t.emit(true, w), (w, Narrow::No));
        let mut t = StageTrack::COVERED;
        t.cover_ds = S::COMPUTE_SHADER;
        assert_eq!(t.emit(true, war), (war, Narrow::No));
    }

    #[test]
    fn vk_cpu_h27a_unknown_work_blocks_until_an_all_commands_cover() {
        let mut t = StageTrack::COVERED;
        t.unknown_work();
        assert_eq!(t, StageTrack::START);
        // A colour cover does not clear unknown work.
        t.emit(true, rt_to_srv());
        assert!(t.unknown);
        assert_eq!(t.emit(true, uav()), (uav(), Narrow::No));
        t.emit(true, FULL);
        assert_eq!(t.emit(true, uav()).1, Narrow::Gfx);
    }

    /// W4 probe: a barrier waiting only for stages with no new work is
    /// counted idle, and droppable when the barrier before it covers it;
    /// work the recorder did not classify counts as every class.
    #[test]
    fn vk_cpu_w4_idle_probe_counts_barriers_with_no_new_source_work() {
        let frag = (
            S::FRAGMENT_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        let mut p = IdleProbe::default();
        p.reset(0);
        // No barrier before: idle, not droppable.
        p.note(W_C);
        let i = p.judge(frag, 1);
        assert!(i.src_idle && !i.droppable && !i.unexplained);
        p.emitted(FULL, 2);
        // Compute work only since a full barrier: a fragment-source
        // barrier is covered by it.
        p.note(W_C);
        assert!(p.judge(frag, 3).droppable);
        // A compute-source barrier waits for that work.
        let cmp = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        assert!(!p.judge(cmp, 3).src_idle);
        // Unclassified work (seg_work moved by 2, one note): every class.
        let i = p.judge(frag, 4);
        assert!(i.unexplained && !i.src_idle);
        // A previous barrier with a narrower destination does not cover.
        let mut p = IdleProbe::default();
        p.emitted(
            (
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::TRANSFER,
                A::TRANSFER_WRITE,
            ),
            1,
        );
        assert!(p.judge(frag, 1).src_idle);
        assert!(!p.judge(frag, 1).droppable);
        // ALL_COMMANDS sources wait for every class.
        p.note(W_X);
        assert!(!p.judge(FULL, 2).src_idle);
    }

    /// Every narrowed barrier is a valid `VkMemoryBarrier2`: each source
    /// access has a source stage that performs it.
    #[test]
    fn vk_cpu_h27a_narrowed_accesses_have_their_stages() {
        use crate::sync::{ConsoleBarrier, barrier_access as BA, barrier_sync as BS, state};
        let states = [
            state::RENDER_TARGET,
            state::UNORDERED_ACCESS,
            state::DEPTH_WRITE,
            state::COPY_DEST,
            state::COPY_SOURCE,
            state::PIXEL_SHADER_RESOURCE,
            state::NON_PIXEL_SHADER_RESOURCE,
            state::INDIRECT_ARGUMENT,
            state::RESOLVE_DEST,
            state::VERTEX_AND_CONSTANT_BUFFER,
        ];
        let mut deps = Vec::new();
        for &before in &states {
            for &after in &states {
                for dirty in [0, crate::sync::DIRTY_COMPUTE] {
                    deps.extend(crate::sync::Tracker::dependency_dirty(
                        &[ConsoleBarrier::Transition {
                            image: None,
                            buffer: None,
                            subresource: 0,
                            before,
                            after,
                        }],
                        true,
                        true,
                        dirty,
                    ));
                }
            }
        }
        for sb in [
            BS::PIXEL_SHADING,
            BS::ALL_SHADING,
            BS::DRAW,
            BS::RENDER_TARGET,
        ] {
            for ab in [BA::UNORDERED_ACCESS, BA::RENDER_TARGET, BA::NO_ACCESS] {
                deps.extend(crate::sync::Tracker::dependency_dirty(
                    &[ConsoleBarrier::Global {
                        sync_before: sb,
                        sync_after: BS::COMPUTE_SHADING,
                        access_before: ab,
                        access_after: BA::UNORDERED_ACCESS,
                    }],
                    true,
                    true,
                    0,
                ));
            }
        }
        let mut narrowed = 0;
        for want in deps {
            let mut t = StageTrack::COVERED;
            let (b, how) = t.emit(true, want);
            if how == Narrow::No {
                continue;
            }
            narrowed += 1;
            let (ss, sa, ..) = b;
            assert!(!ss.intersects(G_ONLY), "{want:?} -> {b:?}");
            if sa.intersects(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE) {
                assert!(ss.contains(S::COMPUTE_SHADER), "{want:?} -> {b:?}");
            }
            if sa.intersects(A::TRANSFER_WRITE) {
                assert!(ss.intersects(S::ALL_TRANSFER | S::COPY | S::CLEAR), "{b:?}");
            }
            assert!(!sa.intersects(G_ONLY_ACCESS), "{want:?} -> {b:?}");
        }
        assert!(narrowed > 10, "{narrowed}");
    }

    #[test]
    fn vk_cpu_w4_droppable_requires_full_coverage_and_no_unexplained_work() {
        let mut p = IdleProbe::default();
        p.reset(0);
        let prev = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::MEMORY_READ | A::MEMORY_WRITE,
        );
        p.emitted(prev, 1);
        let covered = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        // No work at all since prev -> droppable.
        assert!(p.judge(covered, 1).droppable);
        // Transfer work only -> src_idle & droppable for compute-src barrier.
        p.note(W_X);
        assert!(p.judge(covered, 2).src_idle);
        assert!(p.judge(covered, 2).droppable);
        // A broader destination (FRAGMENT_SHADER) is NOT covered by prev -> not droppable.
        let wider_dst = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::FRAGMENT_SHADER,
            A::SHADER_READ,
        );
        assert!(p.judge(wider_dst, 2).src_idle);
        assert!(!p.judge(wider_dst, 2).droppable);
        // Compute work ran -> not src_idle, not droppable.
        p.note(W_C);
        assert!(!p.judge(covered, 3).src_idle);
        assert!(!p.judge(covered, 3).droppable);
    }

    #[test]
    fn vk_cpu_w4_strip_idle_narrows_all_commands_to_active_class() {
        let mut p = IdleProbe::default();
        p.reset(0);
        p.emitted(FULL, 1);
        // Only compute ran since FULL -> ALL_COMMANDS narrows to COMPUTE | DRAW_INDIRECT.
        p.note(W_C);
        let (out, stripped) = p.strip_idle(FULL, 2);
        assert!(stripped);
        assert_eq!(out.0, S::COMPUTE_SHADER | S::DRAW_INDIRECT);
        assert_eq!(out.1, A::SHADER_WRITE);
        assert_eq!((out.2, out.3), (FULL.2, FULL.3));

        // Only transfer ran -> ALL_TRANSFER.
        let mut p2 = IdleProbe::default();
        p2.reset(0);
        p2.emitted(FULL, 1);
        p2.note(W_X);
        let (out2, stripped2) = p2.strip_idle(FULL, 2);
        assert!(stripped2);
        assert_eq!(out2.0, S::ALL_TRANSFER);
        assert_eq!(out2.1, A::TRANSFER_WRITE);

        // Unexplained work -> never strip.
        let (out3, stripped3) = p2.strip_idle(FULL, 3);
        assert!(!stripped3);
        assert_eq!(out3, FULL);

        // Explicit mask with idle graphics + active compute -> drops G_ONLY.
        let mixed = (
            S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::COLOR_ATTACHMENT_WRITE | A::SHADER_WRITE | A::TRANSFER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        let mut p3 = IdleProbe::default();
        p3.reset(0);
        p3.emitted(FULL, 1);
        p3.note(W_C);
        let (out4, stripped4) = p3.strip_idle(mixed, 2);
        assert!(stripped4);
        assert_eq!(out4.0, S::COMPUTE_SHADER);
        assert_eq!(out4.1, A::SHADER_WRITE);

        // No previous barrier -> never strip.
        let mut p4 = IdleProbe::default();
        p4.reset(0);
        p4.note(W_C);
        let (out5, stripped5) = p4.strip_idle(FULL, 1);
        assert!(!stripped5);
        assert_eq!(out5, FULL);
    }
}
