//! Exact visibility for indirect-argument reads (P1 of the GPU scaling plan,
//! 12-22; `VICTORY_VK_EXACT_INDIRECT`, on unless `=0`).
//!
//! **Why.** On a 5070 Ti (driver 621.40) what a barrier costs is set by its
//! destination accesses: one that makes memory visible to indirect-argument
//! reads costs ~1.9 us, paid even with nothing in flight and again by the
//! next one, against ~0.4-0.5 us for every other read together
//! (BARRIERS-ASYNC-2026-12-20.md, section 2). `MEMORY_READ` over
//! `ALL_COMMANDS` includes that read, and nearly all of the title's barriers
//! ask for exactly this under `sync::console_block_on` (the console's
//! BlockME); few of them come before an indirect call.
//!
//! **What.** A barrier the recorder emits keeps its stages and its source
//! accesses. If it asks for `MEMORY_READ` where indirect arguments are read,
//! that becomes every read its stages make but that one ([`reads_for`]), and
//! the command buffer *owes* the visibility ([`Owed`]). The next command that
//! reads indirect arguments pays first: the barrier just before it is
//! recorded whole, or without one a `DRAW_INDIRECT -> DRAW_INDIRECT` barrier
//! with `INDIRECT_COMMAND_READ` goes in. An indirect draw that finds the
//! debt inside an open pass ends the pass for it, and the next pass that
//! begins with the same pipeline pays when it begins ([`Hints`]). The switch
//! also covers the other reason a pass ended at an indirect call ([`SPLITS`]).
//!
//! **Command buffers start owing** (the ones before may have ended with a
//! debt), so nothing is paid at a command buffer's end. The readers this
//! covers are the recorder's own direct indirect calls
//! (`Recorder::indirect_direct`); a clamped call reads the title's arguments
//! in a shader and names its own records' visibility in its own barrier. The
//! frontend's foreign commands (`Recorder::external`) are paid for before.
//!
//! **Why it is exact.** The barrier `B` keeps its execution dependency and its
//! availability operation. Only the visibility operation for indirect reads
//! moves to the payment `P`, whose source stage `DRAW_INDIRECT` is one of
//! `B`'s destination stages: `P` chains after `B`, so it makes visible what
//! `B` made available, and it comes before every indirect read after it.
//! Between `B` and `P` nothing reads indirect arguments. A barrier recorded
//! whole pays older debts the same way, with `DRAW_INDIRECT` added to its
//! source stages where they lack it.

use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use vk::AccessFlags2 as A;
use vk::PipelineStageFlags2 as S;

use super::Dep;

/// What the device enabled that decides which reads a stage makes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Feats {
    /// `VK_EXT_descriptor_buffer`: `DESCRIPTOR_BUFFER_READ_EXT` in shaders.
    pub descriptor_buffer: bool,
    /// `accelerationStructure`: structure reads in their own stages.
    pub accel: bool,
    /// `rayQuery`: structure reads in shaders.
    pub ray_query: bool,
}

const PRE_RASTER: u64 = S::VERTEX_SHADER.as_raw()
    | S::TESSELLATION_CONTROL_SHADER.as_raw()
    | S::TESSELLATION_EVALUATION_SHADER.as_raw()
    | S::GEOMETRY_SHADER.as_raw()
    | S::TASK_SHADER_EXT.as_raw()
    | S::MESH_SHADER_EXT.as_raw();
const GRAPHICS: u64 = PRE_RASTER
    | S::DRAW_INDIRECT.as_raw()
    | S::INDEX_INPUT.as_raw()
    | S::VERTEX_ATTRIBUTE_INPUT.as_raw()
    | S::EARLY_FRAGMENT_TESTS.as_raw()
    | S::FRAGMENT_SHADER.as_raw()
    | S::LATE_FRAGMENT_TESTS.as_raw()
    | S::COLOR_ATTACHMENT_OUTPUT.as_raw();
const COPIES: u64 = S::COPY.as_raw() | S::BLIT.as_raw() | S::RESOLVE.as_raw();
const TRANSFER: u64 = COPIES | S::CLEAR.as_raw() | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw();
const SHADERS: u64 = PRE_RASTER | S::FRAGMENT_SHADER.as_raw() | S::COMPUTE_SHADER.as_raw();
/// The stages [`reads_for`] knows.
const KNOWN: u64 = GRAPHICS
    | TRANSFER
    | S::COMPUTE_SHADER.as_raw()
    | S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
    | S::HOST.as_raw()
    | S::TOP_OF_PIPE.as_raw()
    | S::BOTTOM_OF_PIPE.as_raw();

/// `s` with its meta stages as the stages they stand for.
fn concrete(s: S) -> u64 {
    let mut c = s.as_raw();
    for (meta, stands_for) in [
        (S::ALL_GRAPHICS, GRAPHICS),
        (
            S::VERTEX_INPUT,
            S::INDEX_INPUT.as_raw() | S::VERTEX_ATTRIBUTE_INPUT.as_raw(),
        ),
        (S::PRE_RASTERIZATION_SHADERS, PRE_RASTER),
        (S::ALL_TRANSFER, TRANSFER),
        (
            S::ALL_COMMANDS,
            KNOWN & !(S::HOST | S::TOP_OF_PIPE | S::BOTTOM_OF_PIPE).as_raw(),
        ),
    ] {
        if s.contains(meta) {
            c = (c & !meta.as_raw()) | stands_for;
        }
    }
    c
}

/// Every read the stages of `ds` make, `MEMORY_READ` spelled out. `None`: a
/// stage this does not know, or reads `f` has no name for there.
fn reads_for(ds: S, f: Feats) -> Option<A> {
    let c = concrete(ds);
    if c & !KNOWN != 0 {
        return None;
    }
    let has = |m: u64| c & m != 0;
    let mut r = A::NONE;
    for (stages, reads) in [
        (S::DRAW_INDIRECT.as_raw(), A::INDIRECT_COMMAND_READ),
        (S::INDEX_INPUT.as_raw(), A::INDEX_READ),
        (S::VERTEX_ATTRIBUTE_INPUT.as_raw(), A::VERTEX_ATTRIBUTE_READ),
        (SHADERS, A::UNIFORM_READ | A::SHADER_READ),
        (S::FRAGMENT_SHADER.as_raw(), A::INPUT_ATTACHMENT_READ),
        (
            (S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS).as_raw(),
            A::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        (
            S::COLOR_ATTACHMENT_OUTPUT.as_raw(),
            A::COLOR_ATTACHMENT_READ,
        ),
        (COPIES, A::TRANSFER_READ),
        (S::HOST.as_raw(), A::HOST_READ),
    ] {
        if has(stages) {
            r |= reads;
        }
    }
    if f.descriptor_buffer && has(SHADERS) {
        r |= A::DESCRIPTOR_BUFFER_READ_EXT;
    }
    if f.accel {
        if has(SHADERS) {
            // Without ray queries the access can't be named for a shader.
            if !f.ray_query {
                return None;
            }
            r |= A::ACCELERATION_STRUCTURE_READ_KHR;
        }
        let build = S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw();
        if has(build | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw()) {
            r |= A::ACCELERATION_STRUCTURE_READ_KHR;
        }
        if has(build) {
            r |= A::SHADER_READ;
        }
    }
    Some(r)
}

/// Whether `ds` holds the stage that reads indirect arguments.
fn reaches(ds: S) -> bool {
    ds.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS | S::DRAW_INDIRECT)
}

/// The barrier that pays by itself.
pub(crate) const PAYMENT: Dep = (
    S::DRAW_INDIRECT,
    A::NONE,
    S::DRAW_INDIRECT,
    A::INDIRECT_COMMAND_READ,
);

/// Whether a command buffer owes indirect reads the visibility of writes that
/// earlier barriers made available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Owed(bool);

impl Owed {
    /// A new command buffer: the ones before it may have ended owing, unless
    /// the switch has been off for a while ([`WHOLE_OFF`]).
    pub(crate) fn start() -> Owed {
        Owed(on() || WHOLE_OFF.load(Ordering::Relaxed) < OFF_FOR)
    }

    #[inline]
    pub(crate) fn any(self) -> bool {
        self.0
    }

    /// The barrier to record for `b`. `read_next`: the next command reads
    /// indirect arguments (or may, out of the recorder's sight).
    #[inline]
    pub(crate) fn barrier(&mut self, on: bool, b: Dep, read_next: bool, f: Feats) -> Dep {
        let (mut ss, sa, mut ds, mut da) = b;
        let named = da.contains(A::INDIRECT_COMMAND_READ);
        let shows = reaches(ds) && (named || da.contains(A::MEMORY_READ));
        if read_next {
            if self.0 {
                // It pays the older debts too: chained after them, and
                // reaching the read whatever it asked for itself.
                if !ss.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS) {
                    ss |= S::DRAW_INDIRECT;
                }
                if !shows {
                    if !reaches(ds) {
                        ds |= S::DRAW_INDIRECT;
                    }
                    da |= A::INDIRECT_COMMAND_READ;
                }
                self.0 = false;
                count(Count::Whole);
            }
            return (ss, sa, ds, da);
        }
        if !on || !shows || named {
            // It chains after the older barriers: it pays for them too.
            if shows && reaches(ss) {
                self.0 = false;
                if !on {
                    WHOLE_OFF.fetch_add(1, Ordering::Relaxed);
                }
            }
            return b;
        }
        let Some(reads) = reads_for(ds, f) else {
            return b;
        };
        self.0 = true;
        count(Count::Split);
        (
            ss,
            sa,
            ds,
            (da & !A::MEMORY_READ) | (reads & !A::INDIRECT_COMMAND_READ),
        )
    }

    /// The payment to record before an indirect read, if one is owed.
    #[inline]
    pub(crate) fn pay(&mut self) -> Option<Dep> {
        std::mem::take(&mut self.0).then(|| {
            count(Count::Paid);
            PAYMENT
        })
    }
}

/// The pipelines whose passes began with a plain draw and had to end for a
/// payment: 4096 bits by a hash of the handle. Only a hint: a pass that pays
/// for nothing costs one barrier's price, one that does not ends once.
pub(crate) struct Hints([AtomicU64; 64]);

pub(crate) static HINTS: Hints = Hints([const { AtomicU64::new(0) }; 64]);
/// The same for passes that had to end because a clamped call in them needed
/// a new part (`Recorder::split_due`): the next one begins it.
pub(crate) static SPLITS: Hints = Hints([const { AtomicU64::new(0) }; 64]);

impl Hints {
    fn at(pipeline: u64) -> (usize, u64) {
        let h = pipeline.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52;
        ((h >> 6) as usize, 1 << (h & 63))
    }

    #[cfg(test)]
    pub(crate) fn forget(&self) {
        self.0.iter().for_each(|w| w.store(0, Ordering::Relaxed));
    }

    pub(crate) fn learn(&self, pipeline: u64) {
        let (i, bit) = Self::at(pipeline);
        self.0[i].fetch_or(bit, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn has(&self, pipeline: u64) -> bool {
        let (i, bit) = Self::at(pipeline);
        self.0[i].load(Ordering::Relaxed) & bit != 0
    }
}

/// What the 10 s line counts.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Barriers recorded without the indirect read.
    Split,
    /// Barriers recorded whole before an indirect read, paying older debts.
    Whole,
    /// Payments of their own.
    Paid,
    /// Of those, the ones that ended an open pass.
    MidPass,
    /// Indirect calls.
    Calls,
}

static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
pub(crate) fn count(c: Count) {
    COUNTS[c as usize].fetch_add(1, Ordering::Relaxed);
}

/// The drain line's part (counts since the last call).
pub(crate) fn report() -> String {
    let [split, whole, paid, mid_pass, calls] =
        std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    format!(
        "on={} split={split} whole={whole} paid={paid} mid_pass={mid_pass} calls={calls}",
        on()
    )
}

/// 0: the environment decides; 1: off; 2: on.
static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the switch for the in-run A/B (read per barrier; what is owed when it
/// goes off is still paid).
pub fn set_on(on: bool) {
    let was = SET.swap(if on { 2 } else { 1 }, Ordering::Relaxed);
    if was != 1 {
        WHOLE_OFF.store(0, Ordering::Relaxed);
    }
}

/// Whole barriers recorded with the switch off since it was last on. Each
/// pays for everything before it on its queue, so after [`OFF_FOR`] of them
/// (several frames) no command buffer still to run follows one that owes.
static WHOLE_OFF: AtomicU64 = AtomicU64::new(OFF_FOR);
const OFF_FOR: u64 = 10_000;

/// `VICTORY_VK_EXACT_INDIRECT` (on unless `=0`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match SET.load(Ordering::Relaxed) {
        0 => *ON.get_or_init(|| super::env_on("VICTORY_VK_EXACT_INDIRECT")),
        s => s == 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Feats = Feats {
        descriptor_buffer: true,
        accel: true,
        ray_query: true,
    };
    const RW: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());
    /// The title's barrier as the console blocks.
    const BLOCK: Dep = (S::ALL_COMMANDS, A::MEMORY_WRITE, S::ALL_COMMANDS, RW);

    #[test]
    fn vk_cpu_a_block_barrier_keeps_every_read_but_the_indirect_one() {
        let mut o = Owed(false);
        let (ss, sa, ds, da) = o.barrier(true, BLOCK, false, ALL);
        assert_eq!((ss, sa, ds), (BLOCK.0, BLOCK.1, BLOCK.2));
        assert!(o.any());
        for read in [
            A::INDEX_READ,
            A::VERTEX_ATTRIBUTE_READ,
            A::UNIFORM_READ,
            A::SHADER_READ,
            A::INPUT_ATTACHMENT_READ,
            A::COLOR_ATTACHMENT_READ,
            A::DEPTH_STENCIL_ATTACHMENT_READ,
            A::TRANSFER_READ,
            A::DESCRIPTOR_BUFFER_READ_EXT,
            A::ACCELERATION_STRUCTURE_READ_KHR,
            A::MEMORY_WRITE,
        ] {
            assert!(da.contains(read), "{read:?}");
        }
        assert!(!da.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ));
        // The host is no part of `ALL_COMMANDS`.
        assert!(!da.contains(A::HOST_READ));
        let host = (BLOCK.0, BLOCK.1, S::ALL_COMMANDS | S::HOST, RW);
        assert!(o.barrier(true, host, false, ALL).3.contains(A::HOST_READ));
    }

    #[test]
    fn vk_cpu_the_barrier_before_an_indirect_call_pays_what_is_owed() {
        // One that shows indirect reads anyway stays as it is.
        let mut o = Owed(true);
        assert_eq!(o.barrier(true, BLOCK, true, ALL), BLOCK);
        assert!(!o.any());
        assert_eq!(o.pay(), None);
        // One for other stages chains after the older barriers and reaches
        // the read.
        let mut o = Owed(true);
        let b = (
            S::COPY,
            A::TRANSFER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        assert_eq!(
            o.barrier(true, b, true, ALL),
            (
                S::COPY | S::DRAW_INDIRECT,
                A::TRANSFER_WRITE,
                S::COMPUTE_SHADER | S::DRAW_INDIRECT,
                A::SHADER_READ | A::INDIRECT_COMMAND_READ
            )
        );
        assert!(!o.any());
        // With nothing owed it is recorded as asked.
        assert_eq!(o.barrier(true, b, true, ALL), b);
    }

    #[test]
    fn vk_cpu_a_debt_is_paid_once_with_the_switch_off_too() {
        let mut o = Owed(false);
        o.barrier(true, BLOCK, false, ALL);
        // The switch goes off between the barrier and the call.
        let copied = (
            S::COPY,
            A::TRANSFER_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_READ,
        );
        assert_eq!(o.barrier(false, copied, false, ALL), copied);
        assert_eq!(o.pay(), Some(PAYMENT));
        assert_eq!(o.pay(), None);
        // A whole barrier in between pays, if it comes after the first.
        o.barrier(true, BLOCK, false, ALL);
        let clamped = (
            S::COMPUTE_SHADER,
            A::SHADER_WRITE,
            S::DRAW_INDIRECT,
            A::INDIRECT_COMMAND_READ,
        );
        assert_eq!(o.barrier(false, clamped, false, ALL), clamped);
        assert!(o.any());
        assert_eq!(o.barrier(false, BLOCK, false, ALL), BLOCK);
        assert_eq!(o.pay(), None);
    }

    #[test]
    fn vk_cpu_hints_hold_the_pipelines_they_learned() {
        let h = Hints([const { AtomicU64::new(0) }; 64]);
        // Handles as the driver gives them: heap pointers.
        let p = |i: u64| 0x0000_01c4_5a00_0000 + i * 0x140;
        assert!(!h.has(p(0)));
        for i in 0..32 {
            h.learn(p(i));
        }
        assert!((0..32).all(|i| h.has(p(i))));
        let wrong = (32..1032).filter(|&i| h.has(p(i))).count();
        assert!(wrong < 50, "{wrong} of 1000 others");
    }

    #[test]
    fn vk_cpu_barriers_that_name_or_never_reach_the_read_are_left_alone() {
        let mut o = Owed(false);
        for b in [
            // A clamp's records, for the call after it.
            (
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                S::DRAW_INDIRECT,
                A::INDIRECT_COMMAND_READ,
            ),
            (
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::COMPUTE_SHADER | S::COPY,
                RW,
            ),
            // An execution dependency.
            (S::ALL_COMMANDS, A::NONE, S::ALL_COMMANDS, A::NONE),
        ] {
            assert_eq!(o.barrier(true, b, false, ALL), b);
            assert!(!o.any());
        }
        // Reads that can't be named, or stages not known: whole.
        let blind = Feats {
            ray_query: false,
            ..ALL
        };
        assert_eq!(o.barrier(true, BLOCK, false, blind), BLOCK);
        let rt = (
            BLOCK.0,
            BLOCK.1,
            S::DRAW_INDIRECT | S::RAY_TRACING_SHADER_KHR,
            RW,
        );
        assert_eq!(o.barrier(true, rt, false, ALL), rt);
        assert!(!o.any());
    }
}
