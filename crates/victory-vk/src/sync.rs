//! Synchronisation, memory ordering and device loss. **Hard seam: vk-lead
//! only; no swarm package touches this file.**
//!
//! - **Barriers.** The title's D3D12.X barriers (states, UAV, aliasing, and
//!   enhanced barrier groups) become `vkCmdPipelineBarrier2` dependencies
//!   with stage and access masks narrowed from the D3D12 states, never a
//!   blanket `ALL_COMMANDS` (review C5d; host barriers were ~3 ms of card
//!   time on D3D12, L27). The destination side is the exception under
//!   [`console_block_on`] (main 12-13): a barrier with a source scope waits
//!   in every later stage, as the console's `BlockME` does; the source
//!   stays narrow. Buffers are stateless (BDA). A barrier on a home
//!   buffer is a global memory dependency (homes share arenas, L26).
//! - **Images rest in `GENERAL`** (probe Q3: no cost against the optimal
//!   layouts at 4K, compression intact), the swapchain image excepted. An
//!   image goes `UNDEFINED → GENERAL` once, in [`Prelude`], submitted before
//!   any list can name it (review C5c); lists never see `UNDEFINED`.
//! - **Memory ordering.** Class A and C writes become visible with one
//!   host-write → all-commands dependency per submission. The drain, the
//!   fills of newly named pages and the sparse binds come before the first
//!   segment. CPU pushes on mixed pages come before the card's writes.
//! - **Device loss.** [`lost`] collects what the driver can say once
//!   (`VK_EXT_device_fault`, NV checkpoints, our in-flight summary) before
//!   any thread returns `DeviceLost` (run 377 lost its report to a race).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use ash::vk;

/// One title barrier, decoded by the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleBarrier {
    /// A state change of a whole resource or one subresource (D3D12 states).
    Transition {
        image: Option<vk::Image>,
        buffer: Option<vk::Buffer>,
        subresource: u32,
        before: u32,
        after: u32,
    },
    /// UAV: writes before are seen by reads and writes after.
    Uav {
        image: Option<vk::Image>,
        buffer: Option<vk::Buffer>,
    },
    /// Aliasing: `after` takes over memory `before` had.
    Aliasing {
        before: Option<vk::Image>,
        after: Option<vk::Image>,
    },
    /// An enhanced-barrier group or a global barrier: sync and access
    /// before/after as D3D12 flags.
    Global {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    },
}

/// The title's `D3D12_RESOURCE_STATES` bits (D3D12.X; the values are
/// desktop d3d12.h's: GDK `GXDK/gameKit/Include/Scarlett/d3d12_xs.h`,
/// `D3D12_RESOURCE_STATES`). Pinned by `vk_cpu_states_are_the_headers`.
pub mod state {
    pub const COMMON: u32 = 0;
    pub const VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
    pub const INDEX_BUFFER: u32 = 0x2;
    pub const RENDER_TARGET: u32 = 0x4;
    pub const UNORDERED_ACCESS: u32 = 0x8;
    pub const DEPTH_WRITE: u32 = 0x10;
    pub const DEPTH_READ: u32 = 0x20;
    pub const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    pub const PIXEL_SHADER_RESOURCE: u32 = 0x80;
    pub const STREAM_OUT: u32 = 0x100;
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const PRESENT: u32 = 0x10_0000;
    pub const RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x40_0000;
    pub const SHADING_RATE_SOURCE: u32 = 0x100_0000;
}

/// The title's enhanced-barrier sync bits, `D3D12_BARRIER_SYNC` (GDK
/// `GXDK/gameKit/Include/Scarlett/d3d12_xs.h`). Pinned by
/// `vk_cpu_enhanced_barrier_bits_are_the_headers`.
pub mod barrier_sync {
    pub const NONE: u32 = 0x0;
    pub const ALL: u32 = 0x1;
    pub const DRAW: u32 = 0x2;
    pub const INDEX_INPUT: u32 = 0x4;
    pub const VERTEX_SHADING: u32 = 0x8;
    pub const PIXEL_SHADING: u32 = 0x10;
    pub const DEPTH_STENCIL: u32 = 0x20;
    pub const RENDER_TARGET: u32 = 0x40;
    pub const COMPUTE_SHADING: u32 = 0x80;
    pub const RAYTRACING: u32 = 0x100;
    pub const COPY: u32 = 0x200;
    pub const RESOLVE: u32 = 0x400;
    /// Also `PREDICATION`.
    pub const EXECUTE_INDIRECT: u32 = 0x800;
    pub const ALL_SHADING: u32 = 0x1000;
    pub const NON_PIXEL_SHADING: u32 = 0x2000;
    pub const EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO: u32 = 0x4000;
    pub const CLEAR_UNORDERED_ACCESS_VIEW: u32 = 0x8000;
    pub const VIDEO_DECODE: u32 = 0x10_0000;
    pub const VIDEO_PROCESS: u32 = 0x20_0000;
    pub const VIDEO_ENCODE: u32 = 0x40_0000;
    pub const BUILD_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x80_0000;
    pub const COPY_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x100_0000;
    pub const SPLIT: u32 = 0x8000_0000;
}

/// The title's enhanced-barrier access bits, `D3D12_BARRIER_ACCESS` (same
/// header). Pinned by `vk_cpu_enhanced_barrier_bits_are_the_headers`.
pub mod barrier_access {
    pub const COMMON: u32 = 0;
    pub const VERTEX_BUFFER: u32 = 0x1;
    pub const CONSTANT_BUFFER: u32 = 0x2;
    pub const INDEX_BUFFER: u32 = 0x4;
    pub const RENDER_TARGET: u32 = 0x8;
    pub const UNORDERED_ACCESS: u32 = 0x10;
    pub const DEPTH_STENCIL_WRITE: u32 = 0x20;
    pub const DEPTH_STENCIL_READ: u32 = 0x40;
    pub const SHADER_RESOURCE: u32 = 0x80;
    pub const STREAM_OUTPUT: u32 = 0x100;
    /// Also `PREDICATION`.
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const RAYTRACING_ACCELERATION_STRUCTURE_READ: u32 = 0x4000;
    pub const RAYTRACING_ACCELERATION_STRUCTURE_WRITE: u32 = 0x8000;
    pub const SHADING_RATE_SOURCE: u32 = 0x1_0000;
    pub const VIDEO_DECODE_READ: u32 = 0x2_0000;
    pub const VIDEO_DECODE_WRITE: u32 = 0x4_0000;
    pub const VIDEO_PROCESS_READ: u32 = 0x8_0000;
    pub const VIDEO_PROCESS_WRITE: u32 = 0x10_0000;
    pub const VIDEO_ENCODE_READ: u32 = 0x20_0000;
    pub const VIDEO_ENCODE_WRITE: u32 = 0x40_0000;
    pub const NO_ACCESS: u32 = 0x8000_0000;
}

/// Every shader stage a barrier can name without a feature check (mesh and
/// task are inside `PRE_RASTERIZATION_SHADERS`).
const SHADERS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
);

/// The stages and accesses of a D3D12 state: the reads and writes it
/// allows. `COMMON` (and anything unknown) is every stage, every access.
/// [`state_scope_fenced`] under [`clear_fence_on`].
pub fn state_scope(s: u32) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    state_scope_fenced(s, clear_fence_on())
}

/// [`state_scope`] with [`clear_fence_on`] given: `fence`, a render target
/// is also written by clears (`vkCmdClearColorImage`, as a depth target
/// is), so a barrier from or to it orders and makes visible those too.
pub fn state_scope_fenced(s: u32, fence: bool) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if s == state::COMMON || s == state::PRESENT {
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    let mut st = S::NONE;
    let mut ac = A::NONE;
    let mut rest = s;
    let mut on = |bit: u32, stages: S, access: A| {
        if s & bit != 0 {
            st |= stages;
            ac |= access;
            rest &= !bit;
        }
    };
    on(
        state::VERTEX_AND_CONSTANT_BUFFER,
        S::VERTEX_ATTRIBUTE_INPUT | SHADERS,
        A::VERTEX_ATTRIBUTE_READ | A::UNIFORM_READ | A::SHADER_READ,
    );
    on(state::INDEX_BUFFER, S::INDEX_INPUT, A::INDEX_READ);
    if fence {
        on(
            state::RENDER_TARGET,
            S::COLOR_ATTACHMENT_OUTPUT | S::CLEAR,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
        );
    } else {
        on(
            state::RENDER_TARGET,
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        );
    }
    on(
        state::UNORDERED_ACCESS,
        SHADERS | S::CLEAR,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_WRITE,
    );
    on(
        state::DEPTH_WRITE,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | S::CLEAR,
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
    );
    on(
        state::DEPTH_READ,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        A::DEPTH_STENCIL_ATTACHMENT_READ,
    );
    on(
        state::NON_PIXEL_SHADER_RESOURCE,
        S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER,
        A::SHADER_READ,
    );
    on(
        state::PIXEL_SHADER_RESOURCE,
        S::FRAGMENT_SHADER,
        A::SHADER_READ,
    );
    on(
        state::INDIRECT_ARGUMENT,
        S::DRAW_INDIRECT | S::COMPUTE_SHADER,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ,
    );
    on(state::COPY_DEST, S::COPY | S::CLEAR, A::TRANSFER_WRITE);
    on(state::COPY_SOURCE, S::COPY, A::TRANSFER_READ);
    // Resolves are copies or compute (formats the card can't resolve).
    on(
        state::RESOLVE_DEST,
        S::RESOLVE | S::COPY | S::COMPUTE_SHADER,
        A::TRANSFER_WRITE | A::SHADER_WRITE,
    );
    on(
        state::RESOLVE_SOURCE,
        S::RESOLVE | S::COPY | S::COMPUTE_SHADER,
        A::TRANSFER_READ | A::SHADER_READ,
    );
    on(
        state::RAYTRACING_ACCELERATION_STRUCTURE,
        S::ACCELERATION_STRUCTURE_BUILD_KHR | SHADERS,
        A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR,
    );
    on(
        state::SHADING_RATE_SOURCE,
        S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
        A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR,
    );
    if rest != 0 {
        // STREAM_OUT, video and unknown bits: not narrowed.
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    (st, ac)
}

/// The write accesses in `a` (only writes need making available).
fn writes(a: vk::AccessFlags2) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    a & (A::SHADER_WRITE
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_WRITE
        | A::MEMORY_WRITE
        | A::ACCELERATION_STRUCTURE_WRITE_KHR)
}

/// On unless `VICTORY_VK_GLOBAL_SHADER_WRITES=0` (main 12-12): an
/// enhanced barrier whose before-scope has shader stages and whose access
/// after is a shader read and write (a UAV) makes earlier shader writes
/// available and visible,
/// whatever its `access_before` (see [`Tracker::dependency`]). Tests see it
/// on.
pub fn global_shader_writes_on() -> bool {
    if cfg!(test) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_VK_GLOBAL_SHADER_WRITES").as_deref() != Ok("0");
        tracing::info!(on, "vk VICTORY_VK_GLOBAL_SHADER_WRITES (enhanced barriers make earlier shader writes visible)");
        on
    })
}

/// [`console_block_on`]'s state: not read yet, off, on.
const CONSOLE_BLOCK_UNREAD: u8 = 2;
static CONSOLE_BLOCK: AtomicU8 = AtomicU8::new(CONSOLE_BLOCK_UNREAD);

/// On unless `VICTORY_VK_CONSOLE_BLOCK=0` (main 12-13): barriers block as
/// the console's do. On Xbox (GDK `enhanced-barriers.md`) every barrier
/// whose `SyncBefore` is not `NONE` drains its source stages and blocks the
/// micro engine (`BlockME`: *all* later work waits), flushing and
/// invalidating the shader caches. So in [`Tracker::dependency`] such a
/// barrier waits in every later stage (`ALL_COMMANDS`), makes its writes
/// visible to every access, and a release half (`SyncAfter` `NONE`) is
/// still an execution dependency (the next writer waits for the readers);
/// read-to-read barriers stay no-ops (1.7 ms p50, runs 2210/2212). Off is
/// the old narrowed mapping. Flippable by bench lap
/// (`VICTORY_BENCH_AB=VICTORY_VK_CONSOLE_BLOCK`, [`set_console_block`]).
/// Tests see it on.
#[inline]
pub fn console_block_on() -> bool {
    if cfg!(test) {
        return true;
    }
    match CONSOLE_BLOCK.load(Ordering::Relaxed) {
        CONSOLE_BLOCK_UNREAD => {
            let on = std::env::var("VICTORY_VK_CONSOLE_BLOCK").as_deref() != Ok("0");
            if CONSOLE_BLOCK
                .compare_exchange(
                    CONSOLE_BLOCK_UNREAD,
                    u8::from(on),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                tracing::info!(
                    on,
                    "vk VICTORY_VK_CONSOLE_BLOCK (barriers block all later work, as the console's BlockME)"
                );
            }
            CONSOLE_BLOCK.load(Ordering::Relaxed) == 1
        }
        v => v == 1,
    }
}

/// The bench A/B's value for [`console_block_on`] (victory-gpu's `ab.rs`).
pub fn set_console_block(on: bool) {
    CONSOLE_BLOCK.store(u8::from(on), Ordering::Relaxed);
}

/// [`console_block_narrow_on`]'s state: not read yet, off, on.
static CONSOLE_BLOCK_NARROW: AtomicU8 = AtomicU8::new(CONSOLE_BLOCK_UNREAD);

/// On unless `VICTORY_VK_CONSOLE_BLOCK_NARROW=0`: with [`console_block_on`],
/// keep `CONSOLE_FLUSH` and `dst = ALL_COMMANDS` for release halves
/// (`SyncAfter == NONE`), `COMMON`/`ALL`, and `Aliasing`, while honoring
/// explicit narrow `dst` stages on `Global` and `Transition` barriers.
#[inline]
pub fn console_block_narrow_on() -> bool {
    if cfg!(test) {
        return false;
    }
    match CONSOLE_BLOCK_NARROW.load(Ordering::Relaxed) {
        CONSOLE_BLOCK_UNREAD => {
            let on = std::env::var("VICTORY_VK_CONSOLE_BLOCK_NARROW").as_deref() != Ok("0");
            if CONSOLE_BLOCK_NARROW
                .compare_exchange(
                    CONSOLE_BLOCK_UNREAD,
                    u8::from(on),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                tracing::info!(
                    on,
                    "vk VICTORY_VK_CONSOLE_BLOCK_NARROW (narrow dst on explicit Global/Transition barriers)"
                );
            }
            CONSOLE_BLOCK_NARROW.load(Ordering::Relaxed) == 1
        }
        v => v == 1,
    }
}

/// The bench A/B's value for [`console_block_narrow_on`].
pub fn set_console_block_narrow(on: bool) {
    CONSOLE_BLOCK_NARROW.store(u8::from(on), Ordering::Relaxed);
}

/// [`console_flush_on`]'s state: not read yet, off, on.
static CONSOLE_FLUSH: AtomicU8 = AtomicU8::new(CONSOLE_BLOCK_UNREAD);

/// On unless `VICTORY_VK_CONSOLE_FLUSH=0` (main 12-13, Objective 1): with
/// [`console_block_on`], barriers also flush the shader caches as the
/// console's `BlockME` does. Run 2262: fencing six tiling/classification
/// compute programs removed Mission 1's horizontal bars, which
/// `CONSOLE_BLOCK` alone did not; a console barrier with a `SyncBefore`
/// writes back and drops the shader caches *whatever its accesses say*
/// (read to read, `NO_ACCESS`, a release half, SRV -> indirect argument).
/// So [`Tracker::dependency_dirty`] makes such a barrier a memory
/// dependency (`SHADER_WRITE` -> every access) when shader writes are
/// outstanding in its source stages: a compute dispatch, or a draw whose
/// pipeline writes storage (`Pipeline::uav_writes`), since the last
/// barrier that covered them ([`shader_writes_covered`]). Graphics passes
/// without UAVs never dirty, so their read-to-read barriers stay no-ops.
/// Also gated by it, so off is exactly the `7312aa646` mapping: an
/// `ALL_COMMANDS`/`ALL_GRAPHICS` source counts as shader stages for the
/// shader-writes rule, and a UAV barrier under `block` waits in and is
/// seen by every stage (copies and clears too). Flippable by bench lap
/// (`VICTORY_BENCH_AB=VICTORY_VK_CONSOLE_FLUSH`, [`set_console_flush`]).
/// Tests see it on.
#[inline]
pub fn console_flush_on() -> bool {
    if cfg!(test) {
        return true;
    }
    match CONSOLE_FLUSH.load(Ordering::Relaxed) {
        CONSOLE_BLOCK_UNREAD => {
            let on = std::env::var("VICTORY_VK_CONSOLE_FLUSH").as_deref() != Ok("0");
            if CONSOLE_FLUSH
                .compare_exchange(
                    CONSOLE_BLOCK_UNREAD,
                    u8::from(on),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                tracing::info!(
                    on,
                    "vk VICTORY_VK_CONSOLE_FLUSH (barriers flush outstanding shader writes, as the console's BlockME)"
                );
            }
            CONSOLE_FLUSH.load(Ordering::Relaxed) == 1
        }
        v => v == 1,
    }
}

/// The bench A/B's value for [`console_flush_on`] (victory-gpu's `ab.rs`).
pub fn set_console_flush(on: bool) {
    CONSOLE_FLUSH.store(u8::from(on), Ordering::Relaxed);
}

/// [`clear_fence_on`]'s state: not read yet, off, on.
static CLEAR_FENCE: AtomicU8 = AtomicU8::new(CONSOLE_BLOCK_UNREAD);

/// On unless `VICTORY_VK_CLEAR_FENCE=0` (main 12-13, Objective 1): clears
/// are ordered for what follows. Runs 2268/2279/2280: a deferred clear
/// recorded outside a pass (`vkCmdClearColorImage`, or a pass of its own)
/// was followed by a `LOAD` pass, a dispatch, or a render-target barrier
/// that could not name the `CLEAR` stage, with no barrier in between, so
/// readers of an alias-pool target saw the previous owner's bytes (the
/// 16 px green/magenta/black bars). With it, the recorder queues a barrier
/// after every clear it records outside the title's pass (the clear's
/// stages and writes -> every later stage and access; it merges with a
/// title barrier that follows), a `RENDER_TARGET` state or access also
/// names clears ([`state_scope_fenced`], [`access_scope_fenced`]), and the
/// console's colour/depth drain waits for transfers ([`eop_drain`]). Off is
/// the `dbebdf3f7` mapping. Flippable by bench lap
/// (`VICTORY_BENCH_AB=VICTORY_VK_CLEAR_FENCE`, [`set_clear_fence`]).
/// Tests see it on.
#[inline]
pub fn clear_fence_on() -> bool {
    if cfg!(test) {
        return true;
    }
    match CLEAR_FENCE.load(Ordering::Relaxed) {
        CONSOLE_BLOCK_UNREAD => {
            let on = std::env::var("VICTORY_VK_CLEAR_FENCE").as_deref() != Ok("0");
            if CLEAR_FENCE
                .compare_exchange(
                    CONSOLE_BLOCK_UNREAD,
                    u8::from(on),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                tracing::info!(
                    on,
                    "vk VICTORY_VK_CLEAR_FENCE (clears outside a pass are fenced for what follows)"
                );
            }
            CLEAR_FENCE.load(Ordering::Relaxed) == 1
        }
        v => v == 1,
    }
}

/// The bench A/B's value for [`clear_fence_on`] (victory-gpu's `ab.rs`).
pub fn set_clear_fence(on: bool) {
    CLEAR_FENCE.store(u8::from(on), Ordering::Relaxed);
}

/// The barrier after clears recorded outside the title's pass
/// ([`clear_fence_on`]), from their source scope `(ss, sa)`
/// ([`clear_src`]): every later stage waits and sees the writes.
pub fn post_clear_dep(
    (ss, sa): (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    (
        ss,
        sa,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    )
}

/// The source scope of one clear the recorder records outside the title's
/// pass: an image clear (`vkCmdClearColorImage` /
/// `vkCmdClearDepthStencilImage`) is the `CLEAR` stage's transfer write;
/// `vkCmdClearAttachments` in a pass of its own (`mini_pass`) is the
/// attachment's write (colour output, or the fragment tests for depth).
pub fn clear_src(depth: bool, mini_pass: bool) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    match (mini_pass, depth) {
        (false, _) => (S::CLEAR, A::TRANSFER_WRITE),
        (true, false) => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
        (true, true) => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
    }
}

/// Outstanding shader writes ([`Tracker::dependency_dirty`]): a compute
/// dispatch since the last barrier that covered compute writes.
pub const DIRTY_COMPUTE: u8 = 1;
/// A draw whose pipeline writes storage (`Pipeline::uav_writes`) since the
/// last barrier that covered graphics shader writes.
pub const DIRTY_GFX_UAV: u8 = 2;
/// A command list's outstanding shader writes when it begins: the console
/// does not flush at `ExecuteCommandLists` boundaries (GDK
/// `enhanced-barriers.md`), so the lists before it may have left any. A
/// sourced barrier at the head of a list (read to read, `NO_ACCESS`, a
/// release half) flushes them, as on the console.
pub const LIST_START_DIRTY: u8 = DIRTY_COMPUTE | DIRTY_GFX_UAV;

/// The source stages that cover compute shader writes.
const COMPUTE_COVER: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
);

/// The source stages that cover graphics shader writes.
const GFX_COVER: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags2::GEOMETRY_SHADER.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw()
        | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
);

/// The source stages a barrier must name for the shader-writes rules: the
/// shader stages, and (under [`console_flush_on`]) the stage sets that
/// contain them.
const SHADER_COVER: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    SHADERS.as_raw()
        | vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw()
        | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw(),
);

/// The [`DIRTY_COMPUTE`]/[`DIRTY_GFX_UAV`] bits of `dirty` whose writes a
/// barrier from source stages `s0` waits for.
fn dirty_in(dirty: u8, s0: vk::PipelineStageFlags2) -> u8 {
    let mut out = 0;
    if dirty & DIRTY_COMPUTE != 0 && s0.intersects(COMPUTE_COVER) {
        out |= DIRTY_COMPUTE;
    }
    if dirty & DIRTY_GFX_UAV != 0 && s0.intersects(GFX_COVER) {
        out |= DIRTY_GFX_UAV;
    }
    out
}

/// The console's end-of-pipe drains (GDK `enhanced-barriers.md`, caches
/// whitepaper), under [`console_block_on`] and [`console_flush_on`]: a
/// source scope on render targets or depth ("Drain CB" / "Drain DB") waits
/// for all earlier compute and graphics shader work, and one on copies
/// drains compute and pixel shaders. Widens source stages `s0` to match, so
/// outstanding shader writes ([`dirty_in`]) are drained and flushed too.
/// With `fence` ([`clear_fence_on`]) the render-target and depth drains
/// also wait for transfers: our clears of those targets
/// (`vkCmdClearColorImage`) run there.
fn eop_drain(s0: vk::PipelineStageFlags2, fence: bool) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    let mut out = s0;
    if s0.intersects(S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS)
    {
        out |= S::COMPUTE_SHADER | S::FRAGMENT_SHADER | S::PRE_RASTERIZATION_SHADERS;
        if fence {
            out |= S::ALL_TRANSFER;
        }
    }
    if s0.intersects(S::COPY | S::ALL_TRANSFER) {
        out |= S::COMPUTE_SHADER | S::FRAGMENT_SHADER;
    }
    out
}

/// The dirty bits an emitted barrier `(ss, sa) -> ...` makes clean: its
/// source covers the stages and makes shader (or all) writes available.
pub fn shader_writes_covered(ss: vk::PipelineStageFlags2, sa: vk::AccessFlags2) -> u8 {
    use vk::AccessFlags2 as A;
    if !sa.intersects(A::SHADER_WRITE | A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE) {
        return 0;
    }
    dirty_in(DIRTY_COMPUTE | DIRTY_GFX_UAV, ss)
}

/// The stages of an enhanced barrier's sync bits. Ray tracing, video and
/// unknown bits, and `SPLIT` (one half of a split barrier: waited for in
/// full), are every stage; `NONE` is none.
pub fn sync_scope(sync: u32) -> vk::PipelineStageFlags2 {
    use barrier_sync as B;
    use vk::PipelineStageFlags2 as S;
    let mut st = S::NONE;
    let mut rest = sync;
    let mut on = |bit: u32, stages: S| {
        if sync & bit != 0 {
            st |= stages;
            rest &= !bit;
        }
    };
    on(B::ALL, S::ALL_COMMANDS);
    on(B::DRAW, S::ALL_GRAPHICS);
    on(B::INDEX_INPUT, S::INDEX_INPUT);
    on(B::VERTEX_SHADING, S::PRE_RASTERIZATION_SHADERS);
    on(B::PIXEL_SHADING, S::FRAGMENT_SHADER);
    on(
        B::DEPTH_STENCIL,
        S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
    );
    on(B::RENDER_TARGET, S::COLOR_ATTACHMENT_OUTPUT);
    on(B::COMPUTE_SHADING, S::COMPUTE_SHADER);
    on(B::COPY, S::COPY);
    // Resolves are copies or compute (as `state_scope`).
    on(B::RESOLVE, S::RESOLVE | S::COPY | S::COMPUTE_SHADER);
    // The indirect clamp reads the arguments in a compute shader.
    on(B::EXECUTE_INDIRECT, S::DRAW_INDIRECT | S::COMPUTE_SHADER);
    on(B::ALL_SHADING, SHADERS);
    on(
        B::NON_PIXEL_SHADING,
        S::PRE_RASTERIZATION_SHADERS | S::COMPUTE_SHADER,
    );
    // UAV clears are fills or compute.
    on(B::CLEAR_UNORDERED_ACCESS_VIEW, S::CLEAR | S::COMPUTE_SHADER);
    if rest != 0 {
        return S::ALL_COMMANDS;
    }
    st
}

/// The accesses of an enhanced barrier's access bits. `COMMON` is every
/// access; `NO_ACCESS` none (a sync-only barrier). Ray tracing, shading
/// rate, video and unknown bits are the generic memory accesses (no
/// feature-gated flags). [`access_scope_fenced`] under [`clear_fence_on`].
pub fn access_scope(access: u32) -> vk::AccessFlags2 {
    access_scope_fenced(access, clear_fence_on())
}

/// [`access_scope`] with [`clear_fence_on`] given: `fence`, a render
/// target's access also covers our clears of it (`TRANSFER_WRITE`, as
/// depth and UAV accesses do).
pub fn access_scope_fenced(access: u32, fence: bool) -> vk::AccessFlags2 {
    use barrier_access as B;
    use vk::AccessFlags2 as A;
    if access & B::NO_ACCESS != 0 {
        return A::NONE;
    }
    if access == B::COMMON {
        return A::MEMORY_READ | A::MEMORY_WRITE;
    }
    let mut ac = A::NONE;
    let mut rest = access;
    let mut on = |bit: u32, a: A| {
        if access & bit != 0 {
            ac |= a;
            rest &= !bit;
        }
    };
    on(B::VERTEX_BUFFER, A::VERTEX_ATTRIBUTE_READ | A::SHADER_READ);
    on(B::CONSTANT_BUFFER, A::UNIFORM_READ | A::SHADER_READ);
    on(B::INDEX_BUFFER, A::INDEX_READ);
    on(
        B::RENDER_TARGET,
        if fence {
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_WRITE
        } else {
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE
        },
    );
    on(
        B::UNORDERED_ACCESS,
        A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_WRITE,
    );
    on(
        B::DEPTH_STENCIL_WRITE,
        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::TRANSFER_WRITE,
    );
    on(B::DEPTH_STENCIL_READ, A::DEPTH_STENCIL_ATTACHMENT_READ);
    on(B::SHADER_RESOURCE, A::SHADER_READ);
    on(
        B::INDIRECT_ARGUMENT,
        A::INDIRECT_COMMAND_READ | A::SHADER_READ,
    );
    on(B::COPY_DEST, A::TRANSFER_WRITE);
    on(B::COPY_SOURCE, A::TRANSFER_READ);
    on(B::RESOLVE_DEST, A::TRANSFER_WRITE | A::SHADER_WRITE);
    on(B::RESOLVE_SOURCE, A::TRANSFER_READ | A::SHADER_READ);
    on(B::RAYTRACING_ACCELERATION_STRUCTURE_READ, A::MEMORY_READ);
    on(B::RAYTRACING_ACCELERATION_STRUCTURE_WRITE, A::MEMORY_WRITE);
    on(B::SHADING_RATE_SOURCE, A::MEMORY_READ);
    if rest != 0 {
        ac |= A::MEMORY_READ | A::MEMORY_WRITE;
    }
    ac
}

/// `stages` widened so that every access in `access` has a stage that
/// performs it. A barrier naming an access that none of its stages makes is
/// invalid (VUID `VkMemoryBarrier2-srcAccessMask-03900` and its siblings),
/// so a title barrier whose sync and access disagree gets the access's
/// stages added.
fn support(stages: vk::PipelineStageFlags2, access: vk::AccessFlags2) -> vk::PipelineStageFlags2 {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    if access.is_empty() || stages.contains(S::ALL_COMMANDS) {
        return stages;
    }
    let groups = [
        (A::VERTEX_ATTRIBUTE_READ, S::VERTEX_ATTRIBUTE_INPUT),
        (A::INDEX_READ, S::INDEX_INPUT),
        (A::UNIFORM_READ | A::SHADER_READ | A::SHADER_WRITE, SHADERS),
        (
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            S::COLOR_ATTACHMENT_OUTPUT,
        ),
        (
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
        ),
        (A::INDIRECT_COMMAND_READ, S::DRAW_INDIRECT),
        (A::TRANSFER_READ | A::TRANSFER_WRITE, S::ALL_TRANSFER),
    ];
    let mut out = stages;
    for (a, st) in groups {
        if access.intersects(a) && !stages.intersects(st) {
            out |= st;
        }
    }
    if out.is_empty() {
        // Only generic memory accesses and no stage: every stage.
        out = S::ALL_COMMANDS;
    }
    out
}

/// Per-list dependency tracking (which stages last wrote, for narrow masks).
///
/// Task 3 (12-02): every barrier of one call becomes one global
/// `VkMemoryBarrier2`, its source the union of the `before` states' writes
/// and its destination the union of the `after` states. Images rest in
/// `GENERAL`, so there are no layout changes; buffers are stateless. Narrowed
/// from the D3D12 states ([`state_scope`]); a UAV barrier is shader writes
/// to shader reads and writes; enhanced (`Global`) barriers map their sync
/// and access bits ([`sync_scope`], [`access_scope`]); aliasing is a full
/// barrier. Writes after reads get an execution dependency (12-02 fix: a
/// read-to-write transition used to record nothing).
#[derive(Debug, Default)]
pub struct Tracker {
    /// Barriers recorded (for the list's counters).
    pub recorded: u32,
}

impl Tracker {
    pub fn new() -> Tracker {
        Tracker::default()
    }

    /// The dependency `b` needs: (source stages, source writes,
    /// destination stages, destination accesses). `None` when it needs none
    /// (a read-to-read transition). [`Self::dependency_with`] under
    /// [`console_block_on`].
    pub fn dependency(
        b: &[ConsoleBarrier],
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        Tracker::dependency_with(b, console_block_on())
    }

    /// [`Self::dependency`] with [`console_block_on`] given: `block`, a
    /// barrier with a source scope blocks every later stage and makes its
    /// writes visible to every access, as the console's `BlockME` does.
    pub fn dependency_with(
        b: &[ConsoleBarrier],
        block: bool,
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        Tracker::dependency_dirty(b, block, false, 0)
    }

    /// [`Self::dependency_with`] with [`console_flush_on`] given (`flush`)
    /// and the recorder's outstanding shader writes (`dirty`,
    /// [`DIRTY_COMPUTE`] | [`DIRTY_GFX_UAV`]). With `block` and `flush`,
    /// a barrier with a source scope (a legacy transition, or an enhanced
    /// one whose `SyncBefore` is not `NONE`) whose source stages cover
    /// outstanding writes makes shader writes available and visible to
    /// every access, whatever its accesses (the console's shader-cache
    /// flush). `flush` false is exactly [`Self::dependency_with`].
    /// [`Self::dependency_fenced`] under [`clear_fence_on`].
    pub fn dependency_dirty(
        b: &[ConsoleBarrier],
        block: bool,
        flush: bool,
        dirty: u8,
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        Tracker::dependency_fenced(b, block, flush, dirty, clear_fence_on())
    }

    /// [`Self::dependency_dirty`] with [`clear_fence_on`] given: `fence`,
    /// render-target states and accesses name our clears of them
    /// ([`state_scope_fenced`], [`access_scope_fenced`]) and the console's
    /// colour/depth drain waits for transfers ([`eop_drain`]).
    pub fn dependency_fenced(
        b: &[ConsoleBarrier],
        block: bool,
        flush: bool,
        dirty: u8,
        fence: bool,
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        Tracker::dependency_fenced_narrow(b, block, flush, dirty, fence, console_block_narrow_on())
    }

    /// [`Self::dependency_fenced`] with [`console_block_narrow_on`] given
    /// (`narrow`): when `block && narrow`, explicit `Transition` and `Global`
    /// barriers with a specific `after` / `sync_after` (not `COMMON`, `ALL`,
    /// or `NONE`) honor their narrow `dst_stage_mask` (unioned with
    /// `DRAW_INDIRECT` for indirect-arg safety) instead of forcing
    /// `ALL_COMMANDS`. Release halves, `COMMON`/`ALL`, and `Aliasing` keep
    /// `dst = ALL_COMMANDS`.
    pub fn dependency_fenced_narrow(
        b: &[ConsoleBarrier],
        block: bool,
        flush: bool,
        dirty: u8,
        fence: bool,
        narrow: bool,
    ) -> Option<(
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    )> {
        use vk::AccessFlags2 as A;
        // The console's shader-cache flush on a barrier with a source scope.
        let flush_dirty = block && flush && dirty != 0;
        // Before Objective 1, only the shader stages themselves counted for
        // the shader-writes rule (an `ALL`/`DRAW` sync is ALL_COMMANDS /
        // ALL_GRAPHICS, which missed it).
        let shader_cover = if flush { SHADER_COVER } else { SHADERS };
        use vk::PipelineStageFlags2 as S;
        let (mut ss, mut sa, mut ds, mut da) = (S::NONE, A::NONE, S::NONE, A::NONE);
        let mut exec = false;
        for x in b {
            // (source stages, source writes, destination stages,
            // destination accesses, the accesses after as the title gave
            // them: their writes wait for the reads before).
            let (s0, a0, s1, a1, a1_title) = match *x {
                ConsoleBarrier::Transition { before, after, .. } => {
                    let (s0, a0) = state_scope_fenced(before, fence);
                    let (s1, a1) = state_scope_fenced(after, fence);
                    // The console's EOP drains (render target, depth, copy
                    // states) wait for earlier shader work too.
                    let s0 = if block && flush {
                        eop_drain(s0, fence)
                    } else {
                        s0
                    };
                    let mut a0 = writes(a0);
                    if flush_dirty && dirty_in(dirty, s0) != 0 {
                        // Outstanding shader writes in the source stages:
                        // the console's BlockME flushes them (`dirty_in`
                        // means `s0` has a shader stage for the access).
                        a0 |= A::SHADER_WRITE;
                    }
                    if block {
                        // Legacy transitions are enhanced barriers on the
                        // console (`SyncBefore` from the state before): the
                        // same block. Read to read stays nothing (no writes
                        // before, none after: no dependency below).
                        let a1x = if a0.is_empty() {
                            a1
                        } else {
                            A::MEMORY_READ | A::MEMORY_WRITE
                        };
                        let dst = if narrow
                            && after != state::COMMON
                            && !s1.is_empty()
                            && !s1.contains(S::ALL_COMMANDS)
                        {
                            s1 | S::DRAW_INDIRECT
                        } else {
                            S::ALL_COMMANDS
                        };
                        (s0, a0, dst, a1x, a1)
                    } else {
                        (s0, a0, s1, a1, a1)
                    }
                }
                ConsoleBarrier::Uav { .. } if block && flush => {
                    // The console's BlockME: copies and clears wait too, and
                    // every access after sees the writes (an indirect
                    // argument, a copy source, a vertex fetch).
                    let a1 = A::MEMORY_READ | A::MEMORY_WRITE;
                    (
                        SHADERS | S::CLEAR | S::ALL_TRANSFER,
                        A::SHADER_WRITE | A::TRANSFER_WRITE,
                        S::ALL_COMMANDS,
                        a1,
                        a1,
                    )
                }
                ConsoleBarrier::Uav { .. } => {
                    let a1 = A::SHADER_READ
                        | A::SHADER_WRITE
                        | A::TRANSFER_WRITE
                        | A::INDIRECT_COMMAND_READ;
                    (
                        SHADERS | S::CLEAR,
                        A::SHADER_WRITE | A::TRANSFER_WRITE,
                        SHADERS | S::CLEAR | S::DRAW_INDIRECT,
                        a1,
                        a1,
                    )
                }
                ConsoleBarrier::Aliasing { .. } => (
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::ALL_COMMANDS,
                    A::MEMORY_READ | A::MEMORY_WRITE,
                    A::MEMORY_READ | A::MEMORY_WRITE,
                ),
                ConsoleBarrier::Global {
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                } => {
                    let a0 = access_scope_fenced(access_before, fence);
                    let a1 = access_scope_fenced(access_after, fence);
                    // A sync-only barrier (no access on either side) still orders the work.
                    // A pure read-to-read enhanced barrier (no writes before or after) is a
                    // no-op, matching `Transition`.
                    if a0.is_empty()
                        && a1.is_empty()
                        && sync_before != barrier_sync::NONE
                        && sync_after != barrier_sync::NONE
                    {
                        exec = true;
                    }
                    let s0_title = support(sync_scope(sync_before), a0);
                    // The console's EOP drains (`SYNC_RENDER_TARGET`,
                    // `SYNC_DEPTH_STENCIL`, `SYNC_COPY`) wait for earlier
                    // shader work too, so outstanding writes there drain.
                    let s0 = if block && flush && sync_before != barrier_sync::NONE {
                        eop_drain(s0_title, fence)
                    } else {
                        s0_title
                    };
                    // The console's shader writes reach the coherent L2
                    // whatever `access_before` says, and an enhanced
                    // barrier with an access after drops the shader caches
                    // for it: a later read sees every earlier shader write
                    // in the sync scope. The title leans on that (main
                    // 12-12: its exposure histogram is filled by atomics,
                    // then read after a SHADER_RESOURCE -> UNORDERED_ACCESS
                    // barrier; as an execution dependency only, the read
                    // hit stale cached zeros on ~10% of frames, the DLSS
                    // brightness flash). So such a barrier makes shader
                    // writes available too (`global_shader_writes_on`), when
                    // what follows reads and writes in shaders (a UAV): a
                    // barrier that orders the work already (writes after),
                    // made a memory dependency. Not for reads after only:
                    // those were no barrier at all (read to read), and
                    // making them one cost ~1.7 ms p50 at the house (runs
                    // 2210/2212 against 2208/2211). The title's own stages
                    // (not the EOP drain's): drained writes are `dirty`'s.
                    let shader_writes = if global_shader_writes_on()
                        && a1.contains(A::SHADER_READ | A::SHADER_WRITE)
                        && s0_title.intersects(shader_cover)
                    {
                        A::SHADER_WRITE
                    } else {
                        A::NONE
                    };
                    // Objective 1: outstanding shader writes in the source
                    // stages are flushed by any barrier with a `SyncBefore`
                    // (read to read, `NO_ACCESS`, a release half too).
                    let dirty_writes = if flush_dirty
                        && sync_before != barrier_sync::NONE
                        && dirty_in(dirty, s0) != 0
                    {
                        A::SHADER_WRITE
                    } else {
                        A::NONE
                    };
                    let w0 = writes(a0) | shader_writes | dirty_writes;
                    if block && sync_before != barrier_sync::NONE {
                        // The console's BlockME (`console_block_on`): the
                        // source stages drain and all later work waits,
                        // whatever `SyncAfter` names (a release half's
                        // `NONE` too: it is not a no-op there, and an
                        // under-declared `SyncAfter`, say COMPUTE for a
                        // pixel or copy consumer, still holds). Writes
                        // become visible to every access (the L0/L1
                        // invalidate). A release half orders the work even
                        // after reads only (the next writer waits for the
                        // readers). Reads to reads with both syncs set stay
                        // nothing (`exec` not set, no writes).
                        if sync_after == barrier_sync::NONE {
                            exec = true;
                        }
                        let a1x = if w0.is_empty() {
                            a1
                        } else {
                            A::MEMORY_READ | A::MEMORY_WRITE
                        };
                        let s1_title = support(sync_scope(sync_after), a1);
                        let dst = if narrow
                            && sync_after != barrier_sync::NONE
                            && sync_after != barrier_sync::ALL
                            && !s1_title.is_empty()
                            && !s1_title.contains(S::ALL_COMMANDS)
                        {
                            s1_title | S::DRAW_INDIRECT
                        } else {
                            S::ALL_COMMANDS
                        };
                        (s0, w0, dst, a1x, a1)
                    } else {
                        (s0, w0, support(sync_scope(sync_after), a1), a1, a1)
                    }
                }
            };
            // Writes after reads (write-after-read): the writes wait for the
            // reads, an execution dependency with nothing to make visible.
            if !writes(a1_title).is_empty() {
                exec = true;
            }
            // A read-only source needs only an execution dependency.
            ss |= s0;
            sa |= a0;
            ds |= s1;
            da |= a1;
        }
        if sa.is_empty() {
            // Reads before: nothing to make available. Reads after a read
            // need no barrier at all (D3D12 read-to-read is a no-op); writes
            // after reads, or a sync-only barrier, need the execution order.
            if !exec || ss.is_empty() || ds.is_empty() {
                return None;
            }
            return Some((ss, A::NONE, ds, A::NONE));
        }
        Some((ss, sa, ds, da))
    }

    /// Whether any of `b` has a source scope: on the console it drains and
    /// blocks (`BlockME`). Legacy transitions, UAV and aliasing barriers
    /// always do; an enhanced one unless its `SyncBefore` is `NONE`.
    pub fn has_source(b: &[ConsoleBarrier]) -> bool {
        b.iter().any(|x| match *x {
            ConsoleBarrier::Global { sync_before, .. } => sync_before != barrier_sync::NONE,
            _ => true,
        })
    }

    /// Records the title's barriers on `cb`.
    pub fn barrier(&mut self, dev: &ash::Device, cb: vk::CommandBuffer, b: &[ConsoleBarrier]) {
        let Some((ss, sa, ds, da)) = Tracker::dependency(b) else {
            return;
        };
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)];
        // SAFETY: `cb` is recording (the caller's contract); the barrier names
        // stages every device has (mesh/task through PRE_RASTERIZATION_SHADERS).
        unsafe {
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb))
        };
        self.recorded += 1;
    }
}

/// The source scope of a creation transition: none for a fresh image of its
/// own memory; for an alias-pool image ([`Prelude::add_aliased_image`]), all
/// earlier work of the queue (the transition may write every tile the image
/// is bound to, and other images' data was there).
fn creation_src(ordered: bool) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if ordered {
        (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        )
    } else {
        (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
    }
}

#[derive(Debug)]
enum PreludeItem {
    Image {
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        zero: bool,
        /// Waits for the queue's earlier work (an alias-pool image).
        ordered: bool,
    },
    BufferZero {
        buffer: vk::Buffer,
        offset: u64,
        len: u64,
    },
}

/// Images made since the last submission: their one `UNDEFINED → GENERAL`
/// transition and zero fill, recorded before the submission's lists.
///
/// Task 3 (12-02): a mutex-guarded list, drained by [`Prelude::record`]. A
/// zeroed image must have a clearable format (not block-compressed: those
/// are filled by their upload). Buffer zero ranges are 4-byte aligned.
#[derive(Debug, Default)]
pub struct Prelude {
    items: std::sync::Mutex<Vec<PreludeItem>>,
}

impl Prelude {
    pub fn add_image(&self, image: vk::Image, aspect: vk::ImageAspectFlags, zero: bool) {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PreludeItem::Image {
                image,
                aspect,
                zero,
                ordered: false,
            });
    }

    /// [`Prelude::add_image`] for an image on the alias pool's tiles (no
    /// zero fill): its `UNDEFINED -> GENERAL` waits for all earlier work on
    /// the queue that records it. A layout transition may write all memory
    /// bound to the image, and other images may hold live data on these
    /// tiles; the plain creation transition (no source scope) could run
    /// concurrently with the work still writing or reading them (alias fix,
    /// 12-08: run 1642's one frame of sunlight dropout with takeovers off).
    /// With takeovers on, `victory-gpu` gives a pooled image no creation
    /// transition at all: its first claim's discard is it.
    pub fn add_aliased_image(&self, image: vk::Image, aspect: vk::ImageAspectFlags) {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PreludeItem::Image {
                image,
                aspect,
                zero: false,
                ordered: true,
            });
    }

    pub fn add_buffer_zero(&self, buffer: vk::Buffer, offset: u64, len: u64) {
        debug_assert!(offset % 4 == 0 && len % 4 == 0, "fill ranges are dwords");
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PreludeItem::BufferZero {
                buffer,
                offset,
                len,
            });
    }

    /// Whether `image`'s creation transition is still waiting for a
    /// submission's prelude (WP-20b: a swap must not start from an image no
    /// submission has transitioned). `false` means a batch has recorded it:
    /// that happened under the submitter's lock, in a submission handed to the
    /// card before this call returned, so an epoch read from `submitted()`
    /// *after* it covers the transition. (Taking the transition over instead
    /// raced a batch's own flush.)
    pub fn queued(&self, image: vk::Image) -> bool {
        self.items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|i| matches!(i, PreludeItem::Image { image: q, .. } if *q == image))
    }

    /// Drops `image`'s queued creation transition and zero fill (its texture
    /// retires before any submission recorded them; rung 1, run 1114: a
    /// batch recorded a barrier on the destroyed image and the driver
    /// crashed). `true` if they were still queued: then no submission ever
    /// names the image through the prelude. `false`: a batch already
    /// recorded them, under the submitter's lock and handed before this
    /// returned, so an epoch read from `submitted()` after it covers them.
    pub fn forget_image(&self, image: vk::Image) -> bool {
        let mut items = self.items.lock().unwrap_or_else(|e| e.into_inner());
        let before = items.len();
        items.retain(|i| !matches!(i, PreludeItem::Image { image: q, .. } if *q == image));
        items.len() != before
    }

    /// Images and fills waiting for the next submission.
    pub fn pending(&self) -> usize {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Records everything added so far into `cb` (and forgets it): the
    /// transitions, the zero fills, then one dependency making them visible
    /// to every later command.
    pub fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer) {
        self.record_any(dev, cb);
    }

    /// `record`, and whether it recorded anything.
    pub fn record_any(&self, dev: &ash::Device, cb: vk::CommandBuffer) -> bool {
        self.record_any_on(dev, cb, false)
    }

    /// [`Prelude::record_any`] into a command buffer of the compute-only
    /// family when `compute_only` (Wave 17B, `async_compute`: the compute
    /// timeline's prelude). A depth or stencil zero fill
    /// (`vkCmdClearDepthStencilImage`) is a graphics queue's: those images'
    /// items stay queued, whole (transition and fill), for the next
    /// graphics-family prelude ([`PRELUDE_DEFERRED`] counts them). The title
    /// makes depth targets for its graphics work; a compute list reading
    /// one before any graphics submission is the case this leaves open.
    pub fn record_any_on(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        compute_only: bool,
    ) -> bool {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let items = {
            let mut q = self.items.lock().unwrap_or_else(|e| e.into_inner());
            if compute_only {
                let gfx = |i: &PreludeItem| {
                    matches!(*i, PreludeItem::Image { aspect, zero: true, .. }
                        if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL))
                };
                let (kept, take): (Vec<_>, Vec<_>) = q.drain(..).partition(gfx);
                if !kept.is_empty() {
                    PRELUDE_DEFERRED.fetch_add(kept.len() as u64, Ordering::Relaxed);
                }
                *q = kept;
                take
            } else {
                std::mem::take(&mut *q)
            }
        };
        if items.is_empty() {
            return false;
        }
        let range = |aspect| {
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS)
        };
        let to_general: Vec<_> = items
            .iter()
            .filter_map(|i| match *i {
                PreludeItem::Image {
                    image,
                    aspect,
                    ordered,
                    ..
                } => Some(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(creation_src(ordered).0)
                        .src_access_mask(creation_src(ordered).1)
                        .dst_stage_mask(S::CLEAR | S::ALL_COMMANDS)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(range(aspect)),
                ),
                PreludeItem::BufferZero { .. } => None,
            })
            .collect();
        // SAFETY: `cb` is recording (the caller's contract); every image and
        // buffer here was just made and is alive until this submission ends
        // (the creator retires through `Retire`, after this epoch).
        unsafe {
            if !to_general.is_empty() {
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_general),
                );
            }
            for i in &items {
                match *i {
                    PreludeItem::Image {
                        image,
                        aspect,
                        zero: true,
                        ..
                    } => {
                        if aspect
                            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                        {
                            dev.cmd_clear_depth_stencil_image(
                                cb,
                                image,
                                vk::ImageLayout::GENERAL,
                                &vk::ClearDepthStencilValue::default(),
                                &[range(aspect)],
                            );
                        } else {
                            dev.cmd_clear_color_image(
                                cb,
                                image,
                                vk::ImageLayout::GENERAL,
                                &vk::ClearColorValue::default(),
                                &[range(aspect)],
                            );
                        }
                    }
                    PreludeItem::Image { .. } => {}
                    PreludeItem::BufferZero {
                        buffer,
                        offset,
                        len,
                    } => dev.cmd_fill_buffer(cb, buffer, offset, len, 0),
                }
            }
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::CLEAR | S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
        true
    }
}

/// Wave 17B: prelude items a compute-family prelude left for a graphics one
/// ([`Prelude::record_any_on`]).
pub static PRELUDE_DEFERRED: AtomicU64 = AtomicU64::new(0);

static LOST: AtomicBool = AtomicBool::new(false);
static FIRST_LOST: OnceLock<&'static str> = OnceLock::new();
static REPORT: std::sync::Once = std::sync::Once::new();

/// What [`lost`] can ask the driver (set by `Device::new`).
pub struct FaultSource {
    pub device: ash::Device,
    pub fault: Option<ash::ext::device_fault::Device>,
    /// Breadcrumbs (`Device::crumbs`) and the queues to ask.
    pub crumbs: Option<(
        ash::nv::device_diagnostic_checkpoints::Device,
        [(&'static str, vk::Queue); 3],
    )>,
}

/// A breadcrumb's marker: the recording's sequence number (32 bits), its
/// segment (8) and the draw or dispatch's index in the recording (24).
pub fn crumb(list: u32, segment: u32, call: u32) -> u64 {
    (u64::from(list) << 32) | (u64::from(segment & 0xFF) << 24) | u64::from(call & 0xFF_FFFF)
}

/// The breadcrumbs' tags: (marker, tag) for the latest draws and dispatches,
/// the tag being what the frontend named the call by (its shader's hash;
/// rung 1, run 1117: a loss in "compute list 4221 segment 1 call 3" named no
/// shader). Kept only with breadcrumbs on.
static CRUMB_TAGS: std::sync::Mutex<std::collections::VecDeque<(u64, CrumbTag)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// What a breadcrumb marks: a title draw or dispatch (its shader's hash), or
/// one of the recorder's own commands that writes memory with a detail
/// (run 1121: the fault came after the last checkpointed dispatch, in work
/// the breadcrumbs did not mark).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrumbTag {
    Shader(u64),
    /// The op and its detail: the card address of a value write, the
    /// destination offset of a buffer copy, 0 for the others.
    Op(CrumbOp, u64),
}

/// The recorder's commands that write memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrumbOp {
    CopyBuffer,
    CopyImage,
    BufferToImage,
    ImageToBuffer,
    Resolve,
    ClearColor,
    ClearDepth,
    WriteValue,
    Timestamp,
}

impl CrumbOp {
    pub fn name(self) -> &'static str {
        match self {
            CrumbOp::CopyBuffer => "copy buffer",
            CrumbOp::CopyImage => "copy image",
            CrumbOp::BufferToImage => "buffer to image",
            CrumbOp::ImageToBuffer => "image to buffer",
            CrumbOp::Resolve => "resolve",
            CrumbOp::ClearColor => "clear colour",
            CrumbOp::ClearDepth => "clear depth",
            CrumbOp::WriteValue => "value write",
            CrumbOp::Timestamp => "timestamp copy",
        }
    }
}

/// How many tagged calls are kept (the in-flight work of a few frames).
const CRUMB_TAGS_KEPT: usize = 1 << 16;

/// Breadcrumb `marker`'s call is named `tag` (its shader's hash).
pub fn tag_crumb(marker: u64, tag: u64) {
    push_tag(marker, CrumbTag::Shader(tag));
}

/// Breadcrumb `marker` is the recorder's `op` with `detail`.
pub fn tag_crumb_op(marker: u64, op: CrumbOp, detail: u64) {
    push_tag(marker, CrumbTag::Op(op, detail));
}

fn push_tag(marker: u64, tag: CrumbTag) {
    let mut q = CRUMB_TAGS.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() == CRUMB_TAGS_KEPT {
        q.pop_front();
    }
    q.push_back((marker, tag));
}

/// r1t (runs 1139-1141: each loss is in another shader, so a watch list
/// keyed by hash is always one run behind): breadcrumb markers with the
/// frontend's context id for the call (its roots and tables, kept on its
/// side), so the fault report can name the faulting call's tables whatever
/// its shader. Kept only with breadcrumbs on.
static CRUMB_CALLS: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Breadcrumb `marker`'s call has the frontend's context `ctx`.
pub fn tag_crumb_call(marker: u64, ctx: u64) {
    let mut q = CRUMB_CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() == CRUMB_TAGS_KEPT {
        q.pop_front();
    }
    q.push_back((marker, ctx));
}

/// The frontend context of breadcrumb `marker`'s call (the latest).
pub fn crumb_call(marker: u64) -> Option<u64> {
    let q = CRUMB_CALLS.lock().unwrap_or_else(|e| e.into_inner());
    q.iter().rev().find(|e| e.0 == marker).map(|e| e.1)
}

/// What the fault report found, for the frontend's note: the breadcrumbs'
/// markers (queue, stage, marker) and the fault addresses as ranges.
#[derive(Clone, Debug, Default)]
pub struct FaultFound {
    pub markers: Vec<(&'static str, vk::PipelineStageFlags, u64)>,
    pub ranges: Vec<(i32, u64, u64)>,
}

static FAULT_FOUND: std::sync::Mutex<Option<FaultFound>> = std::sync::Mutex::new(None);

/// The fault report's breadcrumbs and addresses (set before the frontend's
/// note runs; `None` before a loss).
pub fn fault_found() -> Option<FaultFound> {
    FAULT_FOUND
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// The tag of breadcrumb `marker`'s call, the latest if it was recorded twice.
pub fn crumb_tag(marker: u64) -> Option<CrumbTag> {
    let q = CRUMB_TAGS.lock().unwrap_or_else(|e| e.into_inner());
    q.iter().rev().find(|e| e.0 == marker).map(|e| e.1)
}

/// [`crumb`]'s parts: (list, segment, call).
pub fn crumb_parts(m: u64) -> (u32, u32, u32) {
    (
        (m >> 32) as u32,
        ((m >> 24) & 0xFF) as u32,
        (m & 0xFF_FFFF) as u32,
    )
}

/// The breadcrumbs' part of a fault report: per queue, each checkpoint the
/// driver kept (the stage it reached, then the marker, then the call's tag
/// from `tag`), in its order.
pub fn describe_crumbs(
    per_queue: &[(&str, Vec<(vk::PipelineStageFlags, u64)>)],
    tag: impl Fn(u64) -> Option<CrumbTag>,
) -> String {
    let mut out = String::from("victory-vk: breadcrumbs (list seq, segment, call):\n");
    for (name, points) in per_queue {
        if points.is_empty() {
            out += &format!("  {name}: none\n");
            continue;
        }
        for &(stage, m) in points {
            let (list, seg, call) = crumb_parts(m);
            out += &format!("  {name}: {stage:?} list {list} segment {seg} call {call}");
            match tag(m) {
                Some(CrumbTag::Shader(t)) => out += &format!(" shader {t:016x}\n"),
                Some(CrumbTag::Op(op, detail)) => out += &format!(" {} {detail:#x}\n", op.name()),
                None => out += " (no tag)\n",
            }
        }
    }
    out
}

fn query_crumbs(
    c: &ash::nv::device_diagnostic_checkpoints::Device,
    queues: &[(&'static str, vk::Queue); 3],
) -> String {
    let mut per = Vec::new();
    for &(name, q) in queues {
        // SAFETY: a queue of the lost device; valid after a loss (the
        // extension's purpose); the vec has the length the driver gave.
        let points = unsafe {
            let n = c.get_queue_checkpoint_data_len(q);
            let mut v = vec![vk::CheckpointDataNV::default(); n];
            c.get_queue_checkpoint_data(q, &mut v);
            v.iter()
                .map(|p| (p.stage, p.p_checkpoint_marker as u64))
                .collect::<Vec<_>>()
        };
        per.push((name, points));
    }
    {
        let mut f = FAULT_FOUND.lock().unwrap_or_else(|e| e.into_inner());
        let found = f.get_or_insert_with(FaultFound::default);
        for (name, points) in &per {
            for &(stage, m) in points {
                found.markers.push((name, stage, m));
            }
        }
    }
    describe_crumbs(&per, crumb_tag)
}

/// What the frontend does at the first device loss, after the report (WP-M21:
/// it logs its memory counters). It is called once, from the thread that hit
/// the loss, which may hold the submitter's lock: it must return at once and
/// take no lock another thread may hold.
pub type LossHook = Box<dyn Fn(&'static str) + Send + Sync>;

static LOSS_HOOK: OnceLock<LossHook> = OnceLock::new();

/// Registers the loss hook (once).
pub fn set_loss_hook(h: LossHook) {
    let _ = LOSS_HOOK.set(h);
}

static FAULT_SOURCE: OnceLock<FaultSource> = OnceLock::new();

/// Registers the device for fault reports.
pub fn set_fault_source(s: FaultSource) {
    let _ = FAULT_SOURCE.set(s);
}

/// The first loss only: `report`, then (WP-M21, vk-mem) the frontend's hook,
/// once, with the report: its own lines (host memory, texture sources). Other
/// callers wait on `once` and run neither.
fn report_once(
    once: &std::sync::Once,
    hook: Option<&LossHook>,
    call: &'static str,
    report: impl FnOnce(),
) {
    once.call_once(|| {
        report();
        if let Some(h) = hook {
            h(call);
        }
    });
}

/// The device is lost: the first caller writes the fault report (other
/// callers wait for it), then every call returns `DeviceLost`.
pub fn lost(call: &'static str) {
    let _ = FIRST_LOST.set(call);
    report_once(&REPORT, LOSS_HOOK.get(), call, || {
        eprintln!("victory-vk: device lost at {call}");
        if FAULT_SOURCE.get().is_some() {
            report_fault();
        }
    });
    LOST.store(true, Ordering::Release);
    if exit_on_lost() {
        exit_now();
    }
}

/// `VICTORY_VK_EXIT_ON_LOST` (default on; `=0` off; main/Neon 12-03: run 1130
/// kept calling Vulkan for 31 s after the loss; run 1134 wedged the PC): once
/// the fault report is written, the process ends at once with code
/// [`EXIT_ON_LOST_CODE`], running no destructors, DLL detach or Vulkan teardown.
pub fn exit_on_lost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_VK_EXIT_ON_LOST").is_ok_and(|v| v.trim() == "0"))
}

/// The process's exit code under [`exit_on_lost`].
pub const EXIT_ON_LOST_CODE: u32 = 86;

fn exit_now() -> ! {
    use std::io::Write;
    eprintln!(
        "victory-vk: VICTORY_VK_EXIT_ON_LOST: the process ends now (code {EXIT_ON_LOST_CODE})"
    );
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    #[cfg(windows)]
    // SAFETY: ends this process; nothing runs after it.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        TerminateProcess(GetCurrentProcess(), EXIT_ON_LOST_CODE);
    }
    std::process::exit(EXIT_ON_LOST_CODE as i32)
}

/// What the submitter adds to a fault report (its timelines and held
/// queues); set by `Submitter::new`. It must not block: the thread that hit
/// the loss may hold the submitter's lock.
pub type FaultDump = Box<dyn Fn() -> String + Send + Sync>;

static FAULT_DUMP: OnceLock<FaultDump> = OnceLock::new();

/// Registers the submitter's part of the fault report (once).
pub fn set_fault_dump(d: FaultDump) {
    let _ = FAULT_DUMP.set(d);
}

static FAULT_NOTE: OnceLock<FaultDump> = OnceLock::new();

/// Registers the frontend's note for the fault report (once; r1o: the last
/// tables of a watched shader's calls).
pub fn set_fault_note(d: FaultDump) {
    let _ = FAULT_NOTE.set(d);
}

/// One reported fault address: its kind (`VkDeviceFaultAddressTypeEXT`),
/// address and precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultAddress {
    pub kind: i32,
    pub address: u64,
    pub precision: u64,
}

/// The fault report's text (core review L1; BRINGUP rungs 0-2): the
/// driver's description, its fault addresses (as ranges: the precision is
/// a power of two the address is rounded to), vendor records, the vendor
/// binary's size, and the submitter's dump.
pub fn describe_fault(
    description: &str,
    addresses: &[FaultAddress],
    vendor: &[(String, u64, u64)],
    binary_bytes: u64,
    dump: Option<&str>,
) -> String {
    use std::fmt::Write;
    let mut out = format!("victory-vk: device fault: {description}\n");
    out.push_str(&crate::dgc::format_recent_batches());
    for a in addresses {
        let kind = match a.kind {
            1 => "read invalid",
            2 => "write invalid",
            3 => "execute invalid",
            4 => "instruction pointer unknown",
            5 => "instruction pointer invalid",
            6 => "instruction pointer fault",
            _ => "none",
        };
        let p = a.precision.max(1);
        let lo = a.address & !(p - 1);
        let _ = writeln!(
            out,
            "  address {kind}: {lo:#x}..{:#x}",
            lo.saturating_add(p)
        );
    }
    for (d, code, data) in vendor {
        let _ = writeln!(out, "  vendor: {d} code {code:#x} data {data:#x}");
    }
    if binary_bytes > 0 {
        let _ = writeln!(out, "  vendor binary: {binary_bytes} bytes (not kept)");
    }
    match dump {
        Some(d) => out.push_str(d),
        None => out.push_str("  (no submitter dump)\n"),
    }
    out
}

fn c_text(raw: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Asks the driver for the fault (VK_EXT_device_fault; only valid on a lost
/// device, VUID-vkGetDeviceFaultInfoEXT-device-07336, so no card test can
/// call it) and writes the report with the submitter's dump. Never panics: a failure to ask is part
/// of the report.
fn report_fault() {
    let Some(src) = FAULT_SOURCE.get() else {
        return;
    };
    let (desc, addrs, vendor, binary) = match &src.fault {
        None => (
            "no VK_EXT_device_fault on this device".to_string(),
            vec![],
            vec![],
            0,
        ),
        Some(f) => query_fault(&src.device, f),
    };
    let dump = FAULT_DUMP.get().map(|d| d());
    if let Some((c, queues)) = &src.crumbs {
        eprint!("{}", query_crumbs(c, queues));
    }
    {
        let mut f = FAULT_FOUND.lock().unwrap_or_else(|e| e.into_inner());
        let found = f.get_or_insert_with(FaultFound::default);
        for a in &addrs {
            let p = a.precision.max(1);
            let lo = a.address & !(p - 1);
            found.ranges.push((a.kind, lo, lo.saturating_add(p)));
        }
    }
    eprint!(
        "{}",
        describe_fault(&desc, &addrs, &vendor, binary, dump.as_deref())
    );
    if let Some(note) = FAULT_NOTE.get() {
        eprint!("{}", note());
    }
    // r1k: what held each fault address (VICTORY_VK_ADDR_REPORT=1).
    let (binds, unbinds, unmatched) = crate::addr_report::counts();
    eprintln!(
        "victory-vk: fault addresses by binding ({binds} binds, {unbinds} unbinds, {unmatched} unmatched):"
    );
    for a in &addrs {
        // Instruction-pointer kinds (4..=6: UNKNOWN/INVALID/FAULT) point into
        // driver-internal shader code, not VkDeviceMemory bindings.
        if matches!(a.kind, 4..=6) {
            continue;
        }
        let p = a.precision.max(1);
        let lo = a.address & !(p - 1);
        eprint!("{}", crate::addr_report::describe(lo, lo.saturating_add(p)));
    }
}

type FaultInfo = (String, Vec<FaultAddress>, Vec<(String, u64, u64)>, u64);

/// Where the driver's report of a lost device is written, from
/// `VICTORY_VK_FAULT_DUMP`'s value: a file, or nowhere (unset, empty, `0`).
fn fault_dump_path(value: Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    value
        .filter(|v| !v.is_empty() && v != "0")
        .map(std::path::PathBuf::from)
}

fn query_fault(device: &ash::Device, f: &ash::ext::device_fault::Device) -> FaultInfo {
    let get = f.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: the first call fills the counts only (null info).
    let r = unsafe { get(device.handle(), &mut counts, std::ptr::null_mut()) };
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return (
            format!("vkGetDeviceFaultInfoEXT (counts): {r:?}"),
            vec![],
            vec![],
            0,
        );
    }
    let binary = counts.vendor_binary_size;
    let dump_path =
        fault_dump_path(std::env::var_os("VICTORY_VK_FAULT_DUMP")).filter(|_| binary > 0);
    let mut bin_buf = if dump_path.is_some() {
        vec![0u8; binary as usize]
    } else {
        counts.vendor_binary_size = 0;
        Vec::new()
    };
    let mut addr =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vend = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: addr.as_mut_ptr(),
        p_vendor_infos: vend.as_mut_ptr(),
        p_vendor_binary_data: if bin_buf.is_empty() {
            std::ptr::null_mut()
        } else {
            bin_buf.as_mut_ptr().cast()
        },
        ..Default::default()
    };
    // SAFETY: the arrays have the counts' lengths and outlive the call; when
    // `bin_buf` is empty, `vendor_binary_size` is 0 and `p_vendor_binary_data`
    // is null.
    let r = unsafe { get(device.handle(), &mut counts, &mut info) };
    if let Some(p) = dump_path {
        let len = (counts.vendor_binary_size as usize).min(bin_buf.len());
        if len > 0 {
            match std::fs::write(&p, &bin_buf[..len]) {
                Ok(()) => eprintln!(
                    "victory-vk: wrote vendor fault binary ({len} bytes) to {}",
                    p.display()
                ),
                Err(e) => eprintln!(
                    "victory-vk: failed writing vendor fault binary to {}: {e}",
                    p.display()
                ),
            }
        }
    }
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return (
            format!("vkGetDeviceFaultInfoEXT: {r:?}"),
            vec![],
            vec![],
            binary,
        );
    }
    addr.truncate(counts.address_info_count as usize);
    vend.truncate(counts.vendor_info_count as usize);
    (
        c_text(&info.description),
        addr.iter()
            .map(|a| FaultAddress {
                kind: a.address_type.as_raw(),
                address: a.reported_address,
                precision: a.address_precision,
            })
            .collect(),
        vend.iter()
            .map(|v| {
                (
                    c_text(&v.description),
                    v.vendor_fault_code,
                    v.vendor_fault_data,
                )
            })
            .collect(),
        binary,
    )
}

pub fn is_lost() -> bool {
    LOST.load(Ordering::Acquire)
}

pub fn lost_at() -> Option<&'static str> {
    FIRST_LOST.get().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;

    #[test]
    fn the_fault_dump_is_a_file_or_nowhere() {
        let path = |v: &str| fault_dump_path(Some(v.into()));
        assert_eq!(fault_dump_path(None), None);
        assert_eq!(path(""), None);
        assert_eq!(path("0"), None);
        assert_eq!(path("logs/f.bin"), Some("logs/f.bin".into()));
    }

    #[test]
    fn vk_cpu_an_alias_pool_creation_transition_waits_for_the_queue_and_others_do_not() {
        // Alias fix (12-08): a pooled image's transition writes tiles other
        // targets used; it waits for every earlier command of the queue.
        let p = Prelude::default();
        p.add_image(vk::Image::null(), vk::ImageAspectFlags::COLOR, true);
        p.add_aliased_image(vk::Image::null(), vk::ImageAspectFlags::DEPTH);
        let items = p.items.lock().unwrap();
        let ordered: Vec<(bool, bool)> = items
            .iter()
            .map(|i| match *i {
                PreludeItem::Image { zero, ordered, .. } => (zero, ordered),
                PreludeItem::BufferZero { .. } => unreachable!(),
            })
            .collect();
        // The plain image keeps its zero fill; the pooled one has none.
        assert_eq!(ordered, [(true, false), (false, true)]);
        assert_eq!(creation_src(false), (S::NONE, A::NONE));
        let (s, a) = creation_src(true);
        assert_eq!(s, S::ALL_COMMANDS);
        assert!(a.contains(A::MEMORY_READ | A::MEMORY_WRITE));
    }

    #[test]
    fn vk_cpu_the_loss_hook_runs_once_after_the_report() {
        // WP-M21: the frontend's lines come with the first loss only, after
        // the fault report, whoever reports again. (A local `Once`: the real
        // one is the process's, and a loss is for good.)
        use std::sync::Mutex;
        let order: &'static Mutex<Vec<String>> = Box::leak(Box::default());
        let hook: LossHook = Box::new(|call| order.lock().unwrap().push(format!("hook {call}")));
        let once = std::sync::Once::new();
        report_once(&once, Some(&hook), "vkQueueSubmit", || {
            order.lock().unwrap().push("report".into())
        });
        report_once(&once, Some(&hook), "vkWaitSemaphores", || {
            order.lock().unwrap().push("report again".into())
        });
        assert_eq!(*order.lock().unwrap(), ["report", "hook vkQueueSubmit"]);
        // No hook registered: the report still runs, once.
        let once = std::sync::Once::new();
        let mut n = 0;
        report_once(&once, None, "x", || n += 1);
        report_once(&once, None, "x", || n += 1);
        assert_eq!(n, 1);
    }

    #[test]
    fn vk_cpu_breadcrumbs_round_trip_and_name_each_queues_last_points() {
        // BRINGUP "First failing draw": the marker names the recording, its
        // segment and the call; the report lists them per queue.
        let m = crumb(0xDEAD_BEEF, 3, 0x12_3456);
        assert_eq!(crumb_parts(m), (0xDEAD_BEEF, 3, 0x12_3456));
        assert_eq!(
            crumb_parts(crumb(7, 0x1FF, 0x1FF_FFFF)),
            (7, 0xFF, 0xFF_FFFF)
        );
        // Run 1117: each point also names its call's shader (its tag).
        let r = describe_crumbs(
            &[
                (
                    "graphics",
                    vec![
                        (vk::PipelineStageFlags::TOP_OF_PIPE, crumb(41, 0, 9)),
                        (vk::PipelineStageFlags::BOTTOM_OF_PIPE, crumb(41, 0, 8)),
                    ],
                ),
                (
                    "compute",
                    vec![(vk::PipelineStageFlags::TOP_OF_PIPE, crumb(42, 1, 3))],
                ),
            ],
            |m| {
                if m == crumb(41, 0, 9) {
                    Some(CrumbTag::Shader(0x25c5_ee50_63e1_a41f))
                } else if m == crumb(42, 1, 3) {
                    Some(CrumbTag::Op(CrumbOp::WriteValue, 0x40))
                } else {
                    None
                }
            },
        );
        // Run 1121: the recorder's own writing commands are named, with their detail.
        assert!(
            r.contains("compute: TOP_OF_PIPE list 42 segment 1 call 3 value write 0x40"),
            "{r}"
        );
        assert!(
            r.contains("graphics: TOP_OF_PIPE list 41 segment 0 call 9 shader 25c5ee5063e1a41f"),
            "{r}"
        );
        assert!(
            r.contains("graphics: BOTTOM_OF_PIPE list 41 segment 0 call 8 (no tag)"),
            "{r}"
        );
        assert!(!r.contains("compute: none"), "{r}");
    }

    #[test]
    fn vk_cpu_a_breadcrumb_carries_its_calls_context_the_latest_kept() {
        // r1t (runs 1139-1141): the frontend's context id rides with the marker, so the
        // fault report can name the faulting call's tables whatever its shader.
        let m = crumb(0xFFFF_FE00, 1, 7);
        assert_eq!(crumb_call(m), None);
        tag_crumb_call(m, 11);
        tag_crumb_call(m, 12);
        assert_eq!(crumb_call(m), Some(12));
        assert_eq!(crumb_call(crumb(0xFFFF_FE00, 1, 8)), None);
    }

    #[test]
    fn vk_cpu_a_breadcrumbs_tag_is_its_latest_and_old_ones_go() {
        // Run 1117: a tag per call, the latest for a marker recorded twice (a
        // list recorded again), and only the newest CRUMB_TAGS_KEPT kept.
        let base = crumb(0xFFFF_FF00, 0, 0);
        tag_crumb(base, 1);
        tag_crumb(base, 2);
        assert_eq!(crumb_tag(base), Some(CrumbTag::Shader(2)));
        for i in 0..CRUMB_TAGS_KEPT as u64 {
            tag_crumb(crumb(0xFFFF_FF01, 0, i as u32), i);
        }
        assert_eq!(crumb_tag(base), None, "pushed out");
        assert_eq!(
            crumb_tag(crumb(0xFFFF_FF01, 0, 5)),
            Some(CrumbTag::Shader(5))
        );
    }

    #[test]
    fn vk_cpu_a_fault_report_names_ranges_vendor_records_and_the_dump() {
        // Core review L1 (Neon 1.1): the first device loss writes a report
        // instead of panicking on a todo!.
        let r = describe_fault(
            "page fault",
            &[
                FaultAddress {
                    kind: 1,
                    address: 0x1234_5678,
                    precision: 0x1000,
                },
                FaultAddress {
                    kind: 6,
                    address: 0x40,
                    precision: 0,
                },
            ],
            &[("mmu".into(), 0x7, 0x99)],
            4096,
            Some("  queue 0 handed 9 completed 7\n"),
        );
        assert!(r.contains("device fault: page fault"), "{r}");
        assert!(
            r.contains("address read invalid: 0x12345000..0x12346000"),
            "{r}"
        );
        assert!(
            r.contains("address instruction pointer fault: 0x40..0x41"),
            "{r}"
        );
        assert!(r.contains("vendor: mmu code 0x7 data 0x99"), "{r}");
        assert!(r.contains("vendor binary: 4096 bytes"), "{r}");
        assert!(r.ends_with("queue 0 handed 9 completed 7\n"), "{r}");
        assert!(describe_fault("x", &[], &[], 0, None).contains("no submitter dump"));
    }

    #[test]
    fn vk_cpu_states_are_the_headers() {
        // GDK GXDK/gameKit/Include/Scarlett/d3d12_xs.h, D3D12_RESOURCE_STATES.
        let want = [
            (state::COMMON, 0),
            (state::VERTEX_AND_CONSTANT_BUFFER, 0x1),
            (state::INDEX_BUFFER, 0x2),
            (state::RENDER_TARGET, 0x4),
            (state::UNORDERED_ACCESS, 0x8),
            (state::DEPTH_WRITE, 0x10),
            (state::DEPTH_READ, 0x20),
            (state::NON_PIXEL_SHADER_RESOURCE, 0x40),
            (state::PIXEL_SHADER_RESOURCE, 0x80),
            (state::STREAM_OUT, 0x100),
            (state::INDIRECT_ARGUMENT, 0x200),
            (state::COPY_DEST, 0x400),
            (state::COPY_SOURCE, 0x800),
            (state::RESOLVE_DEST, 0x1000),
            (state::RESOLVE_SOURCE, 0x2000),
            (state::PRESENT, 0x10_0000),
            (state::RAYTRACING_ACCELERATION_STRUCTURE, 0x40_0000),
            (state::SHADING_RATE_SOURCE, 0x100_0000),
        ];
        for (got, w) in want {
            assert_eq!(got, w);
        }
    }

    #[test]
    fn vk_cpu_enhanced_barrier_bits_are_the_headers() {
        // GDK GXDK/gameKit/Include/Scarlett/d3d12_xs.h: D3D12_BARRIER_SYNC
        // and D3D12_BARRIER_ACCESS.
        use barrier_access as BA;
        use barrier_sync as BS;
        let sync = [
            (BS::NONE, 0x0),
            (BS::ALL, 0x1),
            (BS::DRAW, 0x2),
            (BS::INDEX_INPUT, 0x4),
            (BS::VERTEX_SHADING, 0x8),
            (BS::PIXEL_SHADING, 0x10),
            (BS::DEPTH_STENCIL, 0x20),
            (BS::RENDER_TARGET, 0x40),
            (BS::COMPUTE_SHADING, 0x80),
            (BS::RAYTRACING, 0x100),
            (BS::COPY, 0x200),
            (BS::RESOLVE, 0x400),
            (BS::EXECUTE_INDIRECT, 0x800),
            (BS::ALL_SHADING, 0x1000),
            (BS::NON_PIXEL_SHADING, 0x2000),
            (
                BS::EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                0x4000,
            ),
            (BS::CLEAR_UNORDERED_ACCESS_VIEW, 0x8000),
            (BS::VIDEO_DECODE, 0x10_0000),
            (BS::VIDEO_PROCESS, 0x20_0000),
            (BS::VIDEO_ENCODE, 0x40_0000),
            (BS::BUILD_RAYTRACING_ACCELERATION_STRUCTURE, 0x80_0000),
            (BS::COPY_RAYTRACING_ACCELERATION_STRUCTURE, 0x100_0000),
            (BS::SPLIT, 0x8000_0000),
        ];
        let access = [
            (BA::COMMON, 0),
            (BA::VERTEX_BUFFER, 0x1),
            (BA::CONSTANT_BUFFER, 0x2),
            (BA::INDEX_BUFFER, 0x4),
            (BA::RENDER_TARGET, 0x8),
            (BA::UNORDERED_ACCESS, 0x10),
            (BA::DEPTH_STENCIL_WRITE, 0x20),
            (BA::DEPTH_STENCIL_READ, 0x40),
            (BA::SHADER_RESOURCE, 0x80),
            (BA::STREAM_OUTPUT, 0x100),
            (BA::INDIRECT_ARGUMENT, 0x200),
            (BA::COPY_DEST, 0x400),
            (BA::COPY_SOURCE, 0x800),
            (BA::RESOLVE_DEST, 0x1000),
            (BA::RESOLVE_SOURCE, 0x2000),
            (BA::RAYTRACING_ACCELERATION_STRUCTURE_READ, 0x4000),
            (BA::RAYTRACING_ACCELERATION_STRUCTURE_WRITE, 0x8000),
            (BA::SHADING_RATE_SOURCE, 0x1_0000),
            (BA::VIDEO_DECODE_READ, 0x2_0000),
            (BA::VIDEO_DECODE_WRITE, 0x4_0000),
            (BA::VIDEO_PROCESS_READ, 0x8_0000),
            (BA::VIDEO_PROCESS_WRITE, 0x10_0000),
            (BA::VIDEO_ENCODE_READ, 0x20_0000),
            (BA::VIDEO_ENCODE_WRITE, 0x40_0000),
            (BA::NO_ACCESS, 0x8000_0000),
        ];
        for (got, w) in sync.into_iter().chain(access) {
            assert_eq!(got, w);
        }
    }

    fn g(
        sync_before: u32,
        access_before: u32,
        sync_after: u32,
        access_after: u32,
    ) -> ConsoleBarrier {
        ConsoleBarrier::Global {
            sync_before,
            sync_after,
            access_before,
            access_after,
        }
    }

    type Dep = Option<(S, A, S, A)>;

    /// The narrowed mapping (`VICTORY_VK_CONSOLE_BLOCK=0`), as before it.
    fn dep_off(b: &[ConsoleBarrier]) -> Dep {
        Tracker::dependency_with(b, false)
    }

    /// The console's BlockME mapping (`VICTORY_VK_CONSOLE_BLOCK`, default).
    fn dep_on(b: &[ConsoleBarrier]) -> Dep {
        Tracker::dependency_with(b, true)
    }

    const EVERY: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());

    /// [`dep_off`] / [`dep_on`] without the clear fence
    /// (`VICTORY_VK_CLEAR_FENCE=0`): render targets name no clears.
    fn dep_unfenced(b: &[ConsoleBarrier], block: bool) -> Dep {
        Tracker::dependency_fenced(b, block, false, 0, false)
    }

    /// A render target's writes as a legacy state (`state_scope`), and as
    /// an enhanced access (`support` adds the transfer stages), with the
    /// clear fence: the colour writes and our clears of it.
    const RT_STATE: (S, A) = (
        S::from_raw(S::COLOR_ATTACHMENT_OUTPUT.as_raw() | S::CLEAR.as_raw()),
        A::from_raw(A::COLOR_ATTACHMENT_WRITE.as_raw() | A::TRANSFER_WRITE.as_raw()),
    );
    const RT_ACCESS: (S, A) = (
        S::from_raw(S::COLOR_ATTACHMENT_OUTPUT.as_raw() | S::ALL_TRANSFER.as_raw()),
        A::from_raw(A::COLOR_ATTACHMENT_WRITE.as_raw() | A::TRANSFER_WRITE.as_raw()),
    );

    #[test]
    fn vk_cpu_console_block_is_on_by_default() {
        use barrier_access as BA;
        use barrier_sync as BS;
        assert!(console_block_on());
        let b = [g(
            BS::COMPUTE_SHADING,
            BA::UNORDERED_ACCESS,
            BS::NONE,
            BA::NO_ACCESS,
        )];
        assert_eq!(Tracker::dependency(&b), dep_on(&b));
        assert_ne!(dep_on(&b), dep_off(&b));
    }

    #[test]
    fn vk_cpu_console_block_release_half_blocks_everything_after() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // UAV writes released to nothing (`SyncAfter` NONE): a Vulkan
        // no-op destination before; on the console all later work waits
        // and sees the writes.
        let b = [g(
            BS::COMPUTE_SHADING,
            BA::UNORDERED_ACCESS,
            BS::NONE,
            BA::NO_ACCESS,
        )];
        let (ss, sa, ds, da) = dep_on(&b).unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER) && !ss.contains(S::ALL_COMMANDS));
        assert!(sa.contains(A::SHADER_WRITE));
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
        // Off: the old mapping, a destination of nothing.
        let (_, _, ds, da) = dep_off(&b).unwrap();
        assert_eq!((ds, da), (S::NONE, A::NONE));
    }

    #[test]
    fn vk_cpu_console_block_read_release_orders_the_next_writer() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Pixel-shader reads released (the WAR half): an execution
        // dependency, so whoever writes next waits for the readers.
        let b = [g(
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
            BS::NONE,
            BA::NO_ACCESS,
        )];
        assert_eq!(
            dep_on(&b),
            Some((S::FRAGMENT_SHADER, A::NONE, S::ALL_COMMANDS, A::NONE))
        );
        assert_eq!(dep_off(&b), None);
        // A sync-only release too.
        assert_eq!(
            dep_on(&[g(BS::COPY, BA::NO_ACCESS, BS::NONE, BA::NO_ACCESS)]),
            Some((S::COPY, A::NONE, S::ALL_COMMANDS, A::NONE))
        );
        // The acquire half (`SyncBefore` NONE) waits for nothing: the
        // release blocked already.
        assert_eq!(
            dep_on(&[g(
                BS::NONE,
                BA::NO_ACCESS,
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE
            )]),
            None
        );
    }

    #[test]
    fn vk_cpu_console_block_widens_an_under_declared_sync_after() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // COMPUTE -> COMPUTE, UAV -> SRV, but a pixel shader or a copy
        // reads it next: every stage waits, every access sees the writes.
        let b = [g(
            BS::COMPUTE_SHADING,
            BA::UNORDERED_ACCESS,
            BS::COMPUTE_SHADING,
            BA::SHADER_RESOURCE,
        )];
        let (ss, sa, ds, da) = dep_on(&b).unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER) && !ss.contains(S::ALL_COMMANDS));
        assert!(sa.contains(A::SHADER_WRITE));
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
        let (_, _, ds, da) = dep_off(&b).unwrap();
        assert_eq!((ds, da), (S::COMPUTE_SHADER, A::SHADER_READ));
        // Render target -> pixel reads: the source stays exact (with the
        // clear fence, the target's clears too).
        let rt = [g(
            BS::RENDER_TARGET,
            BA::RENDER_TARGET,
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
        )];
        assert_eq!(
            dep_on(&rt),
            Some((RT_ACCESS.0, RT_ACCESS.1, S::ALL_COMMANDS, EVERY))
        );
        assert_eq!(
            dep_unfenced(&rt, true),
            Some((
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE,
                S::ALL_COMMANDS,
                EVERY
            ))
        );
        // Sync-only: the execution order, every stage after.
        assert_eq!(
            dep_on(&[g(
                BS::COMPUTE_SHADING,
                BA::NO_ACCESS,
                BS::COPY,
                BA::NO_ACCESS
            )]),
            Some((S::COMPUTE_SHADER, A::NONE, S::ALL_COMMANDS, A::NONE))
        );
        // Shader reads -> UAV (the exposure histogram): shader writes made
        // visible to everything after.
        let (_, sa, ds, da) = dep_on(&[g(
            BS::ALL_SHADING,
            BA::SHADER_RESOURCE,
            BS::ALL_SHADING,
            BA::UNORDERED_ACCESS,
        )])
        .unwrap();
        assert!(sa.contains(A::SHADER_WRITE));
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
    }

    #[test]
    fn vk_cpu_console_block_keeps_read_to_read_a_no_op() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Runs 2210/2212: making these barriers cost ~1.7 ms p50.
        for b in [
            g(
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            t(state::COPY_SOURCE, state::PIXEL_SHADER_RESOURCE),
            t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE),
        ] {
            assert_eq!(dep_on(&[b]), None, "{b:?}");
            assert_eq!(dep_off(&[b]), None, "{b:?}");
        }
    }

    #[test]
    fn vk_cpu_console_block_covers_legacy_transitions() {
        // RT -> PS resource: colour writes (and clears, with the clear
        // fence), visible to everything after.
        let rt = [t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE)];
        assert_eq!(
            dep_on(&rt),
            Some((RT_STATE.0, RT_STATE.1, S::ALL_COMMANDS, EVERY))
        );
        assert_eq!(
            dep_unfenced(&rt, true),
            Some((
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE,
                S::ALL_COMMANDS,
                EVERY
            ))
        );
        // PS resource -> RT (write after read): execution only.
        assert_eq!(
            dep_on(&[t(state::PIXEL_SHADER_RESOURCE, state::RENDER_TARGET)]),
            Some((S::FRAGMENT_SHADER, A::NONE, S::ALL_COMMANDS, A::NONE))
        );
        // UAV and aliasing barriers are as before.
        let uav = [ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }];
        assert_eq!(dep_on(&uav), dep_off(&uav));
        let alias = [ConsoleBarrier::Aliasing {
            before: None,
            after: None,
        }];
        assert_eq!(dep_on(&alias), dep_off(&alias));
    }

    /// Objective 1's mapping (`VICTORY_VK_CONSOLE_BLOCK` and
    /// `VICTORY_VK_CONSOLE_FLUSH`, both default) with outstanding shader
    /// writes `dirty`.
    fn dep_flush(b: &[ConsoleBarrier], dirty: u8) -> Dep {
        Tracker::dependency_dirty(b, true, true, dirty)
    }

    const BOTH: u8 = DIRTY_COMPUTE | DIRTY_GFX_UAV;

    #[test]
    fn vk_cpu_console_flush_makes_read_to_read_after_a_dispatch_a_flush() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Compute SRV -> pixel SRV after a dispatch: on the console the
        // shader caches are written back and dropped (run 2262's bars).
        let b = [g(
            BS::COMPUTE_SHADING,
            BA::SHADER_RESOURCE,
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
        )];
        let (ss, sa, ds, da) = dep_flush(&b, DIRTY_COMPUTE).unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER));
        assert_eq!(sa, A::SHADER_WRITE);
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
        // The same through ALL / ALL_SHADING syncs.
        for sync in [BS::ALL, BS::ALL_SHADING, BS::NON_PIXEL_SHADING] {
            let (_, sa, ds, da) = dep_flush(
                &[g(sync, BA::SHADER_RESOURCE, sync, BA::SHADER_RESOURCE)],
                DIRTY_COMPUTE,
            )
            .unwrap_or_else(|| panic!("sync {sync:#x}"));
            assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
        }
        // A legacy read-to-read transition from compute-visible reads.
        let (ss, sa, ds, da) = dep_flush(
            &[t(
                state::NON_PIXEL_SHADER_RESOURCE,
                state::PIXEL_SHADER_RESOURCE,
            )],
            DIRTY_COMPUTE,
        )
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER));
        assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
    }

    #[test]
    fn vk_cpu_console_flush_keeps_read_to_read_free_without_shader_writes() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Graphics passes without UAVs (nothing dirty): still no barrier,
        // the pass stays open (runs 2210/2212: ~1.7 ms p50).
        for b in [
            g(
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            t(state::COPY_SOURCE, state::PIXEL_SHADER_RESOURCE),
            t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE),
        ] {
            assert_eq!(dep_flush(&[b], 0), None, "{b:?}");
        }
        // Dirty writes outside the barrier's source stages: not its to wait for.
        let px = [g(
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
        )];
        assert_eq!(dep_flush(&px, DIRTY_COMPUTE), None);
        let cs = [g(
            BS::COMPUTE_SHADING,
            BA::SHADER_RESOURCE,
            BS::COMPUTE_SHADING,
            BA::SHADER_RESOURCE,
        )];
        assert_eq!(dep_flush(&cs, DIRTY_GFX_UAV), None);
        // A copy source drains compute and pixel shaders on the console
        // (`SYNC_COPY`, `eop_drain`): their writes are flushed; vertex-stage
        // writes are not its to wait for.
        let (ss, sa, _, _) =
            dep_flush(&[t(state::COPY_SOURCE, state::PIXEL_SHADER_RESOURCE)], BOTH).unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER | S::FRAGMENT_SHADER));
        assert!(!ss.intersects(S::PRE_RASTERIZATION_SHADERS));
        assert_eq!(sa, A::SHADER_WRITE);
        // A UAV draw's writes are the pixel barrier's.
        let (ss, sa, ds, da) = dep_flush(&px, DIRTY_GFX_UAV).unwrap();
        assert!(ss.contains(S::FRAGMENT_SHADER));
        assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
        // The acquire half (`SyncBefore` NONE) waits for nothing.
        assert_eq!(
            dep_flush(
                &[g(
                    BS::NONE,
                    BA::NO_ACCESS,
                    BS::COMPUTE_SHADING,
                    BA::SHADER_RESOURCE
                )],
                BOTH
            ),
            None
        );
    }

    #[test]
    fn vk_cpu_console_flush_counts_all_commands_as_shader_stages() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // `SyncBefore` ALL, SRV -> UAV (nothing dirty): the shader-writes
        // rule applies; before, `ALL_COMMANDS` did not intersect SHADERS
        // and it was an execution dependency only.
        let b = [g(
            BS::ALL,
            BA::SHADER_RESOURCE,
            BS::ALL,
            BA::UNORDERED_ACCESS,
        )];
        let (_, sa, ds, da) = dep_flush(&b, 0).unwrap();
        assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
        let (_, sa, ds, da) = dep_on(&b).unwrap();
        assert_eq!((sa, ds, da), (A::NONE, S::ALL_COMMANDS, A::NONE));
        // DRAW (ALL_GRAPHICS) gets the shader stages from its reads already.
        let b = [g(
            BS::DRAW,
            BA::SHADER_RESOURCE,
            BS::DRAW,
            BA::UNORDERED_ACCESS,
        )];
        let (_, sa, ds, da) = dep_flush(&b, 0).unwrap();
        assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
    }

    #[test]
    fn vk_cpu_console_flush_widens_uav_barriers() {
        let uav = [ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }];
        let (ss, sa, ds, da) = dep_flush(&uav, 0).unwrap();
        assert!(ss.contains(S::ALL_TRANSFER | S::CLEAR | S::COMPUTE_SHADER | S::FRAGMENT_SHADER));
        assert_eq!(sa, A::SHADER_WRITE | A::TRANSFER_WRITE);
        assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY));
        assert_eq!(dep_flush(&uav, BOTH), dep_flush(&uav, 0));
        // Without the flush, as `7312aa646` (narrow, block or not).
        let (ss, _, ds, _) = dep_on(&uav).unwrap();
        assert!(!ss.contains(S::ALL_TRANSFER));
        assert!(!ds.contains(S::ALL_COMMANDS));
        assert_eq!(
            Tracker::dependency_dirty(&uav, false, true, BOTH),
            dep_off(&uav)
        );
    }

    #[test]
    fn vk_cpu_console_flush_release_half_and_sync_only_flush_dirty_writes() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Reads released (`SyncAfter` NONE) after a dispatch: a full memory
        // flush, not only the execution order.
        let rel = [g(
            BS::COMPUTE_SHADING,
            BA::SHADER_RESOURCE,
            BS::NONE,
            BA::NO_ACCESS,
        )];
        assert_eq!(
            dep_flush(&rel, DIRTY_COMPUTE),
            Some((S::COMPUTE_SHADER, A::SHADER_WRITE, S::ALL_COMMANDS, EVERY))
        );
        assert_eq!(
            dep_flush(&rel, 0),
            Some((S::COMPUTE_SHADER, A::NONE, S::ALL_COMMANDS, A::NONE))
        );
        // NO_ACCESS -> NO_ACCESS (sync only) after a dispatch.
        let sync_only = [g(
            BS::COMPUTE_SHADING,
            BA::NO_ACCESS,
            BS::COMPUTE_SHADING,
            BA::NO_ACCESS,
        )];
        assert_eq!(
            dep_flush(&sync_only, DIRTY_COMPUTE),
            Some((S::COMPUTE_SHADER, A::SHADER_WRITE, S::ALL_COMMANDS, EVERY))
        );
        // SRV -> indirect argument after the dispatch that wrote the args.
        let (ss, sa, ds, da) = dep_flush(
            &[g(
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
                BS::EXECUTE_INDIRECT,
                BA::INDIRECT_ARGUMENT,
            )],
            DIRTY_COMPUTE,
        )
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER));
        assert_eq!((sa, ds, da), (A::SHADER_WRITE, S::ALL_COMMANDS, EVERY));
    }

    #[test]
    fn vk_cpu_console_flush_off_is_the_block_mapping() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // `VICTORY_VK_CONSOLE_FLUSH=0`: exactly `7312aa646`, dirty or not.
        let all = [
            g(
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(BS::ALL, BA::SHADER_RESOURCE, BS::ALL, BA::UNORDERED_ACCESS),
            g(
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
                BS::NONE,
                BA::NO_ACCESS,
            ),
            g(
                BS::COMPUTE_SHADING,
                BA::NO_ACCESS,
                BS::COMPUTE_SHADING,
                BA::NO_ACCESS,
            ),
            g(
                BS::COMPUTE_SHADING,
                BA::UNORDERED_ACCESS,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
            t(
                state::NON_PIXEL_SHADER_RESOURCE,
                state::PIXEL_SHADER_RESOURCE,
            ),
            t(state::UNORDERED_ACCESS, state::NON_PIXEL_SHADER_RESOURCE),
            t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE),
            ConsoleBarrier::Uav {
                image: None,
                buffer: None,
            },
            ConsoleBarrier::Aliasing {
                before: None,
                after: None,
            },
        ];
        for b in all {
            for dirty in [0, DIRTY_COMPUTE, DIRTY_GFX_UAV, BOTH] {
                for block in [false, true] {
                    assert_eq!(
                        Tracker::dependency_dirty(&[b], block, false, dirty),
                        Tracker::dependency_with(&[b], block),
                        "{b:?} dirty {dirty} block {block}"
                    );
                }
                // Without the block the flush has no dirty promotion.
                assert_eq!(
                    Tracker::dependency_dirty(&[b], false, true, dirty),
                    Tracker::dependency_dirty(&[b], false, true, 0),
                    "{b:?} dirty {dirty}"
                );
            }
        }
    }

    #[test]
    fn vk_cpu_console_flush_eop_drains_cover_compute() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Run 2268's chain: RT-sourced barriers between compute dispatches.
        // Drain CB / Drain DB wait for every earlier shader, and SYNC_COPY
        // drains CS and PS, so outstanding compute writes are flushed.
        let cases = [
            g(
                BS::RENDER_TARGET,
                BA::RENDER_TARGET,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::DEPTH_STENCIL,
                BA::DEPTH_STENCIL_WRITE,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::COPY,
                BA::COPY_DEST,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::COPY,
                BA::COPY_SOURCE,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE),
            t(state::DEPTH_WRITE, state::PIXEL_SHADER_RESOURCE),
            t(state::COPY_DEST, state::PIXEL_SHADER_RESOURCE),
            t(state::COPY_SOURCE, state::PIXEL_SHADER_RESOURCE),
        ];
        for b in cases {
            let (ss, sa, ds, da) =
                dep_flush(&[b], DIRTY_COMPUTE).unwrap_or_else(|| panic!("{b:?}"));
            assert!(ss.contains(S::COMPUTE_SHADER | S::FRAGMENT_SHADER), "{b:?}");
            assert!(sa.contains(A::SHADER_WRITE), "{b:?}");
            assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY), "{b:?}");
            assert_eq!(
                shader_writes_covered(ss, sa) & DIRTY_COMPUTE,
                DIRTY_COMPUTE,
                "{b:?}"
            );
            // Graphics UAV writes drain too.
            let (ss, sa, _, _) = dep_flush(&[b], DIRTY_GFX_UAV).unwrap();
            assert_eq!(
                shader_writes_covered(ss, sa) & DIRTY_GFX_UAV,
                DIRTY_GFX_UAV,
                "{b:?}"
            );
        }
        // Render target and depth drains wait for vertex shading too.
        for b in &cases[..2] {
            let (ss, ..) = dep_flush(&[*b], 0).unwrap();
            assert!(ss.contains(S::PRE_RASTERIZATION_SHADERS), "{b:?}");
        }
        // Nothing outstanding: the stages widen, no shader writes added.
        for (b, w) in [
            (cases[0], A::COLOR_ATTACHMENT_WRITE),
            (cases[1], A::DEPTH_STENCIL_ATTACHMENT_WRITE),
            (cases[2], A::TRANSFER_WRITE),
            (cases[4], A::COLOR_ATTACHMENT_WRITE),
        ] {
            let (ss, sa, _, _) = dep_flush(&[b], 0).unwrap();
            assert!(ss.contains(S::COMPUTE_SHADER), "{b:?}");
            assert!(sa.contains(w), "{b:?}");
            assert!(!sa.intersects(A::SHADER_WRITE), "{b:?}");
        }
        // A copy-source read with nothing outstanding stays read to read.
        assert_eq!(dep_flush(&[cases[7]], 0), None);
        // Without the flush (7312aa646): the title's stages only, and the
        // compute writes are not drained.
        let (ss, sa, _, _) =
            Tracker::dependency_dirty(&cases[..1], true, false, DIRTY_COMPUTE).unwrap();
        assert!(!ss.intersects(S::COMPUTE_SHADER));
        assert_eq!(sa, A::COLOR_ATTACHMENT_WRITE | A::TRANSFER_WRITE);
        for b in cases {
            for dirty in [0, DIRTY_COMPUTE, DIRTY_GFX_UAV, BOTH] {
                for block in [false, true] {
                    assert_eq!(
                        Tracker::dependency_dirty(&[b], block, false, dirty),
                        Tracker::dependency_with(&[b], block),
                        "{b:?} dirty {dirty} block {block}"
                    );
                }
            }
        }
    }

    #[test]
    fn vk_cpu_console_flush_dirty_bits_cleared_by_covering_barriers() {
        assert_eq!(
            shader_writes_covered(S::COMPUTE_SHADER, A::SHADER_WRITE),
            DIRTY_COMPUTE
        );
        assert_eq!(
            shader_writes_covered(S::ALL_COMMANDS, A::MEMORY_WRITE),
            BOTH
        );
        assert_eq!(
            shader_writes_covered(S::FRAGMENT_SHADER, A::SHADER_WRITE),
            DIRTY_GFX_UAV
        );
        assert_eq!(
            shader_writes_covered(S::ALL_GRAPHICS, A::MEMORY_WRITE),
            DIRTY_GFX_UAV
        );
        assert_eq!(
            shader_writes_covered(SHADERS | S::CLEAR, A::SHADER_WRITE | A::TRANSFER_WRITE),
            BOTH
        );
        // Execution only, or writes of another kind: nothing made available.
        assert_eq!(shader_writes_covered(S::COMPUTE_SHADER, A::NONE), 0);
        assert_eq!(shader_writes_covered(S::ALL_TRANSFER, A::TRANSFER_WRITE), 0);
        assert_eq!(
            shader_writes_covered(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
            0
        );
        // Every flush the dirty path emits clears what it was for.
        let (ss, sa, _, _) = dep_flush(
            &[g(
                barrier_sync::COMPUTE_SHADING,
                barrier_access::NO_ACCESS,
                barrier_sync::NONE,
                barrier_access::NO_ACCESS,
            )],
            DIRTY_COMPUTE,
        )
        .unwrap();
        assert_eq!(shader_writes_covered(ss, sa) & DIRTY_COMPUTE, DIRTY_COMPUTE);
    }

    #[test]
    fn vk_cpu_has_source_is_sync_before() {
        use barrier_access as BA;
        use barrier_sync as BS;
        assert!(Tracker::has_source(&[t(
            state::COPY_SOURCE,
            state::PIXEL_SHADER_RESOURCE
        )]));
        assert!(Tracker::has_source(&[g(
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
            BS::COPY,
            BA::COPY_SOURCE
        )]));
        assert!(!Tracker::has_source(&[g(
            BS::NONE,
            BA::NO_ACCESS,
            BS::COPY,
            BA::COPY_SOURCE
        )]));
    }

    #[test]
    fn vk_cpu_enhanced_barriers_map_sync_and_access() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // Render target writes -> pixel-shader reads: exactly those (with
        // the clear fence, our clears of the target too).
        let rt = [g(
            BS::RENDER_TARGET,
            BA::RENDER_TARGET,
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
        )];
        assert_eq!(
            dep_off(&rt),
            Some((RT_ACCESS.0, RT_ACCESS.1, S::FRAGMENT_SHADER, A::SHADER_READ))
        );
        assert_eq!(
            dep_unfenced(&rt, false),
            Some((
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE,
                S::FRAGMENT_SHADER,
                A::SHADER_READ
            ))
        );
        // Compute UAV writes -> indirect arguments: never every stage; the
        // destination includes the indirect stage and the clamp's compute read.
        let (ss, sa, ds, da) = dep_off(&[g(
            BS::COMPUTE_SHADING,
            BA::UNORDERED_ACCESS,
            BS::EXECUTE_INDIRECT,
            BA::INDIRECT_ARGUMENT,
        )])
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER) && !ss.contains(S::ALL_COMMANDS));
        assert!(sa.contains(A::SHADER_WRITE));
        assert!(ds.contains(S::DRAW_INDIRECT | S::COMPUTE_SHADER));
        assert!(da.contains(A::INDIRECT_COMMAND_READ));
        // Sync-only (NO_ACCESS both sides): the execution order alone.
        assert_eq!(
            dep_off(&[g(
                BS::COMPUTE_SHADING,
                BA::NO_ACCESS,
                BS::COPY,
                BA::NO_ACCESS
            )]),
            Some((S::COMPUTE_SHADER, A::NONE, S::COPY, A::NONE))
        );
        // Nothing before (SYNC_NONE, NO_ACCESS): nothing to wait for.
        assert_eq!(
            dep_off(&[g(BS::NONE, BA::NO_ACCESS, BS::DRAW, BA::RENDER_TARGET)]),
            None
        );
        // COMMON access is every access; ALL is every stage.
        let (ss, sa, ..) = dep_off(&[g(BS::ALL, BA::COMMON, BS::ALL, BA::COMMON)]).unwrap();
        assert_eq!((ss, sa), (S::ALL_COMMANDS, A::MEMORY_WRITE));
        // SPLIT, ray tracing and unknown sync bits: every stage.
        for bit in [BS::SPLIT, BS::RAYTRACING, 0x200_0000] {
            assert_eq!(sync_scope(bit), S::ALL_COMMANDS, "{bit:#x}");
        }
        // A sync that doesn't perform the access gets the access's stages
        // (VUID VkMemoryBarrier2-dstAccessMask-03903 and siblings).
        let (_, _, ds, _) =
            dep_off(&[g(BS::COPY, BA::COPY_DEST, BS::COPY, BA::UNORDERED_ACCESS)]).unwrap();
        assert!(ds.contains(S::COPY) && ds.intersects(SHADERS));
    }

    #[test]
    fn vk_cpu_enhanced_shader_read_to_uav_makes_shader_writes_visible() {
        use barrier_access as BA;
        use barrier_sync as BS;
        // The exposure histogram (main 12-12): atomics, then a
        // SHADER_RESOURCE -> UNORDERED_ACCESS barrier, then the read.
        let (ss, sa, ds, da) = dep_off(&[g(
            BS::ALL_SHADING,
            BA::SHADER_RESOURCE,
            BS::ALL_SHADING,
            BA::UNORDERED_ACCESS,
        )])
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER));
        assert!(sa.contains(A::SHADER_WRITE));
        assert!(ds.contains(S::COMPUTE_SHADER));
        assert!(da.contains(A::SHADER_READ));
        // Shader reads -> shader reads: still no barrier (read to read).
        assert_eq!(
            dep_off(&[g(
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
                BS::ALL_SHADING,
                BA::SHADER_RESOURCE,
            )]),
            None
        );
        // Shader reads -> render target: the target's writes wait for the
        // reads, nothing to make visible.
        let (_, sa, ..) = dep_off(&[g(
            BS::ALL_SHADING,
            BA::SHADER_RESOURCE,
            BS::RENDER_TARGET,
            BA::RENDER_TARGET,
        )])
        .unwrap();
        assert!(!sa.contains(A::SHADER_WRITE));
        // A copy before (no shader stage): no shader writes to make visible.
        let (_, sa, ..) =
            dep_off(&[g(BS::COPY, BA::COPY_SOURCE, BS::COPY, BA::COPY_DEST)]).unwrap();
        assert!(!sa.contains(A::SHADER_WRITE));
    }

    #[test]
    fn vk_cpu_writes_after_reads_wait_for_the_reads() {
        // A pixel-shader resource becoming a render target: the colour writes
        // must not start before the reads end (write-after-read). An
        // execution dependency, nothing to make visible.
        // (With the clear fence, our clears of the target wait too.)
        let war = [t(state::PIXEL_SHADER_RESOURCE, state::RENDER_TARGET)];
        assert_eq!(
            dep_off(&war),
            Some((S::FRAGMENT_SHADER, A::NONE, RT_STATE.0, A::NONE))
        );
        assert_eq!(
            dep_unfenced(&war, false),
            Some((
                S::FRAGMENT_SHADER,
                A::NONE,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::NONE
            ))
        );
        // Read -> read still records nothing.
        assert_eq!(
            dep_off(&[t(state::COPY_SOURCE, state::PIXEL_SHADER_RESOURCE)]),
            None
        );
    }

    fn t(before: u32, after: u32) -> ConsoleBarrier {
        ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before,
            after,
        }
    }

    #[test]
    fn vk_cpu_barriers_are_narrowed_from_the_states() {
        // RT -> PS resource: colour writes (and our clears of the target,
        // with the clear fence) to fragment reads, nothing else.
        let rt = [t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE)];
        let (ss, sa, ds, da) = dep_off(&rt).unwrap();
        assert_eq!((ss, sa), RT_STATE);
        assert_eq!((ds, da), (S::FRAGMENT_SHADER, A::SHADER_READ));
        let (ss, sa, ..) = dep_unfenced(&rt, false).unwrap();
        assert_eq!(
            (ss, sa),
            (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
        );
        // Copy dest -> vertex/constant + index (GENERIC_READ-like): never ALL_COMMANDS.
        let (ss, sa, ds, _) = dep_off(&[t(
            state::COPY_DEST,
            state::VERTEX_AND_CONSTANT_BUFFER | state::INDEX_BUFFER,
        )])
        .unwrap();
        assert_eq!(sa, A::TRANSFER_WRITE);
        assert!(!ss.contains(S::ALL_COMMANDS) && !ds.contains(S::ALL_COMMANDS));
        assert!(ds.contains(S::INDEX_INPUT | S::VERTEX_ATTRIBUTE_INPUT));
        // Read -> read needs no barrier (D3D12 allows it as a no-op).
        assert_eq!(
            dep_off(&[t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE)]),
            None
        );
        // Several barriers in one call merge into one dependency.
        let (_, sa, ds, _) = dep_off(&[
            t(state::UNORDERED_ACCESS, state::INDIRECT_ARGUMENT),
            t(state::DEPTH_WRITE, state::DEPTH_READ),
        ])
        .unwrap();
        assert!(sa.contains(A::SHADER_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE));
        assert!(ds.contains(S::DRAW_INDIRECT | S::EARLY_FRAGMENT_TESTS));
        // UAV barrier: shader writes to shader reads and writes.
        let (ss, sa, ds, da) = dep_off(&[ConsoleBarrier::Uav {
            image: None,
            buffer: None,
        }])
        .unwrap();
        assert!(ss.contains(S::COMPUTE_SHADER) && sa.contains(A::SHADER_WRITE));
        assert!(ds.contains(S::FRAGMENT_SHADER) && da.contains(A::SHADER_READ | A::SHADER_WRITE));
        // COMMON and unknown bits are the full barrier.
        let (ss, ..) = dep_off(&[t(state::COMMON, state::COPY_SOURCE)]).unwrap();
        assert_eq!(ss, S::ALL_COMMANDS);
        let (ss, ..) = dep_off(&[t(state::STREAM_OUT, state::COPY_SOURCE)]).unwrap();
        assert_eq!(ss, S::ALL_COMMANDS);
    }

    #[test]
    fn vk_gpu_prelude_zeroes_and_tracker_barriers_are_vvl_clean() {
        // Images made this submission: UNDEFINED -> GENERAL and zero, then the
        // title's barriers; the zeroes read back. Nothing for VVL to say.
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let dev = &k.dev;
        let d = &dev.device;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let make = |format, usage| {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })
                .mip_levels(2)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(
                    usage | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
                );
            // SAFETY: valid create info; freed below.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                let memory = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(ty),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                (image, memory)
            }
        };
        let colour = make(
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        );
        let depth = make(
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let buf = dev
            .buffer(
                256,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                host,
            )
            .unwrap();
        buf.words().fill(0xFFFF_FFFF);
        let back = dev
            .buffer(64, vk::BufferUsageFlags::TRANSFER_DST, host)
            .unwrap();
        back.words().fill(0xFFFF_FFFF);

        let prelude = Prelude::default();
        prelude.add_image(colour.0, vk::ImageAspectFlags::COLOR, true);
        prelude.add_image(depth.0, vk::ImageAspectFlags::DEPTH, true);
        prelude.add_buffer_zero(buf.buffer, 64, 128);
        assert_eq!(prelude.pending(), 3);
        let mut tracker = Tracker::new();
        dev.once(|cb| {
            prelude.record(d, cb);
            tracker.barrier(
                d,
                cb,
                &[
                    t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE),
                    t(state::COPY_DEST, state::COPY_SOURCE),
                ],
            );
            tracker.barrier(
                d,
                cb,
                &[t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE)],
            );
            // Enhanced barriers, a sync-only one and a write-after-read:
            // each must be VVL-clean (stages cover their accesses).
            tracker.barrier(
                d,
                cb,
                &[
                    g(
                        barrier_sync::COMPUTE_SHADING,
                        barrier_access::UNORDERED_ACCESS,
                        barrier_sync::EXECUTE_INDIRECT,
                        barrier_access::INDIRECT_ARGUMENT,
                    ),
                    g(
                        barrier_sync::COPY,
                        barrier_access::COPY_DEST,
                        barrier_sync::COPY,
                        barrier_access::UNORDERED_ACCESS,
                    ),
                ],
            );
            tracker.barrier(
                d,
                cb,
                &[g(
                    barrier_sync::COMPUTE_SHADING,
                    barrier_access::NO_ACCESS,
                    barrier_sync::COPY,
                    barrier_access::NO_ACCESS,
                )],
            );
            tracker.barrier(d, cb, &[t(state::PIXEL_SHADER_RESOURCE, state::COPY_DEST)]);
            let r = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                })];
            // SAFETY: recording; everything lives until `once` waits.
            unsafe {
                d.cmd_copy_image_to_buffer(cb, colour.0, vk::ImageLayout::GENERAL, back.buffer, &r)
            };
            dev.host_read_barrier(cb);
        })
        .unwrap();
        assert_eq!(prelude.pending(), 0, "record drains the prelude");
        assert_eq!(tracker.recorded, 4, "read -> read records nothing");
        assert_eq!(back.words()[..16], [0; 16], "the colour image reads zero");
        let w = buf.words();
        assert!(w[..16].iter().all(|&x| x == 0xFFFF_FFFF), "before the fill");
        assert!(w[16..48].iter().all(|&x| x == 0), "the zeroed range");
        assert!(w[48..].iter().all(|&x| x == 0xFFFF_FFFF), "after the fill");
        // A second record with nothing added records nothing.
        dev.once(|cb| prelude.record(d, cb)).unwrap();
        // SAFETY: idle; ours.
        unsafe {
            for (image, memory) in [colour, depth] {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
        }
        dev.free(&buf);
        dev.free(&back);
        k.vvl_check().unwrap();
    }

    /// Objective 1 (`VICTORY_VK_CLEAR_FENCE`, runs 2268/2279/2280): a
    /// render-target barrier, legacy or enhanced, orders and makes visible
    /// our clears of the target (`vkCmdClearColorImage`: the `CLEAR`
    /// stage's transfer write), as depth and UAV ones did; and the
    /// console's colour/depth drain waits for transfers. Off: the old
    /// mapping, which named no clear.
    #[test]
    fn vk_cpu_clear_fence_rt_barriers_cover_clears() {
        use barrier_access as BA;
        use barrier_sync as BS;
        assert!(clear_fence_on());
        let (s, a) = state_scope(state::RENDER_TARGET);
        assert!(s.contains(S::CLEAR) && a.contains(A::TRANSFER_WRITE));
        let (s, a) = state_scope_fenced(state::RENDER_TARGET, false);
        assert!(!s.intersects(S::ALL_TRANSFER) && !a.contains(A::TRANSFER_WRITE));
        assert!(access_scope(BA::RENDER_TARGET).contains(A::TRANSFER_WRITE));
        assert!(!access_scope_fenced(BA::RENDER_TARGET, false).contains(A::TRANSFER_WRITE));
        // Clear-covering source: the stage the clear runs in (`CLEAR`, or
        // `ALL_TRANSFER`, which contains it), and its write.
        let covers = |d: Dep| {
            let (ss, sa, ..) = d.unwrap();
            ss.intersects(S::CLEAR | S::ALL_TRANSFER) && sa.contains(A::TRANSFER_WRITE)
        };
        let rt_srv = [
            t(state::RENDER_TARGET, state::PIXEL_SHADER_RESOURCE),
            t(state::RENDER_TARGET, state::NON_PIXEL_SHADER_RESOURCE),
            g(
                BS::RENDER_TARGET,
                BA::RENDER_TARGET,
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::RENDER_TARGET,
                BA::RENDER_TARGET,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
        ];
        for b in rt_srv {
            for block in [false, true] {
                for flush in [false, true] {
                    for dirty in [0, BOTH] {
                        let d = Tracker::dependency_fenced(&[b], block, flush, dirty, true);
                        assert!(covers(d), "{b:?} {block} {flush} {dirty}");
                        let d = Tracker::dependency_fenced(&[b], block, flush, dirty, false);
                        assert!(!covers(d), "off: {b:?} {block} {flush} {dirty}");
                    }
                }
            }
            // The default (tests: fence on) is the fenced mapping.
            assert_eq!(
                dep_flush(&[b], 0),
                Tracker::dependency_fenced(&[b], true, true, 0, true)
            );
        }
        // A sync-only render-target / depth barrier under the console flush
        // (Drain CB / DB): it waits for transfers too.
        for sync in [BS::RENDER_TARGET, BS::DEPTH_STENCIL] {
            let b = [g(sync, BA::NO_ACCESS, BS::PIXEL_SHADING, BA::NO_ACCESS)];
            let (ss, ..) = Tracker::dependency_fenced(&b, true, true, 0, true).unwrap();
            assert!(ss.contains(S::ALL_TRANSFER), "{sync:#x}");
            let (ss, ..) = Tracker::dependency_fenced(&b, true, true, 0, false).unwrap();
            assert!(!ss.intersects(S::ALL_TRANSFER), "off {sync:#x}");
        }
        // The fence leaves non-render-target barriers alone.
        for b in [
            t(state::UNORDERED_ACCESS, state::PIXEL_SHADER_RESOURCE),
            t(state::COPY_DEST, state::PIXEL_SHADER_RESOURCE),
            g(
                BS::COMPUTE_SHADING,
                BA::UNORDERED_ACCESS,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
        ] {
            assert_eq!(
                Tracker::dependency_fenced(&[b], true, true, BOTH, true),
                Tracker::dependency_fenced(&[b], true, true, BOTH, false),
                "{b:?}"
            );
        }
    }

    /// Objective 1: a list begins with shader writes outstanding
    /// (`LIST_START_DIRTY`; the console doesn't flush between
    /// `ExecuteCommandLists`), so a sourced read-to-read, `NO_ACCESS` or
    /// release-half barrier at the head of a list flushes the earlier
    /// lists' shader writes under the console block and flush. With
    /// nothing outstanding (later in the list) the read-to-read stays none.
    #[test]
    fn vk_cpu_list_start_dirty_flushes_head_of_list_barriers() {
        use barrier_access as BA;
        use barrier_sync as BS;
        assert_eq!(LIST_START_DIRTY, BOTH);
        let reads = [
            g(
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
            ),
            g(
                BS::PIXEL_SHADING,
                BA::SHADER_RESOURCE,
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
            ),
            t(
                state::NON_PIXEL_SHADER_RESOURCE,
                state::PIXEL_SHADER_RESOURCE,
            ),
            t(state::PIXEL_SHADER_RESOURCE, state::COPY_SOURCE),
        ];
        for b in reads {
            let (ss, sa, ds, da) =
                dep_flush(&[b], LIST_START_DIRTY).unwrap_or_else(|| panic!("{b:?}"));
            assert!(sa.contains(A::SHADER_WRITE), "{b:?}");
            assert!(
                ss.intersects(S::COMPUTE_SHADER | S::FRAGMENT_SHADER),
                "{b:?}"
            );
            assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY), "{b:?}");
            assert_eq!(dep_flush(&[b], 0), None, "{b:?}");
        }
        // Sync-only and release halves: made memory dependencies.
        for b in [
            g(
                BS::COMPUTE_SHADING,
                BA::NO_ACCESS,
                BS::PIXEL_SHADING,
                BA::NO_ACCESS,
            ),
            g(
                BS::COMPUTE_SHADING,
                BA::SHADER_RESOURCE,
                BS::NONE,
                BA::NO_ACCESS,
            ),
        ] {
            let (_, sa, ds, da) =
                dep_flush(&[b], LIST_START_DIRTY).unwrap_or_else(|| panic!("{b:?}"));
            assert!(sa.contains(A::SHADER_WRITE), "{b:?}");
            assert_eq!((ds, da), (S::ALL_COMMANDS, EVERY), "{b:?}");
            let (_, sa, ..) = dep_flush(&[b], 0).unwrap();
            assert!(!sa.contains(A::SHADER_WRITE), "{b:?}");
        }
        // No `SyncBefore`: nothing to flush, at the head of a list too.
        let acquire = [g(
            BS::NONE,
            BA::NO_ACCESS,
            BS::PIXEL_SHADING,
            BA::SHADER_RESOURCE,
        )];
        assert_eq!(dep_flush(&acquire, LIST_START_DIRTY), None);
        // Without the console flush the start state changes nothing.
        for b in reads {
            assert_eq!(
                Tracker::dependency_dirty(&[b], true, false, LIST_START_DIRTY),
                Tracker::dependency_dirty(&[b], true, false, 0),
                "{b:?}"
            );
        }
    }

    #[test]
    fn vk_cpu_console_block_narrow_keeps_release_aliasing_common_all_commands() {
        use barrier_access as BA;
        use barrier_sync as BS;
        use vk::PipelineStageFlags2 as S;
        let dep_narrow = |b: ConsoleBarrier| {
            Tracker::dependency_fenced_narrow(&[b], true, true, DIRTY_COMPUTE, true, true).unwrap()
        };
        let dep_wide = |b: ConsoleBarrier| {
            Tracker::dependency_fenced_narrow(&[b], true, true, DIRTY_COMPUTE, true, false).unwrap()
        };
        // Release half (sync_after == NONE) stays ALL_COMMANDS.
        let rel = ConsoleBarrier::Global {
            sync_before: BS::COMPUTE_SHADING,
            sync_after: BS::NONE,
            access_before: BA::UNORDERED_ACCESS,
            access_after: BA::NO_ACCESS,
        };
        assert_eq!(dep_narrow(rel).2, S::ALL_COMMANDS);
        // Aliasing stays ALL_COMMANDS.
        let alias = ConsoleBarrier::Aliasing {
            before: None,
            after: None,
        };
        assert_eq!(dep_narrow(alias).2, S::ALL_COMMANDS);
        // Global sync_after == ALL stays ALL_COMMANDS.
        let g_all = ConsoleBarrier::Global {
            sync_before: BS::COMPUTE_SHADING,
            sync_after: BS::ALL,
            access_before: BA::UNORDERED_ACCESS,
            access_after: BA::SHADER_RESOURCE,
        };
        assert_eq!(dep_narrow(g_all).2, S::ALL_COMMANDS);
        // Transition to COMMON stays ALL_COMMANDS.
        let t_common = ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::RENDER_TARGET,
            after: state::COMMON,
        };
        assert_eq!(dep_narrow(t_common).2, S::ALL_COMMANDS);
        // Explicit narrow Global (COMPUTE -> COMPUTE) narrows dst (keeps DRAW_INDIRECT).
        let g_narrow = ConsoleBarrier::Global {
            sync_before: BS::COMPUTE_SHADING,
            sync_after: BS::COMPUTE_SHADING,
            access_before: BA::UNORDERED_ACCESS,
            access_after: BA::SHADER_RESOURCE,
        };
        assert_eq!(dep_wide(g_narrow).2, S::ALL_COMMANDS);
        let d_g = dep_narrow(g_narrow).2;
        assert!(!d_g.contains(S::ALL_COMMANDS), "{d_g:?}");
        assert!(
            d_g.contains(S::COMPUTE_SHADER | S::DRAW_INDIRECT),
            "{d_g:?}"
        );
        // Explicit narrow Transition (RENDER_TARGET -> PIXEL_SHADER_RESOURCE) narrows dst.
        let t_narrow = ConsoleBarrier::Transition {
            image: None,
            buffer: None,
            subresource: 0,
            before: state::RENDER_TARGET,
            after: state::PIXEL_SHADER_RESOURCE,
        };
        assert_eq!(dep_wide(t_narrow).2, S::ALL_COMMANDS);
        let d_t = dep_narrow(t_narrow).2;
        assert!(!d_t.contains(S::ALL_COMMANDS), "{d_t:?}");
        assert!(
            d_t.contains(S::FRAGMENT_SHADER | S::DRAW_INDIRECT),
            "{d_t:?}"
        );
        // Console flush (src SHADER_WRITE) is still preserved.
        assert!(
            dep_narrow(g_narrow)
                .1
                .contains(vk::AccessFlags2::SHADER_WRITE)
        );
    }
}
