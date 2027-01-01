//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::readers::Readers;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, GS_TABLE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;
/// Hardware ray tracing (`VICTORY_HW_RT=1` / `VICTORY_VK_HW_RT=1`): the
/// console's traversal loops lifted to DXR 1.1 `RayQuery` (sandbar
/// hwrt-direct 1f07fbe34 + 7bbd5e56b; ported from Leslie-d-a/VIctory-NVIDIA-HWRT
/// 570a7f7c; original by dakisback2 85b0b11b, GPL-3.0).
#[path = "rayquery.rs"]
pub(super) mod rayquery;

/// Merged geometry stages (upstream PR #1924).
mod geometry;

/// View addresses for descriptors read as data.
mod views;

/// Wide UAV stores as dword stores (`VICTORY_SPLIT_WIDE_STORES`).
pub(super) mod split;

/// Title memory by address (`global_*`, `s_load_*` through `resource::MEMORY`).
mod memory;
/// The program's own mesh output counts (`VICTORY_MESH_COUNTS`).
mod mesh_counts;

/// Scalar buffer loads from raw views four dwords at a time
/// (`VICTORY_WIDE_SCALAR_LOADS`).
mod wide_loads;
// Renderer port 5 (`VICTORY_PORT_CBV=1`): tables' constant buffers read as raw bytes.
mod memory_ops;
pub(super) mod point_round;
pub(crate) mod raw_cbv;

/// 16-bit halves moved as bits (`VICTORY_HALVES_AS_BITS`), after fxceless 58de9bf4.
#[path = "halves.rs"]
mod halves;

/// Samplers picked from immediate ones by control flow, a child module too.
#[path = "sampler_choice.rs"]
mod sampler_choice;

/// Upstream #3325, #3333, #3349, #3351, #3364 (`VICTORY_DPP_REV_SRC1`, `_HALF_STRADDLE`,
/// `_SMEM_ALIGN`, `_CODE_RECORDS`, `_OPSEL_VOP3`; on unless `=0`).
mod dpp_rev;
// `VICTORY_SLOT_VIEW`: heap-picked views through the host's table (structural item 2b-1).
pub(crate) mod record_views;
pub(crate) mod slot_view;
// `VICTORY_VK_BINDLESS_VIEWS`: views through the vk host's view table (T3.1).
pub(crate) mod bindless;
// T3.4 P1 (`VICTORY_WAVE_WATERFALL_LOCAL`): waterfall loops are half-local.
pub(super) mod waterfall;
// T3.4 P2 (`VICTORY_SHADER_F16_NATIVE`): packed f16 math as native f16vec2 SPIR-V.
mod f16_native;
// Wave 10C (`VICTORY_WAVE_EXCHANGE_OPT`): two host waves exchange in alternating arrays.
pub(super) mod exchange;
// Wave 13B (`VICTORY_SHADER_NAN_SCRUB=1`): NaN/Inf colours and float image stores as 0.
pub(crate) mod nan_scrub;
// `VICTORY_MUL_CLASS_SLICE`: exact legacy multiplies only where a class test can tell.
pub(crate) mod class_slice;
// `VICTORY_PAIR_TURNS`: what needs no other lane runs one console lane at a time.
pub(super) mod turns;
// The blocks every thread of a group of several console waves runs as often: where the split
// form's own group barriers may go.
pub(super) mod group_all;

// The lowering itself, by what an instruction or a step is about (each file says what it holds).
mod arith;
mod compare;
mod cross_lane;
mod exports;
mod flow;
pub(super) mod handles;
mod inputs;
mod integer;
mod interp;
mod lds;
mod regions;
mod scalar;
mod settings;
mod smem;
mod valu;
mod valu16;
mod values;
mod wave_sections;

use inputs::{half_outputs, input_packs, packed_half};
use lds::{GS_ALLOC_REQ, is_lds};
pub(super) use regions::{
    LANE_MASK, MASK_ELSEWHERE, PARTED_SYNC, all_lane_blocks, branches_around, lane_branches,
    needs_every_lane, reads_mask_as_data, wave_local, writes_uavs,
};
use regions::{
    MaskData, WaveLds, branch_regions, lane_constant_masks, lane_uniform, lds_meetings,
    regions_where,
};
use sampler_choice::constant_samplers;
pub(crate) use settings::host_float;
use settings::{
    FIRST_HALF_PAIRS, LOCAL_ANY, LOCAL_WAVES, PAIRS, f16_nearest_on, meeting_mode, need,
    own_bits_on, wave_lds_on,
};
#[cfg(test)]
pub(super) use settings::{LAST_BARRIERS, TEST_F16_NEAREST, TEST_HOST_WAVE};
pub(super) use settings::{
    PAIR_CAUSES, host_max_wave, take_needs, with_first_half_pairs, with_local_waves,
    with_local_waves_any, with_pairs,
};
#[cfg(test)]
pub(crate) use settings::{TEST_HOST_FLOAT, TEST_KHR_DERIVATIVES};
pub use settings::{
    host_khr_derivatives, host_nvidia, set_host_khr_derivatives, set_host_max_wave, set_host_nvidia,
};
use valu16::inline_f16;

type Why = &'static str;

/// Why a `v_interp_p1*` result has no value of its own: only its second
/// half reads it (see [`Lower::interp`]).
pub(super) const FIRST_HALF: Why = "the first half of an interpolation";

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    /// See [`super::HostShader::half_views`].
    pub half_views: Vec<(u8, u32)>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// See [`super::RayQueries::tlas_srvs`].
    pub tlas_srvs: Vec<(u8, u8, u32)>,
    /// Ray queries lifted to `RayQuery`, of the traversal loops found
    /// ([`rayquery::Plan::counts`]), and why the first one left was not.
    pub ray_queries: super::RayQueries,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Whether the program declares the host's early depth-stencil test.
    #[cfg(test)]
    pub early_depth: bool,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
    /// Geometry: what the shader declares (its primitives and limits).
    pub geometry: Option<super::shader::Geometry>,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

impl From<Why> for Stop {
    fn from(why: Why) -> Self {
        unsupported(0, why)
    }
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    // Hardware ray tracing (`super::hw_rt`, off: an empty plan, and the
    // program lowers as before): the traversal loops lifted to `RayQuery`.
    let rq = rayquery::analyze(parts);
    if !rq.is_active() {
        let mut l = lower_with(parts, rayquery::Plan::default())?;
        l.ray_queries = rq.counts();
        return Ok(l);
    }
    let counts = rq.counts();
    // A program the lifted form does not lower is lowered as it was: the
    // software traversal (`intersect.rs`), every query of it.
    let refused = match lower_with(parts, rq) {
        Ok(mut l) => {
            l.ray_queries = counts;
            return Ok(l);
        }
        Err(e) => rayquery::lowering_refused(&e),
    };
    let mut l = lower_with(parts, rayquery::Plan::default())?;
    l.ray_queries = super::RayQueries {
        found: counts.found,
        why: Some(refused),
        ..Default::default()
    };
    Ok(l)
}

fn lower_with(parts: &Parts, rq: rayquery::Plan) -> Result<Lowered, ShaderError> {
    let plan = geometry::at_emit(parts)?;
    let mut bad = HashMap::new();
    loop {
        let _span = crate::phase::enter(crate::phase::Phase::Lower);
        match Lower::new(parts, &bad, plan.as_ref(), rq.clone()).run() {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// See [`Self::readers`].
    readers: std::cell::OnceCell<Readers>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// Table places moving halves, and those every access moves halves through ([`halves`]).
    half_views: BTreeSet<(u8, u32)>,
    halves_only: BTreeSet<(u8, u32)>,
    /// The program classifies floats (`v_cmp(x)_class_f32/f16`): it expects
    /// NaN and infinities, so its legacy multiplies keep `0 * x = 0`
    /// exactly ([`Self::legacy_mul`]; vodka f9586a2).
    class_check: bool,
    /// With `class_check`: the values tied to the class tests, whose multiplies alone keep the
    /// exact form on that account ([`class_slice`]); `None`: every multiply of the program.
    class_tied: Option<HashSet<Value>>,
    samplers: Vec<[u32; 4]>,
    /// Samplers the code picks from immediate ones by control flow, by the
    /// handle [`Lower::handle`] gives for them (the first choice's): the
    /// register the join picks, and each choice's register and handle.
    sampler_choices: HashMap<V, (V, Vec<(u32, V)>)>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    /// Merged geometry stages: ring accesses and stream messages.
    geo: geometry::Geo<'a>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// `VICTORY_RECORD_VIEWS`: the host index of each descriptor load and
    /// dword, made once in the load's block ([`Lower::heap_index`]), and whose it is
    /// ([`Lower::view_of`]).
    record_view_at: HashMap<(Site, u8, u8), V>,
    /// The same for views at a user-data address (parameter, dword) and a
    /// constant byte offset, made in the entry block.
    record_view_entry: HashMap<(usize, u32, u32), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// Per-barrier UAV-global fence set (`VICTORY_SHADER_BARRIER_UAV_REACH`).
    /// `None`: fall back to shader-global `writes_uavs`.
    uav_barriers: Option<HashSet<(usize, usize)>>,
    /// The source DPP fetched for the current instruction, and its index
    /// (`lower/dpp_rev.rs`).
    src0: Option<(V, usize)>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves).
    split_lds: bool,
    /// A program whose group is one wave, here as on the console: where its lanes wait for each
    /// other around their LDS accesses.
    wave_lds: Option<WaveLds>,
    /// Cached [`all_lane_blocks`] for `self.x.st` (computed at most once per lowering).
    all_blocks: std::cell::OnceCell<Option<Vec<bool>>>,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and whether the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)>,
    /// A console wave run as two host waves in a group of several console waves: per IR block
    /// whether every thread of the group runs it as often ([`group_all`]), where the group
    /// barriers of this form may go; and the first block that got one elsewhere.
    group_all: Option<Vec<bool>>,
    parted_sync: Option<usize>,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// The exchange arrays ([`exchange`]).
    xsets: exchange::Sets,
    /// Hoisted descriptor table base slot indices (`base_bytes >> shift`), keyed by
    /// `(param, dword, shift)` and emitted once in `self.s.entry`.
    slot_bases: HashMap<(usize, u32, u32), V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Latch blocks whose iteration the branch into them counted
    /// ([`Self::branch_latch`]): the counter's next value by latch IR block,
    /// the header's incoming value from the latch.
    latched: HashMap<usize, V>,
    /// Two console lanes per host thread ([`with_pairs`]).
    paired: bool,
    /// [`Self::paired`]: the console half (0: lanes 0-31) whose lane the per-lane fields hold.
    half: u32,
    /// [`Self::paired`]: the other half's per-lane fields.
    other: Option<Box<HalfState>>,
    /// [`Self::paired`]: a reduction asked for this half's lanes alone ([`Lower::shape`]).
    pair_inner: bool,
    /// The instruction being lowered (block, index).
    at_inst: (usize, usize),
    /// [`Self::paired`], a group of several console waves: IR blocks whose `s_barrier` some
    /// waves of the group may not reach (it lies where a wave-wide branch, a wave-wide loop
    /// exit or an early end parts them). The host's group barrier there would wait for waves
    /// that never come and hang the card, so such a program is refused.
    parted: HashSet<usize>,
    /// The lifted ray queries (hardware ray tracing, [`rayquery`]); empty otherwise.
    rq: rayquery::Plan,
    /// `RayQuery` handle per lifted query.
    rq_handles: HashMap<usize, V>,
    /// Selector join per merged query ([`rayquery::MergedQuery`]).
    rq_merge_phis: HashMap<usize, V>,
    /// Wave 25A (`rq_miss_guard`): per lifted query with an active-mask guard, whether the
    /// lane traced it (an `i1` join after the loop).
    rq_traced: HashMap<usize, V>,
    /// `(tlas_root_slot, table_root_slot, table_dword)` of the lifted queries.
    tlas_srvs: Vec<(u8, u8, u32)>,
    /// [`Self::paired`], per stretch run one console lane at a time ([`Structured::turns`]): its
    /// loop, once it is entered.
    turns: Vec<Option<turns::Loop>>,
    /// The stretch of each IR block (empty without any).
    turn_of: Vec<Option<usize>>,
    /// The stretch whose lane (the one whose turn it is) the per-lane fields hold.
    turn: Option<usize>,
    /// Joins in scalar registers that are the wave's numbers ([`turns::wave_joins`]).
    wave_joins: HashSet<Value>,
    /// A turn asked for the other half's lane: the program is not lowered so.
    turn_broken: bool,
}

/// Default loop iteration limit: `0` (uncapped). Loops run until their own
/// exit condition, matching console execution. If `VICTORY_SHADER_LOOP_LIMIT`
/// is set to a non-zero count, each loop header counts iterations up to that
/// cap: a lane reaching the limit at a conditional back edge (or a latch block
/// only such a branch reaches, [`Lower::branch_latch`]) leaves via the loop's
/// natural exit; at any other plain jump back it leaves through `abort_block`.
pub(super) const LOOP_LIMIT: u32 = 0;

/// What one console lane of a host thread holds that the other does not ([`with_pairs`]):
/// its values, lane bits and the booleans built from them, its phis, its descriptors, its
/// console lane. [`Lower`] holds the current half's in its own fields and swaps them.
#[derive(Default)]
struct HalfState {
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    lane_fail: HashMap<Value, Why>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    strides: HashMap<(usize, Site, u8), V>,
    src0: Option<(V, usize)>,
    clane: Option<V>,
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

impl<'a> Lower<'a> {
    /// With `rq` the ray queries lifted to `RayQuery` ([`rayquery::analyze`]):
    /// the analyses below leave out what the lifted loops were (their LDS
    /// stack, their lane reads), which the program no longer runs.
    fn new(
        x: &'a Parts<'a>,
        bad: &'a HashMap<Value, Why>,
        plan: Option<&'a geometry::GsOutputs>,
        rq: rayquery::Plan,
    ) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        s.geometry = x.geometry;
        // The console's early depth test, where it asks for one and the rule gives it
        // (`VICTORY_EARLY_DEPTH` and its guards, [`super::early_depth_of`]): DXIL's
        // ForceEarlyDepthStencil, SPIR-V's `EarlyFragmentTests`.
        if let StageIo::Ps {
            db_shader_control, ..
        } = &x.native.io
            && super::early_depth_of(
                *db_shader_control,
                &s.outputs,
                writes_uavs(p),
                super::EarlyDepthRule::now(),
            ) == super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        // (with ray queries lifted: what the program still runs, not the
        // traversal loops it no longer has, [`rayquery::Plan::is_eliminated`])
        let rq_ref = &rq;
        let insts = || {
            p.blocks.iter().enumerate().flat_map(move |(b, blk)| {
                blk.insts
                    .iter()
                    .enumerate()
                    .filter(move |&(i, _)| !rq_ref.is_eliminated(b, i))
                    .map(|(_, inst)| inst)
            })
        };
        // (a lifted program's masks that stay constant per lane were the traversal's)
        let lane_constant_masks = |st: &Structured| !rq_ref.is_active() && lane_constant_masks(st);
        // (a lifted program whose only LDS was the traversal's stack has none)
        let live_lds = !rq_ref.is_active()
            || insts().any(|i| {
                matches!(i.fields, Fields::Ds { .. })
                    && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
            });
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        // with two host waves a console wave in groups of several: where their barriers may go
        let mut sync_at: Option<Vec<bool>> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        // its exchanges in arrays of their own ([`exchange`])
        let mut xsets_on = false;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        // Two console lanes per host thread (`with_pairs`): console wave64 compute in groups
        // of whole console waves, on hosts of 32-lane waves.
        let paired = PAIRS.get()
            && x.native.wave64
            && host_max_wave() == 32
            && matches!(x.native.io, StageIo::Cs(cs) if cs.threads.iter().product::<u32>() % 64 == 0);
        if paired && let StageIo::Cs(cs) = x.native.io {
            let group = cs.threads.iter().product::<u32>();
            // half the threads; `thread_id` gives each its console thread back
            s.threads = Some([group / 2, 1, 1]);
            s.lds_dwords = if live_lds { cs.lds_bytes() / 4 } else { 0 };
            console_lanes = true;
            // console threads go to host waves 64 at a time (`wave_base`; no LDS counter: the
            // host group is one-dimensional, its waves runs of 32 flat ids)
            halves = Some(u32::MAX);
            s.wave_size = Some(32);
        } else if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = if live_lds { cs.lds_bytes() / 4 } else { 0 };
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || n.starts_with("v_permlane")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31). Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_(b)permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64
                && host_max_wave() == 32
                && (console_lanes || one_wave && s.lds_dwords > 0)
            {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || n.starts_with("ds_bpermute")
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                let mut why_parted = false;
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    // Several console waves: the barriers go only where every thread of the
                    // group gets as often, not inside a branch or loop whose condition differs
                    // between the console waves ([`group_all`]; one console wave: its lanes'
                    // blocks).
                    let groups = |all: &Vec<bool>| {
                        if group > 64 {
                            group_all::group_all(p, x.st, &cs)
                        } else {
                            Some(group_all::GroupAll {
                                all: all.clone(),
                                looped: vec![false; all.len()],
                            })
                        }
                    };
                    if let Some(all) = all_lane_blocks(x.st)
                        && let Some(g) = groups(&all)
                    {
                        let lds_at = |b: usize| {
                            p.blocks[b]
                                .insts
                                .iter()
                                .enumerate()
                                .any(|(k, inst)| lds(inst) && !rq_ref.is_eliminated(b, k))
                        };
                        let ok = (0..p.blocks.len())
                            .all(|b| !lds_at(b) || g.all.get(b).copied().unwrap_or(false));
                        // (LDS in a loop the console waves leave at different iterations: a
                        // barrier there is not met by every thread, one around it orders
                        // nothing inside)
                        let looped = (0..p.blocks.len())
                            .any(|b| lds_at(b) && g.looped.get(b).copied().unwrap_or(true));
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok
                            && !looped
                            && let Some(meet) = lds_meetings(p, x.st, &g.all)
                        {
                            lds_meet = Some((g.all.clone(), meet));
                            lds_ok = true;
                        }
                        if lds_ok && group > 64 {
                            sync_at = Some(g.all);
                        }
                        // (refused only for the console waves' parting, `VICTORY_WAVE_WHY`)
                        why_parted = !lds_ok
                            && group > 64
                            && ((0..p.blocks.len())
                                .all(|b| !lds_at(b) || all.get(b).copied().unwrap_or(false))
                                || lds_meetings(p, x.st, &all).is_some());
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false)
                                    && blk
                                        .insts
                                        .iter()
                                        .enumerate()
                                        .any(|(k, i)| lds(i) && !rq_ref.is_eliminated(b, k))
                                {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through two exchange dwords past the program's LDS
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                // (with `VICTORY_WAVE_EXCHANGE_OPT`, in arrays of their own
                                // where they fit D3D12's 32 KiB with the program's own)
                                xsets_on = exchange::fits(s.lds_dwords, group);
                                if !xsets_on {
                                    s.lds_dwords += 2 * group.div_ceil(64);
                                }
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") || n.starts_with("ds_bpermute") {
                            "ds_(b)permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        if why_parted {
                            why.push("LDS where the console waves of the group may part");
                        }
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if lds_meetings(p, x.st, &all).is_none() => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!(
                        "WAVE64-WHY group={group} lds={} [{}]",
                        s.lds_dwords > 0,
                        why.join(", ")
                    );
                }
            }
            if wave == 32 && x.native.wave64 {
                // console threads go to host waves in the order the waves take them (`wave_base`)
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
                s.prune_barriers = exchange::on() && (exchange.is_some() || split_lds);
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let uav_barriers = if writes_uavs
            && crate::emit_spirv::options::barrier_uav_reach()
            && insts().any(|i| i.name() == "s_barrier")
        {
            Some(regions::uav_barrier_set(p, |b, i| {
                rq_ref.is_eliminated(b, i)
            }))
        } else {
            None
        };
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = super::loop_limit() != 0
                && x.st
                    .exits
                    .iter()
                    .enumerate()
                    .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            let all = all_lane_blocks(x.st);
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let parted: HashSet<usize> = match x.native.io {
            StageIo::Cs(cs) if paired && cs.threads.iter().product::<u32>() > 64 => {
                let barriers = (0..p.blocks.len())
                    .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"));
                match branch_regions(x.st, true) {
                    Some(regions) => barriers
                        .filter(|&b| {
                            regions
                                .iter()
                                .any(|(_, r)| r.get(b).copied().unwrap_or(true))
                        })
                        .collect(),
                    None => barriers.collect(),
                }
            }
            _ => HashSet::new(),
        };
        let mut no_barrier = HashSet::new();
        if x.native.stage == HwStage::Es {
            // The barrier between the export and geometry halves of the
            // console's wave: the host's stages are apart already.
            no_barrier.extend(0..p.blocks.len());
        }
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        let accesses = |b: usize| {
            let insts = p.blocks[b].insts.iter().enumerate();
            insts
                .filter(|&(k, _)| !rq_ref.is_eliminated(b, k))
                .any(|(_, i)| is_lds(i))
        };
        let shared = (0..p.blocks.len()).any(accesses);
        let console_wave = if x.native.wave64 { 64 } else { 32 };
        // LDS in a group of one wave, on the console and here ([`WaveLds`]).
        let mut one_wave = false;
        match &x.native.io {
            StageIo::Cs(cs) => {
                let group = cs.threads.iter().product::<u32>();
                // (a pair's thread runs two lanes)
                let host = if paired { Some(64) } else { s.wave_size };
                one_wave = group <= console_wave && host.is_some_and(|w| group <= w);
            }
            // (a mesh stage names no wave size: every host's has 32 lanes at least)
            StageIo::Ms(ms) if ms.threads <= console_wave => {
                one_wave = ms.threads <= 32;
                // Two host waves: group barriers, as for compute above.
                if !one_wave
                    && shared
                    && host_max_wave() == 32
                    && let Some(all) = all_lane_blocks(x.st)
                {
                    let split = (0..p.blocks.len()).any(|b| accesses(b) && !all[b]);
                    let meet = split.then(|| lds_meetings(p, x.st, &all));
                    if meet != Some(None) {
                        lds_meet = meet.flatten().map(|m| (all, m));
                        split_lds = true;
                        s.prune_barriers = true;
                    }
                }
            }
            _ => {}
        }
        let wave_lds = (one_wave && shared && wave_lds_on()).then(|| WaveLds::new(x.st, accesses));
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            block: vec![None; p.blocks.len()],
            readers: std::cell::OnceCell::new(),
            cur: 0,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            half_views: BTreeSet::new(),
            halves_only: BTreeSet::new(),
            class_check: false,
            class_tied: None,
            samplers: Vec::new(),
            sampler_choices: HashMap::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> =
                    x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get()
                    && std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0")
                {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            geo: geometry::Geo::new(x, plan),
            handles: HashMap::new(),
            strides: HashMap::new(),
            record_view_at: HashMap::new(),
            record_view_entry: HashMap::new(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            uav_barriers,
            src0: None,
            console_lanes,
            split_lds,
            wave_lds,
            all_blocks: std::cell::OnceCell::new(),
            lds_meet,
            group_all: sync_at,
            parted_sync: None,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => lane_uniform(p, x.st, all),
                _ => HashSet::new(),
            },
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            exchange,
            clane: None,
            pair: None,
            xsets: exchange::Sets::new(xsets_on),
            slot_bases: HashMap::new(),
            halves,
            wave_base: None,
            flat: None,
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs | HwStage::Es | HwStage::Gs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            abort: None,
            latched: HashMap::new(),
            paired,
            half: 0,
            other: paired.then(Box::default),
            pair_inner: false,
            at_inst: (0, 0),
            parted,
            tlas_srvs: rq.tlas_bindings.clone(),
            rq,
            rq_handles: HashMap::new(),
            rq_merge_phis: HashMap::new(),
            rq_traced: HashMap::new(),
            turns: x.st.turns.iter().map(|_| None).collect(),
            turn_of: turns::by_block(x.st),
            turn: None,
            wave_joins: if x.st.turns.is_empty() {
                HashSet::new()
            } else {
                turns::wave_joins(p)
            },
            turn_broken: false,
        }
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        let p = self.x.p;
        #[cfg(test)]
        {
            LAST_BARRIERS.set((self.paired, Vec::new()));
            turns::LAST.set((self.paired, self.turns.len()));
        }
        self.halves_only = self.places_read_as_halves();
        self.class_check = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(class_slice::is_class_test);
        if self.class_check && class_slice::on() {
            self.class_tied = class_slice::tied(p);
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Lifted ray queries (hardware ray tracing) are lowered in one host
        // lane per console lane only.
        if self.rq.is_active() && self.paired {
            return Err(unsupported(0, "a lifted ray query with paired lanes"));
        }
        // Optional loop-header iteration counters (only when
        // `VICTORY_SHADER_LOOP_LIMIT` is non-zero). Not emitted for lifted
        // ray queries (their loop counts in `rayquery::query_rounds`) nor
        // blocks inside them (a callback's own loops get their counters in
        // `emit_ray_query`).
        if super::loop_limit() != 0 {
            for &b in &order {
                if self.rq.by_header.contains_key(&b) || self.rq.skipped_blocks.contains(&b) {
                    continue;
                }
                let header = p.blocks[b]
                    .preds
                    .iter()
                    .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
                if header {
                    let blk = self.block[b].expect("reachable");
                    let phi = self.s.m.phi(blk, self.s.t.i32);
                    self.counters.insert(b, (phi, Vec::new()));
                }
            }
        }
        self.cur = self.s.entry;
        self.find_sections();
        self.inputs()?;
        if self.paired {
            self.in_other(|l| l.inputs())?;
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            if self.rq.skipped_blocks.contains(&b) {
                continue;
            }
            if let Some(k) = self.turn_with(b) {
                self.turn_block(k, b)?;
                continue;
            }
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            if self.rq.by_header.contains_key(&b) {
                self.emit_ray_query(b)?;
                continue;
            }
            if let Some(mids) = self.rq.merged_by_block.get(&b).cloned() {
                for midx in mids {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.rq_merge_phis.insert(midx, v);
                }
            }
            self.block_phis(b);
            if self.paired {
                self.in_other(|l| l.block_phis(b));
            }
            if self.wave_lds.as_ref().is_some_and(|w| w.meet[b].0) {
                self.lanes_wait(b);
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                self.inst_halves(b, i)?;
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                        if self.paired {
                            self.in_other(|l| l.section_inst(b, j, i));
                        }
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            if self.wave_lds.as_ref().is_some_and(|w| w.meet[b].1) {
                self.lanes_wait(b);
            }
            self.tail[b] = Some(self.cur);
            match self.turns_after(b) {
                Some(k) => self.enter_turns(k)?,
                None => self.exit(b)?,
            }
        }
        if let Some(b) = self.parted_sync {
            return Err(unsupported(p.blocks[b].offset, PARTED_SYNC));
        }
        if self.turns.is_empty() {
            // (the second call finds the loop counters taken)
            if self.paired {
                self.in_other(|l| l.fill_phis())?;
            }
            self.fill_phis()?;
        } else {
            self.fill_all_phis()?;
            self.check_turns()?;
        }
        self.mesh_counts();
        // (the root views the clean-up leaves are those declared)
        self.s.clean_up();
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        // (the lifted queries' structures are root SRVs too, [`SLOT_TLAS_BASE`])
        let root_srvs = self
            .s
            .root_srvs
            .iter()
            .chain(&self.s.root_tlas)
            .map(|r| r.0)
            .collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let tlas_srvs = std::mem::take(&mut self.tlas_srvs);
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(test)]
        let nonuniform_handles = self.s.nonuniform_handles;
        #[cfg(test)]
        let wave_ops = self.s.flags & flags::WAVE_OPS != 0;
        #[cfg(test)]
        let early_depth = self.s.flags & flags::EARLY_DEPTH_STENCIL != 0;
        let captured = crate::emit_spirv::maybe_capture_spirv(&mut self.s);
        // Wave 13B tests: the direct SPIR-V of a program built in the test.
        #[cfg(test)]
        let captured = captured || nan_scrub::test_capture(&mut self.s);
        let dxil = if captured {
            Vec::new()
        } else {
            if super::spirv_host() {
                super::kept::keep(&self.s);
            }
            self.s.finish()
        };
        Ok(Lowered {
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views: self.half_views.iter().copied().collect(),
            #[cfg(test)]
            nonuniform_handles,
            #[cfg(test)]
            wave_ops,
            #[cfg(test)]
            early_depth,
            dxil,
            user_data,
            samplers: self.samplers,
            tlas_srvs,
            ray_queries: super::RayQueries::default(),
        })
    }

    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        self.at_inst = (b, i);
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        // A lifted query's leftovers: a constant, or one of its getters.
        if let Some(&val) = self.rq.dead_sites.get(&(b, i)) {
            let k = self.s.m.i32(val);
            for &(r, w) in &inst.writes {
                if !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) && r != Reg::Scc {
                    self.vals.insert(w, Val::I32(k));
                }
            }
            return Ok(());
        }
        if self.rq.attr_loads.contains_key(&(b, i)) {
            return self
                .emit_rq_attr_load(b, i)
                .map_err(|w| unsupported(offset, w));
        }
        let name = inst.name();
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || self.geo.ops.contains_key(&(b, i))
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        // (a pair's two lanes go one after the other: they wait once)
        if self.wave_lds.is_some() && self.half == 0 && is_lds(inst) {
            self.lanes_wait(b);
        }
        if self.split_lds && is_lds(inst) && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b]) {
            // the two host waves of a console wave meet before each LDS access: what the other
            // half wrote is visible, and what it still reads is not overwritten
            self.note_sync(b);
            let mode = self.s.m.i32(meeting_mode());
            let void = self.s.t.void;
            self.s
                .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        }
        let r = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" && self.parted.contains(&b) => {
                Err("a group barrier where the console waves of a paired group may part")
            }
            Fields::Sopp { .. } if name == "s_barrier" => {
                // Thread-group sync with a shared-memory fence, and a UAV
                // fence when the program writes UAVs (the waits before an
                // s_barrier make those writes visible on the console).
                let needs_uav = self.writes_uavs
                    && self
                        .uav_barriers
                        .as_ref()
                        .is_none_or(|s| s.contains(&(b, i)));
                let mut mode = if needs_uav { 1 | 2 | 8 } else { 1 | 8 };
                // Without the wait for the group (bit 0) where not every
                // lane arrives, or where the switch says so.
                let waits = match super::group_sync() {
                    0 => false,
                    1 => !self.fence_only.contains(&b),
                    _ => true,
                };
                if !waits {
                    mode &= !1;
                }
                #[cfg(test)]
                LAST_BARRIERS.with_borrow_mut(|l| l.1.push(b));
                let mode = self.s.m.i32(mode);
                let void = self.s.t.void;
                self.s
                    .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                Ok(())
            }
            Fields::Sopp { .. } if self.geo.ops.contains_key(&(b, i)) => self.gs_op(b, i),
            Fields::Sopp { imm }
                if name == "s_sendmsg" && imm & 0xF == GS_ALLOC_REQ && self.s.mesh.is_some() =>
            {
                self.mesh_alloc(inst)
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self.bvh(inst, b, i).map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests;
/// [`slot_view::nonuniform`], for the shader's handles.
pub(crate) fn slot_view_nonuniform() -> bool {
    slot_view::nonuniform()
}
